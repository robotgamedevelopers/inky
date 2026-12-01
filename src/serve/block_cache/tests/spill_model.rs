use super::super::*;
use super::ScratchDir;
use crate::engine::{Engine, Lane, Span};
use crate::prefix::PrefixMatch;
use crate::tokenizer::Tokenizer;
use objc2_metal::MTLCommandBuffer;

const KV4_SPLIT_ATTN_MAX_SCALE_DRIFT: f32 = 0.02;
/// Largest single-level centroid step in `KV4_LM4_VAL` (`KV4_LM4_VAL[15] - KV4_LM4_VAL[14] == 0.6635724`).
const KV4_OUTER_CENTROID_STEP: f32 = crate::blocks::KV4_LM4_VAL[15] - crate::blocks::KV4_LM4_VAL[14];
/// Maximum elements out of `HD` (128) allowed to shift by 1 quantization level in a row
/// (M5 Pro observed max across all 752 post-layer-0 rows: 21 / 128 = 0.1641; 40 / 128 = 0.3125 gives ~1.9x headroom).
const KV4_SPLIT_ATTN_MAX_ONE_LEVEL_COUNT: usize = 40;

#[inline]
fn kv4_one_level_step_at(level: usize) -> f32 {
    use crate::blocks::KV4_LM4_VAL;
    let down = if level > 0 { (KV4_LM4_VAL[level] - KV4_LM4_VAL[level - 1]).abs() } else { 0.0 };
    let up = if level + 1 < KV4_LM4_VAL.len() { (KV4_LM4_VAL[level + 1] - KV4_LM4_VAL[level]).abs() } else { 0.0 };
    down.max(up).min(KV4_OUTER_CENTROID_STEP)
}

fn check_kv4_split_attn_row_parity(pf_row: &[u8; 66], dec_row: &[u8; 66]) -> Result<(f32, usize, f32), String> {
    use crate::blocks::KV4_LM4_VAL;
    let pf_sc_bits = u16::from_le_bytes([pf_row[64], pf_row[65]]);
    let dec_sc_bits = u16::from_le_bytes([dec_row[64], dec_row[65]]);
    let pf_sc_raw = crate::blocks::f16_bits_to_f32(pf_sc_bits);
    let dec_sc_raw = crate::blocks::f16_bits_to_f32(dec_sc_bits);
    if !pf_sc_raw.is_finite() || !dec_sc_raw.is_finite() || pf_sc_raw < 0.0 || dec_sc_raw < 0.0 {
        return Err(format!(
            "invalid raw KV4 scale: pf={pf_sc_raw} (0x{pf_sc_bits:04x}) dec={dec_sc_raw} (0x{dec_sc_bits:04x})"
        ));
    }
    let (pf_v, _) = crate::blocks::kv4_unpack_row_cpu(pf_row);
    let (dec_v, _) = crate::blocks::kv4_unpack_row_cpu(dec_row);
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for i in 0..crate::engine::HD {
        na += (pf_v[i] as f64) * (pf_v[i] as f64);
        nb += (dec_v[i] as f64) * (dec_v[i] as f64);
    }
    if (na == 0.0) != (nb == 0.0) {
        return Err(format!("KV4 zero/nonzero mismatch: na={na} nb={nb}"));
    }
    let denom_sc = pf_sc_raw.max(dec_sc_raw).max(1e-6);
    let scale_rel_drift = (pf_sc_raw - dec_sc_raw).abs() / denom_sc;
    if scale_rel_drift > KV4_SPLIT_ATTN_MAX_SCALE_DRIFT {
        return Err(format!(
            "KV4 raw scale drift {scale_rel_drift:.6e} > {KV4_SPLIT_ATTN_MAX_SCALE_DRIFT}: pf_sc={pf_sc_raw} dec_sc={dec_sc_raw}"
        ));
    }
    let mut one_level_moves = 0usize;
    for i in 0..crate::engine::HD {
        let byte_idx = i >> 1;
        let shift = (i & 1) * 4;
        let ia = ((pf_row[byte_idx] >> shift) & 0x0f) as usize;
        let ib = ((dec_row[byte_idx] >> shift) & 0x0f) as usize;
        let level_jump = ia.abs_diff(ib);
        if level_jump >= 2 {
            return Err(format!(
                "KV4 element {i} moved {level_jump} levels ({ia} -> {ib}; at most 1 level allowed)"
            ));
        }
        if level_jump == 1 {
            one_level_moves += 1;
        }
        // Per-element dequantized difference bound from KV4_LM4_VAL (outer step = 0.6635724):
        // |a - b| <= (step_at(level) * (1 + scale_drift_limit) + |level_val| * scale_drift_limit) * denom_sc.
        let step = kv4_one_level_step_at(ia);
        let level_abs = KV4_LM4_VAL[ia].abs();
        let allowed_rel = step * (1.0 + KV4_SPLIT_ATTN_MAX_SCALE_DRIFT)
            + level_abs * KV4_SPLIT_ATTN_MAX_SCALE_DRIFT
            + 1e-6;
        let actual_rel = (pf_v[i] - dec_v[i]).abs() / denom_sc;
        if actual_rel > allowed_rel {
            return Err(format!(
                "KV4 element {i} dequantized diff {actual_rel:.6} exceeds 1-level bound {allowed_rel:.6} (ia={ia} ib={ib} step={step:.6})"
            ));
        }
    }
    let one_level_frac = (one_level_moves as f32) / (crate::engine::HD as f32);
    if one_level_moves > KV4_SPLIT_ATTN_MAX_ONE_LEVEL_COUNT {
        return Err(format!(
            "KV4 row moved 1 level on {one_level_moves}/{} elements ({one_level_frac:.4}), exceeding limit {KV4_SPLIT_ATTN_MAX_ONE_LEVEL_COUNT}",
            crate::engine::HD
        ));
    }
    Ok((scale_rel_drift, one_level_moves, one_level_frac))
}

#[test]
fn kv4_split_attn_row_parity_reversed_witnesses() {
    assert!((KV4_OUTER_CENTROID_STEP - 0.6635724).abs() < 1e-6);
    let make_row = |nibbles: u8, sc_bits: u16| -> [u8; 66] {
        let mut r = [nibbles; 66];
        let [lo, hi] = sc_bits.to_le_bytes();
        r[64] = lo;
        r[65] = hi;
        r
    };
    let mut valid = make_row(0x95, 0x3c00); // scale = 1.0
    for (idx, slot) in valid[..64].iter_mut().enumerate() {
        let lo = (idx as u8) & 0x0f;
        let hi = ((idx as u8).wrapping_mul(3).wrapping_add(1)) & 0x0f;
        *slot = lo | (hi << 4);
    }
    let (sd, moves, frac) = check_kv4_split_attn_row_parity(&valid, &valid).expect("identical valid pair must pass");
    assert_eq!(sd, 0.0);
    assert_eq!(moves, 0);
    assert_eq!(frac, 0.0);

    // 1-level move at the outer centroid (14 -> 15, step 0.6635724) on 1 element must pass.
    let mut outer_one = valid;
    let mut outer_two = valid;
    outer_one[0] = (outer_one[0] & 0xf0) | 14;
    outer_two[0] = (outer_two[0] & 0xf0) | 15;
    let (_, moves1, _) = check_kv4_split_attn_row_parity(&outer_one, &outer_two).expect("single 1-level outer step must pass");
    assert_eq!(moves1, 1);

    // 2-level move on a SINGLE element (7 -> 9, even on inner centroids where |a-b| = 0.5164 < 0.6636)
    // on an otherwise identical pair MUST fail outright.
    let mut two_a = valid;
    let mut two_b = valid;
    two_a[0] = (two_a[0] & 0xf0) | 7;
    two_b[0] = (two_b[0] & 0xf0) | 9;
    let err = check_kv4_split_attn_row_parity(&two_a, &two_b).expect_err("single 2-level move must fail");
    assert!(err.contains("moved 2 levels"), "unexpected error: {err}");

    // Nonfinite scales (NaN 0x7e00, +Inf 0x7c00, -Inf 0xfc00) and negative finite scale (0xbc00) must fail
    // whether present on pf_row, dec_row, or both simultaneously.
    for bad_bits in [0x7e00u16, 0x7c00, 0xfc00, 0xbc00] {
        let bad = make_row(0x95, bad_bits);
        for (a, b) in [(&bad, &valid), (&valid, &bad), (&bad, &bad)] {
            let err = check_kv4_split_attn_row_parity(a, b).expect_err("bad scale must fail");
            assert!(err.contains("invalid raw KV4 scale"), "unexpected error for 0x{bad_bits:04x}: {err}");
        }
    }

    // Zero row against nonzero row must fail in both directions.
    let zero = make_row(0x88, 0x0000);
    for (a, b) in [(&zero, &valid), (&valid, &zero)] {
        let err = check_kv4_split_attn_row_parity(a, b).expect_err("zero vs nonzero row must fail");
        assert!(err.contains("KV4 zero/nonzero mismatch"), "unexpected error: {err}");
    }
    assert!(check_kv4_split_attn_row_parity(&zero, &zero).is_ok(), "matching zero rows must pass");

    // Scale drift > 2% with identical nibbles must fail.
    let mut drifted_sc = valid;
    let [lo, hi] = 0x3ca0u16.to_le_bytes(); // ~1.15625 vs 1.0
    drifted_sc[64] = lo;
    drifted_sc[65] = hi;
    let err = check_kv4_split_attn_row_parity(&valid, &drifted_sc).expect_err("scale drift > 0.02 must fail");
    assert!(err.contains("KV4 raw scale drift"), "unexpected error: {err}");

    // Exceeding the 1-level-moved count limit (> 40 / 128 elements moved by 1 level) must fail.
    let all_7 = make_row(0x77, 0x3c00);
    let mut many_8 = all_7;
    for slot in &mut many_8[..21] {
        *slot = 0x88; // 42 elements moved by 1 level (> 40)
    }
    let err = check_kv4_split_attn_row_parity(&all_7, &many_8).expect_err("42 1-level moves must fail");
    assert!(err.contains("exceeding limit"), "unexpected error: {err}");
}

// Run a serving lane through the actual paged prefill kernels. Fixed-size chunks give
// the cold comparison the same floating-point reduction order at every shared position.
fn prefill(eng: &Engine, cache: &mut ServeBlockCache, tokens: &[u32]) -> (usize, Vec<u32>) {
    let lane = Lane::new_blocked(eng, eng.max_ctx);
    let run = eng.on(&lane);
    let mut state = LaneBlockState::default();
    let matched = cache.match_and_bind(
        &mut eng.block_pool().borrow_mut(), &mut lane.block_table().borrow_mut(), &mut state, tokens,
    );
    let start = match matched {
        Some((pos, cs)) => { run.set_cs(&cs); pos }
        None => { run.reset(); 0 }
    };
    run.set_tokens(0, tokens);
    let mut pos = start;
    while pos < tokens.len() {
        let target = effective_pf_target(pos, tokens.len());
        let count = (target - pos).min(2 * BLOCK).min(eng.chunk);
        cache.ensure_span_blocks(
            &mut eng.block_pool().borrow_mut(), &mut lane.block_table().borrow_mut(), pos, count,
        ).unwrap();
        let cb = eng.gpu.cmd();
        eng.encode_spans(&cb, &[Span { lane: &lane, p0: pos, t: count }], pos + count == tokens.len(), false);
        cb.commit();
        crate::serve::wait_committed_step(&cb, "spill model regression").unwrap();
        cache.finish_prefill_span(
            &mut eng.block_pool().borrow_mut(), &mut lane.block_table().borrow_mut(),
            &mut state, tokens, pos, count, || run.get_cs(),
        );
        pos += count;
    }
    let row: Vec<_> = eng.logits().iter().map(|x| {
        assert!(x.is_finite(), "model produced nonfinite logits at prompt length {}", tokens.len());
        x.to_bits()
    }).collect();
    cache.release_lane(&mut eng.block_pool().borrow_mut(), &mut lane.block_table().borrow_mut(), &mut state);
    (start, row)
}

fn assert_same_logits(cached: &[u32], cold: &[u32]) {
    assert!(!cold.is_empty());
    assert_eq!(cached.len(), cold.len());
    for (token, (a, b)) in cached.iter().zip(cold).enumerate() {
        assert_eq!(a, b, "different logits at vocabulary token {token}: {} vs {}", f32::from_bits(*a), f32::from_bits(*b));
    }
}

#[test]
#[ignore = "requires an M5 Metal device and local Inkling-2-Mini GGUF"]
fn restored_long_prefix_and_early_fork_match_cold_logits() {
    let path = std::env::var("INKY_TEST_MODEL").unwrap_or_else(|_| crate::default_model());
    let eng = Engine::load(&path, 2048);
    eng.ensure_batch(2 * BLOCK);
    let kvb = eng.block_pool().borrow().full.kvb();
    *eng.block_pool().borrow_mut() = BlockPools::gpu(&eng.gpu.dev, 20, 20, kvb);
    let tokenizer = Tokenizer::load(&eng.g);
    let base = tokenizer.encode(" A blue moon rises above the river.", false);
    let other = tokenizer.encode("Bitter winter winds shake these walls.", false);
    assert!(!base.is_empty() && !other.is_empty() && base[0] != other[0]);
    let boundary = WINDOW + BLOCK;
    let long: Vec<u32> = base.iter().copied().cycle().take(boundary + 1).collect();
    let filler: Vec<u32> = other.iter().copied().cycle().take(6 * BLOCK + 1).collect();
    let mut fork = long[..BLOCK].to_vec();
    fork.extend(other.iter().copied().cycle().take(BLOCK + 17));
    assert_ne!(fork[BLOCK], long[BLOCK]);

    let dir = ScratchDir::new("m5-restore-fork");
    let mut cache = ServeBlockCache::with_spill(SpillStore::open(&dir.0, 512 * 1024 * 1024).unwrap());
    let (first, cold_long) = prefill(&eng, &mut cache, &long);
    assert_eq!(first, 0);
    assert_eq!(cache.peek_match_len(&eng.block_pool().borrow(), &long), boundary);

    // The disjoint prompt exceeds the remaining Full slots, forcing the LRU start to disk.
    assert_eq!(prefill(&eng, &mut cache, &filler).0, 0);
    assert_eq!(cache.peek_match_len(&eng.block_pool().borrow(), &long), 0);
    assert!(cache.stats().starts_spilled > 0);
    let writes = cache.spill_store().unwrap().stats().writes_committed;
    assert!(writes > 0);
    let reads_before = cache.spill_store().unwrap().stats().reads_hit;
    let restores_before = cache.stats().starts_restored;
    let (start, restored) = prefill(&eng, &mut cache, &long);
    assert_eq!(start, boundary);
    assert_eq!(cache.stats().starts_restored, restores_before + 1);
    let reads = cache.spill_store().unwrap().stats().reads_hit - reads_before;
    assert!(reads >= (boundary / BLOCK + WINDOW / BLOCK + 1) as u64, "expected all Full and Window blocks and recurrent state from SSD");
    assert_same_logits(&restored, &cold_long);

    let root = cache.tree.deepest_start(&long).ids[0];
    assert!(cache.tree.handle(root).unwrap().window().is_none());
    let dedups = cache.stats().shared_dedups;
    let (start, warm_fork) = prefill(&eng, &mut cache, &fork);
    assert_eq!(start, 0);
    assert!(cache.stats().shared_dedups > dedups);
    assert!(cache.tree.handle(root).unwrap().window().is_some());
    cache.shutdown(&mut eng.block_pool().borrow_mut());

    // This fresh cache has no retained handles or spill files for the independent branch run.
    let mut cold = ServeBlockCache::new();
    let (start, cold_fork) = prefill(&eng, &mut cold, &fork);
    assert_eq!(start, 0);
    assert_same_logits(&warm_fork, &cold_fork);
    cold.shutdown(&mut eng.block_pool().borrow_mut());
    super::assert_zero_pool_leaks(&eng.block_pool().borrow());
    eprintln!("SSD restore at {boundary} tokens: {writes} committed block writes, {reads} verified reads, {} logits matched for both restored prefix and early fork", cold_fork.len());
}

fn fnv1a_logits(mut h: u64, row: &[f32]) -> u64 {
    for &x in row {
        assert!(x.is_finite(), "non-finite logit in FNV-1a hash");
        h = (h ^ u64::from(x.to_bits())).wrapping_mul(0x100000001b3);
    }
    h
}

fn softcap_logit(x: f32, cap: f32) -> f32 {
    if cap > 0.0 { cap * (x / cap).tanh() } else { x }
}

/// Returns `(argmax_cand, argmax_ref, kl_ref_to_cand)` over softcapped logits (`KL(P_ref || P_cand)`).
fn kl_and_argmax(cand_raw: &[f32], ref_raw: &[f32], cap: f32) -> (usize, usize, f64) {
    assert_eq!(cand_raw.len(), ref_raw.len());
    let mut max_c = f64::NEG_INFINITY;
    let mut max_r = f64::NEG_INFINITY;
    let mut arg_c = 0usize;
    let mut arg_r = 0usize;
    let cand: Vec<f64> = cand_raw
        .iter()
        .enumerate()
        .map(|(i, &x)| {
            let v = f64::from(softcap_logit(x, cap));
            if v > max_c {
                max_c = v;
                arg_c = i;
            }
            v
        })
        .collect();
    let rref: Vec<f64> = ref_raw
        .iter()
        .enumerate()
        .map(|(i, &x)| {
            let v = f64::from(softcap_logit(x, cap));
            if v > max_r {
                max_r = v;
                arg_r = i;
            }
            v
        })
        .collect();
    let lse_c = max_c + cand.iter().map(|&v| (v - max_c).exp()).sum::<f64>().ln();
    let lse_r = max_r + rref.iter().map(|&v| (v - max_r).exp()).sum::<f64>().ln();
    let kl: f64 = rref
        .iter()
        .zip(&cand)
        .map(|(&rv, &cv)| {
            let log_p = rv - lse_r;
            let log_q = cv - lse_c;
            log_p.exp() * (log_p - log_q)
        })
        .sum();
    (arg_c, arg_r, kl.max(0.0))
}

const KV4_PAGED_MAX_NEAR_TIE_MISMATCHES: usize = 2;
/// Maximum pre-softcap FP16 `top1 - top2` logit margin on an allowed near-tie flip
/// (M5 observed step-2 near-ties: `0.13172` on `lane_b`, `0.29815` on `lane_a`).
const KV4_NEAR_TIE_MAX_RAW_REF_GAP: f32 = 0.35;
/// Maximum post-softcap FP16 `top1 - top2` log-odds margin (nats) on an allowed near-tie flip
/// (M5 observed step-2 near-ties at `softcap = 30.0`: `0.02217` nats on `lane_b`, `0.04340` nats on `lane_a`).
const KV4_NEAR_TIE_MAX_SOFTCAP_REF_GAP: f32 = 0.06;

#[derive(Debug)]
struct NearTieMismatchDiag {
    lane: String,
    step: usize,
    cand_top1: usize,
    cand_top2: usize,
    ref_top1: usize,
    ref_top2: usize,
    cand_top1_softcap: f32,
    ref_top1_softcap: f32,
    ref_top2_softcap: f32,
    cand_top1_raw: f32,
    ref_top1_raw: f32,
    ref_top2_raw: f32,
    ref_raw_gap: f32,
    ref_softcap_gap: f32,
    cand_raw_gap: f32,
    cand_softcap_gap: f32,
    kl: f64,
}

#[derive(Clone, Copy, Debug)]
struct RankedLogit {
    token: usize,
    raw: f32,
    softcap: f32,
}

#[derive(Clone, Copy, Debug)]
struct TopSoftcapLogits {
    top1: RankedLogit,
    top2: RankedLogit,
    top3_softcap: Option<f32>,
}

#[derive(Debug)]
struct PagedDecodeSummary {
    matched: usize,
    total: usize,
    kl_mean: f64,
    kl_worst: f64,
    near_ties: Vec<NearTieMismatchDiag>,
}

/// Ranks vocabulary tokens strictly by post-softcap `f32` value (`softcap_logit(val, softcap)`),
/// breaking exact `f32` ties by smaller token index (`idx`), identical to `kl_and_argmax`.
fn top_softcap_tokens(row: &[f32], softcap: f32) -> Result<TopSoftcapLogits, String> {
    if !softcap.is_finite() {
        return Err(format!("non-finite softcap {softcap}"));
    }
    if row.len() < 2 {
        return Err(format!("expected >= 2 vocabulary logits, got {}", row.len()));
    }
    let mut first: Option<RankedLogit> = None;
    let mut second: Option<RankedLogit> = None;
    let mut third_softcap: Option<f32> = None;
    for (idx, &raw) in row.iter().enumerate() {
        if !raw.is_finite() {
            return Err(format!("non-finite logit {raw} at token {idx}"));
        }
        let sc = softcap_logit(raw, softcap);
        if !sc.is_finite() {
            return Err(format!("non-finite softcapped logit {sc} at token {idx}"));
        }
        let entry = RankedLogit { token: idx, raw, softcap: sc };
        match first {
            None => first = Some(entry),
            Some(f) if sc > f.softcap => {
                third_softcap = second.map(|s| s.softcap);
                second = first;
                first = Some(entry);
            }
            _ => match second {
                None => second = Some(entry),
                Some(s) if sc > s.softcap => {
                    third_softcap = Some(s.softcap);
                    second = Some(entry);
                }
                _ => {
                    if third_softcap.is_none_or(|t| sc > t) {
                        third_softcap = Some(sc);
                    }
                }
            },
        }
    }
    Ok(TopSoftcapLogits {
        top1: first.unwrap(),
        top2: second.unwrap(),
        top3_softcap: third_softcap,
    })
}

fn check_kv4_paged_decode_parity<'a>(
    steps: impl IntoIterator<Item = (&'a str, usize, &'a [f32], &'a [f32])>,
    softcap: f32,
) -> Result<PagedDecodeSummary, String> {
    let mut matched = 0usize;
    let mut total = 0usize;
    let mut kl_sum = 0.0f64;
    let mut kl_worst = 0.0f64;
    let mut diags = Vec::new();
    for (lane, step, cand_row, ref_row) in steps {
        if cand_row.len() != ref_row.len() {
            return Err(format!("{lane} step={step}: logit len mismatch {} vs {}", cand_row.len(), ref_row.len()));
        }
        let cand = top_softcap_tokens(cand_row, softcap)?;
        let rref = top_softcap_tokens(ref_row, softcap)?;
        let (ac, ar, kl) = kl_and_argmax(cand_row, ref_row, softcap);
        assert_eq!(
            (cand.top1.token, rref.top1.token),
            (ac, ar),
            "{lane} step={step}: softcap ranking top-1 diverged from kl_and_argmax"
        );
        let cand_top1 = cand.top1.token;
        let cand_top2 = cand.top2.token;
        let ref_top1 = rref.top1.token;
        let ref_top2 = rref.top2.token;
        total += 1;
        kl_sum += kl;
        kl_worst = kl_worst.max(kl);
        if cand_top1 == ref_top1 {
            matched += 1;
            continue;
        }
        let ref_softcap_gap = rref.top1.softcap - rref.top2.softcap;
        let cand_softcap_gap = cand.top1.softcap - cand.top2.softcap;
        let ref_raw_gap = rref.top1.raw - rref.top2.raw;
        let cand_raw_gap = cand.top1.raw - cand.top2.raw;
        if cand_top1 != ref_top2 {
            return Err(format!(
                "{lane} step={step}: KV4 top-1 token {cand_top1} is not FP16 runner-up top-2 token {ref_top2} (fp16_top1={ref_top1}, fp16_softcap_gap={ref_softcap_gap:.5})"
            ));
        }
        if ref_top1 != cand_top2 {
            return Err(format!(
                "{lane} step={step}: FP16 top-1 token {ref_top1} is not KV4 runner-up top-2 token {cand_top2} (kv4_top1={cand_top1}, fp16_softcap_gap={ref_softcap_gap:.5})"
            ));
        }
        if ref_softcap_gap <= 0.0 || rref.top3_softcap.is_some_and(|t3| t3 >= rref.top2.softcap) {
            return Err(format!(
                "{lane} step={step}: FP16 top-2 tokens ({ref_top1}, {ref_top2}) have a post-softcap tie (fp16_softcap_gap={ref_softcap_gap:.5})"
            ));
        }
        if cand_softcap_gap <= 0.0 || cand.top3_softcap.is_some_and(|t3| t3 >= cand.top2.softcap) {
            return Err(format!(
                "{lane} step={step}: KV4 top-2 tokens ({cand_top1}, {cand_top2}) have a post-softcap tie (kv4_softcap_gap={cand_softcap_gap:.5})"
            ));
        }
        if ref_raw_gap <= 0.0 || ref_raw_gap > KV4_NEAR_TIE_MAX_RAW_REF_GAP {
            return Err(format!(
                "{lane} step={step}: FP16 raw top1-top2 margin {ref_raw_gap:.5} exceeds near-tie cap {KV4_NEAR_TIE_MAX_RAW_REF_GAP}"
            ));
        }
        if ref_softcap_gap > KV4_NEAR_TIE_MAX_SOFTCAP_REF_GAP {
            return Err(format!(
                "{lane} step={step}: FP16 softcapped top1-top2 margin {ref_softcap_gap:.5} exceeds near-tie cap {KV4_NEAR_TIE_MAX_SOFTCAP_REF_GAP}"
            ));
        }
        diags.push(NearTieMismatchDiag {
            lane: lane.to_string(),
            step,
            cand_top1,
            cand_top2,
            ref_top1,
            ref_top2,
            cand_top1_softcap: cand.top1.softcap,
            ref_top1_softcap: rref.top1.softcap,
            ref_top2_softcap: rref.top2.softcap,
            cand_top1_raw: cand.top1.raw,
            ref_top1_raw: rref.top1.raw,
            ref_top2_raw: rref.top2.raw,
            ref_raw_gap,
            ref_softcap_gap,
            cand_raw_gap,
            cand_softcap_gap,
            kl,
        });
    }
    if total == 0 {
        return Err("no decode steps provided".to_string());
    }
    if diags.len() > KV4_PAGED_MAX_NEAR_TIE_MISMATCHES {
        return Err(format!(
            "KV4 Layer3 near-tie mismatches {} exceed cap {KV4_PAGED_MAX_NEAR_TIE_MISMATCHES} (matched {matched}/{total})",
            diags.len()
        ));
    }
    let kl_mean = kl_sum / (total as f64);
    if !kl_mean.is_finite() || kl_mean >= 0.03 {
        return Err(format!("KV4 Layer3 paged mean KL too high: {kl_mean}"));
    }
    if !kl_worst.is_finite() || kl_worst >= 0.08 {
        return Err(format!("KV4 Layer3 paged worst KL too high: {kl_worst}"));
    }
    Ok(PagedDecodeSummary { matched, total, kl_mean, kl_worst, near_ties: diags })
}

#[test]
fn kv4_near_tie_mismatch_reversed_witnesses() {
    let base_row = || -> Vec<f32> {
        let mut r = vec![-10.0f32; 8];
        r[0] = 48.0;
        r[1] = 44.0;
        r[2] = 40.0;
        r
    };
    let mut cands: Vec<Vec<f32>> = (0..16).map(|_| base_row()).collect();
    let mut refs: Vec<Vec<f32>> = (0..16).map(|_| base_row()).collect();
    let run = |cs: &[Vec<f32>], rs: &[Vec<f32>], cap: f32| {
        check_kv4_paged_decode_parity(
            cs.iter().zip(rs.iter()).enumerate().map(|(s, (c, r))| ("lane", s, c.as_slice(), r.as_slice())),
            cap,
        )
    };
    let s0 = run(&cands, &refs, 30.0).expect("16/16 exact agreement must pass");
    assert_eq!((s0.matched, s0.total, s0.near_ties.len()), (16, 16, 0));

    // Two M5-profile step-2 near-tie runner-up swaps (raw gaps 0.29815 and 0.13172 at softcap 30.0) must pass.
    refs[2][0] = 48.69396;
    refs[2][1] = 48.39581;
    cands[2][1] = 50.86222;
    cands[2][0] = 49.9;
    refs[10][0] = 46.23536;
    refs[10][1] = 46.10364;
    cands[10][1] = 46.23238;
    cands[10][0] = 46.05;
    let s2 = run(&cands, &refs, 30.0).expect("2 valid step-2 near-tie swaps must pass");
    assert_eq!((s2.matched, s2.total, s2.near_ties.len()), (14, 16, 2));
    for d in &s2.near_ties {
        let (ac, ar, _) = kl_and_argmax(&cands[d.step], &refs[d.step], 30.0);
        assert_eq!((d.cand_top1, d.cand_top2, d.ref_top1, d.ref_top2), (1, 0, 0, 1));
        assert_eq!((d.cand_top1, d.ref_top1), (ac, ar));
    }

    // Wide reference margin (raw gap 0.50 > 0.35) on even a SINGLE runner-up swap must fail.
    let mut wide_refs = (0..16).map(|_| base_row()).collect::<Vec<_>>();
    let mut wide_cands = (0..16).map(|_| base_row()).collect::<Vec<_>>();
    wide_refs[2][0] = 48.80;
    wide_refs[2][1] = 48.30; // gap 0.50 > 0.35
    wide_cands[2][1] = 48.75;
    wide_cands[2][0] = 48.65;
    let err_wide = run(&wide_cands, &wide_refs, 30.0).expect_err("wide raw margin mismatch must fail");
    assert!(err_wide.contains("exceeds near-tie cap"), "unexpected error: {err_wide}");

    // Wide post-softcap margin (softcap=0.0, gap=0.10 > 0.06 even though raw gap 0.10 <= 0.35) must fail.
    let mut wide_sc_refs = (0..16).map(|_| base_row()).collect::<Vec<_>>();
    let mut wide_sc_cands = (0..16).map(|_| base_row()).collect::<Vec<_>>();
    wide_sc_refs[2][0] = 50.10;
    wide_sc_refs[2][1] = 50.00;
    wide_sc_cands[2][1] = 50.08;
    wide_sc_cands[2][0] = 50.02;
    let err_sc = run(&wide_sc_cands, &wide_sc_refs, 0.0).expect_err("wide softcap margin mismatch must fail");
    assert!(err_sc.contains("softcapped top1-top2 margin"), "unexpected error: {err_sc}");

    // Non-runner-up token flip (KV4 top-1 == token 2 == FP16 rank-3, even with tiny 0.02 FP16 gap) must fail.
    let mut rank3_refs = (0..16).map(|_| base_row()).collect::<Vec<_>>();
    let mut rank3_cands = (0..16).map(|_| base_row()).collect::<Vec<_>>();
    rank3_refs[2][0] = 48.02;
    rank3_refs[2][1] = 48.00;
    rank3_refs[2][2] = 47.95;
    rank3_cands[2][2] = 48.05; // KV4 picks FP16 rank-3!
    rank3_cands[2][0] = 48.01;
    rank3_cands[2][1] = 47.99;
    let err_r3 = run(&rank3_cands, &rank3_refs, 30.0).expect_err("non-runner-up KV4 top-1 must fail");
    assert!(err_r3.contains("not FP16 runner-up top-2"), "unexpected error: {err_r3}");

    // Asymmetric drop (KV4 top-1 == FP16 top-2, tiny 0.02 FP16 gap, but FP16 top-1 drops to KV4 rank-3) must fail.
    let mut asym_cands = rank3_refs.clone();
    asym_cands[2][1] = 48.05; // KV4 top-1 == token 1 (FP16 top-2)
    asym_cands[2][2] = 48.03; // KV4 top-2 == token 2 (NOT FP16 top-1 token 0!)
    asym_cands[2][0] = 48.00;
    let err_asym = run(&asym_cands, &rank3_refs, 30.0).expect_err("FP16 top-1 dropping out of KV4 top-2 must fail");
    assert!(err_asym.contains("not KV4 runner-up top-2"), "unexpected error: {err_asym}");

    // Three valid near-tie swaps (> 2 allowed) must fail.
    refs[5][0] = 46.20;
    refs[5][1] = 46.10;
    cands[5][1] = 46.18;
    cands[5][0] = 46.12;
    let err_three = run(&cands, &refs, 30.0).expect_err("3 near-tie mismatches must fail");
    assert!(err_three.contains("exceed cap"), "unexpected error: {err_three}");
}

#[test]
fn kv4_softcap_three_way_rounding_tie_rejected() {
    // Witness from PR #172 review: at softcap = 30.0, raw top-2 pairs are [2, 1] for `ref_row`
    // and [1, 2] for `cand_row`, while all three `cand_row` values round to the exact same
    // post-softcap f32 (`27.6500568`). Post-softcap argmax selects token 0 (third in `ref_row`),
    // with KL ~ 7.55e-7; unified post-softcap ranking must reject it instead of admitting a
    // raw-ranking [1, 2] <-> [2, 1] runner-up swap.
    let ref_row = [48.0_f32, 48.01, 48.02];
    // Exact IEEE-754 f32 witnesses (`48.0 + {1, 3, 2} ULPs`: 48.000003814697266, 48.0000114440918, 48.00000762939453).
    let cand_row = [48.000_004_f32, 48.000_01, 48.000_008];
    assert_eq!(cand_row.map(f32::to_bits), [0x4240_0001, 0x4240_0003, 0x4240_0002]);
    assert!(ref_row[2] > ref_row[1] && ref_row[1] > ref_row[0]);
    assert!(cand_row[1] > cand_row[2] && cand_row[2] > cand_row[0]);
    let cand_sc0 = softcap_logit(cand_row[0], 30.0);
    assert_eq!(cand_sc0.to_bits(), softcap_logit(cand_row[1], 30.0).to_bits());
    assert_eq!(cand_sc0.to_bits(), softcap_logit(cand_row[2], 30.0).to_bits());
    assert!(softcap_logit(ref_row[2], 30.0) > softcap_logit(ref_row[1], 30.0));
    assert!(softcap_logit(ref_row[1], 30.0) > softcap_logit(ref_row[0], 30.0));

    let (ac, ar, kl) = kl_and_argmax(&cand_row, &ref_row, 30.0);
    assert_eq!((ac, ar), (0, 2));
    assert!(kl < 1e-5, "expected tiny KL (~7.55e-7), got {kl}");

    let err = check_kv4_paged_decode_parity(
        [("lane", 0, cand_row.as_slice(), ref_row.as_slice())],
        30.0,
    )
    .expect_err("three-way softcap rounding tie selecting FP16 rank-3 token 0 must fail");
    assert!(
        err.contains("KV4 top-1 token 0 is not FP16 runner-up top-2 token 1"),
        "unexpected error: {err}"
    );

    // Also verify within a 16-step sequence (matching the M5 decode gate length).
    let mut seq_refs = vec![[48.0_f32, 44.0, 40.0]; 16];
    let mut seq_cands = seq_refs.clone();
    seq_refs[2] = ref_row;
    seq_cands[2] = cand_row;
    let err_seq = check_kv4_paged_decode_parity(
        seq_cands
            .iter()
            .zip(seq_refs.iter())
            .enumerate()
            .map(|(s, (c, r))| ("lane", s, c.as_slice(), r.as_slice())),
        30.0,
    )
    .expect_err("16-step sequence containing three-way softcap tie at step 2 must fail");
    assert!(
        err_seq.contains("KV4 top-1 token 0 is not FP16 runner-up top-2 token 1"),
        "unexpected error: {err_seq}"
    );

    // Permuted reference `[48.01, 48.02, 48.0]` has post-softcap top-2 `(1, 0)`, so `cand_row`'s
    // first-index tie-break `(0, 1)` on `[cand_sc0; 3]` would match `(ref_top2, ref_top1)` as
    // token IDs unless the 3-way post-softcap tie itself is rejected.
    let permuted_ref = [48.01_f32, 48.02, 48.0];
    let err_perm = check_kv4_paged_decode_parity(
        [("lane", 0, cand_row.as_slice(), permuted_ref.as_slice())],
        30.0,
    )
    .expect_err("permuted three-way softcap tie must also fail");
    assert!(err_perm.contains("post-softcap tie"), "unexpected error: {err_perm}");
}

#[test]
#[ignore = "requires an M5 Metal device and local Inkling-2-Mini GGUF"]
fn kv4_wht_m5_non_regression_kl_fp16_cs_spill_and_sabotage_gate() {
    use crate::blocks::{
        BlockIndex, BlockKind, BlockPools, KvMode, KVB_KV4, KV4_FULL_STRIDE, KV4_ROW_BYTES, KV4_WINDOW_STRIDE,
    };
    use crate::spill::SpillError;

    let path = std::env::var("INKY_TEST_MODEL").unwrap_or_else(|_| crate::default_model());
    let haiku: Vec<u32> = include_str!("../../../../ref/haiku.tokens")
        .split_whitespace()
        .map(|s| s.parse::<u32>().expect("haiku token"))
        .collect();
    let long_toks: Vec<u32> = include_str!("../../../../ref/long.tokens")
        .split_whitespace()
        .map(|s| s.parse::<u32>().expect("long token"))
        .collect();
    assert_eq!(haiku.len(), 61);
    assert_eq!(long_toks.len(), 2403);

    // Two 288-token natural prose streams sharing a 256-token (`4 * BLOCK`) sealed prefix, then diverging
    // coherently for 32 tokens + 8 decode steps (`lanes = 2 <= 4`).
    let shared_len = 4 * BLOCK;
    let tail_len = 32usize;
    let dec_steps = 8usize;

    // ---- 1. Bit-exact FP16 (`--exact`) non-regression vs unmodified `main` (`f3e062fb45528c1c5f38ebfee36f1b21b449e7fb`)
    //         + capture exact FP16 reference logits (one model loaded at a time, `-c <= 4096`, `lanes <= 2`).
    let (fp16_haiku_rows, fp16_dec_rows, prompt_a, seq_a, prompt_b, seq_b, softcap) = {
        // The FP16 hashes predate v2.0.2's tensor-core prefill attention, which only `--exact` turns off.
        let _mode = crate::engine::ExactScope::set(true);
        let eng = Engine::load_with_mode(&path, 4096, KvMode::Fp16, 4096).expect("load FP16 engine");
        assert!(eng.hgemm, "FP16 engine must use fast hgemm tensor path on M5");
        let cap = eng.effective_sampler_softcap(0);
        eng.ensure_batch(4096);
        let tok = Tokenizer::load(&eng.g);
        let shared_prose = tok.encode(
            "In modern high-throughput language model serving on unified-memory Apple Silicon GPUs, key-value cache capacity and memory bandwidth govern both maximum concurrency and per-token decode latency. Because attention reads historical key and value states on every generated token, compressing each head vector from sixteen-bit floating point down to four bits nearly quadruples the resident prefix cache capacity within the same physical memory budget. Applying a randomized Walsh-Hadamard transform before four-bit Gaussian Lloyd-Max quantization spreads channel outliers uniformly across all one hundred twenty-eight head dimensions so that a single half-precision root-mean-square scale per head row preserves attention inner products with minimal Kullback-Leibler divergence across long multi-turn conversations, tool-use transcripts, and shared system prompts. Furthermore, rotating query vectors into the Walsh-Hadamard domain once per head allows split-K decode kernels to compute inner products directly against unpacked four-bit codewords without performing an inverse butterfly per historical key, while accumulating weighted rotated values across splits requires only a single inverse transform during the final head combine stage. When combined with paged sixty-four-token block allocation, prefix-tree deduplication, and lazy solid-state spill storage, a single workstation serves deep concurrent agentic workflows without recomputing shared context.",
            false,
        );
        assert!(shared_prose.len() >= shared_len, "shared_prose only had {} tokens", shared_prose.len());
        let branch_a = tok.encode(
            " First, folding the per-head key mean into the attention sink removes static direct-current bias prior to quantization, sharpening retrieval accuracy across every full-attention layer in the recurrent stack and keeping multi-step decode distributions closely aligned with exact half-precision baselines.",
            false,
        );
        let branch_b = tok.encode(
            "\n\nTo summarize the architectural trade-offs clearly: first, memory bandwidth limits decode latency on unified-memory GPUs; second, caching sealed prefix blocks across multi-turn sessions eliminates redundant prefill work; third, Walsh-Hadamard rotation spreads outlier channels evenly before quantization.",
            false,
        );
        assert!(branch_a.len() >= tail_len && branch_b.len() >= tail_len);
        let mut prompt_a = shared_prose[..shared_len].to_vec();
        prompt_a.extend_from_slice(&branch_a[..tail_len]);
        let mut prompt_b = shared_prose[..shared_len].to_vec();
        prompt_b.extend_from_slice(&branch_b[..tail_len]);
        assert_ne!(prompt_a[shared_len], prompt_b[shared_len]);

        // 1a. `decode haiku` golden hash (`cfb2e3a0c3da77ba` on M5 Pro & M5 Max).
        let lane = Lane::new(&eng);
        let run = eng.on(&lane);
        run.set_tokens(0, &haiku);
        run.reserve(4096, false);
        run.reset();
        let mut h_haiku = 0xcbf29ce484222325u64;
        let mut rows_haiku = Vec::with_capacity(haiku.len());
        for pos in 0..haiku.len() {
            let cb = eng.gpu.cmd();
            run.encode_step(&cb, pos, true, false);
            cb.commit();
            crate::metal::wait_completed(&cb, "fp16 haiku", pos).expect("fp16 haiku step");
            let lg = eng.logits().to_vec();
            h_haiku = fnv1a_logits(h_haiku, &lg);
            rows_haiku.push(lg);
        }
        assert_eq!(
            h_haiku, 0xcfb2_e3a0_c3da_77ba,
            "FP16 `decode haiku` logit hash drifted from main (`0xcfb2e3a0c3da77ba`): got 0x{h_haiku:016x}"
        );

        // 1b. `prefill+decode long` (`INK_PF=1500`) golden hash (`b9d2bd3f3ab65de0` on M5 Pro & M5 Max).
        run.set_tokens(0, &long_toks);
        run.reserve(4096, false);
        run.reset();
        let pf = 1500usize;
        let cbp = eng.gpu.cmd();
        run.encode_prefill(&cbp, 0, pf, true, false);
        cbp.commit();
        crate::metal::wait_completed(&cbp, "fp16 long prefill", 0).expect("fp16 long prefill");
        let mut h_long_pf = fnv1a_logits(0xcbf29ce484222325u64, &eng.logits());
        for pos in pf..long_toks.len() {
            let cb = eng.gpu.cmd();
            run.encode_step(&cb, pos, true, false);
            cb.commit();
            crate::metal::wait_completed(&cb, "fp16 long decode", pos).expect("fp16 long decode");
            h_long_pf = fnv1a_logits(h_long_pf, &eng.logits());
        }
        assert_eq!(
            h_long_pf, 0xb9d2_bd3f_3ab6_5de0,
            "FP16 `INK_PF=1500 long` logit hash drifted from main (`0xb9d2bd3f3ab65de0`): got 0x{h_long_pf:016x}"
        );

        // 1c. Exact FP16 reference logits + on-policy greedy decode tokens for the 2-lane 288-token + 8-step scenario.
        let mut dec_rows = Vec::with_capacity(2 * dec_steps);
        let mut seqs = Vec::with_capacity(2);
        for prompt in [&prompt_a, &prompt_b] {
            let plen = prompt.len();
            let mut full_seq = prompt.clone();
            run.set_tokens(0, &full_seq);
            run.reserve(4096, false);
            run.reset();
            let mut p0 = 0usize;
            for &chunk_len in &[128usize, 128, tail_len] {
                let cb0 = eng.gpu.cmd();
                eng.encode_spans(&cb0, &[Span { lane: &lane, p0, t: chunk_len }], p0 + chunk_len == plen, false);
                cb0.commit();
                crate::metal::wait_completed(&cb0, "fp16 ref prefill", p0).expect("fp16 ref prefill");
                p0 += chunk_len;
            }
            let first_next = eng
                .logits()
                .iter()
                .enumerate()
                .fold((0usize, f32::NEG_INFINITY), |b, (i, &x)| if x > b.1 { (i, x) } else { b })
                .0 as u32;
            full_seq.push(first_next);
            run.set_tokens(plen, &[first_next]);
            for step in 0..dec_steps {
                let pos = plen + step;
                let cb = eng.gpu.cmd();
                run.encode_step(&cb, pos, true, false);
                cb.commit();
                crate::metal::wait_completed(&cb, "fp16 ref decode", step).expect("fp16 ref decode");
                let lg = eng.logits().to_vec();
                if step + 1 < dec_steps {
                    let nxt = lg
                        .iter()
                        .enumerate()
                        .fold((0usize, f32::NEG_INFINITY), |b, (i, &x)| if x > b.1 { (i, x) } else { b })
                        .0 as u32;
                    full_seq.push(nxt);
                    run.set_tokens(pos + 1, &[nxt]);
                }
                dec_rows.push(lg);
            }
            seqs.push(full_seq);
        }
        let seq_b = seqs.pop().unwrap();
        let seq_a = seqs.pop().unwrap();
        (rows_haiku, dec_rows, prompt_a, seq_a, prompt_b, seq_b, cap)
    };

    // ---- 2. Bit-exact `--kv8` non-regression vs unmodified `main` (`93e09ccb61ac49f6` on M5 Pro & M5 Max).
    {
        let eng8 = Engine::load_with_mode(&path, 4096, KvMode::Kv8, 512).expect("load KV8 engine");
        let lane = Lane::new(&eng8);
        let run = eng8.on(&lane);
        run.set_tokens(0, &haiku);
        run.reserve(4096, false);
        run.reset();
        let mut h_kv8 = 0xcbf29ce484222325u64;
        let mut perturbed_first = None;
        let mut kv8_match = 0usize;
        let mut kv8_kls = Vec::with_capacity(haiku.len());
        for (pos, ref_row) in fp16_haiku_rows.iter().enumerate() {
            let cb = eng8.gpu.cmd();
            run.encode_step(&cb, pos, true, false);
            cb.commit();
            crate::metal::wait_completed(&cb, "kv8 haiku", pos).expect("kv8 haiku step");
            let lg = eng8.logits();
            if perturbed_first.is_none() {
                let mut sab = lg.to_vec();
                sab[0] = f32::from_bits(sab[0].to_bits() ^ 1);
                perturbed_first = Some(fnv1a_logits(0xcbf29ce484222325u64, &sab));
            }
            h_kv8 = fnv1a_logits(h_kv8, &lg);
            let (ac, ar, kl) = kl_and_argmax(&lg, ref_row, softcap);
            if ac == ar {
                kv8_match += 1;
            }
            kv8_kls.push(kl);
        }
        kv8_kls.sort_by(|a, b| a.partial_cmp(b).unwrap());
        eprintln!(
            "[kv8-m5-ref] single-stream haiku vs FP16: argmax {kv8_match}/{}, median KL {:.6}, p95 KL {:.6}, worst KL {:.6}",
            haiku.len(),
            kv8_kls[kv8_kls.len() / 2],
            kv8_kls[(kv8_kls.len() * 95) / 100],
            kv8_kls[kv8_kls.len() - 1],
        );
        assert_eq!(
            h_kv8, 0x93e0_9ccb_61ac_49f6,
            "KV8 `decode haiku` logit hash drifted from main (`0x93e09ccb61ac49f6`): got 0x{h_kv8:016x}"
        );
        assert_ne!(perturbed_first.unwrap(), fnv1a_logits(0xcbf29ce484222325u64, &fp16_haiku_rows[0]));
    }

    // ---- 3. Live `--kv4` (`WHT-KV4` + Key DC-mean sink fold + exact FP32 retained `cs` + `SpillStore` + sabotage controls).
    {
        use crate::blocks::{metal_in_slot_byte_offset_mode, Kv};

        assert_eq!(KV4_ROW_BYTES, 66);
        assert_eq!(KvMode::Kv4.stride_bytes(BlockKind::Full), KV4_FULL_STRIDE);
        assert_eq!(KvMode::Kv4.stride_bytes(BlockKind::Window), KV4_WINDOW_STRIDE);
        assert_eq!(KV4_FULL_STRIDE, 540_672);
        assert_eq!(KV4_WINDOW_STRIDE, 2_703_360);

        let eng4 = Engine::load_with_mode(&path, 4096, KvMode::Kv4, 512).expect("load KV4 engine");
        assert!(eng4.kv4 && !eng4.kv8);
        assert_eq!(eng4.kv_mode(), KvMode::Kv4);
        assert!(eng4.hgemm, "--kv4 must keep fast fp16 hgemm tensor path active on M5");
        let kv4_digest = eng4.kv4_codec_digest();
        assert_eq!(eng4.kv4_dc_table_bytes().len(), Engine::KV4_DC_TABLE_BYTES);
        assert!(
            eng4.kv4_dc_table_bytes().iter().any(|&b| b != 0),
            "calibrated K_DC_ROT table must be non-zero on real GGUF weights"
        );
        eng4.ensure_batch(512);
        eng4.ensure_dbatch(2);

        // 3a. Single-stream `--kv4` vs exact FP16 on `haiku` (61 steps) + CPU-vs-GPU `WHT-KV4` encoder parity.
        let lane = Lane::new(&eng4);
        let run = eng4.on(&lane);
        run.set_tokens(0, &haiku);
        run.reserve(4096, false);
        run.reset();
        let mut haiku_match = 0usize;
        let mut asst_match = 0usize;
        let mut haiku_kls = Vec::with_capacity(haiku.len());
        let mut asst_kls = Vec::new();
        for (pos, ref_row) in fp16_haiku_rows.iter().enumerate() {
            let cb = eng4.gpu.cmd();
            run.encode_step(&cb, pos, true, false);
            cb.commit();
            crate::metal::wait_completed(&cb, "kv4 haiku", pos).expect("kv4 haiku step");
            let (ac, ar, kl) = kl_and_argmax(&eng4.logits(), ref_row, softcap);
            if ac == ar {
                haiku_match += 1;
            }
            if pos >= 23 {
                if ac == ar {
                    asst_match += 1;
                }
                asst_kls.push(kl);
            }
            haiku_kls.push(kl);
        }
        let haiku_kl_mean = haiku_kls.iter().sum::<f64>() / (haiku.len() as f64);
        haiku_kls.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let haiku_kl_median = haiku_kls[haiku_kls.len() / 2];
        let haiku_kl_worst = haiku_kls[haiku_kls.len() - 1];
        let asst_n = asst_kls.len();
        let asst_kl_mean = asst_kls.iter().sum::<f64>() / (asst_n as f64);
        let asst_kl_worst = asst_kls.iter().copied().fold(0.0f64, f64::max);
        eprintln!(
            "[kv4-m5-gate] single-stream haiku vs FP16 (hgemm={}): all={haiku_match}/{} (median KL {haiku_kl_median:.6}, mean KL {haiku_kl_mean:.6}, worst KL {haiku_kl_worst:.6}) | assistant={asst_match}/{asst_n} (mean KL {asst_kl_mean:.6}, worst KL {asst_kl_worst:.6})",
            eng4.hgemm,
            haiku.len(),
        );
        assert!(haiku_match >= 58, "KV4 haiku argmax match too low: {haiku_match}/{}", haiku.len());
        assert_eq!(asst_match, asst_n, "KV4 haiku assistant span must match 100% argmax: {asst_match}/{asst_n}");
        assert!(haiku_kl_median < 0.01, "KV4 haiku median KL too high: {haiku_kl_median}");
        assert!(asst_kl_mean < 0.02, "KV4 haiku assistant mean KL too high: {asst_kl_mean}");

        // 3b. Exact FP32-input CPU-vs-GPU `WHT-KV4` encoder parity across 8 layers (`[0, 5, 6, 11, 17, 23, 35, 47]`:
        //     4 SWA + 4 Full across all 3 loop passes) and 8 positions (`1,024` 66-byte rows = `131,072` nibbles):
        //     verifies `k_kvprep_b == k_kvprep_b_blk == k_kvprep_dec` 66/66 byte-exact AND `kv4_pack_row_cpu` fed the
        //     exact pre-quantization FP32 `k` & `v` vectors achieves `max_sc_ulp == 0` and exact nibbles; plus checks
        //     real-prompt `pos = 0` `768/768` (`48` passes × `2` planes × `8` heads) prefill == decode parity AND
        //     verifies `calibrate_kv4_dc_mean` surfaces GPU command-buffer errors cleanly without leaving partial DC state.
        {
            let saved_dc = eng4.kv4_dc_table_bytes().to_vec();
            crate::metal::inject_wait_failure("kv4 dc calibration", 1);
            let cal_err = eng4.calibrate_kv4_dc_mean().expect_err("injected calibration failure on pass 1 must return Err");
            crate::metal::clear_wait_failure();
            assert!(
                cal_err.to_string().contains("kv4 dc calibration pass 1"),
                "unexpected calibration error: {cal_err}"
            );
            assert!(
                eng4.kv4_dc_table_bytes().iter().all(|&b| b == 0),
                "failed calibration pass must zero K_DC_ROT rather than leaving partial pass-0 data"
            );
            eng4.set_kv4_dc_table_bytes(&saved_dc);
            assert_eq!(eng4.kv4_codec_digest(), kv4_digest);
            eng4.ensure_batch(512);
            eng4.ensure_dbatch(2);
        }

        let (parity_rows, byte_exact_rows, exact_nibbles, max_sc_ulp) =
            eng4.verify_kv4_multi_layer_fp32_encoder_parity(&[0, 5, 6, 11, 17, 23, 35, 47], 8);
        let total_nibbles = parity_rows * 128;
        eprintln!(
            "[kv4-m5-gate] multi-layer FP32-input CPU vs GPU WHT-KV4 parity (8 layers x 8 pos): byte_exact_rows={byte_exact_rows}/{parity_rows} ({:.2}%), exact_nibbles={exact_nibbles}/{total_nibbles} ({:.4}%), max_sc_ulp={max_sc_ulp}",
            100.0 * (byte_exact_rows as f64) / (parity_rows as f64),
            100.0 * (exact_nibbles as f64) / (total_nibbles as f64),
        );
        assert_eq!(parity_rows, 1024);
        assert_eq!(byte_exact_rows, 1024, "FP32-input CPU vs GPU WHT-KV4 rows must be 100% byte-exact");
        assert_eq!(exact_nibbles, total_nibbles, "FP32-input CPU vs GPU WHT-KV4 nibbles must be 100% exact");
        assert_eq!(max_sc_ulp, 0, "FP32-input CPU vs GPU KV4 fp16 scale must have 0 ULP diff");

        *eng4.block_pool().borrow_mut() = BlockPools::gpu_mode(&eng4.gpu.dev, 10, 10, KvMode::Kv4);
        assert_eq!(eng4.block_pool().borrow().full.kvb(), KVB_KV4);
        assert_eq!(eng4.block_pool().borrow().full.stride_bytes(), KV4_FULL_STRIDE);
        assert_eq!(eng4.block_pool().borrow().window.stride_bytes(), KV4_WINDOW_STRIDE);
        {
            let mut tmp_cache = ServeBlockCache::new();
            let lane_pf0 = Lane::new_blocked(&eng4, 128);
            let mut st_pf0 = LaneBlockState::default();
            eng4.on(&lane_pf0).reset();
            eng4.on(&lane_pf0).set_tokens(0, &haiku[..1]);
            tmp_cache
                .ensure_span_blocks(&mut eng4.block_pool().borrow_mut(), &mut lane_pf0.block_table().borrow_mut(), 0, 1)
                .unwrap();
            let cb_pf = eng4.gpu.cmd();
            eng4.encode_spans(&cb_pf, &[Span { lane: &lane_pf0, p0: 0, t: 1 }], false, false);
            cb_pf.commit();
            crate::metal::wait_completed(&cb_pf, "kv4 pos0 prefill", 0).expect("kv4 pos0 prefill");
            let pf_win_slot = lane_pf0.block_table().borrow().get(BlockKind::Window, BlockIndex::new(0)).unwrap().unwrap().slot();
            let pf_full_slot = lane_pf0.block_table().borrow().get(BlockKind::Full, BlockIndex::new(0)).unwrap().unwrap().slot();

            let lane_dec0 = Lane::new_blocked(&eng4, 128);
            let mut st_dec0 = LaneBlockState::default();
            eng4.on(&lane_dec0).reset();
            eng4.on(&lane_dec0).set_tokens(0, &haiku[..1]);
            tmp_cache
                .ensure_span_blocks(&mut eng4.block_pool().borrow_mut(), &mut lane_dec0.block_table().borrow_mut(), 0, 1)
                .unwrap();
            let cb_dec = eng4.gpu.cmd();
            eng4.encode_decode(&cb_dec, &[Span { lane: &lane_dec0, p0: 0, t: 1 }], false, false);
            cb_dec.commit();
            crate::metal::wait_completed(&cb_dec, "kv4 pos0 decode", 0).expect("kv4 pos0 decode");
            let dec_win_slot = lane_dec0.block_table().borrow().get(BlockKind::Window, BlockIndex::new(0)).unwrap().unwrap().slot();
            let dec_full_slot = lane_dec0.block_table().borrow().get(BlockKind::Full, BlockIndex::new(0)).unwrap().unwrap().slot();

            let mut obs_max_scale_drift = 0.0f32;
            let mut obs_max_one_level_moves = 0usize;
            let mut obs_max_one_level_frac = 0.0f32;
            {
                let pools = eng4.block_pool().borrow();
                for (kind, n_passes, pf_s, dec_s) in [
                    (BlockKind::Window, crate::blocks::WINDOW_PASSES as u32, pf_win_slot, dec_win_slot),
                    (BlockKind::Full, crate::blocks::FULL_PASSES as u32, pf_full_slot, dec_full_slot),
                ] {
                    let pf_bytes = pools.of(kind).slot_bytes(pf_s).unwrap();
                    let dec_bytes = pools.of(kind).slot_bytes(dec_s).unwrap();
                    for p in 0..n_passes {
                        for plane in [Kv::Key, Kv::Value] {
                            for g in 0..crate::engine::NKV as u32 {
                                let off = metal_in_slot_byte_offset_mode(kind, KvMode::Kv4, p, plane, g, 0).unwrap() as usize;
                                let pf_row: &[u8; 66] = pf_bytes[off..off + 66].try_into().unwrap();
                                let dec_row: &[u8; 66] = dec_bytes[off..off + 66].try_into().unwrap();
                                if (kind == BlockKind::Window && p == 0) || !eng4.arith_knobs().split_attn {
                                    // Before any attention pass runs (Window pass 0 = model layer 0) or when
                                    // split_attn is off, k_kvprep_b_blk and k_kvprep_dec see identical inputs
                                    // and must match byte-for-byte.
                                    assert_eq!(
                                        pf_row, dec_row,
                                        "GPU k_kvprep_b_blk vs k_kvprep_dec mismatch at {kind:?} pass={p} plane={plane:?} g={g}"
                                    );
                                } else {
                                    // In default mode (split_attn == true), tensor-core prefill attention vs simdgroup
                                    // decode attention can shift downstream residuals by ~1 ULP; assert tight dequantized
                                    // row agreement rather than bit-equality.
                                    let (scale_drift, one_moves, one_frac) =
                                        check_kv4_split_attn_row_parity(pf_row, dec_row).unwrap_or_else(|err| {
                                            panic!(
                                                "GPU k_kvprep_b_blk vs k_kvprep_dec mismatch at {kind:?} pass={p} plane={plane:?} g={g}: {err}"
                                            )
                                        });
                                    obs_max_scale_drift = obs_max_scale_drift.max(scale_drift);
                                    obs_max_one_level_moves = obs_max_one_level_moves.max(one_moves);
                                    obs_max_one_level_frac = obs_max_one_level_frac.max(one_frac);
                                }
                            }
                        }
                    }
                }
            }
            eprintln!(
                "[kv4-m5-gate] real-prompt pos=0 GPU prefill vs decode parity: layer0 byte-exact, post-layer0 max_scale_rel_drift={obs_max_scale_drift:.6e} max_one_level_moves={obs_max_one_level_moves}/{} ({obs_max_one_level_frac:.4})",
                crate::engine::HD
            );
            tmp_cache.release_lane(&mut eng4.block_pool().borrow_mut(), &mut lane_pf0.block_table().borrow_mut(), &mut st_pf0);
            tmp_cache.release_lane(&mut eng4.block_pool().borrow_mut(), &mut lane_dec0.block_table().borrow_mut(), &mut st_dec0);
            tmp_cache.shutdown(&mut eng4.block_pool().borrow_mut());
        }

        // 3c. Cold `--kv4` baseline on `seq_a` & `seq_b` (no cache hit, no spill):
        //     capture exact `f32::to_bits()` across all 16 decode rows so we can assert **100% bit-for-bit equality**
        //     (`16/16` exact bit-identity, `KL == 0.0`) after SSD `SpillStore` eviction/restore + warm RAM prefix sharing!
        let mut cold_kv4_dec_rows = Vec::with_capacity(2 * dec_steps);
        for full_seq in [&seq_a, &seq_b] {
            let plen = shared_len + tail_len;
            run.set_tokens(0, full_seq);
            run.reserve(4096, false);
            run.reset();
            let mut p0 = 0usize;
            for &chunk_len in &[128usize, 128, tail_len] {
                let cb0 = eng4.gpu.cmd();
                eng4.encode_spans(&cb0, &[Span { lane: &lane, p0, t: chunk_len }], false, false);
                cb0.commit();
                crate::metal::wait_completed(&cb0, "kv4 cold prefill", p0).expect("kv4 cold prefill");
                p0 += chunk_len;
            }
            for step in 0..dec_steps {
                let cb = eng4.gpu.cmd();
                eng4.encode_decode(&cb, &[Span { lane: &lane, p0: plen + step, t: 1 }], true, false);
                cb.commit();
                crate::metal::wait_completed(&cb, "kv4 cold decode", step).expect("kv4 cold decode");
                cold_kv4_dec_rows.push(eng4.span_logits(0).to_vec());
            }
        }

        // 3d. Paged Layer 3 `ServeBlockCache` + `SpillStore` (`KvMode::Kv4`, exact `3,833,856` B FP32 `cs`,
        //     stamped with SHA-256 over the `98,304` B `K_DC_ROT` table):
        //     seal 256-token prefix, evict to SSD via filler prompt, restore from SSD into Lane A,
        //     bind Lane B from warm RAM cache, decode 8 multi-lane steps, and assert **100% bit-for-bit equality**
        //     against cold `--kv4`!
        *eng4.block_pool().borrow_mut() = BlockPools::gpu_mode(&eng4.gpu.dev, 10, 10, KvMode::Kv4);
        let dir = ScratchDir::new("m5-kv4-spill");
        let model_fp = eng4.g.fingerprint_u64() ^ u64::from_le_bytes(kv4_digest[0..8].try_into().unwrap());
        let store = SpillStore::open_with_kv4_digest(&dir.0, 256 * 1024 * 1024, kv4_digest).unwrap();
        let mut cache = ServeBlockCache::with_spill_compat(store, None, model_fp);

        // Turn 1: prefill `prompt_a` (seals 4 blocks = 256 tokens with exact 3.66 MiB FP32 `cs`).
        let (first_match, cold_prefill_a_bits) = prefill(&eng4, &mut cache, &prompt_a);
        assert_eq!(first_match, 0);
        assert_eq!(cache.peek_match_len(&eng4.block_pool().borrow(), &prompt_a), shared_len);
        let tip_id = cache.tree.deepest_start(&prompt_a).ids.last().copied().expect("sealed start id");
        let retained_cs_bytes = cache.starts.get(&tip_id).expect("retained start").cs.len();
        assert_eq!(retained_cs_bytes, Engine::cs_image_bytes());
        assert_eq!(retained_cs_bytes, 3_833_856, "KV4 retained cs must stay exact 3,833,856-byte FP32");

        // Evict Turn 1's 4 Full blocks + exact FP32 `cs` to SSD `SpillStore` using an independent 7-block (`449`-token) filler prompt.
        let filler: Vec<u32> = long_toks[1400..1400 + 7 * BLOCK + 1].to_vec();
        assert_eq!(prefill(&eng4, &mut cache, &filler).0, 0);
        assert_eq!(cache.peek_match_len(&eng4.block_pool().borrow(), &prompt_a), 0);
        assert!(cache.stats().starts_spilled >= 1, "expected KV4 start to spill to SSD");
        assert!(dir.0.join("kv4.mode").is_file(), "expected kv4.mode stamp in spill dir");

        // Restore the 256-token prefix + exact 3.66 MiB FP32 `cs` from SSD into Lane A, and bind Lane B from warm RAM cache!
        let lane_a = Lane::new_blocked(&eng4, 1024);
        let lane_b = Lane::new_blocked(&eng4, 1024);
        let mut st_a = LaneBlockState::default();
        let mut st_b = LaneBlockState::default();

        let matched_a = cache
            .match_and_bind(&mut eng4.block_pool().borrow_mut(), &mut lane_a.block_table().borrow_mut(), &mut st_a, &prompt_a)
            .expect("SSD restore match for lane A");
        assert_eq!(matched_a.0, shared_len);
        assert_eq!(matched_a.1.len(), Engine::cs_image_bytes());
        assert!(cache.stats().starts_restored >= 1);
        eng4.on(&lane_a).set_cs(&matched_a.1);
        eng4.on(&lane_a).set_tokens(0, &seq_a);

        let matched_b = cache
            .match_and_bind(&mut eng4.block_pool().borrow_mut(), &mut lane_b.block_table().borrow_mut(), &mut st_b, &prompt_b)
            .expect("RAM shared-prefix match for lane B");
        assert_eq!(matched_b.0, shared_len);
        assert_eq!(matched_b.1.len(), Engine::cs_image_bytes());
        assert_eq!(matched_b.1, matched_a.1, "warm RAM cs must match SSD-restored FP32 cs bit-for-bit");
        eng4.on(&lane_b).set_cs(&matched_b.1);
        eng4.on(&lane_b).set_tokens(0, &seq_b);

        // Prefill the divergent 32-token tails `[256..288)` together in one batched Layer 3 prefill step.
        cache
            .ensure_span_blocks(&mut eng4.block_pool().borrow_mut(), &mut lane_a.block_table().borrow_mut(), shared_len, tail_len)
            .unwrap();
        cache
            .ensure_span_blocks(&mut eng4.block_pool().borrow_mut(), &mut lane_b.block_table().borrow_mut(), shared_len, tail_len)
            .unwrap();
        {
            let cb = eng4.gpu.cmd();
            eng4.encode_spans(
                &cb,
                &[
                    Span { lane: &lane_a, p0: shared_len, t: tail_len },
                    Span { lane: &lane_b, p0: shared_len, t: tail_len },
                ],
                true,
                false,
            );
            cb.commit();
            crate::serve::wait_committed_step(&cb, "kv4 2-lane tail prefill").unwrap();
        }
        let warm_prefill_a_bits: Vec<u32> = eng4.span_logits(0).iter().map(|x| x.to_bits()).collect();
        assert_same_logits(&warm_prefill_a_bits, &cold_prefill_a_bits);

        cache.finish_prefill_span(
            &mut eng4.block_pool().borrow_mut(),
            &mut lane_a.block_table().borrow_mut(),
            &mut st_a,
            &prompt_a,
            shared_len,
            tail_len,
            || eng4.on(&lane_a).get_cs(),
        );
        cache.finish_prefill_span(
            &mut eng4.block_pool().borrow_mut(),
            &mut lane_b.block_table().borrow_mut(),
            &mut st_b,
            &prompt_b,
            shared_len,
            tail_len,
            || eng4.on(&lane_b).get_cs(),
        );

        // Run 8 concurrent 2-lane paged decode steps (`k_attn_grp_dec` on shared 256-token blocks + `k_attn_dec_solo` on tail).
        let mut l3_dec_rows_a = Vec::with_capacity(dec_steps);
        let mut l3_dec_rows_b = Vec::with_capacity(dec_steps);
        for step in 0..dec_steps {
            let pos = prompt_a.len() + step;
            cache
                .ensure_span_blocks(&mut eng4.block_pool().borrow_mut(), &mut lane_a.block_table().borrow_mut(), pos, 1)
                .unwrap();
            cache
                .ensure_span_blocks(&mut eng4.block_pool().borrow_mut(), &mut lane_b.block_table().borrow_mut(), pos, 1)
                .unwrap();
            let cb = eng4.gpu.cmd();
            eng4.encode_decode(
                &cb,
                &[Span { lane: &lane_a, p0: pos, t: 1 }, Span { lane: &lane_b, p0: pos, t: 1 }],
                true,
                false,
            );
            cb.commit();
            crate::serve::wait_committed_step(&cb, "kv4 2-lane decode").unwrap();
            cache.finish_decode_span(&mut eng4.block_pool().borrow_mut(), &mut lane_a.block_table().borrow_mut(), &mut st_a, pos);
            cache.finish_decode_span(&mut eng4.block_pool().borrow_mut(), &mut lane_b.block_table().borrow_mut(), &mut st_b, pos);
            l3_dec_rows_a.push(eng4.span_logits(0).to_vec());
            l3_dec_rows_b.push(eng4.span_logits(1).to_vec());
        }

        for (step, row_a) in l3_dec_rows_a.iter().enumerate() {
            let row_a_bits: Vec<u32> = row_a.iter().map(|x| x.to_bits()).collect();
            let cold_a_bits: Vec<u32> = cold_kv4_dec_rows[step].iter().map(|x| x.to_bits()).collect();
            assert_same_logits(&row_a_bits, &cold_a_bits);
        }
        for (step, row_b) in l3_dec_rows_b.iter().enumerate() {
            let row_b_bits: Vec<u32> = row_b.iter().map(|x| x.to_bits()).collect();
            let cold_b_bits: Vec<u32> = cold_kv4_dec_rows[dec_steps + step].iter().map(|x| x.to_bits()).collect();
            assert_same_logits(&row_b_bits, &cold_b_bits);
        }
        let step_iter = l3_dec_rows_a
            .iter()
            .enumerate()
            .map(|(s, r)| ("lane_a", s, r.as_slice(), fp16_dec_rows[s].as_slice()))
            .chain(
                l3_dec_rows_b
                    .iter()
                    .enumerate()
                    .map(|(s, r)| ("lane_b", s, r.as_slice(), fp16_dec_rows[dec_steps + s].as_slice())),
            );
        // Under M5 tensor-core prefill, each allowed top-1 mismatch (at most 2, observed on step=2 for
        // lane_a and lane_b) must be a genuine 2-way runner-up swap (`kv4_top1 == fp16_top2` and
        // `fp16_top1 == kv4_top2`) with small FP16 reference margin (`raw_gap <= 0.35`, `softcap_gap <= 0.06`).
        let PagedDecodeSummary { matched: paged_match, total: total_paged, kl_mean: paged_kl_mean, kl_worst: paged_kl_worst, near_ties } =
            check_kv4_paged_decode_parity(step_iter, softcap).unwrap_or_else(|e| panic!("KV4 Layer3 paged decode parity failed: {e}"));
        for d in &near_ties {
            eprintln!(
                "[kv4-m5-gate]   {} step={} near-tie swap: kv4_top1={} (softcap={:.5}, raw={:.5}, kv4_top2={}, kv4_softcap_gap={:.5}, kv4_raw_gap={:.5}) <-> fp16_top1={} (softcap={:.5}, raw={:.5}) / fp16_top2={} (softcap={:.5}, raw={:.5}, fp16_softcap_gap={:.5}, fp16_raw_gap={:.5}), KL={:.6}",
                d.lane,
                d.step,
                d.cand_top1,
                d.cand_top1_softcap,
                d.cand_top1_raw,
                d.cand_top2,
                d.cand_softcap_gap,
                d.cand_raw_gap,
                d.ref_top1,
                d.ref_top1_softcap,
                d.ref_top1_raw,
                d.ref_top2,
                d.ref_top2_softcap,
                d.ref_top2_raw,
                d.ref_softcap_gap,
                d.ref_raw_gap,
                d.kl,
            );
        }
        eprintln!(
            "[kv4-m5-gate] SSD-restored + warm RAM KV4 vs cold KV4: {total_paged}/{total_paged} (100.0%) EXACT bit-for-bit logit equality (0 ULP diff, KL == 0.0)"
        );
        eprintln!(
            "[kv4-m5-gate] Layer3 ServeBlockCache+SpillStore 2-lane decode vs FP16: argmax {paged_match}/{total_paged} ({:.1}%, near_tie_swaps={}), mean KL {paged_kl_mean:.6}, worst KL {paged_kl_worst:.6}, cs_f32_bytes={retained_cs_bytes}",
            100.0 * (paged_match as f64) / (total_paged as f64),
            near_ties.len(),
        );

        // ---- 4. Three targeted sabotage negative controls (all run with `dry_state = true` against clean state):
        //      4a. Swap hi/lo nibbles `b.rotate_left(4)` across `lane_sab`'s blocks while keeping every `fp16` RMS scale `sc` intact!
        let sab_pos = prompt_a.len() + dec_steps - 1;
        // First capture clean `dry_state = true` baseline at `sab_pos` before any mutation.
        // Wait: `lane_a` already advanced `cs` through `sab_pos` on step 7; let's re-bind `lane_a` cleanly to `shared_len`
        // or snapshot `lane_a`'s `cs` before step 7? Even better: `cold_prefill_a` on a fresh `lane_sab`!
        {
            let lane_sab = Lane::new_blocked(&eng4, 1024);
            let mut st_sab = LaneBlockState::default();
            let matched_sab = cache
                .match_and_bind(&mut eng4.block_pool().borrow_mut(), &mut lane_sab.block_table().borrow_mut(), &mut st_sab, &prompt_a)
                .expect("warm match for sabotage lane");
            eng4.on(&lane_sab).set_cs(&matched_sab.1);
            eng4.on(&lane_sab).set_tokens(0, &seq_a);
            cache
                .ensure_span_blocks(&mut eng4.block_pool().borrow_mut(), &mut lane_sab.block_table().borrow_mut(), shared_len, tail_len)
                .unwrap();
            {
                let cb = eng4.gpu.cmd();
                eng4.encode_spans(&cb, &[Span { lane: &lane_sab, p0: shared_len, t: tail_len }], false, false);
                cb.commit();
                crate::metal::wait_completed(&cb, "sabotage tail prefill", 0).expect("sabotage tail prefill");
            }
            cache
                .ensure_span_blocks(&mut eng4.block_pool().borrow_mut(), &mut lane_sab.block_table().borrow_mut(), prompt_a.len(), 1)
                .unwrap();

            // Baseline clean dry decode at `pos = prompt_a.len()` (`step = 0`, must match `l3_dec_rows_a[0]` bit-for-bit!).
            {
                let cb = eng4.gpu.cmd();
                eng4.encode_decode(&cb, &[Span { lane: &lane_sab, p0: prompt_a.len(), t: 1 }], true, true);
                cb.commit();
                crate::metal::wait_completed(&cb, "sabotage clean dry baseline", 0).expect("sabotage clean dry baseline");
            }
            let clean_step0 = eng4.span_logits(0).to_vec();
            let clean_step0_bits: Vec<u32> = clean_step0.iter().map(|x| x.to_bits()).collect();
            let ref_step0_bits: Vec<u32> = l3_dec_rows_a[0].iter().map(|x| x.to_bits()).collect();
            assert_same_logits(&clean_step0_bits, &ref_step0_bits);

            // Sabotage Control 4a: Swap hi/lo nibbles `(b >> 4) | (b << 4)` in `lane_sab`'s private tail block (`BlockIndex(4)`)
            // while leaving all `fp16` RMS scales `sc` (`+64..+66`) 100% untouched!
            let tail_bi = BlockIndex::new((shared_len / BLOCK) as u32);
            let mut saved_tail_blocks = Vec::new();
            {
                let mut pools = eng4.block_pool().borrow_mut();
                for kind in [BlockKind::Full, BlockKind::Window] {
                    let entry = lane_sab.block_table().borrow().get(kind, tail_bi).unwrap().unwrap();
                    let slot_bytes = pools.of_mut(kind).slot_bytes_mut(entry.slot()).unwrap();
                    saved_tail_blocks.push((kind, entry.slot(), slot_bytes.to_vec()));
                    for row_chunk in slot_bytes.as_chunks_mut::<{ KV4_ROW_BYTES as usize }>().0 {
                        for b in &mut row_chunk[..64] {
                            *b = (*b).rotate_left(4);
                        }
                        // `row_chunk[64..66]` (`fp16` scale `sc`) intentionally left intact!
                    }
                }
            }
            {
                let cb = eng4.gpu.cmd();
                eng4.encode_decode(&cb, &[Span { lane: &lane_sab, p0: prompt_a.len(), t: 1 }], true, true);
                cb.commit();
                crate::metal::wait_completed(&cb, "sabotage 4a nibble swap", 0).expect("sabotage 4a nibble swap");
            }
            let sab_nibble_logits = eng4.span_logits(0).to_vec();
            let (sab_nib_ac, clean_ac, sab_nib_kl) = kl_and_argmax(&sab_nibble_logits, &clean_step0, softcap);
            eprintln!(
                "[kv4-m5-gate] sabotage 4a (hi/lo nibble swap, sc intact): clean_argmax={clean_ac}, sab_argmax={sab_nib_ac}, KL={sab_nib_kl:.6}"
            );
            assert!(
                sab_nib_kl > 0.05 || sab_nib_ac != clean_ac,
                "hi/lo nibble-swap sabotage was NOT detected: sab_nib_kl={sab_nib_kl}, sab_nib_ac={sab_nib_ac}"
            );
            // Restore clean tail block bytes and verify exact recovery before running Sabotage 4b!
            {
                let mut pools = eng4.block_pool().borrow_mut();
                for (kind, slot, orig) in saved_tail_blocks {
                    pools.of_mut(kind).slot_bytes_mut(slot).unwrap().copy_from_slice(&orig);
                }
            }

            // Sabotage Control 4b: Zero `K_DC_ROT` (`98,304` B) in `eng4.pb` at attention time AFTER all 288 keys
            // were DC-centered during prefill — omitting the `-<qp, mu_rot>` sink fold MUST spike KL!
            let orig_dc = eng4.kv4_dc_table_bytes().to_vec();
            eng4.set_kv4_dc_table_bytes(&vec![0u8; Engine::KV4_DC_TABLE_BYTES]);
            {
                let cb = eng4.gpu.cmd();
                eng4.encode_decode(&cb, &[Span { lane: &lane_sab, p0: prompt_a.len(), t: 1 }], true, true);
                cb.commit();
                crate::metal::wait_completed(&cb, "sabotage 4b zeroed K_DC_ROT", 0).expect("sabotage 4b zeroed K_DC_ROT");
            }
            let sab_dc_logits = eng4.span_logits(0).to_vec();
            eng4.set_kv4_dc_table_bytes(&orig_dc);
            let (sab_dc_ac, _, sab_dc_kl) = kl_and_argmax(&sab_dc_logits, &clean_step0, softcap);
            eprintln!(
                "[kv4-m5-gate] sabotage 4b (zeroed K_DC_ROT at attention after centered write): clean_argmax={clean_ac}, sab_argmax={sab_dc_ac}, KL={sab_dc_kl:.6}"
            );
            assert!(
                sab_dc_kl > 0.02 || sab_dc_ac != clean_ac,
                "zeroed K_DC_ROT attention sabotage was NOT detected: sab_dc_kl={sab_dc_kl}, sab_dc_ac={sab_dc_ac}"
            );

            // Sabotage Control 4c: Invert nibbles (`^= 0xFF`) and overwrite `fp16` RMS scale `sc` (`+64..+66`)
            // with `half(-32.0)` (`0xD000`) across `lane_sab`'s private tail blocks!
            {
                let mut pools = eng4.block_pool().borrow_mut();
                for kind in [BlockKind::Full, BlockKind::Window] {
                    let entry = lane_sab.block_table().borrow().get(kind, tail_bi).unwrap().unwrap();
                    let slot_bytes = pools.of_mut(kind).slot_bytes_mut(entry.slot()).unwrap();
                    for row_chunk in slot_bytes.as_chunks_mut::<{ KV4_ROW_BYTES as usize }>().0 {
                        for b in &mut row_chunk[..64] {
                            *b ^= 0xFF;
                        }
                        row_chunk[64..66].copy_from_slice(&0xD000u16.to_le_bytes());
                    }
                }
            }
            {
                let cb = eng4.gpu.cmd();
                eng4.encode_decode(&cb, &[Span { lane: &lane_sab, p0: prompt_a.len(), t: 1 }], true, true);
                cb.commit();
                crate::metal::wait_completed(&cb, "sabotage 4c inverted nibbles + scale", 0)
                    .expect("sabotage 4c inverted nibbles + scale");
            }
            let sab_scale_logits = eng4.span_logits(0).to_vec();
            let (sab_sc_ac, _, sab_sc_kl) = kl_and_argmax(&sab_scale_logits, &clean_step0, softcap);
            eprintln!(
                "[kv4-m5-gate] sabotage 4c (inverted nibbles + fp16 scale -32.0): clean_argmax={clean_ac}, sab_argmax={sab_sc_ac}, KL={sab_sc_kl:.6}"
            );
            assert!(
                sab_sc_kl > 0.25 || sab_sc_ac != clean_ac,
                "inverted-nibbles + scale -32.0 sabotage was NOT detected: sab_sc_kl={sab_sc_kl}, sab_sc_ac={sab_sc_ac}"
            );

            cache.release_lane(&mut eng4.block_pool().borrow_mut(), &mut lane_sab.block_table().borrow_mut(), &mut st_sab);
        }
        let _ = sab_pos;

        cache.release_lane(&mut eng4.block_pool().borrow_mut(), &mut lane_a.block_table().borrow_mut(), &mut st_a);
        cache.release_lane(&mut eng4.block_pool().borrow_mut(), &mut lane_b.block_table().borrow_mut(), &mut st_b);
        cache.shutdown(&mut eng4.block_pool().borrow_mut());
        drop(cache);
        super::assert_zero_pool_leaks(&eng4.block_pool().borrow());

        // Reopening the `--kv4` spill directory after shutdown in FP16, KV8, OR `--kv4` with a mismatched
        // `K_DC_ROT` digest must fail closed with `SpillError::ModeMismatch`, while reopening with the
        // matching `kv4_digest` succeeds cleanly!
        assert!(matches!(
            SpillStore::open_with_mode(&dir.0, 256 * 1024 * 1024, KvMode::Fp16),
            Err(SpillError::ModeMismatch { .. })
        ));
        assert!(matches!(
            SpillStore::open_with_mode(&dir.0, 256 * 1024 * 1024, KvMode::Kv8),
            Err(SpillError::ModeMismatch { .. })
        ));
        let mut mutated_digest = kv4_digest;
        mutated_digest[0] ^= 0x01;
        assert!(matches!(
            SpillStore::open_with_kv4_digest(&dir.0, 256 * 1024 * 1024, mutated_digest),
            Err(SpillError::ModeMismatch { .. })
        ));
        let reopened_ok = SpillStore::open_with_kv4_digest(&dir.0, 256 * 1024 * 1024, kv4_digest).unwrap();
        assert_eq!(reopened_ok.kvb(), KVB_KV4);
        drop(reopened_ok);

        // And `open_or_rotate_stale` (`inky serve` boot path) moves the stale spill directory aside intact
        // to `<spill-dir>.stale-<unix_ts>` and boots a clean empty `SpillStore` instead of exiting 2!
        let (fresh_store, rot) =
            SpillStore::open_or_rotate_stale(&dir.0, 256 * 1024 * 1024, KvMode::Kv4, Some(mutated_digest)).unwrap();
        let rot = rot.expect("digest mismatch must trigger stale spill rotation");
        assert_eq!(fresh_store.kvb(), KVB_KV4);
        assert!(rot.moved_to.exists(), "rotated stale spill dir must exist intact");
        let preserved = SpillStore::open_with_kv4_digest(&rot.moved_to, 256 * 1024 * 1024, kv4_digest).unwrap();
        assert_eq!(preserved.kvb(), KVB_KV4);
        drop(preserved);
        drop(fresh_store);
        let _ = std::fs::remove_dir_all(&rot.moved_to);
    }
}
