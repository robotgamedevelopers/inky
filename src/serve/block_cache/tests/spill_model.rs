use super::super::*;
use super::ScratchDir;
use crate::engine::{Engine, Lane, Span};
use crate::prefix::PrefixMatch;
use crate::tokenizer::Tokenizer;
use objc2_metal::MTLCommandBuffer;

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

    // ---- 1. Bit-exact FP16 non-regression vs unmodified `main` (`f3e062fb45528c1c5f38ebfee36f1b21b449e7fb`)
    //         + capture exact FP16 reference logits (one model loaded at a time, `-c <= 4096`, `lanes <= 2`).
    let (fp16_haiku_rows, fp16_dec_rows, prompt_a, seq_a, prompt_b, seq_b, softcap) = {
        let eng = Engine::load_with_mode(&path, 4096, KvMode::Fp16, 4096).expect("load FP16 engine");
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
            cb.waitUntilCompleted();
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
        cbp.waitUntilCompleted();
        let mut h_long_pf = fnv1a_logits(0xcbf29ce484222325u64, &eng.logits());
        for pos in pf..long_toks.len() {
            let cb = eng.gpu.cmd();
            run.encode_step(&cb, pos, true, false);
            cb.commit();
            cb.waitUntilCompleted();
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
                cb0.waitUntilCompleted();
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
                cb.waitUntilCompleted();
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
            cb.waitUntilCompleted();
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

    // ---- 3. Live `--kv4` (`WHT-KV4` + Key DC-mean sink fold + FP16 retained `cs` + `SpillStore` + sabotage control).
    {
        assert_eq!(KV4_ROW_BYTES, 66);
        assert_eq!(KvMode::Kv4.stride_bytes(BlockKind::Full), KV4_FULL_STRIDE);
        assert_eq!(KvMode::Kv4.stride_bytes(BlockKind::Window), KV4_WINDOW_STRIDE);
        assert_eq!(KV4_FULL_STRIDE, 540_672);
        assert_eq!(KV4_WINDOW_STRIDE, 2_703_360);

        let eng4 = Engine::load_with_mode(&path, 4096, KvMode::Kv4, 512).expect("load KV4 engine");
        assert!(eng4.kv4 && !eng4.kv8);
        assert_eq!(eng4.kv_mode(), KvMode::Kv4);
        eng4.ensure_batch(512);
        eng4.ensure_dbatch(2);

        // 3a. Single-stream `--kv4` vs exact FP16 on `haiku` (58 steps).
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
            cb.waitUntilCompleted();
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
            "[kv4-m5-gate] single-stream haiku vs FP16: all={haiku_match}/{} (median KL {haiku_kl_median:.6}, mean KL {haiku_kl_mean:.6}, worst KL {haiku_kl_worst:.6}) | assistant={asst_match}/{asst_n} (mean KL {asst_kl_mean:.6}, worst KL {asst_kl_worst:.6})",
            haiku.len(),
        );
        assert!(haiku_match >= 58, "KV4 haiku argmax match too low: {haiku_match}/{}", haiku.len());
        assert_eq!(asst_match, asst_n, "KV4 haiku assistant span must match 100% argmax: {asst_match}/{asst_n}");
        assert!(haiku_kl_median < 0.01, "KV4 haiku median KL too high: {haiku_kl_median}");
        assert!(asst_kl_mean < 0.02, "KV4 haiku assistant mean KL too high: {asst_kl_mean}");

        // Capture same-chunking `--kv4` (FP32 `cs`, no spill) reference logits on `seq_a` & `seq_b`
        // so we directly isolate the pure KL of `3.66 MiB FP32 -> 1.83 MiB FP16` `cs` packing + SSD `SpillStore`!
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
                cb0.waitUntilCompleted();
                p0 += chunk_len;
            }
            for step in 0..dec_steps {
                let cb = eng4.gpu.cmd();
                eng4.encode_decode(&cb, &[Span { lane: &lane, p0: plen + step, t: 1 }], true, false);
                cb.commit();
                cb.waitUntilCompleted();
                cold_kv4_dec_rows.push(eng4.span_logits(0).to_vec());
            }
        }

        // 3b. Paged Layer 3 `ServeBlockCache` + `SpillStore` (`KvMode::Kv4`, `pack_cs_fp16 = true`):
        //     seal 256-token prefix (`1.83 MiB` FP16 `cs`), evict to SSD via filler prompt, verify FP16/KV8
        //     `SpillStore` opens are rejected with `ModeMismatch`, restore from SSD into 2 shared-prefix lanes,
        //     and decode 8 multi-lane steps (`k_attn_grp_dec` + `k_attn_dec_solo`).
        *eng4.block_pool().borrow_mut() = BlockPools::gpu_mode(&eng4.gpu.dev, 10, 10, KvMode::Kv4);
        assert_eq!(eng4.block_pool().borrow().full.kvb(), KVB_KV4);
        assert_eq!(eng4.block_pool().borrow().full.stride_bytes(), KV4_FULL_STRIDE);
        assert_eq!(eng4.block_pool().borrow().window.stride_bytes(), KV4_WINDOW_STRIDE);

        let dir = ScratchDir::new("m5-kv4-spill");
        let store = SpillStore::open_with_mode(&dir.0, 256 * 1024 * 1024, KvMode::Kv4).unwrap();
        let mut cache = ServeBlockCache::with_spill(store);
        assert!(cache.pack_cs_fp16(), "ServeBlockCache with KV4 SpillStore must auto-enable FP16 cs packing");

        // Turn 1: prefill `prompt_a` (seals 4 blocks = 256 tokens with 1.83 MiB FP16 `cs`).
        let (first_match, _) = prefill(&eng4, &mut cache, &prompt_a);
        assert_eq!(first_match, 0);
        assert_eq!(cache.peek_match_len(&eng4.block_pool().borrow(), &prompt_a), shared_len);
        let tip_id = cache.tree.deepest_start(&prompt_a).ids.last().copied().expect("sealed start id");
        let packed_cs_bytes = cache.starts.get(&tip_id).expect("retained start").cs.len();
        assert_eq!(packed_cs_bytes, Engine::cs_image_bytes() / 2);
        assert_eq!(packed_cs_bytes, 1_916_928, "KV4 retained cs must pack 3.66 MiB FP32 -> 1.83 MiB FP16");

        // Evict Turn 1's 4 Full blocks to SSD `SpillStore` using an independent 7-block (`449`-token) filler prompt.
        let filler: Vec<u32> = long_toks[1400..1400 + 7 * BLOCK + 1].to_vec();
        assert_eq!(prefill(&eng4, &mut cache, &filler).0, 0);
        assert_eq!(cache.peek_match_len(&eng4.block_pool().borrow(), &prompt_a), 0);
        assert!(cache.stats().starts_spilled >= 1, "expected KV4 start to spill to SSD");
        assert!(dir.0.join("kv4.mode").is_file(), "expected kv4.mode marker in spill dir");

        // Restore the 256-token prefix + 1.83 MiB FP16 `cs` from SSD into Lane A, and bind Lane B from RAM cache!
        let lane_a = Lane::new_blocked(&eng4, 1024);
        let lane_b = Lane::new_blocked(&eng4, 1024);
        let mut st_a = LaneBlockState::default();
        let mut st_b = LaneBlockState::default();

        let matched_a = cache
            .match_and_bind(&mut eng4.block_pool().borrow_mut(), &mut lane_a.block_table().borrow_mut(), &mut st_a, &prompt_a)
            .expect("SSD restore match for lane A");
        assert_eq!(matched_a.0, shared_len);
        assert_eq!(matched_a.1.len(), Engine::cs_image_bytes(), "restored cs must unpack back to 3.66 MiB FP32");
        assert!(cache.stats().starts_restored >= 1);
        eng4.on(&lane_a).set_cs(&matched_a.1);
        eng4.on(&lane_a).set_tokens(0, &seq_a);

        let matched_b = cache
            .match_and_bind(&mut eng4.block_pool().borrow_mut(), &mut lane_b.block_table().borrow_mut(), &mut st_b, &prompt_b)
            .expect("RAM shared-prefix match for lane B");
        assert_eq!(matched_b.0, shared_len);
        assert_eq!(matched_b.1.len(), Engine::cs_image_bytes());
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

        let mut paged_match = 0usize;
        let mut paged_kl_sum = 0.0f64;
        let mut paged_kl_worst = 0.0f64;
        let mut cs_fp16_match = 0usize;
        let mut cs_fp16_kl_sum = 0.0f64;
        let mut cs_fp16_kl_worst = 0.0f64;
        for (step, row_a) in l3_dec_rows_a.iter().enumerate() {
            let (ac, ar, kl) = kl_and_argmax(row_a, &fp16_dec_rows[step], softcap);
            if ac == ar {
                paged_match += 1;
            }
            paged_kl_sum += kl;
            paged_kl_worst = paged_kl_worst.max(kl);
            let (ac4, ar4, kl4) = kl_and_argmax(row_a, &cold_kv4_dec_rows[step], softcap);
            if ac4 == ar4 {
                cs_fp16_match += 1;
            }
            cs_fp16_kl_sum += kl4;
            cs_fp16_kl_worst = cs_fp16_kl_worst.max(kl4);
        }
        for (step, row_b) in l3_dec_rows_b.iter().enumerate() {
            let (ac, ar, kl) = kl_and_argmax(row_b, &fp16_dec_rows[dec_steps + step], softcap);
            if ac == ar {
                paged_match += 1;
            }
            paged_kl_sum += kl;
            paged_kl_worst = paged_kl_worst.max(kl);
            let (ac4, ar4, kl4) = kl_and_argmax(row_b, &cold_kv4_dec_rows[dec_steps + step], softcap);
            if ac4 == ar4 {
                cs_fp16_match += 1;
            }
            cs_fp16_kl_sum += kl4;
            cs_fp16_kl_worst = cs_fp16_kl_worst.max(kl4);
        }
        let total_paged = 2 * dec_steps;
        let paged_kl_mean = paged_kl_sum / (total_paged as f64);
        let cs_fp16_kl_mean = cs_fp16_kl_sum / (total_paged as f64);
        eprintln!(
            "[kv4-m5-gate] FP16-cs + SpillStore vs cold FP32-cs KV4: argmax {cs_fp16_match}/{total_paged} ({:.1}%), mean KL {cs_fp16_kl_mean:.8}, worst KL {cs_fp16_kl_worst:.8}",
            100.0 * (cs_fp16_match as f64) / (total_paged as f64),
        );
        eprintln!(
            "[kv4-m5-gate] Layer3 ServeBlockCache+SpillStore+FP16-cs 2-lane decode vs FP16: argmax {paged_match}/{total_paged} ({:.1}%), mean KL {paged_kl_mean:.6}, worst KL {paged_kl_worst:.6}, cs_fp16_bytes={packed_cs_bytes}",
            100.0 * (paged_match as f64) / (total_paged as f64),
        );
        assert!(cs_fp16_match >= 15, "FP16-packed cs restore argmax match too low vs cold FP32-cs KV4: {cs_fp16_match}/{total_paged}");
        assert!(cs_fp16_kl_mean < 0.01, "FP16-packed cs restore mean KL too high: {cs_fp16_kl_mean}");
        assert!(cs_fp16_kl_worst < 0.03, "FP16-packed cs restore worst KL too high: {cs_fp16_kl_worst}");
        assert!(paged_match >= 15, "KV4 Layer3 paged argmax match too low: {paged_match}/{total_paged}");
        assert!(paged_kl_mean < 0.03, "KV4 Layer3 paged mean KL too high: {paged_kl_mean}");
        assert!(paged_kl_worst < 0.08, "KV4 Layer3 paged worst KL too high: {paged_kl_worst}");

        // ---- 4. Planted-sabotage negative control: corrupting `fp16` RMS scales (`sc` at `+64` of each 66B row)
        //         in Lane A's private tail `Full` & `Window` block (`BlockIndex(4)`) MUST blow up KL / diverge argmax!
        let tail_bi = BlockIndex::new((shared_len / BLOCK) as u32);
        {
            let mut pools = eng4.block_pool().borrow_mut();
            for kind in [BlockKind::Full, BlockKind::Window] {
                let entry = lane_a.block_table().borrow().get(kind, tail_bi).unwrap().unwrap();
                let slot_bytes = pools.of_mut(kind).slot_bytes_mut(entry.slot()).unwrap();
                // Overwrite every 66-byte row's 2-byte fp16 scale (`+64..+66`) with `half(-32.0)` (`0xD000`) and invert nibbles.
                for row_chunk in slot_bytes.as_chunks_mut::<{ KV4_ROW_BYTES as usize }>().0 {
                    for b in &mut row_chunk[..64] {
                        *b ^= 0xFF;
                    }
                    row_chunk[64..66].copy_from_slice(&0xD000u16.to_le_bytes());
                }
            }
        }
        let sab_pos = prompt_a.len() + dec_steps - 1;
        // Re-run dry-coda / one decode evaluation on sabotaged blocks vs clean `l3_dec_rows_a[dec_steps - 1]`.
        {
            let cb = eng4.gpu.cmd();
            eng4.encode_decode(&cb, &[Span { lane: &lane_a, p0: sab_pos, t: 1 }], true, false);
            cb.commit();
            crate::serve::wait_committed_step(&cb, "kv4 sabotaged decode").unwrap();
        }
        let sab_logits = eng4.span_logits(0).to_vec();
        let (sab_ac, clean_ac, sab_kl) = kl_and_argmax(&sab_logits, &l3_dec_rows_a[dec_steps - 1], softcap);
        eprintln!(
            "[kv4-m5-gate] planted sabotage control (corrupted KV4 block nibbles + fp16 scales): clean_argmax={clean_ac}, sab_argmax={sab_ac}, KL={sab_kl:.6}"
        );
        assert!(
            sab_kl > 0.25 || sab_ac != clean_ac,
            "planted KV4 block/scale sabotage was NOT detected: sab_kl={sab_kl}, sab_ac={sab_ac}, clean_ac={clean_ac}"
        );

        cache.release_lane(&mut eng4.block_pool().borrow_mut(), &mut lane_a.block_table().borrow_mut(), &mut st_a);
        cache.release_lane(&mut eng4.block_pool().borrow_mut(), &mut lane_b.block_table().borrow_mut(), &mut st_b);
        cache.shutdown(&mut eng4.block_pool().borrow_mut());
        drop(cache);
        super::assert_zero_pool_leaks(&eng4.block_pool().borrow());

        // Reopening the `--kv4` spill directory after shutdown in FP16 or KV8 mode must fail with `ModeMismatch`.
        assert!(matches!(
            SpillStore::open_with_mode(&dir.0, 256 * 1024 * 1024, KvMode::Fp16),
            Err(SpillError::ModeMismatch { .. })
        ));
        assert!(matches!(
            SpillStore::open_with_mode(&dir.0, 256 * 1024 * 1024, KvMode::Kv8),
            Err(SpillError::ModeMismatch { .. })
        ));
    }
}
