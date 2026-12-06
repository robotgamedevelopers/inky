use super::model::{check_vocab_lengths, configured_prefill_chunk};
use super::*;

#[test]
fn disk_staging_holds_each_fixed_split_through_a_resize_interval() {
    for max_ctx in [65_536, 131_072, 131_073, 262_145] {
        // Check every 64-position resize interval across the entire 64..=65,536 span,
        // including the 32,760 -> 32,768 -> 32,824 boundary (`t-audit-engine-disk-split-window`).
        for start in (64usize..=65_536).step_by(64) {
            let cache_bytes = (40 * start.min(EXT) + 8 * start) * REC;
            let half = Run::tier_staging(cache_bytes, max_ctx) / 2 / REC;
            for pos in [start, start + 7, start + 8, start + 31, start + 63] {
                if pos >= max_ctx {
                    continue;
                }
                for swa in [true, false] {
                    let (_, kps, _, _) = decode_split_grid(swa, pos, max_ctx);
                    assert!(kps <= half, "position={pos} max_ctx={max_ctx} swa={swa}");
                }
            }
        }
        // Dense per-position check across [32_704..32_896).
        for start in [32_704usize, 32_760, 32_768, 32_824, 32_832] {
            let cache_bytes = (40 * start.min(EXT) + 8 * start) * REC;
            let half = Run::tier_staging(cache_bytes, max_ctx) / 2 / REC;
            for pos in start..start + 64 {
                for swa in [true, false] {
                    let (_, kps, _, _) = decode_split_grid(swa, pos, max_ctx);
                    assert!(kps <= half, "position={pos} max_ctx={max_ctx} swa={swa}");
                }
            }
        }
    }
}

#[test]
fn shortened_swa_preserves_absolute_splits_and_covers_each_prefill_row() {
    assert_eq!(short_swa_rows(EXT, 4096, 5), 0);
    assert_eq!(short_swa_rows(65, 61, 4), 0);
    assert_eq!(short_swa_rows(65, 61, 9), 5);
    assert_eq!(short_swa_rows(65, 65, 1), 1);
    for window in [1, 2, 63, 64, 65, 256, 513, EXT] {
        for start in [0, 61, 127, 509, 1020, 4095] {
            let end = start + TC_ATT_TG_ROWS;
            let stride = fixed_nsplit_with_window(true, end, window);
            let (_, grid) = prefill_grid_with_window(true, true, end, 0, stride, window);
            let first_block = (start + 1).saturating_sub(window) / crate::blocks::BLOCK;
            for pos in start..end {
                let (first, width, block, splits) = decode_split_grid_with_window(true, pos, 8192, window);
                assert_eq!(first, (pos + 1).saturating_sub(window));
                assert_eq!(block, first / width);
                assert_eq!(block + splits - 1, pos / width);
                assert!(splits <= stride && block + splits <= first_block + grid);
                assert_eq!(decode_split_grid_with_window(false, pos, 8192, window), decode_split_grid(false, pos, 8192));
            }
        }
    }
}

#[test]
fn fixed_attn_batch_fits_every_row_in_the_arena() {
    // Production constants check corresponding to `specs/SplitArena.tla` (`t-audit-pr53-port`): the prefill
    // partials live in the batch arena's own region (`PBase`), after the decode arena (`ar.part`, then `ar.logits`).
    let ar = Arena::new(MAX_SPLIT, N_VOCAB_PAD);
    for max_ctx in [128usize, 1024, 4096, 32_768, 65_536, 131_072, 262_144] {
        let floor = split_scratch_slots(max_ctx);
        for chunk in [64usize, 4096] {
            let slots = prefill_split_slots(max_ctx, chunk);
            assert!(slots >= floor && NH * slots * (HD + 2) * 4 <= PREFILL_PART_BYTES.max(NH * floor * (HD + 2) * 4));
            let b = BArena::new(ar.total, chunk, true, 2, N_VOCAB_PAD, max_ctx);
            assert_eq!(b.part_slots as usize, slots);
            // DecodeLogitsIntact and WritesInArena: [b.part, b.end) is past ar.logits and every other batch region
            assert!(ar.part + (NH * MAX_SPLIT * (HD + 2)) as u32 <= ar.logits && ar.total <= b.yd && b.yd < b.part);
            assert!(b.part as usize + NH * slots * (HD + 2) <= b.end as usize);
            for swa in [true, false] {
                let kps = decode_split_kps(swa, max_ctx);
                for &span_end in &[1usize, 63, 64, 65, 255, 256, 257, 511, 512, 513, 1023, 1024, 1025, 4096, max_ctx] {
                    if span_end > max_ctx {
                        continue;
                    }
                    let (nsplit, rows) = fixed_attn_batch(swa, span_end, slots);
                    assert!(rows >= 1, "swa={swa} span_end={span_end} max_ctx={max_ctx}: rows must be >= 1");
                    assert!(rows * NH * nsplit <= NH * slots, "writes exceed the prefill region");
                    // Check edge-row visibility at `r_end = span_end` and `r_end = 1025` if in range.
                    for r_end in [span_end, 1025.min(span_end)] {
                        let first = if swa && r_end > EXT { r_end - EXT } else { 0 };
                        let visible_splits = fixed_split_count(first, r_end, kps);
                        assert!(
                            visible_splits <= nsplit,
                            "swa={swa} r_end={r_end} max_ctx={max_ctx}: visible_splits {visible_splits} > reserved {nsplit}"
                        );
                    }
                }
            }
        }
    }
}

/// Barriered attention dispatches (`k_attn_fixed_b*` + `k_attn_fixed_combine`, one barrier each) of one 4096-row
/// span ending at `end`, over every window and full pass, as the prefill loop steps its batches.
fn prefill_attn_barriers(end: usize, slots: usize) -> usize {
    let per = |swa: bool| 2 * 4096usize.div_ceil(fixed_attn_batch(swa, end, slots).1);
    crate::blocks::WINDOW_PASSES * per(true) + crate::blocks::FULL_PASSES * per(false)
}

#[test]
fn dedicated_prefill_partials_cut_attention_barriers() {
    // (end, max_ctx, before, after): before is the decode arena's 256+ slots (one full row per batch past ~33K)
    for (end, max_ctx, before, after) in [
        (20_480, 20_544, 43_776, 576),
        (40_960, 41_024, 87_456, 816),
        (131_072, 131_136, 76_496, 1_888),
        (262_080, 262_144, 71_056, 3_456),
    ] {
        assert_eq!(prefill_attn_barriers(end, split_scratch_slots(max_ctx)), before, "before at {end}");
        assert_eq!(prefill_attn_barriers(end, prefill_split_slots(max_ctx, 4096)), after, "after at {end}");
    }
}

#[test]
#[ignore = "requires local Inkling-2-Mini GGUF on M5"]
fn private_prefill_clears_the_last_window_tile_between_lanes() {
    use crate::poolgate::{Layer2, Layer3Pool, StepPath};

    let model = std::env::var("INKY_TEST_MODEL").unwrap_or_else(|_| crate::default_model());
    let eng = Engine::load(&model, 128);
    // The short span appends three keys after 62 saved positions. Its final key
    // starts a new 64-key tile, leaving 63 masked rows in that tile.
    let prefix = 62;
    let short_tokens: Vec<_> = (113..178).collect();
    let append = short_tokens.len() - prefix;
    let long_tokens: Vec<_> = (17..84).collect();

    let want = {
        let paged = Layer3Pool::new(&eng, 1);
        let alone = paged.new_lane(&short_tokens, 128);
        paged.prefill(&[(alone, 0, prefix)]);
        paged.prefill(&[(alone, prefix, append)]);
        paged.logits(0)
    };
    assert!(want.iter().all(|x| x.is_finite()));

    // 1. Multi-lane paged candidate (`Layer3Pool` with 2 lanes sharing the prefill step).
    {
        let paged_multi = Layer3Pool::new(&eng, 2);
        let p_long = paged_multi.new_lane(&long_tokens, 128);
        let p_short = paged_multi.new_lane(&short_tokens, 128);
        paged_multi.prefill(&[(p_short, 0, prefix)]);
        paged_multi.prefill(&[(p_long, 0, long_tokens.len()), (p_short, prefix, append)]);
        let got_paged = paged_multi.logits(1);
        assert_eq!(got_paged.len(), want.len());
        assert!(
            got_paged.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()),
            "paged multi-lane logits must match the independent solo lane"
        );
    }

    // 2. Multi-lane private Layer 2 candidate (`Layer2` with 2 lanes sharing `sk`/`sv` scratch).
    let private = Layer2::new(&eng, 2);
    let long = private.new_lane(&long_tokens, 128);
    let short = private.new_lane(&short_tokens, 128);
    private.prefill(&[(short, 0, prefix)]);
    private.prefill(&[(long, 0, long_tokens.len()), (short, prefix, append)]);
    let got = private.logits(1);
    assert_eq!(got.len(), want.len());
    assert!(
        got.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()),
        "private multi-lane logits must match the independent paged lane"
    );

    // Inspect both K and V across all NKV=8 head groups (serving all NH=24 query heads)
    // after the final private sliding-window layer.
    let batch = eng.ba.get();
    let stride = EXT + batch.cap + 2 * KGUARD;
    let row_bytes = HD * eng.kvb;
    let act = eng.act.borrow();
    let bytes = unsafe { std::slice::from_raw_parts(act.contents().as_ptr().cast::<u8>(), act.length()) };
    for base in [batch.sk, batch.sv] {
        for group in 0..NKV {
            let first = base as usize * 4 + (group * stride + EXT + KGUARD) * row_bytes;
            let live_end = first + append * row_bytes;
            let tile_end = live_end + 63 * row_bytes;
            assert!(bytes[first..live_end].iter().any(|&b| b != 0), "group {group} live rows empty");
            assert!(
                bytes[live_end..tile_end].iter().all(|&b| b == 0),
                "group {group}: masked scratch rows still hold the previous private lane's values"
            );
        }
    }
}

#[test]
#[ignore = "requires local Inkling-2-Mini GGUF on M5"]
fn debug_single_token_decode_native_checkpoint() {
    // `t-audit-engine-q8-debug`: single-token decode on the native checkpoint with debug_assertions
    // active (validating `Engine::seg` Q8_0 / Q6_K / Q4_K geometry and finite logits on M5).
    let model = std::env::var("INKY_TEST_MODEL").unwrap_or_else(|_| crate::default_model());
    let eng = Engine::load(&model, 128);
    let lane = Lane::new(&eng);
    let run = eng.on(&lane);
    run.reserve(16, false);
    run.set_tokens(0, &[1, 42]);
    let cb = eng.gpu.cmd();
    run.encode_step(&cb, 0, true, true);
    cb.commit();
    crate::metal::wait_completed(&cb, "debug decode", 0).unwrap();
    let lg = run.logits();
    assert_eq!(lg.len(), eng.n_vocab);
    assert!(lg.iter().all(|x| x.is_finite()));
    assert!((run.token_at(1) as usize) < eng.n_vocab);
}

#[test]
#[ignore = "requires local Inkling-2-Mini GGUF on M5"]
fn disk_tier_matches_resident_logits_across_32k_staging_resize_transition() {
    // `t-audit-engine-disk-split-window`: prefill 32,756 tokens at ctx=65,536 and compare
    // `--kv-disk` vs resident fp16 decode logits bit-for-bit across positions 32,756..=32,832
    // (straddling 32,760, the 32,768 split growth, and the 32,824 staging resize).
    let model = std::env::var("INKY_TEST_MODEL").unwrap_or_else(|_| crate::default_model());
    let ctx = 65_536usize;
    let pf_len = 32_756usize;
    let end_pos = 32_832usize;
    let toks: Vec<u32> = (0..=end_pos + 2).map(|i| ((i * 31 + 17) % 2048 + 10) as u32).collect();
    let eng = Engine::load(&model, ctx);
    eng.ensure_batch(eng.chunk);

    let run_trajectory = |use_disk: bool| -> (Vec<u64>, u64) {
        KV_DISK.store(use_disk, std::sync::atomic::Ordering::Relaxed);
        let lane = Lane::new(&eng);
        KV_DISK.store(false, std::sync::atomic::Ordering::Relaxed);
        let r = eng.on(&lane);
        r.reserve(end_pos + 4, false);
        r.set_tokens(0, &toks);
        let mut p0 = 0usize;
        while p0 < pf_len {
            let t = (pf_len - p0).min(eng.chunk);
            let cb = eng.gpu.cmd();
            r.encode_prefill(&cb, p0, t, false, false);
            cb.commit();
            crate::metal::wait_completed(&cb, "32k prefill", p0).unwrap();
            p0 += t;
        }
        let mut hashes = Vec::with_capacity(end_pos - pf_len + 1);
        for pos in pf_len..=end_pos {
            r.gen_reserve(pos);
            r.step(pos, true, false).wait(pos).unwrap();
            let lg = r.logits();
            assert!(lg.iter().all(|x| x.is_finite()), "non-finite logit at pos={pos} disk={use_disk}");
            let h = lg
                .iter()
                .fold(0xcbf29ce484222325u64, |acc, x| (acc ^ u64::from(x.to_bits())).wrapping_mul(0x100000001b3));
            hashes.push(h);
        }
        let read_bytes = r.tier_io().0;
        (hashes, read_bytes)
    };

    let (res_hashes, res_io) = run_trajectory(false);
    let (dsk_hashes, dsk_io) = run_trajectory(true);
    assert_eq!(res_io, 0);
    assert!(dsk_io > 0, "expected --kv-disk to read cold blocks across 32,756..=32,832");
    for (idx, (&hr, &hd)) in res_hashes.iter().zip(&dsk_hashes).enumerate() {
        let pos = pf_len + idx;
        assert_eq!(hd, hr, "--kv-disk logit bits diverged from resident cache at pos={pos} ({hd:016x} != {hr:016x})");
    }
}

#[test]
fn projection_segments_preserve_q8_attention_geometry() {
    let weights =
        QW { ty: T_Q8_0, k: E as u32, rows: (NH * HD) as u32, row_bytes: (E / 32 * 34) as u32, ..Default::default() };
    let seg = Engine::seg(&weights, 12, 34);
    assert_eq!((seg.wtype, seg.k, seg.nrows, seg.row_bytes), (T_Q8_0, weights.k, weights.rows, weights.row_bytes));
}

#[test]
fn prefill_chunk_requires_a_supported_positive_size() {
    assert_eq!(configured_prefill_chunk(Err(std::env::VarError::NotPresent), 16384), Ok(4096));
    assert_eq!(configured_prefill_chunk(Ok("4096".into()), 128), Ok(128));
    assert_eq!(configured_prefill_chunk(Ok("32".into()), 128), Ok(32));
    assert_eq!(configured_prefill_chunk(Ok("96".into()), 128), Ok(96));
    for bad in ["0", "1", "19", "4097", "4128", "-32", "invalid", ""] {
        assert!(configured_prefill_chunk(Ok(bad.into()), 128).is_err(), "{bad:?}");
    }
}

#[test]
fn token_writes_validate_the_whole_range_and_vocabulary() {
    assert!(validate_token_write(0, &[0, 1, 2, 3], 4, 4).is_ok());
    assert!(validate_token_write(3, &[3], 4, 4).is_ok());
    assert!(validate_token_write(4, &[], 4, 4).is_ok());
    assert!(validate_token_write(0, &[0; 5], 4, 4).is_err());
    assert!(validate_token_write(usize::MAX, &[0], 4, 4).is_err());
    assert!(validate_token_write(2, &[0, 4], 4, 4).is_err());
    assert!(validate_token_write(0, &[u32::MAX], 4, 4).is_err());
}

#[test]
fn vocabulary_must_fit_the_logits_rows_and_match_the_tokenizer() {
    assert_eq!(check_vocab_lengths(200_058, N_VOCAB_PAD, 200_058, 200_058, 200_006).unwrap(), 200_058);
    assert!(check_vocab_lengths(32, 31, 32, 32, 0).is_err());
    assert!(check_vocab_lengths(0, 32, 0, 0, 0).is_err());
    assert!(check_vocab_lengths(31, 32, 32, 32, 0).is_err());
    assert!(check_vocab_lengths(32, 32, 32, 31, 0).is_err());
    assert!(check_vocab_lengths(32, 32, 32, 32, 32).is_err());
}

#[test]
#[ignore = "requires Metal 4"]
fn router_handles_nonfinite_scores() {
    let src = format!("{}\n{}", include_str!("../kernels.metal"), include_str!("../prefill.metal"));
    let gpu = Gpu::new(&src, &["k_topk", "k_topk_b", "k_moe_topk_route3"]);
    let b = BArena::new(0, 64, true, 2, 256, 32_768);
    let pb = gpu.buffer(NEXP * 4);
    let act = gpu.buffer(b.end as usize * 4);

    for (logit_val, bias_val, want_w) in [
        (f32::NAN, 0.0f32, 0.0f32),
        (f32::INFINITY, 0.0f32, 1.0f32 / TOPK as f32),
        (f32::NEG_INFINITY, 0.0f32, 0.0f32),
        (0.0f32, f32::INFINITY, 0.0f32),
    ] {
        unsafe {
            let bias = std::slice::from_raw_parts_mut(pb.contents().as_ptr().cast::<f32>(), NEXP);
            let scores =
                std::slice::from_raw_parts_mut(act.contents().as_ptr().cast::<f32>().add(b.rlog as usize), NEXP);
            let sel =
                std::slice::from_raw_parts_mut(act.contents().as_ptr().cast::<f32>().add(b.sel as usize), 2 * TOPK);
            bias.fill(bias_val);
            scores.fill(logit_val);
            sel.fill(-1.0);
        }

        // 1. Standalone batched top-k (`k_topk_b` via real `TopkBArgs`).
        let ta = TopkBArgs { logits_off: b.rlog, bias_off: 0, sel_off: b.sel, t: 1, wscale: 1.0, pad: [0; 3] };
        let cb = gpu.cmd();
        let e = Enc::new(&cb);
        e.buf(&pb, 0, 1);
        e.buf(&act, 0, 2);
        e.bytes(&ta, 5);
        e.pso(&gpu.pso("k_topk_b"));
        e.dispatch((1, 1, 1), 32);
        e.end();
        cb.commit();
        cb.waitUntilCompleted();
        Engine::assert_cmd_ok(&cb, "router_handles_nonfinite_scores(k_topk_b)");
        let out =
            unsafe { std::slice::from_raw_parts(act.contents().as_ptr().cast::<f32>().add(b.sel as usize), 2 * TOPK) };
        for (i, &id) in out[..TOPK].iter().enumerate() {
            assert_eq!(id, i as f32, "k_topk_b id[{i}] on ({logit_val}, {bias_val})");
        }
        assert_eq!(out[TOPK..], [want_w; TOPK]);

        // 2. Fused 1-TG router (`k_moe_topk_route3` via real `TopkRoute3Args`).
        unsafe {
            std::slice::from_raw_parts_mut(act.contents().as_ptr().cast::<f32>().add(b.sel as usize), 2 * TOPK)
                .fill(-1.0);
        }
        let tra = TopkRoute3Args {
            logits_off: b.rlog,
            bias_off: 0,
            sel_off: b.sel,
            t: 1,
            wscale: 1.0,
            perm_off: b.perm,
            inv_off: b.inv,
            aw_off: b.aw,
            ind_off: b.ind,
            gu_y: (FF / 32) as u32,
            dn_y: (E / 64) as u32,
            tiles_off: b.tl,
            pad: [0; 3],
        };
        let cb2 = gpu.cmd();
        let e2 = Enc::new(&cb2);
        e2.buf(&pb, 0, 1);
        e2.buf(&act, 0, 2);
        e2.bytes(&tra, 5);
        e2.pso(&gpu.pso("k_moe_topk_route3"));
        e2.dispatch((1, 1, 1), 1024);
        e2.end();
        cb2.commit();
        cb2.waitUntilCompleted();
        Engine::assert_cmd_ok(&cb2, "router_handles_nonfinite_scores(k_moe_topk_route3)");
        let out2 =
            unsafe { std::slice::from_raw_parts(act.contents().as_ptr().cast::<f32>().add(b.sel as usize), 2 * TOPK) };
        for (i, &id) in out2[..TOPK].iter().enumerate() {
            assert_eq!(id, i as f32, "k_moe_topk_route3 id[{i}] on ({logit_val}, {bias_val})");
        }
        assert_eq!(out2[TOPK..], [want_w; TOPK]);
        let ind = unsafe { std::slice::from_raw_parts(act.contents().as_ptr().cast::<u32>().add(b.ind as usize), 8) };
        assert_eq!(ind[0], 0, "class 0 tile count must be 0 for t=1");
        assert_eq!(ind[4], TOPK as u32, "class 1 must emit 1 tile per distinct expert");
    }
}

#[test]
#[ignore = "requires Metal 4"]
fn k_attn_b_and_blk_are_split_invariant_across_sliding_window() {
    use crate::blocks::{
        key_row, BlockIndex, BlockKind, BlockPools, BlockTable, Kv, BLOCK as KV_BLOCK, CLEARED_GPU_TABLE_ENTRY,
    };

    let src = format!("{}\n{}", include_str!("../kernels.metal"), include_str!("../prefill.metal"));
    let gpu = Gpu::new(&src, &["k_attn_b", "k_attn_b_blk"]);

    let total = 1100usize; // > EXT (1024), crossing multiple 64-token blocks and expired window block 0
    let n_blks = total.div_ceil(KV_BLOCK);
    let f16 = |v: f32| -> u16 {
        let bits = v.to_bits();
        let sign = (bits >> 16) & 0x8000;
        let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
        if v == 0.0 || exp <= 0 {
            sign as u16
        } else {
            (sign | ((exp as u32) << 10) | ((bits >> 13) & 0x3ff)) as u16
        }
    };

    let pb = gpu.buffer(EXT * NREL * 4 + 256);
    let qp_len = total * NH * HD;
    let rp_len = total * NH * NREL;
    let sink_len = total * NH;
    let gate_len = total * NH * HD;
    let out_len = total * NH * HD;
    let qp_off = 0usize;
    let rp_off = qp_off + qp_len;
    let sink_off = rp_off + rp_len;
    let gate_off = sink_off + sink_len;
    let out_unsplit_off = gate_off + gate_len;
    let out_split_off = out_unsplit_off + out_len;
    let act = gpu.buffer((out_split_off + out_len) * 4);
    let kv_lin = gpu.buffer(2 * NKV * total * HD * 2);

    let mut pools = BlockPools::gpu(&gpu.dev, n_blks, 1, 2);
    let mut table = BlockTable::new(n_blks as u32).unwrap();
    for b in 0..n_blks {
        let (slot, _) = pools.window.take_free().unwrap();
        let gen = pools.window.record(slot).unwrap().generation();
        table.fill(&mut pools.window, BlockIndex::new(b as u32), slot, gen).unwrap();
    }
    let bt_buf = gpu.buffer(n_blks * 8);
    let mut host_bt = vec![CLEARED_GPU_TABLE_ENTRY; n_blks];
    table.sync_dirty_to_slice(BlockKind::Window, &pools.window, &mut host_bt).unwrap();
    assert_eq!(host_bt[0], 0, "Slot(1) of slab 0 encodes as 0, distinct from CLEARED_GPU_TABLE_ENTRY");
    assert!(host_bt.iter().all(|&w| w != CLEARED_GPU_TABLE_ENTRY));

    let mut st = 0x1234_5678_9abc_def0u64;
    let mut rnd = || -> f32 {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        ((st >> 40) as f32 / (1u64 << 24) as f32) * 1.6 - 0.8
    };

    unsafe {
        let pb_f = std::slice::from_raw_parts_mut(pb.contents().as_ptr().cast::<f32>(), EXT * NREL);
        for x in pb_f.iter_mut() {
            *x = rnd() * 0.25;
        }

        let a_f = std::slice::from_raw_parts_mut(act.contents().as_ptr().cast::<f32>(), out_split_off + out_len);
        for slot in a_f.iter_mut().take(gate_off + gate_len) {
            *slot = rnd();
        }

        let kv_h = std::slice::from_raw_parts_mut(kv_lin.contents().as_ptr().cast::<u16>(), 2 * NKV * total * HD);
        let slabs = pools.window.gpu_slabs();
        for p in 0..total {
            let blk = p / KV_BLOCK;
            let in_blk = (p % KV_BLOCK) as u32;
            let word = host_bt[blk];
            let slab_idx = (word >> 62) as usize;
            let slab_off = (word & ((1u64 << 62) - 1)) as usize;
            let slab_base = slabs[slab_idx].contents().as_ptr() as *mut u8;
            for g in 0..NKV {
                let k_blk_off = key_row(0, BlockKind::Window, 2, 0, Kv::Key, g as u32, in_blk).unwrap() as usize;
                let v_blk_off = key_row(0, BlockKind::Window, 2, 0, Kv::Value, g as u32, in_blk).unwrap() as usize;
                let k_dst = slab_base.add(slab_off + k_blk_off) as *mut u16;
                let v_dst = slab_base.add(slab_off + v_blk_off) as *mut u16;
                for d in 0..HD {
                    let hk = f16(rnd());
                    let hv = f16(rnd());
                    kv_h[(g * total + p) * HD + d] = hk;
                    kv_h[(NKV * total + g * total + p) * HD + d] = hv;
                    *k_dst.add(d) = hk;
                    *v_dst.add(d) = hv;
                }
            }
        }
    }

    let run_linear = |ranges: &[(usize, usize)], out_base: usize| {
        unsafe {
            let a_f = std::slice::from_raw_parts_mut(act.contents().as_ptr().cast::<f32>().add(out_base), out_len);
            a_f.fill(f32::NAN);
        }
        for &(p0, chunk_t) in ranges {
            let aa = AttnBArgs {
                t: chunk_t as u32,
                p0: p0 as u32,
                ring: 0,
                cap: total as u32,
                k_base: 0,
                v_base: (NKV * total * HD) as u32,
                window: EXT as u32,
                qp_off: (qp_off + p0 * NH * HD) as u32,
                rp_off: (rp_off + p0 * NH * NREL) as u32,
                sink_off: (sink_off + p0 * NH) as u32,
                gate_off: (gate_off + p0 * NH * HD) as u32,
                out_off: (out_base + p0 * NH * HD) as u32,
                relbias_w: 0,
                ghalf: 0,
                kpos0: 0,
                pad: 0,
            };
            let cb = gpu.cmd();
            let e = Enc::new(&cb);
            e.buf(&pb, 0, 1);
            e.buf(&act, 0, 2);
            e.buf(&kv_lin, 0, 3);
            e.bytes(&aa, 5);
            e.pso(&gpu.pso("k_attn_b"));
            e.dispatch((chunk_t.div_ceil(8), NKV, 1), 128);
            e.end();
            cb.commit();
            cb.waitUntilCompleted();
            Engine::assert_cmd_ok(&cb, "k_attn_b");
        }
    };

    let run_blocked = |ranges: &[(usize, usize)], out_base: usize, clear_expired: bool| {
        unsafe {
            let a_f = std::slice::from_raw_parts_mut(act.contents().as_ptr().cast::<f32>().add(out_base), out_len);
            a_f.fill(f32::NAN);
        }
        let slabs = pools.window.gpu_slabs();
        for &(p0, chunk_t) in ranges {
            let lo_win_blk = p0.saturating_sub(EXT - 1) / KV_BLOCK;
            unsafe {
                let bt_dst = std::slice::from_raw_parts_mut(bt_buf.contents().as_ptr().cast::<u64>(), n_blks);
                bt_dst.copy_from_slice(&host_bt);
                if clear_expired {
                    bt_dst[..lo_win_blk].fill(CLEARED_GPU_TABLE_ENTRY);
                }
            }
            let aa = AttnBArgs {
                t: chunk_t as u32,
                p0: p0 as u32,
                ring: 0,
                cap: 0,
                k_base: 0,
                v_base: 0,
                window: EXT as u32,
                qp_off: (qp_off + p0 * NH * HD) as u32,
                rp_off: (rp_off + p0 * NH * NREL) as u32,
                sink_off: (sink_off + p0 * NH) as u32,
                gate_off: (gate_off + p0 * NH * HD) as u32,
                out_off: (out_base + p0 * NH * HD) as u32,
                relbias_w: 0,
                ghalf: 0,
                kpos0: 0,
                pad: 0,
            };
            let cb = gpu.cmd();
            let e = Enc::new(&cb);
            e.buf(&pb, 0, 1);
            e.buf(&act, 0, 2);
            e.buf(slabs[0], 0, 3);
            e.bytes(&aa, 5);
            e.buf(&bt_buf, 0, 8);
            e.buf(slabs.get(1).copied().unwrap_or(slabs[0]), 0, 10);
            e.buf(slabs.get(2).copied().unwrap_or(slabs[0]), 0, 11);
            e.buf(slabs.get(3).copied().unwrap_or(slabs[0]), 0, 12);
            e.pso(&gpu.pso("k_attn_b_blk"));
            e.dispatch((chunk_t.div_ceil(8), NKV, 1), 128);
            e.end();
            cb.commit();
            cb.waitUntilCompleted();
            Engine::assert_cmd_ok(&cb, "k_attn_b_blk");
        }
    };

    let assert_bits_eq = |label: &str| {
        let (u, s) = unsafe {
            let base = act.contents().as_ptr().cast::<f32>();
            (
                std::slice::from_raw_parts(base.add(out_unsplit_off), out_len),
                std::slice::from_raw_parts(base.add(out_split_off), out_len),
            )
        };
        for (idx, (&a, &b)) in u.iter().zip(s.iter()).enumerate() {
            assert!(a.is_finite() && b.is_finite(), "{label}: non-finite output at {idx} ({a}, {b})");
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "{label}: bit mismatch at flat={idx} (pos={}, elem={}): unsplit={a} ({:#010x}) vs split={b} ({:#010x})",
                idx / (NH * HD),
                idx % (NH * HD),
                a.to_bits(),
                b.to_bits(),
            );
        }
    };

    // Non-32-aligned splits across the 1024-token window + expired block-0 tail [1089..1100).
    let splits_a = [(0, 23), (23, 1032), (1055, 34), (1089, 11)];
    let splits_b = [(0, 17), (17, 514), (531, 494), (1025, 62), (1087, 13)];

    run_linear(&[(0, total)], out_unsplit_off);
    run_linear(&splits_a, out_split_off);
    assert_bits_eq("k_attn_b unsplit vs splits_a");
    run_linear(&splits_b, out_split_off);
    assert_bits_eq("k_attn_b unsplit vs splits_b");

    // Blocked `k_attn_b_blk` must also match `k_attn_b` unsplit AND stay bit-identical when expired
    // window blocks (`0..lo_win_blk`) are marked `CLEARED_GPU_TABLE_ENTRY` (`u64::MAX`).
    run_blocked(&[(0, total)], out_split_off, false);
    assert_bits_eq("k_attn_b vs k_attn_b_blk unsplit");
    run_blocked(&splits_a, out_split_off, true);
    assert_bits_eq("k_attn_b vs k_attn_b_blk splits_a (expired block cleared)");
    run_blocked(&splits_b, out_split_off, true);
    assert_bits_eq("k_attn_b vs k_attn_b_blk splits_b (expired block cleared)");
}

/// Chunk 4096 keeps `min(t, MAX_SPANS)` vocabulary rows. A verify span of k=3 needs 4 of them.
/// Growing `lg` to one row per token would be 32× those rows; this layout does not.
/// fp16 path, fp16 K/V, vocab pad 201024 (`output.weight` rows of Inkling-2-Mini).
#[test]
fn chunk_4096_batch_arena_is_unchanged_for_verify_rows() {
    let b = BArena::new(0, 4096, true, 2, N_VOCAB_PAD, 32_768);
    assert_eq!(b.lg_rows, 128);
    assert_eq!(b.cap, 4096);
    let bytes = b.end as usize * 4;
    // 1_791_665_152 bytes, plus the 268_432_384-byte prefill split-partials region (`prefill_split_slots`),
    // plus the top-k scratch: 128 rows x (99 chunk partials + 1 merged) x 132 words x 4 bytes.
    assert_eq!(bytes, 2_060_097_536 + 128 * topk_row_words(N_VOCAB_PAD) * 4);
    assert_eq!(topk_row_words(N_VOCAB_PAD), 100 * 132);
    assert!(4 <= b.lg_rows as usize, "k=3 is 4 rows and must fit the existing lg");
    assert!(b.lg_rows as usize * 32 == 4096);
}

/// One image is N_SLOT × NCH × 3 floats. At k=3 the span holds 4 of them (the page's 14.64 MiB); at k=7, 8 (29.28 MiB).
#[test]
fn verify_cs_image_is_one_convolution_state() {
    let one = N_SLOT * NCH * 3 * 4;
    assert_eq!(one, 3_833_856);
    assert_eq!(one * 4, 15_335_424);
    assert_eq!(one * 8, 30_670_848);
    assert_eq!(Engine::cs_image_bytes(), one);
}

#[test]
fn shader_arg_structs_match_metal_abi_sizes() {
    assert_eq!(std::mem::size_of::<EmbedArgs>(), 8 * 4);
    assert_eq!(std::mem::size_of::<TopkCandArgs>(), 8 * 4);
    assert_eq!(std::mem::size_of::<DecodeSpanDesc>(), 16 * 4);
    assert_eq!(std::mem::align_of::<DecodeSpanDesc>(), 4);
    assert_eq!(std::mem::size_of::<EmbedDecArgs>(), 8 * 4);
    assert_eq!(std::mem::size_of::<CombineDecArgs>(), 8 * 4);
    assert_eq!(std::mem::size_of::<DecAttnGroup>(), 6 * 4);
    assert_eq!(std::mem::align_of::<DecAttnGroup>(), 4);
    assert_eq!(std::mem::size_of::<KvPrepDecArgs>(), 20 * 4);
    assert_eq!(std::mem::size_of::<AttnGrpDecArgs>(), 12 * 4);
    assert_eq!(std::mem::size_of::<PostConvDecArgs>(), 8 * 4);
    assert_eq!(std::mem::size_of::<MixJob>(), 50 * 4);
    assert_eq!(std::mem::size_of::<Seg>(), 20 * 4);
    assert_eq!(std::mem::size_of::<MvArgs>(), (8 + 12 * 20) * 4);
    assert_eq!(std::mem::size_of::<CtrlJob>(), 10 * 4);
    assert_eq!(std::mem::size_of::<CtrlArgs>(), (4 + 4 * 10) * 4);
    assert_eq!(std::mem::size_of::<AttnArgs>(), 36 * 4);
    assert_eq!(std::mem::size_of::<PreparedAttnArgs>(), 24 * 4);
    assert_eq!(std::mem::size_of::<DevCopyArgs>(), 4 * 4);
    assert_eq!(std::mem::size_of::<CombineArgs>(), 8 * 4);
    assert_eq!(std::mem::size_of::<EpiArgs>(), 8 * 4);
    assert_eq!(std::mem::size_of::<MoeArgs>(), 32 * 4);
    assert_eq!(std::mem::size_of::<GSeg>(), 12 * 4);
    assert_eq!(std::mem::size_of::<ToHalfArgs>(), 8 * 4);
    assert_eq!(std::mem::size_of::<HSeg>(), 12 * 4);
    assert_eq!(std::mem::size_of::<GemmHArgs>(), (4 + 10 * 12) * 4);
    assert_eq!(std::mem::size_of::<MoeGemmHArgs>(), 20 * 4);
    assert_eq!(std::mem::size_of::<CtrlBJob>(), 8 * 4);
    assert_eq!(std::mem::size_of::<CtrlGfJob>(), 8 * 4);
    assert_eq!(std::mem::size_of::<CtrlGfArgs>(), (4 + 4 * 8) * 4);
    assert_eq!(std::mem::size_of::<CtrlBArgs>(), (4 + 4 * 8) * 4);
    assert_eq!(std::mem::size_of::<GemmArgs>(), (4 + 10 * 12) * 4);
    assert_eq!(std::mem::size_of::<MoeGemmArgs>(), 20 * 4);
    assert_eq!(std::mem::size_of::<TopkBArgs>(), 8 * 4);
    assert_eq!(std::mem::size_of::<RouteArgs>(), 8 * 4);
    assert_eq!(std::mem::size_of::<Route3Args>(), 12 * 4);
    assert_eq!(std::mem::size_of::<TopkRoute3Args>(), 16 * 4);
    assert_eq!(std::mem::size_of::<TopkRouteDecArgs>(), 16 * 4);
    assert_eq!(std::mem::size_of::<MoeCombArgs>(), 4 * 4);
    assert_eq!(std::mem::size_of::<ConvBArgs>(), 8 * 4);
    assert_eq!(std::mem::size_of::<StateArgs>(), 8 * 4);
    assert_eq!(std::mem::size_of::<StateKeepArgs>(), 8 * 4);
    assert_eq!(std::mem::size_of::<KvPrepArgs>(), 28 * 4);
    assert_eq!(std::mem::size_of::<AttnBArgs>(), 16 * 4);
    assert_eq!(std::mem::size_of::<KvCopyArgs>(), 12 * 4);
    assert_eq!(std::mem::size_of::<ArgmaxArgs>(), 8 * 4);
    assert_eq!(std::mem::size_of::<SampArgs>(), 9 * 4);
    assert_eq!(std::mem::size_of::<LoopCdArgs>(), 8 * 4);
    assert_eq!(std::mem::size_of::<BenchArgs>(), 8 * 4);
    assert_eq!(std::mem::size_of::<TouchArgs>(), 4 * 4);

    // Verify exact field offsets of `DecodeSpanDesc` match `kernels.metal`.
    assert_eq!(std::mem::offset_of!(DecodeSpanDesc, tok_id), 0);
    assert_eq!(std::mem::offset_of!(DecodeSpanDesc, pos), 4);
    assert_eq!(std::mem::offset_of!(DecodeSpanDesc, cs_base), 8);
    assert_eq!(std::mem::offset_of!(DecodeSpanDesc, bt_full_base), 12);
    assert_eq!(std::mem::offset_of!(DecodeSpanDesc, bt_win_base), 16);
    assert_eq!(std::mem::offset_of!(DecodeSpanDesc, part_off), 20);
    assert_eq!(std::mem::offset_of!(DecodeSpanDesc, swa_nkeys), 24);
    assert_eq!(std::mem::offset_of!(DecodeSpanDesc, swa_first_pos), 28);
    assert_eq!(std::mem::offset_of!(DecodeSpanDesc, swa_kps), 32);
    assert_eq!(std::mem::offset_of!(DecodeSpanDesc, swa_nsplit), 36);
    assert_eq!(std::mem::offset_of!(DecodeSpanDesc, full_nkeys), 40);
    assert_eq!(std::mem::offset_of!(DecodeSpanDesc, full_kps), 44);
    assert_eq!(std::mem::offset_of!(DecodeSpanDesc, full_nsplit), 48);
    assert_eq!(std::mem::offset_of!(DecodeSpanDesc, full_tau), 52);
    assert_eq!(std::mem::offset_of!(DecodeSpanDesc, swa_tau), 56);
    assert_eq!(std::mem::offset_of!(DecodeSpanDesc, full_recent_start), 60);

    // Verify key field offsets across decode, prefill, sampling, and bench structs match Metal declarations.
    assert_eq!(std::mem::offset_of!(CombineArgs, part_off), 0);
    assert_eq!(std::mem::offset_of!(CombineArgs, nsplit), 4);
    assert_eq!(std::mem::offset_of!(CombineArgs, gate_off), 8);
    assert_eq!(std::mem::offset_of!(CombineArgs, out_off), 12);
    assert_eq!(std::mem::offset_of!(CombineArgs, hout), 16);
    assert_eq!(std::mem::offset_of!(CombineArgs, pad), 20);
    assert_eq!(std::mem::offset_of!(CombineDecArgs, desc_off), 0);
    assert_eq!(std::mem::offset_of!(CombineDecArgs, gate_off), 4);
    assert_eq!(std::mem::offset_of!(CombineDecArgs, out_off), 8);
    assert_eq!(std::mem::offset_of!(CombineDecArgs, swa), 12);
    assert_eq!(std::mem::offset_of!(CombineDecArgs, hout), 16);
    assert_eq!(std::mem::offset_of!(CombineDecArgs, pad), 20);
    assert_eq!(std::mem::offset_of!(DecAttnGroup, abs_sp), 0);
    assert_eq!(std::mem::offset_of!(DecAttnGroup, count), 4);
    assert_eq!(std::mem::offset_of!(DecAttnGroup, span_idx), 8);
    assert_eq!(std::mem::offset_of!(KvPrepDecArgs, desc_off), 0);
    assert_eq!(std::mem::offset_of!(KvPrepDecArgs, qp_off), 32);
    assert_eq!(std::mem::offset_of!(KvPrepDecArgs, rp_off), 36);
    assert_eq!(std::mem::offset_of!(KvPrepDecArgs, kv_cur_off), 40);
    assert_eq!(std::mem::offset_of!(KvPrepDecArgs, kdyn_off), 44);
    assert_eq!(std::mem::offset_of!(KvPrepDecArgs, vdyn_off), 48);
    assert_eq!(std::mem::offset_of!(KvPrepDecArgs, relclip_w), 64);
    assert_eq!(std::mem::offset_of!(KvPrepDecArgs, sink_off), 76);
    assert_eq!(std::mem::offset_of!(KvPrepArgs, is_full), 88);
    assert_eq!(std::mem::offset_of!(KvPrepArgs, kpos0), 92);
    assert_eq!(std::mem::offset_of!(KvPrepArgs, sink_off), 96);
    assert_eq!(std::mem::offset_of!(KvPrepArgs, slot_idx), 100);
    assert_eq!(std::mem::offset_of!(AttnGrpDecArgs, desc_off), 0);
    assert_eq!(std::mem::offset_of!(AttnGrpDecArgs, grp_off), 4);
    assert_eq!(std::mem::offset_of!(AttnGrpDecArgs, kv_cur_off), 16);
    assert_eq!(std::mem::offset_of!(AttnGrpDecArgs, kps), 32);
    assert_eq!(std::mem::offset_of!(AttnGrpDecArgs, swa), 36);
    assert_eq!(std::mem::offset_of!(PostConvDecArgs, desc_off), 0);
    assert_eq!(std::mem::offset_of!(PostConvDecArgs, cs_slot_off), 16);
    assert_eq!(std::mem::offset_of!(PostConvDecArgs, has_res), 24);
    assert_eq!(std::mem::offset_of!(PostConvDecArgs, no_state_write), 28);
    assert_eq!(std::mem::offset_of!(MoeArgs, no_state_write), 30 * 4);
    assert_eq!(std::mem::offset_of!(LoopCdArgs, logits_off), 0);
    assert_eq!(std::mem::offset_of!(LoopCdArgs, n), 4);
    assert_eq!(std::mem::offset_of!(LoopCdArgs, stride), 8);
    assert_eq!(std::mem::offset_of!(LoopCdArgs, softcap), 16);
    assert_eq!(std::mem::offset_of!(TopkBArgs, wscale), 16);
    assert_eq!(std::mem::offset_of!(TopkRoute3Args, logits_off), 0);
    assert_eq!(std::mem::offset_of!(TopkRoute3Args, bias_off), 4);
    assert_eq!(std::mem::offset_of!(TopkRoute3Args, sel_off), 8);
    assert_eq!(std::mem::offset_of!(TopkRoute3Args, t), 12);
    assert_eq!(std::mem::offset_of!(TopkRoute3Args, wscale), 16);
    assert_eq!(std::mem::offset_of!(TopkRoute3Args, perm_off), 20);
    assert_eq!(std::mem::offset_of!(TopkRoute3Args, inv_off), 24);
    assert_eq!(std::mem::offset_of!(TopkRoute3Args, aw_off), 28);
    assert_eq!(std::mem::offset_of!(TopkRoute3Args, ind_off), 32);
    assert_eq!(std::mem::offset_of!(TopkRoute3Args, gu_y), 36);
    assert_eq!(std::mem::offset_of!(TopkRoute3Args, dn_y), 40);
    assert_eq!(std::mem::offset_of!(TopkRoute3Args, tiles_off), 44);
    assert_eq!(std::mem::offset_of!(TopkRoute3Args, pad), 52);
    assert_eq!(std::mem::offset_of!(AttnBArgs, window), 24);
    assert_eq!(std::mem::offset_of!(AttnBArgs, kpos0), 56);
    assert_eq!(std::mem::offset_of!(BenchArgs, x_off), 20);
    assert_eq!(std::mem::offset_of!(TouchArgs, n16), 8);
}

#[test]
fn blocked_slab_geometry_and_decode_scratch_invariants() {
    assert_eq!(CS_STRIDE_BYTES, 3_833_856);
    assert_eq!(CS_STRIDE_BYTES % 256, 0);
    assert_eq!(BT_STRIDE_ALIGN_U64 * 8, 256);
    assert_eq!(BlockedSlab::next_cap(1), 1);
    assert_eq!(BlockedSlab::next_cap(2), 2);
    assert_eq!(BlockedSlab::next_cap(3), 4);
    assert_eq!(BlockedSlab::next_cap(8), 8);
    assert_eq!(BlockedSlab::next_cap(9), 16);
    assert_eq!(BlockedSlab::next_cap(32), 32);

    let slab = BlockedSlab::new(2048);
    assert_eq!(slab.bt_stride_u64, 2048);
    assert_eq!(slab.cs_f32_base(0), 0);
    assert_eq!(slab.cs_f32_base(31) as usize, 31 * CS_STRIDE_F32);
    assert_eq!(slab.bt_u64_base(0, false), 0);
    assert_eq!(slab.bt_u64_base(0, true), 2048);
    assert_eq!(slab.bt_u64_base(5, false), 10 * 2048);
    assert_eq!(slab.bt_u64_base(5, true), 11 * 2048);
    assert_eq!((slab.bt_u64_base(5, true) * 8) % 256, 0);

    let ar = Arena::new(MAX_SPLIT, N_VOCAB_PAD);
    let max_desc_floats = MAX_SPANS * (std::mem::size_of::<DecodeSpanDesc>() / 4);
    assert!(max_desc_floats <= ar.part as usize, "DecodeSpanDesc[{MAX_SPANS}] must fit before ar.part");
    // Batched Gumbel argmax1 partials use 512 floats per span inside `ar.part`.
    const { assert!(MAX_SPANS * 512 <= NH * MAX_SPLIT * (HD + 2)) };

    // Verify Layer 3 batched-decode extra scratch bounds for all batch sizes 1..=MAX_SPANS.
    let align64 = |x: usize| x.div_ceil(64) * 64;
    let grp_floats = std::mem::size_of::<DecAttnGroup>() / 4;
    for max_ctx in [4096usize, 131_072, 262_144] {
        let slots = split_scratch_slots(max_ctx);
        let ar_ctx = Arena::new(slots, N_VOCAB_PAD);
        for n in [1usize, 2, 8, 16, 32, 64, MAX_SPANS] {
            let extra = decode_batch_extra_floats(n, max_ctx);
            let desc = align64(n * (std::mem::size_of::<DecodeSpanDesc>() / 4));
            let kv_cur = align64(n * 2 * NKV * HD);
            let swa_g = align64(n * MAX_SWA_SPLIT * grp_floats);
            let full_g = align64(n * slots * grp_floats);
            assert_eq!(extra, desc + kv_cur + swa_g + full_g);
            assert_eq!(extra % 64, 0);
            if n > 1 {
                assert!(extra >= decode_batch_extra_floats(n - 1, max_ctx));
            }
            // Must never overlap any lane's `ar.part` when placed at `dstart + n * ar.total`.
            let lane_end = (n - 1) * ar_ctx.total as usize + ar_ctx.part as usize + NH * slots * (HD + 2);
            assert!(lane_end <= n * ar_ctx.total as usize);
        }
    }
}

#[test]
fn fixed_decode_split_grid_boundaries_and_max_ctx_scaling() {
    // SWA always anchors at 64-token block boundaries (`<= 17` splits); Full always anchors at 256-token
    // boundaries (`4` blocks), completely independent of `max_ctx` (`specs/SplitArena.tla`).
    assert_eq!(decode_split_kps(true, 4096), 64);
    assert_eq!(decode_split_kps(true, 262_144), 64);
    assert_eq!(decode_split_kps(false, 4096), 256);
    assert_eq!(decode_split_kps(false, 131_072), 256);
    assert_eq!(decode_split_kps(false, 131_136), 256);
    assert_eq!(decode_split_kps(false, 262_144), 256);

    for &pos in &[
        0usize, 1, 62, 63, 64, 65, 254, 255, 256, 257, 1022, 1023, 1024, 1025, 1086, 1087, 1088, 16_383, 16_384,
        131_071,
    ] {
        for &swa in &[true, false] {
            let (first_pos, kps, sp_lo, nsplit) = decode_split_grid(swa, pos, 131_072);
            assert!((1..=split_scratch_slots(131_072)).contains(&nsplit));
            if swa {
                assert!(nsplit <= MAX_SWA_SPLIT);
                assert_eq!(first_pos, (pos + 1).saturating_sub(EXT));
            } else {
                assert_eq!(first_pos, 0);
                assert_eq!(sp_lo, 0);
            }
            // Clipped splits partition `[first_pos, pos + 1)` exactly with no empty split and no gap.
            let mut covered = first_pos;
            for s in 0..nsplit {
                let abs_sp = sp_lo + s;
                let lo = (abs_sp * kps).max(first_pos);
                let hi = ((abs_sp + 1) * kps).min(pos + 1);
                assert!(lo < hi, "empty split at pos={pos} swa={swa} s={s}");
                assert_eq!(lo, covered);
                covered = hi;
            }
            assert_eq!(covered, pos + 1);
        }
    }
    // Specific boundary checks
    assert_eq!(decode_split_grid(true, 63, 131_072), (0, 64, 0, 1));
    assert_eq!(decode_split_grid(true, 64, 131_072), (0, 64, 0, 2));
    assert_eq!(decode_split_grid(true, 1023, 131_072), (0, 64, 0, 16));
    assert_eq!(decode_split_grid(true, 1024, 131_072), (1, 64, 0, 17));
    assert_eq!(decode_split_grid(true, 1086, 131_072), (63, 64, 0, 17));
    assert_eq!(decode_split_grid(true, 1087, 131_072), (64, 64, 1, 16));
    assert_eq!(decode_split_grid(false, 255, 131_072), (0, 256, 0, 1));
    assert_eq!(decode_split_grid(false, 256, 131_072), (0, 256, 0, 2));
    assert_eq!(decode_split_grid(false, 131_071, 131_072), (0, 256, 0, 512));
    assert_eq!(decode_split_grid(false, 262_143, 262_144), (0, 256, 0, 1024));
}

#[test]
fn grouped_decode_layout_invariants_and_boundaries() {
    use std::collections::BTreeSet;
    let check_invariants = |ranges: &[(usize, usize)],
                            kps: usize,
                            groups: &[DecAttnGroup],
                            block_entry: &dyn Fn(usize, usize) -> Option<(u32, u32)>| {
        let blks_per_split = kps / crate::blocks::BLOCK;
        let mut seen = BTreeSet::new();
        for g in groups {
            assert!(g.count >= 1 && (g.count as usize) <= DEC_GRP_MAX);
            let abs_sp = g.abs_sp as usize;
            let split_start = abs_sp * kps;
            let split_end = split_start + kps;
            let rep = g.span_idx[0] as usize;
            for u in 0..(g.count as usize) {
                let si = g.span_idx[u] as usize;
                assert!(si < ranges.len());
                assert!(seen.insert((si, abs_sp)), "duplicate (si={si}, abs_sp={abs_sp})");
                let (first_pos, pos) = ranges[si];
                assert!(abs_sp >= first_pos / kps && abs_sp <= pos / kps);
                if g.count > 1 {
                    // Grouped lanes MUST be strictly interior (no partial start, no p == pos)
                    assert!(
                        first_pos <= split_start && pos >= split_end,
                        "non-interior lane grouped at abs_sp={abs_sp}"
                    );
                    // AND MUST have identical Some((slot != 0, gen != 0)) across ALL blocks in the split.
                    for b in 0..blks_per_split {
                        let blk = abs_sp * blks_per_split + b;
                        let e_rep = block_entry(rep, blk).expect("rep entry must exist");
                        let e_cur = block_entry(si, blk).expect("cur entry must exist");
                        assert!(e_rep.0 != 0 && e_rep.1 != 0);
                        assert_eq!(e_rep, e_cur, "divergent block {blk} grouped between lane {rep} and {si}");
                    }
                }
            }
        }
        // Exact partition: every `(si, abs_sp)` in every lane's visible range appears once.
        let mut expected = BTreeSet::new();
        for (si, &(first_pos, pos)) in ranges.iter().enumerate() {
            for abs_sp in (first_pos / kps)..=(pos / kps) {
                expected.insert((si, abs_sp));
            }
        }
        assert_eq!(seen, expected);
    };

    // 1. Boundary splits: 63/64/65, 511/512/513, 1023/1024/1025 (SWA + Full)
    let boundary_positions = [63usize, 64, 65, 511, 512, 513, 1023, 1024, 1025];
    let shared_all = |_si: usize, blk: usize| Some(((blk as u32) + 1, 7u32));
    for &(swa, kps) in &[(true, 64usize), (false, 512usize)] {
        let ranges: Vec<(usize, usize)> =
            boundary_positions.iter().map(|&p| (if swa { (p + 1).saturating_sub(EXT) } else { 0 }, p)).collect();
        let grps = build_decode_groups(&ranges, kps, false, shared_all);
        check_invariants(&ranges, kps, &grps, &shared_all);
        let grps_off = build_decode_groups(&ranges, kps, true, shared_all);
        check_invariants(&ranges, kps, &grps_off, &shared_all);
        assert!(grps_off.iter().all(|g| g.count == 1));
        // For SWA at pos=1024 (first_pos=1) and pos=1025 (first_pos=2), abs_sp=0 is partial -> never grouped with pos=64..1023!
        if swa {
            for g in &grps {
                if g.abs_sp == 0 && g.count > 1 {
                    for u in 0..(g.count as usize) {
                        let si = g.span_idx[u] as usize;
                        assert!(ranges[si].0 == 0 && ranges[si].1 >= 64);
                    }
                }
            }
        }
    }

    // 2. Divergent block inside a 512-token full split (same blk0..2, divergent blk3) and stale generation!
    let ranges_div = vec![(0usize, 1200usize); 4];
    let div_blocks = |si: usize, blk: usize| -> Option<(u32, u32)> {
        match (si, blk) {
            // Split 0 (blocks 0..8): lanes 0 and 1 identical; lane 2 diverges at block 3; lane 3 has different generation at block 5!
            (0 | 1, b) if b < 8 => Some((10 + b as u32, 1)),
            (2, b) if b < 3 => Some((10 + b as u32, 1)),
            (2, b) if b < 8 => Some((100 + b as u32, 1)),
            (3, 5) => Some((15, 2)), // SAME slot 15, DIFFERENT generation 2!
            (3, b) if b < 8 => Some((10 + b as u32, 1)),
            // Split 1 (blocks 8..16): all 4 private
            (s, b) => Some((200 + (s as u32) * 32 + b as u32, 1)),
        }
    };
    let grps_div = build_decode_groups(&ranges_div, 512, false, div_blocks);
    check_invariants(&ranges_div, 512, &grps_div, &div_blocks);
    let sp0_grps: Vec<&DecAttnGroup> = grps_div.iter().filter(|g| g.abs_sp == 0).collect();
    assert_eq!(
        sp0_grps.len(),
        3,
        "only lanes 0 & 1 may group on split 0; lane 2 (blk3 diff) & lane 3 (gen diff) must be separate"
    );
    assert!(sp0_grps.iter().any(|g| g.count == 2 && g.span_idx[0] == 0 && g.span_idx[1] == 1));

    // 3. 20 lanes sharing an 8192-token (16 full splits) prefix with staggered decode positions -> G_MAX = 8 packing!
    let ranges_20: Vec<(usize, usize)> = (0..20).map(|i| (0usize, 8192 + 64 + i * 17)).collect();
    let shared_8k = |si: usize, blk: usize| -> Option<(u32, u32)> {
        if blk < 128 {
            Some((1 + blk as u32, 3)) // 8192 shared prefix tokens (128 blocks = 16 full splits)
        } else {
            Some((1000 + (si as u32) * 64 + blk as u32, 1)) // private suffix
        }
    };
    let grps_20 = build_decode_groups(&ranges_20, 512, false, shared_8k);
    check_invariants(&ranges_20, 512, &grps_20, &shared_8k);
    // Each of the 16 shared splits (0..16) splits 20 lanes into 3 groups: 8 + 8 + 4!
    for abs_sp in 0..16u32 {
        let mut counts: Vec<u32> = grps_20.iter().filter(|g| g.abs_sp == abs_sp).map(|g| g.count).collect();
        counts.sort();
        assert_eq!(counts, vec![4, 8, 8]);
    }
    // Suffix split 16 (contains pos for all 20 lanes) must be 20 singletons.
    assert_eq!(grps_20.iter().filter(|g| g.abs_sp == 16 && g.count == 1).count(), 20);
    // Total groups: 16 * 3 + 20 = 68 vs 20 * 17 = 340 ungrouped (5.0x fewer TGs!).
    assert_eq!(grps_20.len(), 68);
}

fn run_shader_compiler_validation<F4, F3>(
    mut probe_and_compile_v4: F4,
    mut probe_and_compile_v3: F3,
    full_src: &str,
    dec_src: &str,
) -> Result<&'static str, String>
where
    F4: FnMut(&str, bool) -> Result<(), String>,
    F3: FnMut(&str) -> Result<(), String>,
{
    let probe = "#include <metal_stdlib>\nkernel void probe() {}\n";
    match probe_and_compile_v4(probe, false) {
        Ok(()) => {
            probe_and_compile_v4(full_src, true)
                .map_err(|e| format!("Metal 4.0 fp16 compile failed:\n{e}"))?;
            let kv8_src = format!("#define KV8 1\n{full_src}");
            probe_and_compile_v4(&kv8_src, true)
                .map_err(|e| format!("Metal 4.0 KV8 compile failed:\n{e}"))?;
            Ok("metal4.0")
        }
        Err(e4) => match probe_and_compile_v3(probe) {
            Ok(()) => {
                probe_and_compile_v3(dec_src)
                    .map_err(|e| format!("Metal 3.1 decode kernels (fp16) compile failed:\n{e}"))?;
                let dec_kv8_src = format!("#define KV8 1\n{dec_src}");
                probe_and_compile_v3(&dec_kv8_src)
                    .map_err(|e| format!("Metal 3.1 decode kernels (KV8) compile failed:\n{e}"))?;
                Ok("metal3.1")
            }
            Err(e3) => Err(format!(
                "no Metal shader compiler ran (refusing silent pass); Metal 4.0 probe error: {e4}; Metal 3.1 probe error: {e3}"
            )),
        },
    }
}

#[test]
fn shader_validation_fails_when_no_compiler_runs() {
    let err = run_shader_compiler_validation(
        |_, _| Err("v4 unavailable".into()),
        |_| Err("v3 unavailable".into()),
        "kernel void a() {}",
        "kernel void b() {}",
    )
    .unwrap_err();
    assert!(err.contains("no Metal shader compiler ran"), "{err}");

    // Verify BOTH fp16 and KV8 variants are compiled and checked in each tier.
    let mut seen = Vec::new();
    let tier = run_shader_compiler_validation(
        |src, check_syms| {
            seen.push((src.starts_with("#define KV8 1\n"), check_syms));
            Ok(())
        },
        |_| unreachable!(),
        "full_shader_body",
        "dec_shader_body",
    )
    .unwrap();
    assert_eq!(tier, "metal4.0");
    assert_eq!(seen, vec![(false, false), (false, true), (true, true)]);
}

#[test]
#[ignore = "slow: runs in nightly unit-extras"]
fn metal_shader_declarations_and_compiler_validation() {
    use objc2_foundation::NSString;
    use objc2_metal::{MTLCompileOptions, MTLCreateSystemDefaultDevice, MTLLanguageVersion, MTLLibrary, MTLMathMode};

    let kernels_src = include_str!("../kernels.metal");
    let prefill_src = include_str!("../prefill.metal");
    let bench_src = include_str!("../bench_kernels.metal");
    let full_src = format!("{kernels_src}\n{prefill_src}\n{bench_src}");

    // Validate dead kernels have been removed and do not linger in shader sources.
    for dead in [
        "kernel void k_norm(",
        "kernel void k_ctrl_down(",
        "kernel void k_attn_blk(",
        "kernel void k_attn_blk_dec(",
        "struct NormJob",
        "struct NormArgs",
        "struct AttnBlkDecArgs",
        "template<int NR, int NSG> void kg_s(",
        "template<int BM, int BN, int NSG> void kg_d(",
        "template<int BM, int BN, int NSG> void kg_db(",
        "template<int NSG, int FUSE, int NACT> void kg_h(",
    ] {
        assert!(!full_src.contains(dead), "dead shader declaration `{dead}` must be removed");
    }

    // Validate every kernel listed in `KERNELS` is declared in the shader source.
    for &name in KERNELS {
        let decl = format!("kernel void {name}(");
        let macro_decl = name.starts_with("k_mix_b_")
            || name.starts_with("k_gemm_sg")
            || name.starts_with("k_gemm_dec_sg")
            || name.starts_with("k_moe_sg")
            || name.starts_with("k_moe_dec_sg")
            || name.starts_with("k_moe_dec_rg");
        if !macro_decl {
            assert!(full_src.contains(&decl), "missing Metal kernel declaration `{decl}`");
        }
    }
    for s in [
        "struct DecodeSpanDesc",
        "struct EmbedDecArgs",
        "struct CombineArgs",
        "struct CombineDecArgs",
        "struct PreparedAttnArgs",
        "struct DecAttnGroup",
        "struct KvPrepDecArgs",
        "struct AttnGrpDecArgs",
        "struct PostConvDecArgs",
        "struct TopkRoute3Args",
        "struct TopkRouteDecArgs",
        "struct LoopCdArgs",
        "mem_flags::mem_device | mem_flags::mem_threadgroup",
        "#define KV_CLEARED_ENTRY (~0UL)",
        "kernel void k_embed_dec(",
        "kernel void k_kvprep_dec(",
        "kernel void k_attn_dec_solo(",
        "kernel void k_attn_grp_dec(",
        "kernel void k_attn_combine_dec(",
        "kernel void k_attn_fixed_b(",
        "kernel void k_attn_fixed_b_blk(",
        "kernel void k_attn_fixed_combine(",
        "kernel void k_postconv_state_dec(",
        "kernel void k_moe_topk_route3(",
        "kernel void k_moe_topk_route_dec(",
        "kernel void k_gemm_bf16_dec(",
        "kernel void k_loopcd_blend(",
    ] {
        assert!(full_src.contains(s), "missing expected Metal declaration `{s}`");
    }

    let stripped_kernels = kernels_src
        .replace("#include <metal_tensor>\n", "")
        .replace("#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n", "");
    let topk_route_start = prefill_src.find("struct TopkRoute3Args").expect("TopkRoute3Args in prefill.metal");
    let topk_route_end = prefill_src[topk_route_start..]
        .find("\n// ---- expert sum per token")
        .map(|rel| topk_route_start + rel)
        .unwrap_or(prefill_src.len());
    let postconv_start = prefill_src.find("struct PostConvDecArgs").expect("PostConvDecArgs in prefill.metal");
    let postconv_end = prefill_src[postconv_start..]
        .find("\n// ---- per-position conv state")
        .map(|rel| postconv_start + rel)
        .unwrap_or(prefill_src.len());
    let dec_src = format!(
        "{stripped_kernels}\n#define NTC 2\n{}\n{}\n",
        &prefill_src[topk_route_start..topk_route_end],
        &prefill_src[postconv_start..postconv_end],
    );

    let bench_kernels_live = [
        "k_layout_sg",
        "k_layout_att",
        "kb_dev_2_2",
        "kb_dev_2_4",
        "kb_dev_4_2",
        "kb_dev_4_4",
        "kb_dev_8_2",
        "kb_dev_1_4",
        "kb_blk_2_4",
        "kb_blk_4_4",
        "kb_blk_8_2",
        "kb_blk_4_8",
        "kd_dev_4_4",
        "kd_dev_2_4",
        "kd_tg_2_8",
        "kd_dev_1_4",
        "kd_dev_2_2",
        "kd_dev_1_8",
        "kd_dev_2_8",
        "kd_dev_1_2",
        "kg_iso0_3",
        "kg_iso2_3",
        "kgb_64_128_8",
        "kgb_64_64_4",
        "kgs_64_128_8",
        "kgs_64_64_4",
        "kgs_64_32_4",
        "kgs_64_96_6",
        "kgs_64_112_7",
        "kgs_64_192_12",
        "kgs_64_256_16",
        "kgsg_4",
        "kgsg_8",
        "kgsg_16",
        "kgsgf0_4",
        "kgsgf0_8",
        "kgsgf0_16",
        "kgmode_0_0",
        "kgmode_1_0",
        "kgmode_0_1",
        "kgmode_1_1",
        "kgpeak_8_0",
        "kgpeak_8_32",
        "kgpeak_8_128",
        "kgpeak_8_576",
        "kgpeak_1_0",
        "kgpeak_4_0",
    ];

    if let Some(dev) = MTLCreateSystemDefaultDevice() {
        // Primary path: compile in-memory via Metal's API (zero temp files, zero subprocesses)
        // and verify every symbol in `KERNELS` + live `bench_kernels.metal` entry points resolves.
        let compile_in_mem = |ver: MTLLanguageVersion, src: &str, check_all: bool| -> Result<(), String> {
            let opts = MTLCompileOptions::new();
            opts.setMathMode(MTLMathMode::Fast);
            opts.setLanguageVersion(ver);
            let lib = dev
                .newLibraryWithSource_options_error(&NSString::from_str(src), Some(&opts))
                .map_err(|e| e.localizedDescription().to_string())?;
            if check_all {
                for &name in KERNELS.iter().chain(bench_kernels_live.iter()) {
                    if lib.newFunctionWithName(&NSString::from_str(name)).is_none() {
                        return Err(format!("compiled MTLLibrary missing kernel function `{name}`"));
                    }
                }
                for cls in 0..NTC {
                    for wtype in [T_Q4_K, T_Q8_0, T_Q5_0, T_NV4, T_MX8] {
                        for situ in [false, true] {
                            let name = moe_sg_kernel_for(cls, wtype, situ, false);
                            if lib.newFunctionWithName(&NSString::from_str(name)).is_none() {
                                return Err(format!("compiled MTLLibrary missing kernel function `{name}`"));
                            }
                        }
                    }
                }
            }
            Ok(())
        };
        run_shader_compiler_validation(
            |src, check_all| compile_in_mem(MTLLanguageVersion::Version4_0, src, check_all),
            |src| compile_in_mem(MTLLanguageVersion::Version3_2, src, false),
            &full_src,
            &dec_src,
        )
        .unwrap_or_else(|e| panic!("{e}"));
        let kv4_full_src = format!("#define KV4 1\n#define KV4_DC_OFF 256u\n{full_src}");
        compile_in_mem(MTLLanguageVersion::Version4_0, &kv4_full_src, true)
            .unwrap_or_else(|e| panic!("Metal 4.0 KV4 compile failed:\n{e}"));
        let kv8_full_src = format!("#define KV8 1\n{full_src}");
        compile_in_mem(MTLLanguageVersion::Version4_0, &kv8_full_src, true)
            .unwrap_or_else(|e| panic!("Metal 4.0 KV8 compile failed:\n{e}"));

        // Verify the non-MPP Metal 3.2 shader path (`#define NO_MPP 1`, used on Apple M3 Ultra and `--no-mpp`)
        // compiles cleanly and exposes every kernel in `KERNELS_NON_MPP`.
        let non_mpp_src = format!("#define NO_MPP 1\n{full_src}");
        let non_mpp_kv8_src = format!("#define KV8 1\n#define NO_MPP 1\n{full_src}");
        let non_mpp_kv4_src = format!("#define KV4 1\n#define KV4_DC_OFF 256u\n#define NO_MPP 1\n{full_src}");
        for (variant, kv_mode, full_stride, src) in [
            ("fp16", crate::blocks::KvMode::Fp16, crate::blocks::KvMode::Fp16.stride_bytes(crate::blocks::BlockKind::Full), non_mpp_src.as_str()),
            ("kv8", crate::blocks::KvMode::Kv8, crate::blocks::KvMode::Kv8.stride_bytes(crate::blocks::BlockKind::Full), non_mpp_kv8_src.as_str()),
            ("kv4", crate::blocks::KvMode::Kv4, crate::blocks::KvMode::Kv4.stride_bytes(crate::blocks::BlockKind::Full), non_mpp_kv4_src.as_str()),
        ] {
            let opts = MTLCompileOptions::new();
            opts.setMathMode(MTLMathMode::Fast);
            opts.setLanguageVersion(MTLLanguageVersion::Version3_2);
            let lib = dev
                .newLibraryWithSource_options_error(&NSString::from_str(src), Some(&opts))
                .unwrap_or_else(|e| panic!("Metal 3.2 NO_MPP {variant} compile failed:\n{}", e.localizedDescription()));
            for &name in KERNELS_NON_MPP {
                assert!(
                    lib.newFunctionWithName(&NSString::from_str(name)).is_some(),
                    "Metal 3.2 NO_MPP {variant} missing kernel `{name}`"
                );
            }

            // Live Metal GPU execution of `k_score_full_sketch_dec_wide` across:
            //   (a) arbitrary random sketches at `4,096` blocks (`4K` scorer == `wide` scorer bit-for-bit on GPU), and
            //   (b) `8,192` (`512K`), `16,384` (`1M`), and `32,768` (`2M`) blocks with multi-chunk ties vs `select_sparse_topk_cpu`!
            use objc2_metal::{
                MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue, MTLComputeCommandEncoder, MTLDevice,
                MTLResourceOptions, MTLSize,
            };
            let fn_4k = lib.newFunctionWithName(&NSString::from_str("k_score_full_sketch_dec")).unwrap();
            let fn_wide = lib.newFunctionWithName(&NSString::from_str("k_score_full_sketch_dec_wide")).unwrap();
            let pso_4k = dev.newComputePipelineStateWithFunction_error(&fn_4k).unwrap();
            let pso_wide = dev.newComputePipelineStateWithFunction_error(&fn_wide).unwrap();
            let queue = dev.newCommandQueue().unwrap();

            let n_slots = 128usize;
            let act_floats = 4096usize;
            let act_buf = dev
                .newBufferWithLength_options(act_floats * 4, MTLResourceOptions::StorageModeShared)
                .unwrap();
            let bt_buf = dev
                .newBufferWithLength_options(crate::blocks::SPARSE_MAX_BLKS * 8, MTLResourceOptions::StorageModeShared)
                .unwrap();
            let sk_buf = dev
                .newBufferWithLength_options(n_slots * crate::blocks::FULL_SKETCH_BYTES, MTLResourceOptions::StorageModeShared)
                .unwrap();
            let sp_u32s = 256 + crate::blocks::FULL_PASSES * NKV * 1024;
            let sp_buf = dev
                .newBufferWithLength_options(sp_u32s * 4, MTLResourceOptions::StorageModeShared)
                .unwrap();

            // Populate `ACT` (`qp` at 0, `sink` at `NH * HD = 3072`) with exact dyadic FP32 values.
            let act_slice = unsafe {
                std::slice::from_raw_parts_mut(act_buf.contents().as_ptr() as *mut f32, act_floats)
            };
            act_slice.fill(0.0);
            for h in 0..NH {
                // Single non-zero coordinate per head (`d = h % HD`) so both WHT and direct KV4 dot products are exact!
                act_slice[h * HD + (h % HD)] = 1.0;
                act_slice[NH * HD + h] = -64.0;
            }
            let sk_slice = unsafe {
                std::slice::from_raw_parts_mut(
                    sk_buf.contents().as_ptr() as *mut u8,
                    n_slots * crate::blocks::FULL_SKETCH_BYTES,
                )
            };
            sk_slice.fill(0xAA); // `0xAA` => q2=2 => `+0.5` in every coordinate (`> 0`)!
            for s in 0..n_slots {
                for p in 0..crate::blocks::FULL_PASSES {
                    for g in 0..NKV {
                        let off = crate::blocks::sparse_sketch_byte_offset(s as u32, p as u32, g as u32).unwrap();
                        // Distinct dyadic scale across `0..32` (`4` slots per scale => ~1,024 exact ties across `32,768` blocks!).
                        let sc_val = (((s * 7 + g * 3 + p) % 32) as f32 + 1.0) * 0.25;
                        let sc_bits = crate::blocks::f32_to_f16_bits(sc_val).to_le_bytes();
                        for sb in 0..8 {
                            sk_slice[off + 256 + sb * 2] = sc_bits[0];
                            sk_slice[off + 256 + sb * 2 + 1] = sc_bits[1];
                        }
                    }
                }
            }
            let bt_slice = unsafe {
                std::slice::from_raw_parts_mut(
                    bt_buf.contents().as_ptr() as *mut u64,
                    crate::blocks::SPARSE_MAX_BLKS,
                )
            };
            for (b, slot_word) in bt_slice.iter_mut().enumerate() {
                let s = (b * 73 + (b >> 8) * 19 + 5) % n_slots;
                *slot_word = (s as u64) * full_stride;
            }

            for &(total_blks, topk, anchors) in &[
                (4_096usize, 128usize, 16usize),
                (8_192usize, 128usize, 16usize),
                (16_384usize, 128usize, 16usize),
                (32_768usize, 128usize, 16usize),
                (32_768usize, 512usize, 4usize),
            ] {
                let recent_start = total_blks - SPARSE_RECENT_BLOCKS;
                let n_far = recent_start - anchors;
                let total_sel = anchors + topk + SPARSE_RECENT_BLOCKS;
                let pass_idx = 3u32;
                let pass_sel_stride = (NKV * total_sel) as u32;
                let sel_u32_base = 64u32;
                let sp_slice = unsafe {
                    std::slice::from_raw_parts_mut(sp_buf.contents().as_ptr() as *mut u32, sp_u32s)
                };
                sp_slice.fill(0xFFFF_FFFF);
                let task = SparseDecTask {
                    span_idx: 0,
                    pos: (total_blks * crate::blocks::BLOCK - 1) as u32,
                    bt_full_base: 0,
                    anchor_blks: anchors as u32,
                    far_start_blk: anchors as u32,
                    n_far_blks: n_far as u32,
                    recent_start_blk: recent_start as u32,
                    total_blks: total_blks as u32,
                    top_k: topk as u32,
                    total_sel_blks: total_sel as u32,
                    blks_per_split: total_sel.div_ceil(32) as u32,
                    nsplit: 32,
                    sel_out_base: 0,
                    qp_off: 0,
                    rp_off: 0,
                    sink_off: (NH * HD) as u32,
                    kv_cur_off: 0,
                    part_off: 0,
                    kv_cap: 0,
                    flags: 0,
                };
                unsafe {
                    *(sp_buf.contents().as_ptr() as *mut SparseDecTask) = task;
                }
                let args = ScoreFullSketchArgs {
                    pass_idx,
                    slots_per_slab: 65_536,
                    n_tasks: 1,
                    is_paged: 1,
                    tasks_u32_off: 0,
                    sel_u32_base,
                    pass_sel_stride,
                    pad0: 0,
                };

                let run_pso = |pso: &objc2::rc::Retained<objc2::runtime::ProtocolObject<dyn objc2_metal::MTLComputePipelineState>>| -> Vec<Vec<u32>> {
                    let sp_mut = unsafe {
                        std::slice::from_raw_parts_mut(sp_buf.contents().as_ptr() as *mut u32, sp_u32s)
                    };
                    sp_mut[sel_u32_base as usize..].fill(0xFFFF_FFFF);
                    let cb = queue.commandBuffer().unwrap();
                    let enc = cb.computeCommandEncoder().unwrap();
                    enc.setComputePipelineState(pso);
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(&act_buf), 0, 2);
                        enc.setBytes_length_atIndex(
                            std::ptr::NonNull::new(&args as *const ScoreFullSketchArgs as *mut std::ffi::c_void).unwrap(),
                            std::mem::size_of::<ScoreFullSketchArgs>(),
                            5,
                        );
                        enc.setBuffer_offset_atIndex(Some(&bt_buf), 0, 8);
                        enc.setBuffer_offset_atIndex(Some(&sk_buf), 0, 13);
                        enc.setBuffer_offset_atIndex(Some(&sp_buf), 0, 14);
                    }
                    enc.dispatchThreadgroups_threadsPerThreadgroup(
                        MTLSize { width: NKV, height: 1, depth: 1 },
                        MTLSize { width: 256, height: 1, depth: 1 },
                    );
                    enc.endEncoding();
                    cb.commit();
                    cb.waitUntilCompleted();
                    Engine::assert_cmd_ok(&cb, "k_score_full_sketch_dec_wide test");
                    let sp_ro = unsafe {
                        std::slice::from_raw_parts(sp_buf.contents().as_ptr() as *const u32, sp_u32s)
                    };
                    let base = sel_u32_base as usize + pass_idx as usize * pass_sel_stride as usize;
                    (0..NKV)
                        .map(|g| sp_ro[base + g * total_sel..base + (g + 1) * total_sel].to_vec())
                        .collect()
                };

                let gpu_wide = run_pso(&pso_wide);
                if total_blks == 4_096 {
                    let gpu_4k = run_pso(&pso_4k);
                    assert_eq!(
                        gpu_wide, gpu_4k,
                        "GPU wide vs 4K scorer mismatch at 4096 blocks ({variant})"
                    );
                }

                // Compare every KV head `g` against `score_wht2_head_sketch_mode_cpu` + `select_sparse_topk_cpu`!
                for (g, got_sel) in gpu_wide.iter().enumerate() {
                    let mut qp = [[0.0f32; HD]; 3];
                    for (h, qrow) in qp.iter_mut().enumerate() {
                        let head = g * 3 + h;
                        qrow[head % HD] = 1.0;
                    }
                    let sink = [-64.0f32; 3];
                    let slot_scores: Vec<f32> = (0..n_slots)
                        .map(|s| {
                            let off = crate::blocks::sparse_sketch_byte_offset(s as u32, pass_idx, g as u32).unwrap();
                            let hs = &sk_slice[off..off + crate::blocks::WHT2_HEAD_SKETCH_BYTES];
                            crate::blocks::score_wht2_head_sketch_mode_cpu(hs, kv_mode, pass_idx, g as u32, &qp, &sink)
                        })
                        .collect();
                    let far_scores: Vec<f32> = (anchors..recent_start)
                        .map(|b| slot_scores[(bt_slice[b] / full_stride) as usize])
                        .collect();
                    let want_cpu = crate::blocks::select_sparse_topk_cpu(
                        anchors,
                        anchors,
                        recent_start,
                        total_blks,
                        topk,
                        &far_scores,
                    );
                    assert_eq!(
                        got_sel, &want_cpu,
                        "GPU k_score_full_sketch_dec_wide != CPU select_sparse_topk_cpu ({variant}, total_blks={total_blks}, topk={topk}, g={g})"
                    );
                }
            }
        }
    } else {
        // Headless fallback when no `MTLDevice` exists: stay strictly inside `./target/shader-check`.
        let work_dir = std::path::Path::new("target").join(format!("shader-check-{}", std::process::id()));
        std::fs::create_dir_all(&work_dir).expect("create ./target/shader-check dir");
        let seq = Cell::new(0usize);
        let compile_xcrun = |std_flag: &str, src: &str| -> Result<(), String> {
            let id = seq.get() + 1;
            seq.set(id);
            let tmp_in = work_dir.join(format!("s_{id}.metal"));
            let tmp_out = work_dir.join(format!("s_{id}.air"));
            std::fs::write(&tmp_in, src).map_err(|e| format!("write {}: {e}", tmp_in.display()))?;
            let res = std::process::Command::new("xcrun")
                .args(["-sdk", "macosx", "metal", std_flag, "-ffast-math", "-c"])
                .arg(&tmp_in)
                .arg("-o")
                .arg(&tmp_out)
                .output();
            let _ = std::fs::remove_file(&tmp_in);
            let _ = std::fs::remove_file(&tmp_out);
            match res {
                Ok(out) if out.status.success() => Ok(()),
                Ok(out) => Err(String::from_utf8_lossy(&out.stderr).into_owned()),
                Err(e) => Err(format!("spawn xcrun: {e}")),
            }
        };
        let res = run_shader_compiler_validation(
            |src, _| compile_xcrun("-std=metal4.0", src),
            |src| compile_xcrun("-std=metal3.1", src),
            &full_src,
            &dec_src,
        );
        let non_mpp_src = format!("#define NO_MPP 1\n{full_src}");
        compile_xcrun("-std=metal3.1", &non_mpp_src)
            .unwrap_or_else(|e| panic!("Metal 3.1 NO_MPP compile failed:\n{e}"));
        let _ = std::fs::remove_dir_all(&work_dir);
        res.unwrap_or_else(|e| panic!("{e}"));
    }
}

#[test]
fn step_input_rejects_duplicate_lanes_and_zero_ink_splits() {
    assert!(check_distinct_lane_ptrs(&[]).is_err());
    assert!(check_distinct_lane_ptrs(&[0x1000]).is_ok());
    assert!(check_distinct_lane_ptrs(&[0x1000, 0x2000, 0x3000]).is_ok());
    let dup_err = check_distinct_lane_ptrs(&[0x1000, 0x2000, 0x1000]).unwrap_err();
    assert!(dup_err.contains("spans 0 and 2 name the same lane"), "{dup_err}");
    let too_many: Vec<usize> = (1..=MAX_SPANS + 1).collect();
    assert!(check_distinct_lane_ptrs(&too_many).is_err());

    assert_eq!(configured_split_target(Err(std::env::VarError::NotPresent)), Ok(8));
    assert_eq!(configured_split_target(Ok("1".into())), Ok(1));
    assert_eq!(configured_split_target(Ok("256".into())), Ok(256));
    for bad in ["0", "257", "-1", "", "nan", "1,2"] {
        assert!(configured_split_target(Ok(bad.into())).is_err(), "INK_SPLITS={bad:?} must be refused");
    }
}

#[test]
fn prefill_scratch_zero_range_excludes_logits_and_skips_unread_span_lmhead() {
    for &(lean, kvb) in &[(true, 2usize), (false, 2), (true, 1)] {
        let b = BArena::new(0, 4096, lean, kvb, N_VOCAB_PAD, 32_768);
        let [start, count] = prefill_scratch_zero_range(&b);
        assert_eq!(start, b.sk);
        assert_eq!(start + count, b.lg, "k_zero must stop at b.lg and never clear vocabulary logits rows");
        assert!(b.lg + b.lg_rows * (N_VOCAB_PAD as u32) <= b.perm);
        assert!(count < b.perm - b.sk, "zero range must be strictly smaller than old [b.sk, b.perm)");
    }
    assert!(prefill_span_reads_logits(true, None, 0));
    assert!(!prefill_span_reads_logits(false, None, 0));
    let mask = [false, true, false, true];
    assert!(!prefill_span_reads_logits(true, Some(&mask), 0));
    assert!(prefill_span_reads_logits(true, Some(&mask), 1));
    assert!(!prefill_span_reads_logits(true, Some(&mask), 2));
    assert!(prefill_span_reads_logits(true, Some(&mask), 3));
    assert!(!prefill_span_reads_logits(false, Some(&mask), 1));
}

#[test]
fn validate_lane_block_span_checks_interior_blocks_in_all_profiles() {
    use crate::blocks::{BlockIndex, BlockKind, BlockPools, BlockTable, CLEARED_GPU_TABLE_ENTRY};

    let mut pools = BlockPools::new(8);
    let mut table = BlockTable::new(8).unwrap();
    for b in 0..4u32 {
        let (wf, _) = pools.full.take_free().unwrap();
        let gf = pools.full.record(wf).unwrap().generation();
        table.fill(&mut pools.full, BlockIndex::new(b), wf, gf).unwrap();
        let (ww, _) = pools.window.take_free().unwrap();
        let gw = pools.window.record(ww).unwrap().generation();
        table.fill(&mut pools.window, BlockIndex::new(b), ww, gw).unwrap();
    }
    // First slot in slab 0 encodes as 0, strictly distinct from CLEARED_GPU_TABLE_ENTRY (`u64::MAX`).
    let first_entry = table.get(BlockKind::Full, BlockIndex::new(0)).unwrap().unwrap();
    assert_eq!(pools.full.gpu_table_entry(first_entry).unwrap(), 0);
    assert_ne!(0, CLEARED_GPU_TABLE_ENTRY);

    // Valid 4-block span [0, 256) passes.
    assert!(validate_lane_block_span(&table, &pools, 0, 256).is_ok());

    // Clear ONLY interior block 2 (endpoints 0 and 3 remain valid!) -> MUST fail in both debug and release builds!
    table.clear_kind_entry(&mut pools.full, BlockIndex::new(2)).unwrap();
    let err = validate_lane_block_span(&table, &pools, 0, 256).unwrap_err();
    assert!(err.contains("missing required Full block 2"), "{err}");

    // Restore block 2, then recycle interior Window block 1 so a stale table clone still holds gen 1 while endpoints 0 & 3 stay live!
    let (wf2, _) = pools.full.take_free().unwrap();
    let gf2 = pools.full.record(wf2).unwrap().generation();
    table.fill(&mut pools.full, BlockIndex::new(2), wf2, gf2).unwrap();
    assert!(validate_lane_block_span(&table, &pools, 0, 256).is_ok());

    let stale_table = table.clone();
    let win1 = table.get(BlockKind::Window, BlockIndex::new(1)).unwrap().unwrap();
    table.clear_kind_entry(&mut pools.window, BlockIndex::new(1)).unwrap();
    pools.window.take(win1.slot()).unwrap();
    let stale_err = validate_lane_block_span(&stale_table, &pools, 0, 256).unwrap_err();
    assert!(stale_err.contains("Window block 1 entry invalid"), "{stale_err}");
}

#[test]
fn dspark_wide_verify_prune_and_sync_preserves_window_blocks_across_all_boundaries_and_n_keep() {
    use crate::blocks::{BlockKind, BlockPools, BlockTable, BLOCK as KV_BLOCK, CLEARED_GPU_TABLE_ENTRY};
    use crate::serve::block_cache::{LaneBlockState, ServeBlockCache};

    const N_LANES: usize = 32;
    const K: usize = 3;
    const VERIFY_ROWS: usize = N_LANES * (1 + K); // 128 == MAX_SPANS actual dispatch limit
    const { assert!(VERIFY_ROWS <= MAX_SPANS) };
    const N_BLOCKS: u32 = 32; // 2,048 positions

    // 1. Exhaustive boundary sweep across all n_keep in [0, 1, 2, 3, K + 1] and every offset p0 in 1020..1800
    // (including 1086/1087, 1723..1727, etc., where p0 + n_keep == 1023 + 64 * (b + 1)) using records-only metadata pools.
    for n_keep in [0usize, 1, 2, 3, K + 1] {
        for p0 in (1020usize..1160).chain(1720..1792) {
            let mut pools = BlockPools::records_only(128);
            let mut cache = ServeBlockCache::new();
            let mut tbl = BlockTable::new(N_BLOCKS).unwrap();
            let mut state = LaneBlockState::default();
            let mut full_gpu = vec![CLEARED_GPU_TABLE_ENTRY; N_BLOCKS as usize];
            let mut win_gpu = vec![CLEARED_GPU_TABLE_ENTRY; N_BLOCKS as usize];

            // Prefill [0, p0) cleanly through ServeBlockCache + pre-step sync.
            cache.ensure_span_blocks(&mut pools, &mut tbl, 0, p0).unwrap();
            sync_span_table_slices(&mut tbl, &pools, 0, p0, &mut full_gpu, &mut win_gpu).unwrap();
            let toks: Vec<u32> = (0..p0 as u32).collect();
            cache.finish_prefill_span(&mut pools, &mut tbl, &mut state, &toks, 0, p0, || vec![0u8; 16]);

            // Allocate and sync verify span [p0, p0 + 1 + K), then finalize via the shared production helper.
            let alloc = cache.ensure_span_blocks_tracking(&mut pools, &mut tbl, p0, 1 + K).unwrap();
            sync_span_table_slices(&mut tbl, &pools, p0, 1 + K, &mut full_gpu, &mut win_gpu).unwrap();
            let fin = cache
                .finish_verify_span_to_slices(
                    &mut pools,
                    &mut tbl,
                    &mut state,
                    &alloc,
                    p0,
                    n_keep,
                    &mut full_gpu,
                    &mut win_gpu,
                )
                .unwrap_or_else(|e| panic!("post-verify finalize failed at p0={p0} n_keep={n_keep}: {e}"));
            let committed = fin.committed_len;

            // GPU shadow table must have no dangling non-CLEARED word where BlockTable cleared an entry.
            for b in 0..N_BLOCKS {
                let bi = crate::blocks::BlockIndex::new(b);
                if tbl.get(BlockKind::Full, bi).unwrap().is_none() {
                    assert_eq!(full_gpu[b as usize], CLEARED_GPU_TABLE_ENTRY, "dangling Full GPU entry at block {b}");
                }
                if tbl.get(BlockKind::Window, bi).unwrap().is_none() {
                    assert_eq!(win_gpu[b as usize], CLEARED_GPU_TABLE_ENTRY, "dangling Window GPU entry at block {b}");
                }
            }

            // Subsequent 1-token decode at `committed` must find every required Full and Window block resident!
            cache.ensure_span_blocks(&mut pools, &mut tbl, committed, 1).unwrap();
            sync_span_table_slices(&mut tbl, &pools, committed, 1, &mut full_gpu, &mut win_gpu)
                .unwrap_or_else(|e| panic!("next decode failed after p0={p0} n_keep={n_keep} committed={committed}: {e}"));
        }
    }

    // 2. Max-width 32-lane (32 * 4 = 128 == MAX_SPANS) simultaneous verify + decode step on records-only metadata pools.
    let mut pools = BlockPools::records_only(2048);
    let mut cache = ServeBlockCache::new();
    struct WideVerifyLane {
        tbl: BlockTable,
        st: LaneBlockState,
        fg: Vec<u64>,
        wg: Vec<u64>,
        p0: usize,
    }
    let mut lanes: Vec<WideVerifyLane> = (0..N_LANES)
        .map(|i| {
            let p0 = 1712 + i; // 32 spans 1712..1744 straddle 1723..1728 boundary within 128-row dispatch cap!
            let mut tbl = BlockTable::new(N_BLOCKS).unwrap();
            let mut st = LaneBlockState::default();
            let mut fg = vec![CLEARED_GPU_TABLE_ENTRY; N_BLOCKS as usize];
            let mut wg = vec![CLEARED_GPU_TABLE_ENTRY; N_BLOCKS as usize];
            cache.ensure_span_blocks(&mut pools, &mut tbl, 0, p0).unwrap();
            sync_span_table_slices(&mut tbl, &pools, 0, p0, &mut fg, &mut wg).unwrap();
            let toks: Vec<u32> = (0..p0 as u32).map(|x| x + (i as u32) * 10_000).collect();
            cache.finish_prefill_span(&mut pools, &mut tbl, &mut st, &toks, 0, p0, || vec![0u8; 16]);
            assert!((p0 / KV_BLOCK) <= N_BLOCKS as usize);
            WideVerifyLane { tbl, st, fg, wg, p0 }
        })
        .collect();

    let mut allocs = Vec::with_capacity(N_LANES);
    for l in &mut lanes {
        let alloc = cache.ensure_span_blocks_tracking(&mut pools, &mut l.tbl, l.p0, 1 + K).unwrap();
        sync_span_table_slices(&mut l.tbl, &pools, l.p0, 1 + K, &mut l.fg, &mut l.wg).unwrap();
        allocs.push(alloc);
    }
    for (idx, (l, alloc)) in lanes.iter_mut().zip(allocs).enumerate() {
        let n_keep = 1 + (idx % (1 + K)); // exercises n_keep = 1, 2, 3, 4 simultaneously across all 32 lanes
        let fin = cache
            .finish_verify_span_to_slices(&mut pools, &mut l.tbl, &mut l.st, &alloc, l.p0, n_keep, &mut l.fg, &mut l.wg)
            .unwrap();
        l.p0 = fin.committed_len;
    }
    for l in &mut lanes {
        cache.ensure_span_blocks(&mut pools, &mut l.tbl, l.p0, 1).unwrap();
        sync_span_table_slices(&mut l.tbl, &pools, l.p0, 1, &mut l.fg, &mut l.wg).unwrap();
    }

    // 3. Negative control: clearing a STILL-REQUIRED Window block (>= first_live_window_block_at(1727) = 11)
    // MUST be rejected by `sync_committed_table_slices`.
    {
        let l = &mut lanes[0];
        let req_win = crate::blocks::first_live_window_block_at(l.p0, EXT, KV_BLOCK) as u32;
        l.tbl.clear_kind_entry(&mut pools.window, crate::blocks::BlockIndex::new(req_win)).unwrap();
        let err = sync_committed_table_slices(&mut l.tbl, &pools, l.p0, &mut l.fg, &mut l.wg).unwrap_err();
        assert!(err.contains(&format!("missing required Window block {req_win}")), "unexpected error: {err}");
    }
}

#[test]
fn engine_slice_bounds_and_refcell_borrow_lifetime_guard() {
    assert_eq!(checked_byte_end(0, 4, 4, 16, "t"), Ok(16));
    assert!(checked_byte_end(1, 4, 4, 16, "t").is_err());
    assert!(checked_byte_end(usize::MAX, 1, 4, 16, "t").is_err());
    assert!(checked_byte_end(0, (usize::MAX / 4) + 1, 4, usize::MAX, "t").is_err());

    if let Some(dev) = objc2_metal::MTLCreateSystemDefaultDevice() {
        use objc2_metal::{MTLDevice, MTLResourceOptions};
        let buf = dev.newBufferWithLength_options(64, MTLResourceOptions::StorageModeShared).unwrap();
        unsafe {
            let s = std::slice::from_raw_parts_mut(buf.contents().as_ptr().cast::<f32>(), 16);
            for (i, v) in s.iter_mut().enumerate() {
                *v = (i + 1) as f32;
            }
        }
        let cell = RefCell::new(buf);
        {
            let view = borrow_buf_slice::<f32>(&cell, 4, 8, "test_slice");
            assert_eq!(&*view, &[5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0]);
            // While `Ref<'_, [f32]>` is alive, any mutable reallocation (`ensure_batch` / `release_batch` / `ensure_dbatch`)
            // cannot mutably borrow `cell`, preventing dangling slice references structurally.
            assert!(cell.try_borrow_mut().is_err());
        }
        assert!(cell.try_borrow_mut().is_ok());
    }
}

#[test]
fn loopcd_weak_buffer_sizing_and_budget_accounting() {
    assert_eq!(Engine::loopcd_weak_bytes_for(0, N_VOCAB_PAD), N_VOCAB_PAD * 4);
    assert_eq!(Engine::loopcd_weak_bytes_for(1, N_VOCAB_PAD), N_VOCAB_PAD * 4);
    assert_eq!(Engine::loopcd_weak_bytes_for(16, N_VOCAB_PAD), 16 * N_VOCAB_PAD * 4);
    assert_eq!(Engine::loopcd_weak_bytes_for(64, N_VOCAB_PAD), 64 * N_VOCAB_PAD * 4);

    // Verify BlockedSlab initializes unmapped GPU block-table entries to `CLEARED_GPU_TABLE_ENTRY` (`u64::MAX`).
    if objc2_metal::MTLCreateSystemDefaultDevice().is_some() {
        let gpu = Gpu::new("#include <metal_stdlib>\nkernel void p() {}\n", &["p"]);
        let mut slab = BlockedSlab::new(64);
        let s0 = slab.alloc_slot(&gpu, 64);
        assert_eq!(s0, 0);
        let bt_words = unsafe {
            std::slice::from_raw_parts(
                slab.bt_buf.as_ref().unwrap().contents().as_ptr().cast::<u64>(),
                2 * slab.bt_stride_u64,
            )
        };
        assert!(bt_words.iter().all(|&w| w == crate::blocks::CLEARED_GPU_TABLE_ENTRY));
        // Write 0 (valid slab-0 Slot(1) encoding!) into entry 0, recycle slot 0, and confirm re-alloc resets it to `CLEARED_GPU_TABLE_ENTRY`.
        unsafe {
            *slab.bt_buf.as_ref().unwrap().contents().as_ptr().cast::<u64>() = 0;
        }
        slab.free_slots.push(s0);
        let s0_reused = slab.alloc_slot(&gpu, 64);
        assert_eq!(s0_reused, 0);
        let word0 = unsafe { *slab.bt_buf.as_ref().unwrap().contents().as_ptr().cast::<u64>() };
        assert_eq!(word0, crate::blocks::CLEARED_GPU_TABLE_ENTRY);
    }
}

#[test]
fn wave2a_decode_dispatch_and_barrier_reduction_32_lanes() {
    let count_step =
        |n_lanes: usize, hgemm: bool, logits: bool, argmax: bool, skip: u32, wave2a: bool| -> (usize, usize) {
            let mut dispatches = 0usize;
            let mut barriers = 0usize;
            let add_go = |d: &mut usize, b: &mut usize, cls: u32, count: usize| {
                if skip & (1 << cls) == 0 {
                    *d += count;
                    *b += 1;
                }
            };
            let add_tohalf = |d: &mut usize, b: &mut usize, cls: u32, count: usize| {
                if skip & (1 << cls) == 0 {
                    *d += count;
                }
                *b += 1;
            };
            add_go(&mut dispatches, &mut barriers, C_EMBED, 1);

            let n_uncontrolled = LOOP_START + (LOOP_END - LOOP_START) + (N_PHYS - LOOP_END);
            let n_controlled = (N_PASS - 1) * (LOOP_END - LOOP_START);
            assert_eq!(n_uncontrolled + n_controlled, N_SLOT);
            assert_eq!(n_uncontrolled, 24);
            assert_eq!(n_controlled, 24);

            for controlled in [false, true] {
                let repeat = if controlled { n_controlled } else { n_uncontrolled };
                for _ in 0..repeat {
                    if controlled {
                        add_go(&mut dispatches, &mut barriers, C_MIXA, 2);
                        let fuse_down = wave2a && ctrl_down_direct_half(skip);
                        add_go(&mut dispatches, &mut barriers, C_CTRLD, 1);
                        if !fuse_down {
                            add_tohalf(&mut dispatches, &mut barriers, C_CTRLA, 3);
                        }
                        add_go(&mut dispatches, &mut barriers, C_CTRLA, 1);
                        add_go(&mut dispatches, &mut barriers, C_CTRLN, 1);
                    } else {
                        add_go(&mut dispatches, &mut barriers, C_MIXA, 1);
                    }
                    add_go(&mut dispatches, &mut barriers, C_QKV, 1);
                    add_go(&mut dispatches, &mut barriers, C_ATTN, 1);
                    add_go(&mut dispatches, &mut barriers, C_COMB, 1);
                    let direct_half = wave2a && decode_combine_direct_half(hgemm, skip);
                    if !direct_half {
                        add_tohalf(&mut dispatches, &mut barriers, C_WO, 1);
                    }
                    add_go(&mut dispatches, &mut barriers, C_WO, 1);
                    add_go(&mut dispatches, &mut barriers, C_WOPOST, 1);
                    add_go(&mut dispatches, &mut barriers, C_MIXF, 1);
                    if controlled {
                        let fuse_down = wave2a && ctrl_down_direct_half(skip);
                        add_go(&mut dispatches, &mut barriers, C_CTRLD, 1);
                        if !fuse_down {
                            add_tohalf(&mut dispatches, &mut barriers, C_CTRLA, 1);
                        }
                        add_go(&mut dispatches, &mut barriers, C_CTRLA, 1);
                        add_go(&mut dispatches, &mut barriers, C_CTRLN, 1);
                    }
                    add_go(&mut dispatches, &mut barriers, C_ROUTER, 1);
                    if wave2a && use_fused_topk_route3(hgemm, n_lanes) {
                        add_go(&mut dispatches, &mut barriers, C_TOPK, 1);
                    } else {
                        add_go(&mut dispatches, &mut barriers, C_TOPK, 1);
                        add_go(&mut dispatches, &mut barriers, C_TOPK, 1);
                    }
                    add_tohalf(&mut dispatches, &mut barriers, C_GATHER, 1);
                    let cls_start = if wave2a { moe_class_start(n_lanes) } else { 0 };
                    let n_cls = MOE_CLS.len() - cls_start;
                    add_go(&mut dispatches, &mut barriers, C_GU, n_cls);
                    add_go(&mut dispatches, &mut barriers, C_DOWN, n_cls);
                    add_go(&mut dispatches, &mut barriers, C_COMB2, 1);
                    add_go(&mut dispatches, &mut barriers, C_FFNPOST, 1);
                }
            }
            if logits {
                add_go(&mut dispatches, &mut barriers, C_OMIX, 1);
                add_go(&mut dispatches, &mut barriers, C_LMHEAD, 1);
                if argmax {
                    for _ in 0..n_lanes {
                        add_go(&mut dispatches, &mut barriers, C_ARGMAX, 1);
                        add_go(&mut dispatches, &mut barriers, C_ARGMAX, 1);
                    }
                }
            }
            (dispatches, barriers)
        };

    // 32-lane blocked decode (hgemm=true, logits=true, argmax=false, skip=0):
    //   Opt 1 (combine direct half):        -48 dispatches, -48 barriers
    //   Opt 2 (ctrl_b down hout=1):         -96 dispatches, -48 barriers (24 controlled layers x [3+1] jobs)
    //   Opt 3 (skip empty MoE class 0):     -96 indirect dispatches, 0 barriers (48 layers x [GU+DOWN])
    //   Opt 4 (fused k_moe_topk_route3):    -48 dispatches, -48 barriers
    //   Total reduction:                   -288 dispatches, -144 barriers
    let (base_d, base_b) = count_step(32, true, true, false, 0, false);
    let (opt_d, opt_b) = count_step(32, true, true, false, 0, true);
    assert_eq!((base_d, base_b), (1131, 963));
    assert_eq!((opt_d, opt_b), (843, 819));
    assert_eq!(base_d - opt_d, 288);
    assert_eq!(base_b - opt_b, 144);

    // Same reduction holds across 1..=64 lanes; above 64 lanes, only Opt 1 + Opt 2 apply (-144 d, -96 b).
    assert_eq!(count_step(1, true, true, false, 0, true), (843, 819));
    assert_eq!(count_step(64, true, true, false, 0, true), (843, 819));
    let (d65, b65) = count_step(65, true, true, false, 0, true);
    assert_eq!((base_d - d65, base_b - b65), (144, 96));

    // Skip-mask semantics: isolating C_WO/C_COMB disables Opt 1 fusion; isolating C_CTRLD/C_CTRLA disables Opt 2 fusion.
    assert!(decode_combine_direct_half(true, 0));
    assert!(!decode_combine_direct_half(false, 0));
    assert!(!decode_combine_direct_half(true, 1 << C_COMB));
    assert!(!decode_combine_direct_half(true, 1 << C_WO));
    assert!(ctrl_down_direct_half(0));
    assert!(!ctrl_down_direct_half(1 << C_CTRLD));
    assert!(!ctrl_down_direct_half(1 << C_CTRLA));
}

#[test]
fn moe_class0_empty_invariant_for_n_le_64() {
    // Exact Rust mirror of `topk_sg` (`kernels.metal`) + `k_moe_route3` (`prefill.metal`) tile class counts.
    let topk_pick = |logits: &[f32; NEXP], bias: &[f32; NEXP]| -> [usize; TOPK] {
        let mut sel = [0.0f32; NEXP];
        for e in 0..NEXP {
            let p = 1.0f32 / (1.0f32 + (-logits[e]).exp());
            let score = p + bias[e];
            let finite = (score.to_bits() & 0x7f80_0000u32) != 0x7f80_0000u32;
            sel[e] = if finite { score } else { f32::from_bits(0xff7f_ffffu32) };
        }
        let mut out = [0usize; TOPK];
        for (k, out_slot) in out.iter_mut().enumerate().take(TOPK) {
            let mut mv = f32::NEG_INFINITY;
            let mut win = NEXP;
            for (e, &s) in sel.iter().enumerate() {
                if s > mv || (s == mv && e < win) {
                    mv = s;
                    win = e;
                }
            }
            let pick = if win < NEXP { win } else { k };
            sel[pick] = f32::NEG_INFINITY;
            *out_slot = pick;
        }
        out
    };
    let route3_class_tiles = |picks: &[[usize; TOPK]]| -> [usize; NTC] {
        let mut cnt = [0usize; NEXP];
        for row in picks {
            let mut seen = [false; NEXP];
            for &e in row {
                assert!(e < NEXP);
                assert!(!seen[e], "a single token must pick TOPK distinct experts");
                seen[e] = true;
                cnt[e] += 1;
            }
        }
        let mut ts = [0usize; NTC];
        for &c in &cnt {
            let r = c % 128;
            ts[0] += c / 128 + usize::from(r > 64);
            ts[1] += usize::from(r > 0 && r <= 64);
        }
        ts
    };

    // Adversarial worst cases: identical finite logits, all-NaN logits, and strongly skewed bias.
    let cases: [([f32; NEXP], [f32; NEXP]); 3] = [
        ([0.0; NEXP], [0.0; NEXP]),
        ([f32::NAN; NEXP], [0.0; NEXP]),
        ([1.5; NEXP], std::array::from_fn(|e| if e >= NEXP - TOPK { 10.0 } else { -10.0 })),
    ];
    for (logits, bias) in &cases {
        let single = topk_pick(logits, bias);
        for n in 1..=64 {
            assert_eq!(moe_class_start(n), 1);
            assert!(use_fused_topk_route3(true, n));
            let picks = vec![single; n];
            let ts = route3_class_tiles(&picks);
            assert_eq!(ts[0], 0, "class 0 (65..128) must be empty for n={n}");
            assert!(ts[1] > 0, "class 1 (1..64) must cover all tiles for n={n}");
        }
        // Tightness check: at n = 65 with all tokens picking the same experts, class 0 becomes non-empty.
        assert_eq!(moe_class_start(65), 0);
        assert!(!use_fused_topk_route3(true, 65));
        let picks_65 = vec![single; 65];
        let ts_65 = route3_class_tiles(&picks_65);
        assert_eq!(ts_65[0], TOPK);
        assert_eq!(ts_65[1], 0);
    }
}

#[test]
fn loopcd_blend_reference_identities_and_adaptive_schedule() {
    let softcap = 20.0f32;
    let cap = |x: f32| softcap * (x / softcap).tanh();

    // 1. A disabled lane retains its raw logits and its normal sampling path.
    let z3_raw = [18.0f32, 12.5, -3.0, -40.0, 0.0];
    let z1_raw = [-5.0f32, 22.0, 10.0, 15.0, 3.0];
    let mut out0 = z3_raw;
    let w0 = loopcd_blend_row(&mut out0, &z1_raw, softcap, 0.0);
    assert_eq!(w0, 0.0);
    assert_eq!(out0, z3_raw);

    // 2. Dominant token (p_{3,(1)} -> 1, p_{3,(2)} -> 0): omega_t -> 0 (deterministic syntax/tool-calls preserved).
    let mut z3_dom = [-50.0f32; 64];
    z3_dom[7] = 30.0; // softcap(30) ~ 18.103, softcap(-50) ~ -19.732 -> gap > 37 nats
    let mut z1_dom = [0.0f32; 64];
    z1_dom[7] = -20.0;
    let w_dom = loopcd_blend_row(&mut z3_dom, &z1_dom, softcap, 0.5);
    assert!(w_dom < 1e-6, "confident distribution must suppress contrast, got omega_t={w_dom}");
    assert!((z3_dom[7] - cap(30.0)).abs() < 1e-4);

    // 3. Tied top-2 (p_{3,(1)} == p_{3,(2)} == 0.5): omega_t == omega_max, and the token refined
    //    upward from z1 -> z3 strictly beats the stagnant token.
    let mut z3_tie = [-100.0f32; 16];
    z3_tie[2] = 10.0; // stagnant: z1 == 10.0 -> z3 == 10.0
    z3_tie[5] = 10.0; // refined upward: z1 == 2.0 -> z3 == 10.0
    let mut z1_tie = [-100.0f32; 16];
    z1_tie[2] = 10.0;
    z1_tie[5] = 2.0;
    let omega_max = 0.4f32;
    let w_tie = loopcd_blend_row(&mut z3_tie, &z1_tie, softcap, omega_max);
    assert!((w_tie - omega_max).abs() < 1e-5, "tied top-2 must reach omega_max={omega_max}, got {w_tie}");
    assert!(z3_tie[5] > z3_tie[2], "token refined upward from z1->z3 must strictly beat stagnant token");

    // 4. Exact Appendix A.3 probability ratio identity across all pairs (u, v):
    //    log p'(v) - log p'(u) == (1 + omega_t)(s3(v) - s3(u)) - omega_t(s1(v) - s1(u)).
    let z3_orig = [4.2f32, 3.9, 3.1, 1.5, -2.0, 25.0, 24.8, -12.0];
    let z1_orig = [1.0f32, 5.5, 2.0, -1.0, 0.5, 10.0, 24.5, -8.0];
    let mut blended = z3_orig;
    let wt = loopcd_blend_row(&mut blended, &z1_orig, softcap, 0.35);
    assert!(wt > 0.0 && wt <= 0.35);
    let lse = |v: &[f32]| -> f32 {
        let m = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        m + v.iter().map(|&x| (x - m).exp()).sum::<f32>().ln()
    };
    let log_z = lse(&blended);
    let log_p: Vec<f32> = blended.iter().map(|&x| x - log_z).collect();
    for v in 0..z3_orig.len() {
        for u in 0..z3_orig.len() {
            let lhs = log_p[v] - log_p[u];
            let rhs = (1.0 + wt) * (cap(z3_orig[v]) - cap(z3_orig[u])) - wt * (cap(z1_orig[v]) - cap(z1_orig[u]));
            assert!((lhs - rhs).abs() < 1e-4, "pair ({v},{u}): lhs={lhs} rhs={rhs}");
        }
    }
}

#[test]
fn loopcd_parallel_top2_butterfly_matches_exact_sort() {
    // Exact Rust mirror of the 1024-thread (32 simdgroups x 32 lanes) top2_merge butterfly in `k_loopcd_blend`.
    let top2_merge = |m1: &mut f32, m2: &mut f32, b1: f32, b2: f32| {
        if b1 >= *m1 {
            *m2 = (*m1).max(b2);
            *m1 = b1;
        } else if b1 > *m2 {
            *m2 = b1;
        }
    };
    let gpu_top2 = |vals: &[f32]| -> (f32, f32) {
        let mut sm1 = [f32::NEG_INFINITY; 32];
        let mut sm2 = [f32::NEG_INFINITY; 32];
        for sg in 0..32usize {
            let mut m1 = [f32::NEG_INFINITY; 32];
            let mut m2 = [f32::NEG_INFINITY; 32];
            for lane in 0..32usize {
                let tid = sg * 32 + lane;
                let mut v = tid;
                while v < vals.len() {
                    let s = vals[v];
                    if s >= m1[lane] {
                        m2[lane] = m1[lane];
                        m1[lane] = s;
                    } else if s > m2[lane] {
                        m2[lane] = s;
                    }
                    v += 1024;
                }
            }
            for off in [16usize, 8, 4, 2, 1] {
                let prev1 = m1;
                let prev2 = m2;
                for lane in 0..32 {
                    top2_merge(&mut m1[lane], &mut m2[lane], prev1[lane ^ off], prev2[lane ^ off]);
                }
            }
            sm1[sg] = m1[0];
            sm2[sg] = m2[0];
        }
        let mut bm1 = sm1;
        let mut bm2 = sm2;
        for off in [16usize, 8, 4, 2, 1] {
            let prev1 = bm1;
            let prev2 = bm2;
            for lane in 0..32 {
                top2_merge(&mut bm1[lane], &mut bm2[lane], prev1[lane ^ off], prev2[lane ^ off]);
            }
        }
        (bm1[0], bm2[0])
    };

    let cases: Vec<Vec<f32>> = vec![
        vec![7.0],
        vec![5.0, 5.0],
        vec![1.0, 9.0, 9.0, 2.0],
        // Tied maxima in different simdgroups and same thread stride
        {
            let mut v = vec![-10.0; 2500];
            v[17] = 12.5;
            v[17 + 1024] = 12.5;
            v[500] = 11.0;
            v
        },
        {
            let mut v = vec![-10.0; 2500];
            v[3] = 12.5;
            v[1023] = 12.5;
            v
        },
        (0..2053).map(|i| ((i * 7919) % 1000) as f32 * 0.01 - 5.0).collect(),
    ];
    for vals in &cases {
        let mut sorted = vals.clone();
        sorted.sort_by(|a, b| b.total_cmp(a));
        let want1 = sorted[0];
        let want2 = sorted.get(1).copied().unwrap_or(f32::NEG_INFINITY);
        let (got1, got2) = gpu_top2(vals);
        assert_eq!((got1, got2), (want1, want2), "top2 mismatch for len={}", vals.len());
    }
}

#[test]
fn vecalloc_liveness_loopcd_zero_collisions() {
    // Verify zero slot collisions across prelude + pass 0 + weak coda + pass 1..2 + real coda
    // for BOTH batched decode (`B_NVEC = 10`) and single-stream decode (`N_VEC = 16`).
    for n_vec in [B_NVEC, N_VEC] {
        let mut va = VecAlloc { next: 1, n: n_vec };
        let mut blocks: Vec<usize> = Vec::new();
        let mut cur = 0usize;
        let mut max_live = 0usize;

        let mut step_layer = |va: &mut VecAlloc,
                              ip: usize,
                              cur: usize,
                              blocks: &mut Vec<usize>,
                              pinned: &[usize],
                              guard: &[usize]|
         -> usize {
            let block_start = ip.is_multiple_of(BLOCK);
            let mut live: Vec<usize> = blocks.clone();
            live.push(cur);
            live.extend_from_slice(pinned);
            let mut uniq = live.clone();
            uniq.sort_unstable();
            uniq.dedup();
            max_live = max_live.max(uniq.iter().filter(|&&x| x != 0).count());
            let mid = va.alloc(&live);
            assert!(!guard.contains(&mid), "mid={mid} collided with protected slot {guard:?}");
            assert!(!live.contains(&mid));
            if block_start {
                blocks.push(cur);
            }

            let mut live2: Vec<usize> = blocks.clone();
            live2.push(mid);
            live2.extend_from_slice(pinned);
            let mut uniq2 = live2.clone();
            uniq2.sort_unstable();
            uniq2.dedup();
            max_live = max_live.max(uniq2.iter().filter(|&&x| x != 0).count());
            let out = va.alloc(&live2);
            assert!(!guard.contains(&out), "out={out} collided with protected slot {guard:?}");
            assert!(!live2.contains(&out));
            out
        };

        for ip in 0..LOOP_START {
            cur = step_layer(&mut va, ip, cur, &mut blocks, &[], &[]);
        }
        let prelude = cur;
        let prelude_blocks = blocks.clone();
        assert_eq!(prelude_blocks, vec![0]);
        let mut bank = (0usize, 0usize);

        for pass in 0..N_PASS {
            if pass > 0 {
                cur = prelude;
                blocks = prelude_blocks.clone();
            }
            let pinned: Vec<usize> = {
                let mut p = vec![prelude];
                if pass > 0 {
                    p.push(bank.0);
                    p.push(bank.1);
                }
                p
            };
            for ip in LOOP_START..LOOP_END {
                cur = step_layer(&mut va, ip, cur, &mut blocks, &pinned, &pinned);
            }
            bank = (blocks[prelude_blocks.len() + 1], cur);
            if pass == 0 {
                // Weak coda immediately after pass 0 must preserve prelude, prelude_blocks, bank.0, and bank.1.
                let mut cur_w = cur;
                let mut blocks_w = blocks.clone();
                let pinned_w = [prelude, bank.0, bank.1];
                for ip in LOOP_END..N_PHYS {
                    cur_w = step_layer(&mut va, ip, cur_w, &mut blocks_w, &pinned_w, &pinned_w);
                }
                assert_eq!(
                    blocks_w.len(),
                    4,
                    "weak coda must produce all 4 depth-residual block states for output_res_query"
                );
                assert_ne!(cur_w, prelude);
                assert_ne!(cur_w, bank.0);
                assert_ne!(cur_w, bank.1);
            }
        }
        for ip in LOOP_END..N_PHYS {
            cur = step_layer(&mut va, ip, cur, &mut blocks, &[], &[]);
        }
        assert_eq!(blocks.len(), 4);
        assert!(
            max_live < n_vec - 1,
            "peak non-zero live vectors ({max_live}) must fit within n_vec-1 ({})",
            n_vec - 1
        );
        assert_ne!(cur, 0);
    }
}

#[test]
fn sync_lane_block_table_64_decode_positions_writes_once_then_63_zero_steps() {
    use crate::blocks::{BlockIndex, BlockKind, BlockPools, BlockTable, BLOCK as KV_BLOCK};
    use objc2_metal::MTLCreateSystemDefaultDevice;

    if MTLCreateSystemDefaultDevice().is_none() {
        eprintln!("skipping Metal block-table sync test: no Metal device");
        return;
    }
    let trivial_metal = "#include <metal_stdlib>\nusing namespace metal;\nkernel void k_nop() {}\n";
    let gpu = Gpu::new(trivial_metal, &["k_nop"]);
    let mut pools = BlockPools::gpu(&gpu.dev, 8, 8, 2);
    let slab = Rc::new(RefCell::new(BlockedSlab::new(32)));
    let slot_idx = slab.borrow_mut().alloc_slot(&gpu, 32);
    let lane = Lane {
        adapter: Cell::new(crate::lora::NO_ADAPTER),
        test_drop_witness: None,
        kv_swa: RefCell::new(gpu.buffer(16)),
        kv_full: RefCell::new(gpu.buffer(16)),
        swa_cap: Cell::new(0),
        full_cap: Cell::new(0),
        cs_own: None,
        toks: gpu.buffer(2048 * 4),
        tier: None,
        prune: RefCell::new(None),
        block_table: RefCell::new(BlockTable::new(32).unwrap()),
        use_blocks: Cell::new(true),
        blocked_slot: Some(BlockedSlot { slab: slab.clone(), slot_idx, bt_blocks: 32 }),
        full_sketch: RefCell::new(None),
        full_sketch_valid: Rc::new(RefCell::new(L2SketchTracker::default())),
    };

    let ensure_blocks = |pools: &mut BlockPools, lane: &Lane, p0: usize, t: usize| {
        let mut tbl = lane.block_table.borrow_mut();
        for b in (p0 / KV_BLOCK)..=((p0 + t - 1) / KV_BLOCK) {
            let bi = BlockIndex::new(b as u32);
            for kind in [BlockKind::Full, BlockKind::Window] {
                if tbl.get(kind, bi).unwrap().is_none() {
                    let pool = pools.of_mut(kind);
                    let (s, _) = pool.take_free().unwrap();
                    let gen = pool.record(s).unwrap().generation();
                    tbl.fill(pool, bi, s, gen).unwrap();
                }
            }
        }
    };
    let finish_span = |pools: &mut BlockPools, lane: &Lane, p0: usize, t: usize, seal_full: bool| {
        let end = p0 + t;
        let tbl = lane.block_table.borrow();
        for b in (p0 / KV_BLOCK)..=((end - 1) / KV_BLOCK) {
            let bi = BlockIndex::new(b as u32);
            let blen = (end - b * KV_BLOCK).min(KV_BLOCK) as u32;
            for kind in [BlockKind::Full, BlockKind::Window] {
                let e = tbl.get(kind, bi).unwrap().unwrap();
                let rec = pools.of_mut(kind).record_mut(e.slot()).unwrap();
                rec.set_length(blen).unwrap();
                if seal_full && blen == KV_BLOCK as u32 {
                    rec.seal();
                }
            }
        }
    };

    // Prefill block 0 (`[0, 64)`): initial full sync writes all 32 entries per kind, sealing block 0.
    ensure_blocks(&mut pools, &lane, 0, 64);
    assert_eq!(lane.block_table.borrow().dirty_range(BlockKind::Full), Some((0, 31)));
    assert_eq!(lane.block_table.borrow().dirty_range(BlockKind::Window), Some((0, 31)));
    assert_eq!(sync_blocked_lane_table(&pools, &lane, 0, 64), (32, 32));
    finish_span(&mut pools, &lane, 0, 64, true);
    assert_eq!(lane.block_table.borrow().dirty_range(BlockKind::Full), None);
    assert_eq!(lane.block_table.borrow().dirty_range(BlockKind::Window), None);

    // Plant sentinels in unused GPU block-table entries `[2..32)` to prove steady-state sync touches nothing.
    for swa in [false, true] {
        lane.with_bt_buf(swa, |bt_buf, byte_off, cap_blk| {
            let dst = unsafe {
                std::slice::from_raw_parts_mut(
                    (bt_buf.contents().as_ptr() as *mut u8).add(byte_off) as *mut u64,
                    cap_blk,
                )
            };
            for w in &mut dst[2..32] {
                *w = 0xDEAD_BEEF_CAFE_BABEu64;
            }
        });
    }

    // Step across 64 consecutive decode positions `pos = 64..128`:
    for pos in 64..128 {
        ensure_blocks(&mut pools, &lane, pos, 1);
        if pos == 64 {
            assert_eq!(lane.block_table.borrow().dirty_range(BlockKind::Full), Some((1, 1)));
            assert_eq!(lane.block_table.borrow().dirty_range(BlockKind::Window), Some((1, 1)));
        } else {
            assert_eq!(
                lane.block_table.borrow().dirty_range(BlockKind::Full),
                None,
                "pos={pos} must have clean Full table"
            );
            assert_eq!(
                lane.block_table.borrow().dirty_range(BlockKind::Window),
                None,
                "pos={pos} must have clean Window table"
            );
        }
        let written = sync_blocked_lane_table(&pools, &lane, pos, 1);
        if pos == 64 {
            assert_eq!(written, (1, 1), "pos=64 must write only newly allocated block 1");
        } else {
            assert_eq!(written, (0, 0), "steady-state decode at pos={pos} must write 0 table words");
        }
        finish_span(&mut pools, &lane, pos, 1, false);
    }

    for swa in [false, true] {
        lane.with_bt_buf(swa, |bt_buf, byte_off, cap_blk| {
            let dst = unsafe {
                std::slice::from_raw_parts((bt_buf.contents().as_ptr() as *mut u8).add(byte_off) as *mut u64, cap_blk)
            };
            assert!(dst[2..32].iter().all(|&w| w == 0xDEAD_BEEF_CAFE_BABEu64));
        });
    }

    ensure_blocks(&mut pools, &lane, 128, 1);
    assert_eq!(lane.block_table.borrow().dirty_range(BlockKind::Full), Some((2, 2)));
    assert_eq!(lane.block_table.borrow().dirty_range(BlockKind::Window), Some((2, 2)));
    assert_eq!(sync_blocked_lane_table(&pools, &lane, 128, 1), (1, 1));
    let full_b2 = lane.block_table.borrow().get(BlockKind::Full, BlockIndex::new(2)).unwrap().unwrap();
    assert_eq!(pools.full.record(full_b2.slot()).unwrap().refs(), 1);
}

#[test]
#[ignore = "requires Inkling Q4_K_M model and Metal 4"]
fn engine_encode_decode_64_positions_syncs_once_then_63_zero_steps() {
    use crate::blocks::{BlockIndex, BlockKind};
    use objc2_metal::MTLCommandBuffer;

    let model = std::env::var("INKY_MODEL").unwrap_or_else(|_| crate::default_model());
    let eng = Engine::load(&model, 256);
    eng.ensure_batch(64);
    eng.ensure_dbatch(1);
    let lane = Lane::new_blocked(&eng, 192);
    let toks: Vec<u32> = (0..130).map(|i| ((i * 17 + 5) % 500) as u32).collect();
    eng.on(&lane).set_tokens(0, &toks);
    let alloc_blk = |b: u32| {
        let mut pools = eng.block_pool().borrow_mut();
        let mut tbl = lane.block_table().borrow_mut();
        let bi = BlockIndex::new(b);
        for kind in [BlockKind::Full, BlockKind::Window] {
            let pool = pools.of_mut(kind);
            let s = pool.lowest_free().unwrap_or_else(|| pool.grow().unwrap());
            let _ = pool.take(s).unwrap();
            let gen = pool.record(s).unwrap().generation();
            tbl.fill(pool, bi, s, gen).unwrap();
        }
    };
    alloc_blk(0);
    {
        let cb = eng.gpu.cmd();
        eng.encode_spans(&cb, &[Span { lane: &lane, p0: 0, t: 64 }], false, false);
        cb.commit();
        cb.waitUntilCompleted();
    }
    alloc_blk(1);
    for pos in 64..128 {
        if pos == 64 {
            assert_eq!(lane.block_table().borrow().dirty_range(BlockKind::Full), Some((1, 1)));
            assert_eq!(lane.block_table().borrow().dirty_range(BlockKind::Window), Some((1, 1)));
            assert_eq!(eng.sync_lane_block_table_counts(&lane, pos, 1), (1, 1));
        } else {
            assert_eq!(lane.block_table().borrow().dirty_range(BlockKind::Full), None);
            assert_eq!(lane.block_table().borrow().dirty_range(BlockKind::Window), None);
            assert_eq!(eng.sync_lane_block_table_counts(&lane, pos, 1), (0, 0));
        }
        let cb = eng.gpu.cmd();
        eng.encode_decode(&cb, &[Span { lane: &lane, p0: pos, t: 1 }], true, false);
        cb.commit();
        cb.waitUntilCompleted();
        assert!(eng.span_logits(0).iter().all(|x| x.is_finite()));
    }
    let mut pools = eng.block_pool().borrow_mut();
    lane.block_table().borrow_mut().clear_entries(&mut pools).unwrap();
}

#[test]
#[ignore = "requires Metal 4"]
fn loopcd_mixed_batch_preserves_disabled_rows() {
    // In binary32, softcapping the first row can round its distinct logits to a tie.
    let a = 20.0f32;
    let next = f32::from_bits(a.to_bits() + 1);
    let strong = [a, next, 1.0, 1.0, f32::INFINITY, f32::NEG_INFINITY, 100.0, -100.0, f32::NAN, 4.0];
    let weak = [f32::NAN, 0.0, 3.0, -2.0, 0.0, 1.0, f32::NEG_INFINITY, f32::INFINITY, 2.0, f32::NAN];
    let omegas = [0.0f32, 0.5, 0.5, 0.5, 0.5];
    let args = LoopCdArgs { logits_off: 0, n: 2, stride: 2, raw_top2: 0, softcap: 30.0, pad1: 0, pad2: 0, pad3: 0 };
    let gpu = Gpu::new(include_str!("../kernels.metal"), &["k_loopcd_blend"]);
    let run = |args: LoopCdArgs| {
        let strong_buf = gpu.buffer_with(&strong.map(f32::to_ne_bytes).concat());
        let weak_buf = gpu.buffer_with(&weak.map(f32::to_ne_bytes).concat());
        let cb = gpu.cmd();
        let e = Enc::new(&cb);
        e.pso(&gpu.pso("k_loopcd_blend"));
        e.buf(&strong_buf, 0, 2);
        e.bytes(&args, 5);
        e.bytes_slice(&omegas, 8);
        e.buf(&weak_buf, 0, 9);
        e.dispatch((1, omegas.len(), 1), 1024);
        e.end();
        cb.commit();
        cb.waitUntilCompleted();
        assert!(cb.error().is_none());

        unsafe { std::slice::from_raw_parts(strong_buf.contents().as_ptr().cast::<f32>(), strong.len()) }.to_vec()
    };
    let actual = run(args);
    let raw = run(LoopCdArgs { raw_top2: 1, ..args });
    assert!(actual.iter().zip(&raw).all(|(a, b)| a.to_bits() == b.to_bits()));
    assert_eq!(&actual[..2], &strong[..2]);
    let mut expected = [strong[2], strong[3]];
    loopcd_blend_row(&mut expected, &weak[2..4], args.softcap, omegas[1]);
    for (&got, &want) in actual[2..].iter().zip(&expected) {
        assert!((got - want).abs() < 1e-5, "got {got}, expected {want}");
    }
    // Even a zero adaptive weight must not conceal an invalid required weak logit.
    assert!(actual[4..].iter().all(|x| x.is_nan()), "{actual:?}");
    assert_eq!(guided_rows(&omegas), 0b11110);
}

#[test]
fn blocked_slab_alloc_reuse_zero_fill_and_strided_growth() {
    assert_eq!(BlockedSlab::next_cap(0), 1);
    assert_eq!(BlockedSlab::next_cap(1), 1);
    assert_eq!(BlockedSlab::next_cap(2), 2);
    assert_eq!(BlockedSlab::next_cap(3), 4);
    assert_eq!(BlockedSlab::next_cap(4), 4);
    assert_eq!(BlockedSlab::next_cap(5), 8);
    assert_eq!(BlockedSlab::next_cap(8), 8);
    assert_eq!(BlockedSlab::next_cap(9), 16);

    if objc2_metal::MTLCreateSystemDefaultDevice().is_none() {
        return;
    }
    let gpu = Gpu::new("#include <metal_stdlib>\nusing namespace metal;\nkernel void noop() {}\n", &[]);
    let slab = Rc::new(RefCell::new(BlockedSlab::new(16))); // initial stride = 32 u64s

    let alloc_handle = |need_blocks: usize| -> BlockedSlot {
        let slot_idx = slab.borrow_mut().alloc_slot(&gpu, need_blocks);
        BlockedSlot { slab: Rc::clone(&slab), slot_idx, bt_blocks: need_blocks }
    };

    // 1. Allocate 3 slots at initial stride (32 u64s): cap grows 0 -> 1 -> 2 -> 4.
    let s0 = alloc_handle(16);
    assert_eq!(s0.slot_idx, 0);
    assert_eq!((slab.borrow().cap, slab.borrow().used, slab.borrow().bt_stride_u64), (1, 1, 32));

    let s1 = alloc_handle(32);
    assert_eq!(s1.slot_idx, 1);
    assert_eq!((slab.borrow().cap, slab.borrow().used, slab.borrow().bt_stride_u64), (2, 2, 32));

    let s2 = alloc_handle(20);
    assert_eq!(s2.slot_idx, 2);
    assert_eq!((slab.borrow().cap, slab.borrow().used, slab.borrow().bt_stride_u64), (4, 3, 32));

    // Stamp distinct sentinels in each slot's `cs_buf` and `[full | win]` `bt_buf` slices.
    {
        let sb = slab.borrow();
        let cs = unsafe {
            std::slice::from_raw_parts_mut(
                sb.cs_buf.as_ref().unwrap().contents().as_ptr() as *mut f32,
                sb.cap * CS_STRIDE_F32,
            )
        };
        let bt = unsafe {
            std::slice::from_raw_parts_mut(
                sb.bt_buf.as_ref().unwrap().contents().as_ptr() as *mut u64,
                sb.cap * 2 * sb.bt_stride_u64,
            )
        };
        for slot in 0..3usize {
            cs[sb.cs_f32_base(slot) as usize] = (slot as f32) + 10.5;
            cs[sb.cs_f32_base(slot) as usize + CS_STRIDE_F32 - 1] = (slot as f32) + 99.25;
            for swa in [false, true] {
                let base = sb.bt_u64_base(slot, swa);
                for b in 0..32usize {
                    bt[base + b] = ((slot as u64 + 1) << 40) | ((u64::from(swa)) << 32) | (b as u64 + 1);
                }
            }
        }
    }

    // 2. Drop `s1` then `s0` -> pushed LIFO `[1, 0]`. Re-allocating pops `0` first and zero-fills it!
    drop(s1);
    drop(s0);
    assert_eq!(slab.borrow().free_slots, vec![1, 0]);

    let s0_reused = alloc_handle(16);
    assert_eq!(s0_reused.slot_idx, 0, "LIFO pop must reuse most recently dropped slot 0");
    assert_eq!(slab.borrow().used, 3, "reusing free slot must not bump high-water `used`");
    {
        let sb = slab.borrow();
        let cs = unsafe {
            std::slice::from_raw_parts(
                sb.cs_buf.as_ref().unwrap().contents().as_ptr() as *const f32,
                sb.cap * CS_STRIDE_F32,
            )
        };
        let bt = unsafe {
            std::slice::from_raw_parts(
                sb.bt_buf.as_ref().unwrap().contents().as_ptr() as *const u64,
                sb.cap * 2 * sb.bt_stride_u64,
            )
        };
        let cs0 = sb.cs_f32_base(0) as usize;
        assert!(cs[cs0..cs0 + CS_STRIDE_F32].iter().all(|&x| x == 0.0), "reused cs_buf slice must be zeroed");
        let bt0 = sb.bt_u64_base(0, false);
        assert!(
            bt[bt0..bt0 + 2 * sb.bt_stride_u64].iter().all(|&w| w == crate::blocks::CLEARED_GPU_TABLE_ENTRY),
            "reused bt_buf slice must be reset to CLEARED_GPU_TABLE_ENTRY"
        );
        // Live slot 2 must remain completely intact!
        assert_eq!(cs[sb.cs_f32_base(2) as usize], 12.5);
    }

    // 3. Request `need_blocks = 65` -> `bt_stride_u64` grows `32 -> 96` (32-aligned) while reusing slot 1!
    let s1_grown = alloc_handle(65);
    assert_eq!(s1_grown.slot_idx, 1);
    assert_eq!((slab.borrow().cap, slab.borrow().used, slab.borrow().bt_stride_u64), (4, 3, 96));
    {
        let sb = slab.borrow();
        let bt = unsafe {
            std::slice::from_raw_parts(
                sb.bt_buf.as_ref().unwrap().contents().as_ptr() as *const u64,
                sb.cap * 2 * sb.bt_stride_u64,
            )
        };
        // Slot 2's `[full | win]` entries must be re-strided to `(2 * 2 + swa) * 96` with zeroed `[32..96)` tail!
        for swa in [false, true] {
            let base = sb.bt_u64_base(2, swa);
            assert_eq!(base, (2 * 2 + usize::from(swa)) * 96);
            for b in 0..32usize {
                let want = (3u64 << 40) | ((u64::from(swa)) << 32) | (b as u64 + 1);
                assert_eq!(bt[base + b], want, "slot 2 swa={swa} b={b} lost across stride growth");
            }
            assert!(
                bt[base + 32..base + 96].iter().all(|&w| w == crate::blocks::CLEARED_GPU_TABLE_ENTRY),
                "grown stride tail must be CLEARED_GPU_TABLE_ENTRY"
            );
        }
        // Recycled slot 1 must be completely zeroed across all `2 * 96` u64 entries!
        let bt1 = sb.bt_u64_base(1, false);
        assert!(bt[bt1..bt1 + 2 * 96].iter().all(|&w| w == crate::blocks::CLEARED_GPU_TABLE_ENTRY));
    }
}

#[test]
fn kv_tier_file_opens_exclusively_rejects_symlinks_and_locks_fd() {
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::PermissionsExt;

    let dir = std::path::PathBuf::from("target").join(format!("test-kv-tier-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // 1. Pre-existing regular file must never be truncated or overwritten.
    let existing = dir.join("existing.bin");
    std::fs::write(&existing, b"keep-me").unwrap();
    assert_eq!(create_locked_kv_tier_file_at(&existing).unwrap_err().kind(), std::io::ErrorKind::AlreadyExists);
    assert_eq!(std::fs::read(&existing).unwrap(), b"keep-me");

    // 2. Planted symlink (even dangling) must never be followed.
    let victim = dir.join("victim.txt");
    std::fs::write(&victim, b"untouched").unwrap();
    let symlink = dir.join("planted-link.bin");
    std::os::unix::fs::symlink(&victim, &symlink).unwrap();
    assert!(create_locked_kv_tier_file_at(&symlink).is_err());
    assert_eq!(std::fs::read(&victim).unwrap(), b"untouched");

    let dangling = dir.join("dangling-link.bin");
    std::os::unix::fs::symlink(dir.join("nonexistent-target"), &dangling).unwrap();
    assert!(create_locked_kv_tier_file_at(&dangling).is_err());
    assert!(!dir.join("nonexistent-target").exists());

    // 3. Fresh path opens with mode 0600 and holds LOCK_EX; open_exclusive_kv_tier_file unlinks immediately.
    let fresh = dir.join("fresh.bin");
    let f1 = create_locked_kv_tier_file_at(&fresh).unwrap();
    let mode = f1.metadata().unwrap().permissions().mode() & 0o777;
    assert_eq!(mode, 0o600);
    let f2 = std::fs::OpenOptions::new().read(true).write(true).open(&fresh).unwrap();
    let lock_rc = unsafe { libc::flock(f2.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
    assert_ne!(lock_rc, 0, "second open description must observe LOCK_EX held by tier file");
    drop(f2);
    drop(f1);

    let unlinked = open_exclusive_kv_tier_file(&dir).unwrap();
    assert_eq!(unlinked.metadata().unwrap().permissions().mode() & 0o777, 0o600);
    drop(unlinked);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn snapshot_validation_checks_conv_and_window_buffer_fit() {
    assert!(validate_snapshot_lengths(CS_STRIDE_BYTES, CS_STRIDE_BYTES, 4096, 4096).is_ok());
    assert!(validate_snapshot_lengths(CS_STRIDE_BYTES - 4, CS_STRIDE_BYTES, 4096, 4096).is_err());
    assert!(validate_snapshot_lengths(CS_STRIDE_BYTES, CS_STRIDE_BYTES, 8192, 4096).is_err());
    assert!(validate_snapshot_lengths(CS_STRIDE_BYTES, CS_STRIDE_BYTES, 2048, 4096).is_err());
}

#[test]
fn dspark_verify_capacity_guard_bounds_lg_rows_and_struct_layouts() {
    assert_eq!(std::mem::size_of::<DSparkSpanDesc>(), 48);
    assert_eq!(std::mem::size_of::<DSparkRejectArgs>(), 32);

    let b128 = BArena::new(0, 4096, true, 2, N_VOCAB_PAD, 32_768);
    assert_eq!(b128.lg_rows, MAX_SPANS as u32);
    // 32 spans x (1 + 3) = 128 rows fits; 33 spans x (1 + 3) = 132 > 128 fails cleanly.
    assert_eq!(32 * (1 + 3), b128.lg_rows as usize);
    assert!(33 * (1 + 3) > b128.lg_rows as usize);
    // 16 spans x (1 + 7) = 128 rows fits exactly; 17 spans x (1 + 7) = 136 > 128 fails cleanly.
    assert_eq!(16 * (1 + 7), b128.lg_rows as usize);
    assert!(17 * (1 + 7) > b128.lg_rows as usize);

    let b64 = BArena::new(0, 64, true, 2, N_VOCAB_PAD, 32_768);
    assert_eq!(b64.lg_rows, 64);
    assert!(17 * (1 + 3) > b64.lg_rows as usize);
    assert!(9 * (1 + 7) > b64.lg_rows as usize);
}

/// M5 GPU verification gate for `t-later-audit-dspark-guards`:
/// (a) `try_encode_verify` / `verify_speculative_gpu` arena row overflow (`> lg_rows`) returns `Err` cleanly with zero mutation,
/// (b) `verify_speculative_gpu` at `temp = 0.0` (mixed partial/rejected/full drafts) matches target greedy argmax token-for-token,
/// (c) `k_dspark_reject` on GPU at `temp = 1.0` matches exact target softmax distribution (`TVD < 0.02` over 8,192 GPU draws)
///     even when draft logits are heavily skewed away from target!
#[test]
#[ignore = "requires local Inkling-2-Mini GGUF model on Metal GPU"]
fn dspark_gpu_guards_and_rejection_sampling_gate() {
    let model = std::env::var("INKY_TEST_MODEL").unwrap_or_else(|_| {
        let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_string());
        format!("{home}/.lmstudio/models/lmstudio-community/Inkling-2-Mini-GGUF/Inkling-2-Mini-Q4_K_M.gguf")
    });
    assert!(std::path::Path::new(&model).exists(), "model not found at {model}");

    let eng = Engine::load(&model, 512);
    eng.ensure_batch(eng.chunk);

    // (a) Arena row-capacity overflow (`17 * (1 + 7) = 136 > 128 = lg_rows` and `1 * (1 + 128) = 129 > 128`)
    //     must return `Err` cleanly without panicking or mutating `verify_keep`.
    assert!(eng.check_verify_capacity(16, 7).is_ok());
    let over_err = eng.check_verify_capacity(17, 7).expect_err("136 rows > lg_rows=128 must fail");
    assert!(over_err.contains("lg_rows"), "got: {over_err}");

    let overflow_lane = Lane::new(&eng);
    eng.on(&overflow_lane).reserve(256, true);
    let cb = eng.gpu.cmd();
    let try_err = eng
        .try_encode_verify(&cb, &[Span { lane: &overflow_lane, p0: 0, t: 129 }], 128)
        .expect_err("129 rows > lg_rows=128 must return Err");
    assert!(try_err.contains("lg_rows"), "got: {try_err}");
    assert!(eng.verify_keep.borrow().is_none(), "failed try_encode_verify must not populate verify_keep");

    // (b) Greedy `temp = 0.0` speculative verification on real model matches cold target argmax token-for-token!
    let prompt: Vec<u32> = vec![101, 2054, 2003, 1996, 3007, 1997, 2605, 1029];
    let total_gen = 12usize;

    // Cold single-token target reference:
    let ref_lane = Lane::new(&eng);
    let ref_run = eng.on(&ref_lane);
    ref_run.reserve(prompt.len() + total_gen + 8, true);
    ref_run.set_tokens(0, &prompt);
    {
        let cb = eng.gpu.cmd();
        eng.encode_spans(&cb, &[Span { lane: &ref_lane, p0: 0, t: prompt.len() }], true, true);
        cb.commit();
        cb.waitUntilCompleted();
    }
    let mut target_greedy = vec![ref_run.token_at(prompt.len())];
    while target_greedy.len() < total_gen {
        let pos = prompt.len() + target_greedy.len() - 1;
        let cb = eng.gpu.cmd();
        eng.encode_spans(&cb, &[Span { lane: &ref_lane, p0: pos, t: 1 }], true, true);
        cb.commit();
        cb.waitUntilCompleted();
        target_greedy.push(ref_run.token_at(pos + 1));
    }

    // Speculative verify lane (`k = 4` drafts per round: mix of exact hits, partial hits, and immediate misses!):
    let spec_lane = Lane::new(&eng);
    let spec_run = eng.on(&spec_lane);
    spec_run.reserve(prompt.len() + total_gen + 16, true);
    spec_run.set_tokens(0, &prompt);
    {
        let cb = eng.gpu.cmd();
        eng.encode_spans(&cb, &[Span { lane: &spec_lane, p0: 0, t: prompt.len() }], true, true);
        cb.commit();
        cb.waitUntilCompleted();
    }
    let mut spec_emitted = vec![spec_run.token_at(prompt.len())];
    let mut round = 0usize;
    while spec_emitted.len() < total_gen {
        let p0 = prompt.len() + spec_emitted.len() - 1;
        // Construct 4 draft tokens with deliberate partial matches and mismatches across rounds:
        let k = 4usize;
        let mut drafts = [0u32; 4];
        for (d, draft_slot) in drafts.iter_mut().enumerate().take(k) {
            let want_idx = spec_emitted.len() + d;
            let true_tok = target_greedy.get(want_idx).copied().unwrap_or(42);
            *draft_slot = match (round, d) {
                (0, 0..=1) => true_tok, // accept 2, reject at d=2
                (1, _) => true_tok ^ 7, // reject immediately at d=0
                (2, _) => true_tok,     // accept all 4 + bonus token!
                (_, 0) => true_tok,     // accept 1, reject at d=1
                _ => true_tok ^ 3,
            };
        }
        let outs = eng
            .verify_speculative_gpu(
                &[SpeculativeVerifySpan {
                    lane: &spec_lane,
                    p0,
                    draft_toks: &drafts,
                    draft_logits: &[],
                    draft_stride: eng.n_vocab,
                    seed: 12345 + round as u64,
                    ban_tok: None,
                }],
                0.0,
                eng.softcap,
            )
            .expect("greedy verify_speculative_gpu");
        assert_eq!(outs.len(), 1);
        for &tok in &outs[0].emitted {
            if spec_emitted.len() < total_gen {
                spec_emitted.push(tok);
            }
        }
        round += 1;
    }
    assert_eq!(
        spec_emitted, target_greedy,
        "greedy temp=0 verify_speculative_gpu must match target argmax token-for-token"
    );

    // (c) Stochastic `temp = 1.0` empirical distribution test on M5 GPU (`k_dspark_reject`):
    //     Construct a vocabulary distribution where 6 active tokens carry ~99.99% of mass in both target and
    //     heavily-misaligned draft (`TVD(p_target, p_draft) > 0.55`), draw draft tokens from `p_draft`, run
    //     8,192 independent GPU `k_dspark_reject` trials in batched waves of 64 spans, and verify the empirical
    //     output distribution matches `p_target` (`TVD < 0.025`)!
    let nv = eng.n_vocab;
    let stride = eng.vocab_pad();
    let hot_ids: [usize; 6] = [5, 19, 1024, 4099, 65537 % nv, nv - 3];
    let hot_t_raw: [f32; 6] = [4.2, 3.6, 3.1, 2.4, 1.9, 1.2];
    let hot_q_raw: [f32; 6] = [1.1, 4.4, 1.5, 3.9, 3.7, 0.8]; // strongly skewed away from target!

    let mut z_t = vec![-30.0f32; stride];
    let mut z_q = vec![-30.0f32; nv];
    for (&id, (&lt, &lq)) in hot_ids.iter().zip(hot_t_raw.iter().zip(hot_q_raw.iter())) {
        z_t[id] = lt;
        z_q[id] = lq;
    }
    let softcap_fn = |x: f32| -> f32 {
        if eng.softcap > 0.0 {
            eng.softcap * (x / eng.softcap).tanh()
        } else {
            x
        }
    };
    let softmax = |z: &[f32]| -> Vec<f64> {
        let capped: Vec<f64> = z[..nv].iter().map(|&x| softcap_fn(x) as f64).collect();
        let mx = capped.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let exps: Vec<f64> = capped.iter().map(|&x| (x - mx).exp()).collect();
        let s: f64 = exps.iter().sum();
        exps.into_iter().map(|e| e / s).collect()
    };
    let p_t = softmax(&z_t);
    let p_q = softmax(&z_q);
    let draft_tvd: f64 = 0.5 * p_t.iter().zip(&p_q).map(|(a, b)| (a - b).abs()).sum::<f64>();
    assert!(draft_tvd > 0.45, "draft distribution must be substantially skewed from target (tvd={draft_tvd})");

    let batch = 64usize;
    let waves = 128usize; // 64 * 128 = 8,192 independent GPU rejection-sampling trials
    let total_trials = batch * waves;
    // Each span with k=1 uses 2 target rows ([0] verified against draft, [1] bonus row):
    let mut target_arena = Vec::with_capacity(batch * 2 * stride);
    let mut draft_arena = Vec::with_capacity(batch * nv);
    for _ in 0..batch {
        target_arena.extend_from_slice(&z_t);
        target_arena.extend_from_slice(&z_t);
        draft_arena.extend_from_slice(&z_q);
    }
    let target_bytes: &[u8] =
        unsafe { std::slice::from_raw_parts(target_arena.as_ptr() as *const u8, target_arena.len() * 4) };
    let target_buf = eng.gpu.buffer_with(target_bytes);

    // Deterministic PCG/SplitMix64 sampler on host to propose `x ~ p_draft` for each trial:
    let mut rng_state = 0x1234_5678_9ABC_DEF0u64;
    let mut next_f64 = || -> f64 {
        rng_state = rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = rng_state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    };
    let mut cdf_q = Vec::with_capacity(nv);
    let mut acc = 0.0f64;
    for &p in &p_q {
        acc += p;
        cdf_q.push(acc);
    }

    let mut counts = vec![0usize; nv];
    for w in 0..waves {
        let mut draft_toks = Vec::with_capacity(batch);
        let mut seeds = Vec::with_capacity(batch);
        for b_idx in 0..batch {
            let u = next_f64();
            let tok = cdf_q.partition_point(|&c| c < u).min(nv - 1) as u32;
            draft_toks.push(tok);
            let trial_id = (w * batch + b_idx) as u64;
            seeds.push((
                0xCAFE_F00D_0000_0000u64 ^ trial_id.wrapping_mul(0x9E37_79B9_7F4A_7C15),
                trial_id as u32,
                None,
            ));
        }
        let outs = eng
            .reject_sample_gpu(
                &target_buf,
                0,
                stride,
                nv,
                1,
                &draft_toks,
                &draft_arena,
                &seeds,
                1.0,
                eng.softcap,
                eng.softcap,
            )
            .expect("temp=1.0 reject_sample_gpu");
        for o in outs {
            counts[o.emitted[0] as usize] += 1;
        }
    }
    let emp_tvd: f64 =
        0.5 * counts.iter().zip(&p_t).map(|(&c, &pt)| ((c as f64) / (total_trials as f64) - pt).abs()).sum::<f64>();
    eprintln!("[dspark temp=1.0 gate] trials={total_trials} draft_tvd={draft_tvd:.4} empirical_tvd={emp_tvd:.4}");
    assert!(emp_tvd < 0.025,
        "GPU rejection sampling empirical TVD ({emp_tvd:.4}) must match p_target closely (draft TVD was {draft_tvd:.4})"
    );
}

#[test]
fn m3_ultra_block_pool_window_split_and_decode_splits() {
    let m3_192 = crate::tuning::select("Apple M3 Ultra", 192u64 << 30);
    assert!(!m3_192.use_mpp);
    assert_eq!(m3_192.kv_window_pct, 20);
    assert_eq!(m3_192.decode_splits, 16);

    let m3_512 = crate::tuning::select("Apple M3 Ultra", 512u64 << 30);
    assert!(!m3_512.use_mpp);
    assert_eq!(m3_512.kv_window_pct, 15);
    assert_eq!(m3_512.decode_splits, 16);

    let budget_bytes = 128u64 << 30;
    let max_slab_bytes = 32u64 << 30;
    // Compare kv_window_pct = 20% vs 15% with fixed max_lanes = 16 so the target percentage governs (floor < 15%).
    let (win_192, full_192) = Engine::checked_serve_block_pool_counts_with_window_pct(
        budget_bytes,
        2,
        4096,
        65536,
        16,
        max_slab_bytes,
        m3_192.kv_window_pct,
    )
    .unwrap();
    let (win_512, full_512) = Engine::checked_serve_block_pool_counts_with_window_pct(
        budget_bytes,
        2,
        4096,
        65536,
        16,
        max_slab_bytes,
        m3_512.kv_window_pct,
    )
    .unwrap();
    // 20% window allocates strictly more window slots (and fewer full slots) than 15% on the same KV budget.
    assert!(win_192 > win_512 && full_192 < full_512, "win_192={win_192} win_512={win_512} full_192={full_192} full_512={full_512}");
    let win_bytes_192 = win_192 as u64 * crate::blocks::WINDOW_STRIDE;
    let full_bytes_192 = full_192 as u64 * crate::blocks::FULL_STRIDE;
    assert!(win_bytes_192 + full_bytes_192 <= budget_bytes);

    // Also verify default M3 Ultra lane counts fit cleanly on their respective 192 GiB / 512 GiB KV budgets.
    let (w192_def, f192_def) = Engine::checked_serve_block_pool_counts_with_window_pct(
        160u64 << 30,
        2,
        4096,
        65536,
        m3_192.default_lanes,
        max_slab_bytes,
        m3_192.kv_window_pct,
    )
    .unwrap();
    let (w512_def, f512_def) = Engine::checked_serve_block_pool_counts_with_window_pct(
        470u64 << 30,
        2,
        4096,
        65536,
        m3_512.default_lanes,
        max_slab_bytes,
        m3_512.kv_window_pct,
    )
    .unwrap();
    assert!(w192_def > 0 && f192_def > 0 && w512_def > w192_def && f512_def > f192_def);

    // M3 Ultra default attention split target is 16 unless overridden by INK_SPLITS.
    assert_eq!(configured_split_target_default(Err(std::env::VarError::NotPresent), m3_192.decode_splits).unwrap(), 16);
    assert_eq!(configured_split_target_default(Ok("8".into()), m3_192.decode_splits).unwrap(), 8);
}

#[test]
fn native_checkpoint_nv4_gscale_and_mx8_metal_kernels() {
    use crate::gguf::{T_MX8, T_NV4};
    use objc2_metal::MTLCreateSystemDefaultDevice;

    if MTLCreateSystemDefaultDevice().is_none() {
        return;
    }
    let src = format!(
        "#define NO_MPP 1\n{}\n{}\n{}",
        include_str!("../kernels.metal"),
        include_str!("../prefill.metal"),
        include_str!("../bench_kernels.metal")
    );
    let gpu = Gpu::new_with_lang(&src, &["k_moe_gu", "k_moe_down"], false);

    // Build 1 synthetic expert per format matching Inkling-2-Mini geometry (E=2304, FF=1152, TOPK=8):
    // NV4: 18 B/32 elems, scale=0x38 (e4m3 1.0), nibble=0x2 (fp4 1.0 -> 0x22), gscale=0.5
    // MX8: 34 B/32 elems, scale=0x3C00 (fp16 1.0), elem=0x38 (e4m3 1.0)
    let gu_nv4_rb = (E / 32) * 18;
    let dn_nv4_rb = (FF / 32) * 18;
    let gu_mx8_rb = (E / 32) * 34;
    let dn_mx8_rb = (FF / 32) * 34;

    let gu_nv4_bytes = 2 * FF * gu_nv4_rb;
    let dn_nv4_bytes = E * dn_nv4_rb;
    let gu_mx8_bytes = 2 * FF * gu_mx8_rb;
    let dn_mx8_bytes = E * dn_mx8_rb;

    let mut w_bytes = Vec::with_capacity(gu_nv4_bytes + dn_nv4_bytes + gu_mx8_bytes + dn_mx8_bytes + 64);
    let fill_nv4 = |out: &mut Vec<u8>, rows: usize, rb: usize| {
        for _ in 0..rows {
            for _ in 0..(rb / 18) {
                out.extend_from_slice(&[0x38, 0x38]);
                out.extend(std::iter::repeat_n(0x22u8, 16));
            }
        }
    };
    let fill_mx8 = |out: &mut Vec<u8>, rows: usize, rb: usize| {
        for _ in 0..rows {
            for _ in 0..(rb / 34) {
                out.extend_from_slice(&0x3C00u16.to_le_bytes());
                out.extend(std::iter::repeat_n(0x38u8, 32));
            }
        }
    };

    let gu_nv4_off = w_bytes.len();
    fill_nv4(&mut w_bytes, 2 * FF, gu_nv4_rb);
    let dn_nv4_off = w_bytes.len();
    fill_nv4(&mut w_bytes, E, dn_nv4_rb);
    let gu_mx8_off = w_bytes.len();
    fill_mx8(&mut w_bytes, 2 * FF, gu_mx8_rb);
    let dn_mx8_off = w_bytes.len();
    fill_mx8(&mut w_bytes, E, dn_mx8_rb);
    let gs_off = w_bytes.len();
    w_bytes.extend_from_slice(&0.5f32.to_le_bytes());
    let w_buf = gpu.buffer_with(&w_bytes);

    let pb_buf = gpu.buffer(E * 4 * 4);
    let cs_buf = gpu.buffer(E * 3 * 4);

    let run_pair = |gu_ty: u32, gu_off: usize, gu_rb: usize, dn_ty: u32, dn_off: usize, dn_rb: usize, gs: usize| -> Vec<f32> {
        let sel_off = E;
        let act_off = E + 2 * TOPK;
        let out_off = act_off + TOPK * FF;
        let res_off = out_off + E;
        let total_f32 = res_off + E;
        let a_buf = gpu.buffer(total_f32 * 4);
        unsafe {
            let p = a_buf.contents().as_ptr() as *mut f32;
            std::ptr::write_bytes(p, 0, total_f32);
            for i in 0..E {
                *p.add(i) = 0.01;
            }
            for k in 0..TOPK {
                *p.add(sel_off + k) = 0.0; // expert 0
                *p.add(sel_off + TOPK + k) = 1.0 / TOPK as f32;
            }
        }
        let args = MoeArgs {
            logits_off: 0,
            bias_off: 0,
            sel_off: sel_off as u32,
            x_off: 0,
            norm_off: -1,
            ss_off: -1,
            ss_n: 0,
            eps: 1e-6,
            gu_lo: gu_off as u32,
            gu_hi: (gu_off >> 32) as u32,
            gu_expert_bytes: (2 * FF * gu_rb) as u32,
            gu_row_bytes: gu_rb as u32,
            act_off: act_off as u32,
            wscale: 1.0,
            beta: 10.0,
            lbeta: 0.0,
            dn_lo: dn_off as u32,
            dn_hi: (dn_off >> 32) as u32,
            dn_expert_bytes: (E * dn_rb) as u32,
            dn_row_bytes: dn_rb as u32,
            dn_type: dn_ty,
            out_off: out_off as u32,
            res_off: res_off as i32,
            cs_off: 0,
            convw_off: 0,
            gu_type: gu_ty,
            gu_gs_lo: gs as u32,
            gu_gs_hi: (gs >> 32) as u32,
            dn_gs_lo: gs as u32,
            dn_gs_hi: (gs >> 32) as u32,
            no_state_write: 1,
            pad1: 0,
        };
        let cb = gpu.cmd();
        let e = Enc::new(&cb);
        e.buf(&w_buf, 0, 0);
        e.buf(&pb_buf, 0, 1);
        e.buf(&a_buf, 0, 2);
        e.buf(&cs_buf, 0, 4);
        e.pso(&gpu.pso("k_moe_gu"));
        e.bytes(&args, 5);
        e.dispatch((FF / 2, TOPK, 1), 64);
        e.barrier();
        e.pso(&gpu.pso("k_moe_down"));
        e.bytes(&args, 5);
        e.dispatch((E / 4, 1, 1), 64);
        e.end();
        cb.commit();
        cb.waitUntilCompleted();
        let p = a_buf.contents().as_ptr() as *const f32;
        unsafe { std::slice::from_raw_parts(p.add(out_off), E).to_vec() }
    };

    let nv4_out = run_pair(T_NV4, gu_nv4_off, gu_nv4_rb, T_NV4, dn_nv4_off, dn_nv4_rb, gs_off);
    let mx8_out = run_pair(T_MX8, gu_mx8_off, gu_mx8_rb, T_MX8, dn_mx8_off, dn_mx8_rb, 0);
    assert!(nv4_out.iter().all(|v| v.is_finite() && *v > 0.0));
    assert!(mx8_out.iter().all(|v| v.is_finite() && *v > 0.0));
    // All rows share identical constant weights, so every output coordinate must agree closely.
    let spread_nv4 = nv4_out.iter().map(|&v| (v - nv4_out[0]).abs()).fold(0.0f32, f32::max);
    let spread_mx8 = mx8_out.iter().map(|&v| (v - mx8_out[0]).abs()).fold(0.0f32, f32::max);
    assert!(spread_nv4 < 1e-4, "nv4 spread {spread_nv4}");
    assert!(spread_mx8 < 1e-4, "mx8 spread {spread_mx8}");
}

#[test]
fn full_attn_decode_plan_reduces_key_reads_above_budget_and_matches_default_when_none() {
    let max_ctx = 16_384;
    // Default (None): bit-identical to decode_split_grid across all positions.
    for pos in [0usize, 63, 64, 511, 512, 1023, 1024, 4095, 4096, 8191] {
        let p = full_attn_decode_plan(pos, max_ctx, None);
        let (_, kps, _, nsplit) = decode_split_grid(false, pos, max_ctx);
        assert_eq!(p.nkeys, pos + 1);
        assert_eq!(p.kps, kps);
        assert_eq!(p.nsplit, nsplit);
        assert_eq!(p.recent_start, 0);
    }

    // Active budget = 1024: unpruned for pos < 1024, pruned to 64 sink + 960 recent for pos >= 1024.
    let budget = Some(1024usize);
    let p_in = full_attn_decode_plan(1023, max_ctx, budget);
    assert_eq!(p_in.recent_start, 0);
    assert_eq!(p_in.nkeys, 1024);

    let p_4k = full_attn_decode_plan(4607, max_ctx, budget);
    assert_eq!(p_4k.nkeys, 1024);
    assert_eq!(p_4k.recent_start, 4608 - (1024 - FULL_ATTN_SINK));
    assert!(p_4k.nsplit < decode_split_grid(false, 4607, max_ctx).3);
    assert_eq!(p_4k.nsplit, 5, "4608 keys pruned to 1024 touches split 0 (sink) + splits 14..=17");

    // Verify Layer 3 group builder drops middle splits completely when pruned.
    let ranges = vec![(0usize, 4607usize), (0usize, 4607usize)];
    let recent_starts = vec![p_4k.recent_start, p_4k.recent_start];
    let groups = build_full_decode_groups(&ranges, &recent_starts, p_4k.kps, false, |_si, blk| {
        Some((1 + blk as u32, 1))
    });
    let mut visited_splits: Vec<u32> = groups.iter().map(|g| g.abs_sp).collect();
    visited_splits.sort_unstable();
    visited_splits.dedup();
    // Middle splits 1..recent_sp_lo must NOT be dispatched at all.
    assert!(visited_splits.contains(&0));
    for skipped in 1..p_4k.recent_sp_lo as u32 {
        assert!(!visited_splits.contains(&skipped), "middle split {skipped} should be pruned");
    }
    assert!(visited_splits.contains(&(p_4k.recent_sp_lo as u32)));
    assert!(visited_splits.contains(&((4607 / p_4k.kps) as u32)));
}

#[test]
#[ignore = "requires local Inkling-2-Mini GGUF on M5"]
fn full_attn_budget_default_bit_identical_and_pruned_4k_coherent_on_m5() {
    use crate::poolgate::{Layer3Pool, StepPath};

    let model = std::env::var("INKY_TEST_MODEL").unwrap_or_else(|_| crate::default_model());
    let ctx = 4608usize;
    let eng = Engine::load(&model, ctx);
    let tk = crate::tokenizer::Tokenizer::load(&eng.g);

    // 1. Default (None) is 100% bit-identical to explicit set_full_attn_budget(None),
    //    and a budget >= seq_len is also 100% bit-identical!
    let short_prompt = "The capital of France is";
    let short_toks = tk.encode(short_prompt, true);
    eng.set_full_attn_budget(None);
    let base_logits = {
        let paged = Layer3Pool::new(&eng, 1);
        let l = paged.new_lane(&short_toks, ctx);
        paged.prefill(&[(l, 0, short_toks.len())]);
        paged.logits(0)
    };
    eng.set_full_attn_budget(Some(1024));
    let within_budget_logits = {
        let paged = Layer3Pool::new(&eng, 1);
        let l = paged.new_lane(&short_toks, ctx);
        paged.prefill(&[(l, 0, short_toks.len())]);
        paged.logits(0)
    };
    assert_eq!(base_logits.len(), within_budget_logits.len());
    assert!(
        base_logits.iter().zip(&within_budget_logits).all(|(a, b)| a.to_bits() == b.to_bits()),
        "within-budget full_attn_budget must be bit-identical to default None"
    );

    // 2. Above 4K context: compare unpruned vs --full-attn-budget 1024 on Layer 3 blocked prefill + decode.
    let mut long_toks = tk.encode("System note: remember the number 42. ", true);
    let filler = tk.encode("The quick brown fox jumps over the lazy dog near the river bank. ", false);
    while long_toks.len() < 4160 {
        long_toks.extend_from_slice(&filler);
    }
    long_toks.truncate(4160);
    let suffix = tk.encode("Now write one short English sentence about oceans:", false);
    long_toks.extend_from_slice(&suffix);
    let prompt_len = long_toks.len();
    assert!(prompt_len > 4160 && prompt_len + 32 <= ctx);

    let plan_unpruned = full_attn_decode_plan(prompt_len, ctx, None);
    let plan_pruned = full_attn_decode_plan(prompt_len, ctx, Some(1024));
    assert_eq!(plan_unpruned.nkeys, prompt_len + 1);
    assert_eq!(plan_pruned.nkeys, 1024);
    assert!(plan_pruned.nkeys * 4 <= plan_unpruned.nkeys, "expected >=4x full-attention key read reduction");
    assert!(plan_pruned.nsplit < plan_unpruned.nsplit);

    // Generate 16 greedy tokens with --full-attn-budget 1024 on Layer 3 blocked path and verify finite & coherent.
    eng.set_full_attn_budget(Some(1024));
    let paged = Layer3Pool::new(&eng, 1);
    let lane = paged.new_lane(&long_toks, ctx);
    let mut p0 = 0usize;
    while p0 < prompt_len {
        let n = (prompt_len - p0).min(1024);
        paged.prefill(&[(lane, p0, n)]);
        p0 += n;
    }
    let mut gen_ids = Vec::new();
    let mut next_tok = crate::sampler::checked_argmax(&paged.logits(0)).unwrap() as u32;
    gen_ids.push(next_tok);
    for step in 0..15usize {
        let pos = prompt_len + step;
        paged.set_token(lane, pos, next_tok);
        paged.decode(&[(lane, pos)]);
        let lg = paged.logits(0);
        assert!(lg.iter().all(|x| x.is_finite()), "non-finite logit at pruned decode step {step}");
        next_tok = crate::sampler::checked_argmax(&lg).unwrap() as u32;
        gen_ids.push(next_tok);
    }
    let decoded: String = gen_ids.iter().flat_map(|&id| tk.decode_bytes(id)).map(char::from).collect();
    eprintln!(
        "[full_attn_budget_m5] prompt_len={prompt_len} keys: {} -> {} ({:.2}x reduction), splits: {} -> {}, gen={:?}",
        plan_unpruned.nkeys,
        plan_pruned.nkeys,
        plan_unpruned.nkeys as f64 / plan_pruned.nkeys as f64,
        plan_unpruned.nsplit,
        plan_pruned.nsplit,
        decoded
    );
    assert!(!decoded.trim().is_empty(), "pruned 4K generation produced empty text");
    eng.set_full_attn_budget(None);
}

#[test]
#[ignore = "requires Metal GPU on M5"]
fn sub4bit_quant_metal_kernels_match_cpu_and_save_bytes() {
    use objc2_metal::{MTLBuffer, MTLCommandBuffer};

    fn f32_to_f16_bits(f: f32) -> u16 {
        let b = f.to_bits();
        let sign = ((b >> 16) as u16) & 0x8000;
        let exp = ((b >> 23) & 0xFF) as i32 - 127 + 15;
        let man = b & 0x7FFFFF;
        if exp >= 31 {
            return sign | 0x7C00;
        }
        if exp <= 0 {
            return sign;
        }
        let h = ((exp as u32) << 10) | (man >> 13);
        let rem = man & 0x1FFF;
        let h = if rem > 0x1000 || (rem == 0x1000 && (h & 1) == 1) { h + 1 } else { h };
        sign | (h as u16)
    }

    fn f16_to_f32(h: u16) -> f32 {
        let s = if (h & 0x8000) != 0 { -1.0f32 } else { 1.0f32 };
        let e = ((h >> 10) & 31) as i32;
        let m = (h & 1023) as f32;
        if e == 0 {
            s * (m / 1024.0) * 2f32.powi(-14)
        } else {
            s * (1.0 + m / 1024.0) * 2f32.powi(e - 15)
        }
    }

    fn encode_q3k_row(w: &[f32]) -> (Vec<u8>, Vec<f32>) {
        let nb = w.len() / 256;
        let mut out = vec![0u8; nb * 110];
        let mut dq = vec![0f32; w.len()];
        for blk in 0..nb {
            let xb = &w[blk * 256..(blk + 1) * 256];
            let o = &mut out[blk * 110..(blk + 1) * 110];
            let mut sub_scales = [0f32; 16];
            let mut max_abs = 0f32;
            for ib in 0..16 {
                let amax = xb[ib * 16..(ib + 1) * 16].iter().fold(0f32, |a, &v| a.max(v.abs()));
                let s = amax / 3.5;
                sub_scales[ib] = s;
                max_abs = max_abs.max(s.abs());
            }
            if max_abs < 1e-12 {
                continue;
            }
            let dh = f32_to_f16_bits(max_abs / 31.0);
            o[108..110].copy_from_slice(&dh.to_le_bytes());
            let d = f16_to_f32(dh);
            let mut sc_int = [0i32; 16];
            for ib in 0..16 {
                let sv = (sub_scales[ib] / d).round().clamp(-32.0, 31.0) as i32;
                sc_int[ib] = sv;
                let u = (sv + 32) as u8;
                let j = ib & 3;
                if ib < 8 {
                    o[96 + ib] |= u & 0x0F;
                } else {
                    o[96 + ib - 8] |= (u & 0x0F) << 4;
                }
                o[96 + 8 + j] |= ((u >> 4) & 0x03) << (2 * (ib >> 2));
            }
            for n in 0..2 {
                for g in 0..4 {
                    let sh = 2 * g;
                    let m = 1u8 << (4 * n + g);
                    for hp in 0..2 {
                        let is = 8 * n + 2 * g + hp;
                        let dl = d * (sc_int[is] as f32);
                        for i in 0..16 {
                            let wi = 128 * n + 32 * g + 16 * hp + i;
                            let q = if dl.abs() > 1e-12 {
                                (xb[wi] / dl).round().clamp(-4.0, 3.0) as i32
                            } else {
                                0
                            };
                            let u = (q + 4) as u8;
                            let idx = 16 * hp + i;
                            o[32 + 32 * n + idx] |= (u & 3) << sh;
                            if u >= 4 {
                                o[idx] |= m;
                            }
                            dq[blk * 256 + wi] = dl * (q as f32);
                        }
                    }
                }
            }
        }
        (out, dq)
    }

    fn encode_q2k_row(w: &[f32]) -> (Vec<u8>, Vec<f32>) {
        let nb = w.len() / 256;
        let mut out = vec![0u8; nb * 84];
        let mut dq = vec![0f32; w.len()];
        for blk in 0..nb {
            let xb = &w[blk * 256..(blk + 1) * 256];
            let o = &mut out[blk * 84..(blk + 1) * 84];
            let mut sc_f = [0f32; 16];
            let mut min_f = [0f32; 16];
            let (mut ms, mut mm) = (0f32, 0f32);
            for ib in 0..16 {
                let sub = &xb[ib * 16..(ib + 1) * 16];
                let lo = sub.iter().fold(0f32, |a, &v| a.min(v));
                let hi = sub.iter().fold(lo, |a, &v| a.max(v));
                sc_f[ib] = (hi - lo) / 3.0;
                min_f[ib] = -lo;
                ms = ms.max(sc_f[ib]);
                mm = mm.max(min_f[ib]);
            }
            let dh = if ms > 1e-12 { f32_to_f16_bits(ms / 15.0) } else { 0 };
            let mh = if mm > 1e-12 { f32_to_f16_bits(mm / 15.0) } else { 0 };
            o[80..82].copy_from_slice(&dh.to_le_bytes());
            o[82..84].copy_from_slice(&mh.to_le_bytes());
            let (d, dmin) = (f16_to_f32(dh), f16_to_f32(mh));
            for ib in 0..16 {
                let ls = if d > 0.0 { (sc_f[ib] / d).round().clamp(0.0, 15.0) as u8 } else { 0 };
                let lm = if dmin > 0.0 { (min_f[ib] / dmin).round().clamp(0.0, 15.0) as u8 } else { 0 };
                o[ib] = ls | (lm << 4);
            }
            for n in 0..2 {
                for g in 0..4 {
                    let sh = 2 * g;
                    for hp in 0..2 {
                        let sc = o[8 * n + 2 * g + hp];
                        let dl = d * ((sc & 0x0F) as f32);
                        let ml = dmin * ((sc >> 4) as f32);
                        for i in 0..16 {
                            let wi = 128 * n + 32 * g + 16 * hp + i;
                            let q = if dl > 0.0 { ((xb[wi] + ml) / dl).round().clamp(0.0, 3.0) as u8 } else { 0 };
                            o[16 + 32 * n + 16 * hp + i] |= q << sh;
                            dq[blk * 256 + wi] = dl * (q as f32) - ml;
                        }
                    }
                }
            }
        }
        (out, dq)
    }

    fn encode_q3_0_row(w: &[f32]) -> (Vec<u8>, Vec<f32>) {
        let nb = w.len() / 32;
        let mut out = vec![0u8; nb * 14];
        let mut dq = vec![0f32; w.len()];
        for blk in 0..nb {
            let xb = &w[blk * 32..(blk + 1) * 32];
            let o = &mut out[blk * 14..(blk + 1) * 14];
            let amax = xb.iter().fold(0f32, |a, &v| a.max(v.abs()));
            if amax < 1e-12 {
                continue;
            }
            let dh = f32_to_f16_bits(amax / 3.5);
            o[0..2].copy_from_slice(&dh.to_le_bytes());
            let d = f16_to_f32(dh);
            let mut qh = 0u32;
            for j in 0..32 {
                let q = (xb[j] / d).round().clamp(-4.0, 3.0) as i32;
                let u = (q + 4) as u32;
                o[6 + (j >> 2)] |= ((u & 3) as u8) << ((j & 3) * 2);
                if (u & 4) != 0 {
                    qh |= 1u32 << j;
                }
                dq[blk * 32 + j] = d * (q as f32);
            }
            o[2..6].copy_from_slice(&qh.to_le_bytes());
        }
        (out, dq)
    }

    let src = format!(
        "{}\n{}\n{}",
        include_str!("../kernels.metal"),
        include_str!("../prefill.metal"),
        include_str!("../bench_kernels.metal")
    );
    let gpu = Gpu::new(&src, &["k_mv", "k_gemm"]);

    let rows = 64usize;
    let k = 512usize;
    let x: Vec<f32> = (0..k).map(|i| 0.5 + ((i as f32) * 0.113).sin() * 0.7 + ((i as f32) * 0.37).cos() * 0.3).collect();

    for (label, wtype, encode_fn, row_bytes, ref_row_bytes) in [
        ("Q3_K", T_Q3_K, encode_q3k_row as fn(&[f32]) -> (Vec<u8>, Vec<f32>), (k / 256) * 110, (k / 256) * 144),
        ("Q2_K", T_Q2_K, encode_q2k_row as fn(&[f32]) -> (Vec<u8>, Vec<f32>), (k / 256) * 84, (k / 256) * 144),
        ("Q3_0", T_Q3_0, encode_q3_0_row as fn(&[f32]) -> (Vec<u8>, Vec<f32>), (k / 32) * 14, (k / 32) * 22),
    ] {
        assert!(row_bytes < ref_row_bytes);
        let mut w_bytes = Vec::with_capacity(rows * row_bytes);
        let mut want_mv = vec![0f32; rows];
        let mut want_f32 = vec![0f32; rows];
        let mut all_orig = Vec::with_capacity(rows * k);
        let mut all_dq = Vec::with_capacity(rows * k);
        for r in 0..rows {
            let bias = ((r as f32) - 31.5) * 0.015;
            let row_w: Vec<f32> = (0..k)
                .map(|c| bias + (((r * 131 + c * 17) as f32) * 0.097).sin() * 0.4 + (((r * 29 + c * 7) as f32) * 0.23).cos() * 0.25)
                .collect();
            let (enc, dq) = encode_fn(&row_w);
            assert_eq!(enc.len(), row_bytes);
            w_bytes.extend_from_slice(&enc);
            all_orig.extend_from_slice(&row_w);
            all_dq.extend_from_slice(&dq);
            want_mv[r] = dq.iter().zip(&x).map(|(a, b)| a * b).sum();
            want_f32[r] = row_w.iter().zip(&x).map(|(a, b)| a * b).sum();
        }
        let w_dot: f64 = all_dq.iter().zip(&all_orig).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
        let w_na: f64 = all_dq.iter().map(|&a| (a as f64) * (a as f64)).sum::<f64>().sqrt();
        let w_nb: f64 = all_orig.iter().map(|&b| (b as f64) * (b as f64)).sum::<f64>().sqrt();
        let w_cos = w_dot / (w_na * w_nb);

        let wbuf = gpu.buffer_with(&w_bytes);
        let pbuf = gpu.buffer(256);
        let csbuf = gpu.buffer(256);
        let ctrbuf = gpu.buffer(256);
        let mut arena = vec![0f32; k + rows * 2];
        arena[..k].copy_from_slice(&x);
        let arena_bytes: Vec<u8> = arena.iter().flat_map(|f| f.to_le_bytes()).collect();
        let abuf = gpu.buffer_with(&arena_bytes);

        // 1. Decode matvec (`k_mv`)
        let mut mv_args = MvArgs { nseg: 1, ..Default::default() };
        mv_args.seg[0] = Seg {
            w_lo: 0, w_hi: 0, row_bytes: row_bytes as u32, wtype,
            nrows: rows as u32, k: k as u32, tg_start: 0, in_off: 0,
            in2_off: -1, norm_off: -1, ss_off: -1, ss_n: 0,
            out_off: k as u32, epi: 0, res_off: -1, cs_off: 0,
            convw_off: 0, pad: [0; 3],
        };
        let cb = gpu.cmd();
        {
            let e = Enc::new(&cb);
            e.pso(&gpu.pso("k_mv"));
            e.buf(&wbuf, 0, 0);
            e.buf(&pbuf, 0, 1);
            e.buf(&abuf, 0, 2);
            e.buf(&csbuf, 0, 4);
            e.bytes(&mv_args, 5);
            e.buf(&ctrbuf, 0, 7);
            e.dispatch((rows.div_ceil(8), 1, 1), 128);
            e.end();
        }
        cb.commit();
        cb.waitUntilCompleted();
        let got_mv = unsafe { std::slice::from_raw_parts((abuf.contents().as_ptr() as *const f32).add(k), rows) };
        let max_mv_err = got_mv.iter().zip(&want_mv).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(max_mv_err < 1e-3, "{label} k_mv GPU vs CPU max_abs_err={max_mv_err}");

        // 2. Prefill GEMM (`k_gemm` via `deq16`)
        let mut g_args = GemmArgs { nseg: 1, t: 1, pad: [0; 2], seg: [GSeg::default(); 10] };
        g_args.seg[0] = GSeg {
            w_lo: 0, w_hi: 0, row_bytes: row_bytes as u32, wtype,
            nrows: rows as u32, k: k as u32, tile_start: 0, in_off: 0,
            out_off: (k + rows) as u32, ldo: rows as u32, wsrc: 0, in2: 0,
        };
        let cb2 = gpu.cmd();
        {
            let e = Enc::new(&cb2);
            e.pso(&gpu.pso("k_gemm"));
            e.buf(&wbuf, 0, 0);
            e.buf(&pbuf, 0, 1);
            e.buf(&abuf, 0, 2);
            e.bytes(&g_args, 5);
            e.dispatch((rows.div_ceil(64), 1, 1), 128);
            e.end();
        }
        cb2.commit();
        cb2.waitUntilCompleted();
        let got_gemm = unsafe { std::slice::from_raw_parts((abuf.contents().as_ptr() as *const f32).add(k + rows), rows) };
        let max_gemm_err = got_gemm.iter().zip(&want_mv).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(max_gemm_err < 0.05, "{label} k_gemm GPU vs CPU max_abs_err={max_gemm_err}");

        // Cosine similarity vs exact f32 matvec.
        let dot: f64 = got_mv.iter().zip(&want_f32).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
        let na: f64 = got_mv.iter().map(|&a| (a as f64) * (a as f64)).sum::<f64>().sqrt();
        let nb: f64 = want_f32.iter().map(|&b| (b as f64) * (b as f64)).sum::<f64>().sqrt();
        let cos = dot / (na * nb);
        let savings_pct = 100.0 * (1.0 - (row_bytes as f64) / (ref_row_bytes as f64));
        eprintln!(
            "[sub4bit_m5] {label}: row_bytes={row_bytes} vs ref={ref_row_bytes} ({savings_pct:.1}% saved) | k_mv_err={max_mv_err:.6} k_gemm_err={max_gemm_err:.6} | w_cos={w_cos:.5} out_cos={cos:.5}"
        );
        let min_cos = if wtype == T_Q2_K { 0.94 } else { 0.985 };
        assert!(w_cos >= min_cos, "{label} weight cosine {w_cos} < {min_cos}");
        assert!(cos >= min_cos, "{label} output cosine {cos} < {min_cos}");
    }
}

#[test]
#[ignore = "requires local Inkling-2-Mini GGUF on M5"]
fn sub4bit_quant_real_model_lmhead_logits_cosine_and_top1_on_m5() {
    use objc2_metal::{MTLBuffer, MTLCommandBuffer};

    fn f32_to_f16(f: f32) -> u16 {
        let b = f.to_bits();
        let sign = ((b >> 16) as u16) & 0x8000;
        let exp = ((b >> 23) & 0xFF) as i32 - 127 + 15;
        let man = b & 0x7FFFFF;
        if exp >= 31 { return sign | 0x7C00; }
        if exp <= 0 { return sign; }
        let h = ((exp as u32) << 10) | (man >> 13);
        let rem = man & 0x1FFF;
        let h = if rem > 0x1000 || (rem == 0x1000 && (h & 1) == 1) { h + 1 } else { h };
        sign | (h as u16)
    }
    fn f16_to_f32(h: u16) -> f32 {
        let s = if (h & 0x8000) != 0 { -1.0f32 } else { 1.0f32 };
        let e = ((h >> 10) & 31) as i32;
        let m = (h & 1023) as f32;
        if e == 0 { s * (m / 1024.0) * 2f32.powi(-14) } else { s * (1.0 + m / 1024.0) * 2f32.powi(e - 15) }
    }
    fn dequant_q6k_row(row: &[u8], out: &mut [f32]) {
        for blk in 0..(out.len() / 256) {
            let o = &row[blk * 210..(blk + 1) * 210];
            let d = f16_to_f32(u16::from_le_bytes([o[208], o[209]]));
            let y = &mut out[blk * 256..(blk + 1) * 256];
            for n in 0..2 {
                let ql = &o[64 * n..];
                let qh = &o[128 + 32 * n..];
                let sc = &o[192 + 8 * n..];
                for i in 0..32 {
                    let is = i / 16;
                    let q1 = ((ql[i] & 15) | ((qh[i] & 3) << 4)) as i32 - 32;
                    let q2 = ((ql[i + 32] & 15) | (((qh[i] >> 2) & 3) << 4)) as i32 - 32;
                    let q3 = ((ql[i] >> 4) | (((qh[i] >> 4) & 3) << 4)) as i32 - 32;
                    let q4 = ((ql[i + 32] >> 4) | (((qh[i] >> 6) & 3) << 4)) as i32 - 32;
                    y[128 * n + i] = d * (sc[is] as i8 as f32) * (q1 as f32);
                    y[128 * n + i + 32] = d * (sc[is + 2] as i8 as f32) * (q2 as f32);
                    y[128 * n + i + 64] = d * (sc[is + 4] as i8 as f32) * (q3 as f32);
                    y[128 * n + i + 96] = d * (sc[is + 6] as i8 as f32) * (q4 as f32);
                }
            }
        }
    }
    fn quant_q3k_row(w: &[f32], out: &mut [u8]) {
        out.fill(0);
        for blk in 0..(w.len() / 256) {
            let xb = &w[blk * 256..(blk + 1) * 256];
            let o = &mut out[blk * 110..(blk + 1) * 110];
            let mut sub_s = [0f32; 16];
            let mut max_abs = 0f32;
            for ib in 0..16 {
                let amax = xb[ib * 16..(ib + 1) * 16].iter().fold(0f32, |a, &v| a.max(v.abs()));
                let s = amax / 3.5;
                sub_s[ib] = s;
                max_abs = max_abs.max(s);
            }
            if max_abs < 1e-12 { continue; }
            let dh = f32_to_f16(max_abs / 31.0);
            o[108..110].copy_from_slice(&dh.to_le_bytes());
            let d = f16_to_f32(dh);
            let mut sc_int = [0i32; 16];
            for ib in 0..16 {
                let sv = (sub_s[ib] / d).round().clamp(-32.0, 31.0) as i32;
                sc_int[ib] = sv;
                let u = (sv + 32) as u8;
                let j = ib & 3;
                if ib < 8 { o[96 + ib] |= u & 0x0F; } else { o[96 + ib - 8] |= (u & 0x0F) << 4; }
                o[96 + 8 + j] |= ((u >> 4) & 0x03) << (2 * (ib >> 2));
            }
            for n in 0..2 {
                for g in 0..4 {
                    let sh = 2 * g;
                    let m = 1u8 << (4 * n + g);
                    for hp in 0..2 {
                        let dl = d * (sc_int[8 * n + 2 * g + hp] as f32);
                        for i in 0..16 {
                            let wi = 128 * n + 32 * g + 16 * hp + i;
                            let q = if dl.abs() > 1e-12 { (xb[wi] / dl).round().clamp(-4.0, 3.0) as i32 } else { 0 };
                            let u = (q + 4) as u8;
                            let idx = 16 * hp + i;
                            o[32 + 32 * n + idx] |= (u & 3) << sh;
                            if u >= 4 { o[idx] |= m; }
                        }
                    }
                }
            }
        }
    }
    fn quant_q2k_row(w: &[f32], out: &mut [u8]) {
        out.fill(0);
        for blk in 0..(w.len() / 256) {
            let xb = &w[blk * 256..(blk + 1) * 256];
            let o = &mut out[blk * 84..(blk + 1) * 84];
            let mut sc_f = [0f32; 16];
            let mut min_f = [0f32; 16];
            let (mut ms, mut mm) = (0f32, 0f32);
            for ib in 0..16 {
                let sub = &xb[ib * 16..(ib + 1) * 16];
                let lo = sub.iter().fold(0f32, |a, &v| a.min(v));
                let hi = sub.iter().fold(lo, |a, &v| a.max(v));
                sc_f[ib] = (hi - lo) / 3.0;
                min_f[ib] = -lo;
                ms = ms.max(sc_f[ib]);
                mm = mm.max(min_f[ib]);
            }
            let dh = if ms > 1e-12 { f32_to_f16(ms / 15.0) } else { 0 };
            let mh = if mm > 1e-12 { f32_to_f16(mm / 15.0) } else { 0 };
            o[80..82].copy_from_slice(&dh.to_le_bytes());
            o[82..84].copy_from_slice(&mh.to_le_bytes());
            let (d, dmin) = (f16_to_f32(dh), f16_to_f32(mh));
            for ib in 0..16 {
                let ls = if d > 0.0 { (sc_f[ib] / d).round().clamp(0.0, 15.0) as u8 } else { 0 };
                let lm = if dmin > 0.0 { (min_f[ib] / dmin).round().clamp(0.0, 15.0) as u8 } else { 0 };
                o[ib] = ls | (lm << 4);
            }
            for n in 0..2 {
                for g in 0..4 {
                    let sh = 2 * g;
                    for hp in 0..2 {
                        let sc = o[8 * n + 2 * g + hp];
                        let dl = d * ((sc & 0x0F) as f32);
                        let ml = dmin * ((sc >> 4) as f32);
                        for i in 0..16 {
                            let wi = 128 * n + 32 * g + 16 * hp + i;
                            let q = if dl > 0.0 { ((xb[wi] + ml) / dl).round().clamp(0.0, 3.0) as u8 } else { 0 };
                            o[16 + 32 * n + 16 * hp + i] |= q << sh;
                        }
                    }
                }
            }
        }
    }

    let model = std::env::var("INKY_TEST_MODEL").unwrap_or_else(|_| crate::default_model());
    let eng = Engine::load(&model, 128);
    let tk = crate::tokenizer::Tokenizer::load(&eng.g);

    // Collect real final normalized hidden states `ar.fout` across 5 diverse prompts.
    let prompts = [
        "The capital of France is",
        "In Rust, a HashMap maps keys to",
        "2 + 2 =",
        "Water freezes at 0 degrees",
        "fn main() { println!(\"Hello,",
    ];
    let mut hiddens: Vec<Vec<f32>> = Vec::with_capacity(prompts.len());
    let mut base_logits_all: Vec<Vec<f32>> = Vec::with_capacity(prompts.len());
    let lane = Lane::new(&eng);
    let run = eng.on(&lane);
    for prompt in prompts {
        run.reset();
        let toks = tk.encode(prompt, true);
        run.set_tokens(0, &toks);
        let cb = eng.gpu.cmd();
        for p in 0..toks.len() {
            let last = p + 1 == toks.len();
            run.encode_step(&cb, p, last, false);
        }
        cb.commit();
        cb.waitUntilCompleted();
        let act = eng.act.borrow();
        let fptr = act.contents().as_ptr() as *const f32;
        let h = unsafe { std::slice::from_raw_parts(fptr.add(eng.ar.fout as usize), E) }.to_vec();
        let lg = unsafe { std::slice::from_raw_parts(fptr.add(eng.ar.logits as usize), eng.n_vocab) }.to_vec();
        hiddens.push(h);
        base_logits_all.push(lg);
    }

    // Re-quantize the real LM-head `output.weight` (Q6_K, [2304, N_VOCAB_PAD]) into Q3_K and Q2_K in RAM.
    let out_t = eng.g.opt("output.weight").expect("output.weight");
    assert_eq!(out_t.ty, T_Q6_K, "expected Q6_K output.weight in Q4_K_M GGUF");
    let raw_out = eng.g.bytes(out_t);
    let n_rows = eng.n_vocab;
    let q3k_rb = (E / 256) * 110;
    let q2k_rb = (E / 256) * 84;
    let mut q3k_buf = vec![0u8; n_rows * q3k_rb];
    let mut q2k_buf = vec![0u8; n_rows * q2k_rb];
    let mut tmp_f32 = vec![0f32; E];
    for r in 0..n_rows {
        dequant_q6k_row(&raw_out[r * out_t.row_bytes..(r + 1) * out_t.row_bytes], &mut tmp_f32);
        quant_q3k_row(&tmp_f32, &mut q3k_buf[r * q3k_rb..(r + 1) * q3k_rb]);
        quant_q2k_row(&tmp_f32, &mut q2k_buf[r * q2k_rb..(r + 1) * q2k_rb]);
    }

    let pbuf = eng.gpu.buffer(256);
    let csbuf = eng.gpu.buffer(256);
    let ctrbuf = eng.gpu.buffer(256);
    let q6k_bytes = n_rows * out_t.row_bytes;
    let q4k_equiv_bytes = n_rows * (E / 256) * 144;
    for (label, wtype, wdata, row_bytes, min_cos) in [
        ("Q3_K", T_Q3_K, &q3k_buf, q3k_rb, 0.990f64),
        ("Q2_K", T_Q2_K, &q2k_buf, q2k_rb, 0.960f64),
    ] {
        let wbuf = eng.gpu.buffer_with(wdata);
        let mut cos_sum = 0.0f64;
        let mut top1_match = 0usize;
        for (pi, h) in hiddens.iter().enumerate() {
            let mut arena = vec![0f32; E + n_rows];
            arena[..E].copy_from_slice(h);
            let abytes: Vec<u8> = arena.iter().flat_map(|f| f.to_le_bytes()).collect();
            let abuf = eng.gpu.buffer_with(&abytes);
            let mut mv_args = MvArgs { nseg: 1, ..Default::default() };
            mv_args.seg[0] = Seg {
                w_lo: 0, w_hi: 0, row_bytes: row_bytes as u32, wtype,
                nrows: n_rows as u32, k: E as u32, tg_start: 0, in_off: 0,
                in2_off: -1, norm_off: -1, ss_off: -1, ss_n: 0,
                out_off: E as u32, epi: 0, res_off: -1, cs_off: 0,
                convw_off: 0, pad: [0; 3],
            };
            let cb = eng.gpu.cmd();
            {
                let e = Enc::new(&cb);
                e.pso(&eng.gpu.pso("k_mv"));
                e.buf(&wbuf, 0, 0);
                e.buf(&pbuf, 0, 1);
                e.buf(&abuf, 0, 2);
                e.buf(&csbuf, 0, 4);
                e.bytes(&mv_args, 5);
                e.buf(&ctrbuf, 0, 7);
                e.dispatch((n_rows.div_ceil(8), 1, 1), 128);
                e.end();
            }
            cb.commit();
            cb.waitUntilCompleted();
            let got = unsafe { std::slice::from_raw_parts((abuf.contents().as_ptr() as *const f32).add(E), n_rows) };
            let want = &base_logits_all[pi];
            let dot: f64 = got.iter().zip(want).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
            let na: f64 = got.iter().map(|&a| (a as f64) * (a as f64)).sum::<f64>().sqrt();
            let nb: f64 = want.iter().map(|&b| (b as f64) * (b as f64)).sum::<f64>().sqrt();
            cos_sum += dot / (na * nb);
            let got_top1 = crate::sampler::checked_argmax(got).unwrap();
            let want_top1 = crate::sampler::checked_argmax(want).unwrap();
            if got_top1 == want_top1 {
                top1_match += 1;
            }
        }
        let mean_cos = cos_sum / (prompts.len() as f64);
        let save_vs_q6k = 100.0 * (1.0 - (wdata.len() as f64) / (q6k_bytes as f64));
        let save_vs_q4k = 100.0 * (1.0 - (wdata.len() as f64) / (q4k_equiv_bytes as f64));
        eprintln!(
            "[real_lmhead_m5] {label}: {:.1} MiB ({save_vs_q4k:.1}% smaller than Q4_K, {save_vs_q6k:.1}% smaller than Q6_K) | mean_logit_cos={mean_cos:.5} | top1={top1_match}/{}",
            wdata.len() as f64 / (1024.0 * 1024.0),
            prompts.len()
        );
        assert!(mean_cos >= min_cos, "{label} real LM-head logit cosine {mean_cos} < {min_cos}");
        assert!(top1_match >= 4, "{label} real LM-head top-1 agreement {top1_match}/{} too low", prompts.len());
    }
}

#[test]
#[ignore = "slow: runs in nightly unit-extras"]
fn paged_verify_kv_snapshot_and_restore_covers_all_48_loop_passes() {
    use crate::blocks::{metal_in_slot_byte_offset, BlockEntry, BlockIndex, BlockKind, BlockPools, BlockTable, Kv, Slot};
    let mut pools = BlockPools::with_capacities(4, 4, 2).unwrap();
    let mut tbl = BlockTable::new(4).unwrap();
    let win_slot = Slot::new(1).unwrap();
    let full_slot = Slot::new(1).unwrap();
    let win_off = pools.window.take(win_slot).unwrap();
    let full_off = pools.full.take(full_slot).unwrap();
    let win_gen = pools.window.record(win_slot).unwrap().generation();
    let full_gen = pools.full.record(full_slot).unwrap().generation();
    tbl.set(BlockKind::Window, BlockIndex::new(0), Some(BlockEntry::new(win_slot, win_gen, win_off, BlockKind::Window, 2))).unwrap();
    tbl.set(BlockKind::Full, BlockIndex::new(0), Some(BlockEntry::new(full_slot, full_gen, full_off, BlockKind::Full, 2))).unwrap();

    let loop_n = LOOP_END - LOOP_START;
    let mut slot_kind = Vec::with_capacity(N_SLOT);
    let (mut swa_i, mut full_i) = (0usize, 0usize);
    for ip in 0..N_SLOT {
        let phys = if ip < N_PHYS { ip } else { LOOP_START + (ip - N_PHYS) % loop_n };
        let swa = !(phys + 1).is_multiple_of(BLOCK);
        if swa {
            slot_kind.push((true, swa_i));
            swa_i += 1;
        } else {
            slot_kind.push((false, full_i));
            full_i += 1;
        }
    }
    assert_eq!(slot_kind.len(), N_SLOT);

    let pos = 7usize;
    let kvb = 2u32;
    let row_bytes = HD * (kvb as usize);
    // Stamp every single pass (0..48, including loop passes 1 and 2 at 24..48) with a distinct pre-verify pattern.
    for (slot_idx, &(swa, pass_idx)) in slot_kind.iter().enumerate() {
        let kind = if swa { BlockKind::Window } else { BlockKind::Full };
        let entry = tbl.get(kind, BlockIndex::new(0)).unwrap().unwrap();
        let bytes = pools.of_mut(kind).slot_bytes_mut(entry.slot()).unwrap();
        for (pi, plane) in [Kv::Key, Kv::Value].into_iter().enumerate() {
            for h in 0..NKV as u32 {
                let off = metal_in_slot_byte_offset(kind, kvb, pass_idx as u32, plane, h, pos as u32).unwrap() as usize;
                let tag = ((slot_idx as u8).wrapping_mul(3)).wrapping_add((pi as u8) * 100).wrapping_add(h as u8) | 1;
                bytes[off..off + row_bytes].fill(tag);
            }
        }
    }

    let undo = snapshot_paged_kv_pos(&pools, &tbl, &slot_kind, kvb, pos);
    assert_eq!(undo.rows.len(), N_SLOT * 2 * NKV * row_bytes);

    // Corrupt all 48 passes (simulating a rejected speculative draft write).
    for &(swa, pass_idx) in &slot_kind {
        let kind = if swa { BlockKind::Window } else { BlockKind::Full };
        let entry = tbl.get(kind, BlockIndex::new(0)).unwrap().unwrap();
        let bytes = pools.of_mut(kind).slot_bytes_mut(entry.slot()).unwrap();
        for plane in [Kv::Key, Kv::Value] {
            for h in 0..NKV as u32 {
                let off = metal_in_slot_byte_offset(kind, kvb, pass_idx as u32, plane, h, pos as u32).unwrap() as usize;
                bytes[off..off + row_bytes].fill(0xEE);
            }
        }
    }

    restore_paged_kv_pos(&mut pools, &tbl, &slot_kind, kvb, &undo);

    // Verify all 48 passes — specifically including loop passes 24..48 — are restored byte-for-byte.
    for (slot_idx, &(swa, pass_idx)) in slot_kind.iter().enumerate() {
        let kind = if swa { BlockKind::Window } else { BlockKind::Full };
        let entry = tbl.get(kind, BlockIndex::new(0)).unwrap().unwrap();
        let bytes = pools.of(kind).slot_bytes(entry.slot()).unwrap();
        for (pi, plane) in [Kv::Key, Kv::Value].into_iter().enumerate() {
            for h in 0..NKV as u32 {
                let off = metal_in_slot_byte_offset(kind, kvb, pass_idx as u32, plane, h, pos as u32).unwrap() as usize;
                let want = ((slot_idx as u8).wrapping_mul(3)).wrapping_add((pi as u8) * 100).wrapping_add(h as u8) | 1;
                assert!(
                    bytes[off..off + row_bytes].iter().all(|&b| b == want),
                    "slot {slot_idx} (kind={kind:?}, pass={pass_idx}, plane={plane:?}, head={h}) was not restored"
                );
            }
        }
    }
    // Also verify `restore_paged_kv_pos` marked the Full block's sketch dirty (`valid_len == 0`).
    let full_entry = tbl.get(BlockKind::Full, BlockIndex::new(0)).unwrap().unwrap();
    assert_eq!(pools.full.slot_sketch_valid_len(full_entry.slot()).unwrap(), 0);
}

#[test]
fn sparse_full_decode_plan_passthrough_and_active_retrieval_invariants() {
    let max_ctx = 65_536usize;

    // 1. Disabled (`None`) is always passthrough across all context lengths.
    for pos in [0usize, 63, 1535, 1536, 16_383, 65_535] {
        let p = sparse_full_decode_plan(pos, max_ctx, None, 4);
        assert!(p.passthrough, "None must always passthrough at pos={pos}");
    }

    // 2. Exact boundary for `anchors = 4, recent = 16, topk = 4` -> `24 * 64 = 1,536` tokens:
    //    `pos <= 1535` (`full_nkeys <= 1,536`) is passthrough; `pos == 1536` (`1,537` keys, `25` blocks) is active!
    for pos in [0usize, 63, 255, 1023, 1534, 1535] {
        let p = sparse_full_decode_plan(pos, max_ctx, Some(4), 4);
        assert!(p.passthrough, "pos={pos} (nkeys={}) must passthrough", pos + 1);
    }
    let p_active = sparse_full_decode_plan(1536, max_ctx, Some(4), 4);
    assert!(!p_active.passthrough);
    assert_eq!(p_active.total_blocks, 25);
    assert_eq!(p_active.anchor_blocks, 4);
    assert_eq!(p_active.far_start_blk, 4);
    assert_eq!(p_active.n_far_blocks, 5);
    assert_eq!(p_active.recent_start_blk, 9);
    assert_eq!(p_active.top_k, 4);
    assert_eq!(p_active.total_sel_blocks, 24);
    assert!(p_active.nsplit >= 1 && p_active.nsplit <= split_scratch_slots(max_ctx));

    // 3. Production fleet setting (`--sparse-topk 128`, `--sparse-anchors 4`):
    //    `< 9,472` tokens (`148` blocks) pays zero overhead; `65,536` tokens selects `148` blocks (`6.9x` reduction).
    assert!(sparse_full_decode_plan(9471, max_ctx, Some(128), 4).passthrough);
    let p_9472 = sparse_full_decode_plan(9472, max_ctx, Some(128), 4);
    assert!(!p_9472.passthrough);
    assert_eq!(p_9472.total_sel_blocks, 148);

    let p_64k = sparse_full_decode_plan(65_535, max_ctx, Some(128), 4);
    assert!(!p_64k.passthrough);
    assert_eq!(p_64k.total_blocks, 1024);
    assert_eq!(p_64k.anchor_blocks, 4);
    assert_eq!(p_64k.recent_start_blk, 1008);
    assert_eq!(p_64k.n_far_blocks, 1004);
    assert_eq!(p_64k.top_k, 128);
    assert_eq!(p_64k.total_sel_blocks, 148);
    assert!(p_64k.nsplit <= split_scratch_slots(max_ctx));

    // 4. `--sparse-anchors 0` with `--sparse-topk 2`: threshold is `(0 + 16 + 2) * 64 = 1,152` tokens.
    assert!(sparse_full_decode_plan(1151, 4096, Some(2), 0).passthrough);
    let p_zero_anc = sparse_full_decode_plan(1152, 4096, Some(2), 0);
    assert!(!p_zero_anc.passthrough);
    assert_eq!(p_zero_anc.anchor_blocks, 0);
    assert_eq!(p_zero_anc.far_start_blk, 0);
    assert_eq!(p_zero_anc.n_far_blocks, 3);
    assert_eq!(p_zero_anc.top_k, 2);
    assert_eq!(p_zero_anc.total_sel_blocks, 18);
}

#[test]
fn sparse_topk_pool_budget_clamp_and_zero_default_overhead() {
    use crate::blocks::{stride_at, BlockKind, FULL_SKETCH_BYTES, FULL_STRIDE};

    // 1. `effective_full_slot_bytes` adds 0 bytes when `--sparse-topk` is disabled and `FULL_SKETCH_BYTES` when enabled.
    assert_eq!(Engine::effective_full_slot_bytes(2, false).unwrap(), FULL_STRIDE);
    assert_eq!(
        Engine::effective_full_slot_bytes(2, true).unwrap(),
        FULL_STRIDE + FULL_SKETCH_BYTES as u64
    );
    assert_eq!(Engine::effective_full_slot_bytes(1, false).unwrap(), FULL_STRIDE / 2);
    assert_eq!(
        Engine::effective_full_slot_bytes(1, true).unwrap(),
        (FULL_STRIDE / 2) + FULL_SKETCH_BYTES as u64
    );
    assert!(Engine::effective_full_slot_bytes(4, false).is_err());

    let gib = 1u64 << 30;
    let max_slab = 16 * gib;

    // 2. Non-circular literal `main` `(win_slots, full_slots)` counts across 3 concrete production budgets:
    assert_eq!(
        Engine::checked_serve_block_pool_counts_for(16 * gib, 2, 4096, 65536, 4, max_slab, 15, false),
        Ok((580, 5292))
    );
    assert_eq!(
        Engine::checked_serve_block_pool_counts_for(32 * gib, 2, 4096, 131072, 8, max_slab, 15, false),
        Ok((904, 11864))
    );
    assert_eq!(
        Engine::checked_serve_block_pool_counts_for(8 * gib, 1, 1024, 65536, 4, max_slab, 15, false),
        Ok((388, 6252))
    );
    for kvb in [1u32, 2u32] {
        let win_stride = stride_at(BlockKind::Window, kvb).unwrap();
        let full_stride = stride_at(BlockKind::Full, kvb).unwrap();
        let full_with_sk = Engine::effective_full_slot_bytes(kvb, true).unwrap();
        for (chunk, max_ctx) in [(512usize, 4096usize), (1024, 65536), (4096, 131072)] {
            let (min_win, min_full) = Engine::serve_pool_floor_counts(chunk, max_ctx);
            let dense_floor = (min_win as u64) * win_stride + (min_full as u64) * full_stride;
            let sparse_floor = (min_win as u64) * win_stride + (min_full as u64) * full_with_sk;

            // Default (`sparse_enabled = false`) matches `main` identically at the exact dense floor!
            assert_eq!(
                Engine::checked_serve_block_pool_counts_for(dense_floor, kvb, chunk, max_ctx, 4, max_slab, 15, false),
                Ok((min_win, min_full))
            );
            // Sparse (`sparse_enabled = true`) MUST refuse `dense_floor` rather than clamping `min_full` past budget!
            assert!(
                Engine::checked_serve_block_pool_counts_for(dense_floor, kvb, chunk, max_ctx, 4, max_slab, 15, true)
                    .is_err(),
                "sparse_enabled=true must reject budget {dense_floor} < sparse_floor {sparse_floor}"
            );
            assert_eq!(
                Engine::checked_serve_block_pool_counts_for(sparse_floor, kvb, chunk, max_ctx, 4, max_slab, 15, true),
                Ok((min_win, min_full))
            );

            // Sweep budgets above floor: default is 100% identical to `checked_serve_block_pool_counts_with_window_pct`,
            // and sparse `Window + Full + Sketch` bytes NEVER exceed `budget`!
            for mult_pct in [100u64, 101, 115, 150, 250, 400] {
                let b_dense = dense_floor.saturating_mul(mult_pct) / 100;
                let got_false =
                    Engine::checked_serve_block_pool_counts_for(b_dense, kvb, chunk, max_ctx, 4, max_slab, 15, false)
                        .unwrap();
                let want_main = Engine::checked_serve_block_pool_counts_with_window_pct(
                    b_dense, kvb, chunk, max_ctx, 4, max_slab, 15,
                )
                .unwrap();
                assert_eq!(got_false, want_main);
                assert!(
                    (got_false.0 as u64) * win_stride + (got_false.1 as u64) * full_stride <= b_dense,
                    "dense pool exceeded budget"
                );
                assert_eq!(
                    Engine::capped_serve_kv_budget_for(b_dense, kvb, chunk, max_ctx, 4, false),
                    Engine::capped_serve_kv_budget(b_dense, kvb, chunk, max_ctx, 4)
                );

                let b_sparse = sparse_floor.saturating_mul(mult_pct) / 100;
                let (nw, nf) =
                    Engine::checked_serve_block_pool_counts_for(b_sparse, kvb, chunk, max_ctx, 4, max_slab, 15, true)
                        .unwrap();
                let used = (nw as u64) * win_stride + (nf as u64) * full_with_sk;
                assert!(
                    used <= b_sparse,
                    "sparse pool + sketch ({used} B) exceeded kv_budget_bytes ({b_sparse} B) at nw={nw}, nf={nf}"
                );
            }
        }
    }
}

#[test]
fn sparse_topk_pipelined_a_error_b_completed_never_jumps_committed_valid() {
    use crate::blocks::{BlockKind, BlockPool};
    use std::collections::VecDeque;

    type MockBatch = (SketchBatchState, Vec<PagedSketchUpd>, Vec<L2SketchUpd>);

    // 1. Layer 2 pipelined `A = Failed, B = Completed` across sub-block boundary (`8 -> 16 -> 17`):
    //    Batch A (finishing sub-block 1 at `ib = 15`, `req_prev = 8, new_valid = 16`) FAILS, while dependent
    //    Batch B (`ib = 16`, `sb_start = 16`, `req_prev = 16, new_valid = 17`) reports `Completed`!
    //    Ordered processing MUST fail A first, bump `epoch`, reset `encoded_valid = committed_valid (8)`,
    //    and reject B so `committed_valid` and `encoded_valid` stay `8` (never jumping to `17`)!
    let mut pool = BlockPool::new_with_sketches(BlockKind::Full, 2, 2).unwrap();
    let tracker = Rc::new(RefCell::new(L2SketchTracker {
        epoch: 0,
        committed_valid: vec![8],
        encoded_valid: vec![17], // optimistic in-flight mark from A (`16`) + B (`17`)
    }));
    let weak = Rc::downgrade(&tracker);
    let mut q: VecDeque<MockBatch> = VecDeque::from([
        (SketchBatchState::Failed, Vec::new(), vec![(weak.clone(), 0, 0, 8, 16)]),
        (SketchBatchState::Completed, Vec::new(), vec![(weak.clone(), 0, 0, 16, 17)]),
    ]);
    drain_ordered_sketch_queue(&mut pool, &mut q, |b| (b.0, &b.1, &b.2));
    assert!(q.is_empty());
    assert_eq!(tracker.borrow().epoch, 1, "failed batch A must bump epoch to invalidate dependent batch B");
    assert_eq!(tracker.borrow().committed_valid[0], 8, "B Completed after A Failed must NOT jump committed_valid");
    assert_eq!(tracker.borrow().encoded_valid[0], 8, "failed batch A must roll encoded_valid back to committed_valid");

    // 2. Same-subblock pipelined `A = Failed (ib = 9), B = Completed (ib = 10)` (`sb_start = 8` for both):
    //    Epoch bump on A's failure STILL rejects B even when `committed_valid (9) >= sb_start (8)`!
    let tracker_same_sb = Rc::new(RefCell::new(L2SketchTracker {
        epoch: 5,
        committed_valid: vec![9],
        encoded_valid: vec![11],
    }));
    let weak2 = Rc::downgrade(&tracker_same_sb);
    let mut q2: VecDeque<MockBatch> = VecDeque::from([
        (SketchBatchState::Failed, Vec::new(), vec![(weak2.clone(), 5, 0, 8, 10)]),
        (SketchBatchState::Completed, Vec::new(), vec![(weak2.clone(), 5, 0, 8, 11)]),
    ]);
    drain_ordered_sketch_queue(&mut pool, &mut q2, |b| (b.0, &b.1, &b.2));
    assert_eq!(tracker_same_sb.borrow().epoch, 6);
    assert_eq!(tracker_same_sb.borrow().committed_valid[0], 9);
    assert_eq!(tracker_same_sb.borrow().encoded_valid[0], 9);

    // 3. Out-of-order status visibility (`A = InFlight, B = Completed` -> then `A = Failed`):
    //    B MUST wait behind unresolved A, and once A resolves to `Failed`, B is rejected!
    let tracker_ooo = Rc::new(RefCell::new(L2SketchTracker {
        epoch: 0,
        committed_valid: vec![8],
        encoded_valid: vec![17],
    }));
    let weak3 = Rc::downgrade(&tracker_ooo);
    let mut q3: VecDeque<MockBatch> = VecDeque::from([
        (SketchBatchState::InFlight, Vec::new(), vec![(weak3.clone(), 0, 0, 8, 16)]),
        (SketchBatchState::Completed, Vec::new(), vec![(weak3.clone(), 0, 0, 16, 17)]),
    ]);
    drain_ordered_sketch_queue(&mut pool, &mut q3, |b| (b.0, &b.1, &b.2));
    assert_eq!(q3.len(), 2, "must not drain B while earlier prefix A is still InFlight");
    assert_eq!(tracker_ooo.borrow().committed_valid[0], 8);
    q3[0].0 = SketchBatchState::Failed;
    drain_ordered_sketch_queue(&mut pool, &mut q3, |b| (b.0, &b.1, &b.2));
    assert!(q3.is_empty());
    assert_eq!(tracker_ooo.borrow().committed_valid[0], 8);
    assert_eq!(tracker_ooo.borrow().encoded_valid[0], 8);

    // 4. Layer 3 paged `A = Failed, B = Completed` on `BlockPool` slot: marks slot dirty, bumps `slot_sketch_epoch`,
    //    and rejects B! And healthy `A = Completed, B = Completed` advances `8 -> 16 -> 17` cleanly.
    let (slot, _) = pool.take_free().unwrap();
    let gen = pool.record(slot).unwrap().generation();
    pool.set_slot_sketch_valid_len(slot, 8).unwrap();
    let sk_ep = pool.slot_sketch_epoch(slot).unwrap();
    let mut q_l3_err: VecDeque<MockBatch> = VecDeque::from([
        (SketchBatchState::Failed, vec![(slot, gen, sk_ep, 8, 16)], Vec::new()),
        (SketchBatchState::Completed, vec![(slot, gen, sk_ep, 16, 17)], Vec::new()),
    ]);
    drain_ordered_sketch_queue(&mut pool, &mut q_l3_err, |b| (b.0, &b.1, &b.2));
    assert_eq!(pool.slot_sketch_valid_len(slot).unwrap(), 0, "failed paged batch marks slot dirty");
    assert_eq!(pool.slot_sketch_epoch(slot).unwrap(), sk_ep + 1);

    // Healthy 2-in-flight path (`A = Completed, B = Completed`): advances `8 -> 16 -> 17` with zero overhead!
    let tracker_ok = Rc::new(RefCell::new(L2SketchTracker {
        epoch: 0,
        committed_valid: vec![8],
        encoded_valid: vec![17],
    }));
    let weak_ok = Rc::downgrade(&tracker_ok);
    let mut q_ok: VecDeque<MockBatch> = VecDeque::from([
        (SketchBatchState::Completed, Vec::new(), vec![(weak_ok.clone(), 0, 0, 8, 16)]),
        (SketchBatchState::Completed, Vec::new(), vec![(weak_ok.clone(), 0, 0, 16, 17)]),
    ]);
    drain_ordered_sketch_queue(&mut pool, &mut q_ok, |b| (b.0, &b.1, &b.2));
    assert!(q_ok.is_empty());
    assert_eq!(tracker_ok.borrow().epoch, 0);
    assert_eq!(tracker_ok.borrow().committed_valid[0], 17);
    assert_eq!(tracker_ok.borrow().encoded_valid[0], 17);
}

/// Encoding Layer 2 sparse decode steps ahead of GPU completion (`Session::generate` / pipelined `encode_step`)
/// must place each step's `SparseDecTask` in its own ring slot rather than overwriting slot 0 in `sparse_buf`,
/// and growing `sparse_buf` while earlier steps are still uncommitted must keep their bound `MTLBuffer` alive.
#[test]
fn l2_sparse_pipelined_encode_step_preserves_distinct_task_descriptors() {
    if objc2_metal::MTLCreateSystemDefaultDevice().is_none() {
        return;
    }
    let mut eng = Engine::stub_for_paged_verify_test(5120);
    eng.gpu = crate::metal::Gpu::new_with_lang(
        "kernel void k_embed() {}\nkernel void k_build_full_sketch_l2() {}",
        &["k_embed", "k_build_full_sketch_l2"],
        false,
    );
    eng.stop.set(0);
    eng.set_sparse_anchors(1);
    eng.set_sparse_topk(Some(2));
    let lane = Lane::new(&eng);
    eng.on(&lane).reserve(2048, false);
    assert!(!eng.sparse_plan_at(1280).passthrough);

    let cb_a = eng.gpu.cmd();
    eng.on(&lane).encode_step(&cb_a, 1280, false, false);
    let cb_b = eng.gpu.cmd();
    eng.on(&lane).encode_step(&cb_b, 1281, false, false);

    let sbuf_ab = eng.sparse_buf.borrow().as_ref().expect("sparse_buf allocated").clone();
    let (_, _, sel_u32_base) = eng.last_sparse_meta.get();
    assert!(
        sel_u32_base * 4 >= 2 * std::mem::size_of::<SparseDecTask>(),
        "sel_u32_base ({sel_u32_base}) must leave room for multiple pipelined SparseDecTask slots"
    );
    let task0 = unsafe { *(sbuf_ab.contents().as_ptr() as *const SparseDecTask) };
    assert_eq!(
        task0.pos, 1280,
        "encoding step 1281 while step 1280 is uncommitted/in-flight overwrote step 1280's SparseDecTask in slot 0"
    );
    let stride_u32 = std::mem::size_of::<SparseDecTask>().div_ceil(4).next_power_of_two();
    let task1 = unsafe { *((sbuf_ab.contents().as_ptr() as *const u32).add(stride_u32) as *const SparseDecTask) };
    assert_eq!(task1.pos, 1281, "step 1281's SparseDecTask must occupy slot 1");
    let initial_len = sbuf_ab.length();
    drop(sbuf_ab);

    eng.set_sparse_topk(Some(12));
    assert!(!eng.sparse_plan_at(1900).passthrough);
    let cb_c = eng.gpu.cmd();
    eng.on(&lane).encode_step(&cb_c, 1900, false, false);
    let sbuf_c = eng.sparse_buf.borrow().as_ref().expect("grown sparse_buf").clone();
    assert!(sbuf_c.length() > initial_len, "higher sparse_topk must grow sparse_buf");
    let task2 = unsafe { *((sbuf_c.contents().as_ptr() as *const u32).add(2 * stride_u32) as *const SparseDecTask) };
    assert_eq!(task2.pos, 1900, "step 1900's SparseDecTask must occupy slot 2 in grown sparse_buf");
    drop(sbuf_c);

    for cb in [&cb_a, &cb_b, &cb_c] {
        cb.commit();
    }
    for cb in [&cb_a, &cb_b, &cb_c] {
        cb.waitUntilCompleted();
        assert_eq!(cb.status(), objc2_metal::MTLCommandBufferStatus::Completed);
    }
}

/// `Session::generate` keeps two greedy steps in flight on a contiguous lane: step `p + 1` is encoded while step `p`
/// may not have run yet. What a step computes must not depend on that. Encoding both steps before committing either
/// makes the order certain, so the test does not depend on timing.
#[test]
#[ignore = "loads full Inkling-2-Mini GGUF on M5 GPU; run in nightly M5 qualification"]
fn sparse_topk_layer2_step_encoded_ahead_matches_step_by_step_on_m5() {
    let model = std::env::var("INKY_TEST_MODEL").unwrap_or_else(|_| crate::default_model());
    std::env::set_var("INK_NO_WARM", "1");
    // Exact mode: the default mode's tensor-core prefill attention does not repeat its bits from run to run.
    let _mode = crate::engine::ExactScope::set(true);
    let ctx = 5120usize;
    let eng = Engine::prepare_model(&model, ctx, LaneStore::Contiguous)
        .expect("prepare Inkling-2-Mini")
        .into_engine(false, 1024)
        .expect("load Inkling-2-Mini");
    eng.ensure_batch(1024);
    eng.ensure_dbatch(2);
    eng.set_sparse_anchors(4);
    eng.set_sparse_topk(Some(4));
    let tk = crate::tokenizer::Tokenizer::load(&eng.g);
    let mut prompt = tk.encode("System specification header: verify deterministic attention arithmetic. ", true);
    let filler = tk.encode("Cache block alignment preserves exact floating point reduction order. ", false);
    while prompt.len() < 1700 {
        prompt.extend_from_slice(&filler);
    }
    prompt.truncate(1700);
    let pf_end = prompt.len() - 1;
    // (4 anchors + 4 top-k + 16 recent) * 64 = 1,536 keys pass through; every step below is past that.
    assert!(!eng.sparse_plan_at(pf_end).passthrough, "the sparse plan must be active at {pf_end}");

    const STEPS: usize = 4;
    let completed = |cb: &CmdBuf| {
        cb.waitUntilCompleted();
        assert_eq!(cb.status(), objc2_metal::MTLCommandBufferStatus::Completed);
    };
    // The greedy tokens of STEPS steps after the prompt, and the bits of the last step's logits.
    let decode_on = |lane: &Lane, ahead: bool| -> (Vec<u32>, Vec<u32>) {
        let run = eng.on(lane);
        run.reset();
        eng.clear_kv_tail(lane, 0);
        run.set_tokens(0, &prompt);
        let mut p0 = 0usize;
        while p0 < pf_end {
            let n = (pf_end - p0).min(1024);
            let cb = eng.gpu.cmd();
            run.encode_prefill(&cb, p0, n, false, false);
            cb.commit();
            completed(&cb);
            p0 += n;
        }
        for pos in (pf_end..pf_end + STEPS).step_by(2) {
            let a = eng.gpu.cmd();
            run.encode_step(&a, pos, true, true);
            if !ahead {
                a.commit();
                completed(&a);
            }
            let b = eng.gpu.cmd();
            run.encode_step(&b, pos + 1, true, true);
            if ahead {
                a.commit();
            }
            b.commit();
            completed(&a);
            completed(&b);
        }
        let toks = (pf_end + 1..=pf_end + STEPS).map(|p| run.token_at(p)).collect();
        let bits = eng.logits().iter().map(|x| x.to_bits()).collect();
        (toks, bits)
    };
    // Every run gets a lane of its own, so nothing but the encode order differs between them.
    let decode = |ahead: bool| {
        let lane = Lane::new(&eng);
        eng.on(&lane).reserve(2048, false);
        (decode_on(&lane, ahead), lane)
    };
    let differing = |a: &[u32], b: &[u32]| a.iter().zip(b).filter(|(x, y)| x != y).count();
    let (want, _) = decode(false);
    let (again, _) = decode(false);
    let (got, _) = decode(true);
    eprintln!(
        "[sparse_l2_ahead] step-by-step {:?}, again {:?} ({} logits differ), ahead {:?} ({} logits differ)",
        want.0,
        again.0,
        differing(&again.1, &want.1),
        got.0,
        differing(&got.1, &want.1)
    );
    assert!(again == want, "step-by-step decode must repeat itself bit for bit");
    assert_eq!(got.0, want.0, "a step encoded ahead changed the greedy tokens");
    assert!(got.1 == want.1, "a step encoded ahead changed the logits of the last step");
}

#[test]
#[ignore = "loads full Inkling-2-Mini GGUF on M5 GPU; run in nightly M5 qualification"]
fn sparse_topk_main_bit_parity_and_4k_needle_retrieval_on_m5() {
    use crate::poolgate::{Layer2, Layer3Pool, StepPath};

    fn fnv1a_logits(mut h: u64, logits: &[f32]) -> u64 {
        for &x in logits {
            h = (h ^ u64::from(x.to_bits())).wrapping_mul(0x1000_0000_01b3);
        }
        h
    }

    let model = std::env::var("INKY_TEST_MODEL").unwrap_or_else(|_| crate::default_model());
    std::env::set_var("INK_NO_WARM", "1");
    let ctx = 5120usize;

    // -------------------------------------------------------------------------
    // Part 1: Bit-exact FP16 (`--exact`) & `--kv8` non-regression (`None` AND passthrough `Some(4)` <= 1,536 tokens)
    // across a fixed 3-prompt set on BOTH Layer 3 (`Layer3Pool`) and Layer 2 (`Layer2` / `encode_step`).
    // -------------------------------------------------------------------------
    let eval_fixed_prompt_hashes = |kv8: bool, sparse_topk: Option<usize>| -> (u64, u64) {
        // The FP16 hashes predate v2.0.2's tensor-core prefill attention, which only `--exact` turns off.
        let _mode = crate::engine::ExactScope::set(!kv8);
        // The KV8 hashes predate KV8's tensor-core prefill attention; hold the scalar simdgroup path via `INK_NO_TC_ATTN`.
        let _simd = kv8.then(crate::engine::NoTcAttnScope::set);
        let eng = Engine::prepare_model(&model, ctx, LaneStore::Contiguous)
            .expect("prepare Inkling-2-Mini")
            .into_engine(kv8, 1024)
            .expect("load Inkling-2-Mini");
        eng.ensure_batch(1024);
        eng.ensure_dbatch(2);
        if sparse_topk.is_none() {
            let pools = eng.block_pool().borrow();
            assert!(!pools.full.has_sketches(), "default Engine::load must keep Full sketches disabled");
            assert!(
                pools.full.gpu_sketch_buffer().is_none(),
                "default Engine::load must allocate 0 GPU sketch MTLBuffer"
            );
        }
        eng.set_sparse_anchors(4);
        eng.set_sparse_topk(sparse_topk);
        if sparse_topk.is_none() {
            let pools = eng.block_pool().borrow();
            assert!(!pools.full.has_sketches());
            assert!(pools.full.gpu_sketch_buffer().is_none());
        } else {
            assert!(eng.block_pool().borrow().full.gpu_sketch_buffer().is_some());
        }
        let tk = crate::tokenizer::Tokenizer::load(&eng.g);

        let p1 = tk.encode("The capital of France is", true);
        let p2 = tk.encode("fn fibonacci(n: u64) -> u64 {\n    match n {\n        0 => 0,\n        1 => 1,\n", true);
        // Exactly 1,536 tokens (`(4 + 16 + 4) * 64 = 1,536`): exercises the exact upper bound of passthrough!
        let mut p3 = tk.encode("System specification header: verify deterministic attention arithmetic. ", true);
        let filler_short = tk.encode("Cache block alignment preserves exact floating point reduction order. ", false);
        while p3.len() < 1536 {
            p3.extend_from_slice(&filler_short);
        }
        p3.truncate(1536);

        let mut h_l3 = 0xcbf2_9ce4_8422_2325u64;
        {
            let paged = Layer3Pool::new(&eng, 2);
            for (idx, pr) in [&p1, &p2, &p3].into_iter().enumerate() {
                let mut full_seq = pr.clone();
                full_seq.resize(pr.len() + 4, 0);
                let lane = paged.new_lane(&full_seq, ctx);
                let pf_end = pr.len() - 1;
                let mut p0 = 0usize;
                while p0 < pf_end {
                    let n = (pf_end - p0).min(1024);
                    paged.prefill(&[(lane, p0, n)]);
                    p0 += n;
                }
                // Decode last prompt token `pr[pf_end]` (`pos = pf_end`, so for `p3` `pos = 1535`, `nkeys = 1536`!) + 2 tokens.
                let mut cur_tok = pr[pf_end];
                for step in 0..3usize {
                    let pos = pf_end + step;
                    if idx == 2 && step == 1 {
                        // Stop `p3` at `pos = 1535` (`nkeys = 1536`) so all steps stay `<= 1,536` passthrough!
                        break;
                    }
                    paged.set_token(lane, pos, cur_tok);
                    paged.decode(&[(lane, pos)]);
                    let lg = paged.logits(0);
                    h_l3 = fnv1a_logits(h_l3, &lg);
                    cur_tok = crate::sampler::checked_argmax(&lg).unwrap() as u32;
                }
                paged.end_lane(lane);
            }
        }

        let mut h_l2 = 0xcbf2_9ce4_8422_2325u64;
        {
            let lane = Lane::new(&eng);
            let run = eng.on(&lane);
            run.reserve(2048, false);
            for (idx, pr) in [&p1, &p2, &p3].into_iter().enumerate() {
                run.reset();
                eng.clear_kv_tail(&lane, 0);
                run.set_tokens(0, pr);
                let pf_end = pr.len() - 1;
                let mut p0 = 0usize;
                while p0 < pf_end {
                    let n = (pf_end - p0).min(1024);
                    let cb = eng.gpu.cmd();
                    run.encode_prefill(&cb, p0, n, false, false);
                    cb.commit();
                    cb.waitUntilCompleted();
                    p0 += n;
                }
                let mut cur_tok = pr[pf_end];
                for step in 0..3usize {
                    let pos = pf_end + step;
                    if idx == 2 && step == 1 {
                        break;
                    }
                    run.set_tokens(pos, &[cur_tok]);
                    let cb = eng.gpu.cmd();
                    run.encode_step(&cb, pos, true, false);
                    cb.commit();
                    cb.waitUntilCompleted();
                    let lg = eng.logits();
                    h_l2 = fnv1a_logits(h_l2, &lg);
                    cur_tok = crate::sampler::checked_argmax(&lg).unwrap() as u32;
                }
            }
        }
        (h_l3, h_l2)
    };

    // Exact 64-bit FNV-1a logit bit-hashes verified directly against unmodified `main`
    // (`f3e062fb45528c1c5f38ebfee36f1b21b449e7fb`).
    //
    // Reproducible command on unmodified `f3e062fb45528c1c5f38ebfee36f1b21b449e7fb`:
    //   1. `git worktree add --detach /tmp/inky-f3e062fb f3e062fb45528c1c5f38ebfee36f1b21b449e7fb`
    //   2. Paste `eval_fixed_prompt_hashes(kv8)` (same `ctx = 5120, chunk = 1024` and `p1, p2, p3`
    //      token sequences above, omitting `set_sparse_*`) into `src/engine/tests.rs` and run:
    //      `CARGO_BUILD_JOBS=4 INKY_TEST_MODEL=~/.lmstudio/models/lmstudio-community/Inkling-2-Mini-GGUF/Inkling-2-Mini-Q4_K_M.gguf \
    //       cargo test --profile ci --bin inky engine::tests::emit_main_f3e062fb_hashes -- --ignored --exact --nocapture`
    const MAIN_F3E062FB_FP16_L3: u64 = 0x5725_bf8b_d2fd_cbba;
    const MAIN_F3E062FB_FP16_L2: u64 = 0xd832_84d9_23fc_00e1;
    const MAIN_F3E062FB_KV8_L3: u64 = 0x2617_d07d_f328_39a2;
    const MAIN_F3E062FB_KV8_L2: u64 = 0xc9c4_23e3_1271_e4ef;

    let (fp16_none_l3, fp16_none_l2) = eval_fixed_prompt_hashes(false, None);
    let (fp16_pass_l3, fp16_pass_l2) = eval_fixed_prompt_hashes(false, Some(4));
    assert_eq!(fp16_none_l3, MAIN_F3E062FB_FP16_L3, "FP16 Layer 3 None must hash bit-identical to main f3e062fb");
    assert_eq!(fp16_none_l2, MAIN_F3E062FB_FP16_L2, "FP16 Layer 2 None must hash bit-identical to main f3e062fb");
    assert_eq!(fp16_pass_l3, MAIN_F3E062FB_FP16_L3, "FP16 Layer 3 passthrough must hash bit-identical to main f3e062fb");
    assert_eq!(fp16_pass_l2, MAIN_F3E062FB_FP16_L2, "FP16 Layer 2 passthrough must hash bit-identical to main f3e062fb");

    let (kv8_none_l3, kv8_none_l2) = eval_fixed_prompt_hashes(true, None);
    let (kv8_pass_l3, kv8_pass_l2) = eval_fixed_prompt_hashes(true, Some(4));
    assert_eq!(kv8_none_l3, MAIN_F3E062FB_KV8_L3, "KV8 Layer 3 None must hash bit-identical to main f3e062fb");
    assert_eq!(kv8_none_l2, MAIN_F3E062FB_KV8_L2, "KV8 Layer 2 None must hash bit-identical to main f3e062fb");
    assert_eq!(kv8_pass_l3, MAIN_F3E062FB_KV8_L3, "KV8 Layer 3 passthrough must hash bit-identical to main f3e062fb");
    assert_eq!(kv8_pass_l2, MAIN_F3E062FB_KV8_L2, "KV8 Layer 2 passthrough must hash bit-identical to main f3e062fb");
    eprintln!(
        "[sparse_topk_parity] verified 100% bit-identical to main f3e062fb: FP16=(L3:{fp16_none_l3:#018x}, L2:{fp16_none_l2:#018x}) KV8=(L3:{kv8_none_l3:#018x}, L2:{kv8_none_l2:#018x})"
    );

    // -------------------------------------------------------------------------
    // Part 2: ~4,500-token needle retrieval at ~40% depth (`pos ~ 1,850`, outside
    //         256-token anchor `[0..256)` AND outside 1,024-token recent window!):
    //   1) `--full-attn-budget 1280` misses the needle.
    //   2) `--sparse-topk 4` (`1,536` attended tokens) selects `needle_blk` into Top-4
    //      and recovers `7f3a_9c2e_4d81_b605` verbatim on BOTH Layer 3 and Layer 2!
    //   3) Zeroed-sketch negative control fails to select `needle_blk` and misses the needle!
    //   4) Dirty-sketch GPU rebuild (`k_build_full_sketch_slots`) restores Top-4 selection and needle recovery!
    // -------------------------------------------------------------------------
    let eng = Engine::prepare_model(&model, ctx, LaneStore::Contiguous)
        .expect("prepare Inkling-2-Mini")
        .into_engine(false, 1024)
        .expect("load Inkling-2-Mini fp16");
    eng.ensure_batch(1024);
    eng.ensure_dbatch(2);
    let tk = crate::tokenizer::Tokenizer::load(&eng.g);

    let needle_value = "7f3a9c2e4d81b605";
    let mut prompt_toks = tk.encode(
        "// Module registry & telemetry constants. Each constant has a unique identifier and literal.\n",
        true,
    );
    let distractors = [
        "const NET_RETRY_LIMIT_MS: u64 = 4_250;\n",
        "const STORAGE_PAGE_ALIGN: usize = 16_384;\n",
        "const HTTP_KEEPALIVE_SECS: u64 = 90;\n",
        "const SCHEDULER_TICK_BUDGET: usize = 512;\n",
        "const TLS_HANDSHAKE_WINDOW: u64 = 30_000;\n",
        "const METRICS_FLUSH_INTERVAL: u64 = 60;\n",
        "const ROUTER_MAX_INFLIGHT: usize = 2_048;\n",
        "const WORKER_STACK_BYTES: usize = 8_388_608;\n",
    ];
    let mut d_idx = 0usize;
    // Pad prefix to ~1,800 tokens (block ~28, ~40% of 4,500), aligned into the interior of a single 64-token block!
    while prompt_toks.len() < 1796 {
        prompt_toks.extend_from_slice(&tk.encode(distractors[d_idx % distractors.len()], false));
        d_idx += 1;
    }
    // Align to start of next 64-token block so the entire needle sits cleanly inside ONE `BlockKind::Full` block!
    while !prompt_toks.len().is_multiple_of(64) {
        prompt_toks.extend_from_slice(&tk.encode("// pad\n", false));
    }
    let needle_start_pos = prompt_toks.len();
    let needle_blk = (needle_start_pos / 64) as u32;
    let needle_stmt = format!(
        "// Critical vault beacon identifier:\nconst VAULT_BEACON_HEX_KEY: u64 = 0x{needle_value};\n"
    );
    let needle_toks = tk.encode(&needle_stmt, false);
    assert!(needle_toks.len() <= 64, "needle statement ({}) must fit in one 64-token block", needle_toks.len());
    prompt_toks.extend_from_slice(&needle_toks);
    let needle_end_pos = prompt_toks.len();
    assert_eq!((needle_end_pos - 1) / 64, needle_blk as usize, "needle must reside in single block {needle_blk}");

    // Append ~2,650 more distractor tokens so total prompt is ~4,500 tokens (`needle` is ~2,650 tokens back!).
    while prompt_toks.len() < 4460 {
        prompt_toks.extend_from_slice(&tk.encode(distractors[d_idx % distractors.len()], false));
        d_idx += 1;
    }
    let query_suffix =
        "// Echo the exact hex literal assigned to VAULT_BEACON_HEX_KEY above:\nconst ECHO_VAULT_BEACON: u64 = VAULT_BEACON_HEX_KEY; // literal = 0x";
    let query_toks = tk.encode(query_suffix, false);
    let pf_split = prompt_toks.len(); // Prefill `[0 .. pf_split)` in chunks, then decode `query_toks` + 20 generated tokens!
    prompt_toks.extend_from_slice(&query_toks);
    let total_prompt = prompt_toks.len();
    assert!(
        needle_start_pos >= 256 && total_prompt - needle_end_pos >= 2048 && total_prompt + 32 <= ctx,
        "needle [{needle_start_pos}..{needle_end_pos}) must sit outside 256-tok anchor and 1024-tok recent in {total_prompt}-tok prompt"
    );

    let decode_from_split_l3 =
        |full_budget: Option<usize>, sparse_k: Option<usize>, sabotage_sketch: bool, mark_dirty_after_sabotage: bool|
         -> (String, bool) {
            eng.set_full_attn_budget(None);
            eng.set_sparse_topk(None);
            eng.set_sparse_anchors(4);
            if let Some(b) = full_budget {
                eng.set_full_attn_budget(Some(b));
            }
            if let Some(k) = sparse_k {
                eng.set_sparse_topk(Some(k));
            }
            let paged = Layer3Pool::new(&eng, 1);
            let mut full_seq = prompt_toks.clone();
            full_seq.resize(total_prompt + 24, 0);
            let lane = paged.new_lane(&full_seq, ctx);
            let mut p0 = 0usize;
            while p0 < pf_split {
                let n = (pf_split - p0).min(1024);
                paged.prefill(&[(lane, p0, n)]);
                p0 += n;
            }
            if sabotage_sketch {
                let mut pools = eng.block_pool().borrow_mut();
                for s_idx in 1..=pools.full.len() as u32 {
                    let s = crate::blocks::Slot::new(s_idx).unwrap();
                    if let Ok(bytes) = pools.full.slot_sketch_bytes_mut(s) {
                        bytes.fill(0);
                    }
                    if mark_dirty_after_sabotage {
                        pools.full.mark_slot_sketch_dirty(s);
                    }
                }
            }
            let mut saw_needle_blk = false;
            // Feed the query suffix tokens through `encode_decode` so retrieval happens 100% during decode!
            for pos in pf_split..(total_prompt - 1) {
                paged.decode(&[(lane, pos)]);
                if sparse_k.is_some() {
                    for pass_idx in 0..crate::blocks::FULL_PASSES {
                        for g in 0..NKV {
                            if eng.last_sparse_selected_blocks(0, pass_idx, g).contains(&needle_blk) {
                                saw_needle_blk = true;
                            }
                        }
                    }
                }
            }
            let mut gen_ids = Vec::with_capacity(20);
            let mut cur_tok = prompt_toks[total_prompt - 1];
            for step in 0..20usize {
                let pos = (total_prompt - 1) + step;
                paged.set_token(lane, pos, cur_tok);
                paged.decode(&[(lane, pos)]);
                if sparse_k.is_some() {
                    for pass_idx in 0..crate::blocks::FULL_PASSES {
                        for g in 0..NKV {
                            let sel = eng.last_sparse_selected_blocks(0, pass_idx, g);
                            assert_eq!(sel.len(), 24, "expected 4 anchor + 4 topk + 16 recent = 24 blocks");
                            assert!(sel.windows(2).all(|w| w[0] < w[1]), "selected blocks must be strictly sorted: {sel:?}");
                            if sel.contains(&needle_blk) {
                                saw_needle_blk = true;
                            }
                        }
                    }
                }
                let lg = paged.logits(0);
                assert!(lg.iter().all(|x| x.is_finite()));
                cur_tok = crate::sampler::checked_argmax(&lg).unwrap() as u32;
                gen_ids.push(cur_tok);
            }
            paged.end_lane(lane);
            let text: String = gen_ids.iter().flat_map(|&id| tk.decode_bytes(id)).map(char::from).collect();
            (text, saw_needle_blk)
        };

    // 1. Static `--full-attn-budget 1280` AND equal-budget `--full-attn-budget 1536` (`1,536` == `(4 + 16 + 4) * 64`)
    //    both drop the middle and MISS the needle!
    for static_budget in [1280usize, 1536usize] {
        let (budget_out, _) = decode_from_split_l3(Some(static_budget), None, false, false);
        eprintln!("[needle_l3] --full-attn-budget {static_budget} => {budget_out:?}");
        assert!(
            !budget_out.contains(needle_value),
            "static --full-attn-budget {static_budget} must miss needle at blk {needle_blk}, got: {budget_out:?}"
        );
    }

    // 2. Dynamic `--sparse-topk 4` (`1,536` max attended tokens — equal budget to `--full-attn-budget 1536`!)
    //    ranks `needle_blk` into Top-4 and RECOVERS the needle verbatim!
    let (sparse_l3_out, saw_blk_l3) = decode_from_split_l3(None, Some(4), false, false);
    eprintln!("[needle_l3] --sparse-topk 4 (blk={needle_blk}, selected={saw_blk_l3}) => {sparse_l3_out:?}");
    assert!(saw_blk_l3, "--sparse-topk 4 must rank needle block {needle_blk} into Top-4");
    assert!(
        sparse_l3_out.contains(needle_value),
        "--sparse-topk 4 Layer 3 must recover {needle_value:?} verbatim, got: {sparse_l3_out:?}"
    );

    // 3. Zeroed-sketch negative control: sabotaging sketch bytes prevents selecting `needle_blk` and misses the needle!
    let (sabotaged_out, saw_blk_sabotaged) = decode_from_split_l3(None, Some(4), true, false);
    eprintln!("[needle_l3] zeroed-sketch negative control (selected={saw_blk_sabotaged}) => {sabotaged_out:?}");
    assert!(!saw_blk_sabotaged, "zeroed-sketch negative control must NOT select needle block {needle_blk}");
    assert!(
        !sabotaged_out.contains(needle_value),
        "zeroed-sketch negative control must fail to recover {needle_value:?}, got: {sabotaged_out:?}"
    );

    // 4. Dirty-sketch GPU catch-up (`k_build_full_sketch_slots`, used after SSD block restore): recovers verbatim!
    let (rebuilt_out, saw_blk_rebuilt) = decode_from_split_l3(None, Some(4), true, true);
    eprintln!("[needle_l3] dirty-sketch GPU rebuild (selected={saw_blk_rebuilt}) => {rebuilt_out:?}");
    assert!(saw_blk_rebuilt, "dirty-sketch GPU rebuild must re-select needle block {needle_blk}");
    assert!(
        rebuilt_out.contains(needle_value),
        "dirty-sketch GPU rebuild must recover {needle_value:?} verbatim, got: {rebuilt_out:?}"
    );

    // 5. Single-lane Layer 2 (`encode_step`) `--sparse-topk 4` also selects `needle_blk` and recovers the needle verbatim!
    eng.set_full_attn_budget(None);
    eng.set_sparse_anchors(4);
    eng.set_sparse_topk(Some(4));
    {
        let lane = Lane::new(&eng);
        let run = eng.on(&lane);
        run.reserve(ctx, false);
        run.set_tokens(0, &prompt_toks);
        let mut p0 = 0usize;
        while p0 < pf_split {
            let n = (pf_split - p0).min(1024);
            let cb = eng.gpu.cmd();
            run.encode_prefill(&cb, p0, n, false, false);
            cb.commit();
            cb.waitUntilCompleted();
            p0 += n;
        }
        let mut saw_blk_l2 = false;
        for pos in pf_split..(total_prompt - 1) {
            let cb = eng.gpu.cmd();
            run.encode_step(&cb, pos, false, false);
            cb.commit();
            cb.waitUntilCompleted();
            for pass_idx in 0..crate::blocks::FULL_PASSES {
                for g in 0..NKV {
                    if eng.last_sparse_selected_blocks(0, pass_idx, g).contains(&needle_blk) {
                        saw_blk_l2 = true;
                    }
                }
            }
        }
        let mut gen_ids = Vec::with_capacity(20);
        let mut cur_tok = prompt_toks[total_prompt - 1];
        for step in 0..20usize {
            let pos = (total_prompt - 1) + step;
            run.set_tokens(pos, &[cur_tok]);
            let cb = eng.gpu.cmd();
            run.encode_step(&cb, pos, true, false);
            cb.commit();
            cb.waitUntilCompleted();
            for pass_idx in 0..crate::blocks::FULL_PASSES {
                for g in 0..NKV {
                    if eng.last_sparse_selected_blocks(0, pass_idx, g).contains(&needle_blk) {
                        saw_blk_l2 = true;
                    }
                }
            }
            let lg = eng.logits();
            cur_tok = crate::sampler::checked_argmax(&lg).unwrap() as u32;
            gen_ids.push(cur_tok);
        }
        let sparse_l2_out: String = gen_ids.iter().flat_map(|&id| tk.decode_bytes(id)).map(char::from).collect();
        eprintln!("[needle_l2] --sparse-topk 4 (selected={saw_blk_l2}) => {sparse_l2_out:?}");
        assert!(saw_blk_l2, "Layer 2 --sparse-topk 4 must select needle block {needle_blk}");
        assert!(
            sparse_l2_out.contains(needle_value),
            "Layer 2 --sparse-topk 4 must recover {needle_value:?} verbatim, got: {sparse_l2_out:?}"
        );

        // ---------------------------------------------------------------------
        // Part 3 (#7): GPU `k_score_full_sketch_dec` selection == `select_sparse_topk_cpu`
        //   (a) Real model activations on pass 0 (`eng.stop.set(first_full_phys + 1)`)
        //   (b) Direct GPU `k_score_full_sketch_dec` across all 8 passes x 8 KV heads
        //       PLUS engineered equal-score ties & NaN scores!
        // ---------------------------------------------------------------------
        let first_full_phys = eng.layers.iter().position(|l| !l.swa).expect("full-attn layer");
        let check_pos = pf_split;
        eng.clear_kv_tail(&lane, check_pos);
        assert_eq!(eng.lane_l2_sketch_valid_len(&lane, check_pos / 64), 0);
        eng.done.set(0);
        eng.stop.set(first_full_phys + 1);
        {
            let cb = eng.gpu.cmd();
            run.encode_step(&cb, check_pos, false, false);
            cb.commit();
            eng.wait_step(&cb, "decode", check_pos).unwrap();
        }
        eng.stop.set(usize::MAX);
        eng.done.set(0);
        assert_eq!(
            eng.lane_l2_sketch_valid_len(&lane, check_pos / 64),
            ((check_pos & 63) + 1) as u8,
            "wait_step(Ok) must commit Layer 2 sketch_valid_len"
        );
        {
            let sp_plan = sparse_full_decode_plan(check_pos, eng.max_ctx, Some(4), 4);
            let ar = run.ar_at();
            let act_buf = eng.act.borrow();
            let act_f32 = unsafe {
                std::slice::from_raw_parts(act_buf.contents().as_ptr() as *const f32, act_buf.length() / 4)
            };
            let sk_borrow = lane.full_sketch.borrow();
            let sk_buf = sk_borrow.as_ref().expect("Layer 2 sketch buffer");
            let sk_bytes =
                unsafe { std::slice::from_raw_parts(sk_buf.contents().as_ptr() as *const u8, sk_buf.length()) };
            for g in 0..NKV {
                let mut qp_grp = [[0.0f32; HD]; 3];
                let mut sink_grp = [0.0f32; 3];
                for h in 0..3 {
                    let qh = g * 3 + h;
                    sink_grp[h] = act_f32[ar.sink as usize + qh];
                    for d in 0..HD {
                        qp_grp[h][d] = act_f32[ar.q as usize + qh * HD + d];
                    }
                }
                let far_scores: Vec<f32> = (sp_plan.far_start_blk..(sp_plan.far_start_blk + sp_plan.n_far_blocks))
                    .map(|blk| {
                        let off = crate::blocks::sparse_sketch_byte_offset(blk as u32, 0, g as u32).unwrap();
                        crate::blocks::score_wht2_head_sketch_cpu(
                            &sk_bytes[off..off + crate::blocks::WHT2_HEAD_SKETCH_BYTES],
                            0,
                            g as u32,
                            &qp_grp,
                            &sink_grp,
                        )
                    })
                    .collect();
                let cpu_sel = crate::blocks::select_sparse_topk_cpu(
                    sp_plan.anchor_blocks,
                    sp_plan.far_start_blk,
                    sp_plan.recent_start_blk,
                    sp_plan.total_blocks,
                    sp_plan.top_k,
                    &far_scores,
                );
                let gpu_sel = eng.last_sparse_selected_blocks(0, 0, g);
                assert_eq!(
                    gpu_sel, cpu_sel,
                    "real model pass 0 kv_head {g}: GPU k_score_full_sketch_dec != select_sparse_topk_cpu"
                );
            }
        }

        // Also test GPU `k_score_full_sketch_dec` directly on engineered equal-score ties + NaN sink!
        {
            let n_blks_tie = 26usize; // 4 anchors + 6 far (blks 4..10) + 16 recent (blks 10..26), top_k = 3
            let tie_sk_buf = eng.gpu.buffer(n_blks_tie * crate::blocks::FULL_SKETCH_BYTES);
            unsafe {
                std::ptr::write_bytes(
                    tie_sk_buf.contents().as_ptr() as *mut u8,
                    0,
                    n_blks_tie * crate::blocks::FULL_SKETCH_BYTES,
                );
            }
            // Write identical valid sketches into blks 5, 6, 7 (3-way tie!) and a stronger sketch into blk 9,
            // leaving blks 4 and 8 zeroed (`-1e30`). Top-3 far must pick `[5, 6, 9]` (blk 5 & 6 win tie over 7!).
            {
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(tie_sk_buf.contents().as_ptr() as *mut u8, tie_sk_buf.length())
                };
                for (blk, sc_f) in [(5usize, 1.0f32), (6, 1.0), (7, 1.0), (9, 2.5)] {
                    let off = crate::blocks::sparse_sketch_byte_offset(blk as u32, 0, 0).unwrap();
                    let w0 = 0xFFFF_FFFFu32.to_le_bytes(); // all code=3 (+1.5104)
                    for w in 0..8 {
                        dst[off + w * 4..off + (w + 1) * 4].copy_from_slice(&w0);
                    }
                    let sc_h = crate::blocks::f32_to_f16_bits(sc_f).to_le_bytes();
                    dst[off + 256..off + 258].copy_from_slice(&sc_h);
                }
            }
            let mut tie_a = vec![0.0f32; NH * HD + NH + 64];
            for (d, slot_a) in tie_a.iter_mut().enumerate().take(HD) {
                *slot_a = crate::blocks::sparse_rademacher_sign(0, 0, d as u32);
            }
            let tie_abuf = eng.gpu.buffer_with(unsafe {
                std::slice::from_raw_parts(tie_a.as_ptr() as *const u8, tie_a.len() * 4)
            });
            let total_sel = 4 + 3 + 16; // 23
            let tie_task = SparseDecTask {
                span_idx: 0,
                pos: (n_blks_tie * 64 - 1) as u32,
                bt_full_base: 0,
                anchor_blks: 4,
                far_start_blk: 4,
                n_far_blks: 6,
                recent_start_blk: 10,
                total_blks: n_blks_tie as u32,
                top_k: 3,
                total_sel_blks: total_sel as u32,
                blks_per_split: 1,
                nsplit: total_sel as u32,
                sel_out_base: 0,
                qp_off: 0,
                rp_off: 0,
                sink_off: (NH * HD) as u32,
                kv_cur_off: 0,
                part_off: 0,
                kv_cap: (n_blks_tie * 64) as u32,
                flags: 2, // f32 qp
            };
            let tie_sbuf = eng.gpu.buffer((64 + NKV * total_sel) * 4);
            unsafe {
                *(tie_sbuf.contents().as_ptr() as *mut SparseDecTask) = tie_task;
            }
            let sa = ScoreFullSketchArgs {
                pass_idx: 0,
                slots_per_slab: 1024,
                n_tasks: 1,
                is_paged: 0,
                tasks_u32_off: 0,
                sel_u32_base: 64,
                pass_sel_stride: (NKV * total_sel) as u32,
                pad0: 0,
            };
            let cb = eng.gpu.cmd();
            {
                let e = Enc::new(&cb);
                e.pso(&eng.gpu.pso("k_score_full_sketch_dec"));
                e.buf(&tie_abuf, 0, 2);
                e.bytes(&sa, 5);
                e.buf(&eng.ctr, 0, 8);
                e.buf(&tie_sk_buf, 0, 13);
                e.buf(&tie_sbuf, 0, 14);
                e.dispatch((NKV, 1, 1), 256);
                e.end();
            }
            cb.commit();
            cb.waitUntilCompleted();
            let got_tie = unsafe {
                std::slice::from_raw_parts((tie_sbuf.contents().as_ptr() as *const u32).add(64), total_sel).to_vec()
            };
            let mut want_tie: Vec<u32> = (0..4).collect();
            want_tie.extend([5, 6, 9]);
            want_tie.extend(10..26);
            assert_eq!(got_tie, want_tie, "GPU 4-pass radix tie-break must pick ascending [5, 6, 9]");
        }
    }

    // -------------------------------------------------------------------------
    // Part 4 (#5b): Multi-span Layer 2 sparse `encode_decode` (2 active sparse spans)
    // -------------------------------------------------------------------------
    {
        eng.set_full_attn_budget(None);
        eng.set_sparse_anchors(4);
        eng.set_sparse_topk(Some(4));
        eng.ensure_batch(1024);
        eng.ensure_dbatch(2);

        let pos_a = 1664usize; // 27 blocks > 24-block budget
        let pos_b = 1792usize; // 29 blocks > 24-block budget
        let run_solo_l2 = |p_len: usize| -> Vec<f32> {
            let l = Lane::new(&eng);
            let r = eng.on(&l);
            r.reserve(2048, false);
            r.set_tokens(0, &prompt_toks[..=p_len]);
            let mut p0 = 0usize;
            while p0 < p_len {
                let n = (p_len - p0).min(1024);
                let cb = eng.gpu.cmd();
                r.encode_prefill(&cb, p0, n, false, false);
                cb.commit();
                eng.wait_step(&cb, "prefill", p0).unwrap();
                p0 += n;
            }
            let cb = eng.gpu.cmd();
            eng.encode_decode(&cb, &[Span { lane: &l, p0: p_len, t: 1 }], true, false);
            cb.commit();
            eng.wait_step(&cb, "decode", p_len).unwrap();
            eng.span_logits(0).to_vec()
        };
        let want_a = run_solo_l2(pos_a);
        let want_b = run_solo_l2(pos_b);

        let l2_a = Lane::new(&eng);
        let l2_b = Lane::new(&eng);
        eng.on(&l2_a).reserve(2048, false);
        eng.on(&l2_b).reserve(2048, false);
        eng.on(&l2_a).set_tokens(0, &prompt_toks[..=pos_a]);
        eng.on(&l2_b).set_tokens(0, &prompt_toks[..=pos_b]);
        for (l_ref, p_len) in [(&l2_a, pos_a), (&l2_b, pos_b)] {
            let mut p0 = 0usize;
            while p0 < p_len {
                let n = (p_len - p0).min(1024);
                let cb = eng.gpu.cmd();
                eng.on(l_ref).encode_prefill(&cb, p0, n, false, false);
                cb.commit();
                eng.wait_step(&cb, "prefill", p0).unwrap();
                p0 += n;
            }
        }
        let cb = eng.gpu.cmd();
        eng.encode_decode(
            &cb,
            &[
                Span { lane: &l2_a, p0: pos_a, t: 1 },
                Span { lane: &l2_b, p0: pos_b, t: 1 },
            ],
            true,
            false,
        );
        cb.commit();
        eng.wait_step(&cb, "decode", pos_a).unwrap();
        let got_a = eng.span_logits(0).to_vec();
        let got_b = eng.span_logits(1).to_vec();
        assert_eq!(
            got_a.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            want_a.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            "2-span Layer 2 sparse decode span 0 must match solo Layer 2 bit-for-bit"
        );
        assert_eq!(
            got_b.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            want_b.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            "2-span Layer 2 sparse decode span 1 must match solo Layer 2 bit-for-bit"
        );
    }

    // -------------------------------------------------------------------------
    // Part 5 (#1 & #5a): Mixed-batch Layer 3 regrouping (passthrough + sparse)
    //   AND Bug #1 exact reproducer:
    //   Lane A decodes passthrough across offsets `10..40` of block 10 (`pos = 650..680`),
    //   planting a unique needle `"9e4b2c71a803f5d6"` inside sub-block 2 (`offsets 16..31`),
    //   joins a mixed batch with sparse Lane B at offset `40` (`pos = 680..704`),
    //   continues past the 1,536-token threshold, catches up block 10 via `k_build_full_sketch_slots`,
    //   and retrieves `"9e4b2c71a803f5d6"` verbatim!
    // -------------------------------------------------------------------------
    {
        // (5a.1) Mixed-batch 1 passthrough lane (`pos = 200`) + 1 sparse lane (`pos = pf_split`) == solo bit-for-bit!
        let short_pos = 200usize;
        eng.set_sparse_topk(None);
        let want_short_solo = {
            let paged = Layer3Pool::new(&eng, 1);
            let l = paged.new_lane(&prompt_toks[..=short_pos + 2], ctx);
            paged.prefill(&[(l, 0, short_pos)]);
            paged.decode(&[(l, short_pos)]);
            let lg = paged.logits(0).to_vec();
            paged.end_lane(l);
            lg
        };
        eng.set_sparse_anchors(4);
        eng.set_sparse_topk(Some(4));
        let want_sparse_solo = {
            let paged = Layer3Pool::new(&eng, 1);
            let l = paged.new_lane(&prompt_toks, ctx);
            let mut p0 = 0usize;
            while p0 < pf_split {
                let n = (pf_split - p0).min(1024);
                paged.prefill(&[(l, p0, n)]);
                p0 += n;
            }
            paged.decode(&[(l, pf_split)]);
            let lg = paged.logits(0).to_vec();
            paged.end_lane(l);
            lg
        };
        {
            let paged = Layer3Pool::new(&eng, 2);
            let l_short = paged.new_lane(&prompt_toks[..=short_pos + 2], ctx);
            let l_sparse = paged.new_lane(&prompt_toks, ctx);
            paged.prefill(&[(l_short, 0, short_pos)]);
            let mut p0 = 0usize;
            while p0 < pf_split {
                let n = (pf_split - p0).min(1024);
                paged.prefill(&[(l_sparse, p0, n)]);
                p0 += n;
            }
            paged.decode(&[(l_short, short_pos), (l_sparse, pf_split)]);
            let got_short = paged.logits(0).to_vec();
            let got_sparse = paged.logits(1).to_vec();
            assert_eq!(
                got_short.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                want_short_solo.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                "mixed-batch passthrough lane must match dense solo bit-for-bit"
            );
            assert_eq!(
                got_sparse.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                want_sparse_solo.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                "mixed-batch sparse lane must match sparse solo bit-for-bit"
            );
            paged.end_lane(l_short);
            paged.end_lane(l_sparse);
        }

        // (5a.2) Bug #1 exact reproducer:
        // Build `lane_a` prompt where block 10 (`pos = 640..704`) holds needle `"9e4b2c71a803f5d6"` starting at
        // offset 16 (`pos = 656`, sub-block 2!).
        let mixed_needle = "9e4b2c71a803f5d6";
        let mut a_toks = tk.encode(
            "// Registry header. Constants below map identifiers to unique 64-bit hex keys.\n",
            true,
        );
        let mut di = 0usize;
        while a_toks.len() < 642 {
            a_toks.extend_from_slice(&tk.encode(distractors[di % distractors.len()], false));
            di += 1;
        }
        a_toks.truncate(642);
        let one_slash = tk.encode("/", false);
        while a_toks.len() < 649 {
            a_toks.extend_from_slice(&one_slash);
        }
        a_toks.truncate(649);
        a_toks.extend_from_slice(&tk.encode("\n", false));
        a_toks.truncate(650); // `pos = 650` == block 10 offset 10 (`ib = 10`)!
        assert_eq!(a_toks.len(), 650);
        // Entire `K9` identifier + `"9e4b2c71a803f5d6"` literal sits inside `pos = 650..680` (`ib = 10..40`),
        // spanning sub-block 2 (`ib = 16..23`, `pos = 656..664`)!
        let sub2_stmt = format!("const K9: u64 = 0x{mixed_needle};\n");
        let sub2_toks = tk.encode(&sub2_stmt, false);
        assert!(
            650 + sub2_toks.len() <= 680 && 650 + sub2_toks.len() > 660,
            "sub-block 2 needle ({} toks) must span offsets 16..23 and finish before offset 40 (`pos = 680`)",
            sub2_toks.len()
        );
        a_toks.extend_from_slice(&sub2_toks);
        while a_toks.len() < 704 {
            a_toks.extend_from_slice(&tk.encode("// filler\n", false));
        }
        a_toks.truncate(704); // End of block 10!
        while a_toks.len() < 2320 {
            a_toks.extend_from_slice(&tk.encode(distractors[di % distractors.len()], false));
            di += 1;
        }
        let a_query =
            "// Echo the exact hex literal assigned to K9 above:\nconst ECHO_K9: u64 = K9; // literal = 0x";
        let a_qtoks = tk.encode(a_query, false);
        let a_pf_end = a_toks.len();
        a_toks.extend_from_slice(&a_qtoks);
        let a_total = a_toks.len();
        let mut a_seq = a_toks.clone();
        a_seq.resize(a_total + 24, 0);

        eng.set_sparse_anchors(4);
        eng.set_sparse_topk(Some(4));
        let paged = Layer3Pool::new(&eng, 2);
        let lane_a = paged.new_lane(&a_seq, ctx);
        let lane_b = paged.new_lane(&prompt_toks, ctx);

        // 1. Prefill `lane_b` to `pf_split` (~4,480 tokens, active sparse!) and `lane_a` to `650` (`blk = 10, ib = 10`).
        let mut p0 = 0usize;
        while p0 < pf_split {
            let n = (pf_split - p0).min(1024);
            paged.prefill(&[(lane_b, p0, n)]);
            p0 += n;
        }
        paged.prefill(&[(lane_a, 0, 650)]);
        eng.flush_completed_sketch_updates();

        let blk10_slot = {
            let ptrs = paged.borrow_lane_ptrs(&[lane_a]);
            let l_ref = unsafe { &*ptrs[0] };
            let s = l_ref
                .block_table()
                .borrow()
                .get(crate::blocks::BlockKind::Full, crate::blocks::BlockIndex::new(10))
                .unwrap()
                .unwrap()
                .slot();
            assert_eq!(eng.block_pool().borrow().full.slot_sketch_valid_len(s).unwrap(), 10);
            s
        };

        // 2. Decode `lane_a` SOLO (passthrough!) from offset 10 to 39 (`pos = 650..680`), writing the needle at `656..`!
        for pos in 650..680usize {
            paged.decode(&[(lane_a, pos)]);
        }
        eng.flush_completed_sketch_updates();
        assert_eq!(
            eng.block_pool().borrow().full.slot_sketch_valid_len(blk10_slot).unwrap(),
            10,
            "solo passthrough decode must leave block 10 sketch_valid_len at 10"
        );

        // 3. At offset 40 (`pos = 680`), `lane_a` joins a MIXED BATCH alongside sparse `lane_b` through `pos = 703`!
        //    `sketch_valid_len` MUST stay `10` (never jump to `41..64` over unbuilt sub-block 2!).
        for step_i in 0..24usize {
            let pos_a_mix = 680 + step_i;
            let pos_b_mix = pf_split + (step_i % 4);
            paged.decode(&[(lane_a, pos_a_mix), (lane_b, pos_b_mix)]);
            eng.flush_completed_sketch_updates();
            assert_eq!(
                eng.block_pool().borrow().full.slot_sketch_valid_len(blk10_slot).unwrap(),
                10,
                "Bug #1 guard: mixed-batch step at pos_a={pos_a_mix} (ib={}) must NOT jump sketch_valid_len past 10",
                pos_a_mix & 63
            );
        }

        // 4. Advance `lane_a` from `704` past the 1,536-token threshold (`a_pf_end ~ 2,330`), then decode query + 20 tokens!
        let mut pa = 704usize;
        while pa < a_pf_end {
            let n = (a_pf_end - pa).min(1024);
            paged.prefill(&[(lane_a, pa, n)]);
            pa += n;
        }
        let mut saw_blk10 = false;
        for pos in a_pf_end..(a_total - 1) {
            paged.decode(&[(lane_a, pos)]);
            for pass_idx in 0..crate::blocks::FULL_PASSES {
                for g in 0..NKV {
                    if eng.last_sparse_selected_blocks(0, pass_idx, g).contains(&10) {
                        saw_blk10 = true;
                    }
                }
            }
        }
        assert_eq!(
            eng.block_pool().borrow().full.slot_sketch_valid_len(blk10_slot).unwrap(),
            64,
            "once lane_a crosses sparse threshold, k_build_full_sketch_slots must catch up block 10 to valid_len = 64"
        );
        let mut a_gen = Vec::with_capacity(20);
        let mut a_cur = a_toks[a_total - 1];
        for step in 0..20usize {
            let pos = (a_total - 1) + step;
            paged.set_token(lane_a, pos, a_cur);
            paged.decode(&[(lane_a, pos)]);
            for pass_idx in 0..crate::blocks::FULL_PASSES {
                for g in 0..NKV {
                    if eng.last_sparse_selected_blocks(0, pass_idx, g).contains(&10) {
                        saw_blk10 = true;
                    }
                }
            }
            let lg = paged.logits(0);
            a_cur = crate::sampler::checked_argmax(&lg).unwrap() as u32;
            a_gen.push(a_cur);
        }
        let a_text: String = a_gen.iter().flat_map(|&id| tk.decode_bytes(id)).map(char::from).collect();
        eprintln!("[mixed_batch_bug1] blk10_selected={saw_blk10} => {a_text:?}");
        assert!(saw_blk10, "Bug #1 regression: caught-up block 10 must be selected into Top-4");
        assert!(
            a_text.contains(mixed_needle),
            "Bug #1 regression: lane_a must retrieve sub-block 2 needle {mixed_needle:?} verbatim, got: {a_text:?}"
        );
        paged.end_lane(lane_a);
        paged.end_lane(lane_b);
    }

    // -------------------------------------------------------------------------
    // Part 6 (#5c & #10):
    //   - `#5c`: `--loopcd 0.3` dry coda (`encode_decode_one_pass(..., true)`) preserves `sketch_valid_len` & KV,
    //            and fused `encode_decode_with_omegas(..., &[0.3])` recovers the 4,500-token needle!
    //   - `#10`: `sketch_valid_len` stays uncommitted before `wait_step`, is discarded on `inject_wait_failure`,
    //            and commits only when `wait_step` returns `Ok(())`!
    // -------------------------------------------------------------------------
    {
        eng.set_sparse_anchors(4);
        eng.set_sparse_topk(Some(4));
        eng.reserve_loopcd_weak(2);
        let paged = Layer3Pool::new(&eng, 1);
        let mut full_seq = prompt_toks.clone();
        full_seq.resize(total_prompt + 24, 0);
        let l = paged.new_lane(&full_seq, ctx);

        // `#10`: Verify deferred `sketch_valid_len` staging + `inject_wait_failure` discard on block 0!
        {
            let ptrs = paged.borrow_lane_ptrs(&[l]);
            let l_ref = unsafe { &*ptrs[0] };
            let (s0, g0) = {
                let mut pools = eng.block_pool().borrow_mut();
                let (s, _) = pools.full.take_free().unwrap();
                let g = pools.full.record(s).unwrap().generation();
                let (sw, _) = pools.window.take_free().unwrap();
                let gw = pools.window.record(sw).unwrap().generation();
                let mut tbl = l_ref.block_table().borrow_mut();
                tbl.fill(&mut pools.full, crate::blocks::BlockIndex::new(0), s, g).unwrap();
                tbl.fill(&mut pools.window, crate::blocks::BlockIndex::new(0), sw, gw).unwrap();
                (s, g)
            };
            assert_eq!(eng.block_pool().borrow().full.slot_sketch_valid_len(s0).unwrap(), 0);
            let cb_fail = eng.gpu.cmd();
            eng.encode_spans(&cb_fail, &[Span { lane: l_ref, p0: 0, t: 64 }], false, false);
            // Before commit/wait, `slot_sketch_valid_len` MUST still be 0 (staged, not yet committed!).
            assert_eq!(
                eng.block_pool().borrow().full.slot_sketch_valid_len(s0).unwrap(),
                0,
                "sketch_valid_len must not advance before wait_step completes"
            );
            crate::metal::inject_wait_failure("prefill", 0);
            cb_fail.commit();
            let err = eng.wait_step(&cb_fail, "prefill", 0);
            crate::metal::clear_wait_failure();
            assert!(err.is_err(), "injected wait failure must surface Err");
            eng.flush_completed_sketch_updates();
            assert_eq!(
                eng.block_pool().borrow().full.slot_sketch_valid_len(s0).unwrap(),
                0,
                "failed wait_step must discard staged sketch_valid_len update"
            );

            // Latent `mark_slot_sketch_dirty` epoch check: a batch encoded BEFORE `mark_slot_sketch_dirty(s0)`
            // bumps `slot_sketch_epoch(s0)` MUST NOT overwrite `valid_len = 0` when its completion is processed!
            let cb_ep = eng.gpu.cmd();
            eng.encode_spans(&cb_ep, &[Span { lane: l_ref, p0: 0, t: 64 }], false, false);
            cb_ep.commit();
            cb_ep.waitUntilCompleted();
            eng.block_pool().borrow_mut().full.mark_slot_sketch_dirty(s0);
            eng.commit_sketch_updates_for(&cb_ep);
            assert_eq!(
                eng.block_pool().borrow().full.slot_sketch_valid_len(s0).unwrap(),
                0,
                "stale pre-dirty GPU batch must not overwrite mark_slot_sketch_dirty valid_len = 0"
            );

            // Clean up manual block 0 mapping before running `Layer3Pool::prefill`.
            let mut pools = eng.block_pool().borrow_mut();
            let mut tbl = l_ref.block_table().borrow_mut();
            tbl.clear_kind_entry(&mut pools.full, crate::blocks::BlockIndex::new(0)).unwrap();
            tbl.clear_kind_entry(&mut pools.window, crate::blocks::BlockIndex::new(0)).unwrap();
            let _ = g0;
        }

        // Pipelined 2-in-flight CLI `Session::generate` (`Sampler` greedy) check:
        // Prefill 1,656 tokens (`> 1,536` threshold, 8 tokens before block 25 -> 26 rollover at 1,664)
        // and generate 16 pipelined tokens — `take_l2_catchup_dispatches()` MUST be 0!
        {
            let mut sess = crate::session::Session::new(&eng, &tk);
            let first = sess.prefill(&prompt_toks[..1656]).expect("Session::prefill 1656");
            let _ = eng.take_l2_catchup_dispatches();
            let mut sampler = crate::sampler::Sampler::new(0.0, 0, 1.0, eng.softcap, 42);
            let mut emitted = Vec::with_capacity(16);
            let n_gen = sess
                .generate(first, 16, &mut sampler, |tok| {
                    emitted.push(tok);
                    true
                })
                .expect("Session::generate 2-in-flight greedy");
            let redundant_catchups = eng.take_l2_catchup_dispatches();
            eprintln!(
                "[session_l2_pipelined] n_gen={n_gen}, emitted_len={}, redundant_catchups={redundant_catchups}",
                emitted.len()
            );
            assert_eq!(n_gen, 16);
            assert_eq!(
                redundant_catchups, 0,
                "2-in-flight pipelined Session::generate must dispatch 0 redundant k_build_full_sketch_l2 catch-ups"
            );
            eng.ensure_batch(1024);
            eng.ensure_dbatch(2);
        }

        let mut p0 = 0usize;
        while p0 < pf_split {
            let n = (pf_split - p0).min(1024);
            paged.prefill(&[(l, p0, n)]);
            p0 += n;
        }
        eng.flush_completed_sketch_updates();

        // `#5c.1`: `encode_decode_one_pass(..., dry_coda = true)` at `pf_split` preserves `sketch_valid_len` and `lane_hash`!
        {
            // Ensure tail block is allocated at `pf_split` by stepping `pf_split` once, then inspect `pf_split + 1` dry coda.
            paged.decode(&[(l, pf_split)]);
            eng.flush_completed_sketch_updates();
            let dry_pos = pf_split + 1;
            let ptrs = paged.borrow_lane_ptrs(&[l]);
            let l_ref = unsafe { &*ptrs[0] };
            let tail_bi = crate::blocks::BlockIndex::new((dry_pos / 64) as u32);
            let tail_slot = l_ref
                .block_table()
                .borrow()
                .get(crate::blocks::BlockKind::Full, tail_bi)
                .unwrap()
                .unwrap()
                .slot();
            let valid_before = eng.block_pool().borrow().full.slot_sketch_valid_len(tail_slot).unwrap();
            let coda_cs_range = Engine::cs_slot_byte_range(LOOP_END..N_PHYS);
            let cs_before = eng.on(l_ref).get_cs()[coda_cs_range.clone()].to_vec();
            let kv_before = eng.block_pool().borrow().full.slot_bytes(tail_slot).unwrap().to_vec();
            // Note: `encode_decode_one_pass(..., dry_coda = true)` writes prelude+loop0 KV/CS while keeping coda `18..24` dry,
            // and MUST NOT advance `slot_sketch_valid_len(tail_slot)` (`one_pass_dry.is_some()`)!
            let cs_full_saved = eng.on(l_ref).get_cs();
            let cb_dry = eng.gpu.cmd();
            eng.encode_decode_one_pass(&cb_dry, &[Span { lane: l_ref, p0: dry_pos, t: 1 }], true);
            cb_dry.commit();
            eng.wait_step(&cb_dry, "decode", dry_pos).unwrap();
            let valid_after = eng.block_pool().borrow().full.slot_sketch_valid_len(tail_slot).unwrap();
            let cs_after = eng.on(l_ref).get_cs()[coda_cs_range].to_vec();
            assert_eq!(valid_after, valid_before, "dry coda pass must preserve sketch_valid_len");
            assert_eq!(cs_after, cs_before, "dry coda pass must preserve coda CS[18..24]");
            // Restore prelude/loop0 KV+CS before continuing normal decode on `l`.
            eng.on(l_ref).set_cs(&cs_full_saved);
            eng.block_pool()
                .borrow_mut()
                .full
                .slot_bytes_mut(tail_slot)
                .unwrap()
                .copy_from_slice(&kv_before);
        }

        // `#5c.2`: Fused `--loopcd 0.3` (`set_loopcd_omega(0.3)`) + `--sparse-topk 4` recovers the needle verbatim!
        eng.set_loopcd_omega(0.3);
        for pos in (pf_split + 1)..(total_prompt - 1) {
            paged.decode(&[(l, pos)]);
        }
        let mut lcd_gen = Vec::with_capacity(20);
        let mut lcd_cur = prompt_toks[total_prompt - 1];
        for step in 0..20usize {
            let pos = (total_prompt - 1) + step;
            paged.set_token(l, pos, lcd_cur);
            paged.decode(&[(l, pos)]);
            assert!(eng.span_loopcd(0), "LoopCD omega=0.3 must blend logits on sparse decode");
            let lg = paged.logits(0);
            assert!(lg.iter().all(|x| x.is_finite()));
            lcd_cur = crate::sampler::checked_argmax(&lg).unwrap() as u32;
            lcd_gen.push(lcd_cur);
        }
        eng.set_loopcd_omega(0.0);
        paged.end_lane(l);
        let lcd_out: String = lcd_gen.iter().flat_map(|&id| tk.decode_bytes(id)).map(char::from).collect();
        eprintln!("[needle_loopcd] --sparse-topk 4 --loopcd 0.3 => {lcd_out:?}");
        assert!(
            lcd_out.contains(needle_value),
            "--sparse-topk 4 + --loopcd 0.3 must recover {needle_value:?} verbatim, got: {lcd_out:?}"
        );
    }

    // -------------------------------------------------------------------------
    // Part 7 (#5d): `--no-mpp` sparse passthrough parity & 4,500-token needle recovery!
    // -------------------------------------------------------------------------
    {
        DISABLE_MPP.store(true, std::sync::atomic::Ordering::Relaxed);
        let eng_nompp = Engine::prepare_model(&model, ctx, LaneStore::Contiguous)
            .expect("prepare Inkling-2-Mini --no-mpp")
            .into_engine(false, 1024)
            .expect("load Inkling-2-Mini --no-mpp");
        DISABLE_MPP.store(false, std::sync::atomic::Ordering::Relaxed);
        assert!(!eng_nompp.use_mpp && !eng_nompp.hgemm, "--no-mpp engine must disable MPP and hgemm");
        eng_nompp.ensure_batch(1024);
        eng_nompp.ensure_dbatch(1);

        // Short-context passthrough parity on `--no-mpp`: `None` == `Some(4)` bit-for-bit!
        let short_p = tk.encode("Verify non-MPP Metal 3 simdgroup passthrough bit parity:", true);
        let run_nompp_short = |sp_k: Option<usize>| -> Vec<u32> {
            eng_nompp.set_sparse_anchors(4);
            eng_nompp.set_sparse_topk(sp_k);
            let paged = Layer3Pool::new(&eng_nompp, 1);
            let mut s = short_p.clone();
            s.resize(short_p.len() + 4, 0);
            let l = paged.new_lane(&s, ctx);
            paged.prefill(&[(l, 0, short_p.len() - 1)]);
            paged.decode(&[(l, short_p.len() - 1)]);
            let bits: Vec<u32> = paged.logits(0).iter().map(|x| x.to_bits()).collect();
            paged.end_lane(l);
            bits
        };
        assert_eq!(
            run_nompp_short(None),
            run_nompp_short(Some(4)),
            "--no-mpp short-context passthrough Some(4) must match None bit-for-bit"
        );

        // Active 4,500-token needle retrieval on `--no-mpp` with `--sparse-topk 4`!
        eng_nompp.set_sparse_anchors(4);
        eng_nompp.set_sparse_topk(Some(4));
        let paged = Layer3Pool::new(&eng_nompp, 1);
        let mut full_seq = prompt_toks.clone();
        full_seq.resize(total_prompt + 24, 0);
        let l = paged.new_lane(&full_seq, ctx);
        let mut p0 = 0usize;
        while p0 < pf_split {
            let n = (pf_split - p0).min(1024);
            paged.prefill(&[(l, p0, n)]);
            p0 += n;
        }
        let mut saw_nompp_blk = false;
        for pos in pf_split..(total_prompt - 1) {
            paged.decode(&[(l, pos)]);
            for pass_idx in 0..crate::blocks::FULL_PASSES {
                for g in 0..NKV {
                    if eng_nompp.last_sparse_selected_blocks(0, pass_idx, g).contains(&needle_blk) {
                        saw_nompp_blk = true;
                    }
                }
            }
        }
        let mut nompp_gen = Vec::with_capacity(20);
        let mut nompp_cur = prompt_toks[total_prompt - 1];
        for step in 0..20usize {
            let pos = (total_prompt - 1) + step;
            paged.set_token(l, pos, nompp_cur);
            paged.decode(&[(l, pos)]);
            let lg = paged.logits(0);
            assert!(lg.iter().all(|x| x.is_finite()));
            nompp_cur = crate::sampler::checked_argmax(&lg).unwrap() as u32;
            nompp_gen.push(nompp_cur);
        }
        paged.end_lane(l);
        let nompp_out: String = nompp_gen.iter().flat_map(|&id| tk.decode_bytes(id)).map(char::from).collect();
        eprintln!("[needle_nompp] --no-mpp --sparse-topk 4 (selected={saw_nompp_blk}) => {nompp_out:?}");
        assert!(saw_nompp_blk, "--no-mpp --sparse-topk 4 must select needle block {needle_blk}");
        assert!(
            nompp_out.contains(needle_value),
            "--no-mpp --sparse-topk 4 must recover {needle_value:?} verbatim, got: {nompp_out:?}"
        );
    }

    // Touch `Layer2` unused import if needed.
    let _ = std::marker::PhantomData::<Layer2<'_>>;
}

#[test]
fn kv4_pool_sizing_barena_alignment_and_cpu_paged_kv_undo_roundtrip() {
    use crate::blocks::{
        metal_in_slot_byte_offset_mode, BlockIndex, BlockKind, BlockPools, BlockTable,
        Kv, KvMode, KVB_KV4, KV4_FULL_STRIDE, KV4_ROW_BYTES, KV4_WINDOW_STRIDE,
    };

    // 1. BlockPool capacity scaling: 4 GiB KV budget yields ~3.88x more blocks than FP16 and ~1.94x more than Kv8.
    let budget = 4u64 << 30;
    let max_slab = 16u64 << 30;
    let (w16, f16_cnt) =
        Engine::checked_serve_block_pool_counts_for_mode(budget, KvMode::Fp16, 512, 32768, 4, max_slab, 15).unwrap();
    let (w8, f8_cnt) =
        Engine::checked_serve_block_pool_counts_for_mode(budget, KvMode::Kv8, 512, 32768, 4, max_slab, 15).unwrap();
    let (w4, f4_cnt) =
        Engine::checked_serve_block_pool_counts_for_mode(budget, KvMode::Kv4, 512, 32768, 4, max_slab, 15).unwrap();
    assert!(
        w4 >= w8 && w8 >= w16 && f4_cnt * 100 >= f16_cnt * 380 && (w4 + f4_cnt) * 100 >= (w16 + f16_cnt) * 380,
        "w4={w4} w16={w16} f4={f4_cnt} f16={f16_cnt}"
    );
    assert!(
        f4_cnt * 100 >= f8_cnt * 190 && (w4 + f4_cnt) * 100 >= (w8 + f8_cnt) * 190,
        "w4={w4} w8={w8} f4={f4_cnt} f8={f8_cnt}"
    );
    assert_eq!(KvMode::Kv4.stride_bytes(BlockKind::Full), KV4_FULL_STRIDE);
    assert_eq!(KvMode::Kv4.stride_bytes(BlockKind::Window), KV4_WINDOW_STRIDE);

    // 2. BArena KV4 scratch alignment (`b.sk * 4` and `b.sv * 4` must be exact multiples of 66-byte `kv4_row`)
    // across BOTH `lean = true` (`eng.hgemm == true`, default M5 tensor path) and `lean = false` (`INK_NO_HGEMM=1`),
    // using the real post-`Arena` starting float offset (`ar.total`).
    let ar_start = Arena::new(64, N_VOCAB_PAD).total;
    for lean in [true, false] {
        for t in [64usize, 512, 4096] {
            let b8 = BArena::new(ar_start, t, lean, 1, N_VOCAB_PAD, 32_768);
            let b4 = BArena::new(ar_start, t, lean, KVB_KV4 as usize, N_VOCAB_PAD, 32_768);
            assert_eq!((b4.sk as u64 * 4) % KV4_ROW_BYTES, 0, "lean={lean} t={t}");
            assert_eq!((b4.sv as u64 * 4) % KV4_ROW_BYTES, 0, "lean={lean} t={t}");
            assert!(b4.perm < b8.perm, "KV4 BArena must use strictly fewer floats than KV8 (lean={lean}, t={t})");
            let [start, count] = prefill_scratch_zero_range(&b4);
            assert_eq!(start, b4.sk);
            assert_eq!(start + count, b4.lg);
        }
    }
    let b4_lean = BArena::new(ar_start, 512, true, KVB_KV4 as usize, N_VOCAB_PAD, 32_768);
    let b4_fb = BArena::new(ar_start, 512, false, KVB_KV4 as usize, N_VOCAB_PAD, 32_768);
    assert!(b4_lean.end < b4_fb.end, "lean hgemm BArena must omit f32 fallback scratch under KV4");

    // Verify `lane_worst_case_bytes_for` uses 66-byte KV4 rows rather than `HD * kvb_tag`.
    let wc16 = Engine::lane_worst_case_bytes_for(40, 8, 32768, 2, ar_start as usize);
    let wc8 = Engine::lane_worst_case_bytes_for(40, 8, 32768, 1, ar_start as usize);
    let wc4 = Engine::lane_worst_case_bytes_for(40, 8, 32768, KVB_KV4 as usize, ar_start as usize);
    assert!(wc4 < wc8 && wc8 < wc16, "wc4={wc4} wc8={wc8} wc16={wc16}");

    // Verify `Engine::kv4_codec_digest_from_parts` hashes shader source (`kernels.metal`, `prefill.metal`),
    // codec flags (`dc_enabled`, `use_mpp`, `hgemm`), and the calibrated `K_DC_ROT` bytes.
    let k_src = include_bytes!("../kernels.metal");
    let p_src = include_bytes!("../prefill.metal");
    let dc_tbl = vec![0x42u8; Engine::KV4_DC_TABLE_BYTES];
    let d_base = Engine::kv4_codec_digest_from_parts(k_src, p_src, true, true, true, &dc_tbl);
    let mut k_mut = k_src.to_vec();
    k_mut[0] ^= 1;
    assert_ne!(d_base, Engine::kv4_codec_digest_from_parts(&k_mut, p_src, true, true, true, &dc_tbl));
    let mut p_mut = p_src.to_vec();
    p_mut[0] ^= 1;
    assert_ne!(d_base, Engine::kv4_codec_digest_from_parts(k_src, &p_mut, true, true, true, &dc_tbl));
    assert_ne!(d_base, Engine::kv4_codec_digest_from_parts(k_src, p_src, false, true, true, &dc_tbl));
    assert_ne!(d_base, Engine::kv4_codec_digest_from_parts(k_src, p_src, true, false, true, &dc_tbl));
    assert_ne!(d_base, Engine::kv4_codec_digest_from_parts(k_src, p_src, true, true, false, &dc_tbl));
    let mut dc_mut = dc_tbl.clone();
    dc_mut[1234] ^= 0x80;
    assert_ne!(d_base, Engine::kv4_codec_digest_from_parts(k_src, p_src, true, true, true, &dc_mut));

    // Verify `wait_completed` on `"kv4 dc calibration"` surfaces failed Metal command buffers cleanly.
    if let Some(dev) = objc2_metal::MTLCreateSystemDefaultDevice() {
        use objc2_metal::{MTLCommandBuffer, MTLCommandQueue, MTLDevice};
        let q = dev.newCommandQueue().unwrap();
        crate::metal::inject_wait_failure("kv4 dc calibration", 0);
        let cb = q.commandBufferWithUnretainedReferences().unwrap();
        cb.commit();
        let err = crate::metal::wait_completed(&cb, "kv4 dc calibration", 0).unwrap_err();
        crate::metal::clear_wait_failure();
        assert!(err.contains("kv4 dc calibration") && err.contains("InjectedTestError"), "{err}");
    }

    // 3. CPU-backed `BlockPools` table fill + 48-pass disjoint layout verification at `KVB_KV4 = 66`.
    let mut pools = BlockPools::with_capacities_mode(1, 1, KvMode::Kv4).unwrap();
    let mut tbl = BlockTable::new(1).unwrap();
    let (win_slot, _) = pools.window.take_free().unwrap();
    let (full_slot, _) = pools.full.take_free().unwrap();
    let win_gen = pools.window.record(win_slot).unwrap().generation();
    let full_gen = pools.full.record(full_slot).unwrap().generation();
    tbl.fill(&mut pools.window, BlockIndex::new(0), win_slot, win_gen).unwrap();
    tbl.fill(&mut pools.full, BlockIndex::new(0), full_slot, full_gen).unwrap();

    // Verify all 48 passes' 66-byte rows inside Full/Window blocks are disjoint and fit inside stride.
    let loop_n = LOOP_END - LOOP_START;
    let mut slot_kind = Vec::with_capacity(N_SLOT);
    let (mut swa_i, mut full_i) = (0usize, 0usize);
    for ip in 0..N_SLOT {
        let phys = if ip < N_PHYS { ip } else { LOOP_START + (ip - N_PHYS) % loop_n };
        let swa = !(phys + 1).is_multiple_of(BLOCK);
        if swa {
            slot_kind.push((true, swa_i));
            swa_i += 1;
        } else {
            slot_kind.push((false, full_i));
            full_i += 1;
        }
    }
    let mut full_ranges = Vec::new();
    let mut win_ranges = Vec::new();
    for &(swa, pass_idx) in &slot_kind {
        let kind = if swa { BlockKind::Window } else { BlockKind::Full };
        let stride = KvMode::Kv4.stride_bytes(kind);
        for plane in [Kv::Key, Kv::Value] {
            for h in 0..NKV as u32 {
                for pos in [0u32, 7, 63] {
                    let off = metal_in_slot_byte_offset_mode(kind, KvMode::Kv4, pass_idx as u32, plane, h, pos).unwrap();
                    assert!(off + KV4_ROW_BYTES <= stride);
                    if swa {
                        win_ranges.push((off, off + KV4_ROW_BYTES));
                    } else {
                        full_ranges.push((off, off + KV4_ROW_BYTES));
                    }
                }
            }
        }
    }
    for ranges in [&mut full_ranges, &mut win_ranges] {
        ranges.sort_unstable();
        for w in ranges.windows(2) {
            assert!(w[0].1 <= w[1].0, "overlapping KV4 rows: {:?} vs {:?}", w[0], w[1]);
        }
    }
}

#[test]
#[ignore]
fn kv4_sparse_topk_4k5_needle_1k_scorer_and_spill_restore_on_m5() {
    use crate::blocks::{
        compute_full_slot_wht2_sketch_cpu, KvMode, Slot, BLOCK as KV_BLOCK, FULL_PASSES,
        FULL_SKETCH_BYTES, KVB_KV4,
    };
    use crate::poolgate::{Layer3Pool, StepPath};
    use crate::serve::block_cache::{LaneBlockState, ServeBlockCache};
    use crate::spill::SpillStore;

    fn fnv1a_logits(mut h: u64, logits: &[f32]) -> u64 {
        for &x in logits {
            h = (h ^ u64::from(x.to_bits())).wrapping_mul(0x1000_0000_01b3);
        }
        h
    }

    let model = std::env::var("INKY_TEST_MODEL").unwrap_or_else(|_| crate::default_model());
    std::env::set_var("INK_NO_WARM", "1");
    let ctx = 5120usize;

    let eng = Engine::prepare_model(&model, ctx, LaneStore::Contiguous)
        .expect("prepare Inkling-2-Mini")
        .into_engine_mode(KvMode::Kv4, 1024)
        .expect("load Inkling-2-Mini KV4");
    eng.ensure_batch(1024);
    eng.ensure_dbatch(2);
    let tk = crate::tokenizer::Tokenizer::load(&eng.g);

    let needle_value = "7f3a9c2e4d81b605";
    let mut prompt_toks = tk.encode(
        "// Module registry & telemetry constants. Each constant has a unique identifier and literal.\n",
        true,
    );
    let distractors = [
        "const NET_RETRY_LIMIT_MS: u64 = 4_250;\n",
        "const STORAGE_PAGE_ALIGN: usize = 16_384;\n",
        "const HTTP_KEEPALIVE_SECS: u64 = 90;\n",
        "const SCHEDULER_TICK_BUDGET: usize = 512;\n",
        "const TLS_HANDSHAKE_WINDOW: u64 = 30_000;\n",
        "const METRICS_FLUSH_INTERVAL: u64 = 60;\n",
        "const ROUTER_MAX_INFLIGHT: usize = 2_048;\n",
        "const WORKER_STACK_BYTES: usize = 8_388_608;\n",
    ];
    let mut d_idx = 0usize;
    while prompt_toks.len() < 1796 {
        prompt_toks.extend_from_slice(&tk.encode(distractors[d_idx % distractors.len()], false));
        d_idx += 1;
    }
    while !prompt_toks.len().is_multiple_of(64) {
        prompt_toks.extend_from_slice(&tk.encode("// pad\n", false));
    }
    let needle_start_pos = prompt_toks.len();
    let needle_blk = (needle_start_pos / 64) as u32;
    let needle_stmt = format!(
        "// Critical vault beacon identifier:\nconst VAULT_BEACON_HEX_KEY: u64 = 0x{needle_value};\n"
    );
    let needle_toks = tk.encode(&needle_stmt, false);
    assert!(needle_toks.len() <= 64);
    prompt_toks.extend_from_slice(&needle_toks);
    let needle_end_pos = prompt_toks.len();
    assert_eq!((needle_end_pos - 1) / 64, needle_blk as usize);

    while prompt_toks.len() < 4460 {
        prompt_toks.extend_from_slice(&tk.encode(distractors[d_idx % distractors.len()], false));
        d_idx += 1;
    }
    let query_suffix =
        "// Echo the exact hex literal assigned to VAULT_BEACON_HEX_KEY above:\nconst ECHO_VAULT_BEACON: u64 = VAULT_BEACON_HEX_KEY; // literal = 0x";
    let query_toks = tk.encode(query_suffix, false);
    // Align `pf_split` to a 64-token block boundary so `ServeBlockCache` seals all prefix blocks for SSD spill!
    let pf_split = (prompt_toks.len() / 64) * 64;
    prompt_toks.extend_from_slice(&query_toks);
    let total_prompt = prompt_toks.len();
    assert!(needle_start_pos >= 256 && pf_split > needle_end_pos && total_prompt - needle_end_pos >= 2048);

    // 1. Static `--full-attn-budget 1536` under `--kv4` drops the middle and MISSES the needle!
    {
        eng.set_sparse_topk(None);
        eng.set_full_attn_budget(Some(1536));
        let paged = Layer3Pool::new(&eng, 1);
        let mut full_seq = prompt_toks.clone();
        full_seq.resize(total_prompt + 24, 0);
        let lane = paged.new_lane(&full_seq, ctx);
        let mut p0 = 0usize;
        while p0 < pf_split {
            let n = (pf_split - p0).min(1024);
            paged.prefill(&[(lane, p0, n)]);
            p0 += n;
        }
        for pos in pf_split..(total_prompt - 1) {
            paged.decode(&[(lane, pos)]);
        }
        let mut cur_tok = prompt_toks[total_prompt - 1];
        let mut gen_ids = Vec::with_capacity(20);
        for step in 0..20usize {
            let pos = (total_prompt - 1) + step;
            paged.set_token(lane, pos, cur_tok);
            paged.decode(&[(lane, pos)]);
            let lg = paged.logits(0);
            cur_tok = crate::sampler::checked_argmax(&lg).unwrap() as u32;
            gen_ids.push(cur_tok);
        }
        paged.end_lane(lane);
        let budget_out: String = gen_ids.iter().flat_map(|&id| tk.decode_bytes(id)).map(char::from).collect();
        eprintln!("[kv4_sparse_m5] --kv4 --full-attn-budget 1536 => {budget_out:?}");
        assert!(!budget_out.contains(needle_value), "static budget must miss needle: {budget_out:?}");
    }

    // 2. Fused `--kv4 + --sparse-topk 4` (`1K` scorer vs `4K` scorer bit-parity + CPU==GPU KV4 sketch parity)!
    eng.set_full_attn_budget(None);
    eng.set_sparse_anchors(4);
    eng.set_sparse_min_ctx(0);
    eng.set_sparse_topk(Some(4));

    let run_kv4_sparse_l3 = |force_4k: bool| -> (String, u64, Vec<Vec<u32>>, usize) {
        eng.set_force_sparse_4k_scorer(force_4k);
        let paged = Layer3Pool::new(&eng, 1);
        let mut full_seq = prompt_toks.clone();
        full_seq.resize(total_prompt + 24, 0);
        let lane = paged.new_lane(&full_seq, ctx);
        let mut p0 = 0usize;
        while p0 < pf_split {
            let n = (pf_split - p0).min(1024);
            paged.prefill(&[(lane, p0, n)]);
            p0 += n;
        }

        // Verify byte-exact CPU==GPU `WHT-2bit` sketch parity across all live sealed `KV4` Full slots!
        let mut checked_blocks = 0usize;
        if !force_4k {
            eng.flush_completed_sketch_updates();
            let pools = eng.block_pool().borrow();
            for s_idx in 1..=pools.full.len() as u32 {
                let slot = Slot::new(s_idx).unwrap();
                let rec = pools.full.record(slot).unwrap();
                if rec.refs() == 0 || rec.length() != KV_BLOCK as u32 {
                    continue;
                }
                assert_eq!(pools.full.slot_sketch_valid_len(slot).unwrap(), KV_BLOCK as u8);
                let mut cpu_sk = vec![0u8; FULL_SKETCH_BYTES];
                compute_full_slot_wht2_sketch_cpu(
                    pools.full.slot_bytes(slot).unwrap(),
                    KVB_KV4,
                    KV_BLOCK,
                    &mut cpu_sk,
                );
                let gpu_sk = pools.full.slot_sketch_bytes(slot).unwrap();
                assert_eq!(gpu_sk, cpu_sk.as_slice(), "KV4 CPU!=GPU WHT2 sketch mismatch at slot {s_idx}");
                checked_blocks += 1;
            }
            assert_eq!(checked_blocks, pf_split / KV_BLOCK);
        }

        let mut saw_needle = false;
        let mut all_sel = Vec::new();
        for pos in pf_split..(total_prompt - 1) {
            paged.decode(&[(lane, pos)]);
            for pass_idx in 0..FULL_PASSES {
                for g in 0..NKV {
                    let sel = eng.last_sparse_selected_blocks(0, pass_idx, g);
                    if sel.contains(&needle_blk) {
                        saw_needle = true;
                    }
                    all_sel.push(sel);
                }
            }
        }
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mut cur_tok = prompt_toks[total_prompt - 1];
        let mut gen_ids = Vec::with_capacity(20);
        for step in 0..20usize {
            let pos = (total_prompt - 1) + step;
            paged.set_token(lane, pos, cur_tok);
            paged.decode(&[(lane, pos)]);
            for pass_idx in 0..FULL_PASSES {
                for g in 0..NKV {
                    let sel = eng.last_sparse_selected_blocks(0, pass_idx, g);
                    if sel.contains(&needle_blk) {
                        saw_needle = true;
                    }
                    all_sel.push(sel);
                }
            }
            let lg = paged.logits(0);
            h = fnv1a_logits(h, &lg);
            cur_tok = crate::sampler::checked_argmax(&lg).unwrap() as u32;
            gen_ids.push(cur_tok);
        }
        paged.end_lane(lane);
        eng.set_force_sparse_4k_scorer(false);
        assert!(saw_needle, "KV4 --sparse-topk 4 must rank needle_blk {needle_blk} into Top-4");
        let text: String = gen_ids.iter().flat_map(|&id| tk.decode_bytes(id)).map(char::from).collect();
        (text, h, all_sel, checked_blocks)
    };

    let (out_1k, hash_1k, sel_1k, n_checked_blks) = run_kv4_sparse_l3(false);
    let (out_4k, hash_4k, sel_4k, _) = run_kv4_sparse_l3(true);
    eng.set_force_sparse_wide_scorer(true);
    let (out_wide, hash_wide, sel_wide, _) = run_kv4_sparse_l3(false);
    eng.set_force_sparse_wide_scorer(false);
    eprintln!(
        "[kv4_sparse_m5] 1K scorer => {out_1k:?} (hash={hash_1k:#018x}, cpu_gpu_exact_blks={n_checked_blks}) | 4K scorer => {out_4k:?} (hash={hash_4k:#018x}) | wide scorer => {out_wide:?} (hash={hash_wide:#018x})"
    );
    assert!(out_1k.contains(needle_value), "KV4 --sparse-topk 4 must recover {needle_value:?}: {out_1k:?}");
    assert_eq!(sel_1k, sel_4k, "k_score_full_sketch_dec_1k must select 100% identical blocks to 4K scorer");
    assert_eq!(hash_1k, hash_4k, "k_score_full_sketch_dec_1k must produce bit-identical FP32 logits to 4K scorer");
    assert_eq!(sel_1k, sel_wide, "k_score_full_sketch_dec_wide must select 100% identical blocks to 1K/4K scorers");
    assert_eq!(hash_1k, hash_wide, "k_score_full_sketch_dec_wide must produce bit-identical FP32 logits to 1K/4K scorers");

    // 3. Layer 2 (`encode_step`) `--kv4 + --sparse-topk 4` also recovers `0x7f3a9c2e4d81b605` verbatim!
    {
        let l2_lane = Lane::new(&eng);
        let run = eng.on(&l2_lane);
        run.reserve(ctx, false);
        run.set_tokens(0, &prompt_toks);
        let mut p0 = 0usize;
        while p0 < pf_split {
            let n = (pf_split - p0).min(1024);
            let cb = eng.gpu.cmd();
            eng.encode_spans(&cb, &[Span { lane: &l2_lane, p0, t: n }], false, false);
            cb.commit();
            cb.waitUntilCompleted();
            p0 += n;
        }
        for pos in pf_split..(total_prompt - 1) {
            let cb = eng.gpu.cmd();
            run.encode_step(&cb, pos, false, false);
            cb.commit();
            cb.waitUntilCompleted();
        }
        let mut cur_tok = prompt_toks[total_prompt - 1];
        let mut gen_ids = Vec::with_capacity(20);
        for step in 0..20usize {
            let pos = (total_prompt - 1) + step;
            run.set_tokens(pos, &[cur_tok]);
            let cb = eng.gpu.cmd();
            run.encode_step(&cb, pos, true, false);
            cb.commit();
            cb.waitUntilCompleted();
            let lg = eng.logits();
            cur_tok = crate::sampler::checked_argmax(&lg).unwrap() as u32;
            gen_ids.push(cur_tok);
        }
        let out_l2: String = gen_ids.iter().flat_map(|&id| tk.decode_bytes(id)).map(char::from).collect();
        eprintln!("[kv4_sparse_m5] Layer 2 --kv4 --sparse-topk 4 => {out_l2:?}");
        assert!(out_l2.contains(needle_value), "KV4 Layer 2 --sparse-topk 4 must recover {needle_value:?}: {out_l2:?}");
    }

    // 4. `SpillStore` SSD eviction + poison GPU KV & sketch slabs + `match_and_bind` restore -> bit-identical recovery!
    {
        let spill_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join("test-tmp")
            .join(format!("kv4-sparse-m5-spill-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&spill_dir);
        std::fs::create_dir_all(&spill_dir).unwrap();
        let kv4_digest = eng.kv4_codec_digest();
        let model_fp = eng.model_fingerprint() ^ u64::from_le_bytes(kv4_digest[0..8].try_into().unwrap());

        eng.try_init_serve_block_pools(512 << 20, 2).unwrap();
        let store = SpillStore::open_with_kv4_digest(&spill_dir, 256 << 20, kv4_digest).unwrap();
        let mut cache = ServeBlockCache::with_spill_compat_sparse(store, None, Some(4), 4, model_fp);

        // Save sealed prefix `[0..pf_split)` (`prompt_len = pf_split + 1`) and evict to SSD!
        let prefix_prompt = prompt_toks[..=pf_split].to_vec();
        {
            let lane = Lane::new_blocked(&eng, ctx);
            eng.on(&lane).set_tokens(0, &prefix_prompt);
            let mut st = LaneBlockState { prompt_len: prefix_prompt.len(), ..Default::default() };
            let mut p0 = 0usize;
            while p0 < pf_split {
                let n = (pf_split - p0).min(1024);
                {
                    let mut pools = eng.block_pool().borrow_mut();
                    let mut tbl = lane.block_table().borrow_mut();
                    cache.ensure_span_blocks(&mut pools, &mut tbl, p0, n).unwrap();
                }
                let cb = eng.gpu.cmd();
                eng.encode_spans(&cb, &[Span { lane: &lane, p0, t: n }], false, false);
                cb.commit();
                cb.waitUntilCompleted();
                {
                    let mut pools = eng.block_pool().borrow_mut();
                    let mut tbl = lane.block_table().borrow_mut();
                    cache.finish_prefill_span(&mut pools, &mut tbl, &mut st, &prefix_prompt, p0, n, || {
                        eng.on(&lane).get_cs()
                    });
                }
                p0 += n;
            }
            eng.flush_completed_sketch_updates();
            let mut pools = eng.block_pool().borrow_mut();
            let mut tbl = lane.block_table().borrow_mut();
            cache.release_lane(&mut pools, &mut tbl, &mut st);
            assert!(cache.evict_all_starts_for_test(&mut pools) >= 1);
            assert!(cache.spilled_start_count() >= 1);
            assert_eq!(cache.peek_match_len(&pools, &prompt_toks), 0);
            // Poison all Full & Window KV + sketch slots in unified memory so restore MUST read SSD + run `k_build_full_sketch_slots`!
            for idx in 1..=pools.full.len() as u32 {
                let s = Slot::new(idx).unwrap();
                assert_eq!(pools.full.record(s).unwrap().refs(), 0);
                pools.full.slot_bytes_mut(s).unwrap().fill(0);
                pools.full.slot_sketch_bytes_mut(s).unwrap().fill(0xAA);
            }
            for idx in 1..=pools.window.len() as u32 {
                let s = Slot::new(idx).unwrap();
                assert_eq!(pools.window.record(s).unwrap().refs(), 0);
                pools.window.slot_bytes_mut(s).unwrap().fill(0);
            }
        }

        // Restore `[0..pf_split)` from SSD via `match_and_bind`, decode query + 20 tokens, and verify bit-identical hash!
        let lane2 = Lane::new_blocked(&eng, ctx);
        let mut full_seq = prompt_toks.clone();
        full_seq.resize(total_prompt + 24, 0);
        eng.on(&lane2).set_tokens(0, &full_seq);
        let mut st2 = LaneBlockState { prompt_len: total_prompt, ..Default::default() };
        let (matched, cs_restored) = {
            let mut pools = eng.block_pool().borrow_mut();
            let mut tbl = lane2.block_table().borrow_mut();
            cache.match_and_bind(&mut pools, &mut tbl, &mut st2, &prompt_toks).unwrap()
        };
        assert_eq!(matched, pf_split);
        eng.on(&lane2).set_cs(&cs_restored);

        for pos in pf_split..(total_prompt - 1) {
            {
                let mut pools = eng.block_pool().borrow_mut();
                let mut tbl = lane2.block_table().borrow_mut();
                cache.ensure_span_blocks(&mut pools, &mut tbl, pos, 1).unwrap();
            }
            let cb = eng.gpu.cmd();
            eng.encode_decode(&cb, &[Span { lane: &lane2, p0: pos, t: 1 }], false, false);
            cb.commit();
            cb.waitUntilCompleted();
            {
                let mut pools = eng.block_pool().borrow_mut();
                let mut tbl = lane2.block_table().borrow_mut();
                cache.finish_decode_span(&mut pools, &mut tbl, &mut st2, pos);
            }
        }
        let mut h_spill = 0xcbf2_9ce4_8422_2325u64;
        let mut cur_tok = prompt_toks[total_prompt - 1];
        let mut gen_ids = Vec::with_capacity(20);
        for step in 0..20usize {
            let pos = (total_prompt - 1) + step;
            {
                let mut pools = eng.block_pool().borrow_mut();
                let mut tbl = lane2.block_table().borrow_mut();
                cache.ensure_span_blocks(&mut pools, &mut tbl, pos, 1).unwrap();
            }
            eng.on(&lane2).set_tokens(pos, &[cur_tok]);
            let cb = eng.gpu.cmd();
            eng.encode_decode(&cb, &[Span { lane: &lane2, p0: pos, t: 1 }], true, false);
            cb.commit();
            cb.waitUntilCompleted();
            {
                let mut pools = eng.block_pool().borrow_mut();
                let mut tbl = lane2.block_table().borrow_mut();
                cache.finish_decode_span(&mut pools, &mut tbl, &mut st2, pos);
            }
            let lg = eng.span_logits(0);
            h_spill = fnv1a_logits(h_spill, &lg);
            cur_tok = crate::sampler::checked_argmax(&lg).unwrap() as u32;
            gen_ids.push(cur_tok);
        }
        {
            let mut pools = eng.block_pool().borrow_mut();
            let mut tbl = lane2.block_table().borrow_mut();
            cache.release_lane(&mut pools, &mut tbl, &mut st2);
            cache.shutdown(&mut pools);
        }
        let _ = std::fs::remove_dir_all(&spill_dir);
        let out_spill: String = gen_ids.iter().flat_map(|&id| tk.decode_bytes(id)).map(char::from).collect();
        eprintln!("[kv4_sparse_m5] SpillStore SSD restore => {out_spill:?} (hash={h_spill:#018x})");
        assert!(out_spill.contains(needle_value), "SSD-restored KV4 --sparse-topk 4 must recover {needle_value:?}");
        assert_eq!(h_spill, hash_1k, "SSD-restored KV4 --sparse-topk 4 must match pre-spill FP32 logits bit-for-bit");
    }

    // 5. Unaligned `p_len = 16` page extraction parity (`extract_full_page_from_blocked_into` == `extract_full_page_into`)!
    {
        let p_len = 16usize;
        let file_len = 140usize;
        let total = p_len + file_len;
        let seq = &prompt_toks[..total];
        let l2 = Lane::new(&eng);
        let r2 = eng.on(&l2);
        r2.reserve(total + 8, false);
        r2.set_tokens(0, seq);
        let cb2 = eng.gpu.cmd();
        eng.encode_spans(&cb2, &[Span { lane: &l2, p0: 0, t: total }], false, false);
        cb2.commit();
        cb2.waitUntilCompleted();

        let l3 = Lane::new_blocked(&eng, 512);
        eng.on(&l3).set_tokens(0, seq);
        {
            let mut pools = eng.block_pool().borrow_mut();
            let mut tbl = l3.block_table().borrow_mut();
            for b in 0..=total / KV_BLOCK {
                let bi = crate::blocks::BlockIndex::new(b as u32);
                for kind in [crate::blocks::BlockKind::Full, crate::blocks::BlockKind::Window] {
                    let pool = pools.of_mut(kind);
                    let slot = pool.lowest_free().unwrap_or_else(|| pool.grow().unwrap());
                    let _ = pool.take_unzeroed(slot).unwrap();
                    let g = pool.record(slot).unwrap().generation();
                    tbl.fill(pool, bi, slot, g).unwrap();
                }
            }
        }
        let cb3 = eng.gpu.cmd();
        eng.encode_spans(&cb3, &[Span { lane: &l3, p0: 0, t: total }], false, false);
        cb3.commit();
        cb3.waitUntilCompleted();
        let full_stride = crate::blocks::KvMode::Kv4.stride_bytes(crate::blocks::BlockKind::Full) as usize;
        for p in 0..file_len.div_ceil(KV_BLOCK) {
            let valid = (file_len - p * KV_BLOCK).min(KV_BLOCK);
            let mut page_l2 = vec![0u8; full_stride];
            let mut page_l3 = vec![0u8; full_stride];
            r2.extract_full_page_into(p_len + p * KV_BLOCK, valid, &mut page_l2);
            eng.on(&l3).extract_full_page_from_blocked_into(p_len + p * KV_BLOCK, valid, &mut page_l3);
            assert_eq!(page_l3, page_l2, "blocked vs contiguous .ikv page mismatch at page {p} (valid={valid})");
        }
        l3.block_table().borrow_mut().clear_entries(&mut eng.block_pool().borrow_mut()).unwrap();
    }
}

#[test]
fn ultra_long_context_512k_1m_2m_plans_kernel_routing_and_budget_invariants() {
    use crate::blocks::{BlockKind, KvMode, BLOCK, FULL_SKETCH_BYTES, SPARSE_4K_MAX_BLKS, SPARSE_MAX_BLKS};

    assert_eq!(MAX_CONTIGUOUS_CONTEXT, 262_080);
    assert_eq!(SPARSE_4K_MAX_BLKS, 4096);
    assert_eq!(SPARSE_MAX_BLKS, 32_768);

    // Scorer kernel routing keeps <=1,024 and <=4,096 100% untouched and routes 4,097..=32,768 to wide tournament.
    assert_eq!(select_sparse_scorer_kernel_name(1, false, false), "k_score_full_sketch_dec_1k");
    assert_eq!(select_sparse_scorer_kernel_name(1024, false, false), "k_score_full_sketch_dec_1k");
    assert_eq!(select_sparse_scorer_kernel_name(1024, true, false), "k_score_full_sketch_dec");
    assert_eq!(select_sparse_scorer_kernel_name(1025, false, false), "k_score_full_sketch_dec");
    assert_eq!(select_sparse_scorer_kernel_name(4096, false, false), "k_score_full_sketch_dec");
    assert_eq!(select_sparse_scorer_kernel_name(4096, false, true), "k_score_full_sketch_dec_wide");
    for wide_blks in [4097, 8192, 16_384, 32_768] {
        assert_eq!(select_sparse_scorer_kernel_name(wide_blks, false, false), "k_score_full_sketch_dec_wide");
    }

    // Verify sparse decode plans, split scratch slots, decode batch u32 bounds, and KV4 pool budgets across 512K / 1M / 2M!
    let arena_512k_1m_2m = [
        (524_288usize, 8192usize),
        (1_048_576usize, 16_384usize),
        (2_097_152usize, 32_768usize),
    ];
    for (ctx, want_blks) in arena_512k_1m_2m {
        assert_eq!(ctx / BLOCK, want_blks);
        let slots = split_scratch_slots(ctx);
        assert_eq!(slots, want_blks / 4 + 1);
        let plan = sparse_full_decode_plan(ctx - 1, ctx, Some(128), 16);
        assert!(!plan.passthrough);
        assert_eq!(plan.total_blocks, want_blks);
        assert_eq!(plan.anchor_blocks, 16);
        assert_eq!(plan.recent_start_blk, want_blks - SPARSE_RECENT_BLOCKS);
        assert_eq!(plan.n_far_blocks, want_blks - 16 - SPARSE_RECENT_BLOCKS);
        assert_eq!(plan.top_k, 128);
        assert_eq!(plan.total_sel_blocks, 16 + 128 + SPARSE_RECENT_BLOCKS);
        assert!(plan.nsplit <= slots);

        // Verify `ensure_dbatch` float-offset arithmetic stays well below `u32::MAX` across 1..=64 lanes at `2M`!
        let est_ar_total = 600_000usize + 24 * slots * 130;
        let extra = decode_batch_extra_floats(64, ctx);
        let total_floats = est_ar_total + 64 * est_ar_total + extra;
        assert!(u32::try_from(total_floats).is_ok(), "total_floats {total_floats} overflowed u32 at ctx={ctx}");
        let non_kv = Engine::serve_non_kv_bytes_for(4, ctx, est_ar_total, 200_704, true);
        assert!(non_kv > 0 && non_kv < (8u64 << 30), "unexpected serve_non_kv_bytes {non_kv} at ctx={ctx}");

        // Verify KV4 + sparse sketch pool floor fits comfortably on a 96 GiB / 128 GiB M-series Mac even at 2M!
        let kv4_full_slot = KvMode::Kv4.stride_bytes(BlockKind::Full) + FULL_SKETCH_BYTES as u64;
        assert_eq!(kv4_full_slot, 540_672 + 17_408);
        let (nw, nf) = Engine::checked_serve_block_pool_counts_for(
            48u64 << 30,
            KvMode::Kv4.kvb_tag(),
            2048,
            ctx,
            2,
            64u64 << 30,
            15,
            true,
        )
        .unwrap_or_else(|e| panic!("KV4+sparse pool sizing failed at ctx={ctx}: {e}"));
        assert!(nf >= want_blks && nw >= 32);
    }
}

/// specs/ChunkedCommit.tla OkImpliesAllDone: a chunked decode step is good only if every chunk completed. The
/// caller's buffer still completes after an earlier chunk faults, so judging by it alone (Bug = "lastonly") is the bug.
#[test]
fn chunk_statuses_fail_the_step_on_any_chunk_that_did_not_complete() {
    use objc2_metal::MTLCommandBufferStatus as S;
    let run = |v: Vec<(S, Option<String>)>| chunk_statuses(v.into_iter());
    assert_eq!(run(vec![]), Ok(()));
    assert_eq!(run(vec![(S::Completed, None); 3]), Ok(()));
    let err = run(vec![(S::Completed, None), (S::Error, Some("page fault".into())), (S::Completed, None)]).unwrap_err();
    assert!(err.contains("chunk 2 of 3") && err.contains("page fault"), "{err}");
    for s in [S::NotEnqueued, S::Enqueued, S::Committed, S::Scheduled, S::Error] {
        assert!(run(vec![(S::Completed, None), (s, None)]).is_err(), "{s:?} must fail the step");
    }
}

/// `kbench_dec` refuses token counts past one decode tile (129 would leave rows unwritten but hashed).
#[test]
fn kbench_dec_refuses_more_than_one_tile() {
    assert!(kbench_dec_tokens(0).is_err());
    assert!(kbench_dec_tokens(1).is_ok());
    assert!(kbench_dec_tokens(128).is_ok());
    assert_eq!(kbench_dec_tokens(129), Err("kbench_dec: 129 tokens, the decode tiles take 1..=128".into()));
}

#[test]
fn att_tg_rows_matches_the_kernel() {
    assert!(include_str!("../kernels.metal").contains(&format!("#define ATT_TG_ROWS {ATT_TG_ROWS}\n")));
    assert!(include_str!("../prefill.metal").contains(&format!("#define TC_ATT_ROWS {TC_ATT_TG_ROWS}u\n")));
}

#[test]
fn arith_knobs_crosspath_gate_covers_fp16_kv4_and_sparse_ceiling() {
    // Base FP16 and KV4 crosspath configs match unconditionally.
    assert!(ArithKnobs::CROSSPATH.base_matches_crosspath());
    assert!(ArithKnobs::CROSSPATH.matches_crosspath());
    assert_eq!(ArithKnobs::CROSSPATH.decode_exact_ceiling(), None);
    assert!(ArithKnobs::CROSSPATH.matches_crosspath_at(0));
    assert!(ArithKnobs::CROSSPATH.matches_crosspath_at(262_143));

    assert!(ArithKnobs::CROSSPATH_KV4.base_matches_crosspath());
    assert!(ArithKnobs::CROSSPATH_KV4.matches_crosspath());
    assert_eq!(ArithKnobs::CROSSPATH_KV4.decode_exact_ceiling(), None);
    assert!(ArithKnobs::CROSSPATH_KV4.matches_crosspath_at(262_143));

    // v2.0.0 default serve config: KV4 + sparse-topk 128 + anchors 16 + min-ctx 65536.
    // Exact below 65,536 (dense passthrough), off at 65,536+ (k_attn_sparse_dec active).
    let v2_default = ArithKnobs {
        sparse_topk: Some(128),
        sparse_anchors: 16,
        sparse_min_ctx: SPARSE_DEFAULT_MIN_CTX,
        ..ArithKnobs::CROSSPATH_KV4
    };
    assert!(v2_default.base_matches_crosspath());
    assert!(!v2_default.matches_crosspath());
    assert_eq!(v2_default.decode_exact_ceiling(), Some(65_536));
    assert!(v2_default.matches_crosspath_at(0));
    assert!(v2_default.matches_crosspath_at(65_535));
    assert!(!v2_default.matches_crosspath_at(65_536));
    assert!(!v2_default.matches_crosspath_at(131_072));

    // Immediate sparse (--sparse-min-ctx 0): ceiling equals (anchors + SPARSE_RECENT_BLOCKS + topk) * 64.
    let sparse_imm = ArithKnobs {
        sparse_topk: Some(2),
        sparse_anchors: 2,
        sparse_min_ctx: 0,
        ..ArithKnobs::CROSSPATH_KV4
    };
    let imm_ceil = (2 + SPARSE_RECENT_BLOCKS + 2) * crate::blocks::BLOCK;
    assert_eq!(imm_ceil, 1_280);
    assert_eq!(sparse_imm.decode_exact_ceiling(), Some(imm_ceil));
    assert!(sparse_imm.matches_crosspath_at(imm_ceil - 1));
    assert!(!sparse_imm.matches_crosspath_at(imm_ceil));

    // Every uncovered knob turns the gate off completely (ceiling == Some(0)).
    let rejects: [(&str, ArithKnobs); 16] = [
        ("no_mpp", ArithKnobs { use_mpp: false, ..ArithKnobs::CROSSPATH }),
        ("no_tensor", ArithKnobs { tensor: false, ..ArithKnobs::CROSSPATH }),
        ("no_hgemm", ArithKnobs { hgemm: false, ..ArithKnobs::CROSSPATH }),
        ("no_sep_comb", ArithKnobs { sep_comb: false, ..ArithKnobs::CROSSPATH }),
        ("sep_topk", ArithKnobs { sep_topk: true, ..ArithKnobs::CROSSPATH }),
        ("no_tail", ArithKnobs { tail: false, ..ArithKnobs::CROSSPATH }),
        ("kv8", ArithKnobs { kv8: true, ..ArithKnobs::CROSSPATH }),
        ("kv4_and_kv8", ArithKnobs { kv4: true, kv8: true, ..ArithKnobs::CROSSPATH }),
        ("pruned", ArithKnobs { pruned: true, ..ArithKnobs::CROSSPATH_KV4 }),
        ("no_grp_dec", ArithKnobs { no_grp_dec: true, ..ArithKnobs::CROSSPATH_KV4 }),
        ("no_grp_moe", ArithKnobs { no_grp_moe: true, ..ArithKnobs::CROSSPATH_KV4 }),
        ("env_override", ArithKnobs { env_override: true, ..ArithKnobs::CROSSPATH_KV4 }),
        ("split_attn", ArithKnobs { split_attn: true, ..ArithKnobs::CROSSPATH }),
        ("split_attn kv4", ArithKnobs { split_attn: true, ..ArithKnobs::CROSSPATH_KV4 }),
        // tensor-core decode (the default since #268 went on): no whole-step crosspath gate covers it
        ("tc_dec", ArithKnobs { tc_dec: true, ..ArithKnobs::CROSSPATH }),
        ("tc_dec kv4", ArithKnobs { tc_dec: true, ..ArithKnobs::CROSSPATH_KV4 }),
    ];
    for (name, knobs) in rejects {
        assert!(!knobs.base_matches_crosspath(), "{name} must not match crosspath");
        assert_eq!(knobs.decode_exact_ceiling(), Some(0), "{name} ceiling must be 0");
        assert!(!knobs.matches_crosspath_at(0), "{name} must reject pos 0");
        assert!(!knobs.matches_crosspath(), "{name} must not match unconditionally");
    }

    // ARITH_ENV catches every step/load dev override including INK_NO_KV4_DC.
    assert!(!arith_env_override(|_| None));
    for var in ARITH_ENV {
        let v = if var == "INK_SPLITS" { "0,64" } else { "1" };
        assert!(arith_env_override(|name| (name == var).then(|| v.to_string())), "{var} must trigger arith_env_override");
        if var != "INK_SPLITS" {
            assert!(!arith_env_override(|name| (name == var).then(|| "0".to_string())), "{var}=0 is the default kernels");
        }
    }
    assert!(ARITH_ENV.contains(&"INK_NO_KV4_DC"));

    // prefill and decode attention share the tensor-core family by default; INK_TC_ATTN_DEC=0 splits them
    // (the same for every cache format: FP16, KV4, and KV8 all have tensor-core decode kernels)
    let only = |n: &'static str, v: &'static str| move |name: &str| (name == n).then(|| v.to_string());
    assert!(!split_attn(true, false, false, |_| None));
    assert!(tc_dec_attn(true, false, false, |_| None));
    assert!(split_attn(true, false, false, only("INK_TC_ATTN_DEC", "0")));
    assert!(!tc_dec_attn(true, false, false, only("INK_TC_ATTN_DEC", "0")));
    assert!(!split_attn(true, false, false, only("INK_TC_ATTN_DEC", "1")), "INK_TC_ATTN_DEC=1 keeps it on");
    // INK_NO_TC_ATTN=0 is not an opt-out (it used to be: the switch was read by presence)
    assert!(!split_attn(true, false, false, only("INK_NO_TC_ATTN", "0")) && tc_dec_attn(true, false, false, only("INK_NO_TC_ATTN", "0")));
    assert!(!split_attn(true, false, false, only("INK_NO_TC_ATTN", "1")));
    assert!(!tc_dec_attn(true, false, false, only("INK_NO_TC_ATTN", "1")));
    assert!(!split_attn(true, true, false, |_| None));
    assert!(!tc_dec_attn(true, true, false, |_| None));
    assert!(!split_attn(false, false, false, |_| None));
    assert!(!tc_dec_attn(false, false, false, |_| None));
    // KV4: off by default (M5 defaultgate), =1 forces it on, =0 off
    assert!(split_attn(true, false, true, |_| None) && !tc_dec_attn(true, false, true, |_| None));
    assert!(tc_dec_attn(true, false, true, only("INK_TC_ATTN_DEC", "1")));
    assert!(!tc_dec_attn(true, false, true, only("INK_TC_ATTN_DEC", "0")));
    assert!(prefill_tc_attn(true, false, false));
    assert!(
        !prefill_tc_attn(true, false, true)
            && !prefill_tc_attn(true, true, false)
            && !prefill_tc_attn(false, false, false)
    );
    assert_eq!(prefill_attn_grid(true, true, EXT, 0, 16), (TC_ATT_TG_ROWS, 16));
    assert_eq!(prefill_attn_grid(true, true, EXT + 1, 0, 17), (TC_ATT_TG_ROWS, 18));
    assert_eq!(prefill_attn_grid(true, false, 8192, 0, 32), (TC_ATT_TG_ROWS, 32));
    assert_eq!(prefill_attn_grid(true, false, 8192, 2048, 32), (1, 32));
    assert_eq!(prefill_attn_grid(false, true, EXT + 1, 0, 17), (1, 17));
    assert_eq!(prefill_attn_grid(false, false, 8192, 0, 32), (ATT_TG_ROWS, 32));
    assert_eq!(prefill_attn_grid(false, false, 8192, 2048, 32), (1, 32));
}

#[test]
fn arith_knobs_sparse_ceiling_matches_sparse_decode_plan_passthrough_exactly() {
    for kv4 in [false, true] {
        for topk in [2usize, 8, 128] {
            for anchors in [0usize, 4, 16] {
                for min_ctx in [0usize, 512, 4_096, 65_536] {
                    let knobs = ArithKnobs {
                        kv4,
                        sparse_topk: Some(topk),
                        sparse_anchors: anchors,
                        sparse_min_ctx: min_ctx,
                        ..ArithKnobs::CROSSPATH
                    };
                    let ceiling = knobs.decode_exact_ceiling().expect("sparse_topk sets finite ceiling");
                    let probe_positions = [
                        0,
                        1,
                        63,
                        64,
                        511,
                        512,
                        ceiling.saturating_sub(64),
                        ceiling.saturating_sub(1),
                        ceiling,
                        ceiling + 1,
                        ceiling + 64,
                    ];
                    for pos in probe_positions {
                        let plan = sparse_full_decode_plan_with_min_ctx(
                            pos,
                            262_144,
                            Some(topk),
                            anchors,
                            min_ctx,
                        );
                        assert_eq!(
                            knobs.matches_crosspath_at(pos),
                            plan.passthrough,
                            "ceiling mismatch for kv4={kv4} topk={topk} anchors={anchors} min_ctx={min_ctx} pos={pos} (ceiling={ceiling})"
                        );
                    }
                }
            }
        }
    }
}

/// `k_gemm_dec` / `k_moe_gemm_dec` (the Metal 3 small-batch forms) against `k_gemm` / `k_moe_gemm`, bit for bit:
/// every weight type, 1..=8 tokens, row counts off the 16-row tile, split inputs, two segments, and expert tiles
/// with and without the gate/up activation.
#[test]
fn small_batch_metal3_gemms_match_k_gemm_and_k_moe_gemm_bit_for_bit() {
    use objc2_metal::{MTLBuffer, MTLCommandBuffer};
    let src = format!("#define NO_MPP 1\n{}\n{}", include_str!("../kernels.metal"), include_str!("../prefill.metal"));
    let gpu = Gpu::new_with_lang(&src, &["k_gemm", "k_gemm_dec", "k_moe_gemm", "k_moe_gemm_dec"], false);
    let mut seed = 0x9e3779b97f4a7c15u64;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    // finite small scales; quant bytes anything
    let mut weights = |wtype: u32, rows: usize, k: usize| -> (Vec<u8>, usize) {
        let (blk, bytes) = match wtype {
            T_Q8_0 => (32, 34),
            T_Q5_0 => (32, 22),
            T_Q4_K => (256, 144),
            T_Q6_K => (256, 210),
            _ => (1, 2),
        };
        let row_bytes = k / blk * bytes;
        let mut w: Vec<u8> = (0..rows * row_bytes).map(|_| rnd() as u8).collect();
        let scale = |r: u64| (0x2000u16 | (r as u16 & 0x3ff)).to_le_bytes();
        for b in w.chunks_mut(bytes) {
            match wtype {
                T_Q8_0 | T_Q5_0 => b[0..2].copy_from_slice(&scale(rnd())),
                T_Q4_K => {
                    b[0..2].copy_from_slice(&scale(rnd()));
                    b[2..4].copy_from_slice(&scale(rnd()));
                }
                T_Q6_K => {
                    b[208..210].copy_from_slice(&scale(rnd()));
                    for s in &mut b[192..208] {
                        *s = ((rnd() % 9) as i8 - 4) as u8;
                    }
                }
                _ => b.copy_from_slice(&((rnd() as u16 & 0x807f) | 0x3c00).to_le_bytes()),
            }
        }
        (w, row_bytes)
    };
    let run = |pso: &str, w: &Buf, arena: &[f32], args: &[u8], grid: (usize, usize, usize), tg: usize| -> Vec<f32> {
        let abuf = gpu.buffer_with(unsafe { std::slice::from_raw_parts(arena.as_ptr() as *const u8, arena.len() * 4) });
        let cb = gpu.cmd();
        let e = Enc::new(&cb);
        e.pso(&gpu.pso(pso));
        e.buf(w, 0, 0);
        e.buf(w, 0, 1);
        e.buf(&abuf, 0, 2);
        e.bytes_slice(args, 5);
        e.dispatch(grid, tg);
        e.end();
        cb.commit();
        cb.waitUntilCompleted();
        unsafe { std::slice::from_raw_parts(abuf.contents().as_ptr() as *const f32, arena.len()) }.to_vec()
    };
    let as_bytes = |v: &[u8]| v.to_vec();
    let mut checked = 0usize;
    for wtype in [T_Q4_K, T_Q6_K, T_Q8_0, T_Q5_0, T_BF16] {
        for (rows, k, split) in [(64usize, 512usize, false), (40, 768, false), (72, 512, true)] {
            let (w0, rb) = weights(wtype, rows, k);
            let (w1, _) = weights(wtype, 24, k);
            let mut wb = w0.clone();
            wb.extend_from_slice(&w1);
            let wbuf = gpu.buffer_with(&wb);
            for t in 1..=8usize {
                let kx = if split { k / 2 } else { k };
                let (in_off, in2) = (0usize, 8 * k);
                let out_off = 16 * k;
                let mut arena: Vec<f32> =
                    (0..out_off + 8 * (rows + 24)).map(|i| ((i as f32) * 0.371).sin() * 1.5).collect();
                for v in &mut arena[out_off..] {
                    *v = f32::from_bits(0x7fc0_dead);
                }
                let seg = |w_lo: usize, nrows: usize, out: usize, tile_start: u32| GSeg {
                    w_lo: w_lo as u32,
                    w_hi: 0,
                    row_bytes: rb as u32,
                    wtype,
                    nrows: nrows as u32,
                    k: k as u32,
                    tile_start,
                    in_off: in_off as u32,
                    out_off: out as u32,
                    ldo: (rows + 24) as u32,
                    wsrc: 0,
                    in2: if split { in2 as u32 } else { 0 },
                };
                let _ = kx;
                let mut outs = Vec::new();
                for (pso, per, tg) in [("k_gemm", 64usize, 128usize), ("k_gemm_dec", GM_DEC_ROWS as usize, 128)] {
                    let mut a = GemmArgs { nseg: 2, t: t as u32, pad: [0; 2], seg: [GSeg::default(); 10] };
                    let n0 = rows.div_ceil(per) as u32;
                    a.seg[0] = seg(0, rows, out_off, 0);
                    a.seg[1] = seg(w0.len(), 24, out_off + rows, n0);
                    let n = n0 + 24usize.div_ceil(per) as u32;
                    let args = as_bytes(unsafe {
                        std::slice::from_raw_parts(&a as *const GemmArgs as *const u8, std::mem::size_of::<GemmArgs>())
                    });
                    let grid = if per == 64 { (n as usize, t.div_ceil(32), 1) } else { (n as usize, 1, 1) };
                    outs.push(run(pso, &wbuf, &arena, &args, grid, tg));
                }
                let a = &outs[0][out_off..];
                for (v, b) in outs[1..].iter().enumerate() {
                    for (i, (x, y)) in a.iter().zip(&b[out_off..]).enumerate() {
                        assert_eq!(
                            x.to_bits(),
                            y.to_bits(),
                            "wtype {wtype} rows {rows} k {k} split {split} t {t}: form {v} differs at {i} ({x} vs {y})"
                        );
                    }
                }
                assert!(a.iter().take(t * (rows + 24)).all(|v| v.to_bits() != 0x7fc0_dead), "every token row written");
                checked += t * (rows + 24);
            }
        }
    }
    // experts: tiles (expert, first assignment, count) over a gathered input, with and without the activation
    for wtype in [T_Q4_K, T_Q6_K, T_Q8_0] {
        for situ in [1u32, 0] {
            let k = 256usize;
            let rows = if situ == 1 { 2 * FF } else { 128 };
            let nexp = 3usize;
            let (w, rb) = weights(wtype, nexp * rows, k);
            let wbuf = gpu.buffer_with(&w);
            for t in [1usize, 3, 8] {
                // assignments sorted by expert: expert e holds counts[e] of them
                let counts = [t, t.div_ceil(2), 1];
                let nassign: usize = counts.iter().sum();
                let (x_off, perm_off, tiles_off, ntiles_off) = (0usize, 8 * k, 8 * k + 32, 8 * k + 64);
                let out_off = 8 * k + 128;
                let ldo = if situ == 1 { FF } else { rows };
                let mut arena: Vec<f32> = (0..out_off + nassign * ldo).map(|i| ((i as f32) * 0.213).cos()).collect();
                let perm: Vec<u32> = (0..nassign).map(|i| (i * 5 % 8) as u32).collect();
                for (i, p) in perm.iter().enumerate() {
                    arena[perm_off + i] = f32::from_bits(*p);
                }
                let mut as0 = 0usize;
                for (e, &c) in counts.iter().enumerate() {
                    for (j, v) in [e as u32, as0 as u32, c as u32, 0].into_iter().enumerate() {
                        arena[tiles_off + 4 * e + j] = f32::from_bits(v);
                    }
                    as0 += c;
                }
                arena[ntiles_off] = f32::from_bits(nexp as u32);
                for v in &mut arena[out_off..] {
                    *v = f32::from_bits(0x7fc0_dead);
                }
                let a = MoeGemmArgs {
                    w_lo: 0,
                    w_hi: 0,
                    expert_bytes: (rows * rb) as u32,
                    row_bytes: rb as u32,
                    wtype,
                    nrows: rows as u32,
                    k: k as u32,
                    x_off: x_off as u32,
                    gather: 1,
                    perm_off: perm_off as u32,
                    tiles_off: tiles_off as u32,
                    ntiles_off: ntiles_off as u32,
                    out_off: out_off as u32,
                    ldo: ldo as u32,
                    situ,
                    pad: 0,
                    beta: 8.0,
                    lbeta: 4.0,
                    gs_lo: 0,
                    gs_hi: 0,
                };
                let args = as_bytes(unsafe {
                    std::slice::from_raw_parts(&a as *const MoeGemmArgs as *const u8, std::mem::size_of::<MoeGemmArgs>())
                });
                // grid rows past the tile count must return without writing
                let big = run("k_moe_gemm", &wbuf, &arena, &args, (rows / 64, nexp + 2, 1), 128);
                let small = run("k_moe_gemm_dec", &wbuf, &arena, &args, (rows / GM_DEC_ROWS as usize, nexp + 2, 1), 128);
                for (i, (x, y)) in big[out_off..].iter().zip(&small[out_off..]).enumerate() {
                    assert_eq!(x.to_bits(), y.to_bits(), "wtype {wtype} situ {situ} t {t}: k_moe_gemm_dec differs at {i}");
                }
                let bad = small[out_off..].iter().position(|v| v.to_bits() == 0x7fc0_dead);
                assert!(bad.is_none(), "wtype {wtype} situ {situ} t {t}: assignment output {bad:?} not written ({:?})", bad.map(|i| small[out_off + i]));
                checked += nassign * ldo;
            }
        }
    }
    assert!(checked > 100_000);
}

#[test]
fn load_context_boundary_between_contiguous_and_pooled_lanes() {
    use crate::blocks::FULL_PASSES;

    // 262,080 is the last context a contiguous lane addresses, and a pooled load accepts it too.
    assert_eq!(MAX_CONTIGUOUS_CONTEXT, 262_080);
    assert_eq!(MAX_POOLED_CONTEXT, 2_097_152);
    for store in [LaneStore::Contiguous, LaneStore::Pooled] {
        for ctx in [64, 4096, 131_072, 262_080] {
            assert!(check_context_fits(ctx, FULL_PASSES, store).is_ok(), "{ctx} {store:?}");
            assert!(model::check_load_context(ctx, store).is_ok(), "{ctx} {store:?}");
        }
    }
    // Every aligned context above it is accepted for pooled lanes and refused for contiguous lanes.
    for ctx in [262_144, 524_288, 1_048_576, 2_097_152] {
        assert!(check_context_fits(ctx, FULL_PASSES, LaneStore::Pooled).is_ok(), "pooled {ctx}");
        assert!(model::check_load_context(ctx, LaneStore::Pooled).is_ok(), "pooled load {ctx}");
        let err = check_context_fits(ctx, FULL_PASSES, LaneStore::Contiguous).unwrap_err();
        assert!(err.contains("262080") && err.contains(&ctx.to_string()), "contiguous {ctx}: {err}");
        let err = model::check_load_context(ctx, LaneStore::Contiguous).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput, "contiguous load {ctx}: {err}");
        assert!(err.to_string().contains("262080"), "contiguous load {ctx}: {err}");
    }
    // The contiguous bound is the 32-bit element offset itself: the last index must stay below u32::MAX.
    let elems = |ctx: usize| FULL_PASSES * 2 * NKV * ctx * HD;
    assert!(elems(262_080) < u32::MAX as usize && elems(262_144) >= u32::MAX as usize);
    assert!(check_context_fits(262_143, FULL_PASSES, LaneStore::Contiguous).is_ok());
    // A pooled lane stops at its block table.
    for ctx in [2_097_216, 4_194_304, usize::MAX / 64 * 64] {
        let err = check_context_fits(ctx, FULL_PASSES, LaneStore::Pooled).unwrap_err();
        assert!(err.contains("2097152"), "pooled {ctx}: {err}");
        assert!(model::check_load_context(ctx, LaneStore::Pooled).is_err(), "pooled load {ctx}");
        assert!(check_context_fits(ctx, FULL_PASSES, LaneStore::Contiguous).is_err(), "contiguous {ctx}");
    }
    for store in [LaneStore::Contiguous, LaneStore::Pooled] {
        for ctx in [0, 1, 63, 262_081, 524_289] {
            assert!(model::check_load_context(ctx, store).is_err(), "{ctx} {store:?}");
        }
    }
}

#[test]
fn prepare_model_checks_the_context_before_it_opens_the_model() {
    // No file exists at this path, so an error other than the context refusal means the context was accepted.
    let missing = "inky-test-no-such-model.gguf";
    for ctx in [262_144, 524_288, 1_048_576, 2_097_152] {
        let err = Engine::prepare_model(missing, ctx, LaneStore::Contiguous).err().expect("contiguous refusal");
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput, "{ctx}: {err}");
        assert!(err.to_string().contains("contiguous K/V lanes"), "{ctx}: {err}");
        let err = Engine::prepare_model(missing, ctx, LaneStore::Pooled).err().expect("missing model file");
        assert_eq!(err.kind(), io::ErrorKind::NotFound, "{ctx}: {err}");
    }
    for store in [LaneStore::Contiguous, LaneStore::Pooled] {
        let err = Engine::prepare_model(missing, 262_080, store).err().expect("missing model file");
        assert_eq!(err.kind(), io::ErrorKind::NotFound, "{store:?}: {err}");
    }
    let err = Engine::prepare_model(missing, 2_097_216, LaneStore::Pooled).err().expect("pooled refusal");
    assert_eq!(err.kind(), io::ErrorKind::InvalidInput, "{err}");
}

#[test]
fn activation_arena_fits_u32_offsets_at_the_pooled_context_limit() {
    // The split partials (`ar.part`) are the one arena region sized by the context. `Arena::new` sums float
    // offsets in u32, and `ensure_dbatch` places one arena per decode lane after the largest prefill arena.
    let slots = split_scratch_slots(MAX_POOLED_CONTEXT);
    assert_eq!(slots, MAX_POOLED_CONTEXT / 256 + 1);
    let part = |slots: usize| (NH * slots * (HD + 2)).div_ceil(64) * 64;
    let small = Arena::new(MAX_SPLIT, N_VOCAB_PAD);
    let ar = Arena::new(slots, N_VOCAB_PAD);
    assert_eq!((ar.logits - ar.part) as usize, part(slots));
    assert_eq!(ar.total as usize, small.total as usize - part(MAX_SPLIT) + part(slots));
    assert_eq!(ar.total, 25_872_000);

    let chunk = model::configured_prefill_chunk(Err(std::env::VarError::NotPresent), MAX_POOLED_CONTEXT).unwrap();
    assert_eq!(chunk, 4096);
    let extra = decode_batch_extra_floats(MAX_SPANS, MAX_POOLED_CONTEXT);
    for kvb in [crate::blocks::KVB_FP16, crate::blocks::KVB_KV8, crate::blocks::KVB_KV4] {
        for lean in [true, false] {
            let ba = BArena::new(ar.total, chunk, lean, kvb as usize, N_VOCAB_PAD, MAX_POOLED_CONTEXT);
            assert!(ba.end > ar.total);
            let floats = u64::from(ba.end) + MAX_SPANS as u64 * u64::from(ar.total) + extra as u64;
            assert!(
                floats <= u64::from(u32::MAX),
                "kvb {kvb} lean {lean}: {MAX_SPANS} decode lanes after a {chunk}-token prefill arena need {floats} floats"
            );
        }
    }
    // A lane's GPU block tables and token buffer at the limit: 32,768 entries per kind, 8 MiB of tokens.
    let slab = BlockedSlab::new(MAX_POOLED_CONTEXT.div_ceil(crate::blocks::BLOCK));
    assert_eq!(slab.bt_stride_u64, crate::blocks::SPARSE_MAX_BLKS);
    assert_eq!(slab.bt_u64_base(MAX_SPANS - 1, true), (2 * MAX_SPANS - 1) * crate::blocks::SPARSE_MAX_BLKS);
    assert!(u32::try_from(MAX_POOLED_CONTEXT.div_ceil(crate::blocks::BLOCK)).is_ok());
    assert_eq!((MAX_POOLED_CONTEXT + 8) * 4, 8_388_640);
}

/// Verifies 0-ULP bit-identity on M5 across the production tensor-core kernels
/// (`k_attn_tc_fixed_blk`, `k_attn_tc_fixed_b`, and `k_attn_tc_grp_dec` with grouped + solo splits)
/// on both Full (`pos0=250, nrows=17`) and SWA (`pos0=2040, nrows=17, window=1024`) in FP16, KV4, and KV8.
/// Run on M5 Max with:
///   cargo test --release --locked --bin inky tc_attn_cross_kernel_0ulp_m5 -- --ignored --nocapture
#[test]
#[ignore = "requires Metal 4 M5 tensor cores"]
fn tc_attn_cross_kernel_0ulp_m5() {
    let base_src = format!("{}\n{}", include_str!("../kernels.metal"), include_str!("../prefill.metal"));
    let kv4_src = format!("#define KV4 1\n#define KV4_DC_OFF 256u\n{base_src}");
    let kv8_src = format!("#define KV8 1\n{base_src}");
    let f32_to_f16 = |x: f32| -> u16 { crate::blocks::f32_to_f16_bits(x) };

    for (mode_name, is_kv4, is_kv8, src) in [
        ("fp16", false, false, base_src.as_str()),
        ("kv4", true, false, kv4_src.as_str()),
        ("kv8", false, true, kv8_src.as_str()),
    ] {
        let gpu = Gpu::new(src, &["k_attn_tc_fixed_blk", "k_attn_tc_fixed_b", "k_attn_tc_dec_solo", "k_attn_tc_grp_dec"]);
        for (case_name, swa, pos0, kps) in [("full", false, 250usize, 256usize), ("swa", true, 2040usize, 64usize)] {
            let nrows = 17usize;
            let total_keys = pos0 + nrows;
            let n_blks = total_keys.div_ceil(64);
            let cap = n_blks * 64;
            let nsplit = fixed_attn_nsplit(swa, total_keys);
            let nsplit_grid = if swa && total_keys > EXT { nsplit + 1 } else { nsplit };
            let row_bytes = if is_kv4 {
                66usize
            } else if is_kv8 {
                HD
            } else {
                HD * 2
            };
            let pass_blk_bytes = 2 * NKV * 64 * row_bytes;

            let kv_blk_buf = gpu.buffer(n_blks * pass_blk_bytes);
            let kv_l2_buf = gpu.buffer(2 * NKV * cap * row_bytes);
            let bt_buf = gpu.buffer(n_blks * 8);
            let pb_buf = gpu.buffer(4096 + EXT * NREL * 4);

            let q_words = (nrows * NH * HD).div_ceil(2);
            let r_words = nrows * NH * NREL;
            let sink_words = nrows * NH;
            let part_words = nrows * NH * nsplit * (HD + 2);
            let desc_words = (nrows * std::mem::size_of::<DecodeSpanDesc>()).div_ceil(4);
            let max_grps = nrows * (nsplit + 2);
            let grp_words = (max_grps * std::mem::size_of::<DecAttnGroup>()).div_ceil(4);
            let total_act_words = q_words + r_words + sink_words + 3 * part_words + desc_words + grp_words + 64;
            let act_buf = gpu.buffer(total_act_words * 4);

            let mut rng = 0x1234_5678_9ABC_DEF0u64
                ^ (if is_kv4 { 0x55 } else { 0 })
                ^ (if is_kv8 { 0x33_0000 } else { 0 })
                ^ (if swa { 0xAA00 } else { 0 });
            let mut next_f32 = || -> f32 {
                rng = rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = rng;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^= z >> 31;
                ((z >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
            };

            unsafe {
                let bt = std::slice::from_raw_parts_mut(bt_buf.contents().as_ptr().cast::<u64>(), n_blks);
                for (bi, slot) in bt.iter_mut().enumerate() {
                    *slot = (bi * pass_blk_bytes) as u64;
                }
                let pb_f = std::slice::from_raw_parts_mut(pb_buf.contents().as_ptr().cast::<f32>(), 1024 + EXT * NREL);
                for x in pb_f.iter_mut().skip(1024) {
                    *x = next_f32() * 0.25;
                }
                // Populate identical K/V in paged `kv_blk_buf` and contiguous `kv_l2_buf`
                let blk_p = kv_blk_buf.contents().as_ptr().cast::<u8>();
                let l2_p = kv_l2_buf.contents().as_ptr().cast::<u8>();
                let l2_v_base_bytes = NKV * cap * row_bytes;
                let blk_v_plane_bytes = NKV * 64 * row_bytes;
                for plane in 0..2usize {
                    for g in 0..NKV {
                        for pos in 0..total_keys {
                            let mut row_raw = vec![0u8; row_bytes];
                            if is_kv4 {
                                for b in row_raw[..64].iter_mut() {
                                    *b = ((next_f32() + 1.0) * 127.0) as u8;
                                }
                                let sc = f32_to_f16((next_f32().abs() + 0.05) * 0.8);
                                row_raw[64..66].copy_from_slice(&sc.to_le_bytes());
                            } else if is_kv8 {
                                let mag = 0.1 + 2.0 * next_f32().abs();
                                let x: Vec<f32> = (0..HD).map(|_| next_f32() * mag).collect();
                                let q = super::kv8_tc_tests::kv8_quant_row(&x);
                                for (b, &v) in row_raw.iter_mut().zip(q.iter()) {
                                    *b = v as u8;
                                }
                            } else {
                                for c in 0..HD {
                                    let h = f32_to_f16(next_f32() * 0.9);
                                    row_raw[c * 2..c * 2 + 2].copy_from_slice(&h.to_le_bytes());
                                }
                            }
                            let bi = pos / 64;
                            let ib = pos % 64;
                            let blk_off = bi * pass_blk_bytes + plane * blk_v_plane_bytes + (g * 64 + ib) * row_bytes;
                            std::ptr::copy_nonoverlapping(row_raw.as_ptr(), blk_p.add(blk_off), row_bytes);
                            let l2_off = plane * l2_v_base_bytes + (g * cap + pos) * row_bytes;
                            std::ptr::copy_nonoverlapping(row_raw.as_ptr(), l2_p.add(l2_off), row_bytes);
                        }
                    }
                }
                let act_p = act_buf.contents().as_ptr().cast::<f32>();
                let q_u16 = std::slice::from_raw_parts_mut(act_p.cast::<u16>(), nrows * NH * HD);
                for w in q_u16.iter_mut() {
                    *w = f32_to_f16(next_f32() * 1.1);
                }
                let r_f = std::slice::from_raw_parts_mut(act_p.add(q_words), r_words);
                for x in r_f.iter_mut() {
                    *x = next_f32() * 0.5;
                }
                let sink_f = std::slice::from_raw_parts_mut(act_p.add(q_words + r_words), sink_words);
                for x in sink_f.iter_mut() {
                    *x = next_f32() * 0.7;
                }
            }

            let part_blk_off = (q_words + r_words + sink_words) as u32;
            let part_l2_off = part_blk_off + part_words as u32;
            let part_dec_off = part_l2_off + part_words as u32;
            let desc_off = part_dec_off + part_words as u32;
            let grp_off = desc_off + desc_words as u32;

            // 1. Run Layer 3 paged prefill (`k_attn_tc_fixed_blk`, tg_rows=16)
            let args_blk = PreparedAttnArgs {
                pos0: pos0 as u32,
                window: if swa { EXT as u32 } else { 0 },
                cap: 0,
                idx0: 0,
                k_base: 0,
                v_base: 0,
                q_off: 0,
                r_off: q_words as u32,
                sink_off: (q_words + r_words) as u32,
                gate_off: 0,
                out_off: 0,
                relbias_w: 4096,
                part_off: part_blk_off,
                kps: kps as u32,
                nsplit: nsplit as u32,
                half_io: 1,
                ring: 0,
                full_budget: 0,
                kv4_slot: 0,
                tg_rows: TC_ATT_TG_ROWS as u32,
                nrows: nrows as u32,
                pad: [0; 3],
            };
            {
                let cb = gpu.cmd();
                let e = Enc::new(&cb);
                e.buf(&pb_buf, 0, 1);
                e.buf(&act_buf, 0, 2);
                e.buf(&kv_blk_buf, 0, 3);
                e.bytes(&args_blk, 5);
                e.buf(&bt_buf, 0, 8);
                e.buf(&kv_blk_buf, 0, 10);
                e.buf(&kv_blk_buf, 0, 11);
                e.buf(&kv_blk_buf, 0, 12);
                e.pso(&gpu.pso("k_attn_tc_fixed_blk"));
                e.dispatch(tc_attn_dispatch_grid(is_kv4, nsplit_grid, nrows, TC_ATT_TG_ROWS), 96);
                e.end();
                cb.commit();
                cb.waitUntilCompleted();
                Engine::assert_cmd_ok(&cb, "k_attn_tc_fixed_blk");
            }

            // 2. Run Layer 2 contiguous prefill (`k_attn_tc_fixed_b`, tg_rows=16)
            let v_base_l2 = if is_kv4 { (NKV * cap) as u32 } else { (NKV * cap * HD) as u32 };
            let args_l2 = PreparedAttnArgs {
                cap: cap as u32,
                v_base: v_base_l2,
                part_off: part_l2_off,
                ..args_blk
            };
            {
                let cb = gpu.cmd();
                let e = Enc::new(&cb);
                e.buf(&pb_buf, 0, 1);
                e.buf(&act_buf, 0, 2);
                e.buf(&kv_l2_buf, 0, 3);
                e.bytes(&args_l2, 5);
                e.pso(&gpu.pso("k_attn_tc_fixed_b"));
                e.dispatch(tc_attn_dispatch_grid(is_kv4, nsplit_grid, nrows, TC_ATT_TG_ROWS), 96);
                e.end();
                cb.commit();
                cb.waitUntilCompleted();
                Engine::assert_cmd_ok(&cb, "k_attn_tc_fixed_b");
            }

            // 3. Run Layer 3 grouped + solo decode (`k_attn_tc_grp_dec`) over all 17 rows
            let groups: Vec<DecAttnGroup>;
            let mut ranges = Vec::with_capacity(nrows);
            unsafe {
                let descs = std::slice::from_raw_parts_mut(
                    act_buf.contents().as_ptr().cast::<f32>().add(desc_off as usize).cast::<DecodeSpanDesc>(),
                    nrows,
                );
                for (r, d) in descs.iter_mut().enumerate() {
                    let pos = pos0 + r;
                    let p_hi = pos + 1;
                    let swa_first = p_hi.saturating_sub(EXT);
                    let swa_ns = fixed_split_count(swa_first, p_hi, 64);
                    let full_ns = fixed_split_count(0, p_hi, 256);
                    *d = DecodeSpanDesc {
                        tok_id: 0,
                        pos: pos as u32,
                        cs_base: 0,
                        bt_full_base: 0,
                        bt_win_base: 0,
                        part_off: part_dec_off + (r * NH * nsplit * (HD + 2)) as u32,
                        swa_nkeys: (p_hi - swa_first) as u32,
                        swa_first_pos: swa_first as u32,
                        swa_kps: 64,
                        swa_nsplit: nsplit as u32,
                        full_nkeys: p_hi as u32,
                        full_kps: 256,
                        full_nsplit: nsplit as u32,
                        full_tau: 1.0,
                        swa_tau: 1.0,
                        full_recent_start: 0,
                    };
                    let _ = (swa_ns, full_ns);
                    ranges.push(if swa { (swa_first, p_hi) } else { (0, p_hi) });
                }
                groups = build_decode_groups(&ranges, kps, false, |_, bi| Some((bi as u32, 1)));
                let grps_dst = std::slice::from_raw_parts_mut(
                    act_buf.contents().as_ptr().cast::<f32>().add(grp_off as usize).cast::<DecAttnGroup>(),
                    groups.len(),
                );
                grps_dst.copy_from_slice(&groups);
            }
            let ga = AttnGrpDecArgs {
                desc_off,
                grp_off,
                qp_off: 0,
                rp_off: q_words as u32,
                kv_cur_off: 0,
                sink_off: (q_words + r_words) as u32,
                relbias_w: 4096,
                pass_idx: 0,
                kps: kps as u32,
                swa: (swa as u32) | 4u32,
                pad0: 0,
                pad1: 0,
            };
            {
                let cb = gpu.cmd();
                let e = Enc::new(&cb);
                e.buf(&pb_buf, 0, 1);
                e.buf(&act_buf, 0, 2);
                e.buf(&kv_blk_buf, 0, 3);
                e.bytes(&ga, 5);
                e.buf(&bt_buf, 0, 8);
                e.buf(&kv_blk_buf, 0, 10);
                e.buf(&kv_blk_buf, 0, 11);
                e.buf(&kv_blk_buf, 0, 12);
                let n_solo_g = groups.iter().filter(|g| g.count == 1).count();
                let n_sh_g = groups.len() - n_solo_g;
                // build_decode_groups places shared (count > 1) or solo; split them into solo + shared slices to test both kernels!
                let solo_vec: Vec<DecAttnGroup> = groups.iter().copied().filter(|g| g.count == 1).collect();
                let sh_vec: Vec<DecAttnGroup> = groups.iter().copied().filter(|g| g.count > 1).collect();
                unsafe {
                    let grps_dst = std::slice::from_raw_parts_mut(
                        act_buf.contents().as_ptr().cast::<f32>().add(grp_off as usize).cast::<DecAttnGroup>(),
                        groups.len(),
                    );
                    grps_dst[..solo_vec.len()].copy_from_slice(&solo_vec);
                    grps_dst[solo_vec.len()..].copy_from_slice(&sh_vec);
                }
                if n_solo_g > 0 {
                    e.pso(&gpu.pso("k_attn_tc_dec_solo"));
                    e.dispatch((n_solo_g, NKV, 1), crate::engine::tc_dec_solo_threads(is_kv8));
                }
                if n_sh_g > 0 {
                    let ga_sh = AttnGrpDecArgs {
                        grp_off: grp_off + (n_solo_g * std::mem::size_of::<DecAttnGroup>() / 4) as u32,
                        ..ga
                    };
                    e.bytes(&ga_sh, 5);
                    e.pso(&gpu.pso("k_attn_tc_grp_dec"));
                    e.dispatch((n_sh_g, NKV, 1), 96);
                }
                e.end();
                cb.commit();
                cb.waitUntilCompleted();
                Engine::assert_cmd_ok(&cb, "k_attn_tc_grp_dec");
            }

            // Compare all active splits bit-for-bit (0 ULP!) across L3 prefill, L2 prefill, and L3 grouped+solo decode
            unsafe {
                let p_blk = std::slice::from_raw_parts(act_buf.contents().as_ptr().cast::<f32>().add(part_blk_off as usize), part_words);
                let p_l2 = std::slice::from_raw_parts(act_buf.contents().as_ptr().cast::<f32>().add(part_l2_off as usize), part_words);
                let p_dec = std::slice::from_raw_parts(act_buf.contents().as_ptr().cast::<f32>().add(part_dec_off as usize), part_words);
                for (r, &(first, end)) in ranges.iter().enumerate() {
                    let count = fixed_split_count(first, end, kps);
                    for h in 0..NH {
                        for sp in 0..count {
                            let idx = ((r * NH + h) * nsplit + sp) * (HD + 2);
                            for d in 0..(HD + 2) {
                                assert_eq!(
                                    p_blk[idx + d].to_bits(),
                                    p_l2[idx + d].to_bits(),
                                    "{mode_name}/{case_name} L3_pf vs L2_pf diff at r={r} h={h} sp={sp} d={d}: {} vs {}",
                                    p_blk[idx + d],
                                    p_l2[idx + d]
                                );
                                assert_eq!(
                                    p_blk[idx + d].to_bits(),
                                    p_dec[idx + d].to_bits(),
                                    "{mode_name}/{case_name} L3_pf vs grp_dec diff at r={r} h={h} sp={sp} d={d}: {} vs {}",
                                    p_blk[idx + d],
                                    p_dec[idx + d]
                                );
                            }
                        }
                    }
                }
            }
            eprintln!(
                "[tc-0ulp] {mode_name}/{case_name} (pos0={pos0}, nrows={nrows}, kps={kps}, groups={}): L3_pf == L2_pf == grp_dec 0-ULP EXACT",
                groups.len()
            );
        }
    }
}


#[test]
fn decode_sg4_kernel_dispatch_selects_specialized_variants() {
    assert_eq!(gemm_dec_sg4_kernel(T_Q4_K, false), "k_gemm_dec_sg4");
    assert_eq!(gemm_dec_sg4_kernel(T_Q4_K, true), "k_gemm_dec_sg4_q4k");
    assert_eq!(gemm_dec_sg4_kernel(T_Q6_K, true), "k_gemm_dec_sg4_q6k");
    assert_eq!(gemm_dec_sg4_kernel(T_Q8_0, true), "k_gemm_dec_sg4_q8_0");
    assert_eq!(gemm_dec_sg4_kernel(T_BF16, true), "k_gemm_dec_sg4_bf16");
    assert_eq!(gemm_dec_sg4_kernel(T_Q5_0, true), "k_gemm_dec_sg4");
    // INK_DEC_FIXED_COST (on): the 4 KiB-ring kernels, a uniform multi-segment dispatch specialised; off: as before
    assert_eq!(gemm_dec_sg4_kernel_for(T_Q8_0, 3, true, true), "k_gemm_dec_sg4_q8_0_4k");
    assert_eq!(gemm_dec_sg4_kernel_for(T_Q8_0, 3, false, true), "k_gemm_dec_sg4_4k");
    assert_eq!(gemm_dec_sg4_kernel_for(T_Q4_K, 1, true, true), "k_gemm_dec_sg4_q4k_4k");
    assert_eq!(gemm_dec_sg4_kernel_for(T_Q5_0, 1, true, true), "k_gemm_dec_sg4_4k");
    assert_eq!(gemm_dec_sg4_kernel_for(T_Q8_0, 3, true, false), "k_gemm_dec_sg4");
    assert_eq!(gemm_dec_sg4_kernel_for(T_Q8_0, 1, true, false), "k_gemm_dec_sg4_q8_0");

    assert_eq!(moe_dec_sg4_kernel(T_Q4_K, true), "k_moe_dec_sg4_4k_gu_q4k");
    assert_eq!(moe_dec_sg4_kernel(T_Q5_0, true), "k_moe_dec_sg4_4k_gu_q5_0");
    assert_eq!(moe_dec_sg4_kernel(T_Q8_0, true), "k_moe_dec_sg4_4k_gu_q8_0");
    assert_eq!(moe_dec_sg4_kernel(T_Q6_K, true), "k_moe_dec_sg4_4k_gu_q6k");
    assert_eq!(moe_dec_sg4_kernel(T_Q4_K, false), "k_moe_dec_sg4_4k_dn_q4k");
    assert_eq!(moe_dec_sg4_kernel(T_Q5_0, false), "k_moe_dec_sg4_4k_dn_q5_0");
    assert_eq!(moe_dec_sg4_kernel(T_Q8_0, false), "k_moe_dec_sg4_4k_dn_q8_0");
    assert_eq!(moe_dec_sg4_kernel(T_Q6_K, false), "k_moe_dec_sg4_4k_dn_q6k");
    assert_eq!(moe_dec_sg4_kernel(T_BF16, false), "k_moe_dec_sg4_4k");

    for &k in KERNELS_NON_MPP {
        assert!(KERNELS.contains(&k), "KERNELS must include every KERNELS_NON_MPP symbol (`{k}`)");
    }
    for (wtype, situ) in [
        (T_Q4_K, true),
        (T_Q5_0, true),
        (T_Q8_0, true),
        (T_Q6_K, true),
        (T_Q4_K, false),
        (T_Q5_0, false),
        (T_Q8_0, false),
        (T_Q6_K, false),
        (T_BF16, false),
    ] {
        assert!(KERNELS.contains(&moe_dec_sg4_kernel(wtype, situ)));
        assert!(KERNELS.contains(&gemm_dec_sg4_kernel(wtype, true)));
        for (nseg, uniform, fixed) in [(1, true, true), (3, true, true), (3, false, true), (1, true, false), (3, true, false)] {
            assert!(KERNELS.contains(&gemm_dec_sg4_kernel_for(wtype, nseg, uniform, fixed)));
        }
        if let Some(rg) = moe_dec_rg_kernel(MOE_RG_NSG, wtype, situ) {
            assert!(KERNELS.contains(&rg), "{rg} is not prebuilt");
        }
    }
}

/// GPU deterministic parity + sabotage test on M5: verifies that `dec_wring_4k`, inline BF16 staging,
/// and all `(WTYPE, SITU)` specialized `k_gemm_dec_sg4_*` and `k_moe_dec_sg4_4k*` kernels produce identical
/// outputs to generic `k_gemm_dec_sg4` and `k_moe_dec_sg4` across Q4_K, Q6_K, Q5_0, Q8_0, NV4, and BF16 weights,
/// 1..=64 tokens, and both gate/up (`situ = 1`) and down (`situ = 0`) expert projections.
#[test]
#[ignore = "requires Apple M5 Metal 4 GPU"]
fn decode_sg4_4k_and_specialized_kernels_match_generic_bit_for_bit() {
    use objc2_metal::{MTLBuffer, MTLCommandBuffer, MTLDevice};
    let dev = objc2_metal::MTLCreateSystemDefaultDevice().expect("Metal device required");
    if !dev.name().to_string().contains("M5") {
        eprintln!("skipping M5 tensor-core decode parity test on non-M5 device `{}`", dev.name());
        return;
    }
    let src = format!("{}\n{}", include_str!("../kernels.metal"), include_str!("../prefill.metal"));
    let klist = [
        "k_gemm_dec_sg4",
        "k_gemm_dec_sg4_q4k",
        "k_gemm_dec_sg4_q6k",
        "k_gemm_dec_sg4_q8_0",
        "k_gemm_q8_four_outputs",
        "k_gemm_dec_sg4_bf16",
        "k_moe_dec_sg4",
        "k_moe_dec_sg4_4k",
        "k_moe_dec_sg4_4k_gu_q4k",
        "k_moe_dec_sg4_4k_gu_q5_0",
        "k_moe_dec_sg4_4k_gu_q8_0",
        "k_moe_dec_sg4_4k_gu_q6k",
        "k_moe_dec_sg4_4k_dn_q4k",
        "k_moe_dec_sg4_4k_dn_q5_0",
        "k_moe_dec_sg4_4k_dn_q8_0",
        "k_moe_dec_sg4_4k_dn_q6k",
    ];
    let gpu = Gpu::new_with_lang(&src, &klist, true);
    let seed = std::cell::Cell::new(0x517c_c1b7_2722_0a95u64);
    let rnd = || {
        let mut x = seed.get();
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        seed.set(x);
        x
    };
    let make_weights = |wtype: u32, rows: usize, k: usize, nexp_gs: usize| -> (Vec<u8>, usize, u32) {
        let (blk, bytes) = match wtype {
            T_Q8_0 => (32, 34),
            T_Q5_0 => (32, 22),
            T_Q4_K => (256, 144),
            T_Q6_K => (256, 210),
            T_NV4 => (32, 18),
            T_BF16 => (1, 2),
            _ => unreachable!(),
        };
        let row_bytes = (k / blk) * bytes;
        let mut w: Vec<u8> = (0..rows * row_bytes).map(|_| rnd() as u8).collect();
        let f16_scale = |r: u64| (0x1800u16 | (r as u16 & 0x03ff) | (((r >> 11) as u16 & 1) << 15)).to_le_bytes();
        for b in w.chunks_mut(bytes) {
            match wtype {
                T_Q8_0 | T_Q5_0 => b[0..2].copy_from_slice(&f16_scale(rnd())),
                T_Q4_K => {
                    b[0..2].copy_from_slice(&f16_scale(rnd()));
                    b[2..4].copy_from_slice(&f16_scale(rnd()));
                    // 4-bit sub-block scales and mins: the gate/up activations stay off saturation, so a changed
                    // weight changes the output (the sabotage controls)
                    for sc in &mut b[4..16] {
                        *sc &= 0x0f;
                    }
                }
                T_Q6_K => {
                    b[208..210].copy_from_slice(&f16_scale(rnd()));
                    for sc in &mut b[192..208] {
                        *sc = ((rnd() % 9) as i8 - 4) as u8;
                    }
                }
                T_NV4 => {
                    // Valid finite e4m3 scales (exponent 4..7 -> small non-NaN magnitudes) and non-zero nibbles.
                    b[0] = 0x20 | (rnd() as u8 & 0x17);
                    b[1] = 0x20 | ((rnd() >> 8) as u8 & 0x17);
                    for q in &mut b[2..18] {
                        if *q == 0 {
                            *q = 0x21;
                        }
                    }
                }
                T_BF16 => {
                    let bf = 0x3dc0u16.wrapping_add((rnd() & 0x3f) as u16) | (((rnd() >> 8) as u16 & 1) << 15);
                    b.copy_from_slice(&bf.to_le_bytes());
                }
                _ => unreachable!(),
            }
        }
        let gs_lo = w.len() as u32;
        if wtype == T_NV4 && nexp_gs > 0 {
            for e_idx in 0..nexp_gs {
                let gscale = 0.0625f32 * (1.0f32 + 0.25f32 * e_idx as f32);
                w.extend_from_slice(&gscale.to_le_bytes());
            }
        }
        (w, row_bytes, gs_lo)
    };

    const POISON_WANT: u32 = 0x7fc0_dead;
    const POISON_GOT: u32 = 0x7fc0_beef;
    const GUARD_WORD: u32 = 0x7fc0_cafe;
    const GUARD_LEN: usize = 64;

    // 1. Dense single-segment `k_gemm_dec_sg4_*` vs generic `k_gemm_dec_sg4`
    let k = 512usize;
    let rows = 48usize;
    for wtype in [T_Q4_K, T_Q6_K, T_Q8_0, T_BF16] {
        let spec = gemm_dec_sg4_kernel(wtype, true);
        assert_ne!(spec, "k_gemm_dec_sg4");
        let (wbytes, row_bytes, _) = make_weights(wtype, rows, k, 0);
        let wbuf = gpu.buffer_with(&wbytes);
        for t in [1usize, 2, 5, 8, 15, 16, 17, 37, 64] {
            for hout in [0u32, 1u32] {
                let x_words = (t * k).div_ceil(2);
                let out_words = t * rows;
                let n_out = if hout != 0 { (t * rows).div_ceil(2) } else { out_words };
                let mut arena = vec![0u32; x_words + n_out + GUARD_LEN];
                for w in arena.iter_mut().take(x_words) {
                    let h0 = 0x3400u32 | (rnd() as u32 & 0x3ff);
                    let h1 = 0x3400u32 | ((rnd() >> 16) as u32 & 0x3ff);
                    *w = h0 | (h1 << 16);
                }
                let run_gemm = |kname: &str, poison: u32| -> Vec<u32> {
                    let mut ar = arena.clone();
                    ar[x_words..x_words + n_out].fill(poison);
                    ar[x_words + n_out..x_words + n_out + GUARD_LEN].fill(GUARD_WORD);
                    let abuf = gpu.buffer_with(unsafe {
                        std::slice::from_raw_parts(ar.as_ptr() as *const u8, ar.len() * 4)
                    });
                    let mut ga = GemmHArgs { nseg: 1, t: t as u32, ..Default::default() };
                    ga.seg[0] = HSeg {
                        w_lo: 0,
                        w_hi: 0,
                        row_bytes: row_bytes as u32,
                        wtype,
                        nrows: rows as u32,
                        k: k as u32,
                        xh_off: 0,
                        out_off: x_words as u32,
                        ldo: rows as u32,
                        wsrc: 0,
                        hout,
                        tile_start: 0,
                    };
                    let cb = gpu.cmd();
                    let e = Enc::new(&cb);
                    e.pso(&gpu.pso(kname));
                    e.buf(&wbuf, 0, 0);
                    e.buf(&wbuf, 0, 1);
                    e.buf(&abuf, 0, 2);
                    e.bytes(&ga, 5);
                    let groups_x = if kname == "k_gemm_q8_four_outputs" { t } else { 1 };
                    e.dispatch((groups_x, rows.div_ceil(16), 1), 128);
                    e.end();
                    cb.commit();
                    cb.waitUntilCompleted();
                    Engine::assert_cmd_ok(&cb, kname);
                    let ptr = abuf.contents().as_ptr() as *const u32;
                    let out = unsafe { std::slice::from_raw_parts(ptr.add(x_words), n_out).to_vec() };
                    let guard = unsafe { std::slice::from_raw_parts(ptr.add(x_words + n_out), GUARD_LEN) };
                    assert!(
                        out.iter().all(|&u| u != poison),
                        "{kname} left poisoned output word at wtype={wtype} t={t} hout={hout}"
                    );
                    assert!(
                        guard.iter().all(|&u| u == GUARD_WORD),
                        "{kname} overwrote trailing guard word at wtype={wtype} t={t} hout={hout}"
                    );
                    out
                };
                let want = run_gemm("k_gemm_dec_sg4", POISON_WANT);
                let got = run_gemm(spec, POISON_GOT);
                assert_eq!(got, want, "dense {spec} mismatch at wtype={wtype} t={t} hout={hout}");
                if wtype == T_Q8_0 && (2..=8).contains(&t) {
                    let candidate = run_gemm("k_gemm_q8_four_outputs", POISON_GOT);
                    for (&actual, &expected) in candidate.iter().zip(&want) {
                        let close = |x: f32, y: f32| (x - y).abs() <= 0.0002 + 0.001 * y.abs();
                        if hout == 0 {
                            assert!(close(f32::from_bits(actual), f32::from_bits(expected)));
                        } else {
                            for shift in [0, 16] {
                                let unpack = |bits: u32| crate::blocks::f16_bits_to_f32((bits >> shift) as u16);
                                assert!(close(unpack(actual), unpack(expected)));
                            }
                        }
                    }
                }
            }
        }
    }

    // 2. MoE 4 KiB `(cb, tile_idx)` `k_moe_dec_sg4_4k*` vs generic `k_moe_dec_sg4` (including NV4 fallback + sabotage)
    for wtype in [T_Q4_K, T_Q5_0, T_Q8_0, T_Q6_K, T_NV4] {
        for situ in [false, true] {
            let spec = moe_dec_sg4_kernel(wtype, situ);
            if wtype == T_NV4 {
                assert_eq!(spec, "k_moe_dec_sg4_4k");
            } else {
                assert_ne!(spec, "k_moe_dec_sg4_4k");
            }
            let k_moe = if situ { E } else { FF };
            let nrows = if situ { 2 * FF } else { E };
            // 16/17, 32/33: the register-fed kernels' accumulator and second-pass edges; tile i routes to expert i
            let counts = [1usize, 16, 17, 19, 33, 64];
            let nexp = counts.len();
            let (wbytes, row_bytes, gs_lo) = make_weights(wtype, nexp * nrows, k_moe, nexp);
            let expert_bytes = nrows * row_bytes;
            let wbuf = gpu.buffer_with(&wbytes);
            let total_as: usize = counts.iter().sum();
            let x_words = (total_as * k_moe).div_ceil(2);
            let tl_off = x_words;
            let ntiles_off = tl_off + counts.len() * 4;
            let aw_off = ntiles_off + 4;
            let out_off = aw_off + total_as;
            let ldo = if situ { FF } else { E };
            let out_words = (total_as * ldo).div_ceil(2);
            let mut arena = vec![0u32; out_off + out_words + GUARD_LEN];
            for w in arena.iter_mut().take(x_words) {
                // signed activations: sums of either sign, off saturation
                let r = rnd();
                let h0 = 0x3400u32 | (r as u32 & 0x3ff) | ((r >> 12) as u32 & 1) << 15;
                let h1 = 0x3400u32 | ((r >> 16) as u32 & 0x3ff) | ((r >> 28) as u32 & 1) << 15;
                *w = h0 | (h1 << 16);
            }
            let mut as0 = 0usize;
            for (ti, &cnt) in counts.iter().enumerate() {
                arena[tl_off + ti * 4] = ti as u32;
                arena[tl_off + ti * 4 + 1] = as0 as u32;
                arena[tl_off + ti * 4 + 2] = cnt as u32;
                arena[tl_off + ti * 4 + 3] = 0;
                for j in 0..cnt {
                    arena[aw_off + as0 + j] = (0.125f32 + 0.03f32 * j as f32).to_bits();
                }
                as0 += cnt;
            }
            arena[ntiles_off] = counts.len() as u32;

            let cb_blocks = if situ { FF / 8 } else { E / 16 };
            // nsg = 0: the 128-thread sg4 kernels, one 16-row block per threadgroup; else `k_moe_dec_rg<nsg>`, nsg blocks
            let run_moe = |kname: &str, poison: u32, perturb_w: bool, nsg: usize| -> Vec<u32> {
                let mut ar = arena.clone();
                ar[out_off..out_off + out_words].fill(poison);
                ar[out_off + out_words..out_off + out_words + GUARD_LEN].fill(GUARD_WORD);
                let wb = if perturb_w {
                    let mut bad = wbytes.clone();
                    bad[1] ^= 0x80;
                    bad[18] ^= 0xff;
                    gpu.buffer_with(&bad)
                } else {
                    wbuf.clone()
                };
                let abuf = gpu.buffer_with(unsafe {
                    std::slice::from_raw_parts(ar.as_ptr() as *const u8, ar.len() * 4)
                });
                let ma = MoeGemmHArgs {
                    w_lo: 0,
                    w_hi: 0,
                    expert_bytes: expert_bytes as u32,
                    row_bytes: row_bytes as u32,
                    wtype,
                    nrows: nrows as u32,
                    k: k_moe as u32,
                    xh_off: 0,
                    tiles_off: tl_off as u32,
                    ntiles_off: ntiles_off as u32,
                    out_off: out_off as u32,
                    ldo: ldo as u32,
                    situ: situ as u32,
                    aw_off: aw_off as u32,
                    beta: 4.0,
                    lbeta: 25.0,
                    gs_lo: if wtype == T_NV4 { gs_lo } else { 0 },
                    gs_hi: 0,
                    pad0: 0,
                    pad1: 0,
                };
                let cb = gpu.cmd();
                let e = Enc::new(&cb);
                e.pso(&gpu.pso(kname));
                e.buf(&wb, 0, 0);
                e.buf(&abuf, 0, 2);
                e.bytes(&ma, 5);
                match cb_blocks.checked_div(nsg) {
                    None => e.dispatch((cb_blocks, counts.len(), 1), 128),
                    Some(tgs) => e.dispatch((tgs, counts.len(), 1), 32 * nsg),
                }
                e.end();
                cb.commit();
                cb.waitUntilCompleted();
                Engine::assert_cmd_ok(&cb, kname);
                let ptr = abuf.contents().as_ptr() as *const u32;
                let out = unsafe { std::slice::from_raw_parts(ptr.add(out_off), out_words).to_vec() };
                let guard = unsafe { std::slice::from_raw_parts(ptr.add(out_off + out_words), GUARD_LEN) };
                assert!(
                    out.iter().all(|&u| u != poison),
                    "{kname} left poisoned output word at wtype={wtype} situ={situ}"
                );
                assert!(
                    guard.iter().all(|&u| u == GUARD_WORD),
                    "{kname} overwrote trailing guard word at wtype={wtype} situ={situ}"
                );
                out
            };
            let want = run_moe("k_moe_dec_sg4", POISON_WANT, false, 0);
            let got = run_moe(spec, POISON_GOT, false, 0);
            assert_eq!(got, want, "MoE {spec} mismatch at wtype={wtype} situ={situ}");
            if matches!(wtype, T_Q4_K | T_NV4) && situ {
                let sab = run_moe(spec, POISON_GOT, true, 0);
                assert_ne!(sab, want, "sabotage control must detect perturbed weight byte for wtype={wtype}");
            }
            // 3. the register-fed `k_moe_dec_rg*` kernels of the formats they are compiled for
            for nsg in MOE_RG_NSGS {
                let Some(rg) = moe_dec_rg_kernel(nsg, wtype, situ) else { continue };
                let got = run_moe(rg, POISON_GOT, false, nsg);
                let first = got.iter().zip(&want).position(|(g, w)| g != w);
                assert!(first.is_none(), "MoE {rg} differs from k_moe_dec_sg4 at word {first:?} (wtype={wtype} situ={situ})");
                let sab = run_moe(rg, POISON_GOT, true, nsg);
                assert_ne!(sab, want, "sabotage control must detect perturbed weight bytes for {rg}");
            }
        }
    }
}

/// `moe_sg_kernel` picks the per-format fp16 prefill MoE kernel for the formats it is compiled for (those of the expert
/// tensors inky serves: Q4_K, Q8_0, Q5_0, NV4, MX8), and the generic kernel of the same tile class for any other.
#[test]
fn prefill_moe_sg_kernel_selects_per_format_variants() {
    // the mixed Q4_K_M file: Q4_K gate/up in every layer, Q8_0 or Q5_0 down
    assert_eq!(moe_sg_kernel_for(0, T_Q4_K, true, false), "k_moe_sg8_gu_q4k");
    assert_eq!(moe_sg_kernel_for(1, T_Q4_K, true, false), "k_moe_sg4_gu_q4k");
    assert_eq!(moe_sg_kernel_for(0, T_Q8_0, false, false), "k_moe_sg8_dn_q8_0");
    assert_eq!(moe_sg_kernel_for(1, T_Q8_0, false, false), "k_moe_sg4_dn_q8_0");
    assert_eq!(moe_sg_kernel_for(0, T_Q5_0, false, false), "k_moe_sg8_dn_q5_0");
    assert_eq!(moe_sg_kernel_for(1, T_Q5_0, false, false), "k_moe_sg4_dn_q5_0");
    // each name keeps its class's tile width and role, and the format it was asked for; INK_GENERIC_MOE=1 forces generic
    for (cls, prefix) in [(0, "k_moe_sg8_"), (1, "k_moe_sg4_")] {
        for (wtype, ty) in [(T_Q4_K, "q4k"), (T_Q8_0, "q8_0"), (T_Q5_0, "q5_0"), (T_NV4, "nv4"), (T_MX8, "mx8")] {
            assert_eq!(moe_sg_kernel_for(cls, wtype, true, false), format!("{prefix}gu_{ty}"));
            assert_eq!(moe_sg_kernel_for(cls, wtype, false, false), format!("{prefix}dn_{ty}"));
            assert_eq!(moe_sg_kernel_for(cls, wtype, true, true), MOE_CLS[cls].0);
            assert_eq!(moe_sg_kernel_for(cls, wtype, false, true), MOE_CLS[cls].0);
        }
        // a format with no kernel of its own keeps the generic one
        for wtype in [T_Q6_K, T_BF16, T_F32] {
            assert_eq!(moe_sg_kernel_for(cls, wtype, true, false), MOE_CLS[cls].0);
            assert_eq!(moe_sg_kernel_for(cls, wtype, false, false), MOE_CLS[cls].0);
        }
    }
    // the macro that instantiates them in prefill.metal names them the same way, with the same type numbers
    assert_eq!((T_Q4_K, T_Q8_0, T_Q5_0, T_NV4, T_MX8), (12, 8, 6, 200, 201));
    let src = include_str!("../prefill.metal");
    assert!(src.contains(
        "MOE_SG_T(12, \"q4k\") MOE_SG_T(8, \"q8_0\") MOE_SG_T(6, \"q5_0\") MOE_SG_T(200, \"nv4\") MOE_SG_T(201, \"mx8\")"
    ));
    assert!(src.contains("MOE_SG(8, \"k_moe_sg8_gu_\" ty, WT, 1) MOE_SG(4, \"k_moe_sg4_gu_\" ty, WT, 1)"));
    assert!(src.contains("MOE_SG(8, \"k_moe_sg8_dn_\" ty, WT, 0) MOE_SG(4, \"k_moe_sg4_dn_\" ty, WT, 0)"));
}

/// GPU parity + sabotage: every per-format `k_moe_sg{8,4}_{gu,dn}_*` prefill MoE kernel writes the same bits as the
/// generic `k_moe_sg8` / `k_moe_sg4` it replaces, for Q4_K, Q8_0, Q5_0, NV4 (with its per-expert scale) and MX8
/// experts, gate/up and down, on tiles of 1..=128 tokens. Both run on the same GPU, so this holds on any Metal 4
/// device; what differs off the M5 is said below.
#[test]
#[ignore = "requires a Metal 4 GPU"]
fn prefill_moe_sg_per_format_kernels_match_generic_bit_for_bit() {
    use objc2_metal::{MTLBuffer, MTLCommandBuffer, MTLDevice};
    const FORMATS: [u32; 5] = [T_Q4_K, T_Q8_0, T_Q5_0, T_NV4, T_MX8];
    let src = format!("{}\n{}", include_str!("../kernels.metal"), include_str!("../prefill.metal"));
    let mut klist = vec!["k_moe_sg8", "k_moe_sg4"];
    for cls in 0..NTC {
        for wtype in FORMATS {
            for situ in [false, true] {
                klist.push(moe_sg_kernel_for(cls, wtype, situ, false));
            }
        }
    }
    let gpu = Gpu::new_with_lang(&src, &klist, true);
    // The register epilogues assume the M5's accumulator layout (k_layout_sg; Engine::load keeps these kernels off
    // elsewhere). On other GPUs the down epilogue still writes deterministically but leaves some outputs unwritten,
    // and the gate/up one races, so there only down is compared, with the same poison in both runs.
    let m5 = gpu.dev.name().to_string().contains("M5");
    let seed = std::cell::Cell::new(0x2545_f491_4f6c_dd1du64);
    let rnd = || {
        let mut x = seed.get();
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        seed.set(x);
        x
    };
    // (weights, bytes per row, offset of the per-expert scales (NV4))
    let make_weights = |wtype: u32, rows: usize, k: usize, nexp: usize| -> (Vec<u8>, usize, u32) {
        let (blk, bytes) = match wtype {
            T_Q8_0 | T_MX8 => (32, 34),
            T_Q5_0 => (32, 22),
            T_Q4_K => (256, 144),
            T_NV4 => (32, 18),
            _ => unreachable!(),
        };
        let row_bytes = (k / blk) * bytes;
        let mut w: Vec<u8> = (0..rows * row_bytes).map(|_| rnd() as u8).collect();
        let f16_scale = |r: u64| (0x1800u16 | (r as u16 & 0x03ff) | (((r >> 11) as u16 & 1) << 15)).to_le_bytes();
        for b in w.chunks_mut(bytes) {
            match wtype {
                T_Q8_0 | T_Q5_0 => b[0..2].copy_from_slice(&f16_scale(rnd())),
                T_Q4_K => {
                    b[0..2].copy_from_slice(&f16_scale(rnd()));
                    b[2..4].copy_from_slice(&f16_scale(rnd()));
                }
                T_NV4 => {
                    // e4m3 scales of a small exponent, either sign; every code
                    b[0] = 0x20 | (rnd() as u8 & 0x97);
                    b[1] = 0x20 | ((rnd() >> 8) as u8 & 0x97);
                }
                T_MX8 => {
                    // a half scale and e4m3 weights of exponent 0..=7, either sign
                    b[0..2].copy_from_slice(&f16_scale(rnd()));
                    for q in &mut b[2..34] {
                        *q &= 0xbf;
                    }
                }
                _ => unreachable!(),
            }
        }
        let gs_lo = w.len() as u32;
        if wtype == T_NV4 {
            for e_idx in 0..nexp {
                w.extend_from_slice(&(0.0625f32 * (1.0 + 0.25 * e_idx as f32)).to_le_bytes());
            }
        }
        (w, row_bytes, gs_lo)
    };
    const POISON_WANT: u32 = 0x7fc0_dead;
    const POISON_GOT: u32 = 0x7fc0_beef;
    const GUARD_WORD: u32 = 0x7fc0_cafe;
    const GUARD_LEN: usize = 64;

    for (cls, &(generic, max_cnt, threads)) in MOE_CLS.iter().enumerate() {
        for wtype in FORMATS {
            for situ in [false, true] {
                if situ && !m5 {
                    continue;
                }
                let spec = moe_sg_kernel_for(cls, wtype, situ, false);
                assert_ne!(spec, generic);
                let k_moe = if situ { E } else { FF };
                let nrows = if situ { 2 * FF } else { E };
                let counts: Vec<usize> = if max_cnt > 64 { vec![65, 100, max_cnt] } else { vec![1, 17, max_cnt] };
                let nexp = counts.len();
                let (wbytes, row_bytes, gs_lo) = make_weights(wtype, nexp * nrows, k_moe, nexp);
                let expert_bytes = nrows * row_bytes;
                let total_as: usize = counts.iter().sum();
                let x_words = (total_as * k_moe).div_ceil(2);
                let tl_off = x_words;
                let ntiles_off = tl_off + nexp * 4;
                let aw_off = ntiles_off + 4;
                let out_off = aw_off + total_as;
                let ldo = if situ { FF } else { E };
                let out_words = (total_as * ldo).div_ceil(2);
                let mut arena = vec![0u32; out_off + out_words + GUARD_LEN];
                for w in arena.iter_mut().take(x_words) {
                    let h0 = 0x3400u32 | (rnd() as u32 & 0x3ff);
                    let h1 = 0x3400u32 | ((rnd() >> 16) as u32 & 0x3ff);
                    *w = h0 | (h1 << 16);
                }
                let mut as0 = 0usize;
                for (ti, &cnt) in counts.iter().enumerate() {
                    arena[tl_off + ti * 4] = ti as u32;
                    arena[tl_off + ti * 4 + 1] = as0 as u32;
                    arena[tl_off + ti * 4 + 2] = cnt as u32;
                    for j in 0..cnt {
                        arena[aw_off + as0 + j] = (0.125f32 + 0.01f32 * j as f32).to_bits();
                    }
                    as0 += cnt;
                }
                arena[ntiles_off] = nexp as u32;
                let col_blocks = if situ { FF / 32 } else { E / 64 };
                let run = |kname: &str, poison: u32, perturb_w: bool| -> Vec<u32> {
                    let mut ar = arena.clone();
                    ar[out_off..out_off + out_words].fill(poison);
                    ar[out_off + out_words..].fill(GUARD_WORD);
                    let mut wb = wbytes.clone();
                    if perturb_w {
                        // the scale of the first block of expert 0's first row: every output of that row moves
                        wb[if wtype == T_NV4 { 0 } else { 1 }] ^= 0x04;
                    }
                    let wbuf = gpu.buffer_with(&wb);
                    let abuf = gpu.buffer_with(unsafe { std::slice::from_raw_parts(ar.as_ptr() as *const u8, ar.len() * 4) });
                    let ma = MoeGemmHArgs {
                        w_lo: 0,
                        w_hi: 0,
                        expert_bytes: expert_bytes as u32,
                        row_bytes: row_bytes as u32,
                        wtype,
                        nrows: nrows as u32,
                        k: k_moe as u32,
                        xh_off: 0,
                        tiles_off: tl_off as u32,
                        ntiles_off: ntiles_off as u32,
                        out_off: out_off as u32,
                        ldo: ldo as u32,
                        situ: situ as u32,
                        aw_off: aw_off as u32,
                        beta: 4.0,
                        lbeta: 25.0,
                        gs_lo: if wtype == T_NV4 { gs_lo } else { 0 },
                        gs_hi: 0,
                        pad0: 0,
                        pad1: 0,
                    };
                    let cb = gpu.cmd();
                    let e = Enc::new(&cb);
                    e.pso(&gpu.pso(kname));
                    e.buf(&wbuf, 0, 0);
                    e.buf(&abuf, 0, 2);
                    e.bytes(&ma, 5);
                    e.dispatch((nexp, col_blocks, 1), threads);
                    e.end();
                    cb.commit();
                    cb.waitUntilCompleted();
                    Engine::assert_cmd_ok(&cb, kname);
                    let ptr = abuf.contents().as_ptr() as *const u32;
                    let out = unsafe { std::slice::from_raw_parts(ptr.add(out_off), out_words).to_vec() };
                    let guard = unsafe { std::slice::from_raw_parts(ptr.add(out_off + out_words), GUARD_LEN) };
                    if m5 {
                        assert!(out.iter().all(|&u| u != poison), "{kname} left a poisoned output word (wtype={wtype} situ={situ})");
                    }
                    assert!(guard.iter().all(|&u| u == GUARD_WORD), "{kname} wrote past its output (wtype={wtype} situ={situ})");
                    out
                };
                let got_poison = if m5 { POISON_GOT } else { POISON_WANT };
                let want = run(generic, POISON_WANT, false);
                let got = run(spec, got_poison, false);
                assert_eq!(got, want, "{spec} differs from {generic} (wtype={wtype} situ={situ})");
                let sab = run(spec, got_poison, true);
                assert_ne!(sab, want, "sabotage: a changed weight scale must change {spec}'s output (wtype={wtype})");
            }
        }
    }
}

/// GPU exactness of the fp16 prefill path's NV4 unpack (`deq16`): every weight the kernel stages equals the value read
/// byte by byte on the CPU, fp4 code times e4m3 scale (exact in half), for random blocks covering all 16 codes, both
/// halves of a block, scale bytes of every exponent and sign, and blocks that are only 2-byte aligned (a block is 18
/// bytes). One-hot inputs make the dense GEMM's float output the staged weight itself, so the test runs on any Metal 4
/// GPU. Chad's check in chadlyb/erisinky 36c497fb ("an exact table read byte by byte").
#[test]
#[ignore = "requires a Metal 4 GPU"]
fn prefill_nv4_unpack_matches_the_byte_table() {
    use objc2_metal::{MTLBuffer, MTLCommandBuffer};
    let src = format!("{}\n{}", include_str!("../kernels.metal"), include_str!("../prefill.metal"));
    let gpu = Gpu::new_with_lang(&src, &["k_gemm_sg4"], true);
    let seed = std::cell::Cell::new(0xbb67_ae85_84ca_a73bu64);
    let rnd = || {
        let mut x = seed.get();
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        seed.set(x);
        x
    };
    // FP4 (E2M1): sign, then 0, 0.5, 1, 1.5, 2, 3, 4, 6
    let fp4 = |n: u8| -> f32 {
        let m = [0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][(n & 7) as usize];
        if n & 8 != 0 { -m } else { m }
    };
    // E4M3 (bias 7): sign, 4 exponent bits, 3 mantissa bits; exponent 0 is subnormal. Exponent 15 is read as a number,
    // as the kernel reads it.
    let e4m3 = |b: u8| -> f32 {
        let (e, m) = (((b >> 3) & 15) as i32, (b & 7) as f32);
        let v = if e == 0 { m / 8.0 * 2f32.powi(-6) } else { (1.0 + m / 8.0) * 2f32.powi(e - 7) };
        if b & 0x80 != 0 { -v } else { v }
    };
    const K: usize = 64;
    const ROWS: usize = 64;
    const T: usize = 64;
    const ROW_BYTES: usize = K / 32 * 18;
    const GUARD_WORD: u32 = 0x7fc0_cafe;
    const POISON: u32 = 0x7fc0_dead;
    let x_words = T * K / 2;
    let (mut codes_seen, mut exps_seen) = ([false; 16], [false; 32]);
    for round in 0..24 {
        let mut w: Vec<u8> = (0..ROWS * ROW_BYTES).map(|_| rnd() as u8).collect();
        if round == 0 {
            // every scale byte once, in both halves of a block
            for (i, blk) in w.chunks_mut(18).enumerate() {
                blk[0] = i as u8;
                blk[1] = (255 - i) as u8;
            }
        }
        let mut arena = vec![0u32; x_words + T * ROWS + 64];
        for t in 0..T {
            // X[t][k] = 1.0 (half 0x3c00) at k = t
            arena[(t * K + t) / 2] |= 0x3c00 << (16 * ((t * K + t) % 2));
        }
        arena[x_words..x_words + T * ROWS].fill(POISON);
        arena[x_words + T * ROWS..].fill(GUARD_WORD);
        let wbuf = gpu.buffer_with(&w);
        let abuf = gpu.buffer_with(unsafe { std::slice::from_raw_parts(arena.as_ptr() as *const u8, arena.len() * 4) });
        let mut ga = GemmHArgs { nseg: 1, t: T as u32, ..Default::default() };
        ga.seg[0] = HSeg {
            w_lo: 0,
            w_hi: 0,
            row_bytes: ROW_BYTES as u32,
            wtype: T_NV4,
            nrows: ROWS as u32,
            k: K as u32,
            tile_start: 0,
            xh_off: 0,
            out_off: x_words as u32,
            ldo: ROWS as u32,
            wsrc: 0,
            hout: 0,
        };
        let cb = gpu.cmd();
        let e = Enc::new(&cb);
        e.pso(&gpu.pso("k_gemm_sg4"));
        e.buf(&wbuf, 0, 0);
        e.buf(&wbuf, 0, 1);
        e.buf(&abuf, 0, 2);
        e.bytes(&ga, 5);
        e.dispatch((1, ROWS / 64, 1), 128);
        e.end();
        cb.commit();
        cb.waitUntilCompleted();
        Engine::assert_cmd_ok(&cb, "k_gemm_sg4");
        let ptr = abuf.contents().as_ptr() as *const u32;
        let out = unsafe { std::slice::from_raw_parts(ptr.add(x_words), T * ROWS) };
        let guard = unsafe { std::slice::from_raw_parts(ptr.add(x_words + T * ROWS), 64) };
        assert!(guard.iter().all(|&u| u == GUARD_WORD), "k_gemm_sg4 wrote past its output");
        for r in 0..ROWS {
            for k in 0..K {
                let blk = &w[r * ROW_BYTES + (k / 32) * 18..][..18];
                let (hp, j) = ((k % 32) / 16, k % 16);
                let code = if hp == 1 { blk[2 + j] >> 4 } else { blk[2 + j] & 15 };
                let want = fp4(code) * e4m3(blk[hp]);
                // the product is exact in half, so the staged half is the value itself
                assert_eq!(crate::blocks::f16_bits_to_f32(crate::blocks::f32_to_f16_bits(want)), want);
                let got = out[k * ROWS + r];
                assert_ne!(got, POISON, "row {r} weight {k} was not written (round {round})");
                assert!(
                    f32::from_bits(got) == want,
                    "NV4 weight (row {r}, k {k}, round {round}): code {code:#x} scale {:#04x} staged as {} ({got:#010x}), the bytes say {want}",
                    blk[hp],
                    f32::from_bits(got)
                );
                codes_seen[code as usize] = true;
                exps_seen[(blk[hp] >> 3) as usize] = true;
            }
        }
    }
    assert!(codes_seen.iter().all(|&s| s) && exps_seen.iter().all(|&s| s), "the test must cover every code and scale exponent");
}

#[test]
fn kv8_tc_prefill_shader_staging_and_arith_knobs_invariants() {
    use crate::blocks::PrefillArithMode;

    for use_mpp in [false, true] {
        for hgemm in [false, true] {
            for exact in [false, true] {
                for no_tc_attn in [false, true] {
                    let eff_hgemm = use_mpp && hgemm;
                    let want_tc = eff_hgemm && !exact && !no_tc_attn;
                    assert_eq!(prefill_tc_attn(eff_hgemm, exact, no_tc_attn), want_tc);
                    let want_mode = if !use_mpp {
                        PrefillArithMode::Metal3SimdF32
                    } else if !eff_hgemm {
                        PrefillArithMode::MppTensorF32Simd
                    } else if want_tc {
                        PrefillArithMode::MppHalfTensorCore
                    } else {
                        PrefillArithMode::MppHalfSimd
                    };
                    assert_eq!(Engine::prefill_arith_mode_from_parts(use_mpp, hgemm, exact, no_tc_attn), want_mode);
                }
            }
        }
    }

    let prefill_src = include_str!("../prefill.metal");
    let slice_kernel = |kname: &str| -> &str {
        let anchor = format!("kernel void {kname}(");
        let idx = prefill_src.find(&anchor).expect("kernel must exist in prefill.metal");
        let rest = &prefill_src[idx..];
        let end = rest[1..].find("\nkernel void ").map_or(rest.len(), |p| p + 1);
        &rest[..end]
    };
    for kname in ["k_attn_tc_fixed_blk", "k_attn_tc_fixed_b"] {
        let ksrc = slice_kernel(kname);
        assert!(
            !ksrc.contains("(void) PB; (void) A;"),
            "{kname} must not compile to an empty #ifdef KV8 no-op stub"
        );
        assert!(
            ksrc.contains("tc_kv8_scores(") && ksrc.contains("tc_interior_bounds("),
            "{kname} must dispatch direct-int8 tc_kv8_scores and universal tc_interior_bounds"
        );
    }
    // every tensor-core decode kernel has a real KV8 path (no `#ifdef KV8` no-op stub), so `INK_TC_ATTN_DEC` holds under `--kv8`
    for dec_k in ["k_attn_tc_dec", "k_attn_tc_dec_solo", "k_attn_tc_grp_dec", "k_attn_tc_sparse_dec"] {
        let ksrc = slice_kernel(dec_k);
        assert!(!ksrc.contains("(void) PB; (void) A;"), "decode kernel {dec_k} must not compile to an empty KV8 stub");
        assert!(ksrc.contains("defined(KV8)") || ksrc.contains("#ifdef KV8"), "decode kernel {dec_k} must carry a KV8 path");
    }
    for staged in ["k_attn_tc_dec", "k_attn_tc_sparse_dec"] {
        assert!(slice_kernel(staged).contains("tc_kv8_deq4("), "{staged} must stage KV8 rows through tc_kv8_deq4");
    }
    for direct in ["k_attn_tc_dec_solo", "k_attn_tc_grp_dec"] {
        assert!(
            slice_kernel(direct).contains("tensor((device kv_t *) KV0"),
            "{direct} must feed int8 K/V straight into matmul2d"
        );
    }
    // KV8 solo decode: the 3 GQA heads are the rows of one 8-row tile per K/V tile, one simdgroup per threadgroup
    let solo = slice_kernel("k_attn_tc_dec_solo");
    assert!(
        solo.contains("TC_DEC_ROWS, TC_ATT_AK, HD") && solo.contains("TC_DEC_ROWS, HD, TC_ATT_AK"),
        "KV8 k_attn_tc_dec_solo must run its 3 heads as the rows of one TC_DEC_ROWS-high tile"
    );
    assert_eq!(crate::engine::tc_dec_solo_threads(true), 32, "KV8 k_attn_tc_dec_solo is one simdgroup");
    assert_eq!(crate::engine::tc_dec_solo_threads(false), 96, "FP16/KV4 k_attn_tc_dec_solo is one simdgroup per head");
    // the decode gate has no cache-format input: INK_TC_ATTN_DEC reaches the tensor-core decode kernels under --kv8 too
    assert!(fast_paths::tc_decode_attn_gate(true, false, false, None, false).is_on(), "on by default for KV8 and FP16");
    assert!(!fast_paths::tc_decode_attn_gate(true, false, false, Some(false), false).is_on(), "INK_TC_ATTN_DEC=0 opts out");
    assert!(!fast_paths::tc_decode_attn_gate(false, false, false, None, false).is_on());
}

#[test]
#[ignore = "requires Apple M5 Metal 4 tensor-core GPU and local GGUF"]
fn kv8_tc_prefill_matches_scalar_kv8_kl_and_interior_tile_invariants_on_m5() {
    use crate::blocks::{KvMode, PrefillArithMode};
    use crate::poolgate::{Layer3Pool, StepPath};
    use objc2_metal::{MTLBuffer, MTLCommandBuffer, MTLDevice};

    let dev = objc2_metal::MTLCreateSystemDefaultDevice().expect("Metal device required");
    assert!(dev.name().to_string().contains("M5"), "M5 GPU required, got `{}`", dev.name());

    // 1. Verify 0-ULP bit-identity of universal `tc_interior_bounds` fast path vs `TC_KV8_NO_INTERIOR` across FP16, KV8, and KV4.
    let base_src = format!("{}\n{}", include_str!("../kernels.metal"), include_str!("../prefill.metal"));
    let kv8_src = format!("#define KV8 1\n{base_src}");
    let kv4_src = format!("#define KV4 1\n#define KV4_DC_OFF 256u\n{base_src}");
    for (mname, msrc) in [("fp16", base_src.as_str()), ("kv8", kv8_src.as_str()), ("kv4", kv4_src.as_str())] {
        let no_int_src = format!("#define TC_KV8_NO_INTERIOR 1\n{msrc}");
        let g_fast = Gpu::new(msrc, &["k_attn_tc_fixed_b"]);
        let g_ref = Gpu::new(&no_int_src, &["k_attn_tc_fixed_b"]);
        let pos0 = 2050usize;
        let nrows = 17usize;
        let total_keys = pos0 + nrows;
        let cap = total_keys.div_ceil(64) * 64;
        let nsplit = fixed_attn_nsplit(false, total_keys);
        let row_b = match mname {
            "kv4" => 66,
            "kv8" => 128,
            _ => 256,
        };
        let kv_bytes: Vec<u8> = (0..2 * NKV * cap * row_b).map(|i| ((i * 37 + 11) & 0x7f) as u8).collect();
        let pb_bytes = vec![0u8; 4096 + EXT * NREL * 4];
        let q_words = (nrows * NH * HD).div_ceil(2);
        let r_words = nrows * NH * NREL;
        let sink_words = nrows * NH;
        let part_words = nrows * NH * nsplit * (HD + 2);
        let mut act_words = vec![0x3800_3800u32; q_words + r_words + sink_words + part_words + 64];
        for w in &mut act_words[q_words + r_words..q_words + r_words + sink_words] {
            *w = 1.0f32.to_bits();
        }
        let run_one = |g: &Gpu| -> Vec<u32> {
            let kv_b = g.buffer_with(&kv_bytes);
            let pb_b = g.buffer_with(&pb_bytes);
            let act_b = g.buffer_with(unsafe {
                std::slice::from_raw_parts(act_words.as_ptr().cast::<u8>(), act_words.len() * 4)
            });
            let args = PreparedAttnArgs {
                pos0: pos0 as u32,
                window: 0,
                cap: cap as u32,
                idx0: 0,
                k_base: 0,
                v_base: if mname == "kv4" { (NKV * cap) as u32 } else { (NKV * cap * HD) as u32 },
                q_off: 0,
                r_off: q_words as u32,
                sink_off: (q_words + r_words) as u32,
                gate_off: 0,
                out_off: 0,
                relbias_w: 4096,
                part_off: (q_words + r_words + sink_words) as u32,
                kps: 256,
                nsplit: nsplit as u32,
                half_io: 1,
                ring: 0,
                full_budget: 0,
                kv4_slot: 0,
                tg_rows: TC_ATT_TG_ROWS as u32,
                nrows: nrows as u32,
                pad: [0; 3],
            };
            let cb = g.cmd();
            let e = Enc::new(&cb);
            e.buf(&pb_b, 0, 1);
            e.buf(&act_b, 0, 2);
            e.buf(&kv_b, 0, 3);
            e.pso(&g.pso("k_attn_tc_fixed_b"));
            e.bytes(&args, 5);
            e.dispatch(tc_attn_dispatch_grid(mname == "kv4", nsplit, nrows, TC_ATT_TG_ROWS), 96);
            e.end();
            cb.commit();
            cb.waitUntilCompleted();
            Engine::assert_cmd_ok(&cb, mname);
            unsafe {
                std::slice::from_raw_parts(
                    act_b.contents().as_ptr().cast::<u32>().add(q_words + r_words + sink_words),
                    part_words,
                )
                .to_vec()
            }
        };
        assert_eq!(run_one(&g_fast), run_one(&g_ref), "interior-tile fast path must be 0-ULP identical in {mname}");
    }

    // 2. End-to-end real-model `--kv8` tensor-core vs `INK_NO_TC_ATTN=1` scalar KL & Layer 2/3 0-ULP parity.
    let model = std::env::var("INKY_TEST_MODEL").unwrap_or_else(|_| crate::default_model());
    let ctx = 2304usize;
    let eng = Engine::prepare_model(&model, ctx, LaneStore::Pooled)
        .and_then(|p| p.into_engine_mode(KvMode::Kv8, ctx))
        .expect("load model in Kv8 mode");
    eng.ensure_batch(eng.chunk);
    assert_eq!(eng.prefill_arith_mode(), PrefillArithMode::MppHalfTensorCore);
    let tk = crate::tokenizer::Tokenizer::load(&eng.g);
    let base_toks = tk.encode(
        "Explain how unified memory bandwidth and matrix coprocessors interact during transformer prefill. ",
        true,
    );
    let mut prompt = Vec::with_capacity(2100);
    while prompt.len() < 2060 {
        prompt.extend_from_slice(&base_toks);
    }
    prompt.truncate(2060);

    let tc_l3_logits = {
        let pool = Layer3Pool::new(&eng, 1);
        let l = pool.new_lane(&prompt, ctx);
        pool.prefill(&[(l, 0, prompt.len())]);
        pool.logits(0)
    };
    let tc_l2_logits = {
        let eng_l2 = Engine::prepare_model(&model, ctx, LaneStore::Contiguous)
            .and_then(|p| p.into_engine_mode(KvMode::Kv8, ctx))
            .expect("load L2 Kv8");
        eng_l2.ensure_batch(eng_l2.chunk);
        let lane = Lane::new(&eng_l2);
        let run = eng_l2.on(&lane);
        run.reserve(ctx, false);
        run.reset();
        run.set_tokens(0, &prompt);
        let cb = eng_l2.gpu.cmd();
        run.encode_prefill(&cb, 0, prompt.len(), true, false);
        cb.commit();
        cb.waitUntilCompleted();
        let lg = eng_l2.logits().to_vec();
        lg
    };
    assert_eq!(tc_l3_logits.len(), tc_l2_logits.len());
    for (i, (&a, &b)) in tc_l3_logits.iter().zip(tc_l2_logits.iter()).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "KV8 TC Layer 3 != Layer 2 at vocab idx {i}");
    }

    let sc_logits = {
        let _simd = crate::engine::NoTcAttnScope::set();
        assert_eq!(eng.prefill_arith_mode(), PrefillArithMode::MppHalfSimd);
        let pool = Layer3Pool::new(&eng, 1);
        let l = pool.new_lane(&prompt, ctx);
        pool.prefill(&[(l, 0, prompt.len())]);
        pool.logits(0)
    };

    let softmax = |lg: &[f32]| -> (usize, Vec<f64>) {
        let mut best_i = 0usize;
        let mut mx = f32::NEG_INFINITY;
        for (i, &v) in lg.iter().enumerate() {
            if v > mx {
                mx = v;
                best_i = i;
            }
        }
        let mut exps: Vec<f64> = lg.iter().map(|&v| ((v - mx) as f64).exp()).collect();
        let sum: f64 = exps.iter().sum();
        for p in &mut exps {
            *p /= sum;
        }
        (best_i, exps)
    };
    let (top_tc, p_tc) = softmax(&tc_l3_logits);
    let (top_sc, p_sc) = softmax(&sc_logits);
    let kl: f64 = p_sc
        .iter()
        .zip(p_tc.iter())
        .filter(|(&ps, _)| ps > 1e-12)
        .map(|(&ps, &pt)| ps * (ps / pt.max(1e-30)).ln())
        .sum();
    assert_eq!(top_tc, top_sc, "KV8 TC vs scalar top-1 mismatch ({top_tc} vs {top_sc}, kl={kl})");
    assert!(kl < 1e-4, "KV8 TC vs scalar KL {kl} >= 1e-4");
}

/// Measurement, not a gate: what reusing decode-written K/V costs under `--kv8` (the approximate reply-end start
/// `--kv-stitch` binds). Turn 1 is a long code prompt and a greedy reply; turn 2 appends a user message. Three lanes
/// then run turn 2's generation, all teacher-forced on the cold lane's greedy tokens:
/// - cold: turn 2's whole prompt prefilled from position 0 (the reference),
/// - exact reuse: turn 1's prompt prefilled, then the reply and the new message prefilled (what an exact start gives),
/// - approximate reuse: turn 1's prompt prefilled, the reply decoded token by token (as it was served), then the new
///   message prefilled (what the decode-written reply-end start gives).
/// Prints per-step KL(cold || lane) and top-1 agreement. `INK_REUSE_T1` sets turn 1's prompt length (default 2,000;
/// above 65,536 sparse decode is active, with the serve defaults topk 128, anchors 16), `INK_REUSE_KV8=0` runs fp16.
#[test]
#[ignore = "requires local Inkling-2-Mini GGUF model on Metal GPU; prints a measurement"]
fn kv8_decode_written_reuse_kl_against_cold() {
    let model = std::env::var("INKY_TEST_MODEL").unwrap_or_else(|_| crate::default_model());
    assert!(std::path::Path::new(&model).exists(), "model not found at {model}");
    let t1_len: usize = std::env::var("INK_REUSE_T1").ok().and_then(|v| v.parse().ok()).unwrap_or(2_000);
    let kv8 = std::env::var("INK_REUSE_KV8").map(|v| v != "0").unwrap_or(true);
    let (n_reply, n_gen) = (96usize, 64usize);
    let prev_kv8 = KV8.swap(kv8, std::sync::atomic::Ordering::Relaxed);
    let prev_kv4 = KV4.swap(false, std::sync::atomic::Ordering::Relaxed);
    let ctx = (t1_len + 1024).next_multiple_of(1024);
    let eng = Engine::load(&model, ctx);
    KV8.store(prev_kv8, std::sync::atomic::Ordering::Relaxed);
    KV4.store(prev_kv4, std::sync::atomic::Ordering::Relaxed);
    assert_eq!(eng.kv8, kv8);
    eng.set_sparse_topk(Some(128));
    eng.set_sparse_anchors(16);
    eng.set_sparse_min_ctx(SPARSE_DEFAULT_MIN_CTX);
    eng.ensure_batch(eng.chunk);
    eng.ensure_dbatch(1);
    let tk = crate::tokenizer::Tokenizer::load(&eng.g);
    let enc = |s: &str| tk.encode(s, true);

    // Turn 1: varied real text (this crate's own source), cut to `t1_len` tokens.
    let mut code = String::new();
    for f in ["src/engine.rs", "src/serve.rs", "src/serve/block_cache.rs", "src/main.rs", "src/blocks.rs"] {
        code.push_str(&std::fs::read_to_string(f).expect("read source"));
    }
    let head = enc("<|message_system|><|content_text|>You are a careful code reviewer.<|end_message|><|message_user|><|content_text|>");
    let tail = enc("\n\nExplain in detail what the code above does, function by function.<|end_message|><|message_model|><|content_text|>");
    let mut body = tk.encode(&code, false);
    body.truncate(t1_len - head.len() - tail.len());
    let turn1: Vec<u32> = [head, body, tail].concat();
    let stops = [tk.eos, enc("<|content_model_end_sampling|>")[0], enc("<|end_message|>")[0]];

    let prefill = |lane: &Lane, toks: &[u32], from: usize| {
        let run = eng.on(lane);
        run.set_tokens(from, &toks[from..]);
        let mut p = from;
        while p < toks.len() {
            let c = eng.chunk.min(toks.len() - p);
            let cb = eng.gpu.cmd();
            eng.encode_spans(&cb, &[Span { lane, p0: p, t: c }], p + c == toks.len(), false);
            cb.commit();
            cb.waitUntilCompleted();
            p += c;
        }
        eng.logits().to_vec()
    };
    let decode = |lane: &Lane, pos: usize, tok: u32| -> Vec<f32> {
        eng.on(lane).set_tokens(pos, &[tok]);
        let cb = eng.gpu.cmd();
        eng.encode_decode(&cb, &[Span { lane, p0: pos, t: 1 }], true, false);
        cb.commit();
        cb.waitUntilCompleted();
        eng.span_logits(0).to_vec()
    };
    let argmax = |v: &[f32]| crate::sampler::checked_argmax(v).unwrap();
    let new_lane = |n: usize| {
        let lane = Lane::new(&eng);
        eng.on(&lane).reserve(n, true);
        lane
    };
    let total = turn1.len() + n_reply + 64 + n_gen + 8;

    // Approximate lane: turn 1 as served (prefill, then decode the reply greedily).
    let approx = new_lane(total);
    let mut lg = prefill(&approx, &turn1, 0);
    let mut reply = Vec::new();
    let mut pos = turn1.len();
    loop {
        let tok = argmax(&lg) as u32;
        reply.push(tok);
        if reply.len() == n_reply || stops.contains(&tok) {
            break;
        }
        lg = decode(&approx, pos, tok);
        pos += 1;
    }
    // `pos` now holds the last reply token, sampled and not yet written.
    let mut turn2 = turn1.clone();
    turn2.extend_from_slice(&reply);
    turn2.extend(enc("<|end_message|><|message_user|><|content_text|>Now list three concrete bugs or risks in that code and how to fix each.<|end_message|><|message_model|><|content_text|>"));
    eprintln!("[reuse] kv8={kv8} turn1={} reply={} (decode-written {}) turn2={}", turn1.len(), reply.len(), pos - turn1.len(), turn2.len());

    let cold = new_lane(total);
    let exact = new_lane(total);
    let lg_cold0 = prefill(&cold, &turn2, 0);
    prefill(&exact, &turn1, 0);
    let lg_exact0 = prefill(&exact, &turn2, turn1.len());
    let lg_approx0 = prefill(&approx, &turn2, pos);

    // The reply rows themselves on full layers: decode-written (approx) against prefill-written (exact).
    if kv8 {
        let full_passes: std::collections::BTreeSet<usize> =
            eng.slot_kind.iter().filter(|k| !k.0).map(|k| k.1).collect();
        let (ka, ke) = (approx.kv_full.borrow(), exact.kv_full.borrow());
        let cap = approx.full_cap.get();
        assert_eq!(cap, exact.full_cap.get());
        let (ba, be) = unsafe {
            (
                std::slice::from_raw_parts(ka.contents().as_ptr() as *const u8, ka.length()),
                std::slice::from_raw_parts(ke.contents().as_ptr() as *const u8, ke.length()),
            )
        };
        let (mut rows, mut rows_diff, mut code_diff, mut vals, mut vals_diff, mut max_rel) = (0, 0, 0, 0, 0, 0.0f32);
        let mut by_pass = Vec::new();
        let mut big = 0usize;
        let mut rel_sum = 0.0f64;
        for &i in &full_passes {
            let before = vals_diff;
            for g in 0..NKV {
                let off = (((i * 2) * NKV + g) * cap + turn1.len() - 1) * HD;
                assert_eq!(&ba[off..off + HD], &be[off..off + HD], "prompt rows are prefill-written on both lanes");
            }
            for plane in 0..2 {
                for g in 0..NKV {
                    for p in turn1.len()..pos {
                        let off = (((i * 2 + plane) * NKV + g) * cap + p) * HD;
                        let (ra, re) = (&ba[off..off + HD], &be[off..off + HD]);
                        let (sa, se) = (crate::blocks::kv8_vscale_cpu(ra), crate::blocks::kv8_vscale_cpu(re));
                        rows += 1;
                        rows_diff += usize::from(ra != re);
                        code_diff += usize::from(sa != se);
                        let mx = re.iter().map(|&b| (b as i8 as f32 * se).abs()).fold(0.0f32, f32::max).max(1e-12);
                        for (&a, &b) in ra.iter().zip(re) {
                            vals += 1;
                            vals_diff += usize::from(a != b);
                            let rel = (a as i8 as f32 * sa - b as i8 as f32 * se).abs() / mx;
                            max_rel = max_rel.max(rel);
                            rel_sum += rel as f64;
                            big += usize::from(rel > 0.05);
                        }
                    }
                }
            }
            by_pass.push(format!("{i}:{:.0}%", 100.0 * (vals_diff - before) as f64 / (2 * NKV * (pos - turn1.len()) * HD) as f64));
        }
        eprintln!("[reuse] int8 values differing per full pass: {}; mean |diff| {:.4} of the row max, {big} values off by > 5%", by_pass.join(" "), rel_sum / vals as f64);
        eprintln!(
            "[reuse] decode- vs prefill-written reply rows (full layers): {rows_diff}/{rows} rows differ, {code_diff} scale codes differ, {vals_diff}/{vals} int8 values differ ({:.1}%), max |diff| {:.3} of the row's max",
            100.0 * vals_diff as f64 / vals as f64,
            max_rel
        );
    }

    let kl = |p: &[f32], q: &[f32]| -> f64 {
        let sc = eng.softcap as f64;
        let cap = |x: f32| if sc > 0.0 { sc * (x as f64 / sc).tanh() } else { x as f64 };
        let lse = |v: &[f32]| {
            let m = v.iter().map(|&x| cap(x)).fold(f64::NEG_INFINITY, f64::max);
            m + v.iter().map(|&x| (cap(x) - m).exp()).sum::<f64>().ln()
        };
        let (lp, lq) = (lse(p), lse(q));
        p.iter().zip(q).map(|(&a, &b)| { let la = cap(a) - lp; la.exp() * (la - (cap(b) - lq)) }).sum::<f64>().max(0.0)
    };
    let (mut kl_e, mut kl_a) = (Vec::new(), Vec::new());
    let (mut top_e, mut top_a) = (0usize, 0usize);
    let (mut lc, mut le, mut la) = (lg_cold0, lg_exact0, lg_approx0);
    let mut p = turn2.len();
    let mut cold_logits = Vec::new();
    let mut forced = Vec::new();
    for step in 0..n_gen {
        let want = argmax(&lc);
        cold_logits.push(lc.clone());
        forced.push(want);
        kl_e.push(kl(&lc, &le));
        kl_a.push(kl(&lc, &la));
        top_e += usize::from(argmax(&le) == want);
        top_a += usize::from(argmax(&la) == want);
        if step + 1 == n_gen {
            break;
        }
        let t = want as u32;
        lc = decode(&cold, p, t);
        le = decode(&exact, p, t);
        la = decode(&approx, p, t);
        p += 1;
    }
    let stats = |v: &[f64]| (v.iter().cloned().fold(0.0, f64::max), v.iter().sum::<f64>() / v.len() as f64, v[0]);
    let (we, me, fe) = stats(&kl_e);
    let (wa, ma, fa) = stats(&kl_a);
    eprintln!("[reuse] exact-reuse  vs cold: KL worst {we:.3e} mean {me:.3e} first {fe:.3e}, top-1 {top_e}/{n_gen}");
    eprintln!("[reuse] approx-reuse vs cold: KL worst {wa:.3e} mean {ma:.3e} first {fa:.3e}, top-1 {top_a}/{n_gen}");
    assert!(kl_a.iter().chain(&kl_e).all(|k| k.is_finite()));

    // Scale: what the 8-bit cache itself costs, as KL(fp16 cold || kv8 cold) on the same forced tokens.
    if kv8 && std::env::var_os("INK_REUSE_FP16_REF").is_some() {
        let prev = KV8.swap(false, std::sync::atomic::Ordering::Relaxed);
        let e16 = Engine::load(&model, ctx);
        KV8.store(prev, std::sync::atomic::Ordering::Relaxed);
        e16.set_sparse_topk(Some(128));
        e16.set_sparse_anchors(16);
        e16.set_sparse_min_ctx(SPARSE_DEFAULT_MIN_CTX);
        e16.ensure_batch(e16.chunk);
        e16.ensure_dbatch(1);
        let lane = Lane::new(&e16);
        let run = e16.on(&lane);
        run.reserve(total, true);
        run.set_tokens(0, &turn2);
        let mut p = 0;
        while p < turn2.len() {
            let c = e16.chunk.min(turn2.len() - p);
            let cb = e16.gpu.cmd();
            e16.encode_spans(&cb, &[Span { lane: &lane, p0: p, t: c }], p + c == turn2.len(), false);
            cb.commit();
            cb.waitUntilCompleted();
            p += c;
        }
        let mut l16 = e16.logits().to_vec();
        let (mut ks, mut top) = (Vec::new(), 0usize);
        for step in 0..n_gen {
            ks.push(kl(&l16, &cold_logits[step]));
            top += usize::from(argmax(&l16) == forced[step]);
            if step + 1 == n_gen {
                break;
            }
            run.set_tokens(p, &[forced[step]]);
            let cb = e16.gpu.cmd();
            e16.encode_decode(&cb, &[Span { lane: &lane, p0: p, t: 1 }], true, false);
            cb.commit();
            cb.waitUntilCompleted();
            l16 = e16.span_logits(0).to_vec();
            p += 1;
        }
        let (w, m, f) = stats(&ks);
        eprintln!("[reuse] kv8 cold vs fp16 cold:  KL worst {w:.3e} mean {m:.3e} first {f:.3e}, top-1 {top}/{n_gen}");
    }
}

/// The multi-span tail trim keeps each long span's last `TAIL_ROWS` rows and every row of a short one, packed in
/// span order; one span, or no span long enough to trim, takes no plan.
#[test]
fn tail_plan_keeps_each_spans_tail_in_compact_rows() {
    use fast_paths::{TAIL_MIN_T, TAIL_ROWS};
    assert_eq!(TailPlan::new(&[]), None);
    assert_eq!(TailPlan::new(&[4096]), None, "one span trims in place");
    assert_eq!(TailPlan::new(&[1, 7, 16, 1]), None, "nothing longer than TAIL_MIN_T");
    assert_eq!(TailPlan::new(&vec![17; MAX_SPANS + 1]), None, "more spans than one copy table holds");
    let lens = [31, 1, 23, 7, 17, 1, 29, TAIL_MIN_T, TAIL_MIN_T + 1];
    let p = TailPlan::new(&lens).expect("long spans trim");
    let mut c0 = 0;
    for (s, &t) in p.spans.iter().zip(&lens) {
        let rows = if t > TAIL_MIN_T { TAIL_ROWS } else { t };
        assert_eq!(*s, TailSpan { ts: t - rows, rows, c0 }, "t={t}");
        // the conv-state update reads the last three rows: a trimmed span keeps at least three
        assert!(s.rows == t || s.rows >= 3);
        c0 += rows;
    }
    assert_eq!(p.n, c0);
    assert!(p.n < lens.iter().sum::<usize>());
    let p = TailPlan::new(&vec![TAIL_MIN_T + 1; MAX_SPANS]).expect("a full batch");
    assert_eq!(p.n, MAX_SPANS * TAIL_ROWS);
}

/// The gather table maps each span's batch rows `row0 + ts ..` to its compact rows `c0 ..`; the scatter table is its
/// mirror, so a gather followed by a scatter puts every kept row back where it was.
#[test]
fn tail_plan_copy_tables_mirror_each_other() {
    let lens = [40usize, 3, 100, 1];
    let row0: Vec<usize> = lens.iter().scan(0, |r, &t| Some(std::mem::replace(r, *r + t))).collect();
    let p = TailPlan::new(&lens).unwrap();
    let g = p.copy_table(&row0, true);
    let s = p.copy_table(&row0, false);
    let rc = |src_row, dst_row, rows| RowCopySpan { src_row, dst_row, rows, pad: 0 };
    assert_eq!(g, vec![rc(32, 0, 8), rc(40, 8, 3), rc(135, 11, 8), rc(143, 19, 1)]);
    for (a, b) in g.iter().zip(&s) {
        assert_eq!((a.src_row, a.dst_row, a.rows), (b.dst_row, b.src_row, b.rows));
    }
    // emulate k_rowcopy on a word arena: batch rows are their row index, gather then scatter into a clean batch
    let words = 3usize;
    let t: usize = lens.iter().sum();
    let batch: Vec<u32> = (0..t * words).map(|i| (i / words) as u32).collect();
    let mut compact = vec![u32::MAX; p.n * words];
    for c in &g {
        for r in 0..c.rows as usize {
            for w in 0..words {
                compact[(c.dst_row as usize + r) * words + w] = batch[(c.src_row as usize + r) * words + w];
            }
        }
    }
    let mut back = vec![u32::MAX; t * words];
    for c in &s {
        for r in 0..c.rows as usize {
            for w in 0..words {
                back[(c.dst_row as usize + r) * words + w] = compact[(c.src_row as usize + r) * words + w];
            }
        }
    }
    for (si, sp) in p.spans.iter().enumerate() {
        for r in 0..lens[si] {
            let row = row0[si] + r;
            let want = if r >= sp.ts { row as u32 } else { u32::MAX };
            assert_eq!(back[row * words], want, "span {si} row {r}");
        }
    }
    assert!(compact.iter().all(|&v| v != u32::MAX), "every compact row is written");
}

/// A mixed step's trim layout: the leading one-row decode rows keep their row at compact row `si`, which is their batch
/// row, so the decode kernels (which address row `si`) read and write the compact layout unchanged; the prefill spans
/// follow, each long one keeping its tail and each short one every row. The gather and scatter tables move a decode
/// row onto itself and every prefill tail as in a prefill step; a mixed step with nothing to trim takes no plan.
#[test]
fn mixed_step_tail_plan_keeps_decode_rows_in_place_and_trims_prefill_spans() {
    use fast_paths::{tail_trim_start, TAIL_MIN_T, TAIL_ROWS};
    let row0_of = |lens: &[usize]| -> Vec<usize> { lens.iter().scan(0, |r, &t| Some(std::mem::replace(r, *r + t))).collect() };
    let starts_of = |lens: &[usize]| -> Vec<usize> { lens.iter().map(|&t| tail_trim_start(t)).collect() };
    for n_dec in [1usize, 3, 24] {
        let mut lens = vec![1usize; n_dec];
        lens.extend([40, 3, 100, TAIL_MIN_T, TAIL_MIN_T + 1, 1]);
        let row0 = row0_of(&lens);
        let p = TailPlan::for_step(&lens, &starts_of(&lens), n_dec, &row0).expect("long prefill spans trim");
        for si in 0..n_dec {
            assert_eq!(p.spans[si], TailSpan { ts: 0, rows: 1, c0: si }, "n_dec {n_dec}: decode row {si}");
            assert_eq!(p.spans[si].c0, row0[si], "a decode row's compact row is its batch row");
        }
        let mut c0 = n_dec;
        for (si, &t) in lens.iter().enumerate().skip(n_dec) {
            let rows = if t > TAIL_MIN_T { TAIL_ROWS } else { t };
            assert_eq!(p.spans[si], TailSpan { ts: t - rows, rows, c0 }, "n_dec {n_dec}: prefill span {si} (t {t})");
            c0 += rows;
        }
        assert_eq!(p.n, c0);
        assert_eq!(p.n, n_dec + TAIL_ROWS + 3 + TAIL_ROWS + TAIL_MIN_T + TAIL_ROWS + 1);
        // the tables: decode rows copy onto themselves, prefill tails gather from `row0 + ts` to `c0`
        let g = p.copy_table(&row0, true);
        let sc = p.copy_table(&row0, false);
        assert_eq!(g.len(), lens.len());
        for si in 0..n_dec {
            assert_eq!((g[si].src_row, g[si].dst_row, g[si].rows), (si as u32, si as u32, 1));
            assert_eq!((sc[si].src_row, sc[si].dst_row, sc[si].rows), (si as u32, si as u32, 1));
        }
        for si in n_dec..lens.len() {
            let s = p.spans[si];
            assert_eq!((g[si].src_row, g[si].dst_row, g[si].rows), ((row0[si] + s.ts) as u32, s.c0 as u32, s.rows as u32));
        }
        // emulate k_rowcopy: gather into a clean compact arena, then a decode post-conv that writes compact row `si`
        // (as `k_postconv_state_dec` does), then scatter back: every decode row and every kept prefill row lands on
        // its own batch row
        let t: usize = lens.iter().sum();
        let mut compact = vec![u32::MAX; p.n];
        for c in &g {
            for r in 0..c.rows as usize {
                compact[c.dst_row as usize + r] = (c.src_row as usize + r) as u32;
            }
        }
        for (si, slot) in compact.iter_mut().enumerate().take(n_dec) {
            assert_eq!(*slot, si as u32, "the decode kernels read batch row {si} at compact row {si}");
            *slot = 1_000_000 + si as u32;
        }
        assert!(compact.iter().all(|&v| v != u32::MAX), "every compact row is written");
        let mut back = vec![u32::MAX; t];
        for c in &sc {
            for r in 0..c.rows as usize {
                back[c.dst_row as usize + r] = compact[c.src_row as usize + r];
            }
        }
        for si in 0..n_dec {
            assert_eq!(back[si], 1_000_000 + si as u32, "decode row {si}'s output lands on its batch row");
        }
        for (si, sp) in p.spans.iter().enumerate().skip(n_dec) {
            for r in 0..lens[si] {
                let row = row0[si] + r;
                let want = if r >= sp.ts { row as u32 } else { u32::MAX };
                assert_eq!(back[row], want, "n_dec {n_dec}: span {si} row {r}");
            }
        }
    }
    // a mixed step whose prefill spans are all short: nothing to trim, no plan (the layer runs every row)
    let lens = [1usize, 1, 7, TAIL_MIN_T];
    assert_eq!(TailPlan::for_step(&lens, &starts_of(&lens), 2, &row0_of(&lens)), None);
    // a kept prefix moves a prefill span's start earlier; decode rows are unaffected
    let lens = [1usize, 1, 64];
    let p = TailPlan::for_step(&lens, &[0, 0, 20], 2, &row0_of(&lens)).unwrap();
    assert_eq!(p.spans, vec![TailSpan { ts: 0, rows: 1, c0: 0 }, TailSpan { ts: 0, rows: 1, c0: 1 }, TailSpan { ts: 20, rows: 44, c0: 2 }]);
    assert_eq!(p.n, 46);
    // a prefill step (`n_dec` 0) is `with_starts`
    let lens = [40usize, 3, 100, 1];
    assert_eq!(TailPlan::for_step(&lens, &starts_of(&lens), 0, &row0_of(&lens)), TailPlan::new(&lens));
}

/// The decode rows of a mixed step are its leading one-row spans at batch rows `0..n_dec`; anything else is refused.
#[test]
#[should_panic(expected = "decode row 1 is one row")]
fn mixed_step_tail_plan_refuses_a_decode_row_longer_than_one() {
    let _ = TailPlan::for_step(&[1, 2, 40], &[0, 0, 32], 2, &[0, 1, 3]);
}

#[test]
#[should_panic(expected = "decode row 0 is batch row 0")]
fn mixed_step_tail_plan_refuses_a_decode_row_off_its_batch_row() {
    let _ = TailPlan::for_step(&[1, 40], &[0, 32], 1, &[5, 6]);
}

#[test]
#[should_panic(expected = "decode row 0 is one row, kept whole")]
fn mixed_step_tail_plan_refuses_a_trimmed_decode_row() {
    let _ = TailPlan::for_step(&[1, 40], &[1, 32], 1, &[0, 1]);
}

/// `RowCopyArgs` is inline constants: it matches the shader's layout and fits `setBytes` (4 KiB).
#[test]
fn row_copy_args_match_the_kernel() {
    assert_eq!(std::mem::size_of::<RowCopySpan>(), 16);
    assert_eq!(std::mem::size_of::<RowCopyArgs>(), 32 + 16 * MAX_SPANS);
    assert!(std::mem::size_of::<RowCopyArgs>() <= 4096);
    let src = include_str!("../prefill.metal");
    assert!(src.contains(&format!("RowCopySpan sp[{MAX_SPANS}];")));
    assert!(KERNELS.contains(&"k_rowcopy") && KERNELS_NON_MPP.contains(&"k_rowcopy"));
}

/// The kept rows cover the two width-4 post-convs: the first three compact rows of a trimmed span read the conv state in
/// place of their real predecessors, the attention post-conv passes that to `mid` rows `ts..ts+3`, and the FFN post-conv
/// to output rows `ts..ts+6`. The logits row `t - 1` is exact only when `ts + 6 <= t - 1`, so at least 7 rows are kept
/// (a 6-row plant fails `inky spans --exact` on an M5, a 7-row one passes; review of #270). Every compact scratch array
/// (`msg`, `gain_o`, `inp`: the arena's row count of E f32 words) also holds the widest row gathered into it.
#[test]
fn tail_trim_keeps_enough_rows_and_fits_its_scratch() {
    use fast_paths::{TAIL_MIN_T, TAIL_ROWS};
    const CONV_HISTORY: usize = 3; // k_postconv_b: x[t-3..=t]
    const {
        assert!(TAIL_ROWS > 2 * CONV_HISTORY, "the logits row must be past both post-convs' wrong rows");
        assert!(TAIL_ROWS >= CONV_HISTORY, "the conv-state update reads each span's last three compact rows");
        assert!(TAIL_MIN_T >= TAIL_ROWS, "a trimmed span is longer than the rows it keeps");
    }
    // widest row per scratch array, in 32-bit words: half x (E / 2), half attention output (NH * HD / 2), half q and
    // gate (NH * HD / 2), f32 rel (NH * NREL) and sink (NH), f32 block and layer outputs (E)
    const {
        assert!(E / 2 <= E && NH * HD / 2 <= E && NH * NREL <= E && NH <= E);
    }
}

#[test]
fn mixed_step_kernel_threshold_switches_and_layout_guards() {
    // Amendment 1 kernel-threshold regimes:
    // - pure_dec && t <= 128 -> decode specialized GEMM/MoE (`k_gemm_dec_sg4`/`sg8`, `k_moe_topk_route_dec`).
    // - !pure_dec (mixed step, `M_total = n_dec + T_pf`):
    //   * `t <= 64`: `k_gemm_sg4`, `moe_class_start(t) == 1` (`k_moe_sg4` only).
    //   * `65..=128`: `k_gemm_sg8`, `moe_class_start(t) == 0` (`k_moe_sg8` when expert load > 64).
    //   * `> 128`: `k_gemm_sg8`, `moe_class_start(t) == 0`.
    assert_eq!(moe_class_start(64), 1);
    assert_eq!(moe_class_start(65), 0);
    assert_eq!(moe_class_start(128), 0);
    assert_eq!(moe_class_start(192), 0);

    // Leading `[0..n_dec)` row layout guarantees `row0[si] == si` for every decode span without Metal edits.
    let lens = [1usize, 1, 1, 64, 1, 128];
    let n_dec = 3usize;
    let mut row0 = Vec::with_capacity(lens.len());
    let mut r = 0usize;
    for &len in &lens {
        row0.push(r);
        r += len;
    }
    for (si, &r_off) in row0[..n_dec].iter().enumerate() {
        assert_eq!(r_off, si);
    }
    assert_eq!(row0[n_dec], n_dec);
    assert!(
        Engine::mixed_step_split_dispatch_enabled(),
        "Engine::encode_spans_x / layer_b_ex must enable split decode (0..n_dec) + prefill (n_dec..) dispatch"
    );
}

#[test]
#[ignore = "requires Inkling Q4_K_M model and Metal 4"]
fn mixed_steps_four_controls_row_and_state_parity_across_64_65_128_thresholds_on_m5() {
    use crate::blocks::{BlockIndex, BlockKind, KvMode};
    use crate::serve::block_cache::{approx_twin, LaneBlockState, ServeBlockCache};
    use objc2_metal::MTLCommandBuffer;

    fn max_ulp_and_abs(a: &[f32], b: &[f32]) -> (u32, f32, f64) {
        assert_eq!(a.len(), b.len());
        let mut max_ulp = 0u32;
        let mut max_abs = 0.0f32;
        let mut max_a = f32::NEG_INFINITY;
        let mut max_b = f32::NEG_INFINITY;
        for (&x, &y) in a.iter().zip(b) {
            assert!(x.is_finite() && y.is_finite(), "non-finite logit: {x} vs {y}");
            if x != 0.0 || y != 0.0 {
                max_ulp = max_ulp.max(x.to_bits().abs_diff(y.to_bits()));
            }
            max_abs = max_abs.max((x - y).abs());
            max_a = max_a.max(x);
            max_b = max_b.max(y);
        }
        let mut za = 0.0f64;
        let mut zb = 0.0f64;
        for (&x, &y) in a.iter().zip(b) {
            za += f64::from((x - max_a).exp());
            zb += f64::from((y - max_b).exp());
        }
        let mut kl = 0.0f64;
        for (&x, &y) in a.iter().zip(b) {
            let pa = f64::from((x - max_a).exp()) / za;
            let pb = f64::from((y - max_b).exp()) / zb;
            if pa > 1e-15 {
                kl += pa * (pa / pb.max(1e-30)).ln();
            }
        }
        (max_ulp, max_abs, kl.max(0.0))
    }

    let model = std::env::var("INKY_TEST_MODEL").unwrap_or_else(|_| crate::default_model());
    std::env::set_var("INK_NO_WARM", "1");
    let ctx = 2048usize;

    // `--exact` (fp16 K/V), `--kv4`, and `--kv8` (the served default: v3.0.0's headline runs `--kv8 --kv-stitch`).
    for kv_mode in [KvMode::Fp16, KvMode::Kv4, KvMode::Kv8] {
        let exact_mode = kv_mode == KvMode::Fp16;
        EXACT.store(exact_mode, std::sync::atomic::Ordering::Relaxed);
        KV4.store(kv_mode == KvMode::Kv4, std::sync::atomic::Ordering::Relaxed);
        KV8.store(kv_mode == KvMode::Kv8, std::sync::atomic::Ordering::Relaxed);
        let eng = Engine::prepare_model(&model, ctx, LaneStore::Pooled)
            .expect("prepare Inkling-2-Mini")
            .into_engine_mode(kv_mode, 512)
            .expect("load Inkling-2-Mini");
        if exact_mode {
            eng.set_sparse_topk(None);
        } else {
            eng.set_sparse_anchors(1);
            eng.set_sparse_min_ctx(0);
            eng.set_sparse_topk(Some(4));
        }
        eng.ensure_batch(512);
        eng.ensure_dbatch(8);

        let alloc_range = |eng: &Engine, lane: &Lane, lo_pos: usize, len: usize| {
            let mut pools = eng.block_pool().borrow_mut();
            let mut tbl = lane.block_table().borrow_mut();
            let lo_b = lo_pos / crate::blocks::BLOCK;
            let hi_b = (lo_pos + len - 1) / crate::blocks::BLOCK;
            for b in lo_b..=hi_b {
                let bi = BlockIndex::new(b as u32);
                for kind in [BlockKind::Full, BlockKind::Window] {
                    if tbl.get(kind, bi).unwrap().is_some() {
                        continue;
                    }
                    let pool = pools.of_mut(kind);
                    let s = pool.lowest_free().unwrap_or_else(|| pool.grow().unwrap());
                    let _ = pool.take(s).unwrap();
                    let gen = pool.record(s).unwrap().generation();
                    tbl.fill(pool, bi, s, gen).unwrap();
                }
            }
        };

        // Test across all 3 row thresholds (`M_total = 3 + 2 * pf_chunk + 1`):
        // - `pf_chunk = 28` -> `M_total = 60 <= 64` (`sg4`, `moe_class_start(60) == 1`)
        // - `pf_chunk = 48` -> `M_total = 100` in `65..=128` (`sg8`, `moe_class_start(100) == 0`)
        // - `pf_chunk = 96` -> `M_total = 196 > 128` (`> MAX_SPANS`, `sg8`, `moe_class_start(196) == 0`)
        for pf_chunk in [28usize, 48, 96] {
            // Controls 1, 2, 3, 4 on fresh paired lanes (homogeneous reference vs mixed execution).
            // Allocate `+ 2` extra tokens on prompt-ending lanes so follow-up decode at `next_pos` reads initialized tokens.
            let toks_dec_short: Vec<u32> = (0..140u32).map(|i| 20 + ((i * 13) % 400)).collect();
            let toks_dec_seal: Vec<u32> = (0..140u32).map(|i| 50 + ((i * 19) % 400)).collect();
            let toks_dec_sparse: Vec<u32> = (0..1200u32).map(|i| 80 + ((i * 7) % 400)).collect();
            let toks_pf_mid: Vec<u32> = (0..256u32).map(|i| 110 + ((i * 11) % 400)).collect();
            let toks_pf_end: Vec<u32> = (0..(pf_chunk + 2) as u32).map(|i| 140 + ((i * 23) % 400)).collect();
            let toks_pf_tail: Vec<u32> = (0..131u32).map(|i| 170 + ((i * 29) % 400)).collect();

            // Reference homogeneous lanes:
            let ref_d0 = Lane::new_blocked(&eng, ctx);
            let ref_d1 = Lane::new_blocked(&eng, ctx);
            let ref_d2 = Lane::new_blocked(&eng, ctx);
            let ref_pm = Lane::new_blocked(&eng, ctx);
            let ref_pe = Lane::new_blocked(&eng, ctx);
            let ref_pt = Lane::new_blocked(&eng, ctx);
            // Mixed lanes:
            let mix_d0 = Lane::new_blocked(&eng, ctx);
            let mix_d1 = Lane::new_blocked(&eng, ctx);
            let mix_d2 = Lane::new_blocked(&eng, ctx);
            let mix_pm = Lane::new_blocked(&eng, ctx);
            let mix_pe = Lane::new_blocked(&eng, ctx);
            let mix_pt = Lane::new_blocked(&eng, ctx);

            for (r_lane, m_lane, toks, pre_len) in [
                (&ref_d0, &mix_d0, &toks_dec_short, 64usize),
                (&ref_d1, &mix_d1, &toks_dec_seal, 127usize),   // Control 4: next decode at pos=127 seals [64..128)!
                (&ref_d2, &mix_d2, &toks_dec_sparse, 1088usize), // Control 1: > sparse_ceiling (17 blocks > 1+8+4)!
                (&ref_pt, &mix_pt, &toks_pf_tail, 128usize),     // Control 3: 1-token prefill tail at p0=128, t=1!
            ] {
                for l in [r_lane, m_lane] {
                    eng.on(l).set_tokens(0, toks);
                    alloc_range(&eng, l, 0, pre_len + 2);
                    let mut p = 0usize;
                    while p < pre_len {
                        let step_t = (pre_len - p).min(256);
                        let cb = eng.gpu.cmd();
                        eng.encode_spans(&cb, &[Span { lane: l, p0: p, t: step_t }], false, false);
                        cb.commit();
                        cb.waitUntilCompleted();
                        eng.commit_sketch_updates_for(&cb);
                        p += step_t;
                    }
                }
            }
            for (l, toks, len) in [
                (&ref_pm, &toks_pf_mid, pf_chunk),
                (&mix_pm, &toks_pf_mid, pf_chunk),
                (&ref_pe, &toks_pf_end, pf_chunk),
                (&mix_pe, &toks_pf_end, pf_chunk),
            ] {
                eng.on(l).set_tokens(0, toks);
                alloc_range(&eng, l, 0, len + 2);
            }

            // 1. Run homogeneous reference (`encode_decode` for d0,d1,d2; `encode_spans_logits` for pm,pe,pt):
            let cb_rd = eng.gpu.cmd();
            eng.encode_decode(
                &cb_rd,
                &[
                    Span { lane: &ref_d0, p0: 64, t: 1 },
                    Span { lane: &ref_d1, p0: 127, t: 1 },
                    Span { lane: &ref_d2, p0: 1088, t: 1 },
                ],
                true,
                false,
            );
            cb_rd.commit();
            cb_rd.waitUntilCompleted();
            eng.commit_sketch_updates_for(&cb_rd);
            let want_d0 = eng.span_logits(0).to_vec();
            let want_d1 = eng.span_logits(1).to_vec();
            let want_d2 = eng.span_logits(2).to_vec();

            let cb_rp = eng.gpu.cmd();
            eng.encode_spans_logits(
                &cb_rp,
                &[
                    Span { lane: &ref_pm, p0: 0, t: pf_chunk },
                    Span { lane: &ref_pe, p0: 0, t: pf_chunk },
                    Span { lane: &ref_pt, p0: 128, t: 1 },
                ],
                &[false, true, true],
                false,
            );
            cb_rp.commit();
            cb_rp.waitUntilCompleted();
            eng.commit_sketch_updates_for(&cb_rp);
            let want_pe = eng.span_logits(1).to_vec();
            let want_pt = eng.span_logits(2).to_vec();

            // 2. Run single MIXED step (`n_dec = 3`, `M_total = 3 + 2 * pf_chunk + 1`):
            let mixed_spans = [
                Span { lane: &mix_d0, p0: 64, t: 1 },
                Span { lane: &mix_d1, p0: 127, t: 1 },
                Span { lane: &mix_d2, p0: 1088, t: 1 },
                Span { lane: &mix_pm, p0: 0, t: pf_chunk },
                Span { lane: &mix_pe, p0: 0, t: pf_chunk },
                Span { lane: &mix_pt, p0: 128, t: 1 },
            ];
            let mixed_mask = [true, true, true, false, true, true];
            let cb_m = eng.gpu.cmd();
            eng.encode_mixed_logits(&cb_m, &mixed_spans, 3, &mixed_mask, &[0.0; 3]);
            cb_m.commit();
            cb_m.waitUntilCompleted();
            eng.commit_sketch_updates_for(&cb_m);

            let got_d0 = eng.span_logits(0).to_vec();
            let got_d1 = eng.span_logits(1).to_vec();
            let got_d2 = eng.span_logits(2).to_vec();
            let got_pe = eng.span_logits(4).to_vec();
            let got_pt = eng.span_logits(5).to_vec();

            // K/V written by the step, byte for byte: every block (window and full) the reference and the mixed lane
            // hold over the step's rows. Slots are zeroed when taken, so rows the step did not write match too.
            let kv_bytes_diff = |r_l: &Lane, m_l: &Lane, lo: usize, hi: usize| -> (usize, usize) {
                let pools = eng.block_pool().borrow();
                let (rt, mt) = (r_l.block_table().borrow(), m_l.block_table().borrow());
                let (mut total, mut differ) = (0usize, 0usize);
                for b in lo / crate::blocks::BLOCK..=(hi - 1) / crate::blocks::BLOCK {
                    let bi = BlockIndex::new(b as u32);
                    for kind in [BlockKind::Full, BlockKind::Window] {
                        let (Some(re), Some(me)) = (rt.get(kind, bi).unwrap(), mt.get(kind, bi).unwrap()) else {
                            panic!("block {b} ({kind:?}) missing on one lane");
                        };
                        let pool = pools.of(kind);
                        let (rb, mb) = (pool.slot_bytes(re.slot()).unwrap(), pool.slot_bytes(me.slot()).unwrap());
                        assert_eq!(rb.len(), mb.len());
                        total += rb.len();
                        differ += rb.iter().zip(mb).filter(|(x, y)| x != y).count();
                    }
                }
                (total, differ)
            };
            for (label, r_l, m_l, lo, hi) in [
                ("kv_dec_swa", &ref_d0, &mix_d0, 64usize, 65usize),
                ("kv_dec_seal", &ref_d1, &mix_d1, 127, 128),
                ("kv_dec_sparse", &ref_d2, &mix_d2, 1088, 1089),
                ("kv_pf_mid", &ref_pm, &mix_pm, 0, pf_chunk),
                ("kv_pf_end", &ref_pe, &mix_pe, 0, pf_chunk),
                ("kv_pf_tail1", &ref_pt, &mix_pt, 128, 129),
            ] {
                let (total, differ) = kv_bytes_diff(r_l, m_l, lo, hi);
                eprintln!("[mixed_m5_kv] mode={kv_mode:?} pf_chunk={pf_chunk} {label}: {differ}/{total} K/V bytes differ");
                // Measured on the M5 Pro (2026-12-04): 0 bytes differ in all three modes. The decode rows keep the
                // decode attention kernels and the shared GEMMs are row-independent, so a mixed step writes what the
                // homogeneous steps write.
                assert_eq!(differ, 0, "{label}: K/V must be byte-identical at pf_chunk={pf_chunk} ({kv_mode:?})");
            }

            for (label, want, got) in [
                ("ctrl1_dec_swa", &want_d0, &got_d0),
                ("ctrl1_4_dec_seal", &want_d1, &got_d1),
                ("ctrl1_dec_sparse", &want_d2, &got_d2),
                ("ctrl2_pf_end", &want_pe, &got_pe),
                ("ctrl3_pf_tail1", &want_pt, &got_pt),
            ] {
                let (ulp, max_abs, kl) = max_ulp_and_abs(want, got);
                eprintln!(
                    "[mixed_m5] mode={kv_mode:?} pf_chunk={pf_chunk} {label}: max_ulp={ulp} max_abs={max_abs:.6} kl={kl:.3e}"
                );
                assert_eq!(ulp, 0, "{label} must be 0-ULP bit-identical at pf_chunk={pf_chunk} ({kv_mode:?}): max_abs={max_abs} kl={kl}");
            }

            // Next-turn state parity (`cs` conv state + follow-up decode step on all lanes):
            for (label, r_l, m_l, next_pos) in [
                ("next_d0", &ref_d0, &mix_d0, 65usize),
                ("next_d1", &ref_d1, &mix_d1, 128usize),
                ("next_d2", &ref_d2, &mix_d2, 1089usize),
                ("next_pe", &ref_pe, &mix_pe, pf_chunk),
                ("next_pt", &ref_pt, &mix_pt, 129usize),
            ] {
                let cs_r = eng.on(r_l).get_cs();
                let cs_m = eng.on(m_l).get_cs();
                assert_eq!(cs_r.len(), cs_m.len());
                let (mut cs_max_ulp, mut cs_max_abs) = (0u32, 0.0f32);
                for (&br, &bm) in cs_r.as_chunks::<4>().0.iter().zip(cs_m.as_chunks::<4>().0.iter()) {
                    let xr = f32::from_ne_bytes(br);
                    let xm = f32::from_ne_bytes(bm);
                    assert!(xr.is_finite() && xm.is_finite(), "{label} non-finite cs: {xr} vs {xm}");
                    if xr != 0.0 || xm != 0.0 {
                        cs_max_ulp = cs_max_ulp.max(xr.to_bits().abs_diff(xm.to_bits()));
                    }
                    cs_max_abs = cs_max_abs.max((xr - xm).abs());
                }
                let cb1 = eng.gpu.cmd();
                eng.encode_decode(&cb1, &[Span { lane: r_l, p0: next_pos, t: 1 }], true, false);
                cb1.commit();
                cb1.waitUntilCompleted();
                let n_want = eng.span_logits(0).to_vec();

                let cb2 = eng.gpu.cmd();
                eng.encode_decode(&cb2, &[Span { lane: m_l, p0: next_pos, t: 1 }], true, false);
                cb2.commit();
                cb2.waitUntilCompleted();
                let n_got = eng.span_logits(0).to_vec();
                let (ulp, max_abs, kl) = max_ulp_and_abs(&n_want, &n_got);
                eprintln!(
                    "[mixed_m5_next] mode={kv_mode:?} pf_chunk={pf_chunk} {label}: cs_max_ulp={cs_max_ulp} cs_max_abs={cs_max_abs:.6} lg_max_ulp={ulp} lg_max_abs={max_abs:.6} kl={kl:.3e}"
                );
                assert_eq!(
                    (cs_max_ulp, ulp),
                    (0, 0),
                    "{label} next-turn cs + logits must be 0-ULP bit-identical at pf_chunk={pf_chunk} ({kv_mode:?}): kl={kl} max_abs={max_abs} cs_max_abs={cs_max_abs}"
                );
            }

            let saved_cs = eng.on(&mix_d1).get_cs();
            {
                let mut pools = eng.block_pool().borrow_mut();
                for l in [&ref_d0, &ref_d1, &ref_d2, &ref_pm, &ref_pe, &ref_pt, &mix_d0, &mix_d1, &mix_d2, &mix_pm, &mix_pe, &mix_pt] {
                    l.block_table().borrow_mut().clear_entries(&mut pools).unwrap();
                }
            }

            // Control 4 cache-seal verification: seal_decode_block on 0..n_dec seals 64-tok reply block -> Turn 2 hit_reply_end!
            {
                let mut cache = ServeBlockCache::new();
                cache.set_approx_retain(true);
                let owner = approx_twin("mixed-ctrl4", 1, Some("card-c4"));
                let mut pools = eng.block_pool().borrow_mut();
                let mut tbl = crate::blocks::BlockTable::new(16).unwrap();
                let mut st = LaneBlockState { namespace: 1, owner, ..Default::default() };
                let prompt64: Vec<u32> = toks_dec_seal[..64].to_vec();
                cache.ensure_span_blocks(&mut pools, &mut tbl, 0, 64).unwrap();
                cache.finish_prefill_span(&mut pools, &mut tbl, &mut st, &prompt64, 0, 64, || saved_cs.clone());
                st.stitched_approx = true;
                cache.enter_approx_path(&pools, &tbl, &mut st, &prompt64);
                let mut hist = prompt64;
                for (pos, &tok) in toks_dec_seal.iter().enumerate().take(128).skip(64) {
                    hist.push(tok);
                    cache.ensure_span_blocks(&mut pools, &mut tbl, pos, 1).unwrap();
                    cache.finish_decode_span(&mut pools, &mut tbl, &mut st, pos);
                    cache.seal_decode_block(&mut pools, &tbl, &mut st, &hist, pos, || saved_cs.clone());
                }
                cache.release_lane_with_toks(&mut pools, &mut tbl, &mut st, Some(&hist), false);
                assert_eq!(cache.stats().approx_starts_saved, 1, "Control 4 must retain sealed reply-end start");

                let mut t2 = hist;
                t2.extend_from_slice(&[201, 202, 203, 204]);
                let mut tbl2 = crate::blocks::BlockTable::new(16).unwrap();
                let mut st2 = LaneBlockState { namespace: 1, owner, ..Default::default() };
                let (at, resumed_cs) = cache
                    .match_and_bind(&mut pools, &mut tbl2, &mut st2, &t2)
                    .expect("Control 4 Turn 2 must hit_reply_end at 128");
                assert_eq!(at, 128, "Control 4 Turn 2 must resume from sealed 64-tok reply block at 128");
                assert_eq!(resumed_cs, saved_cs);
                assert_eq!(cache.stats().approx_start_matches, 1);
                cache.release_lane(&mut pools, &mut tbl2, &mut st2);
                cache.shutdown(&mut pools);
            }
        }
    }
    EXACT.store(false, std::sync::atomic::Ordering::Relaxed);
    KV4.store(false, std::sync::atomic::Ordering::Relaxed);
    KV8.store(false, std::sync::atomic::Ordering::Relaxed);
}

/// A prefill span that runs through start-point checkpoints (serve's `step_pf_target`) keeps, inside the step, the conv
/// state a span ending at each checkpoint leaves in `cs` (`keep_span_states`, `k_state_keep` with one prefix). Against the
/// same rows split at the checkpoints into separate steps, in `--exact`, `--kv4` and `--kv8` (the served default),
/// homogeneous and mixed with a decode row: each kept state equals the split's state there byte for byte, the K/V each
/// lane holds is byte-identical, and the logits and state at the end are 0 ULP. Kept prefixes of 1, 2 and 3 rows cover
/// the rows the rule reads from the state before the span; 704 rows the usual body plus tail; one span crosses both an
/// `EVERY` checkpoint and the prompt's.
#[test]
#[ignore = "requires Inkling Q4_K_M model and Metal 4"]
fn prefill_span_through_checkpoint_keeps_the_split_state_bit_for_bit_on_m5() {
    use crate::blocks::{BlockIndex, BlockKind, KvMode};
    use crate::serve::block_cache::{span_checkpoints, StateAt};
    use objc2_metal::MTLCommandBuffer;

    let model = std::env::var("INKY_TEST_MODEL").unwrap_or_else(|_| crate::default_model());
    std::env::set_var("INK_NO_WARM", "1");
    let ctx = 4096usize;
    // (restore point, prompt end, label): each span runs from the restore point to the prompt's end in one step.
    let lanes_spec: [(usize, usize, &str); 5] = [
        (1088, 1800, "body+tail m=704"),
        (1791, 1800, "m=1"),
        (1790, 1800, "m=2"),
        (1789, 1800, "m=3"),
        (1024, 2200, "EVERY 2048 + PROMPT 2176"),
    ];
    let ckpts: Vec<Vec<usize>> = lanes_spec.iter().map(|&(p0, end, _)| span_checkpoints(p0, end - p0, end)).collect();
    assert_eq!(ckpts, vec![vec![1792], vec![1792], vec![1792], vec![1792], vec![2048, 2176]]);
    for kv_mode in [KvMode::Fp16, KvMode::Kv4, KvMode::Kv8] {
        let exact_mode = kv_mode == KvMode::Fp16;
        EXACT.store(exact_mode, std::sync::atomic::Ordering::Relaxed);
        KV4.store(kv_mode == KvMode::Kv4, std::sync::atomic::Ordering::Relaxed);
        KV8.store(kv_mode == KvMode::Kv8, std::sync::atomic::Ordering::Relaxed);
        let eng = Engine::prepare_model(&model, ctx, LaneStore::Pooled)
            .expect("prepare Inkling-2-Mini")
            .into_engine_mode(kv_mode, 2048)
            .expect("load Inkling-2-Mini");
        if exact_mode {
            eng.set_sparse_topk(None);
        } else {
            eng.set_sparse_anchors(1);
            eng.set_sparse_min_ctx(0);
            eng.set_sparse_topk(Some(4));
        }
        eng.ensure_batch(2048);
        eng.ensure_dbatch(8);
        let alloc_range = |lane: &Lane, lo_pos: usize, len: usize| {
            let mut pools = eng.block_pool().borrow_mut();
            let mut tbl = lane.block_table().borrow_mut();
            for b in lo_pos / crate::blocks::BLOCK..=(lo_pos + len - 1) / crate::blocks::BLOCK {
                let bi = BlockIndex::new(b as u32);
                for kind in [BlockKind::Full, BlockKind::Window] {
                    if tbl.get(kind, bi).unwrap().is_some() {
                        continue;
                    }
                    let pool = pools.of_mut(kind);
                    let s = pool.lowest_free().unwrap_or_else(|| pool.grow().unwrap());
                    let _ = pool.take(s).unwrap();
                    let gen = pool.record(s).unwrap().generation();
                    tbl.fill(pool, bi, s, gen).unwrap();
                }
            }
        };
        let run = |cb: &CmdBuf| {
            cb.commit();
            cb.waitUntilCompleted();
            eng.commit_sketch_updates_for(cb);
        };
        let prefill_to = |lane: &Lane, end: usize| {
            let mut p = 0usize;
            while p < end {
                let t = (end - p).min(512);
                let cb = eng.gpu.cmd();
                eng.encode_spans(&cb, &[Span { lane, p0: p, t }], false, false);
                run(&cb);
                p += t;
            }
        };
        let kv_bytes_diff = |r_l: &Lane, m_l: &Lane, hi: usize| -> (usize, usize) {
            let pools = eng.block_pool().borrow();
            let (rt, mt) = (r_l.block_table().borrow(), m_l.block_table().borrow());
            let (mut total, mut differ) = (0usize, 0usize);
            for b in 0..=(hi - 1) / crate::blocks::BLOCK {
                let bi = BlockIndex::new(b as u32);
                for kind in [BlockKind::Full, BlockKind::Window] {
                    let (Some(re), Some(me)) = (rt.get(kind, bi).unwrap(), mt.get(kind, bi).unwrap()) else {
                        panic!("block {b} ({kind:?}) missing on one lane");
                    };
                    let pool = pools.of(kind);
                    let (rb, mb) = (pool.slot_bytes(re.slot()).unwrap(), pool.slot_bytes(me.slot()).unwrap());
                    total += rb.len();
                    differ += rb.iter().zip(mb).filter(|(x, y)| x != y).count();
                }
            }
            (total, differ)
        };
        let ulp = |a: &[f32], b: &[f32]| -> u32 {
            assert_eq!(a.len(), b.len());
            a.iter()
                .zip(b)
                .map(|(&x, &y)| {
                    assert!(x.is_finite() && y.is_finite(), "non-finite: {x} vs {y}");
                    if x == 0.0 && y == 0.0 { 0 } else { x.to_bits().abs_diff(y.to_bits()) }
                })
                .max()
                .unwrap_or(0)
        };

        for mixed in [false, true] {
            let toks: Vec<Vec<u32>> = lanes_spec
                .iter()
                .enumerate()
                .map(|(k, &(_, end, _))| (0..(end + 2) as u32).map(|i| 60 + k as u32 * 37 + ((i * (13 + 2 * k as u32)) % 500)).collect())
                .collect();
            let other: Vec<u32> = (0..102u32).map(|i| 90 + ((i * 17) % 500)).collect();
            let dec_toks: Vec<u32> = (0..200u32).map(|i| 30 + ((i * 11) % 500)).collect();
            let mk = |t: &[u32], pre: usize, len: usize| {
                let l = Lane::new_blocked(&eng, ctx);
                eng.on(&l).set_tokens(0, t);
                alloc_range(&l, 0, len);
                prefill_to(&l, pre);
                l
            };
            let r: Vec<Lane> = lanes_spec.iter().zip(&toks).map(|(&(p0, end, _), t)| mk(t, p0, end + 2)).collect();
            let m: Vec<Lane> = lanes_spec.iter().zip(&toks).map(|(&(p0, end, _), t)| mk(t, p0, end + 2)).collect();
            let (r_o, m_o) = (mk(&other, 0, 102), mk(&other, 0, 102));
            let (r_d, m_d) = (mk(&dec_toks, 128, 130), mk(&dec_toks, 128, 130));

            // Split: step j runs part j of every lane (the spans stop at each checkpoint) and the state there is read.
            let parts: Vec<Vec<(usize, usize, StateAt)>> = lanes_spec
                .iter()
                .zip(&ckpts)
                .map(|(&(p0, end, _), c)| crate::serve::block_cache::finish_parts(p0, end - p0, c))
                .collect();
            let mut want_ckpt: Vec<Vec<Vec<u8>>> = vec![Vec::new(); lanes_spec.len()];
            let mut want_end: Vec<Vec<f32>> = vec![Vec::new(); lanes_spec.len()];
            let mut want_o = Vec::new();
            for j in 0..parts.iter().map(Vec::len).max().unwrap() {
                let members: Vec<usize> = (0..lanes_spec.len()).filter(|&k| j < parts[k].len()).collect();
                let mut spans: Vec<Span> =
                    members.iter().map(|&k| Span { lane: &r[k], p0: parts[k][j].0, t: parts[k][j].1 - parts[k][j].0 }).collect();
                let mut mask: Vec<bool> = members.iter().map(|&k| parts[k][j].2 == StateAt::End).collect();
                if j == 0 {
                    spans.push(Span { lane: &r_o, p0: 0, t: 100 });
                    mask.push(true);
                }
                let cb = eng.gpu.cmd();
                eng.encode_spans_logits(&cb, &spans, &mask, false);
                run(&cb);
                // A single-span prefill leaves its logits in `ar.logits`, a multi-span one one row per span in `b.lg`.
                let solo = spans.len() == 1;
                for (si, &k) in members.iter().enumerate() {
                    match parts[k][j].2 {
                        StateAt::Kept(_) => want_ckpt[k].push(eng.on(&r[k]).get_cs()),
                        StateAt::End if solo => want_end[k] = eng.logits().to_vec(),
                        StateAt::End => want_end[k] = eng.span_logits(si).to_vec(),
                    }
                }
                if j == 0 {
                    want_o = eng.span_logits(members.len()).to_vec();
                }
            }
            if mixed {
                let cb = eng.gpu.cmd();
                eng.encode_decode(&cb, &[Span { lane: &r_d, p0: 128, t: 1 }], true, false);
                run(&cb);
            }

            // Through: one step runs every span to its prompt's end, keeping the state at each checkpoint.
            let n_dec = usize::from(mixed);
            let mut spans: Vec<Span> = Vec::new();
            if mixed {
                spans.push(Span { lane: &m_d, p0: 128, t: 1 });
            }
            spans.extend(m.iter().zip(&lanes_spec).map(|(l, &(p0, end, _))| Span { lane: l, p0, t: end - p0 }));
            spans.push(Span { lane: &m_o, p0: 0, t: 100 });
            let keeps: Vec<(usize, usize)> = lanes_spec
                .iter()
                .zip(&ckpts)
                .enumerate()
                .flat_map(|(k, (&(p0, _, _), c))| c.iter().map(move |&c| (n_dec + k, c - p0)))
                .collect();
            eng.keep_span_states(&keeps);
            let mask = vec![true; spans.len()];
            let cb = eng.gpu.cmd();
            if mixed {
                eng.encode_mixed_logits(&cb, &spans, n_dec, &mask, &[0.0]);
            } else {
                eng.encode_spans_logits(&cb, &spans, &mask, false);
            }
            run(&cb);
            let got_end: Vec<Vec<f32>> = (0..lanes_spec.len()).map(|k| eng.span_logits(n_dec + k).to_vec()).collect();
            let got_o = eng.span_logits(n_dec + lanes_spec.len()).to_vec();
            assert!(eng.kept_span_state(&m_o, n_dec + lanes_spec.len(), 1).is_none(), "a span with no checkpoint keeps nothing");

            for (k, &(p0, end, label)) in lanes_spec.iter().enumerate() {
                let got_ckpt: Vec<Vec<u8>> =
                    ckpts[k].iter().map(|&c| eng.kept_span_state(&m[k], n_dec + k, c - p0).expect("kept state")).collect();
                assert_eq!(got_ckpt.len(), want_ckpt[k].len());
                let differ_cs: usize =
                    want_ckpt[k].iter().zip(&got_ckpt).map(|(w, g)| w.iter().zip(g).filter(|(a, b)| a != b).count()).sum();
                let (total, differ_kv) = kv_bytes_diff(&r[k], &m[k], end);
                let differ_end_cs = eng.on(&r[k]).get_cs().iter().zip(eng.on(&m[k]).get_cs()).filter(|(a, b)| **a != *b).count();
                let lg = ulp(&want_end[k], &got_end[k]);
                eprintln!(
                    "[ckpt_through_m5] mode={kv_mode:?} mixed={mixed} {label}: kept cs {differ_cs} bytes differ over {} checkpoints, K/V {differ_kv}/{total}, end cs {differ_end_cs}, logits max_ulp={lg}",
                    got_ckpt.len()
                );
                assert!(got_ckpt.iter().all(|g| g.len() == want_ckpt[k][0].len()));
                assert_eq!(
                    (differ_cs, differ_kv, differ_end_cs, lg),
                    (0, 0, 0, 0),
                    "{label} ({kv_mode:?}, mixed={mixed}): a span through the checkpoints must match the split one"
                );
            }
            let lg_o = ulp(&want_o, &got_o);
            eprintln!("[ckpt_through_m5] mode={kv_mode:?} mixed={mixed} packed beside them: logits max_ulp={lg_o}");
            assert_eq!(lg_o, 0, "the span packed beside them is unchanged ({kv_mode:?}, mixed={mixed})");
            let mut pools = eng.block_pool().borrow_mut();
            for l in r.iter().chain(&m).chain([&r_o, &m_o, &r_d, &m_d]) {
                l.block_table().borrow_mut().clear_entries(&mut pools).unwrap();
            }
        }
    }
    EXACT.store(false, std::sync::atomic::Ordering::Relaxed);
    KV4.store(false, std::sync::atomic::Ordering::Relaxed);
    KV8.store(false, std::sync::atomic::Ordering::Relaxed);
}

/// Wanted spans `0..m` take one GEMM straight into `b.lg`; any other set goes through scratch in groups of at most
/// `scratch_rows` (and `MAX_SPANS`) rows, consecutive spans merged into one copy; no scratch row means one GEMM a span.
#[test]
fn span_logits_gemms_plan_direct_and_scattered_rows() {
    let rc = |src_row, dst_row, rows| RowCopySpan { src_row, dst_row, rows, pad: 0 };
    let direct = |m| vec![LogitsGemm { k0: 0, rows: m, direct: true, copies: vec![] }];
    assert_eq!(span_logits_gemms(&[0, 1, 2], 0), Some(direct(3)), "a prefix needs no scratch");
    assert_eq!(span_logits_gemms(&[0], 5), Some(direct(1)));
    assert_eq!(span_logits_gemms(&[1, 4], 0), None, "no scratch row: one GEMM per span");
    assert_eq!(
        span_logits_gemms(&[0, 2, 3, 4, 7], 8),
        Some(vec![LogitsGemm { k0: 0, rows: 5, direct: false, copies: vec![rc(0, 0, 1), rc(1, 2, 3), rc(4, 7, 1)] }])
    );
    assert_eq!(
        span_logits_gemms(&[1, 2, 5], 2),
        Some(vec![
            LogitsGemm { k0: 0, rows: 2, direct: false, copies: vec![rc(0, 1, 2)] },
            LogitsGemm { k0: 2, rows: 1, direct: false, copies: vec![rc(0, 5, 1)] },
        ])
    );
    let every_other: Vec<usize> = (1..2 * MAX_SPANS).step_by(2).collect();
    let g = span_logits_gemms(&every_other, usize::MAX).unwrap();
    assert_eq!(g.len(), 1);
    assert_eq!(g[0].copies.len(), MAX_SPANS, "one k_rowcopy table");
}

/// Emulate the batched head on a word arena: compact row k of the GEMM output is span `want[k]`'s logits. Every
/// wanted span's row of `b.lg` must end up holding its own logits, and no other row of `b.lg` may be written.
#[test]
fn span_logits_gemms_put_each_row_at_its_span() {
    let vp = 3usize;
    for (nspans, want, scratch_rows) in [
        (6usize, vec![0usize, 1, 2, 3, 4, 5], 0usize),
        (6, vec![0, 1, 2], 1),
        (6, vec![1, 3, 4], 1),
        (6, vec![1, 3, 4], 2),
        (9, vec![0, 2, 3, 4, 8], 3),
        (MAX_SPANS, (0..MAX_SPANS).filter(|i| i % 3 != 1).collect(), 40),
    ] {
        let logits = |k: usize, w: usize| (1000 * (k + 1) + w) as u32;
        let mut lg = vec![u32::MAX; nspans * vp];
        let mut scratch = vec![0u32; scratch_rows.max(1) * vp];
        for g in span_logits_gemms(&want, scratch_rows).expect("a plan") {
            for r in 0..g.rows {
                for w in 0..vp {
                    let v = logits(g.k0 + r, w);
                    if g.direct {
                        lg[(g.k0 + r) * vp + w] = v;
                    } else {
                        scratch[r * vp + w] = v;
                    }
                }
            }
            assert!(g.copies.len() <= MAX_SPANS);
            for c in &g.copies {
                for r in 0..c.rows as usize {
                    for w in 0..vp {
                        lg[(c.dst_row as usize + r) * vp + w] = scratch[(c.src_row as usize + r) * vp + w];
                    }
                }
            }
        }
        for si in 0..nspans {
            for w in 0..vp {
                let want_v = want.iter().position(|&s| s == si).map_or(u32::MAX, |k| logits(k, w));
                assert_eq!(lg[si * vp + w], want_v, "{want:?} scratch {scratch_rows}: span {si}");
            }
        }
    }
}

/// The batched multi-span head must give every wanted span exactly the logits of the one-GEMM-per-span head, with
/// the multi-span tail trim on, for a scattered logits mask (the scratch-and-scatter route) and for every span (the
/// direct route), and leave the same caches. Run on an M5: `cargo test --release -- --ignored batched_span_logits`.
#[test]
#[ignore = "requires local Inkling-2-Mini GGUF on M5"]
fn batched_span_logits_match_per_span_logits() {
    let model = std::env::var("INKY_TEST_MODEL").unwrap_or_else(|_| crate::default_model());
    let eng = Engine::load(&model, 256);
    eng.ensure_batch(eng.chunk);
    assert!(eng.hgemm, "the batched head is the fp16 path's");
    assert!(eng.tail.get(), "the tail trim is on by default");
    let lens = [40usize, 3, 25, 1, 18, 33, 17];
    let masks: [Vec<bool>; 2] = [vec![true, false, true, true, false, true, false], vec![true; 7]];
    for mask in &masks {
        let run = |per_span: bool| {
            eng.per_span_logits.set(per_span);
            let lanes: Vec<Lane> = (0..lens.len())
                .map(|i| {
                    let l = Lane::new(&eng);
                    let r = eng.on(&l);
                    r.reserve(64, false);
                    r.set_tokens(0, &(0..64).map(|q| (1000 + 37 * i + 11 * q) as u32).collect::<Vec<_>>());
                    l
                })
                .collect();
            let spans: Vec<Span> = lanes.iter().zip(&lens).map(|(lane, &t)| Span { lane, p0: 0, t }).collect();
            let cb = eng.gpu.cmd();
            eng.encode_spans_logits(&cb, &spans, mask, false);
            cb.commit();
            cb.waitUntilCompleted();
            let rows: Vec<Vec<u32>> = (0..lens.len())
                .filter(|&si| mask[si])
                .map(|si| eng.span_logits(si).iter().map(|x| x.to_bits()).collect())
                .collect();
            let hashes: Vec<u64> = lanes.iter().map(|l| eng.lane_hash(l)).collect();
            (rows, hashes)
        };
        let (per_rows, per_hash) = run(true);
        let (bat_rows, bat_hash) = run(false);
        eng.per_span_logits.set(false);
        assert!(per_rows.iter().flatten().all(|&b| f32::from_bits(b).is_finite()));
        assert_eq!(per_hash, bat_hash, "mask {mask:?}: caches and conv states");
        for (k, (a, b)) in per_rows.iter().zip(&bat_rows).enumerate() {
            assert!(a == b, "mask {mask:?}: wanted row {k} differs between the per-span and batched heads");
        }
    }
}

/// A mixed step with the last-layer tail trim on its prefill spans (`INK_MIXED_TAIL_TRIM`, the default) must give every
/// span, decode row and prefill span alike, exactly the logits of the same mixed step run untrimmed, and leave the
/// same K/V bytes and convolution states, in `--exact` (FP16), KV4 and KV8 on blocked lanes (serve's layout, the fused
/// decode kernels). The decoders sit below and past the sparse decode ceiling and one seals a block; the prefill spans
/// are long (trimmed), short (kept whole), at the trim threshold and one past it, and one continues a prefix.
/// Run on an M5: `cargo test --release -- --ignored mixed_tail_trim_matches_untrimmed_mixed_step_bit_for_bit_on_m5`.
#[test]
#[ignore = "requires Inkling Q4_K_M model and Metal 4"]
fn mixed_tail_trim_matches_untrimmed_mixed_step_bit_for_bit_on_m5() {
    use crate::blocks::{BlockIndex, BlockKind, KvMode};
    use fast_paths::TAIL_MIN_T;
    use objc2_metal::MTLCommandBuffer;

    let model = std::env::var("INKY_TEST_MODEL").unwrap_or_else(|_| crate::default_model());
    std::env::set_var("INK_NO_WARM", "1");
    let ctx = 2048usize;
    // (lane tokens' seed, prefix already in the cache, rows this step): decode rows first (t 1), then prefill spans
    let dec_spec: [(u32, usize); 3] = [(20, 64), (50, 127), (80, 1088)];
    let pf_spec: [(u32, usize, usize); 6] =
        [(110, 0, 40), (140, 0, 3), (170, 0, 100), (200, 0, TAIL_MIN_T), (230, 0, TAIL_MIN_T + 1), (260, 128, 29)];
    for kv_mode in [KvMode::Fp16, KvMode::Kv4, KvMode::Kv8] {
        let exact_mode = kv_mode == KvMode::Fp16;
        EXACT.store(exact_mode, std::sync::atomic::Ordering::Relaxed);
        KV4.store(kv_mode == KvMode::Kv4, std::sync::atomic::Ordering::Relaxed);
        KV8.store(kv_mode == KvMode::Kv8, std::sync::atomic::Ordering::Relaxed);
        let eng = Engine::prepare_model(&model, ctx, LaneStore::Pooled)
            .expect("prepare Inkling-2-Mini")
            .into_engine_mode(kv_mode, 512)
            .expect("load Inkling-2-Mini");
        if exact_mode {
            eng.set_sparse_topk(None);
        } else {
            eng.set_sparse_anchors(1);
            eng.set_sparse_min_ctx(0);
            eng.set_sparse_topk(Some(4));
        }
        eng.ensure_batch(512);
        eng.ensure_dbatch(8);
        assert!(eng.hgemm && eng.tail.get(), "the tail trim is the fp16 path's and on by default");
        assert!(eng.mixed_tail.get(), "INK_MIXED_TAIL_TRIM is on by default");

        let alloc_range = |lane: &Lane, len: usize| {
            let mut pools = eng.block_pool().borrow_mut();
            let mut tbl = lane.block_table().borrow_mut();
            for b in 0..=(len - 1) / crate::blocks::BLOCK {
                let bi = BlockIndex::new(b as u32);
                for kind in [BlockKind::Full, BlockKind::Window] {
                    if tbl.get(kind, bi).unwrap().is_some() {
                        continue;
                    }
                    let pool = pools.of_mut(kind);
                    let s = pool.lowest_free().unwrap_or_else(|| pool.grow().unwrap());
                    let _ = pool.take(s).unwrap();
                    let gen = pool.record(s).unwrap().generation();
                    tbl.fill(pool, bi, s, gen).unwrap();
                }
            }
        };
        let run = |cb: &CmdBuf| {
            cb.commit();
            cb.waitUntilCompleted();
            eng.commit_sketch_updates_for(cb);
        };
        let lane_at = |seed: u32, pre: usize, end: usize| {
            let l = Lane::new_blocked(&eng, ctx);
            let toks: Vec<u32> = (0..(end + 2) as u32).map(|i| seed + ((i * (seed % 17 + 7)) % 400)).collect();
            eng.on(&l).set_tokens(0, &toks);
            alloc_range(&l, end + 2);
            let mut p = 0usize;
            while p < pre {
                let t = (pre - p).min(256);
                let cb = eng.gpu.cmd();
                eng.encode_spans(&cb, &[Span { lane: &l, p0: p, t }], false, false);
                run(&cb);
                p += t;
            }
            l
        };
        // One mixed step on fresh lanes: every span's logits, and the lanes for their caches and states.
        let step = |trim: bool| {
            let mut lanes: Vec<(Lane, usize, usize)> = dec_spec.iter().map(|&(seed, pos)| (lane_at(seed, pos, pos + 1), pos, 1)).collect();
            lanes.extend(pf_spec.iter().map(|&(seed, p0, t)| (lane_at(seed, p0, p0 + t), p0, t)));
            let spans: Vec<Span> = lanes.iter().map(|(l, p0, t)| Span { lane: l, p0: *p0, t: *t }).collect();
            let mask = vec![true; spans.len()];
            eng.mixed_tail.set(trim);
            let plans = eng.mixed_tail_plans.get();
            let cb = eng.gpu.cmd();
            eng.encode_mixed_logits(&cb, &spans, dec_spec.len(), &mask, &[0.0; 3]);
            run(&cb);
            eng.mixed_tail.set(true);
            assert_eq!(eng.mixed_tail_plans.get() - plans, u64::from(trim), "{kv_mode:?}: the trimmed arm (only) took a plan");
            let logits: Vec<Vec<u32>> = (0..spans.len()).map(|si| eng.span_logits(si).iter().map(|x| x.to_bits()).collect()).collect();
            drop(spans);
            (logits, lanes)
        };
        let (want, want_lanes) = step(false);
        let (got, got_lanes) = step(true);
        let pools = eng.block_pool().borrow();
        for (si, ((w, g), ((wl, p0, t), (gl, _, _)))) in want.iter().zip(&got).zip(want_lanes.iter().zip(&got_lanes)).enumerate() {
            assert!(w.iter().all(|&b| f32::from_bits(b).is_finite()), "{kv_mode:?} span {si}: finite logits");
            let differ = w.iter().zip(g).filter(|(a, b)| a != b).count();
            assert_eq!(differ, 0, "{kv_mode:?} span {si} (p0 {p0}, t {t}): {differ} logits differ with the mixed trim");
            assert!(eng.on(wl).get_cs() == eng.on(gl).get_cs(), "{kv_mode:?} span {si}: conv states differ");
            let (wt, gt) = (wl.block_table().borrow(), gl.block_table().borrow());
            for b in 0..=(p0 + t - 1) / crate::blocks::BLOCK {
                let bi = BlockIndex::new(b as u32);
                for kind in [BlockKind::Full, BlockKind::Window] {
                    let (Some(we), Some(ge)) = (wt.get(kind, bi).unwrap(), gt.get(kind, bi).unwrap()) else {
                        panic!("{kv_mode:?} span {si}: block {b} ({kind:?}) missing on one lane");
                    };
                    let pool = pools.of(kind);
                    assert!(
                        pool.slot_bytes(we.slot()).unwrap() == pool.slot_bytes(ge.slot()).unwrap(),
                        "{kv_mode:?} span {si}: K/V block {b} ({kind:?}) differs with the mixed trim"
                    );
                }
            }
        }
        eprintln!("[mixed_tail_trim_m5] mode={kv_mode:?}: {} spans bit-identical, logits, K/V and conv states", want.len());
    }
}

/// Review of #277: the batched head must run the LM-head GEMM over one row per wanted span (the last row of each),
/// never over every row of the step. At a full prefill chunk split into many spans (and past 5,340 rows, where a
/// `[rows, vocab]` GEMM over all rows would wrap a u32 word offset), the planned GEMMs cover exactly `want.len()` rows,
/// each GEMM and its scatter fit one `k_rowcopy` table, the half rows of the mixed inputs fit `xh[0]`, and every
/// output lands inside `b.lg` (direct) or the `b.yd` scratch (scattered), all at u32 word offsets.
#[test]
fn batched_span_logits_gemm_rows_are_the_wanted_spans_not_the_step_rows() {
    let vp = N_VOCAB_PAD;
    for t in [64usize, 512, 4096, 8192] {
        let b = BArena::new(0, t, true, 2, vp, 32_768);
        let scratch = span_logits_scratch_rows(&b, vp);
        let nspans = t.min(MAX_SPANS);
        for want in [(0..nspans).collect::<Vec<_>>(), (0..nspans).filter(|i| i % 3 != 1).collect(), vec![nspans - 1]] {
            let gemms = span_logits_gemms(&want, scratch).expect("the batch arena has scratch rows");
            assert_eq!(gemms.iter().map(|g| g.rows).sum::<usize>(), want.len(), "t {t}: one GEMM row per wanted span");
            assert!(want.len() <= t, "t {t}: the mixed half rows (one a wanted span) fit xh[0]");
            for g in &gemms {
                assert!(g.rows <= MAX_SPANS && g.copies.len() <= MAX_SPANS);
                let (out, rows) = if g.direct { (b.lg as u64 + (g.k0 * vp) as u64, g.k0 + g.rows) } else { (b.yd as u64, g.rows) };
                if g.direct {
                    assert!(rows <= b.lg_rows as usize, "t {t}: direct rows inside b.lg");
                } else {
                    assert!(rows <= scratch, "t {t}: scratch rows inside b.yd..b.part");
                    for c in &g.copies {
                        assert!((c.dst_row + c.rows) as usize <= b.lg_rows as usize && (c.src_row + c.rows) as usize <= g.rows);
                    }
                }
                assert!(out + (g.rows * vp) as u64 <= u32::MAX as u64, "t {t}: u32 word offsets");
            }
        }
    }
}
