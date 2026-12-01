//! Paired, model-free cartridge mechanism experiment on synthetic Rust source.
//! Run with cargo test --release --bin inky file_slice_cartridge_pairs -- --ignored --nocapture
use super::*;
use crate::ikv::{write_ikv_cartridge_raw, IkvCatalog, IkvHmacKey};
use crate::tokenizer::Tokenizer;
use std::time::Instant;

fn finish_to(cache: &mut ServeBlockCache, pools: &mut BlockPools, table: &mut BlockTable,
             state: &mut LaneBlockState, prompt: &[u32], end: usize) {
    while state.written < end {
        let start = state.written;
        let len = (end - start).min(BLOCK - start % BLOCK);
        cache.ensure_span_blocks(pools, table, start, len).unwrap();
        cache.finish_prefill_span(pools, table, state, prompt, start, len, || fake_cs(9));
    }
}

#[test]
#[ignore = "paired cartridge experiment with synthetic KV pages and an asynchronous disk stage"]
fn file_slice_cartridge_pairs() {
    // The byte tokenizer preserves ASCII source byte-for-byte; these are fixture tokens, not GGUF BPE counts.
    let tk = Tokenizer::for_byte_test();
    let lines: Vec<_> = (0..112).map(|i| format!(
        "pub fn field_{i:03}(value: u32) -> u32 {{ value.wrapping_add({}) }}\n", 2000 + i
    )).collect();
    let file = lines.concat();
    let slice = lines[24..88].concat();
    let edited = file.replace("wrapping_add(2056)", "wrapping_sub(2057)");
    let lookalike = file.replace("field_", "table_");
    let numbered = lines.iter().enumerate().map(|(n, line)| format!("{}: {line}", n+1)).collect::<String>();
    let cases = [("full", file.as_str()), ("slice", &slice), ("short", &lines[20]),
                 ("edited", &edited), ("lookalike", &lookalike), ("numbered", &numbered)];
    let file_tokens = tk.encode(&file, false);
    let dir = ScratchDir::new("file-slice");
    let key = IkvHmacKey::from_bytes(&[0x55; 32]).unwrap(); // public fixture key
    let kvb = crate::blocks::KVB_KV4;
    let stride = BlockKind::Full.stride_for_mode(crate::blocks::KvMode::Kv4) as usize;
    let n_pages = file_tokens.len().div_ceil(BLOCK);
    let pages: Vec<_> = (0..n_pages).map(|i| vec![i as u8; stride]).collect();
    let path = dir.0.join("fields.ikv");
    let start = Instant::now();
    write_ikv_cartridge_raw(&path, "src/fields.rs", kvb, 1024, 42, false, 16, &file_tokens, &pages, Some(&key)).unwrap();
    let write_ms = start.elapsed().as_secs_f64() * 1000.0;
    drop(pages);
    let start = Instant::now();
    let catalog = Arc::new(IkvCatalog::load_dir(&dir.0, kvb, 1024, 42, false, &key).unwrap());
    println!("cartridge source_bytes={} fixture_tokens={} bytes={} write_ms={write_ms:.1} verify_mount_ms={:.1}",
             file.len(), file_tokens.len(), path.metadata().unwrap().len(), start.elapsed().as_secs_f64()*1000.0);
    for (name, body) in cases {
        let prompt = tk.encode(&format!("TOOL READ src/fields.rs\n{body}\nReview this source."), false);
        for mounted in [false, true] {
            let mut cache = ServeBlockCache::new();
            cache.set_kv_stitch(true);
            if mounted { cache.set_ikv_catalog(catalog.clone()); }
            let cap = prompt.len().div_ceil(BLOCK) + 16;
            let mut pools = BlockPools::with_capacities_mode(cap * 2, cap * 2, crate::blocks::KvMode::Kv4).unwrap();
            for warm in [false, true] {
                let mut table = BlockTable::new(u32::try_from(cap).unwrap()).unwrap();
                let mut state = LaneBlockState { namespace: 0, prompt_len: prompt.len(), ..Default::default() };
                let matched = match cache.begin_admit_bind(&mut pools, 0, &mut table, &mut state, &prompt) {
                    AdmitBindOutcome::Immediate(x) => x.map_or(0, |(pos, _)| pos),
                    AdmitBindOutcome::Restoring { .. } => panic!("no spill store configured"),
                };
                let before = cache.stats().stitched_tokens_total;
                let plans = cache.plan_stitches(&pools, 0, &prompt, matched);
                let mut from_cartridge = 0;
                let mut from_retained = 0;
                for p in &plans {
                    finish_to(&mut cache, &mut pools, &mut table, &mut state, &prompt, p.stitch_start);
                    let count = p.heal_start - p.stitch_start;
                    match cache.start_stitch_plan(&mut pools, 0, &mut table, &mut state, &prompt, p) {
                        StitchStartOutcome::Staging => {
                            let StitchSource::Ikv { cart_idx, src_start } = p.source else { panic!("unexpected donor") };
                            assert_eq!(catalog.get(cart_idx).unwrap().header().source_name, "src/fields.rs");
                            assert_eq!(&file_tokens[src_start..src_start+count], &prompt[p.stitch_start..p.heal_start]);
                            let deadline = Instant::now() + Duration::from_secs(30);
                            loop {
                                let tbl_ptr: *mut BlockTable = &mut table;
                                let state_ptr: *mut LaneBlockState = &mut state;
                                let mut done = cache.poll_ikv_stages(&mut pools, |lane|
                                    (lane == 0).then_some((&(), tbl_ptr, state_ptr)));
                                if let Some(result) = done.pop() {
                                    assert_eq!(result.stitched_tokens, Some(count));
                                    from_cartridge += count;
                                    break;
                                }
                                assert!(Instant::now() < deadline, "cartridge staging deadline");
                                cache.wait_restore_activity(Duration::from_millis(20));
                            }
                        }
                        StitchStartOutcome::Applied { stitched_tokens, .. } => from_retained += stitched_tokens,
                        other => panic!("unexpected stitch outcome {other:?}"),
                    }
                }
                finish_to(&mut cache, &mut pools, &mut table, &mut state, &prompt, prompt.len());
                cache.release_lane(&mut pools, &mut table, &mut state);
                let delta = cache.stats().stitched_tokens_total - before;
                assert_eq!(delta as usize, from_cartridge + from_retained);
                println!("case={name} mounted={mounted} warm={warm} prompt={} matched={matched} ikv={from_cartridge} retained={from_retained} completed_delta={delta}",prompt.len());
                if !warm {
                    assert_eq!(matched, 0);
                    let should_hit = mounted && matches!(name, "full" | "slice" | "edited");
                    assert_eq!(from_cartridge > 0, should_hit, "{name} cold");
                    assert_eq!(from_retained, 0);
                    if name == "edited" && mounted { assert_eq!(plans.len(), 2); }
                } else if !mounted {
                    assert!(matched + BLOCK >= prompt.len());
                }
            }
            cache.shutdown(&mut pools);
            assert_zero_pool_leaks(&pools);
        }
    }
}
