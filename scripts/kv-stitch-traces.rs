// Standalone trace generator driving production `ServeBlockCache` Zero-RoPE
// shifted-span KV stitching (`plan_stitches`, `apply_stitch_plan`, `finish_prefill_span`,
// `evict_one_lru_start_inner`, `release_lane`, `shutdown`) across aligned zero-copy
// sharing, unaligned (+19) row assembly, cross-namespace isolation, active-lane source
// eviction, and 1,024-token SWA healing-tail checkpoint gating.
#![allow(dead_code)]

#[cfg(unix)]
#[allow(non_camel_case_types, dead_code)]
pub mod libc {
    pub type c_int = i32;

    #[cfg(target_os = "macos")]
    pub const O_DIRECTORY: c_int = 0x0010_0000;
    #[cfg(target_os = "macos")]
    pub const O_NOFOLLOW: c_int = 0x0000_0100;
    #[cfg(target_os = "macos")]
    pub const ELOOP: c_int = 62;
    #[cfg(target_os = "macos")]
    pub const F_NOCACHE: c_int = 48;

    #[cfg(target_os = "linux")]
    pub const O_DIRECTORY: c_int = if cfg!(target_arch = "aarch64") {
        0x0000_4000
    } else {
        0x0001_0000
    };
    #[cfg(target_os = "linux")]
    pub const O_NOFOLLOW: c_int = if cfg!(target_arch = "aarch64") {
        0x0000_8000
    } else {
        0x0002_0000
    };
    #[cfg(target_os = "linux")]
    pub const ELOOP: c_int = 40;

    #[cfg(target_os = "macos")]
    extern "C" {
        pub fn fcntl(fd: c_int, cmd: c_int, ...) -> c_int;
    }
}

pub mod engine {
    pub const EXT: usize = 1024;
}

pub mod blockbook;
pub mod blocks;
pub mod prefix;
pub mod spill;
pub mod block_cache;

use block_cache::{LaneBlockState, OwnershipSnapshot, ServeBlockCache, StitchApplyOutcome};
use blocks::{BlockPools, BlockTable, BLOCK};
use std::fs;
use std::path::Path;

fn tla_seq_u32(xs: &[u32]) -> String {
    let body: Vec<String> = xs.iter().map(|v| v.to_string()).collect();
    format!("<<{}>>", body.join(", "))
}

fn tla_bool(b: bool) -> &'static str {
    if b { "TRUE" } else { "FALSE" }
}

struct StitchTraceEmitter {
    rows: Vec<String>,
}

impl StitchTraceEmitter {
    fn new() -> Self {
        Self { rows: Vec::new() }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit(
        &mut self,
        op: &str,
        cache: &ServeBlockCache,
        pools: &BlockPools,
        tables: &[BlockTable],
        states: &[LaneBlockState],
        stitch_start: usize,
        heal_start: usize,
        span_end: usize,
        cross_ns_plans: usize,
        cross_ns_applied: bool,
        unhealed_start_saved: bool,
    ) {
        let refs: Vec<(&BlockTable, &LaneBlockState)> = tables.iter().zip(states.iter()).collect();
        let snap: OwnershipSnapshot = cache.ownership_snapshot(pools, &refs);
        let row = format!(
            "[op |-> \"{op}\", numFull |-> {}, numWin |-> {}, \
             fullRefs |-> {}, winRefs |-> {}, \
             startFullRefs |-> {}, startWinRefs |-> {}, \
             actualStartFullRefs |-> {}, actualStartWinRefs |-> {}, \
             tableFullRefs |-> {}, tableWinRefs |-> {}, \
             allLaneEntriesLive |-> {}, allStartEntriesLiveSealed |-> {}, \
             expiredWinPresent |-> {}, \
             stitchStart |-> {stitch_start}, healStart |-> {heal_start}, spanEnd |-> {span_end}, \
             crossNsPlans |-> {cross_ns_plans}, crossNsApplied |-> {}, \
             unhealedStartSaved |-> {}]",
            snap.num_full,
            snap.num_win,
            tla_seq_u32(&snap.full_refs),
            tla_seq_u32(&snap.win_refs),
            tla_seq_u32(&snap.start_full_refs),
            tla_seq_u32(&snap.start_win_refs),
            tla_seq_u32(&snap.actual_start_full_refs),
            tla_seq_u32(&snap.actual_start_win_refs),
            tla_seq_u32(&snap.table_full_refs),
            tla_seq_u32(&snap.table_win_refs),
            tla_bool(snap.all_lane_entries_live),
            tla_bool(snap.all_start_entries_live_sealed),
            tla_bool(snap.expired_win_present),
            tla_bool(cross_ns_applied),
            tla_bool(unhealed_start_saved),
        );
        self.rows.push(row);
    }
}

fn run_stitch_scenario() -> Vec<String> {
    let mut pools = BlockPools::with_capacities(96, 48, 1).expect("pools");
    let mut cache = ServeBlockCache::new();
    cache.set_kv_stitch(true);

    let mut tables = [
        BlockTable::new(64).expect("tbl0"),
        BlockTable::new(64).expect("tbl1"),
    ];
    let mut states = [LaneBlockState::default(), LaneBlockState::default()];
    let mut em = StitchTraceEmitter::new();
    em.emit("init", &cache, &pools, &tables, &states, 0, 0, 0, 0, false, false);

    // 1. Tenant A (0xAAAA) retains a 2,560-token prompt containing a 2,176-token shared file.
    let file_span: Vec<u32> = (0..2176u32).map(|i| 10_000 + i).collect();
    let mut prompt_a: Vec<u32> = (0..128u32).map(|i| 1_000 + i).collect();
    prompt_a.extend_from_slice(&file_span);
    prompt_a.extend((0..257u32).map(|i| 40_000 + i));

    let _ = cache.begin_admit_bind_in_namespace(&mut pools, 0, &mut tables[0], &mut states[0], 0xAAAA, &prompt_a);
    cache.ensure_span_blocks(&mut pools, &mut tables[0], 0, 2560).expect("prefill a");
    cache.finish_prefill_span(&mut pools, &mut tables[0], &mut states[0], &prompt_a, 0, 2560, || vec![0x11; 64]);
    cache.ensure_span_blocks(&mut pools, &mut tables[0], 2560, 1).expect("prefill a tail");
    cache.finish_prefill_span(&mut pools, &mut tables[0], &mut states[0], &prompt_a, 2560, 1, || vec![0x12; 64]);
    cache.release_lane(&mut pools, &mut tables[0], &mut states[0]);
    em.emit("retain_source", &cache, &pools, &tables, &states, 0, 0, 0, 0, false, false);

    // 2. Cross-namespace check: Tenant B (0xBBBB) and default namespace (0) query the shifted file span.
    let mut prompt_aligned: Vec<u32> = (0..256u32).map(|i| 2_000 + i).collect();
    prompt_aligned.extend_from_slice(&file_span); // file_span at [256 .. 2432)
    prompt_aligned.extend((0..129u32).map(|i| 50_000 + i));

    let cross_b = cache.plan_stitches(&pools, 0xBBBB, &prompt_aligned, 0);
    let cross_0 = cache.plan_stitches(&pools, 0, &prompt_aligned, 0);
    let plans_a = cache.plan_stitches(&pools, 0xAAAA, &prompt_aligned, 0);
    assert!(!plans_a.is_empty(), "same-tenant stitch plan expected");

    let _ = cache.begin_admit_bind_in_namespace(&mut pools, 1, &mut tables[1], &mut states[1], 0xBBBB, &prompt_aligned);
    cache.ensure_span_blocks(&mut pools, &mut tables[1], 0, plans_a[0].stitch_start).expect("prefill b prefix");
    cache.finish_prefill_span(
        &mut pools,
        &mut tables[1],
        &mut states[1],
        &prompt_aligned,
        0,
        plans_a[0].stitch_start,
        || vec![0x22; 64],
    );
    let cross_applied = matches!(
        cache.apply_stitch_plan(&mut pools, &mut tables[1], &mut states[1], &prompt_aligned, &plans_a[0]),
        StitchApplyOutcome::Applied { .. }
    );
    cache.release_lane(&mut pools, &mut tables[1], &mut states[1]);
    em.emit(
        "ns_check",
        &cache,
        &pools,
        &tables,
        &states,
        0,
        0,
        0,
        cross_b.len() + cross_0.len(),
        cross_applied,
        false,
    );

    // 3. Aligned (+128 tokens) zero-copy stitch on Lane 0 (`0xAAAA`), PLUS unaligned (+19 tokens)
    //    row-copy stitch on Lane 1 (`0xAAAA`), THEN evict Tenant A's RetainedStart while Lane 0
    //    still holds its 18 zero-copy stitched Full slots!
    let mut prompt_unaligned: Vec<u32> = (0..147u32).map(|i| 3_000 + i).collect();
    prompt_unaligned.extend_from_slice(&file_span); // file_span at [147 .. 2323)
    prompt_unaligned.extend((0..110u32).map(|i| 60_000 + i)); // total 2433 -> PROMPT at 2432 >= 2304
    let plans_u = cache.plan_stitches(&pools, 0xAAAA, &prompt_unaligned, 0);
    assert_eq!(plans_u.len(), 1);

    let _ = cache.begin_admit_bind_in_namespace(&mut pools, 0, &mut tables[0], &mut states[0], 0xAAAA, &prompt_aligned);
    cache.ensure_span_blocks(&mut pools, &mut tables[0], 0, plans_a[0].stitch_start).expect("prefill a0 prefix");
    cache.finish_prefill_span(
        &mut pools,
        &mut tables[0],
        &mut states[0],
        &prompt_aligned,
        0,
        plans_a[0].stitch_start,
        || vec![0x31; 64],
    );
    let out_zc = cache.apply_stitch_plan(&mut pools, &mut tables[0], &mut states[0], &prompt_aligned, &plans_a[0]);
    assert!(matches!(out_zc, StitchApplyOutcome::Applied { zero_copy_blocks, .. } if zero_copy_blocks > 0));
    em.emit(
        "stitch_aligned",
        &cache,
        &pools,
        &tables,
        &states,
        plans_a[0].stitch_start,
        plans_a[0].heal_start,
        2432,
        0,
        false,
        false,
    );

    // Unaligned stitch on Lane 1 BEFORE evicting RetainedStart so source Full slots are read cleanly.
    let _ = cache.begin_admit_bind_in_namespace(&mut pools, 1, &mut tables[1], &mut states[1], 0xAAAA, &prompt_unaligned);
    let u_pfx = plans_u[0].stitch_start;
    cache.ensure_span_blocks(&mut pools, &mut tables[1], 0, u_pfx).expect("prefill u prefix");
    cache.finish_prefill_span(&mut pools, &mut tables[1], &mut states[1], &prompt_unaligned, 0, u_pfx, || vec![0x41; 64]);
    let out_u = cache.apply_stitch_plan(&mut pools, &mut tables[1], &mut states[1], &prompt_unaligned, &plans_u[0]);
    assert!(matches!(out_u, StitchApplyOutcome::Applied { zero_copy_blocks: 0, .. }));
    em.emit(
        "stitch_unaligned",
        &cache,
        &pools,
        &tables,
        &states,
        plans_u[0].stitch_start,
        plans_u[0].heal_start,
        2323,
        0,
        false,
        false,
    );

    // Evict all RetainedStarts (`shutdown` drops retained starts without touching active lanes)
    // while BOTH Lane 0 (zero-copy stitched) and Lane 1 (unaligned stitched) remain live!
    cache.shutdown(&mut pools);
    em.emit("evict_source_while_stitched", &cache, &pools, &tables, &states, 0, 0, 0, 0, false, false);

    // 4. Advance Lane 1 across `EVERY` boundary `2048` (`< min_start_pos == heal_start + 1024`):
    //    if `finish_prefill_span` saves a start at `2048`, `unhealedStartSaved` flips TRUE!
    let saved_before = cache.stats().start_points_saved;
    let u_heal = plans_u[0].heal_start;
    if u_heal < 2048 {
        cache.ensure_span_blocks(&mut pools, &mut tables[1], u_heal, 2048 - u_heal).expect("heal to 2048");
        cache.finish_prefill_span(
            &mut pools,
            &mut tables[1],
            &mut states[1],
            &prompt_unaligned,
            u_heal,
            2048 - u_heal,
            || vec![0x42; 64],
        );
    }
    let unhealed_saved = cache.stats().start_points_saved > saved_before && 2048 < u_heal + engine::EXT;
    em.emit("heal_mid_every", &cache, &pools, &tables, &states, 0, 0, 0, 0, false, unhealed_saved);

    // Finish Lane 1 healing to `2432 >= min_start_pos`, where `PROMPT` checkpoint IS valid.
    let resume = u_heal.max(2048);
    if resume < 2432 {
        cache.ensure_span_blocks(&mut pools, &mut tables[1], resume, 2432 - resume).expect("heal to 2432");
        cache.finish_prefill_span(
            &mut pools,
            &mut tables[1],
            &mut states[1],
            &prompt_unaligned,
            resume,
            2432 - resume,
            || vec![0x43; 64],
        );
    }
    em.emit("heal_complete", &cache, &pools, &tables, &states, 0, 0, 0, 0, false, false);

    // Release both lanes and shut down cleanly.
    cache.release_lane(&mut pools, &mut tables[0], &mut states[0]);
    cache.release_lane(&mut pools, &mut tables[1], &mut states[1]);
    em.emit("release_lane", &cache, &pools, &tables, &states, 0, 0, 0, 0, false, false);

    cache.shutdown(&mut pools);
    let _ = BLOCK;
    em.emit("shutdown", &cache, &pools, &tables, &states, 0, 0, 0, 0, false, false);
    em.rows
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: kv-stitch-traces <out_dir>");
        std::process::exit(2);
    }
    let out_dir = Path::new(&args[1]).join("bundle");
    fs::create_dir_all(&out_dir).expect("mkdir bundle");
    let rows = run_stitch_scenario();
    eprintln!("kv-stitch trace: {} steps emitted", rows.len());
    let mut tla = String::from("------------------------ MODULE KvStitchTraceData ------------------------\n");
    tla.push_str("Traces == <<\n  <<\n    ");
    tla.push_str(&rows.join(",\n    "));
    tla.push_str("\n  >>\n>>\n");
    tla.push_str("===========================================================================\n");
    fs::write(out_dir.join("KvStitchTraceData.tla"), tla).expect("write KvStitchTraceData.tla");
}
