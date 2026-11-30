// Standalone trace generator driving production `ServeBlockCache` (`src/serve/block_cache.rs`)
// and `IkvCatalog` / `MountedIkv` (`src/ikv.rs`) across aligned zero-copy sharing, unaligned (+19)
// row assembly, cross-namespace isolation, active-lane source eviction, `stitched_approx`
// provenance isolation, `.ikv` cartridge stitching, and runtime corrupt-page quarantine.
#![allow(dead_code)]

#[cfg(unix)]
#[allow(non_camel_case_types, dead_code)]
pub mod libc {
    pub type c_int = i32;

    #[cfg(target_os = "macos")]
    pub const O_NONBLOCK: c_int = 0x0004;
    #[cfg(target_os = "linux")]
    pub const O_NONBLOCK: c_int = 0x0800;
    pub type uid_t = u32;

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

    extern "C" {
        pub fn geteuid() -> uid_t;
    }

    #[cfg(target_os = "macos")]
    extern "C" {
        pub fn fcntl(fd: c_int, cmd: c_int, ...) -> c_int;
    }
}

pub mod engine {
    pub const EXT: usize = 1024;
}

pub mod block_cache;
pub mod blockbook;
pub mod blocks;
pub mod ikv;
pub mod prefix;
pub mod spill;

use block_cache::{LaneBlockState, OwnershipSnapshot, ServeBlockCache, StitchApplyOutcome};
use blocks::{BlockKind, BlockPools, BlockTable, BLOCK};
use ikv::{IkvCatalog, IkvHmacKey};
use std::fs::{self, OpenOptions};
use std::io::{Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::Arc;

#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;

fn tla_seq_u32(xs: &[u32]) -> String {
    let body: Vec<String> = xs.iter().map(|v| v.to_string()).collect();
    format!("<<{}>>", body.join(", "))
}

fn tla_bool(b: bool) -> &'static str {
    if b { "TRUE" } else { "FALSE" }
}

#[derive(Default)]
struct TraceMeta {
    has_donor: bool,
    query_ns: u64,
    donor_ns: u64,
    planned_count: usize,
    applied: bool,
    active_lane: usize,
    span_start: usize,
    stitch_start: usize,
    heal_start: usize,
    span_end: usize,
    pre_stitch_sealed_len: usize,
    pre_stitch_starts: usize,
    pre_stitch_tree_nodes: usize,
    pre_stitch_buckets: usize,
    ikv_cart_quarantined: bool,
    ikv_quarantined_stat: u64,
}

struct StitchTraceEmitter {
    rows: Vec<String>,
}

impl StitchTraceEmitter {
    fn new() -> Self {
        Self { rows: Vec::new() }
    }

    fn emit(
        &mut self,
        op: &str,
        cache: &ServeBlockCache,
        pools: &BlockPools,
        tables: &[BlockTable; 2],
        states: &[LaneBlockState; 2],
        meta: TraceMeta,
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
             laneApprox |-> <<{}, {}>>, \
             laneSealedLen |-> <<{}, {}>>, \
             retainedStarts |-> {}, treeNodes |-> {}, stitchBuckets |-> {}, \
             hasDonor |-> {}, queryNs |-> {}, donorNs |-> {}, plannedCount |-> {}, applied |-> {}, \
             activeLane |-> {}, spanStart |-> {}, stitchStart |-> {}, healStart |-> {}, spanEnd |-> {}, \
             preStitchSealedLen |-> {}, preStitchStarts |-> {}, \
             preStitchTreeNodes |-> {}, preStitchBuckets |-> {}, \
             ikvCartQuarantined |-> {}, ikvQuarantinedStat |-> {}]",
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
            tla_bool(states[0].stitched_approx),
            tla_bool(states[1].stitched_approx),
            states[0].sealed.len(),
            states[1].sealed.len(),
            snap.retained_starts,
            snap.tree_nodes,
            snap.stitch_index_buckets,
            tla_bool(meta.has_donor),
            meta.query_ns,
            meta.donor_ns,
            meta.planned_count,
            tla_bool(meta.applied),
            meta.active_lane.max(1),
            meta.span_start,
            meta.stitch_start,
            meta.heal_start,
            meta.span_end,
            meta.pre_stitch_sealed_len,
            meta.pre_stitch_starts,
            meta.pre_stitch_tree_nodes,
            meta.pre_stitch_buckets,
            tla_bool(meta.ikv_cart_quarantined),
            meta.ikv_quarantined_stat,
        );
        self.rows.push(row);
    }
}

fn run_stitch_scenario(work_dir: &Path) -> Vec<String> {
    let mut pools = BlockPools::with_capacities(192, 64, 1).expect("pools");
    let mut cache = ServeBlockCache::new();
    cache.set_kv_stitch(true);

    let mut tables = [
        BlockTable::new(96).expect("tbl0"),
        BlockTable::new(96).expect("tbl1"),
    ];
    let mut states = [LaneBlockState::default(), LaneBlockState::default()];
    let mut em = StitchTraceEmitter::new();
    em.emit("init", &cache, &pools, &tables, &states, TraceMeta::default());

    // 1. Tenant A (0xAAAA) retains an exact 3,584-token prompt containing a 3,200-token shared file.
    let file_span: Vec<u32> = (0..3200u32).map(|i| 10_000 + i).collect();
    let mut prompt_a: Vec<u32> = (0..128u32).map(|i| 1_000 + i).collect();
    prompt_a.extend_from_slice(&file_span);
    prompt_a.extend((0..257u32).map(|i| 40_000 + i));

    let _ = cache.begin_admit_bind_in_namespace(&mut pools, 0, &mut tables[0], &mut states[0], 0xAAAA, &prompt_a);
    cache.ensure_span_blocks(&mut pools, &mut tables[0], 0, 3584).expect("prefill a");
    cache.finish_prefill_span(&mut pools, &mut tables[0], &mut states[0], &prompt_a, 0, 3584, || vec![0x11; 64]);
    cache.ensure_span_blocks(&mut pools, &mut tables[0], 3584, 1).expect("prefill a tail");
    cache.finish_prefill_span(&mut pools, &mut tables[0], &mut states[0], &prompt_a, 3584, 1, || vec![0x12; 64]);
    cache.release_lane(&mut pools, &mut tables[0], &mut states[0]);
    em.emit("retain_source", &cache, &pools, &tables, &states, TraceMeta::default());

    // 2. Cross-namespace plan & apply checks: Tenant B (0xBBBB) vs Tenant A (0xAAAA).
    let mut prompt_aligned: Vec<u32> = (0..256u32).map(|i| 2_000 + i).collect();
    prompt_aligned.extend_from_slice(&file_span);
    prompt_aligned.extend((0..129u32).map(|i| 50_000 + i));

    let cross_b = cache.plan_stitches(&pools, 0xBBBB, &prompt_aligned, 0);
    em.emit(
        "ns_plan_miss",
        &cache,
        &pools,
        &tables,
        &states,
        TraceMeta {
            has_donor: true,
            query_ns: 0xBBBB,
            donor_ns: 0xAAAA,
            planned_count: cross_b.len(),
            applied: false,
            ..Default::default()
        },
    );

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
        "ns_apply_reject",
        &cache,
        &pools,
        &tables,
        &states,
        TraceMeta {
            has_donor: true,
            query_ns: 0xBBBB,
            donor_ns: 0xAAAA,
            planned_count: 0,
            applied: cross_applied,
            ..Default::default()
        },
    );

    // 3. Unaligned (+19) row-copy stitch on Lane 1 (`0xAAAA`) FIRST, THEN aligned zero-copy stitch
    //    on Lane 0 (`0xAAAA`), recording `span_start` / `span_end` directly from `StitchSpanPlan`.
    let mut prompt_unaligned: Vec<u32> = (0..147u32).map(|i| 3_000 + i).collect();
    prompt_unaligned.extend_from_slice(&file_span); // [147 .. 3347), odd s_end = 3347!
    prompt_unaligned.extend((0..110u32).map(|i| 60_000 + i)); // total 3457 -> crosses EVERY (2048) and PROMPT (3456)
    let plans_u = cache.plan_stitches(&pools, 0xAAAA, &prompt_unaligned, 0);
    assert_eq!(plans_u.len(), 1);

    let _ =
        cache.begin_admit_bind_in_namespace(&mut pools, 1, &mut tables[1], &mut states[1], 0xAAAA, &prompt_unaligned);
    let u_pfx = plans_u[0].stitch_start;
    cache.ensure_span_blocks(&mut pools, &mut tables[1], 0, u_pfx).expect("prefill u prefix");
    cache.finish_prefill_span(&mut pools, &mut tables[1], &mut states[1], &prompt_unaligned, 0, u_pfx, || {
        vec![0x41; 64]
    });
    let pre_sealed_1 = states[1].sealed.len();
    let out_u = cache.apply_stitch_plan(&mut pools, &mut tables[1], &mut states[1], &prompt_unaligned, &plans_u[0]);
    assert!(matches!(out_u, StitchApplyOutcome::Applied { zero_copy_blocks: 0, .. }));
    em.emit(
        "stitch_unaligned",
        &cache,
        &pools,
        &tables,
        &states,
        TraceMeta {
            has_donor: true,
            query_ns: 0xAAAA,
            donor_ns: 0xAAAA,
            applied: true,
            active_lane: 2,
            span_start: plans_u[0].span_start,
            stitch_start: plans_u[0].stitch_start,
            heal_start: plans_u[0].heal_start,
            span_end: plans_u[0].span_end,
            pre_stitch_sealed_len: pre_sealed_1,
            ..Default::default()
        },
    );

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
    let pre_sealed_0 = states[0].sealed.len();
    let out_zc = cache.apply_stitch_plan(&mut pools, &mut tables[0], &mut states[0], &prompt_aligned, &plans_a[0]);
    assert!(matches!(out_zc, StitchApplyOutcome::Applied { zero_copy_blocks, .. } if zero_copy_blocks > 0));
    em.emit(
        "stitch_aligned",
        &cache,
        &pools,
        &tables,
        &states,
        TraceMeta {
            has_donor: true,
            query_ns: 0xAAAA,
            donor_ns: 0xAAAA,
            applied: true,
            active_lane: 1,
            span_start: plans_a[0].span_start,
            stitch_start: plans_a[0].stitch_start,
            heal_start: plans_a[0].heal_start,
            span_end: plans_a[0].span_end,
            pre_stitch_sealed_len: pre_sealed_0,
            ..Default::default()
        },
    );

    // 4. Evict Tenant A's `RetainedStart` while BOTH Lane 0 (zero-copy stitched) and Lane 1 remain live!
    cache.shutdown(&mut pools);
    em.emit("evict_source_while_stitched", &cache, &pools, &tables, &states, TraceMeta::default());

    // 5. Prefill Lane 1 across BOTH `EVERY` (2048) and `PROMPT` (3456):
    //    `stitched_approx` provenance isolation must leave `starts`, `treeNodes`, and `stitchBuckets` untouched!
    let pre_snap = {
        let refs: Vec<(&BlockTable, &LaneBlockState)> = tables.iter().zip(states.iter()).collect();
        cache.ownership_snapshot(&pools, &refs)
    };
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
    let resume = u_heal.max(2048);
    if resume < 3456 {
        cache.ensure_span_blocks(&mut pools, &mut tables[1], resume, 3456 - resume).expect("heal to 3456");
        cache.finish_prefill_span(
            &mut pools,
            &mut tables[1],
            &mut states[1],
            &prompt_unaligned,
            resume,
            3456 - resume,
            || vec![0x43; 64],
        );
    }
    em.emit(
        "post_stitch_prefill_provenance",
        &cache,
        &pools,
        &tables,
        &states,
        TraceMeta {
            active_lane: 2,
            pre_stitch_sealed_len: pre_sealed_1,
            pre_stitch_starts: pre_snap.retained_starts,
            pre_stitch_tree_nodes: pre_snap.tree_nodes,
            pre_stitch_buckets: pre_snap.stitch_index_buckets,
            ..Default::default()
        },
    );

    cache.release_lane(&mut pools, &mut tables[0], &mut states[0]);
    cache.release_lane(&mut pools, &mut tables[1], &mut states[1]);

    // 6. Mount a real HMAC-authenticated `.ikv` cartridge in fleet namespace `0`, verify isolated namespace `7`
    //    misses, execute an unaligned `.ikv` stitch on Lane 0, then plant a 1-byte page corruption and verify
    //    runtime quarantine disables replanning!
    let ikv_dir = work_dir.join("ikv-cat");
    fs::create_dir_all(&ikv_dir).expect("mkdir ikv-cat");
    #[cfg(unix)]
    fs::set_permissions(&ikv_dir, fs::Permissions::from_mode(0o700)).expect("chmod ikv-cat");

    let hmac_key = IkvHmacKey::from_bytes(b"trace-ikv-hmac-secret-key-32byte").expect("hmac key");
    let page_stride = BlockKind::Full.stride_bytes(1).expect("stride") as usize;
    let ikv_toks: Vec<u32> = (0..3205u32).map(|i| 70_000 + i).collect();
    let n_pages = ikv_toks.len().div_ceil(BLOCK);
    let full_pages: Vec<Vec<u8>> = (0..n_pages).map(|p| vec![(p as u8).wrapping_add(1); page_stride]).collect();
    let ikv_path = ikv_dir.join("trace_cart.ikv");
    let hdr = ikv::write_ikv_cartridge_raw(
        &ikv_path,
        "src/trace_cart.rs",
        1,
        262_144,
        0x1234_5678_9abc_def0,
        false,
        16,
        &ikv_toks,
        &full_pages,
        Some(&hmac_key),
    )
    .expect("write trace .ikv");
    let cat = Arc::new(
        IkvCatalog::load_dir(&ikv_dir, 1, 262_144, 0x1234_5678_9abc_def0, false, &hmac_key).expect("load_dir"),
    );
    cache.set_ikv_catalog(cat.clone());

    let mut ikv_prompt: Vec<u32> = (0..83u32).map(|i| 8_000 + i).collect();
    ikv_prompt.extend_from_slice(&ikv_toks);
    ikv_prompt.extend((0..128u32).map(|i| 90_000 + i));

    let ikv_miss_isolated = cache.plan_stitches(&pools, 7, &ikv_prompt, 0);
    em.emit(
        "ikv_ns_miss",
        &cache,
        &pools,
        &tables,
        &states,
        TraceMeta {
            has_donor: true,
            query_ns: 7,
            donor_ns: 0,
            planned_count: ikv_miss_isolated.len(),
            applied: false,
            ..Default::default()
        },
    );

    let ikv_plans = cache.plan_stitches(&pools, 0, &ikv_prompt, 0);
    assert_eq!(ikv_plans.len(), 1, "expected 1 .ikv stitch plan");
    let _ = cache.begin_admit_bind_in_namespace(&mut pools, 0, &mut tables[0], &mut states[0], 0, &ikv_prompt);
    let ikv_pfx = ikv_plans[0].stitch_start;
    cache.ensure_span_blocks(&mut pools, &mut tables[0], 0, ikv_pfx).expect("prefill ikv prefix");
    cache.finish_prefill_span(&mut pools, &mut tables[0], &mut states[0], &ikv_prompt, 0, ikv_pfx, || vec![0x51; 64]);
    let pre_ikv_sealed = states[0].sealed.len();
    let ikv_out = cache.apply_stitch_plan(&mut pools, &mut tables[0], &mut states[0], &ikv_prompt, &ikv_plans[0]);
    assert!(matches!(ikv_out, StitchApplyOutcome::Applied { .. }));
    em.emit(
        "ikv_stitch_unaligned",
        &cache,
        &pools,
        &tables,
        &states,
        TraceMeta {
            has_donor: true,
            query_ns: 0,
            donor_ns: 0,
            applied: true,
            active_lane: 1,
            span_start: ikv_plans[0].span_start,
            stitch_start: ikv_plans[0].stitch_start,
            heal_start: ikv_plans[0].heal_start,
            span_end: ikv_plans[0].span_end,
            pre_stitch_sealed_len: pre_ikv_sealed,
            ..Default::default()
        },
    );
    cache.release_lane(&mut pools, &mut tables[0], &mut states[0]);

    // Flip 1 byte in page 20 on disk (inside read pages 16..=25) -> runtime `apply_stitch_plan` must roll back, quarantine cartridge, and replan 0!
    {
        let mut f = OpenOptions::new().read(true).write(true).open(&ikv_path).expect("open ikv for flip");
        f.seek(SeekFrom::Start(hdr.full_pages_off + 20 * (page_stride as u64) + 128)).expect("seek");
        f.write_all(&[0xFF]).expect("flip byte");
        f.sync_all().expect("fsync");
    }
    let _ = cache.begin_admit_bind_in_namespace(&mut pools, 0, &mut tables[0], &mut states[0], 0, &ikv_prompt);
    cache.ensure_span_blocks(&mut pools, &mut tables[0], 0, ikv_pfx).expect("prefill ikv2 prefix");
    cache.finish_prefill_span(&mut pools, &mut tables[0], &mut states[0], &ikv_prompt, 0, ikv_pfx, || vec![0x52; 64]);
    let bad_applied = matches!(
        cache.apply_stitch_plan(&mut pools, &mut tables[0], &mut states[0], &ikv_prompt, &ikv_plans[0]),
        StitchApplyOutcome::Applied { .. }
    );
    let replan_after_corrupt = cache.plan_stitches(&pools, 0, &ikv_prompt, 0);
    em.emit(
        "ikv_corrupt_quarantine",
        &cache,
        &pools,
        &tables,
        &states,
        TraceMeta {
            has_donor: true,
            query_ns: 0,
            donor_ns: 0,
            planned_count: replan_after_corrupt.len(),
            applied: bad_applied,
            ikv_cart_quarantined: cat.get(0).unwrap().is_quarantined(),
            ikv_quarantined_stat: cache.stats().ikv_quarantined,
            ..Default::default()
        },
    );

    cache.release_lane(&mut pools, &mut tables[0], &mut states[0]);
    em.emit("release_lane", &cache, &pools, &tables, &states, TraceMeta::default());

    cache.shutdown(&mut pools);
    em.emit("shutdown", &cache, &pools, &tables, &states, TraceMeta::default());
    em.rows
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: kv-stitch-traces <out_dir>");
        std::process::exit(2);
    }
    let base_dir = Path::new(&args[1]);
    let out_dir = base_dir.join("bundle");
    fs::create_dir_all(&out_dir).expect("mkdir bundle");
    let rows = run_stitch_scenario(base_dir);
    eprintln!("kv-stitch trace: {} steps emitted", rows.len());
    let mut tla = String::from("------------------------ MODULE KvStitchTraceData ------------------------\n");
    tla.push_str("Traces == <<\n  <<\n    ");
    tla.push_str(&rows.join(",\n    "));
    tla.push_str("\n  >>\n>>\n");
    tla.push_str("===========================================================================\n");
    fs::write(out_dir.join("KvStitchTraceData.tla"), tla).expect("write KvStitchTraceData.tla");
}
