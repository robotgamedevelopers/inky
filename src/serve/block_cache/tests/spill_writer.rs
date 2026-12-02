//! Spills leave the scheduler thread: an eviction queues its blocks for the spill writer and returns, the blocks
//! stay held until their writes are collected, and a spill that does not land leaves the cold tier as it was.
//!
//! The writer here has no thread. Queued work runs when a test calls `run_spill_writer_for_test`, and the fake
//! disk charges each block write to the cache's test clock, so every wait in these tests is a counted one.

use super::super::*;
use super::{assert_zero_pool_leaks, fake_cs, retain_test_prompt, ScratchDir};
use crate::spill::SPILL_HEADER_LEN;

const MIB: u64 = 1 << 20;
/// What the fake disk takes for one block write.
const WRITE_MS: u64 = 5_000;

struct Rig {
    dir: ScratchDir,
    cache: ServeBlockCache,
    pools: BlockPools,
    tbl: BlockTable,
    st: LaneBlockState,
}

/// A `--kv8` pool (1 MiB `Full`, 5 MiB `Window` slots) over a scratch spill store, with the test clock at 1000 ms.
fn rig(name: &str, max_spill_bytes: u64, slots: usize) -> Rig {
    let dir = ScratchDir::new(name);
    let store = SpillStore::open_with_kvb(&dir.0, max_spill_bytes, 1).unwrap();
    let mut cache = ServeBlockCache::with_spill(store);
    cache.set_test_clock_ms(1_000);
    Rig {
        dir,
        cache,
        pools: BlockPools::with_capacities(slots, slots, 1).unwrap(),
        tbl: BlockTable::new(16).unwrap(),
        st: LaneBlockState::default(),
    }
}

impl Rig {
    /// Prefill `blocks` blocks of a prompt of its own and keep its prompt start, with the lane released.
    fn retain(&mut self, base: u32, blocks: usize, tag: u8) -> (Vec<u32>, SealedId) {
        let toks: Vec<u32> = (0..=(blocks * BLOCK) as u32).map(|i| base + i).collect();
        let tip = retain_test_prompt(&mut self.cache, &mut self.pools, &mut self.tbl, &mut self.st, &toks, tag);
        (toks, tip)
    }

    fn entries(&self, tip: SealedId) -> Vec<(BlockKind, BlockIndex, BlockEntry)> {
        self.cache.starts[&tip].entries.clone()
    }

    fn refs(&self, entries: &[(BlockKind, BlockIndex, BlockEntry)]) -> Vec<u32> {
        entries.iter().map(|&(kind, _, e)| self.pools.of(kind).record(e.slot()).unwrap().refs()).collect()
    }

    fn restore(&mut self, toks: &[u32]) -> Option<(usize, Vec<u8>)> {
        let bound = self.cache.match_and_bind(&mut self.pools, &mut self.tbl, &mut self.st, toks);
        self.cache.release_lane(&mut self.pools, &mut self.tbl, &mut self.st);
        bound
    }

    /// Let the writer finish everything queued and collect it, until it owes nothing.
    fn drain(&mut self) {
        loop {
            let ran = self.cache.run_spill_writer_for_test(usize::MAX);
            let collected = self.cache.poll_spill_writes(&mut self.pools);
            if ran == 0 && collected == 0 {
                break;
            }
        }
    }

    fn finish(mut self) {
        self.cache.shutdown(&mut self.pools);
        assert_zero_pool_leaks(&self.pools);
        assert!(self.dir.0.exists());
    }
}

/// On-disk bytes of a `--kv8` start of `blocks` blocks with a `fake_cs` state: its `Full` and `Window` files and
/// the state file.
fn start_file_bytes(blocks: u64) -> u64 {
    let header = SPILL_HEADER_LEN as u64;
    let (full, window) = (BlockKind::Full.stride_bytes(1).unwrap(), BlockKind::Window.stride_bytes(1).unwrap());
    blocks * (full + header + window + header) + header + fake_cs(0).len() as u64
}

fn key_of(start: &SpilledStart, kind: BlockKind) -> SpillKey {
    start.entries.iter().find(|(k, _, _)| *k == kind).expect("the start has a block of this kind").2
}

#[test]
fn an_eviction_queues_its_spill_and_never_waits_for_the_write() {
    let mut r = rig("spill-queue-not-wait", 64 * MIB, 4);
    r.cache.spill_by_hand_for_test(u64::MAX);
    r.cache.set_spill_write_cost_for_test(WRITE_MS);
    let (toks, tip) = r.retain(10_000, 1, 7);
    let entries = r.entries(tip);
    assert_eq!(r.refs(&entries), [1, 1], "one Full and one Window block, held by the start alone");

    assert!(r.cache.evict_start(&mut r.pools, tip));
    let s = r.cache.stats();
    assert_eq!((s.spill_writes_queued, s.spill_writes_pending, s.spill_starts_pending), (3, 3, 1));
    assert_eq!((s.starts_spilled, s.spill_starts_dropped), (0, 0));
    assert_eq!((s.evict_us_total, s.evict_us_max), (0, 0), "no write ran inside the eviction");
    assert_eq!(r.cache.spill_store().unwrap().stats().writes_committed, 0);
    // The start has left RAM, but the blocks its spill reads are still held: no lane can take them.
    assert_eq!(r.cache.retained_start_count(), 0);
    assert_eq!(r.refs(&entries), [1, 1]);
    assert!(r.cache.spill_writes_hold_blocks());
    assert_eq!(r.cache.poll_spill_writes(&mut r.pools), 0, "nothing has landed yet");

    // The writer does its 15 s of work on its own time.
    assert_eq!(r.cache.run_spill_writer_for_test(usize::MAX), 3);
    assert_eq!(r.cache.now_ms(), 1_000 + 3 * WRITE_MS);
    assert_eq!(r.refs(&entries), [1, 1], "a landed block stays held until its result is collected");
    assert_eq!(r.cache.poll_spill_writes(&mut r.pools), 3);
    let s = r.cache.stats();
    assert_eq!((s.starts_spilled, s.spill_starts_dropped, s.spill_starts_pending, s.spill_writes_pending), (1, 0, 0, 0));
    assert_eq!(s.spill_write_bytes_pending, 0);
    assert_eq!(r.refs(&entries), [0, 0], "collected: the blocks are free");
    assert!(!r.cache.spill_writes_hold_blocks());
    assert_eq!(r.cache.stats().evict_us_total, 0, "none of the 15 s was the scheduler's");

    // The index follows, also through the writer, and the spilled start restores as it always did.
    assert!(r.cache.has_pending_spill_io());
    r.drain();
    assert!(!r.cache.has_pending_spill_io());
    assert_eq!(r.cache.spilled_start_count(), 1);
    assert_eq!(r.restore(&toks), Some((BLOCK, fake_cs(7))));
    assert_eq!(r.cache.stats().starts_restored, 1);
    r.drain();
    r.finish();

    // The same eviction with the spill inline, as it was before the writer thread: the scheduler pays for
    // every one of the three writes.
    let mut r = rig("spill-inline-waits", 64 * MIB, 4);
    r.cache.set_spill_write_cost_for_test(WRITE_MS);
    let (_, tip) = r.retain(10_000, 1, 7);
    assert!(r.cache.evict_start(&mut r.pools, tip));
    let s = r.cache.stats();
    assert_eq!((s.starts_spilled, s.spill_starts_pending), (1, 0));
    assert_eq!((s.evict_us_total, s.evict_us_max), (3 * WRITE_MS * 1_000, 3 * WRITE_MS * 1_000));
    r.finish();
}

#[test]
fn a_full_spill_queue_drops_the_start_counted_and_frees_its_blocks_at_once() {
    let mut r = rig("spill-queue-full", 64 * MIB, 4);
    let one_start = start_file_bytes(1);
    r.cache.spill_by_hand_for_test(one_start + one_start / 2);
    let (_, tip_a) = r.retain(10_000, 1, 1);
    let (_, tip_b) = r.retain(20_000, 1, 2);
    let (entries_a, entries_b) = (r.entries(tip_a), r.entries(tip_b));

    assert!(r.cache.evict_start(&mut r.pools, tip_a));
    assert_eq!(r.cache.stats().spill_write_bytes_pending, one_start);
    assert!(r.cache.evict_start(&mut r.pools, tip_b));
    let s = r.cache.stats();
    assert_eq!((s.spill_writes_queued, s.spill_writes_dropped_queue_full), (3, 3), "B's three writes were refused");
    assert_eq!((s.spill_starts_pending, s.spill_starts_dropped, s.starts_spilled), (1, 1, 0));
    assert_eq!(r.refs(&entries_a), [1, 1], "A's blocks wait for the writer");
    assert_eq!(r.refs(&entries_b), [0, 0], "B was dropped unspilled: its blocks are free now");
    assert_eq!(s.spill_write_bytes_pending, one_start, "the queue never held more than its cap");

    r.drain();
    let s = r.cache.stats();
    // Every start evicted for spilling is spilled or counted as dropped; none is pending and none is lost.
    assert_eq!((s.evictions_pool_pressure, s.starts_spilled, s.spill_starts_dropped, s.spill_starts_pending), (2, 1, 1, 0));
    r.finish();
}

#[test]
fn a_writer_that_never_runs_cannot_stall_the_scheduler_and_its_spill_expires() {
    let mut r = rig("spill-hung-writer", 64 * MIB, 2);
    r.cache.spill_by_hand_for_test(u64::MAX);
    let (_, tip) = r.retain(10_000, 1, 1);
    let entries = r.entries(tip);

    // A lane needs both slots of each kind. One is free; the other is the start's.
    let mut tbl = BlockTable::new(16).unwrap();
    let exhausted = r.cache.ensure_span_blocks(&mut r.pools, &mut tbl, 0, 2 * BLOCK);
    assert!(matches!(exhausted, Err(CacheError::PoolExhausted(_))), "the start's blocks are with the writer");
    let s = r.cache.stats();
    assert_eq!((s.evictions_pool_pressure, s.spill_starts_pending, s.evict_us_max), (1, 1, 0));
    assert_eq!(r.refs(&entries), [1, 1]);
    // The lane is deferred, not failed: the scheduler asks this before it gives up on a lane.
    assert!(r.cache.spill_writes_hold_blocks());
    assert!(!r.cache.can_satisfy_span(&r.pools, &tbl, 0, 2 * BLOCK));

    // The disk never answers. The spill's deadline passes, and the scheduler takes its blocks back unread.
    r.cache.advance_test_clock_ms(DEFAULT_SPILL_WRITE_TIMEOUT.as_millis() as u64);
    assert_eq!(r.cache.poll_spill_writes(&mut r.pools), 0);
    let s = r.cache.stats();
    assert_eq!((s.spill_write_timeouts, s.spill_starts_dropped, s.spill_starts_pending, s.spill_writes_pending), (1, 1, 0, 0));
    assert_eq!(r.refs(&entries), [0, 0]);
    assert!(!r.cache.spill_writes_hold_blocks());
    r.cache.ensure_span_blocks(&mut r.pools, &mut tbl, 0, 2 * BLOCK).unwrap();
    assert_eq!(r.cache.run_spill_writer_for_test(usize::MAX), 0, "the cancelled writes left the queue");
    tbl.clear_entries(&mut r.pools).unwrap();
    r.finish();
}

#[test]
fn a_block_the_writer_has_taken_keeps_its_pin_when_its_spill_is_dropped() {
    let mut r = rig("spill-pin-outlives-drop", 64 * MIB, 4);
    r.cache.spill_by_hand_for_test(u64::MAX);
    let (_, tip) = r.retain(10_000, 1, 1);
    let entries = r.entries(tip);
    assert!(r.cache.evict_start(&mut r.pools, tip));
    let spill_id = *r.cache.pending_spills.keys().next().unwrap();

    // The writer takes and writes the first block. Its result is not collected yet, which is all the scheduler
    // can know of a block the writer holds.
    assert_eq!(r.cache.run_spill_writer_for_test(1), 1);
    r.cache.fail_pending_spill(&mut r.pools, spill_id);
    let mut refs = r.refs(&entries);
    refs.sort_unstable();
    assert_eq!(refs, [0, 1], "taken: still pinned. Still queued: cancelled, and unpinned at once");
    assert_eq!(r.cache.stats().spill_writes_pending, 1);
    let taken_key = *r.cache.pending_writes.keys().next().unwrap();
    let taken_file = r.cache.spill_store().unwrap().block_path(taken_key);
    assert_eq!(r.cache.run_spill_writer_for_test(usize::MAX), 0, "the two cancelled writes are never run");

    // Its result arrives: only now is the block free, and the file nobody wants is unlinked.
    assert_eq!(r.cache.poll_spill_writes(&mut r.pools), 1);
    assert_eq!(r.refs(&entries), [0, 0]);
    assert!(taken_file.exists());
    r.drain();
    assert!(!taken_file.exists());
    let s = r.cache.stats();
    assert_eq!((s.starts_spilled, s.spill_starts_dropped, s.spill_writes_pending), (0, 1, 0));
    assert_eq!(r.cache.spill_store().unwrap().entry_count(), 0);
    r.finish();
}

#[test]
fn a_spill_too_big_for_the_disk_leaves_the_spilled_starts_it_would_have_displaced() {
    // 8 MiB of disk. Start A (one block of each kind, 6 MiB) fits; start B (two of each, 12 MiB) never can.
    for max_spilled_starts in [DEFAULT_MAX_SPILLED_STARTS, 1] {
        let mut r = rig("spill-too-big-keeps-old", 8 * MIB, 8);
        r.cache.max_spilled_starts = max_spilled_starts;
        let (toks_a, tip_a) = r.retain(10_000, 1, 1);
        assert!(r.cache.evict_start(&mut r.pools, tip_a));
        assert_eq!(r.cache.spilled_start_count(), 1);

        let (_, tip_b) = r.retain(20_000, 2, 2);
        assert!(r.cache.evict_start(&mut r.pools, tip_b));
        assert_eq!(r.cache.spilled_start_count(), 1, "A was not trimmed or collected for a spill that cannot land");
        assert_eq!(r.restore(&toks_a), Some((BLOCK, fake_cs(1))), "and A still restores");
        r.finish();
    }
}

#[test]
fn a_spill_whose_write_fails_leaves_the_spilled_start_it_would_have_trimmed() {
    let mut r = rig("spill-write-fails-keeps-old", 64 * MIB, 8);
    r.cache.max_spilled_starts = 1;
    let (toks_a, tip_a) = r.retain(10_000, 1, 1);
    assert!(r.cache.evict_start(&mut r.pools, tip_a));
    assert_eq!(r.cache.spilled_start_count(), 1);

    // B would take A's place at its commit. Its Window write fails: something already sits at that path.
    r.cache.spill_by_hand_for_test(u64::MAX);
    let (_, tip_b) = r.retain(20_000, 1, 2);
    let entries_b = r.entries(tip_b);
    assert!(r.cache.evict_start(&mut r.pools, tip_b));
    let window_key = key_of(&r.cache.pending_spills.values().next().unwrap().start, BlockKind::Window);
    let in_the_way = r.cache.spill_store().unwrap().block_path(window_key);
    std::fs::write(&in_the_way, b"not a spill block").unwrap();
    r.drain();

    let s = r.cache.stats();
    assert_eq!((s.starts_spilled, s.spill_starts_dropped, s.spill_io_errors, s.spill_starts_pending), (1, 1, 1, 0));
    assert_eq!(r.refs(&entries_b), [0, 0]);
    assert_eq!(r.cache.spilled_start_count(), 1, "A was not trimmed for a spill that did not land");
    assert_eq!(r.cache.spill_store().unwrap().entry_count(), 3, "B's landed blocks are gone, A's three remain");
    std::fs::remove_file(&in_the_way).unwrap();
    assert_eq!(r.restore(&toks_a), Some((BLOCK, fake_cs(1))));
    r.drain();
    r.finish();
}

#[test]
fn reusing_a_spilled_block_makes_it_as_recent_as_the_start_that_reuses_it() {
    // A is one block; B extends A by one block, so B's spill reuses A's two files. Room for A, B and C less
    // 50 bytes: when C lands, disk GC must collect one block, and the least recently used one must not be a
    // block B shares.
    let mut r = rig("spill-touch-on-reuse", 3 * start_file_bytes(1) - 50, 8);
    let (toks_a, tip_a) = r.retain(10_000, 1, 1);
    let mut toks_b = toks_a[..BLOCK].to_vec();
    toks_b.extend((0..=BLOCK as u32).map(|i| 20_000 + i));
    let tip_b = retain_test_prompt(&mut r.cache, &mut r.pools, &mut r.tbl, &mut r.st, &toks_b, 2);

    assert!(r.cache.evict_start(&mut r.pools, tip_a));
    let writes_a = r.cache.spill_store().unwrap().stats().writes_committed;
    assert!(r.cache.evict_start(&mut r.pools, tip_b));
    assert_eq!(r.cache.spill_store().unwrap().stats().writes_committed, writes_a + 3, "B reused A's two block files");
    assert_eq!(r.cache.spilled_start_count(), 2);

    let (_, tip_c) = r.retain(30_000, 1, 3);
    assert!(r.cache.evict_start(&mut r.pools, tip_c));
    assert_eq!(r.cache.spilled_start_count(), 2, "A, the oldest, gave way; B and C are spilled");
    assert_eq!(r.restore(&toks_b), Some((2 * BLOCK, fake_cs(2))), "B kept the blocks it shares with A");
    r.finish();
}

#[test]
fn the_spill_index_never_outgrows_what_a_load_will_read() {
    let start = |id: u64, tick: u64| {
        let sp = SpilledStart {
            namespace: 0,
            pos: BLOCK,
            reasons: PROMPT,
            cs_key: SpillKey::full(100 + id),
            entries: vec![(BlockKind::Full, BlockIndex::new(0), SpillKey::full(id))],
            toks: vec![id as u32; BLOCK],
            last_used_tick: tick,
        };
        (id, Arc::new(sp))
    };
    let snapshot = |records| SpillIndexSnapshot {
        kvb: 1,
        next_spill_id: 9,
        tick: 9,
        full_attn_budget: u64::MAX,
        model_fingerprint: 0,
        records,
    };
    let record_len = 46 + 4 * BLOCK + 4 + 14;
    let fixed_len = SPILL_INDEX_PREFIX_LEN + 8 + 32;
    let whole = snapshot(vec![start(1, 5), start(2, 7), start(3, 6)]).into_bytes(MAX_SPILL_INDEX_BYTES);
    assert_eq!(whole.len(), fixed_len + 3 * record_len);
    assert_eq!(u32::from_le_bytes(whole[32..36].try_into().unwrap()), 3);

    // Room for two records: the least recently used start (id 1, tick 5) is the one left out.
    let trimmed = snapshot(vec![start(1, 5), start(2, 7), start(3, 6)]).into_bytes(fixed_len + 2 * record_len + 10);
    assert_eq!(trimmed.len(), fixed_len + 2 * record_len);
    assert_eq!(u32::from_le_bytes(trimmed[32..36].try_into().unwrap()), 2);
    let ids: Vec<u64> = (0..2)
        .map(|i| u64::from_le_bytes(trimmed[fixed_len + i * record_len..][..8].try_into().unwrap()))
        .collect();
    assert_eq!(ids, [3, 2], "kept oldest first, as a load expects");
}

#[test]
fn a_trimmed_spill_index_reloads_its_newest_starts_instead_of_losing_them_all() {
    let mut r = rig("spill-index-trim-reload", 64 * MIB, 8);
    // An index image with room for one start's record, not two.
    let record_len = 46 + 4 * BLOCK + 4 + 14 * 2;
    r.cache.spill_index_max_bytes = SPILL_INDEX_PREFIX_LEN + 8 + 32 + record_len + 10;
    let (_, tip_a) = r.retain(10_000, 1, 1);
    let (toks_b, tip_b) = r.retain(20_000, 1, 2);
    assert!(r.cache.evict_start(&mut r.pools, tip_a));
    assert!(r.cache.evict_start(&mut r.pools, tip_b));
    assert_eq!(r.cache.spilled_start_count(), 2, "this run still has both");
    r.cache.shutdown(&mut r.pools);
    assert_zero_pool_leaks(&r.pools);
    drop(r.cache);

    // A restart reads the index: the newest start is there. Before the trim an oversized index was taken for a
    // corrupt one and every spill block was removed.
    let store = SpillStore::open_with_kvb(&r.dir.0, 64 * MIB, 1).unwrap();
    let mut cache = ServeBlockCache::with_spill(store);
    assert_eq!(cache.spilled_start_count(), 1);
    assert_eq!(cache.spill_store().unwrap().entry_count(), 3, "the unlisted start's blocks were swept");
    let mut pools = BlockPools::with_capacities(8, 8, 1).unwrap();
    let mut tbl = BlockTable::new(16).unwrap();
    let mut st = LaneBlockState::default();
    assert_eq!(cache.match_and_bind(&mut pools, &mut tbl, &mut st, &toks_b), Some((BLOCK, fake_cs(2))));
    cache.release_lane(&mut pools, &mut tbl, &mut st);
    cache.shutdown(&mut pools);
    assert_zero_pool_leaks(&pools);
}

#[test]
fn the_writer_thread_spills_or_counts_every_start_and_shutdown_leaves_no_pin() {
    let mut r = rig("spill-writer-thread", 64 * MIB, 8);
    r.cache.spill_in_background(u64::MAX);
    let tips: Vec<SealedId> = (0..3u32).map(|i| r.retain(10_000 * (i + 1), 1, i as u8).1).collect();
    for tip in tips {
        assert!(r.cache.evict_start(&mut r.pools, tip));
    }
    // However far the writer got, shutdown stops it: the block it holds is waited for, the rest are dropped
    // unread, and every one of the three starts is spilled or counted.
    r.cache.shutdown(&mut r.pools);
    assert_zero_pool_leaks(&r.pools);
    let s = r.cache.stats();
    assert_eq!(s.starts_spilled + s.spill_starts_dropped, 3);
    assert_eq!((s.spill_starts_pending, s.spill_writes_pending, s.spill_write_bytes_pending), (0, 0, 0));
    let spilled = r.cache.spilled_start_count();
    assert_eq!(spilled as u64, s.starts_spilled);
    drop(r.cache);

    // What it committed is what a restart finds.
    let store = SpillStore::open_with_kvb(&r.dir.0, 64 * MIB, 1).unwrap();
    let cache = ServeBlockCache::with_spill(store);
    assert_eq!(cache.spilled_start_count(), spilled);
    assert_eq!(cache.spill_store().unwrap().entry_count(), 3 * spilled);
}
