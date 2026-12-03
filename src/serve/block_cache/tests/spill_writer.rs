//! Cold-spill rollback and block reuse LRU tests (red before SpillWriteBehind, green after).

use super::super::*;
use super::{assert_zero_pool_leaks, fake_cs, retain_test_prompt, ScratchDir};
use crate::spill::SPILL_HEADER_LEN;

const MIB: u64 = 1 << 20;

struct Rig {
    dir: ScratchDir,
    cache: ServeBlockCache,
    pools: BlockPools,
    tbl: BlockTable,
    st: LaneBlockState,
}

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
    fn retain(&mut self, base: u32, blocks: usize, tag: u8) -> (Vec<u32>, SealedId) {
        let toks: Vec<u32> = (0..=(blocks * BLOCK) as u32).map(|i| base + i).collect();
        let tip = retain_test_prompt(&mut self.cache, &mut self.pools, &mut self.tbl, &mut self.st, &toks, tag);
        (toks, tip)
    }

    fn restore(&mut self, toks: &[u32]) -> Option<(usize, Vec<u8>)> {
        let bound = self.cache.match_and_bind(&mut self.pools, &mut self.tbl, &mut self.st, toks);
        self.cache.release_lane(&mut self.pools, &mut self.tbl, &mut self.st);
        bound
    }

    fn finish(mut self) {
        self.cache.shutdown(&mut self.pools);
        assert_zero_pool_leaks(&self.pools);
        assert!(self.dir.0.exists());
    }
}

fn start_file_bytes(blocks: u64) -> u64 {
    let header = SPILL_HEADER_LEN as u64;
    let (full, window) = (BlockKind::Full.stride_bytes(1).unwrap(), BlockKind::Window.stride_bytes(1).unwrap());
    blocks * (full + header + window + header) + header + fake_cs(0).len() as u64
}

#[test]
fn a_spill_too_big_for_the_disk_leaves_the_spilled_starts_it_would_have_displaced() {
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

    // A used keys 2, 3, 4; B's Window write allocates key 5 or 6, so plant an unindexed obstacle on both.
    let p5 = r.cache.spill_store().unwrap().block_path(SpillKey::window(5));
    let p6 = r.cache.spill_store().unwrap().block_path(SpillKey::window(6));
    std::fs::write(&p5, b"not a spill block").unwrap();
    std::fs::write(&p6, b"not a spill block").unwrap();
    let (_, tip_b) = r.retain(20_000, 1, 2);
    assert!(r.cache.evict_start(&mut r.pools, tip_b));
    assert_eq!(r.cache.spilled_start_count(), 1, "A was not trimmed for a spill that did not land");
    assert_eq!(r.cache.spill_store().unwrap().entry_count(), 3, "B's landed blocks are gone, A's three remain");
    let _ = std::fs::remove_file(&p5);
    let _ = std::fs::remove_file(&p6);
    assert_eq!(r.restore(&toks_a), Some((BLOCK, fake_cs(1))));
    r.finish();
}

#[test]
fn reusing_a_spilled_block_makes_it_as_recent_as_the_start_that_reuses_it() {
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
