//! Trace generator binding ONLY production `src/blocks.rs` functions
//! (`BlockPool::new_with_sketches`, `BlockTable`, `sparse_block_window_plan`,
//! `select_sparse_topk_cpu`, `advance_contiguous_sketch_valid_len`,
//! `sparse_sketch_byte_offset`, `on_slot_restored_from_spill`, `take_free`,
//! `take_unzeroed`, `recompute_slot_sketch_cpu`, `compute_full_slot_wht2_sketch_cpu`,
//! `score_wht2_head_sketch_cpu`) to `specs/SparseTopk.tla` / `specs/SparseTopkTrace.tla`.

#[path = "blocks.rs"]
mod blocks;

use blocks::{
    advance_contiguous_sketch_valid_len, compute_full_slot_wht2_sketch_cpu, f32_to_f16_bits, key_row,
    score_wht2_head_sketch_cpu, select_sparse_topk_cpu, sparse_block_window_plan, sparse_sketch_byte_offset,
    BlockIndex, BlockKind, BlockPool, BlockTable, Kv, Slot, BLOCK, FULL_SKETCH_BYTES, HD, WHT2_HEAD_SKETCH_BYTES,
};

const CAPACITY: usize = 4;
const ANCHORS: usize = 1;
const RECENT: usize = 1;
const TOPK: usize = 1;
const MAX_BLOCKS: usize = 4;

/// Write 64-token KV rows into `slot_bytes`. When `high_needle` is true, plant the needle in
/// sub-block 2 (`t = 16..24`), matching the TLA+ 3-subblock partition (`0..16`, `16..40`, `40..64`).
fn write_pattern_kv(slot_bytes: &mut [u8], high_needle: bool) {
    slot_bytes.fill(0);
    for t in 0..BLOCK as u32 {
        let off = key_row(0, BlockKind::Full, 2, 0, Kv::Key, 0, t).expect("key_row") as usize;
        for d in 0..HD {
            let v = if high_needle && (16..24).contains(&t) {
                if d % 2 == 0 { 2.5f32 } else { -2.5f32 }
            } else if (d / 4) % 2 == 0 {
                0.25f32
            } else {
                -0.25f32
            };
            let bits = f32_to_f16_bits(v).to_le_bytes();
            slot_bytes[off + 2 * d] = bits[0];
            slot_bytes[off + 2 * d + 1] = bits[1];
        }
    }
}

fn eval_raw_sketch_score(head_sketch: &[u8]) -> f32 {
    let mut qp = [[0.0f32; HD]; 3];
    for (d, val) in qp[0].iter_mut().enumerate() {
        *val = if d % 2 == 0 { 1.0f32 } else { -1.0f32 };
    }
    let sink = [0.0f32; 3];
    score_wht2_head_sketch_cpu(head_sketch, 0, 0, &qp, &sink)
}

fn eval_discrete_sketch_score(head_sketch: &[u8]) -> u32 {
    if eval_raw_sketch_score(head_sketch) > 6.0 { 2 } else { 1 }
}

fn map_valid_len_to_sub(valid_len: u8) -> u32 {
    match valid_len {
        0 => 0,
        1..=16 => 1,
        17..=40 => 2,
        _ => 3,
    }
}

struct ModelMirror {
    pool: BlockPool,
    tbl: BlockTable,
    sk_base: [usize; CAPACITY],
    kv_ver: [u32; CAPACITY],
    true_score: [u32; CAPACITY],
    sk_ver: [u32; CAPACITY],
    built_mask: [u8; CAPACITY], // bit 0 = sub 1, bit 1 = sub 2, bit 2 = sub 3
    nblks: usize,
    mode: &'static str,
    selected: Vec<u32>,
    states: Vec<String>,
}

impl ModelMirror {
    fn new() -> Self {
        let pool = BlockPool::new_with_sketches(BlockKind::Full, CAPACITY, 2).expect("BlockPool::new_with_sketches");
        let tbl = BlockTable::new(MAX_BLOCKS as u32).expect("BlockTable::new");
        let mut m = Self {
            pool,
            tbl,
            sk_base: [0; CAPACITY],
            kv_ver: [0; CAPACITY],
            true_score: [0; CAPACITY],
            sk_ver: [0; CAPACITY],
            built_mask: [0; CAPACITY],
            nblks: 0,
            mode: "idle",
            selected: Vec::new(),
            states: Vec::new(),
        };
        m.record_state("Init", 0, 0, 0);
        m
    }

    fn slot_sk_score(&self, idx0: usize) -> u32 {
        if self.built_mask[idx0] == 0 {
            return 0;
        }
        let slot = Slot::new((idx0 + 1) as u32).unwrap();
        let bytes = self.pool.slot_sketch_bytes(slot).expect("slot_sketch_bytes");
        eval_discrete_sketch_score(&bytes[..WHT2_HEAD_SKETCH_BYTES])
    }

    fn fmt_seq<T: std::fmt::Display>(items: &[T]) -> String {
        let body: Vec<String> = items.iter().map(ToString::to_string).collect();
        format!("<<{}>>", body.join(", "))
    }

    fn fmt_mask(mask: u8) -> String {
        let mut elems = Vec::new();
        for bit in 1..=3u8 {
            if (mask & (1 << (bit - 1))) != 0 {
                elems.push(bit.to_string());
            }
        }
        format!("<<{}>>", elems.join(", "))
    }

    fn record_state(&mut self, action: &str, arg_blk: usize, arg_slot: usize, arg_score: u32) {
        let mut gen = [0u32; CAPACITY];
        let mut refs = [0u32; CAPACITY];
        let mut sk_score = [0u32; CAPACITY];
        let mut valid_sub = [0u32; CAPACITY];
        let mut mask_strs: Vec<String> = Vec::with_capacity(CAPACITY);
        for i in 0..CAPACITY {
            let s = Slot::new((i + 1) as u32).unwrap();
            let rec = self.pool.record(s).unwrap();
            gen[i] = rec.generation();
            refs[i] = rec.refs();
            sk_score[i] = self.slot_sk_score(i);
            valid_sub[i] = map_valid_len_to_sub(self.pool.slot_sketch_valid_len(s).unwrap());
            mask_strs.push(Self::fmt_mask(self.built_mask[i]));
        }
        let mut bt = [0u32; MAX_BLOCKS];
        let mut bt_gen = [0u32; MAX_BLOCKS];
        for b in 0..MAX_BLOCKS {
            if let Some(entry) = self.tbl.get(BlockKind::Full, BlockIndex::new(b as u32)).unwrap() {
                bt[b] = entry.slot().get();
                bt_gen[b] = entry.generation();
            }
        }
        self.states.push(format!(
            "  [action |-> \"{action}\", argBlk |-> {arg_blk}, argSlot |-> {arg_slot}, argScore |-> {arg_score}, \
             gen |-> {}, refs |-> {}, skBase |-> {}, kvVer |-> {}, trueScore |-> {}, skVer |-> {}, skScore |-> {}, \
             validSub |-> {}, builtMask |-> <<{}>>, nblks |-> {}, bt |-> {}, btGen |-> {}, mode |-> \"{}\", selected |-> {}]",
            Self::fmt_seq(&gen),
            Self::fmt_seq(&refs),
            Self::fmt_seq(&self.sk_base),
            Self::fmt_seq(&self.kv_ver),
            Self::fmt_seq(&self.true_score),
            Self::fmt_seq(&self.sk_ver),
            Self::fmt_seq(&sk_score),
            Self::fmt_seq(&valid_sub),
            mask_strs.join(", "),
            self.nblks,
            Self::fmt_seq(&bt),
            Self::fmt_seq(&bt_gen),
            self.mode,
            Self::fmt_seq(&self.selected),
        ));
    }

    fn append_block(&mut self, high_needle: bool, unzeroed_path: bool) {
        let want_score = if high_needle { 2u32 } else { 1u32 };
        let slot = if unzeroed_path {
            let mut found = None;
            for idx in 1..=CAPACITY as u32 {
                let cand = Slot::new(idx).unwrap();
                if self.pool.record(cand).unwrap().refs() == 0 {
                    let _ = self.pool.take_unzeroed(cand).expect("take_unzeroed");
                    found = Some(cand);
                    break;
                }
            }
            found.expect("free slot for take_unzeroed")
        } else {
            let (s, _) = self.pool.take_free().expect("take_free");
            s
        };
        let g = self.pool.record(slot).unwrap().generation();
        let i = (slot.get() - 1) as usize;
        self.sk_base[i] = sparse_sketch_byte_offset(slot.pool_index().get(), 0, 0).expect("sparse_sketch_byte_offset");
        let was_clean_on_take = self.pool.slot_sketch_valid_len(slot).unwrap() == 0
            && self.pool.slot_sketch_bytes(slot).unwrap().iter().all(|&b| b == 0);
        write_pattern_kv(self.pool.slot_bytes_mut(slot).unwrap(), high_needle);
        self.pool.record_mut(slot).unwrap().set_length(BLOCK as u32).unwrap();
        self.pool.record_mut(slot).unwrap().seal();
        if was_clean_on_take {
            self.pool.recompute_slot_sketch_cpu(slot).unwrap();
            self.sk_ver[i] = g;
        }
        self.built_mask[i] = 0b111;
        self.kv_ver[i] = g;
        self.true_score[i] = want_score;
        let bi = BlockIndex::new(self.nblks as u32);
        self.tbl.fill(&mut self.pool, bi, slot, g).unwrap();
        self.nblks += 1;
        self.mode = "idle";
        self.selected.clear();
        self.record_state("AppendBlock", 0, slot.get() as usize, want_score);
    }

    /// Reproduce Bug #1 precondition: passthrough lane sketches sub-block 1 (`0..16`, `valid_len = 16`),
    /// then runs passthrough across sub-block 2 (`16..40`, containing the needle at `16..24`) without sketching!
    fn append_lazy_passthrough_block(&mut self, high_needle: bool) {
        let want_score = if high_needle { 2u32 } else { 1u32 };
        let (slot, _) = self.pool.take_free().expect("take_free");
        let g = self.pool.record(slot).unwrap().generation();
        let i = (slot.get() - 1) as usize;
        self.sk_base[i] = sparse_sketch_byte_offset(slot.pool_index().get(), 0, 0).expect("sparse_sketch_byte_offset");
        write_pattern_kv(self.pool.slot_bytes_mut(slot).unwrap(), high_needle);
        self.pool.record_mut(slot).unwrap().set_length(BLOCK as u32).unwrap();
        self.pool.record_mut(slot).unwrap().seal();
        // Build ONLY sub-block 1 (`0..16`) into the sketch sidecar; sub-blocks 2..3 (`16..64`) remain zeroed!
        let mut sk = vec![0u8; FULL_SKETCH_BYTES];
        compute_full_slot_wht2_sketch_cpu(self.pool.slot_bytes(slot).unwrap(), 2, 16, &mut sk);
        self.pool.slot_sketch_bytes_mut(slot).unwrap().copy_from_slice(&sk);
        let mut v = 0u8;
        for ib in 0..16 {
            v = advance_contiguous_sketch_valid_len(v, ib);
        }
        self.pool.set_slot_sketch_valid_len(slot, v).unwrap();
        self.sk_ver[i] = 0;
        self.built_mask[i] = 0b001;
        self.kv_ver[i] = g;
        self.true_score[i] = want_score;
        let bi = BlockIndex::new(self.nblks as u32);
        self.tbl.fill(&mut self.pool, bi, slot, g).unwrap();
        self.nblks += 1;
        self.mode = "idle";
        self.selected.clear();
        self.record_state("AppendLazyPassthroughBlock", 0, slot.get() as usize, want_score);
    }

    /// Reproduce Bug #1 mixed-batch tail step: passthrough block `blk` steps `ib = 40..64` (sub-block 3)
    /// alongside a sparse peer. `k_update_full_sketch_dec` builds sub-block 3 (`40..64`) without touching
    /// sub-block 2 (`16..40`), and `advance_contiguous_sketch_valid_len` governs `slot_sketch_valid_len`!
    fn mixed_batch_step_sub3(&mut self, blk: usize) {
        let bi = BlockIndex::new(blk as u32);
        let entry = self.tbl.get(BlockKind::Full, bi).unwrap().expect("mapped block");
        let slot = entry.slot();
        let i = (slot.get() - 1) as usize;
        // Build a full temp sketch, then splice ONLY sub-blocks 5..8 (`40..64`) into `slot_sketch_bytes`,
        // leaving sub-blocks 2..5 (`16..40`) unbuilt — matching `k_update_full_sketch_dec`!
        let mut full_sk = vec![0u8; FULL_SKETCH_BYTES];
        compute_full_slot_wht2_sketch_cpu(self.pool.slot_bytes(slot).unwrap(), 2, BLOCK, &mut full_sk);
        {
            let dst = self.pool.slot_sketch_bytes_mut(slot).unwrap();
            for head_idx in 0..64usize {
                let base = head_idx * WHT2_HEAD_SKETCH_BYTES;
                // Copy `k_sk[5..8]` (`5 * 32 = 160 .. 256`) and `sc_sk[5..8]` (`256 + 10 .. 272`).
                dst[base + 160..base + 256].copy_from_slice(&full_sk[base + 160..base + 256]);
                dst[base + 266..base + 272].copy_from_slice(&full_sk[base + 266..base + 272]);
            }
        }
        let mut cur_valid = self.pool.slot_sketch_valid_len(slot).unwrap();
        for ib in 40..BLOCK {
            cur_valid = advance_contiguous_sketch_valid_len(cur_valid, ib);
        }
        self.pool.set_slot_sketch_valid_len(slot, cur_valid).unwrap();
        self.built_mask[i] |= 0b100;
        self.mode = "idle";
        self.selected.clear();
        self.record_state("MixedBatchStepSub3", blk, 0, 0);
    }

    fn spill_restore_block(&mut self, blk: usize, dst_slot_1based: u32, host_recompute: bool) {
        let bi = BlockIndex::new(blk as u32);
        let old_entry = self.tbl.get(BlockKind::Full, bi).unwrap().expect("mapped block");
        let old_slot = old_entry.slot();
        let saved_kv = self.pool.slot_bytes(old_slot).unwrap().to_vec();
        let saved_true = self.true_score[(old_slot.get() - 1) as usize];
        self.tbl.clear_kind_entry(&mut self.pool, bi).unwrap();

        let dst = Slot::new(dst_slot_1based).unwrap();
        // Zero dst KV bytes before `take_unzeroed` so `on_slot_restored_from_spill` proves real recomputation!
        self.pool.slot_bytes_mut(dst).unwrap().fill(0);
        let _ = self.pool.take_unzeroed(dst).unwrap();
        let g = self.pool.record(dst).unwrap().generation();
        let di = (dst.get() - 1) as usize;
        self.sk_base[di] = sparse_sketch_byte_offset(dst.pool_index().get(), 0, 0).expect("sparse_sketch_byte_offset");
        self.pool.slot_bytes_mut(dst).unwrap().copy_from_slice(&saved_kv);
        self.pool.record_mut(dst).unwrap().set_length(BLOCK as u32).unwrap();
        self.pool.record_mut(dst).unwrap().seal();
        self.kv_ver[di] = g;
        self.true_score[di] = saved_true;
        if host_recompute {
            // Production host restore path (`BlockPool::on_slot_restored_from_spill`) recomputes immediately.
            self.pool.on_slot_restored_from_spill(dst);
            if self.pool.slot_sketch_valid_len(dst).unwrap() == BLOCK as u8 {
                self.sk_ver[di] = g;
                self.built_mask[di] = 0b111;
            } else {
                self.sk_ver[di] = 0;
                self.built_mask[di] = 0;
            }
        } else {
            // GPU restore path marks `valid_len = 0` dirty so decode catches up via `k_build_full_sketch_slots`.
            self.pool.mark_slot_sketch_dirty(dst);
            self.sk_ver[di] = 0;
            self.built_mask[di] = 0;
        }
        self.tbl.fill(&mut self.pool, bi, dst, g).unwrap();
        self.mode = "idle";
        self.selected.clear();
        let act = if host_recompute { "HostSpillRestoreBlock" } else { "SpillRestoreBlock" };
        self.record_state(act, blk, dst.get() as usize, 0);
    }

    fn reset_lane(&mut self) {
        for b in 0..self.nblks {
            let bi = BlockIndex::new(b as u32);
            self.tbl.clear_kind_entry(&mut self.pool, bi).unwrap();
        }
        self.nblks = 0;
        self.mode = "idle";
        self.selected.clear();
        self.record_state("ResetLane", 0, 0, 0);
    }

    fn decode_step(&mut self) {
        let pos = self.nblks * BLOCK - 1;
        let plan = sparse_block_window_plan(pos, ANCHORS, RECENT, Some(TOPK));
        if plan.passthrough {
            self.mode = "passthrough";
            self.selected = (0..self.nblks as u32).collect();
            self.record_state("DecodeStep", 0, 0, 0);
            return;
        }
        // Catch up any dirty/incomplete mapped slots (`slot_sketch_valid_len < BLOCK`).
        for b in 0..self.nblks {
            let entry = self.tbl.get(BlockKind::Full, BlockIndex::new(b as u32)).unwrap().unwrap();
            let slot = entry.slot();
            if self.pool.slot_sketch_valid_len(slot).unwrap() < BLOCK as u8 {
                self.pool.recompute_slot_sketch_cpu(slot).unwrap();
                let idx0 = (slot.get() - 1) as usize;
                if self.pool.slot_sketch_valid_len(slot).unwrap() == BLOCK as u8 {
                    self.sk_ver[idx0] = self.kv_ver[idx0];
                    self.built_mask[idx0] = 0b111;
                }
            }
        }
        let far_scores: Vec<f32> = (plan.far_start_blk..(plan.far_start_blk + plan.n_far_blocks))
            .map(|b| {
                let entry = self.tbl.get(BlockKind::Full, BlockIndex::new(b as u32)).unwrap().unwrap();
                let bytes = self.pool.slot_sketch_bytes(entry.slot()).expect("slot_sketch_bytes");
                eval_raw_sketch_score(&bytes[..WHT2_HEAD_SKETCH_BYTES])
            })
            .collect();
        self.selected = select_sparse_topk_cpu(
            plan.anchor_blocks,
            plan.far_start_blk,
            plan.recent_start_blk,
            plan.total_blocks,
            plan.top_k,
            &far_scores,
        );
        self.mode = "sparse";
        self.record_state("DecodeStep", 0, 0, 0);
    }
}

fn main() {
    // Walk 1: passthrough across 1..=3 blocks -> active sparse at 4 blocks (far block 2 needle wins)
    // -> GPU dirty spill/restore + host `on_slot_restored_from_spill` -> reset & slot reuse via `take_unzeroed`.
    let mut w1 = ModelMirror::new();
    w1.append_block(false, false);
    w1.decode_step();
    w1.append_block(false, false);
    w1.decode_step();
    w1.append_block(true, false);
    w1.decode_step();
    w1.append_block(false, false);
    w1.decode_step();
    w1.spill_restore_block(2, 3, false);
    w1.decode_step();
    w1.spill_restore_block(2, 3, true);
    w1.decode_step();
    w1.reset_lane();
    w1.append_block(false, true);
    w1.append_block(true, true);
    w1.append_block(false, true);
    w1.append_block(false, true);
    w1.decode_step();

    // Walk 2: deterministic ascending tie-break when both far blocks have identical raw f32 score.
    let mut w2 = ModelMirror::new();
    for _ in 0..4 {
        w2.append_block(false, false);
    }
    w2.decode_step();

    // Walk 3 (Bug #1 regression trace): passthrough lazy block 1 plants a needle in sub-block 2 (`16..24`),
    // steps sub-block 3 (`40..64`) in a mixed batch (`advance_contiguous_sketch_valid_len` keeps `valid_len = 16`),
    // then grows past budget and catches up block 1 before scoring to retrieve block 1's needle!
    let mut w3 = ModelMirror::new();
    w3.append_block(false, false);
    w3.append_lazy_passthrough_block(true);
    w3.mixed_batch_step_sub3(1);
    w3.decode_step();
    w3.append_block(false, false);
    w3.decode_step();
    w3.append_block(false, false);
    w3.decode_step();

    println!("------------------------- MODULE SparseTopkTraceData -------------------------");
    println!("EXTENDS Integers, Sequences");
    println!("Traces == <<");
    println!("  <<\n{}\n  >>,", w1.states.join(",\n"));
    println!("  <<\n{}\n  >>,", w2.states.join(",\n"));
    println!("  <<\n{}\n  >>", w3.states.join(",\n"));
    println!(">>");
    println!("=============================================================================");
    eprintln!(
        "sparsetopk-traces: emitted 3 traces ({} + {} + {} states)",
        w1.states.len(),
        w2.states.len(),
        w3.states.len()
    );
}
