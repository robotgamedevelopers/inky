//! Engine-backed speculative verification driver, draft producers, and Layer 3 paged
//! verification harness (`PR #42` / `PR #80` / `t-audit-pr42-port`).

use crate::blocks::{BlockIndex, BlockKind, BlockPools, BLOCK, WINDOW};
use crate::engine::{Engine, Lane, Span};
use crate::metal::wait_completed;
use crate::sampler::{checked_argmax_masked, Sampler};
use crate::scheduler::{
    accept_greedy, logit_hash, plan_verify, SpecEmitState, VerifyCand,
};
use objc2_metal::MTLCommandBuffer;

/// Pluggable draft token producer for speculative verification (`t-audit-pr42-port`).
pub trait DraftProducer {
    /// Propose up to `max_k` draft tokens following `history` (whose last element is the
    /// committed token at `p0`).
    fn propose(&mut self, history: &[u32], max_k: usize) -> Vec<u32>;
}

/// Deterministic fixed draft producer for synthetic gate & fault-injection tests.
#[cfg_attr(not(test), allow(dead_code))]
pub struct FixedDraftProducer {
    pub drafts: Vec<u32>,
}

impl DraftProducer for FixedDraftProducer {
    fn propose(&mut self, _history: &[u32], max_k: usize) -> Vec<u32> {
        self.drafts[..self.drafts.len().min(max_k)].to_vec()
    }
}

/// Prompt/context suffix n-gram draft producer: scans `history` from most recent to oldest
/// for the longest matching suffix (3-gram down to 1-gram) and proposes the immediately
/// following `1..=max_k` tokens with zero extra model weights or GPU dispatches.
pub struct NgramDraftProducer {
    pub max_order: usize,
    pub fallback_tok: u32,
}

impl NgramDraftProducer {
    pub fn new(max_order: usize, fallback_tok: u32) -> Self {
        Self {
            max_order: max_order.max(1),
            fallback_tok,
        }
    }
}

impl DraftProducer for NgramDraftProducer {
    fn propose(&mut self, history: &[u32], max_k: usize) -> Vec<u32> {
        if max_k == 0 || history.is_empty() {
            return Vec::new();
        }
        let max_n = self.max_order.min(history.len().saturating_sub(1));
        for order in (1..=max_n).rev() {
            let needle = &history[history.len() - order..];
            let search_end = history.len() - order;
            for start in (0..search_end).rev() {
                if &history[start..start + order] == needle {
                    let avail = (history.len() - (start + order)).min(max_k);
                    if avail > 0 {
                        return history[start + order..start + order + avail].to_vec();
                    }
                }
            }
        }
        vec![self.fallback_tok; max_k]
    }
}

/// Stochastic draft producer backed by `Sampler::draft` over per-position draft logits,
/// sharing `(logit_desc, token_id_asc)` `top_k` tie-breaking with target verification.
#[allow(dead_code)]
pub struct SamplerDraftProducer<'a> {
    pub draft_sampler: &'a mut Sampler,
    pub draft_logits: &'a [&'a [f32]],
}

impl DraftProducer for SamplerDraftProducer<'_> {
    fn propose(&mut self, _history: &[u32], max_k: usize) -> Vec<u32> {
        let n = self.draft_logits.len().min(max_k);
        let mut out = Vec::with_capacity(n);
        for row in &self.draft_logits[..n] {
            match self.draft_sampler.sample_next(row) {
                Ok(tok) => out.push(tok),
                Err(_) => break,
            }
        }
        out
    }
}

/// One lane submitted to [`verify_step`] or [`verify_step_sampled`].
/// `cs_before` is the convolution state from immediately before `p0`.
pub struct VerifyIn<'a> {
    pub lane: &'a Lane,
    pub p0: usize,
    pub cs_before: &'a [u8],
    pub drafts: &'a [u32],
    /// Thinking-close id skipped by the greedy argmax, as `k_dspark_reject` skips `ban_tok`.
    pub ban: Option<u32>,
}

/// Outcome of one lane in a completed verify step (`None` means the lane waited for a later step).
#[derive(Clone, Debug)]
pub struct VerifyKept {
    pub p0: usize,
    pub k: usize,
    pub emitted: Vec<u32>,
    pub n_keep: usize,
    pub finished: bool,
    pub hashes: Vec<u64>,
    pub bonus: Option<u32>,
}

/// Execute one greedy (`temp == 0`) speculative verification step over Layer 2 contiguous or
/// Layer 3 paged lanes (`spans * (1 + k) <= eng.verify_row_capacity()`, checking `wait_completed`
/// and rolling back `n_keep = 0` on any Metal failure).
pub fn verify_step(
    eng: &Engine,
    lanes: &[VerifyIn<'_>],
    stop: &[u32],
) -> Vec<Option<Result<VerifyKept, String>>> {
    let cands: Vec<VerifyCand> = lanes
        .iter()
        .enumerate()
        .map(|(i, v)| VerifyCand {
            lane: i,
            p0: v.p0,
            k: v.drafts.len(),
            kv_cap: eng.on(v.lane).kv_capacity(),
        })
        .collect();
    let plans = plan_verify(&cands, eng.verify_row_capacity(), eng.hgemm);
    let mut out = vec![None; lanes.len()];
    if plans.is_empty() {
        return out;
    }
    let k = plans[0].k;
    let spans: Vec<Span<'_>> = plans
        .iter()
        .map(|p| Span {
            lane: lanes[p.lane].lane,
            p0: p.p0,
            t: 1 + k,
        })
        .collect();
    let cb = eng.gpu.cmd();
    // Snapshot lane KV + CS + tokens BEFORE staging draft tokens and pre-p0 CS into shared buffers.
    eng.encode_verify(&cb, &spans, k);
    for p in &plans {
        let v = &lanes[p.lane];
        let run = eng.on(v.lane);
        run.set_cs(v.cs_before);
        if k > 0 {
            run.set_tokens(p.p0 + 1, &v.drafts[..k]);
        }
    }
    cb.commit();
    let gpu = wait_completed(&cb, "verify", plans[0].p0);
    for (si, p) in plans.iter().enumerate() {
        let result = gpu.clone().and_then(|()| {
            let base = si * (1 + k);
            let logits: Vec<Vec<f32>> = (0..=k).map(|r| eng.span_logits(base + r).to_vec()).collect();
            let lane_in = &lanes[p.lane];
            let argmaxes: Result<Vec<u32>, String> = logits
                .iter()
                .map(|row| {
                    checked_argmax_masked(row, eng.never_token(), lane_in.ban).map_err(String::from)
                })
                .collect();
            let keep = accept_greedy(&lane_in.drafts[..k], &argmaxes?, stop);
            let hashes = keep.rows.iter().map(|&r| logit_hash(&logits[r])).collect();
            Ok(VerifyKept {
                p0: p.p0,
                k,
                emitted: keep.emitted,
                n_keep: keep.n_keep,
                finished: keep.finished,
                hashes,
                bonus: keep.bonus,
            })
        });
        eng.rollback_verify(
            lanes[p.lane].lane,
            si,
            result.as_ref().map_or(0, |kept| kept.n_keep),
        );
        out[p.lane] = Some(result);
    }
    out
}

/// Execute one stochastic (`temp > 0` or `temp == 0`) speculative verification step for a lane
/// using `Sampler::verify_round` over target logits and the draft model's `draft_logits`,
/// preserving exact target distribution and `(logit_desc, token_id_asc)` `top_k` tie-breaking.
pub fn verify_step_sampled(
    eng: &Engine,
    v: &VerifyIn<'_>,
    draft_logits: &[&[f32]],
    sampler: &mut Sampler,
    stop: &[u32],
) -> Result<Option<VerifyKept>, String> {
    assert_eq!(draft_logits.len(), v.drafts.len());
    let cands = [VerifyCand {
        lane: 0,
        p0: v.p0,
        k: v.drafts.len(),
        kv_cap: eng.on(v.lane).kv_capacity(),
    }];
    let plans = plan_verify(&cands, eng.verify_row_capacity(), eng.hgemm);
    let Some(p) = plans.first().copied() else {
        return Ok(None);
    };
    let k = p.k;
    let cb = eng.gpu.cmd();
    eng.encode_verify(&cb, &[Span { lane: v.lane, p0: p.p0, t: 1 + k }], k);
    let run = eng.on(v.lane);
    run.set_cs(v.cs_before);
    if k > 0 {
        run.set_tokens(p.p0 + 1, &v.drafts[..k]);
    }
    cb.commit();
    if let Err(err) = wait_completed(&cb, "verify", p.p0) {
        eng.rollback_verify(v.lane, 0, 0);
        return Err(err);
    }
    let logits: Vec<Vec<f32>> = (0..=k).map(|r| eng.span_logits(r).to_vec()).collect();
    let argmaxes: Result<Vec<u32>, String> = logits
        .iter()
        .map(|row| checked_argmax_masked(row, eng.never_token(), v.ban).map_err(String::from))
        .collect();
    let argmaxes = argmaxes?;
    if sampler.greedy() {
        let keep = accept_greedy(&v.drafts[..k], &argmaxes, stop);
        let hashes = keep.rows.iter().map(|&r| logit_hash(&logits[r])).collect();
        eng.rollback_verify(v.lane, 0, keep.n_keep);
        return Ok(Some(VerifyKept {
            p0: p.p0,
            k,
            emitted: keep.emitted,
            n_keep: keep.n_keep,
            finished: keep.finished,
            hashes,
            bonus: keep.bonus,
        }));
    }
    let target_refs: Vec<&[f32]> = logits.iter().map(Vec::as_slice).collect();
    let raw_emitted = sampler.verify_round_with_ban(&v.drafts[..k], &target_refs, &draft_logits[..k], v.ban);
    let mut emitted = Vec::with_capacity(raw_emitted.len());
    let mut rows = Vec::with_capacity(raw_emitted.len());
    let mut finished = false;
    let mut stopped_in_drafts = false;
    for (idx, &tok) in raw_emitted.iter().enumerate() {
        emitted.push(tok);
        rows.push(idx);
        if stop.contains(&tok) {
            finished = true;
            if idx + 1 < raw_emitted.len() {
                stopped_in_drafts = true;
            }
            break;
        }
    }
    let n_keep = if stopped_in_drafts {
        1 + emitted.len()
    } else {
        emitted.len()
    };
    let bonus = if stopped_in_drafts {
        None
    } else {
        emitted.last().copied()
    };
    let hashes = rows.iter().map(|&r| logit_hash(&logits[r])).collect();
    eng.rollback_verify(v.lane, 0, n_keep);
    Ok(Some(VerifyKept {
        p0: p.p0,
        k,
        emitted,
        n_keep,
        finished,
        hashes,
        bonus,
    }))
}

/// Layer 3 paged lane wrapper for speculative verification + rollback across `Window`, `Full`,
/// and recurrent `cs` state (`t-audit-pr42-port`).
///
/// Tracks newly allocated unsealed draft blocks so a rejected tail releases blocks strictly past
/// `accepted_end`, keeps `Window` blocks live across `EXT = 1024` until `accepted_end` actually
/// passes the window, and never seals a rejected block.
pub(crate) fn ensure_verify_span_blocks(
    pools: &mut BlockPools,
    tbl: &mut crate::blocks::BlockTable,
    p0: usize,
    t: usize,
) -> Vec<(BlockKind, BlockIndex)> {
    let lo_blk = p0 / BLOCK;
    let hi_blk = (p0 + t - 1) / BLOCK;
    let mut allocated = Vec::new();
    for b in lo_blk..=hi_blk {
        let bi = BlockIndex::new(b as u32);
        for kind in [BlockKind::Full, BlockKind::Window] {
            if let Some(entry) = tbl.get(kind, bi).expect("block in table range") {
                let rec = pools.of(kind).record(entry.slot()).expect("slot record");
                assert_eq!(rec.generation(), entry.generation(), "stale block entry");
                assert!(!rec.sealed(), "verify/step must never write into a sealed {kind:?} block");
            } else {
                let pool = pools.of_mut(kind);
                let slot = match pool.lowest_free() {
                    Some(s) => s,
                    None => pool.grow().expect("grow Layer 3 block pool for verify"),
                };
                let _ = pool.take(slot).expect("take zeroed slot for verify");
                let gen = pool.record(slot).unwrap().generation();
                tbl.fill(pool, bi, slot, gen)
                    .expect("fill newly allocated verify block");
                allocated.push((kind, bi));
            }
        }
    }
    allocated
}

pub(crate) fn prune_verify_expired_window(
    pools: &mut BlockPools,
    tbl: &mut crate::blocks::BlockTable,
    end_pos: usize,
) {
    if end_pos == 0 {
        return;
    }
    let min_win_blk = crate::blocks::first_live_window_block_at(end_pos, WINDOW, BLOCK);
    if min_win_blk == 0 {
        return;
    }
    for b in 0..min_win_blk {
        let bi = BlockIndex::new(b as u32);
        if tbl.get(BlockKind::Window, bi).unwrap().is_some() {
            tbl.clear_kind_entry(&mut pools.window, bi).unwrap();
        }
    }
}

pub(crate) fn record_verify_step_one_metadata<D>(
    pools: &mut BlockPools,
    tbl: &mut crate::blocks::BlockTable,
    written: &mut usize,
    window_pos: &mut usize,
    pos: usize,
    retain_window_at: usize,
    mut sync_dirty: D,
) -> Result<(), String>
where
    D: FnMut(BlockKind, &crate::blocks::BlockPool, &mut crate::blocks::BlockTable) -> Result<usize, String>,
{
    let end = pos + 1;
    *written = end;
    let b = pos / BLOCK;
    let bi = BlockIndex::new(b as u32);
    let block_len = (end - b * BLOCK).min(BLOCK) as u32;
    for kind in [BlockKind::Full, BlockKind::Window] {
        let e = tbl.get(kind, bi).unwrap().expect("active block entry");
        pools
            .of_mut(kind)
            .record_mut(e.slot())
            .unwrap()
            .set_length(block_len)
            .expect("set block length");
    }
    let eff_win_pos = retain_window_at.min(end);
    prune_verify_expired_window(pools, tbl, eff_win_pos);
    *window_pos = eff_win_pos;
    crate::blocks::validate_committed_blocks_at(tbl, pools, eff_win_pos, WINDOW, BLOCK)?;
    if tbl.dirty_range(BlockKind::Full).is_some() {
        sync_dirty(BlockKind::Full, &pools.full, tbl)?;
    }
    if tbl.dirty_range(BlockKind::Window).is_some() {
        sync_dirty(BlockKind::Window, &pools.window, tbl)?;
    }
    Ok(())
}

pub struct PagedVerifyLane<'a> {
    pub eng: &'a Engine,
    pub lane: Lane,
    pub written: usize,
    pub window_pos: usize,
}

impl<'a> PagedVerifyLane<'a> {
    pub fn new(eng: &'a Engine, cap: usize) -> Self {
        let lane = Lane::new_blocked(eng, cap);
        Self {
            eng,
            lane,
            written: 0,
            window_pos: 0,
        }
    }

    /// Ensure unsealed `Full` and `Window` blocks exist in `self.lane.block_table` for `[p0, p0 + t)`,
    /// returning the list of `(kind, BlockIndex)` entries newly allocated for this span.
    pub fn ensure_span_blocks(&self, p0: usize, t: usize) -> Vec<(BlockKind, BlockIndex)> {
        let mut pools = self.eng.block_pool().borrow_mut();
        let mut tbl = self.lane.block_table().borrow_mut();
        ensure_verify_span_blocks(&mut pools, &mut tbl, p0, t)
    }

    fn step_one_retaining_window_at(
        &mut self,
        pos: usize,
        retain_window_at: usize,
        logits: bool,
    ) -> Result<(), String> {
        let _ = self.ensure_span_blocks(pos, 1);
        let cb = self.eng.gpu.cmd();
        self.eng
            .encode_spans(&cb, &[Span { lane: &self.lane, p0: pos, t: 1 }], logits, false);
        cb.commit();
        wait_completed(&cb, "paged step1", pos)?;
        let mut pools = self.eng.block_pool().borrow_mut();
        let mut tbl = self.lane.block_table().borrow_mut();
        record_verify_step_one_metadata(
            &mut pools,
            &mut tbl,
            &mut self.written,
            &mut self.window_pos,
            pos,
            retain_window_at,
            |kind, pool, tbl| Engine::upload_dirty_lane_table_kind(&self.lane, kind, pool, tbl),
        )
    }

    /// Run one 1-token reference/decode step at `pos` (`encode_spans` of `t = 1`), updating
    /// `SlotRecord::length` and retiring expired `Window` blocks past `pos + 1`.
    pub fn step_one(&mut self, pos: usize, logits: bool) -> Result<(), String> {
        self.step_one_retaining_window_at(pos, pos + 1, logits)
    }

    /// Encode anchor token `anchor_pos` while preserving `anchor_pos`'s required sliding window
    /// (e.g. `Window` block `0` at `anchor_pos = 1086`, where `pos + 1 = 1087` would otherwise
    /// retire block `0` before replay of `[1086, 1086 + 1 + k)` runs) until
    /// [`Self::finish_verify_rollback`] completes the replay.
    pub fn step_replay_anchor(&mut self, anchor_pos: usize, logits: bool) -> Result<(), String> {
        self.step_one_retaining_window_at(anchor_pos, anchor_pos, logits)
    }

    /// Reconcile `BlockTable` and `BlockPools` after `rollback_verify` commits `accepted_end`:
    /// releases any newly allocated draft blocks strictly past `accepted_end`, leaves retained
    /// blocks unsealed with exact `SlotRecord::length`, and retires expired `Window` blocks
    /// from `self.window_pos` up to `target_end` once replay completes.
    pub fn finish_verify_rollback(
        &mut self,
        allocated: &[(BlockKind, BlockIndex)],
        pre_written: usize,
        accepted_end: usize,
    ) {
        let target_end = if accepted_end == 0 {
            pre_written
        } else {
            accepted_end
        };
        let p0 = self.window_pos.min(pre_written.saturating_sub(1)).min(target_end);
        let fin = {
            let mut pools = self.eng.block_pool().borrow_mut();
            let mut tbl = self.lane.block_table().borrow_mut();
            crate::blocks::finalize_verify_blocks_at(
                &mut pools,
                &mut tbl,
                allocated,
                p0,
                target_end,
                WINDOW,
                BLOCK,
                |_, _, _| {},
                |kind, pool, tbl| Engine::upload_dirty_lane_table_kind(&self.lane, kind, pool, tbl),
            )
            .unwrap_or_else(|err| panic!("{err}"))
        };
        self.written = fin.committed_len;
        self.window_pos = fin.committed_len;
    }

    pub fn prune_expired_window(&mut self, end_pos: usize) {
        let mut pools = self.eng.block_pool().borrow_mut();
        let mut tbl = self.lane.block_table().borrow_mut();
        prune_verify_expired_window(&mut pools, &mut tbl, end_pos);
        self.window_pos = end_pos;
    }

    pub fn release(self) {
        let mut pools = self.eng.block_pool().borrow_mut();
        self.lane
            .block_table()
            .borrow_mut()
            .clear_entries(&mut pools)
            .unwrap();
    }
}

/// Drive a multi-step speculative loop with `DraftProducer` and `SpecEmitState` on a Layer 2
/// lane, returning `(emitted_tokens, finish_reason)` for end-to-end verification against 1-token
/// sequential execution.
pub fn run_speculative_loop(
    eng: &Engine,
    prompt: &[u32],
    max_tokens: usize,
    ctx: usize,
    k_target: usize,
    stop: &[u32],
    drafter: &mut dyn DraftProducer,
) -> Result<(Vec<u32>, &'static str), String> {
    assert!(!prompt.is_empty());
    let lane = Lane::new(eng);
    let run = eng.on(&lane);
    run.reserve(ctx, false);
    run.set_tokens(0, prompt);
    for pos in 0..prompt.len() - 1 {
        let cb = eng.gpu.cmd();
        eng.encode_spans(&cb, &[Span { lane: &lane, p0: pos, t: 1 }], false, false);
        cb.commit();
        wait_completed(&cb, "spec prefill", pos)?;
    }
    let mut cs_before = run.get_cs();
    let mut p0 = prompt.len() - 1;
    {
        let cb = eng.gpu.cmd();
        eng.encode_spans(&cb, &[Span { lane: &lane, p0, t: 1 }], false, false);
        cb.commit();
        wait_completed(&cb, "spec anchor", p0)?;
    }
    let mut history = prompt.to_vec();
    let mut emit_state = SpecEmitState::new(prompt.len(), max_tokens, ctx);
    let mut delivered = Vec::new();
    loop {
        let k_max = emit_state.clamp_draft_count(k_target);
        let drafts = drafter.propose(&history, k_max);
        let res = verify_step(
            eng,
            &[VerifyIn {
                lane: &lane,
                p0,
                cs_before: &cs_before,
                drafts: &drafts,
                ban: None,
            }],
            stop,
        )
        .pop()
        .unwrap()
        .ok_or_else(|| String::from("verify planner made no progress"))??;
        emit_state.emit_q.extend(res.emitted.iter().copied());
        if let Some(reason) = emit_state.drain_queue(stop, |tok| {
            delivered.push(tok);
            history.push(tok);
            true
        }) {
            return Ok((delivered, reason));
        }
        // Encode the accepted bonus token at `p0 + n_keep` while capturing `cs_before` for the next verify round.
        let bonus = res.bonus.expect("unfinished verify step has bonus token");
        let next_p0 = res.p0 + res.n_keep;
        cs_before = run.get_cs();
        run.set_tokens(next_p0, &[bonus]);
        let cb = eng.gpu.cmd();
        eng.encode_spans(&cb, &[Span { lane: &lane, p0: next_p0, t: 1 }], false, false);
        cb.commit();
        wait_completed(&cb, "spec bonus", next_p0)?;
        p0 = next_p0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ngram_draft_producer_proposes_longest_matching_suffix_continuation() {
        let mut fixed = FixedDraftProducer { drafts: vec![11, 22, 33] };
        assert_eq!(fixed.propose(&[1, 2], 2), vec![11, 22]);
        assert_eq!(fixed.propose(&[1, 2], 5), vec![11, 22, 33]);

        let mut prod = NgramDraftProducer::new(3, 99);
        // History has pattern `[10, 20, 30, 40, 50]` earlier and ends with `[20, 30]`.
        let hist = [5u32, 10, 20, 30, 40, 50, 7, 20, 30];
        assert_eq!(prod.propose(&hist, 3), vec![40, 50, 7]);
        assert_eq!(prod.propose(&hist, 1), vec![40]);
        assert_eq!(prod.propose(&hist, 0), Vec::<u32>::new());
        // Unseen suffix falls back deterministically.
        assert_eq!(prod.propose(&[1, 2, 88], 2), vec![99, 99]);
    }

    #[test]
    fn paged_verify_replay_retains_anchor_1086_window_until_replay_completes() {
        use crate::blocks::{BlockTable, CLEARED_GPU_TABLE_ENTRY, KVB_FP16};
        use crate::engine::{sync_span_table_slices, validate_lane_block_span};

        const ANCHOR: usize = 1086;
        const K: usize = 3;
        const N_BLOCKS: u32 = 20;

        let setup_prefilled = || {
            let mut pools = BlockPools::records_only_with_capacities(24, 24, KVB_FP16).unwrap();
            let mut tbl = BlockTable::new(N_BLOCKS).unwrap();
            let mut fg = vec![CLEARED_GPU_TABLE_ENTRY; N_BLOCKS as usize];
            let mut wg = vec![CLEARED_GPU_TABLE_ENTRY; N_BLOCKS as usize];
            let _ = ensure_verify_span_blocks(&mut pools, &mut tbl, 0, ANCHOR);
            sync_span_table_slices(&mut tbl, &pools, 0, ANCHOR, &mut fg, &mut wg).unwrap();
            for b in 0..=(ANCHOR - 1) / BLOCK {
                let bi = BlockIndex::new(b as u32);
                let blen = (ANCHOR - b * BLOCK).min(BLOCK) as u32;
                for kind in [BlockKind::Full, BlockKind::Window] {
                    let e = tbl.get(kind, bi).unwrap().unwrap();
                    pools.of_mut(kind).record_mut(e.slot()).unwrap().set_length(blen).unwrap();
                }
            }
            prune_verify_expired_window(&mut pools, &mut tbl, ANCHOR);
            assert!(
                tbl.get(BlockKind::Window, BlockIndex::new(0)).unwrap().is_some(),
                "Window block 0 must remain live at anchor 1086"
            );
            (pools, tbl, fg, wg, ANCHOR, ANCHOR)
        };

        // 1. Negative control: ordinary step_one (`retain_window_at = ANCHOR + 1 = 1087`) retires Window block 0,
        //    so replaying `[1086, 1090)` immediately fails with `missing required Window block 0`.
        {
            let (mut pools, mut tbl, mut fg, mut wg, mut written, mut win_pos) = setup_prefilled();
            let _ = ensure_verify_span_blocks(&mut pools, &mut tbl, ANCHOR, 1);
            sync_span_table_slices(&mut tbl, &pools, ANCHOR, 1, &mut fg, &mut wg).unwrap();
            record_verify_step_one_metadata(
                &mut pools,
                &mut tbl,
                &mut written,
                &mut win_pos,
                ANCHOR,
                ANCHOR + 1,
                |kind, pool, tbl| match kind {
                    BlockKind::Full => tbl.sync_dirty_to_slice(kind, pool, &mut fg).map_err(|e| format!("{e}")),
                    BlockKind::Window => tbl.sync_dirty_to_slice(kind, pool, &mut wg).map_err(|e| format!("{e}")),
                },
            )
            .unwrap();
            let _ = ensure_verify_span_blocks(&mut pools, &mut tbl, ANCHOR, 1 + K);
            let err = validate_lane_block_span(&tbl, &pools, ANCHOR, 1 + K).unwrap_err();
            assert_eq!(err, "Layer 3 span [1086, 1090) missing required Window block 0");
        }

        // 2. Reference 1-token path (`1086`, `1087`, `1088`) vs replay candidate (`step_replay_anchor` at `1086`,
        //    replay `[1086, 1090)` with `n_keep = 2` -> `accepted_end = 1088`, then `1088`).
        let (mut ref_pools, mut ref_tbl, mut ref_fg, mut ref_wg, mut ref_written, mut ref_win) = setup_prefilled();
        for pos in [ANCHOR, ANCHOR + 1] {
            let _ = ensure_verify_span_blocks(&mut ref_pools, &mut ref_tbl, pos, 1);
            sync_span_table_slices(&mut ref_tbl, &ref_pools, pos, 1, &mut ref_fg, &mut ref_wg).unwrap();
            record_verify_step_one_metadata(
                &mut ref_pools,
                &mut ref_tbl,
                &mut ref_written,
                &mut ref_win,
                pos,
                pos + 1,
                |kind, pool, tbl| match kind {
                    BlockKind::Full => tbl.sync_dirty_to_slice(kind, pool, &mut ref_fg).map_err(|e| format!("{e}")),
                    BlockKind::Window => tbl.sync_dirty_to_slice(kind, pool, &mut ref_wg).map_err(|e| format!("{e}")),
                },
            )
            .unwrap();
        }
        assert!(ref_tbl.get(BlockKind::Window, BlockIndex::new(0)).unwrap().is_none());

        let (mut cand_pools, mut cand_tbl, mut cand_fg, mut cand_wg, mut cand_written, mut cand_win) =
            setup_prefilled();
        let _ = ensure_verify_span_blocks(&mut cand_pools, &mut cand_tbl, ANCHOR, 1);
        sync_span_table_slices(&mut cand_tbl, &cand_pools, ANCHOR, 1, &mut cand_fg, &mut cand_wg).unwrap();
        // Replay anchor preserves `retain_window_at = ANCHOR` (`1086`), keeping Window block 0 resident!
        record_verify_step_one_metadata(
            &mut cand_pools,
            &mut cand_tbl,
            &mut cand_written,
            &mut cand_win,
            ANCHOR,
            ANCHOR,
            |kind, pool, tbl| match kind {
                BlockKind::Full => tbl.sync_dirty_to_slice(kind, pool, &mut cand_fg).map_err(|e| format!("{e}")),
                BlockKind::Window => tbl.sync_dirty_to_slice(kind, pool, &mut cand_wg).map_err(|e| format!("{e}")),
            },
        )
        .unwrap();
        assert_eq!(cand_written, 1087);
        assert_eq!(cand_win, 1086);
        assert!(cand_tbl.get(BlockKind::Window, BlockIndex::new(0)).unwrap().is_some());

        let pre_written = cand_written;
        let allocated = ensure_verify_span_blocks(&mut cand_pools, &mut cand_tbl, ANCHOR, 1 + K);
        // Span `[1086, 1090)` now validates cleanly with Window block 0 still resident!
        sync_span_table_slices(&mut cand_tbl, &cand_pools, ANCHOR, 1 + K, &mut cand_fg, &mut cand_wg)
            .expect("replay span [1086, 1090) must retain Window block 0");

        let accepted_end = ANCHOR + 2; // 1088: rejects block 17 AND retires Window block 0!
        let p0 = cand_win.min(pre_written.saturating_sub(1)).min(accepted_end);
        let fin = crate::blocks::finalize_verify_blocks_to_slices_at(
            &mut cand_pools,
            &mut cand_tbl,
            &allocated,
            p0,
            accepted_end,
            WINDOW,
            BLOCK,
            &mut cand_fg,
            &mut cand_wg,
            |_, _, _| {},
        )
        .unwrap();
        cand_written = fin.committed_len;
        cand_win = fin.committed_len;
        assert_eq!(cand_written, 1088);
        assert_eq!(cand_win, 1088);
        assert!(
            cand_tbl.get(BlockKind::Window, BlockIndex::new(0)).unwrap().is_none(),
            "Window block 0 must be retired once replay completes at 1088"
        );
        assert_eq!(cand_wg[0], CLEARED_GPU_TABLE_ENTRY);
        assert!(
            cand_tbl.get(BlockKind::Full, BlockIndex::new(17)).unwrap().is_none(),
            "rejected draft block 17 must be released"
        );
        assert_eq!(cand_fg, ref_fg);
        assert_eq!(cand_wg, ref_wg);
    }
}
