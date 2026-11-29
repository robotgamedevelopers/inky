//! Decode lookahead: up to two decode steps in flight (`inky serve --pipeline-depth 2`,
//! specs/DecodePipeline.tla, bound by scripts/check-pipeline-traces.sh).
//!
//! The host encodes and commits step t+1 while step t runs. A lane may be in t+1 only if it was in t, was
//! not stopped there, and its next input token is written by the GPU (t samples it with Gumbel-max or greedy
//! into the lane's token buffer, where t+1's first kernel reads it). A step whose tokens the host draws from
//! the shared logits scratch (CPU or GPU top-k sampling, a tool-call grammar, a thinking budget that may force
//! a token, prefill) must be the newest committed step when the host reads it, so nothing is looked ahead
//! behind it: the pipeline drains. So do admissions, which wait for an empty pipeline.
//!
//! Each step's host-written descriptors use one of [`DECODE_REGIONS`] regions; a lookahead takes the region
//! after its predecessor's, so the host never writes a region a queued step still reads. When the host learns
//! a lane stopped at step t, [`DecodePipeline::retire`] discards the lane's slot in every later queued step
//! (its token is never emitted), and [`DecodePipeline::may_release`] holds the lane's release (which zeroes
//! its state and frees its blocks, zeroed again before reuse) until no queued step writes it.
//!
//! This file has no crate dependencies: the trace driver (scripts/pipeline-traces.rs) compiles it alone.

use std::collections::VecDeque;

/// Host-written decode descriptor regions (two: one per step in flight).
pub(crate) const DECODE_REGIONS: u8 = 2;
/// The deepest pipeline [`DecodePipeline::new`] accepts: two steps need two regions.
pub(crate) const MAX_PIPELINE_DEPTH: usize = DECODE_REGIONS as usize;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StepKind {
    Prefill,
    Decode,
}

/// One committed step the host has not finished handling yet.
#[derive(Clone, Debug)]
pub(crate) struct QueuedStep {
    #[allow(dead_code)] // read by the trace driver
    pub(crate) id: u64,
    pub(crate) kind: StepKind,
    /// lanes the step computes, in its span order
    pub(crate) lanes: Vec<usize>,
    /// lanes whose slot in this step is discarded: they stopped in an earlier step
    pub(crate) dropped: Vec<usize>,
    /// decode descriptor region (a prefill step uses none and reports 0)
    pub(crate) region: u8,
    /// the host draws some of its tokens from the shared logits scratch
    pub(crate) host_reads: bool,
}

impl QueuedStep {
    pub(crate) fn discarded(&self, lane: usize) -> bool {
        self.dropped.contains(&lane)
    }
}

/// A lookahead the pipeline allows behind its newest step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Lookahead {
    pub(crate) lanes: Vec<usize>,
    pub(crate) region: u8,
}

pub(crate) struct DecodePipeline {
    depth: usize,
    q: VecDeque<QueuedStep>,
    next_id: u64,
}

impl DecodePipeline {
    /// `depth` steps at most in flight: 1 is the unpipelined scheduler, 2 looks one step ahead.
    pub(crate) fn new(depth: usize) -> Self {
        assert!(
            (1..=MAX_PIPELINE_DEPTH).contains(&depth),
            "pipeline depth {depth} is outside 1..={MAX_PIPELINE_DEPTH}"
        );
        Self { depth, q: VecDeque::new(), next_id: 1 }
    }
    pub(crate) fn depth(&self) -> usize {
        self.depth
    }
    #[allow(dead_code)] // read by the trace driver (scripts/pipeline-traces.rs)
    pub(crate) fn next_id(&self) -> u64 {
        self.next_id
    }
    #[allow(dead_code)] // read by the trace driver
    pub(crate) fn queued(&self) -> impl Iterator<Item = &QueuedStep> {
        self.q.iter()
    }
    pub(crate) fn is_drained(&self) -> bool {
        self.q.is_empty()
    }
    /// The scheduler admits a request only with nothing in flight.
    pub(crate) fn may_admit(&self) -> bool {
        self.q.is_empty()
    }
    /// Commit an ordinary step, whose inputs the host wrote: nothing may be in flight. It uses region 0.
    pub(crate) fn commit_step(&mut self, kind: StepKind, lanes: Vec<usize>, host_reads: bool) -> u64 {
        assert!(self.q.is_empty(), "an ordinary step is committed with nothing in flight");
        self.push(kind, lanes, 0, host_reads)
    }
    /// The lookahead allowed behind the newest queued step: its lanes not stopped there for which `gpu_fed`
    /// holds (running, GPU-sampled, nothing for the host to decide), in its order. `None`: drain.
    pub(crate) fn plan_lookahead(&self, gpu_fed: impl Fn(usize) -> bool) -> Option<Lookahead> {
        if self.depth < 2 || self.q.is_empty() || self.q.len() >= self.depth {
            return None;
        }
        let newest = self.q.back()?;
        if newest.kind != StepKind::Decode || newest.host_reads {
            return None;
        }
        let lanes: Vec<usize> = newest.lanes.iter().copied().filter(|&l| !newest.discarded(l) && gpu_fed(l)).collect();
        if lanes.is_empty() {
            return None;
        }
        Some(Lookahead { lanes, region: (newest.region + 1) % DECODE_REGIONS })
    }
    /// Commit the lookahead `plan` (a subset of its lanes, in order) behind the newest step.
    pub(crate) fn commit_lookahead(&mut self, plan: &Lookahead, lanes: Vec<usize>, host_reads: bool) -> u64 {
        assert!(!self.q.is_empty() && self.q.len() < self.depth, "a lookahead needs a step in flight and room");
        assert!(!lanes.is_empty() && lanes.iter().all(|l| plan.lanes.contains(l)), "lookahead lanes outside the plan");
        self.push(StepKind::Decode, lanes, plan.region, host_reads)
    }
    fn push(&mut self, kind: StepKind, lanes: Vec<usize>, region: u8, host_reads: bool) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        self.q.push_back(QueuedStep { id, kind, lanes, dropped: Vec::new(), region, host_reads });
        id
    }
    /// The oldest step's id, which the host waits for next.
    #[allow(dead_code)] // read by the trace driver
    pub(crate) fn oldest(&self) -> Option<&QueuedStep> {
        self.q.front()
    }
    /// The host waited for the oldest step: hand it over (its `dropped` lanes are discarded).
    pub(crate) fn complete_oldest(&mut self) -> QueuedStep {
        self.q.pop_front().expect("complete_oldest with nothing in flight")
    }
    /// `lane` stopped (stop token, length, client gone, failure): discard its slot in every queued step.
    pub(crate) fn retire(&mut self, lane: usize) {
        for s in self.q.iter_mut() {
            if s.lanes.contains(&lane) && !s.dropped.contains(&lane) {
                s.dropped.push(lane);
            }
        }
    }
    /// Whether a queued step still writes `lane`'s K/V, state or token buffer.
    pub(crate) fn in_flight(&self, lane: usize) -> bool {
        self.q.iter().any(|s| s.lanes.contains(&lane))
    }
    /// A stopped lane may be released (state zeroed, blocks freed) once no queued step writes it.
    pub(crate) fn may_release(&self, lane: usize) -> bool {
        !self.in_flight(lane)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn depth_one_never_looks_ahead() {
        let mut p = DecodePipeline::new(1);
        p.commit_step(StepKind::Decode, vec![0, 1], false);
        assert_eq!(p.plan_lookahead(|_| true), None);
    }

    #[test]
    fn lookahead_alternates_regions_and_discards_stopped_lanes() {
        let mut p = DecodePipeline::new(2);
        let a = p.commit_step(StepKind::Decode, vec![0, 1, 2], false);
        let plan = p.plan_lookahead(|l| l != 2).unwrap();
        assert_eq!(plan, Lookahead { lanes: vec![0, 1], region: 1 });
        let b = p.commit_lookahead(&plan, plan.lanes.clone(), false);
        assert_eq!(p.plan_lookahead(|_| true), None, "two steps in flight fill depth 2");
        let s = p.complete_oldest();
        assert_eq!(s.id, a);
        p.retire(1);
        assert!(!p.may_release(1), "step b still writes lane 1");
        assert!(p.may_release(2), "lane 2 is in no queued step");
        let plan = p.plan_lookahead(|_| true).unwrap();
        assert_eq!(plan, Lookahead { lanes: vec![0], region: 0 });
        let s = p.complete_oldest();
        assert_eq!((s.id, s.dropped.as_slice()), (b, &[1][..]));
        assert!(p.may_release(1) && p.is_drained());
    }

    #[test]
    fn host_reads_and_prefill_drain() {
        let mut p = DecodePipeline::new(2);
        p.commit_step(StepKind::Decode, vec![0, 1], true);
        assert_eq!(p.plan_lookahead(|_| true), None);
        p.complete_oldest();
        p.commit_step(StepKind::Prefill, vec![0], true);
        assert_eq!(p.plan_lookahead(|_| true), None);
        assert!(!p.may_admit());
    }
}
