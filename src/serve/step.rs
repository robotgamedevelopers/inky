use crate::scheduler::{ServeLaneInput, ServeStepPlan, ServeStepPlanner};

pub(super) const SERVE_STEP_MAX_BYPASS: u32 = 16;

/// Default `--prefill-share`: percent of charged step time (each step capped at 4 s) prefill gets while decoders also wait.
pub(super) const SERVE_PREFILL_SHARE: u32 = 60;

/// The live scheduler calls this after it has applied backpressure and cache deferrals.
#[inline]
pub(super) fn plan(
    planner: &mut ServeStepPlanner,
    inputs: &[ServeLaneInput],
    budget: usize,
    align: usize,
    exact: bool,
) -> Option<ServeStepPlan> {
    #[cfg(test)]
    let before = super::scheduler_trace::snapshot(planner, inputs.len());
    // Experimental quarter of the usual 4096-token chunk, only in default mode.
    let limit = if exact { usize::MAX } else { 1024 };
    let (decision, _effective_budget) = planner.plan_with_prefill_limit(inputs, budget, align, limit);
    #[cfg(test)]
    if let Some(ages) = before {
        super::scheduler_trace::record(planner, inputs, _effective_budget, align, &ages, decision.as_ref());
    }
    decision
}

/// The live scheduler calls this with the measured wall time of each step it executed.
#[inline]
pub(super) fn charge(planner: &mut ServeStepPlanner, elapsed: std::time::Duration, batch_size: usize) {
    let elapsed_us = u64::try_from(elapsed.as_micros()).unwrap_or(u64::MAX);
    #[cfg(test)]
    let before = super::scheduler_trace::charge_snapshot(planner);
    planner.charge_step(elapsed_us, batch_size);
    #[cfg(test)]
    if let Some(before) = before {
        super::scheduler_trace::record_charge(planner, elapsed_us, before);
    }
}

/// Wall time of one step's GPU intervals, each counted exactly once: the step's command buffer
/// and any GPU work dispatched after it before the step's results are used (DSpark's rejection
/// sampling, batched or per span). The clock is an argument so tests can delay the work.
pub(super) struct StepTime<C: FnMut() -> std::time::Instant> {
    clock: C,
    total: std::time::Duration,
}

impl<C: FnMut() -> std::time::Instant> StepTime<C> {
    pub(super) fn new(clock: C) -> Self {
        Self { clock, total: std::time::Duration::ZERO }
    }

    /// Add an interval measured elsewhere (the command buffer from encode to completion).
    pub(super) fn add(&mut self, interval: std::time::Duration) {
        self.total += interval;
    }

    /// Run synchronous GPU work and add its wall time.
    pub(super) fn time<T>(&mut self, work: impl FnOnce() -> T) -> T {
        let start = (self.clock)();
        let out = work();
        self.total += (self.clock)().saturating_duration_since(start);
        out
    }

    pub(super) fn total(&self) -> std::time::Duration {
        self.total
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contended_prefill_changes_only_default_mode_with_a_ready_decoder() {
        let prefill = ServeLaneInput { runnable: true, n_past: 5, pf_end: 16384, has_pending_decode: false };
        let decode = ServeLaneInput { runnable: true, n_past: 128, pf_end: 128, has_pending_decode: true };
        for (exact, ready, runnable, budget, expected_end) in [
            (false, true, true, 4096, 1024),
            (true, true, true, 4096, 4096),
            (false, false, true, 4096, 4096),
            (false, true, false, 4096, 4096),
            (false, true, true, 512, 512),
        ] {
            let mut planner = ServeStepPlanner::new(2, SERVE_STEP_MAX_BYPASS).with_prefill_share(SERVE_PREFILL_SHARE);
            planner.on_admit(0);
            if ready {
                planner.on_admit(1);
            }
            let inputs = [prefill, ServeLaneInput { runnable, ..decode }];
            assert_eq!(plan(&mut planner, &inputs, budget, 64, exact),
                       Some(ServeStepPlan::Prefill(vec![(0, 5, expected_end - 5)])));
        }
    }

    #[test]
    fn contended_prefill_budget_preserves_the_bypass_ceiling() {
        // More runnable lanes than the experimental cap forces the one-token-per-lane floor.
        let n = 1030;
        let ceiling = 3;
        let mut planner = ServeStepPlanner::new(n, ceiling).with_prefill_share(SERVE_PREFILL_SHARE);
        let mut inputs = vec![ServeLaneInput { runnable: true, n_past: 0, pf_end: 1 << 20, has_pending_decode: false }; n];
        inputs[0] = ServeLaneInput { runnable: true, n_past: 1, pf_end: 1, has_pending_decode: true };
        for i in 0..n {
            planner.on_admit(i);
        }
        let mut missed = vec![0; n];
        let mut saw_prefill = false;
        let mut saw_decode = false;
        for _ in 0..20 {
            let mut served = vec![false; n];
            let (micros, work) = match plan(&mut planner, &inputs, 4096, 64, false).unwrap() {
                ServeStepPlan::Prefill(spans) => {
                    saw_prefill = true;
                    let tokens = spans.iter().map(|&(_, _, count)| count).sum::<usize>();
                    assert!(tokens <= n);
                    for (i, pos, count) in spans {
                        assert_eq!(inputs[i].n_past, pos);
                        inputs[i].n_past += count;
                        served[i] = true;
                    }
                    (100_000, tokens)
                }
                ServeStepPlan::Decode(lanes) => {
                    saw_decode = true;
                    assert_eq!(lanes, [0]);
                    inputs[0].n_past += 1;
                    served[0] = true;
                    (10, lanes.len())
                }
            };
            charge(&mut planner, std::time::Duration::from_micros(micros), work);
            planner.complete_step();
            for (i, wait) in missed.iter_mut().enumerate() {
                *wait = if served[i] { 0 } else { *wait + 1 };
                assert!(*wait <= ceiling, "lane {i} missed {wait} consecutive steps");
            }
        }
        assert!(saw_prefill && saw_decode);
    }
}
