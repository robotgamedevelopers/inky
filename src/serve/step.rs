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

    const CAP: usize = 1024;
    const CHUNK: usize = 4096;
    const PREFILL_US_PER_TOKEN: u64 = 25; // synthetic: a 4096-token step is 102.4 ms
    const DECODE_STEP_US: u64 = 10_000;

    fn prefill_tokens(plan: &ServeStepPlan) -> usize {
        match plan {
            ServeStepPlan::Prefill(spans) => spans.iter().map(|&(_, _, n)| n).sum(),
            ServeStepPlan::Decode(_) => 0,
        }
    }

    /// One prefiller with a long prompt and one waiting decoder: the contended prefill step,
    /// its tokens and the effective budget the planner returns, at the cap and without it.
    #[test]
    fn prefill_cap_bounds_the_contended_step_and_reports_its_budget() {
        let prefill = ServeLaneInput { runnable: true, n_past: 0, pf_end: 16384, has_pending_decode: false };
        let decode = ServeLaneInput { runnable: true, n_past: 128, pf_end: 128, has_pending_decode: true };
        for (limit, want) in [(CAP, CAP), (usize::MAX, CHUNK)] {
            let mut planner = ServeStepPlanner::new(2, SERVE_STEP_MAX_BYPASS).with_prefill_share(SERVE_PREFILL_SHARE);
            planner.on_admit(0);
            planner.on_admit(1);
            let (plan, effective) = planner.plan_with_prefill_limit(&[prefill, decode], CHUNK, 64, limit);
            let plan = plan.expect("both classes wait, so a step is planned");
            assert!(matches!(plan, ServeStepPlan::Prefill(_)), "share starts at 0, so prefill goes first: {plan:?}");
            assert_eq!(effective, want, "limit {limit}");
            assert_eq!(prefill_tokens(&plan), want, "limit {limit}");
        }
        // Uncontended (no decoder waiting): the cap never applies.
        let mut planner = ServeStepPlanner::new(1, SERVE_STEP_MAX_BYPASS).with_prefill_share(SERVE_PREFILL_SHARE);
        planner.on_admit(0);
        let (plan, effective) = planner.plan_with_prefill_limit(&[prefill], CHUNK, 64, CAP);
        assert_eq!((prefill_tokens(&plan.unwrap()), effective), (CHUNK, CHUNK));
    }

    /// More runnable lanes than the cap: the effective budget rises to one token per runnable
    /// lane, and every prefiller at the reservation threshold gets a span in each prefill step.
    #[test]
    fn prefill_cap_keeps_the_per_lane_floor_and_the_ceiling_reservation() {
        let n = CAP + 6;
        let w = 3;
        let mut planner = ServeStepPlanner::new(n, w).with_prefill_share(SERVE_PREFILL_SHARE);
        let mut inputs = vec![ServeLaneInput { runnable: true, n_past: 0, pf_end: 1 << 20, has_pending_decode: false }; n];
        inputs[0] = ServeLaneInput { runnable: true, n_past: 1, pf_end: 1, has_pending_decode: true };
        for i in 0..n {
            planner.on_admit(i);
        }
        let mut prefill_steps = 0;
        let mut reserved_seen = 0;
        for _ in 0..24 {
            let dec_wait = planner.wait_ticks(0);
            let reserve_at = if dec_wait + 1 >= w { w - 1 } else { w };
            let at_ceiling: Vec<usize> = (1..n).filter(|&i| planner.wait_ticks(i) >= reserve_at).collect();
            let (plan, effective) = planner.plan_with_prefill_limit(&inputs, CHUNK, 64, CAP);
            let (micros, work) = match plan.unwrap() {
                ServeStepPlan::Prefill(spans) => {
                    prefill_steps += 1;
                    assert_eq!(effective, n, "the floor lifts the cap to one token per runnable lane");
                    let tokens: usize = spans.iter().map(|&(_, _, c)| c).sum();
                    assert!(tokens <= n);
                    let served: std::collections::BTreeSet<usize> = spans.iter().map(|&(i, _, _)| i).collect();
                    for &i in &at_ceiling {
                        assert!(served.contains(&i), "lane {i} at wait >= {reserve_at} got no span");
                    }
                    reserved_seen += at_ceiling.len();
                    for (i, pos, c) in spans {
                        assert_eq!(inputs[i].n_past, pos);
                        inputs[i].n_past += c;
                    }
                    (tokens as u64 * PREFILL_US_PER_TOKEN, tokens)
                }
                ServeStepPlan::Decode(lanes) => {
                    assert_eq!(effective, CHUNK, "a decode step is not shortened");
                    inputs[0].n_past += 1;
                    inputs[0].pf_end += 1;
                    (DECODE_STEP_US, lanes.len())
                }
            };
            charge(&mut planner, std::time::Duration::from_micros(micros), work);
            planner.complete_step();
        }
        assert!(prefill_steps > 0 && reserved_seen > 0, "the reservation was exercised ({prefill_steps} steps, {reserved_seen} lanes)");
    }

    /// From the start of contention, the steps and the synthetic step time until the waiting
    /// decoder is dispatched, at the cap and without it.
    fn decoder_wait(limit: usize) -> (u32, u64) {
        let mut planner = ServeStepPlanner::new(2, SERVE_STEP_MAX_BYPASS).with_prefill_share(SERVE_PREFILL_SHARE);
        planner.on_admit(0);
        planner.on_admit(1);
        let mut inputs = [
            ServeLaneInput { runnable: true, n_past: 0, pf_end: 30_000, has_pending_decode: false },
            ServeLaneInput { runnable: true, n_past: 128, pf_end: 128, has_pending_decode: true },
        ];
        let (mut steps, mut waited_us) = (0, 0);
        loop {
            let (plan, _) = planner.plan_with_prefill_limit(&inputs, CHUNK, 64, limit);
            match plan.unwrap() {
                ServeStepPlan::Decode(lanes) => {
                    assert_eq!(lanes, [1]);
                    return (steps, waited_us);
                }
                ServeStepPlan::Prefill(spans) => {
                    let tokens: usize = spans.iter().map(|&(_, _, c)| c).sum();
                    for (i, _, c) in spans {
                        inputs[i].n_past += c;
                    }
                    let us = tokens as u64 * PREFILL_US_PER_TOKEN;
                    charge(&mut planner, std::time::Duration::from_micros(us), tokens);
                    planner.complete_step();
                    steps += 1;
                    waited_us += us;
                    assert!(steps <= SERVE_STEP_MAX_BYPASS, "decoder bypassed past W");
                }
            }
        }
    }

    /// A planner where the share prefers decode (credit < 0) and the prefiller has been
    /// bypassed W steps, so the next plan is prefill forced by the ceiling against the share.
    /// Built with no cap, so both arms of the witness start from identical state.
    fn at_the_bypass_ceiling() -> (ServeStepPlanner, [ServeLaneInput; 2]) {
        let mut planner = ServeStepPlanner::new(2, SERVE_STEP_MAX_BYPASS).with_prefill_share(SERVE_PREFILL_SHARE);
        planner.on_admit(0);
        planner.on_admit(1);
        let mut inputs = [
            ServeLaneInput { runnable: true, n_past: 0, pf_end: 30_000, has_pending_decode: false },
            ServeLaneInput { runnable: true, n_past: 128, pf_end: 128, has_pending_decode: true },
        ];
        // One share-selected prefill step charged at the 4 s limit drives the credit far below 0.
        let (plan, _) = planner.plan_with_prefill_limit(&inputs, CHUNK, 64, usize::MAX);
        let ServeStepPlan::Prefill(spans) = plan.unwrap() else { panic!("share starts at 0: prefill first") };
        let tokens = spans.iter().map(|&(_, _, c)| c).sum();
        for (i, _, c) in spans {
            inputs[i].n_past += c;
        }
        charge(&mut planner, std::time::Duration::from_micros(crate::scheduler::SHARE_CHARGE_CAP_US), tokens);
        planner.complete_step();
        // Then decode W times: each step bypasses the prefiller, and 10 ms steps don't repay the credit.
        for _ in 0..SERVE_STEP_MAX_BYPASS {
            let (plan, _) = planner.plan_with_prefill_limit(&inputs, CHUNK, 64, usize::MAX);
            assert_eq!(plan, Some(ServeStepPlan::Decode(vec![1])));
            charge(&mut planner, std::time::Duration::from_micros(DECODE_STEP_US), 1);
            planner.complete_step();
        }
        assert!(planner.credit() < 0, "the share still prefers decode");
        assert_eq!(planner.wait_ticks(0), SERVE_STEP_MAX_BYPASS, "the prefiller is at the ceiling");
        assert_eq!(planner.wait_ticks(1), 0);
        (planner, inputs)
    }

    /// The witness: the ceiling forces prefill against the share's preference, and the cap
    /// shortens that forced step exactly as it shortens a share-selected one.
    #[test]
    fn prefill_cap_bounds_a_step_the_bypass_ceiling_forced() {
        let mut sizes = Vec::new();
        for limit in [CAP, usize::MAX] {
            let (mut planner, inputs) = at_the_bypass_ceiling();
            let forced_before = planner.share_stats().forced_prefill_steps;
            let (plan, effective) = planner.plan_with_prefill_limit(&inputs, CHUNK, 64, limit);
            let plan = plan.unwrap();
            assert!(matches!(plan, ServeStepPlan::Prefill(_)), "the ceiling forces prefill: {plan:?}");
            assert_eq!(planner.pending(), Some(crate::scheduler::StepClass::Prefill));
            let tokens = prefill_tokens(&plan);
            charge(&mut planner, std::time::Duration::from_micros(tokens as u64 * PREFILL_US_PER_TOKEN), tokens);
            assert_eq!(planner.share_stats().forced_prefill_steps, forced_before + 1, "counted as forced against the share");
            sizes.push((limit, tokens, effective));
        }
        assert_eq!(sizes, [(CAP, CAP, CAP), (usize::MAX, CHUNK, CHUNK)]);
    }

    #[test]
    fn prefill_cap_shortens_the_decoders_wait_not_its_step_count() {
        let (capped_steps, capped_us) = decoder_wait(CAP);
        let (open_steps, open_us) = decoder_wait(usize::MAX);
        // The share decides how many prefill steps go first; the cap only makes each one shorter.
        assert_eq!(capped_steps, open_steps);
        assert_eq!(capped_steps, 1);
        assert_eq!(capped_us, CAP as u64 * PREFILL_US_PER_TOKEN);
        assert_eq!(open_us, CHUNK as u64 * PREFILL_US_PER_TOKEN);
        assert!(capped_us < open_us);
    }
}
