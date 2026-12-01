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
    prefill_step_cap: Option<usize>,
) -> Option<ServeStepPlan> {
    #[cfg(test)]
    let before = super::scheduler_trace::snapshot(planner, inputs.len());
    // Absent, or zero, is today's chunk: no extra limit on a contended prefill.
    let limit = prefill_step_cap.filter(|n| *n > 0).unwrap_or(usize::MAX);
    let (decision, _effective_budget) = planner.plan_with_prefill_limit(inputs, budget, align, limit);
    #[cfg(test)]
    if let Some(ages) = before {
        // Off, this is the incoming budget. On, it is the budget the cap actually used.
        super::scheduler_trace::record(planner, inputs, _effective_budget, align, &ages, decision.as_ref());
    }
    decision
}

/// The live scheduler calls this with the measured wall time of each step it executed.
#[inline]
pub(super) fn charge(planner: &mut ServeStepPlanner, elapsed: std::time::Duration) {
    let elapsed_us = u64::try_from(elapsed.as_micros()).unwrap_or(u64::MAX);
    #[cfg(test)]
    let before = super::scheduler_trace::charge_snapshot(planner);
    planner.charge_step(elapsed_us);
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
            let micros = match plan.unwrap() {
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
                    tokens as u64 * PREFILL_US_PER_TOKEN
                }
                ServeStepPlan::Decode(_) => {
                    assert_eq!(effective, CHUNK, "a decode step is not shortened");
                    inputs[0].n_past += 1;
                    inputs[0].pf_end += 1;
                    DECODE_STEP_US
                }
            };
            charge(&mut planner, std::time::Duration::from_micros(micros));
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
                    charge(&mut planner, std::time::Duration::from_micros(us));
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
        for (i, _, c) in spans {
            inputs[i].n_past += c;
        }
        charge(&mut planner, std::time::Duration::from_micros(crate::scheduler::SHARE_CHARGE_CAP_US));
        planner.complete_step();
        // Then decode W times: each step bypasses the prefiller, and 10 ms steps don't repay the credit.
        for _ in 0..SERVE_STEP_MAX_BYPASS {
            let (plan, _) = planner.plan_with_prefill_limit(&inputs, CHUNK, 64, usize::MAX);
            assert_eq!(plan, Some(ServeStepPlan::Decode(vec![1])));
            charge(&mut planner, std::time::Duration::from_micros(DECODE_STEP_US));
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
            charge(&mut planner, std::time::Duration::from_micros(tokens as u64 * PREFILL_US_PER_TOKEN));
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

    /// The launch option stays off until a cap is passed through `plan`.
    #[test]
    fn prefill_step_cap_option_is_off_until_set() {
        let prefill = ServeLaneInput { runnable: true, n_past: 0, pf_end: 16384, has_pending_decode: false };
        let decode = ServeLaneInput { runnable: true, n_past: 128, pf_end: 128, has_pending_decode: true };
        let inputs = [prefill, decode];
        for (cap, want) in [(None, CHUNK), (Some(CAP), CAP)] {
            let mut planner = ServeStepPlanner::new(2, SERVE_STEP_MAX_BYPASS).with_prefill_share(SERVE_PREFILL_SHARE);
            planner.on_admit(0);
            planner.on_admit(1);
            let plan = plan(&mut planner, &inputs, CHUNK, 64, cap).expect("both classes wait, so a step is planned");
            assert!(matches!(plan, ServeStepPlan::Prefill(_)), "share starts at 0, so prefill goes first: {cap:?} {plan:?}");
            assert_eq!(prefill_tokens(&plan), want, "{cap:?}");
        }
    }
}
