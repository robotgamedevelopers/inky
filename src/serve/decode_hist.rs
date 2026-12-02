//! Ordinary decode-batch diagnostics (`INK_DECODE_BATCH_HIST=<N>`).
//!
//! Off unless `<N>` is a positive integer. Then each ordinary decode batch (one new token per
//! dispatched lane, not a prefill step and not a speculative verify) records the dispatched width,
//! each lane's context length, and one host-wall charge. Every Nth such batch is a phase-capture
//! sample. Phase duration and the cost of collecting it are stored as separate nanosecond fields
//! and are never added together. Device tick spans stay in `phase_ticks` and are not relabeled as
//! nanoseconds. Unset, empty, `0`, or a bad value does not bin and does not capture.

use std::time::Duration;

/// Context-length edges in tokens. Bin `i` is `[edges[i-1], edges[i])`, with open ends.
const EDGES: [usize; 7] = [1_024, 4_096, 16_384, 65_536, 131_072, 262_144, 1_048_576];
pub(super) const BINS: usize = EDGES.len() + 1;
const BIN_NAMES: [&str; BINS] = ["<1k", "<4k", "<16k", "<64k", "<128k", "<256k", "<1M", ">=1M"];

/// Encoder cap for one sampled capture. Matches the dev profiler's buffer so a decode step's kernel
/// runs fit; the split is paid only on a sample (`metal::prof_arm`).
pub(super) const METAL_PHASE_ENCODERS: usize = 1 << 16;

/// Output units. The sample denominator is `seen` (ordinary decode batches). The numerator is
/// `captures`. A capture is taken when `seen % every == 0`.
pub(super) const UNITS: &str = "width=lanes context=tokens host_wall=nanoseconds phase=nanoseconds collect=nanoseconds sample=captures/seen";

/// One ordinary decode dispatch. `width` is lanes. `contexts` is tokens, one entry per lane.
/// `host_wall_ns` is set by the single charge for that step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct DecodeStepRec {
    pub width: usize,
    pub contexts: Vec<usize>,
    pub host_wall_ns: Option<u64>,
}

impl DecodeStepRec {
    pub(super) fn report(&self) -> String {
        let wall = match self.host_wall_ns {
            Some(ns) => ns.to_string(),
            None => "unset".to_string(),
        };
        format!(
            "width_lanes={} context_tokens={} host_wall_ns={wall}",
            self.width,
            self.contexts.len()
        )
    }
}

/// One sample. `phase_ns` is the phase duration. `collect_ns` is the cost of collecting it.
/// `phase_ticks` is a raw device tick span when the caller had ticks and no nanosecond duration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct PhaseSample {
    pub phase_ns: Option<u64>,
    pub collect_ns: u64,
    pub phase_ticks: Option<u64>,
    pub phases: u64,
    pub dispatches: u64,
}

impl PhaseSample {
    pub(super) fn report(&self) -> String {
        let phase = match self.phase_ns {
            Some(ns) => ns.to_string(),
            None => "unset".to_string(),
        };
        let ticks = match self.phase_ticks {
            Some(ticks) => ticks.to_string(),
            None => "unset".to_string(),
        };
        format!("phase_ns={phase} collect_ns={} phase_ticks={ticks}", self.collect_ns)
    }
}

#[derive(Clone, Debug)]
pub(super) struct DecodeBatchHist {
    every: u64,
    seen: u64,
    bins: [u64; BINS],
    pending_capture: bool,
    captures: u64,
    overhead_ns: u128,
    host_wall_charges: u64,
    last_phases: u64,
    last_dispatches: u64,
    steps: Vec<DecodeStepRec>,
    samples: Vec<PhaseSample>,
    warned: bool,
}

fn as_ns(d: Duration) -> u64 {
    u64::try_from(d.as_nanos()).unwrap_or(u64::MAX)
}

impl DecodeBatchHist {
    pub(super) fn from_env() -> Self {
        match std::env::var("INK_DECODE_BATCH_HIST") {
            Err(_) => Self::off(),
            Ok(v) => Self::parse(&v),
        }
    }

    pub(super) fn off() -> Self {
        Self::from_every(0)
    }

    /// `0`, empty, or non-numeric stays off (a bad value is not a sample period). A positive `N`
    /// captures every Nth ordinary decode batch.
    pub(super) fn parse(raw: &str) -> Self {
        let every = match raw.trim() {
            "" | "0" => 0,
            other => match other.parse::<u64>() {
                Ok(n) => n,
                Err(_) => {
                    eprintln!(
                        "[inky] INK_DECODE_BATCH_HIST={other:?} is not a sample period; decode histogram stays off"
                    );
                    0
                }
            },
        };
        Self::from_every(every)
    }

    fn from_every(every: u64) -> Self {
        Self {
            every,
            seen: 0,
            bins: [0; BINS],
            pending_capture: false,
            captures: 0,
            overhead_ns: 0,
            host_wall_charges: 0,
            last_phases: 0,
            last_dispatches: 0,
            steps: Vec::new(),
            samples: Vec::new(),
            warned: false,
        }
    }

    pub(super) fn on(&self) -> bool {
        self.every > 0
    }

    pub(super) fn seen(&self) -> u64 {
        self.seen
    }

    pub(super) fn every(&self) -> u64 {
        self.every
    }

    /// `(captures, seen)`. `seen` is the sample denominator.
    pub(super) fn sample_pair(&self) -> (u64, u64) {
        (self.captures, self.seen)
    }

    pub(super) fn units(&self) -> &'static str {
        UNITS
    }

    pub(super) fn steps(&self) -> &[DecodeStepRec] {
        &self.steps
    }

    pub(super) fn samples(&self) -> &[PhaseSample] {
        &self.samples
    }

    pub(super) fn host_wall_charges(&self) -> u64 {
        self.host_wall_charges
    }

    /// Prefill does not record a decode width, a context bin, a host-wall charge, or a sample.
    #[cfg(test)]
    pub(super) fn note_prefill(&mut self, contexts: &[usize], host_wall: Duration) {
        let _ = (contexts, host_wall);
    }

    /// Speculative verify does not record a decode width, a context bin, a host-wall charge, or a sample.
    #[cfg(test)]
    pub(super) fn note_verify(&mut self, contexts: &[usize], host_wall: Duration) {
        let _ = (contexts, host_wall);
    }

    /// Record one ordinary decode dispatch.
    ///
    /// `contexts` is one token count per dispatched lane, so `contexts.len()` is the width.
    /// Returns whether this batch is the Nth sample. Off, and an empty dispatch, leave every
    /// counter where it was.
    pub(super) fn begin_decode(&mut self, contexts: &[usize]) -> bool {
        if self.every == 0 || contexts.is_empty() {
            return false;
        }
        for &ctx in contexts {
            self.bins[bin_index(ctx)] += 1;
        }
        self.steps.push(DecodeStepRec {
            width: contexts.len(),
            contexts: contexts.to_vec(),
            host_wall_ns: None,
        });
        self.seen += 1;
        let capture = self.seen % self.every == 0;
        self.pending_capture = capture;
        capture
    }

    /// Charge host wall once for the decode step `begin_decode` just opened.
    ///
    /// A second call for that step does not add another charge. Off, or no open step, does nothing.
    pub(super) fn charge_host_wall(&mut self, wall: Duration) -> bool {
        if self.every == 0 {
            return false;
        }
        let Some(step) = self.steps.last_mut() else {
            return false;
        };
        if step.host_wall_ns.is_some() {
            return false;
        }
        step.host_wall_ns = Some(as_ns(wall));
        self.host_wall_charges = self.host_wall_charges.saturating_add(1);
        true
    }

    pub(super) fn note_unavailable(&mut self, err: &str) {
        if self.warned {
            return;
        }
        self.warned = true;
        eprintln!(
            "[decode-hist] Metal phase capture unavailable ({err}); context histogram still records"
        );
    }

    /// Record an injected phase duration and the separate cost of collecting it.
    ///
    /// No-op unless `begin_decode` just asked for a sample, so a histogram-only batch does not move
    /// the collect counter. The two durations are stored in different fields.
    pub(super) fn finish_capture(
        &mut self,
        phase: Duration,
        collect: Duration,
        phases: u64,
        dispatches: u64,
    ) -> bool {
        self.take_sample(Some(as_ns(phase)), collect, None, phases, dispatches)
    }

    /// Device path: keep the tick span out of the nanosecond phase field.
    ///
    /// `collect` is the host time spent arming and taking the sample. `phase_ticks` is not a
    /// nanosecond duration. `phase_ns` stays unset.
    pub(super) fn finish_device_sample(
        &mut self,
        phase_ticks: Option<u64>,
        collect: Duration,
        phases: u64,
        dispatches: u64,
    ) -> bool {
        self.take_sample(None, collect, phase_ticks, phases, dispatches)
    }

    fn take_sample(
        &mut self,
        phase_ns: Option<u64>,
        collect: Duration,
        phase_ticks: Option<u64>,
        phases: u64,
        dispatches: u64,
    ) -> bool {
        if !self.pending_capture {
            return false;
        }
        self.pending_capture = false;
        self.captures = self.captures.saturating_add(1);
        self.last_phases = phases;
        self.last_dispatches = dispatches;
        let collect_ns = as_ns(collect);
        self.overhead_ns = self.overhead_ns.saturating_add(u128::from(collect_ns));
        self.samples.push(PhaseSample {
            phase_ns,
            collect_ns,
            phase_ticks,
            phases,
            dispatches,
        });
        true
    }

    pub(super) fn overhead_ns(&self) -> u128 {
        self.overhead_ns
    }

    pub(super) fn captures(&self) -> u64 {
        self.captures
    }

    pub(super) fn count_at(&self, ctx: usize) -> u64 {
        self.bins[bin_index(ctx)]
    }

    pub(super) fn last_phases(&self) -> u64 {
        self.last_phases
    }

    /// Collect cost spread across the ordinary decode batches that produced it. Zero before any batch.
    /// Phase duration is not part of this cost.
    pub(super) fn amortized_overhead_ns(&self) -> u128 {
        if self.seen == 0 {
            0
        } else {
            self.overhead_ns / u128::from(self.seen)
        }
    }

    /// The sampled instrumentation is small when its collect cost, spread across the observed
    /// batches, is under one percent of `step`. Phase duration is not the collect cost.
    pub(super) fn overhead_is_small(&self, step: Duration) -> bool {
        let step_ns = step.as_nanos();
        if step_ns == 0 {
            return self.overhead_ns == 0;
        }
        self.amortized_overhead_ns().saturating_mul(100) < step_ns
    }

    pub(super) fn summary_line(&self) -> String {
        let mut bins = String::new();
        for (name, count) in BIN_NAMES.iter().zip(self.bins) {
            if count == 0 {
                continue;
            }
            if !bins.is_empty() {
                bins.push(',');
            }
            bins.push_str(name);
            bins.push(':');
            bins.push_str(&count.to_string());
        }
        let step = self.steps.last();
        let width = step.map(|s| s.width).unwrap_or(0);
        let wall = step
            .and_then(|s| s.host_wall_ns)
            .map(|ns| ns.to_string())
            .unwrap_or_else(|| "unset".to_string());
        let sample = self.samples.last();
        let phase = sample
            .and_then(|s| s.phase_ns)
            .map(|ns| ns.to_string())
            .unwrap_or_else(|| "unset".to_string());
        let collect = sample.map(|s| s.collect_ns).unwrap_or(0);
        let ticks = sample
            .and_then(|s| s.phase_ticks)
            .map(|ns| ns.to_string())
            .unwrap_or_else(|| "unset".to_string());
        format!(
            "[decode-hist] units={UNITS} width_lanes={width} host_wall_ns={wall} phase_ns={phase} collect_ns={collect} phase_ticks={ticks} sample={}/{} every={} phases={} dispatches={} bins={bins}",
            self.captures, self.seen, self.every, self.last_phases, self.last_dispatches,
        )
    }
}

pub(super) fn bin_index(ctx: usize) -> usize {
    EDGES.iter().position(|&edge| ctx < edge).unwrap_or(EDGES.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_batch_hist_off_does_not_bin_or_capture_and_overhead_follows_the_sampler() {
        let mut off = DecodeBatchHist::parse("");
        assert!(!off.on());
        assert!(!off.begin_decode(&[128, 20_000]));
        assert!(!off.finish_capture(Duration::from_micros(4), Duration::from_micros(50), 4, 10));
        assert!(!off.charge_host_wall(Duration::from_millis(98)));
        assert_eq!(off.count_at(128), 0);
        assert_eq!(off.count_at(20_000), 0);
        assert_eq!(off.overhead_ns(), 0);
        assert_eq!(off.captures(), 0);
        assert_eq!(off.last_phases(), 0);
        assert!(off.steps().is_empty());
        assert_eq!(off.host_wall_charges(), 0);

        let mut off0 = DecodeBatchHist::off();
        assert!(!off0.begin_decode(&[4_096]));
        assert_eq!(off0.count_at(4_096), 0);
        assert!(!DecodeBatchHist::parse("0").on());
        assert!(!DecodeBatchHist::parse("nope").on());

        // Period 2: the first ordinary batch is histogram-only. The sampler has not asked for a
        // capture, so finishing one must not move the collect counter. A long phase duration is
        // not collect cost.
        let mut on = DecodeBatchHist::parse("2");
        assert!(on.on());
        assert_ne!(bin_index(128), bin_index(20_000));
        assert!(!on.begin_decode(&[128, 20_000]));
        assert!(on.charge_host_wall(Duration::from_millis(58)));
        assert!(!on.charge_host_wall(Duration::from_millis(58)));
        assert!(!on.finish_capture(Duration::from_millis(5), Duration::from_micros(80), 9, 99));
        assert_eq!(on.count_at(128), 1);
        assert_eq!(on.count_at(20_000), 1);
        assert_eq!(on.overhead_ns(), 0);
        assert_eq!(on.captures(), 0);
        assert_eq!(on.last_phases(), 0);
        assert_eq!(on.steps().len(), 1);
        assert_eq!(on.steps()[0].host_wall_ns, Some(58_000_000));
        assert_eq!(on.host_wall_charges(), 1);

        assert!(on.begin_decode(&[128, 20_000]));
        assert!(on.charge_host_wall(Duration::from_millis(58)));
        assert!(on.finish_capture(Duration::from_millis(5), Duration::from_micros(40), 6, 40));
        assert_eq!(on.count_at(128), 2);
        assert_eq!(on.count_at(20_000), 2);
        assert_eq!(on.overhead_ns(), 40_000);
        assert_eq!(on.captures(), 1);
        assert_eq!(on.last_phases(), 6);
        assert_eq!(on.samples()[0].phase_ns, Some(5_000_000));
        assert_eq!(on.samples()[0].collect_ns, 40_000);
        assert_ne!(on.samples()[0].phase_ns, Some(on.samples()[0].collect_ns));
        assert!(on.overhead_is_small(Duration::from_millis(5)));
        assert_eq!(on.amortized_overhead_ns(), 20_000);

        // Capturing every batch keeps the full collect cost. The same check then says it is not small.
        // A tiny phase duration must not hide that collect cost.
        let mut dense = DecodeBatchHist::parse("1");
        assert!(dense.begin_decode(&[8]));
        assert!(dense.finish_capture(Duration::from_micros(1), Duration::from_millis(2), 1, 1));
        assert!(!dense.overhead_is_small(Duration::from_millis(5)));
        assert_eq!(dense.samples()[0].phase_ns, Some(1_000));
        assert_eq!(dense.samples()[0].collect_ns, 2_000_000);
    }

    #[test]
    fn mixed_width_records_dispatched_width_context_and_one_host_wall() {
        let mut h = DecodeBatchHist::parse("2");
        let prefill_ctx = vec![3_333_333usize; 19];
        let verify_ctx = vec![42usize; 4];
        h.note_prefill(&prefill_ctx, Duration::from_millis(46));
        h.note_verify(&verify_ctx, Duration::from_millis(5));
        assert_eq!(h.seen(), 0);
        assert!(h.steps().is_empty());
        assert_eq!(h.count_at(3_333_333), 0);
        assert_eq!(h.count_at(42), 0);
        assert_eq!(h.host_wall_charges(), 0);

        assert!(!h.begin_decode(&[1_000, 4_000]));
        assert!(h.charge_host_wall(Duration::from_millis(58)));
        assert!(!h.charge_host_wall(Duration::from_millis(999)));
        assert!(!h.finish_capture(Duration::from_micros(10), Duration::from_micros(10), 1, 1));
        h.note_prefill(&prefill_ctx, Duration::from_millis(46));
        h.note_verify(&verify_ctx, Duration::from_millis(5));

        let ctx19: Vec<usize> = (0..19).map(|i| 2_048 + i).collect();
        assert_eq!(ctx19.len(), 19);
        assert!(h.begin_decode(&ctx19));
        assert!(h.charge_host_wall(Duration::from_millis(98)));
        assert!(!h.charge_host_wall(Duration::from_millis(98)));
        let phase = Duration::from_micros(1_500);
        let collect = Duration::from_micros(40);
        assert_ne!(phase, collect);
        assert!(h.finish_capture(phase, collect, 4, 19));

        h.note_verify(&verify_ctx, Duration::from_millis(5));
        assert!(!h.begin_decode(&[50_000; 8]));
        assert!(h.charge_host_wall(Duration::from_nanos(12_345)));
        h.note_prefill(&[9_999], Duration::from_millis(1));

        assert!(h.begin_decode(&[200_000]));
        assert!(h.charge_host_wall(Duration::from_millis(60)));
        assert!(h.finish_device_sample(Some(999_001), Duration::from_micros(15), 1, 2));
        h.note_prefill(&prefill_ctx, Duration::from_millis(46));
        h.note_verify(&verify_ctx, Duration::from_millis(5));
        assert!(!h.charge_host_wall(Duration::from_millis(60)));

        assert_eq!(h.steps().len(), 4);
        assert_eq!(h.steps()[0].width, 2);
        assert_eq!(h.steps()[0].contexts, vec![1_000, 4_000]);
        assert_eq!(h.steps()[0].host_wall_ns, Some(58_000_000));
        assert_eq!(h.steps()[1].width, 19);
        assert_eq!(h.steps()[1].contexts, ctx19);
        assert_eq!(h.steps()[1].report(), "width_lanes=19 context_tokens=19 host_wall_ns=98000000");
        assert_eq!(h.steps()[2].width, 8);
        assert_eq!(h.steps()[2].contexts, vec![50_000; 8]);
        assert_eq!(h.steps()[2].host_wall_ns, Some(12_345));
        assert_eq!(h.steps()[3].width, 1);
        assert_eq!(h.steps()[3].contexts, vec![200_000]);
        assert_eq!(h.steps()[3].host_wall_ns, Some(60_000_000));
        assert_eq!(h.host_wall_charges(), 4);
        assert_eq!(
            h.steps().iter().filter(|s| s.width == 19).count(),
            1,
            "a width-19 prefill must not become a decode record"
        );

        // 4_000 and 2048..=2066 share the <4k bin. The step vector above is the per-lane context.
        // Bins are ranges. 42 shares <1k with the decoded context 1_000, so the exact
        // per-lane vectors are what show that prefill and verify contexts were not recorded.
        assert_eq!(h.count_at(2_048), 20);
        assert_eq!(h.count_at(1_000), 1);
        assert_eq!(h.count_at(50_000), 8);
        assert_eq!(h.count_at(200_000), 1);
        assert_eq!(h.count_at(3_333_333), 0);
        assert_eq!(h.count_at(9_999), 0);
        let recorded: Vec<usize> = h.steps().iter().flat_map(|s| s.contexts.iter().copied()).collect();
        assert!(!recorded.contains(&42));
        assert!(!recorded.contains(&9_999));
        assert!(!recorded.contains(&3_333_333));

        assert_eq!(h.samples().len(), 2);
        assert_eq!(h.samples()[0].report(), "phase_ns=1500000 collect_ns=40000 phase_ticks=unset");
        assert_eq!(h.samples()[1].report(), "phase_ns=unset collect_ns=15000 phase_ticks=999001");
        assert_ne!(h.samples()[0].phase_ns, Some(h.samples()[0].collect_ns));
        assert_ne!(h.samples()[0].phase_ns, Some(h.samples()[0].collect_ns + 1_500_000));
        assert!(h.samples()[1].phase_ns.is_none());
        assert_ne!(h.samples()[1].phase_ticks, Some(h.samples()[1].collect_ns));
        assert_eq!(h.overhead_ns(), 55_000);
        assert!(h.overhead_is_small(Duration::from_millis(5)));

        assert_eq!(h.every(), 2);
        assert_eq!(h.sample_pair(), (2, 4));
        assert_eq!(h.units(), UNITS);
        assert!(h.summary_line().contains("sample=2/4"));
        assert!(h.summary_line().contains("phase_ns=unset"));
        assert!(h.summary_line().contains("collect_ns=15000"));
        assert!(h.summary_line().contains("width_lanes=1"));
    }
}
