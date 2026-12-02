//! Ordinary decode-batch diagnostics (`INK_DECODE_BATCH_HIST=<N>`).
//!
//! Off unless `<N>` is a positive integer. Then each ordinary decode batch (one new token per lane,
//! not a prefill step and not a speculative verify) bins every lane's context length. Every Nth such
//! batch is a Metal phase-capture sample. The overhead counter records only that sample, so a sparse
//! period stays small next to a decode step. Unset, empty, or `0` does not bin and does not capture.

use std::time::Duration;

/// Context-length edges in tokens. Bin `i` is `[edges[i-1], edges[i])`, with open ends.
const EDGES: [usize; 7] = [1_024, 4_096, 16_384, 65_536, 131_072, 262_144, 1_048_576];
pub(super) const BINS: usize = EDGES.len() + 1;
const BIN_NAMES: [&str; BINS] = ["<1k", "<4k", "<16k", "<64k", "<128k", "<256k", "<1M", ">=1M"];

/// Encoder cap for one sampled capture. Matches the dev profiler's buffer so a decode step's kernel
/// runs fit; the split is paid only on a sample (`metal::prof_arm`).
pub(super) const METAL_PHASE_ENCODERS: usize = 1 << 16;

#[derive(Clone, Debug)]
pub(super) struct DecodeBatchHist {
    every: u64,
    seen: u64,
    bins: [u64; BINS],
    pending_capture: bool,
    captures: u64,
    overhead_ns: u128,
    last_phases: u64,
    last_dispatches: u64,
    warned: bool,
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
            last_phases: 0,
            last_dispatches: 0,
            warned: false,
        }
    }

    pub(super) fn on(&self) -> bool {
        self.every > 0
    }

    /// Bin each lane context of one ordinary decode batch.
    ///
    /// Returns whether the sampler wants a Metal phase capture. Off: bins stay put and the answer is
    /// never yes, so the caller does not arm the profiler.
    pub(super) fn begin_batch(&mut self, contexts: impl IntoIterator<Item = usize>) -> bool {
        if self.every == 0 {
            return false;
        }
        let mut lanes = 0usize;
        for ctx in contexts {
            self.bins[bin_index(ctx)] += 1;
            lanes += 1;
        }
        if lanes == 0 {
            return false;
        }
        self.seen += 1;
        let capture = self.seen % self.every == 0;
        self.pending_capture = capture;
        capture
    }

    pub(super) fn note_unavailable(&mut self, err: &str) {
        if self.warned {
            return;
        }
        self.warned = true;
        eprintln!("[decode-hist] Metal phase capture unavailable ({err}); context histogram still records");
    }

    /// Add instrumentation cost for the capture `begin_batch` just requested.
    ///
    /// No-op unless that call's sampler said yes, so a histogram-only batch does not move the counter.
    pub(super) fn finish_capture(&mut self, phases: u64, dispatches: u64, overhead: Duration) -> bool {
        if !self.pending_capture {
            return false;
        }
        self.pending_capture = false;
        self.captures += 1;
        self.last_phases = phases;
        self.last_dispatches = dispatches;
        self.overhead_ns = self.overhead_ns.saturating_add(overhead.as_nanos());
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

    /// Capture cost spread across the decode batches that produced it. Zero before the first sample.
    pub(super) fn amortized_overhead_ns(&self) -> u128 {
        if self.seen == 0 {
            0
        } else {
            self.overhead_ns / u128::from(self.seen)
        }
    }

    /// The sampled instrumentation is small when its cost, spread across the observed batches, is
    /// under one percent of `step`. A capture on every batch can fail this; a sparse period passes
    /// once the same capture is diluted.
    pub(super) fn overhead_is_small(&self, step: Duration) -> bool {
        let step_ns = step.as_nanos();
        if step_ns == 0 {
            return self.overhead_ns == 0;
        }
        self.amortized_overhead_ns().saturating_mul(100) < step_ns
    }

    pub(super) fn summary_line(&self, lanes: usize) -> String {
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
        format!(
            "[decode-hist] lanes={lanes} batches={} captures={} phases={} dispatches={} overhead_ns={} amortized_ns={} bins={bins}",
            self.seen,
            self.captures,
            self.last_phases,
            self.last_dispatches,
            self.overhead_ns,
            self.amortized_overhead_ns(),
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
        assert!(!off.begin_batch([128usize, 20_000]));
        assert!(!off.finish_capture(4, 10, Duration::from_micros(50)));
        assert_eq!(off.count_at(128), 0);
        assert_eq!(off.count_at(20_000), 0);
        assert_eq!(off.overhead_ns(), 0);
        assert_eq!(off.captures(), 0);
        assert_eq!(off.last_phases(), 0);

        let mut off0 = DecodeBatchHist::off();
        assert!(!off0.begin_batch([4_096]));
        assert_eq!(off0.count_at(4_096), 0);

        // Period 2: the first ordinary batch is histogram-only. The sampler has not asked for a
        // capture, so finishing one must not move the overhead counter.
        let mut on = DecodeBatchHist::parse("2");
        assert!(on.on());
        assert_ne!(bin_index(128), bin_index(20_000));
        assert!(!on.begin_batch([128usize, 20_000]));
        assert!(!on.finish_capture(9, 99, Duration::from_micros(80)));
        assert_eq!(on.count_at(128), 1);
        assert_eq!(on.count_at(20_000), 1);
        assert_eq!(on.overhead_ns(), 0);
        assert_eq!(on.captures(), 0);
        assert_eq!(on.last_phases(), 0);

        assert!(on.begin_batch([128usize, 20_000]));
        assert!(on.finish_capture(6, 40, Duration::from_micros(40)));
        assert_eq!(on.count_at(128), 2);
        assert_eq!(on.count_at(20_000), 2);
        assert_eq!(on.overhead_ns(), 40_000);
        assert_eq!(on.captures(), 1);
        assert_eq!(on.last_phases(), 6);
        assert!(on.overhead_is_small(Duration::from_millis(5)));
        assert_eq!(on.amortized_overhead_ns(), 20_000);

        // Capturing every batch keeps the full cost. The same check then says it is not small.
        let mut dense = DecodeBatchHist::parse("1");
        assert!(dense.begin_batch([8usize]));
        assert!(dense.finish_capture(1, 1, Duration::from_millis(2)));
        assert!(!dense.overhead_is_small(Duration::from_millis(5)));
    }
}
