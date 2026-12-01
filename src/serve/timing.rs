//! Scheduler wall time. Each participating lane is charged the duration of its batch. A request's wall time
//! from arrival to its last token is queue wait, then lane preparation, then its prefill and decode batches.
use std::fmt;
use std::time::{Duration, Instant};

fn rate(tokens: usize, elapsed: Duration) -> f64 {
    if elapsed.is_zero() { 0.0 } else { tokens as f64 / elapsed.as_secs_f64() }
}

#[derive(Default)]
pub(super) struct Phase {
    tokens: usize,
    elapsed: Duration,
}

impl Phase {
    pub(super) fn add(&mut self, tokens: usize, elapsed: Duration) {
        self.tokens += tokens;
        self.elapsed += elapsed;
    }

    pub(super) fn elapsed_ms(&self) -> u64 {
        self.elapsed.as_millis() as u64
    }
}

/// Completed per-request phase timing carried to request handlers, logs, and the traffic recorder.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct TimingSnapshot {
    pub(super) prep_ms: u64,
    pub(super) queue_ms: u64,
    pub(super) prefill_ms: u64,
    pub(super) decode_ms: u64,
    pub(super) summary: String,
}

pub(super) struct RequestTiming {
    pub(super) queue_wait: Duration,
    pub(super) busy_at_start: usize,
    /// Readying the lane after admission: prefix match/restore, reset, kept state, prompt upload.
    pub(super) prep: Duration,
    pub(super) prefill: Phase,
    pub(super) generation: Phase,
    /// Set only after the scheduler has successfully enqueued a token (keepalives do not count).
    pub(super) output_enqueued: bool,
}

impl RequestTiming {
    pub(super) fn snapshot(&self) -> TimingSnapshot {
        TimingSnapshot {
            prep_ms: self.prep.as_millis() as u64,
            queue_ms: self.queue_wait.as_millis() as u64,
            prefill_ms: self.prefill.elapsed_ms(),
            decode_ms: self.generation.elapsed_ms(),
            summary: self.to_string(),
        }
    }
}

impl fmt::Display for RequestTiming {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "queue_ms={:.1} prep_ms={:.1} prefill_ms={:.1} prefill_tok_s={:.1} decode_ms={:.1} decode_tok_s={:.1} lanes_busy_start={}",
            self.queue_wait.as_secs_f64() * 1000.0,
            self.prep.as_secs_f64() * 1000.0,
            self.prefill.elapsed.as_secs_f64() * 1000.0,
            rate(self.prefill.tokens, self.prefill.elapsed),
            self.generation.elapsed.as_secs_f64() * 1000.0,
            rate(self.generation.tokens, self.generation.elapsed),
            self.busy_at_start,
        )
    }
}

/// Scheduler command wall time, from host encode through observed completion or failure, once per
/// logical batch (including overlapped host work). These are not GPU hardware busy timestamps.
/// Deferrals, allocation-only attempts, CPU draft/sampling, and time between commands are excluded.
#[derive(Copy, Clone)]
pub(super) enum CommandPhase {
    /// Rows of the live prefill spans, one work item per prompt token.
    Prefill,
    /// One target row per ordinary decode lane (including a guided final prompt row).
    Decode,
    /// All target rows scored: one anchor plus k draft rows per lane, regardless of acceptance.
    Verify,
    /// Lanes in a synchronous GPU rejection call; CPU rejection has no command to count.
    VerifyReject,
}

#[derive(Default)]
struct CommandTotals {
    calls: u64,
    work_items: u64,
    wall: Duration,
}

impl CommandTotals {
    fn json(&self) -> serde_json::Value {
        serde_json::json!({"calls": self.calls, "work_items": self.work_items, "wall_us": self.wall.as_micros() as u64})
    }
}

#[derive(Default)]
struct CommandOutcomes {
    ok: CommandTotals,
    error: CommandTotals,
}

impl CommandOutcomes {
    fn json(&self) -> serde_json::Value {
        serde_json::json!({"ok": self.ok.json(), "error": self.error.json()})
    }
}

impl CommandPhase {
    /// A successful target command stays successful if a later reject or delivery fails. Errors
    /// count attempted units only; no individual row in a failed logical batch receives credit.
    /// Reject calls include the synchronous engine's argument checks, dispatch and result checks.
    pub(super) fn record<T, E>(
        self,
        metrics: &std::sync::Mutex<Counters>,
        work_items: usize,
        elapsed: Duration,
        result: Result<T, E>,
    ) -> Result<T, E> {
        let mut counters = metrics.lock().unwrap_or_else(|e| e.into_inner());
        let phase = &mut counters.commands[self as usize];
        let totals = if result.is_ok() { &mut phase.ok } else { &mut phase.error };
        totals.calls += 1;
        totals.work_items += work_items as u64;
        totals.wall += elapsed;
        result
    }
}

#[derive(Default)]
struct CancelledPrefill {
    jobs: u64,
    tokens: u64,
    before_first_output_jobs: u64,
    before_first_output_tokens: u64,
}

pub(super) struct Counters {
    cancelled_prefill: CancelledPrefill,
    pub(super) deliveries: super::work_log::Deliveries,
    lifetime_lane_seconds: f64,
    start: Instant,
    epoch: String,
    commands: [CommandOutcomes; 4],
    last_input: usize,
    last_output: usize,
    last_change: Instant,
    busy: usize,
    lane_seconds: f64,
    pub(super) queued: usize,
    pub(super) starts_spilled: u64,
    pub(super) input: usize,
    pub(super) output: usize,
    pub(super) admit_deferrals: u64,
    pub(super) step_deferrals: u64,
}

impl Counters {
    pub(super) fn new(now: Instant) -> Self {
        Self {
            cancelled_prefill: Default::default(),
            deliveries: Default::default(),
            lifetime_lane_seconds: 0.0,
            start: now,
            epoch: format!(
                "{}-{}",
                std::process::id(),
                std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_nanos()
            ),
            commands: Default::default(),
            last_input: 0,
            last_output: 0,
            last_change: now,
            busy: 0,
            lane_seconds: 0.0,
            queued: 0,
            starts_spilled: 0,
            input: 0,
            output: 0,
            admit_deferrals: 0,
            step_deferrals: 0,
        }
    }

    pub(super) fn record_cancelled(&mut self, timing: &RequestTiming) {
        let totals = &mut self.cancelled_prefill;
        let computed = timing.prefill.tokens as u64;
        totals.jobs += 1;
        totals.tokens += computed;
        if !timing.output_enqueued {
            totals.before_first_output_jobs += 1;
            totals.before_first_output_tokens += computed;
        }
    }

    pub(super) fn interval_output(&self) -> usize {
        self.output - self.last_output
    }

    pub(super) fn scheduler_work(&self) -> serde_json::Value {
        use CommandPhase::*;
        serde_json::json!({
            "epoch": self.epoch,
            "input_tokens": self.input,
            "output_tokens": self.output,
            "cancelled_prefill": {
                "jobs": self.cancelled_prefill.jobs,
                "tokens": self.cancelled_prefill.tokens,
                "before_first_output_jobs": self.cancelled_prefill.before_first_output_jobs,
                "before_first_output_tokens": self.cancelled_prefill.before_first_output_tokens,
            },
            "phases": {
                "prefill": self.commands[Prefill as usize].json(),
                "decode": self.commands[Decode as usize].json(),
                "verify": self.commands[Verify as usize].json(),
                "verify_reject": self.commands[VerifyReject as usize].json(),
            }
        })
    }

    fn accrue(&mut self, now: Instant) {
        let seconds = now.saturating_duration_since(self.last_change).as_secs_f64() * self.busy as f64;
        self.lane_seconds += seconds;
        self.lifetime_lane_seconds += seconds;
        self.last_change = now;
    }

    pub(super) fn lane_time_us(&mut self, now: Instant) -> u64 {
        self.accrue(now);
        (self.lifetime_lane_seconds * 1e6) as u64
    }

    pub(super) fn admit(&mut self, now: Instant, queued_at: Instant) -> RequestTiming {
        self.accrue(now);
        self.queued = self.queued.saturating_sub(1);
        self.busy += 1;
        RequestTiming {
            queue_wait: now.saturating_duration_since(queued_at),
            busy_at_start: self.busy,
            prep: Duration::ZERO,
            prefill: Phase::default(),
            generation: Phase::default(),
            output_enqueued: false,
        }
    }

    pub(super) fn release(&mut self, now: Instant) {
        self.accrue(now);
        self.busy = self.busy.saturating_sub(1);
    }

    pub(super) fn summarize(&mut self, now: Instant, waiting_in_gate: usize) -> String {
        self.accrue(now);
        let elapsed = now.saturating_duration_since(self.start);
        let lanes_busy_avg = if elapsed.is_zero() {
            self.busy as f64
        } else {
            self.lane_seconds / elapsed.as_secs_f64()
        };
        let queue_depth = self.queued.saturating_add(waiting_in_gate);
        let line = format!(
            "[serve] summary interval_s={:.1} lanes_busy_avg={:.2} input_tok_s={:.2} output_tok_s={:.2} queue_depth={}",
            elapsed.as_secs_f64(),
            lanes_busy_avg,
            rate(self.input - self.last_input, elapsed),
            rate(self.interval_output(), elapsed),
            queue_depth,
        );
        self.start = now;
        self.lane_seconds = 0.0;
        self.last_input = self.input;
        self.last_output = self.output;
        line
    }
}

/// Decode-step phase profile (`INK_SERVE_PROF=<steps>`, timing only): every `<steps>` decode steps of the same
/// lane count, print each phase's median milliseconds to stderr. Off (no clock reads) when unset.
pub(super) struct StepProf {
    every: usize,
    lanes: usize,
    last_start: Option<Instant>,
    rows: Vec<[f64; StepProf::N]>,
}

impl StepProf {
    pub(super) const N: usize = 10;
    const NAMES: [&'static str; StepProf::N] =
        ["cycle", "pre", "encode", "overlap", "wait", "post", "sample", "gpu", "dark", "disp"];

    pub(super) fn from_env() -> StepProf {
        let every = std::env::var("INK_SERVE_PROF").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        StepProf { every, lanes: 0, last_start: None, rows: Vec::new() }
    }

    pub(super) fn on(&self) -> bool {
        self.every > 0
    }

    pub(super) fn now(&self) -> Option<Instant> {
        self.on().then(Instant::now)
    }

    /// One decode step: `t` holds the instants before pre-work, encode, commit, wait, post-work, sampling and after.
    pub(super) fn record(&mut self, lanes: usize, t: [Option<Instant>; 7], gpu_ms: f64, dispatches: u64) {
        let Some(t) = t.into_iter().collect::<Option<Vec<Instant>>>() else { return };
        if lanes != self.lanes {
            self.rows.clear();
            self.lanes = lanes;
            self.last_start = None;
        }
        let ms = |a: Instant, b: Instant| b.saturating_duration_since(a).as_secs_f64() * 1e3;
        let cycle = self.last_start.map_or(f64::NAN, |s| ms(s, t[0]));
        self.last_start = Some(t[0]);
        let wall = ms(t[0], t[6]);
        self.rows.push([
            cycle,
            ms(t[0], t[1]),
            ms(t[1], t[2]),
            ms(t[2], t[3]),
            ms(t[3], t[4]),
            ms(t[4], t[5]),
            ms(t[5], t[6]),
            gpu_ms,
            wall - gpu_ms,
            dispatches as f64,
        ]);
        if self.rows.len() >= self.every {
            let mut line = format!("[serve prof] lanes={lanes} steps={}", self.rows.len());
            for (k, name) in StepProf::NAMES.iter().enumerate() {
                let mut v: Vec<f64> = self.rows.iter().map(|r| r[k]).filter(|x| x.is_finite()).collect();
                v.sort_by(|a, b| a.total_cmp(b));
                if let Some(m) = v.get(v.len() / 2) {
                    line += &format!(" {name}={m:.2}");
                }
            }
            eprintln!("{line}");
            self.rows.clear();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn request_charges_only_its_prefill_and_decode_batches() {
        let start = Instant::now();
        let mut counters = Counters::new(start);
        counters.queued = 2;
        counters.admit(start, start);
        let mut timing = counters.admit(start + Duration::from_millis(50), start);
        timing.prefill.add(4, Duration::from_millis(25));
        timing.prefill.add(6, Duration::from_millis(75));
        assert_eq!(
            timing.to_string(),
            "queue_ms=50.0 prep_ms=0.0 prefill_ms=100.0 prefill_tok_s=100.0 decode_ms=0.0 decode_tok_s=0.0 lanes_busy_start=2"
        );
        timing.generation.add(1, Duration::from_millis(50));
        let snap = timing.snapshot();
        assert_eq!(snap.queue_ms, 50);
        assert_eq!(snap.prefill_ms, 100);
        assert_eq!(snap.decode_ms, 50);
        assert!(snap.summary.contains("decode_ms=50.0 decode_tok_s=20.0"));
    }

    #[test]
    fn lane_preparation_is_its_own_phase() {
        // Admission at 40 ms, preparation 15 ms, then a 30 ms prefill: preparation is charged to neither the
        // queue wait (it starts after admission) nor the prefill rate (it moves no prompt tokens).
        let queued = Instant::now();
        let mut counters = Counters::new(queued);
        counters.queued = 1;
        let mut timing = counters.admit(queued + Duration::from_millis(40), queued);
        timing.prep = Duration::from_millis(15);
        timing.prefill.add(6, Duration::from_millis(30));
        assert_eq!(
            timing.to_string(),
            "queue_ms=40.0 prep_ms=15.0 prefill_ms=30.0 prefill_tok_s=200.0 decode_ms=0.0 decode_tok_s=0.0 lanes_busy_start=1"
        );
        let total = timing.queue_wait + timing.prep + timing.prefill.elapsed;
        assert_eq!(total, Duration::from_millis(85));
    }

    #[test]
    fn scheduler_work_counts_batches_once_across_summary_windows() {
        let start = Instant::now();
        let metrics = std::sync::Mutex::new(Counters::new(start));
        let us = Duration::from_micros;
        CommandPhase::Prefill.record(&metrics, 1024, us(500), Ok::<_, ()>(())).unwrap();
        CommandPhase::Decode.record(&metrics, 3, us(20), Ok::<_, ()>(())).unwrap();
        {
            let mut m = metrics.lock().unwrap();
            m.input += 1024;
            m.output += 3;
            m.summarize(start + Duration::from_secs(60), 0);
            assert_eq!(m.interval_output(), 0);
        }
        CommandPhase::Decode.record(&metrics, 2, us(90), Err::<(), _>("chunk fault")).unwrap_err();
        CommandPhase::Verify.record(&metrics, 6, us(30), Ok::<_, ()>(())).unwrap();
        CommandPhase::VerifyReject.record(&metrics, 2, us(5), Err::<(), _>("reject fault")).unwrap_err();
        let mut m = metrics.lock().unwrap();
        m.input += 4;
        m.output += 1;
        assert_eq!(m.interval_output(), 1);
        let v = m.scheduler_work();
        assert_eq!(v["input_tokens"], 1028);
        assert_eq!(v["output_tokens"], 4);
        assert_eq!(v["phases"]["prefill"]["ok"], serde_json::json!({"calls": 1, "work_items": 1024, "wall_us": 500}));
        assert_eq!(v["phases"]["decode"]["ok"], serde_json::json!({"calls": 1, "work_items": 3, "wall_us": 20}));
        assert_eq!(v["phases"]["decode"]["error"], serde_json::json!({"calls": 1, "work_items": 2, "wall_us": 90}));
        assert_eq!(v["phases"]["verify"]["ok"], serde_json::json!({"calls": 1, "work_items": 6, "wall_us": 30}));
        assert_eq!(v["phases"]["verify_reject"]["ok"]["work_items"], 0);
        assert_eq!(v["phases"]["verify_reject"]["error"]["wall_us"], 5);
        m.summarize(start + Duration::from_secs(120), 0);
        assert_eq!(m.scheduler_work(), v);
        assert_ne!(m.epoch, Counters::new(start).epoch);
    }

    #[test]
    fn summary_accounts_for_busy_idle_and_cross_window_jobs() {
        let start = Instant::now();
        let at = |s| start + Duration::from_secs(s);
        let mut c = Counters::new(start);
        c.queued = 3;
        c.admit(at(10), start);
        c.admit(at(20), start);
        c.release(at(40));
        c.input = 300;
        c.output = 60;
        assert_eq!(
            c.summarize(at(60), 0),
            "[serve] summary interval_s=60.0 lanes_busy_avg=1.17 input_tok_s=5.00 output_tok_s=1.00 queue_depth=1"
        );
        c.release(at(90));
        assert_eq!(
            c.summarize(at(120), 2),
            "[serve] summary interval_s=60.0 lanes_busy_avg=0.50 input_tok_s=0.00 output_tok_s=0.00 queue_depth=3"
        );
        assert!(c.summarize(at(180), 0).contains("lanes_busy_avg=0.00"));
        // Zero-duration summary must never produce NaN.
        assert!(!c.summarize(at(180), 0).contains("NaN"));
    }
}
