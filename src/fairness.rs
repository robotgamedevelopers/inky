//! Per-request scheduler fairness for the traffic record (`response.sched`).
//!
//! Times are milliseconds on one caller-supplied epoch clock. The record is keyed by the request
//! ordinal (`req`, the same value as the job sequence Aurora uses). A lane slot is reused, so it
//! is not an identity. Numbers only: counts, durations, and null when a value was never observed.

use serde_json::{json, Value};

/// What the request was waiting on. Queue is admission, before the lane is runnable.
pub(crate) const PHASE_QUEUE: u8 = 0;
pub(crate) const PHASE_PREFILL: u8 = 1;
pub(crate) const PHASE_DECODE: u8 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Phase {
    Queue,
    Prefill,
    Decode,
}

impl Phase {
    fn code(self) -> u8 {
        match self {
            Phase::Queue => PHASE_QUEUE,
            Phase::Prefill => PHASE_PREFILL,
            Phase::Decode => PHASE_DECODE,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct OpenWait {
    kind: Phase,
    since: u64,
}

#[derive(Clone, Copy, Debug)]
struct SpanRec {
    tokens: usize,
    short_nontail: bool,
}

/// One request's fairness counters. The clock is an argument so a test can step it.
#[derive(Clone, Debug)]
pub(crate) struct RequestSched {
    req: u64,
    lane: Option<usize>,
    align: usize,
    arrived_ms: Option<u64>,
    admitted: bool,
    queue_ms: u64,
    phase: Phase,
    pos: usize,
    end: usize,
    first_runnable: Option<u64>,
    first_dispatch: Option<u64>,
    first_output: Option<u64>,
    terminal: Option<u64>,
    open: Option<OpenWait>,
    prefill_unscheduled_ms: u64,
    decode_unscheduled_ms: u64,
    prefill_wait_max_ms: u64,
    decode_wait_max_ms: u64,
    prefill_skips: u64,
    decode_skips: u64,
    spans: Vec<SpanRec>,
    computed: u64,
    in_flight: Option<usize>,
    output_enqueued: u64,
    censored: bool,
}

impl Default for RequestSched {
    fn default() -> Self {
        Self::unbound()
    }
}

impl RequestSched {
    pub(crate) fn unbound() -> Self {
        Self {
            req: 0,
            lane: None,
            align: crate::blocks::BLOCK,
            arrived_ms: None,
            admitted: false,
            queue_ms: 0,
            phase: Phase::Queue,
            pos: 0,
            end: 0,
            first_runnable: None,
            first_dispatch: None,
            first_output: None,
            terminal: None,
            open: None,
            prefill_unscheduled_ms: 0,
            decode_unscheduled_ms: 0,
            prefill_wait_max_ms: 0,
            decode_wait_max_ms: 0,
            prefill_skips: 0,
            decode_skips: 0,
            spans: Vec::new(),
            computed: 0,
            in_flight: None,
            output_enqueued: 0,
            censored: false,
        }
    }

    pub(crate) fn started(&self) -> bool {
        self.arrived_ms.is_some()
    }

    pub(crate) fn arrive(&mut self, req: u64, now: u64) {
        if self.arrived_ms.is_some() {
            return;
        }
        self.req = req;
        self.arrived_ms = Some(now);
        self.phase = Phase::Queue;
    }

    /// Admission. Closes queue time. Does not start the runnable wait (lane prep is still ahead).
    pub(crate) fn admit(&mut self, lane: usize, now: u64) {
        if self.terminal.is_some() || self.admitted {
            return;
        }
        self.admitted = true;
        self.lane = Some(lane);
        if let Some(arrived) = self.arrived_ms {
            self.queue_ms = now.saturating_sub(arrived);
        }
    }

    /// The lane can take a prefill or decode span. Opens the runnable wait.
    pub(crate) fn mark_runnable(&mut self, phase: Phase, pos: usize, end: usize, now: u64) {
        if self.terminal.is_some() {
            return;
        }
        if self.first_runnable.is_none() {
            self.first_runnable = Some(now);
        }
        self.phase = phase;
        self.pos = pos;
        self.end = end;
        if self.open.is_none() {
            self.open = Some(OpenWait { kind: phase, since: now });
        }
    }

    /// A step passed this runnable request over. The wait stays open, so the skips are one stretch.
    pub(crate) fn skip(&mut self, _now: u64) {
        if self.terminal.is_some() || self.in_flight.is_some() {
            return;
        }
        let Some(open) = self.open else { return };
        match open.kind {
            Phase::Prefill => self.prefill_skips = self.prefill_skips.saturating_add(1),
            Phase::Decode => self.decode_skips = self.decode_skips.saturating_add(1),
            Phase::Queue => {}
        }
    }

    /// The step gave this request a span. Closes the runnable wait. A prefill span is remembered
    /// until its rows are committed or the request is cancelled.
    pub(crate) fn dispatch(&mut self, phase: Phase, tokens: usize, is_tail: bool, now: u64) {
        if self.terminal.is_some() || tokens == 0 {
            return;
        }
        self.phase = phase;
        self.close_wait(now, false);
        if self.first_dispatch.is_none() {
            self.first_dispatch = Some(now);
        }
        if phase == Phase::Prefill {
            let short_nontail = tokens < self.align && !is_tail;
            self.spans.push(SpanRec { tokens, short_nontail });
            self.in_flight = Some(tokens);
        }
    }

    /// The prefill span's rows were computed. Books them once. If prompt remains, the next wait opens.
    pub(crate) fn commit_prefill(&mut self, tokens: usize, pos: usize, now: u64) {
        if self.terminal.is_some() {
            return;
        }
        self.pos = pos;
        if self.in_flight.take().is_some() {
            self.computed = self.computed.saturating_add(tokens as u64);
        }
        if pos < self.end {
            self.phase = Phase::Prefill;
            self.open = Some(OpenWait { kind: Phase::Prefill, since: now });
        } else {
            self.phase = Phase::Decode;
            self.open = Some(OpenWait { kind: Phase::Decode, since: now });
        }
    }

    /// A decode step finished. The next decode wait opens. Prefill totals are left alone.
    pub(crate) fn commit_decode(&mut self, pos: usize, now: u64) {
        if self.terminal.is_some() {
            return;
        }
        self.pos = pos;
        self.phase = Phase::Decode;
        self.in_flight = None;
        self.open = Some(OpenWait { kind: Phase::Decode, since: now });
    }

    pub(crate) fn enqueue_output(&mut self, n: u64, now: u64) {
        if self.terminal.is_some() || n == 0 {
            return;
        }
        if self.first_output.is_none() {
            self.first_output = Some(now);
        }
        self.output_enqueued = self.output_enqueued.saturating_add(n);
    }

    /// Client gone or the lane dropped the request. An open wait is closed and marked censored.
    /// In-flight prefill rows are booked once; a later commit does not add them again.
    pub(crate) fn cancel(&mut self, phase: Phase, pos: usize, end: usize, now: u64) {
        if self.terminal.is_some() {
            return;
        }
        if !self.admitted {
            if let Some(arrived) = self.arrived_ms {
                self.queue_ms = now.saturating_sub(arrived);
            }
        }
        self.phase = phase;
        self.pos = pos;
        self.end = end;
        self.close_wait(now, true);
        if let Some(tokens) = self.in_flight.take() {
            self.computed = self.computed.saturating_add(tokens as u64);
        }
        self.terminal = Some(now);
    }

    /// Cancel using the phase and position already stored (the connection thread does not own the lane).
    pub(crate) fn cancel_open(&mut self, now: u64) {
        let phase = self.phase;
        let pos = self.pos;
        let end = self.end;
        self.cancel(phase, pos, end, now);
    }

    /// The request finished without a cancel. An open wait closes, and it is not censored.
    pub(crate) fn finish(&mut self, now: u64) {
        if self.terminal.is_some() {
            return;
        }
        self.close_wait(now, false);
        self.terminal = Some(now);
    }

    /// The stream ended without Done and without a client cancel. The open wait closes
    /// without the censor flag. In-flight rows are booked once. A later commit does not add them again.
    pub(crate) fn seal(&mut self, now: u64) {
        if self.terminal.is_some() {
            return;
        }
        if !self.admitted {
            if let Some(arrived) = self.arrived_ms {
                self.queue_ms = now.saturating_sub(arrived);
            }
        }
        self.close_wait(now, false);
        if let Some(tokens) = self.in_flight.take() {
            self.computed = self.computed.saturating_add(tokens as u64);
        }
        self.terminal = Some(now);
    }

    fn close_wait(&mut self, now: u64, censor: bool) {
        let Some(open) = self.open.take() else { return };
        let dt = now.saturating_sub(open.since);
        match open.kind {
            Phase::Prefill => {
                self.prefill_unscheduled_ms = self.prefill_unscheduled_ms.saturating_add(dt);
                self.prefill_wait_max_ms = self.prefill_wait_max_ms.max(dt);
            }
            Phase::Decode => {
                self.decode_unscheduled_ms = self.decode_unscheduled_ms.saturating_add(dt);
                self.decode_wait_max_ms = self.decode_wait_max_ms.max(dt);
            }
            Phase::Queue => {}
        }
        if censor {
            self.censored = true;
        }
    }

    pub(crate) fn snapshot(&self) -> SchedSnapshot {
        let steps = self.spans.len() as u64;
        let dispatched: u64 = self.spans.iter().map(|s| s.tokens as u64).sum();
        let short = self.spans.iter().filter(|s| s.short_nontail).count() as u64;
        let (min, max, mean) = if self.spans.is_empty() {
            (None, None, None)
        } else {
            let min = self.spans.iter().map(|s| s.tokens as u64).min();
            let max = self.spans.iter().map(|s| s.tokens as u64).max();
            let mean = dispatched as f64 / steps as f64;
            (min, max, Some(mean))
        };
        SchedSnapshot {
            req: self.req,
            lane: self.lane,
            queue_ms: self.queue_ms,
            runnable_unscheduled_ms: self.prefill_unscheduled_ms,
            decode_unscheduled_ms: self.decode_unscheduled_ms,
            prefill_wait_max_ms: self.prefill_wait_max_ms,
            decode_wait_max_ms: self.decode_wait_max_ms,
            prefill_skips: self.prefill_skips,
            decode_skips: self.decode_skips,
            t_runnable_ms: self.first_runnable,
            t_dispatch_ms: self.first_dispatch,
            t_output_ms: self.first_output,
            t_terminal_ms: self.terminal,
            prefill_steps: steps,
            prefill_tokens_min: min,
            prefill_tokens_mean: mean,
            prefill_tokens_max: max,
            prefill_short_nontail: short,
            prefill_tokens_dispatched: dispatched,
            prefill_tokens_computed: self.computed,
            censored: u64::from(self.censored),
            phase: u64::from(self.phase.code()),
            prefill_pos: self.pos as u64,
            prefill_end: self.end as u64,
            output_enqueued: self.output_enqueued,
        }
    }
}

/// Numbers copied onto `response.sched`. Absent clocks and an unknown min/mean/max are null.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct SchedSnapshot {
    pub(crate) req: u64,
    pub(crate) lane: Option<usize>,
    pub(crate) queue_ms: u64,
    pub(crate) runnable_unscheduled_ms: u64,
    pub(crate) decode_unscheduled_ms: u64,
    pub(crate) prefill_wait_max_ms: u64,
    pub(crate) decode_wait_max_ms: u64,
    pub(crate) prefill_skips: u64,
    pub(crate) decode_skips: u64,
    pub(crate) t_runnable_ms: Option<u64>,
    pub(crate) t_dispatch_ms: Option<u64>,
    pub(crate) t_output_ms: Option<u64>,
    pub(crate) t_terminal_ms: Option<u64>,
    pub(crate) prefill_steps: u64,
    pub(crate) prefill_tokens_min: Option<u64>,
    pub(crate) prefill_tokens_mean: Option<f64>,
    pub(crate) prefill_tokens_max: Option<u64>,
    pub(crate) prefill_short_nontail: u64,
    pub(crate) prefill_tokens_dispatched: u64,
    pub(crate) prefill_tokens_computed: u64,
    pub(crate) censored: u64,
    pub(crate) phase: u64,
    pub(crate) prefill_pos: u64,
    pub(crate) prefill_end: u64,
    pub(crate) output_enqueued: u64,
}

fn opt_u64(v: Option<&Value>, key: &str) -> Result<Option<u64>, String> {
    match v {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v.as_u64().map(Some).ok_or_else(|| format!("response.sched.{key} is not a number")),
    }
}

fn req_u64(obj: &serde_json::Map<String, Value>, key: &str) -> Result<u64, String> {
    obj.get(key).and_then(|v| v.as_u64()).ok_or_else(|| format!("response.sched.{key} missing"))
}

impl SchedSnapshot {
    pub(crate) fn to_json(&self) -> Value {
        let opt = |n: Option<u64>| match n {
            Some(n) => json!(n),
            None => Value::Null,
        };
        json!({
            "req": self.req,
            "lane": self.lane.map(|n| n as u64),
            "queue_ms": self.queue_ms,
            "runnable_unscheduled_ms": self.runnable_unscheduled_ms,
            "decode_unscheduled_ms": self.decode_unscheduled_ms,
            "prefill_wait_max_ms": self.prefill_wait_max_ms,
            "decode_wait_max_ms": self.decode_wait_max_ms,
            "prefill_skips": self.prefill_skips,
            "decode_skips": self.decode_skips,
            "t_runnable_ms": opt(self.t_runnable_ms),
            "t_dispatch_ms": opt(self.t_dispatch_ms),
            "t_output_ms": opt(self.t_output_ms),
            "t_terminal_ms": opt(self.t_terminal_ms),
            "prefill_steps": self.prefill_steps,
            "prefill_tokens_min": opt(self.prefill_tokens_min),
            "prefill_tokens_mean": self.prefill_tokens_mean.map(|n| json!(n)).unwrap_or(Value::Null),
            "prefill_tokens_max": opt(self.prefill_tokens_max),
            "prefill_short_nontail": self.prefill_short_nontail,
            "prefill_tokens_dispatched": self.prefill_tokens_dispatched,
            "prefill_tokens_computed": self.prefill_tokens_computed,
            "censored": self.censored,
            "phase": self.phase,
            "prefill_pos": self.prefill_pos,
            "prefill_end": self.prefill_end,
            "output_enqueued": self.output_enqueued,
        })
    }

    pub(crate) fn from_json(v: &Value) -> Result<Self, String> {
        let obj = v.as_object().ok_or("response.sched must be an object")?;
        let mean = match obj.get("prefill_tokens_mean") {
            None | Some(Value::Null) => None,
            Some(v) => Some(v.as_f64().ok_or("response.sched.prefill_tokens_mean is not a number")?),
        };
        let lane = match obj.get("lane") {
            None | Some(Value::Null) => None,
            Some(v) => Some(
                usize::try_from(v.as_u64().ok_or("response.sched.lane is not a number")?)
                    .map_err(|_| "response.sched.lane is not a lane index".to_string())?,
            ),
        };
        Ok(Self {
            req: req_u64(obj, "req")?,
            lane,
            queue_ms: req_u64(obj, "queue_ms")?,
            runnable_unscheduled_ms: req_u64(obj, "runnable_unscheduled_ms")?,
            decode_unscheduled_ms: req_u64(obj, "decode_unscheduled_ms")?,
            prefill_wait_max_ms: req_u64(obj, "prefill_wait_max_ms")?,
            decode_wait_max_ms: req_u64(obj, "decode_wait_max_ms")?,
            prefill_skips: req_u64(obj, "prefill_skips")?,
            decode_skips: req_u64(obj, "decode_skips")?,
            t_runnable_ms: opt_u64(obj.get("t_runnable_ms"), "t_runnable_ms")?,
            t_dispatch_ms: opt_u64(obj.get("t_dispatch_ms"), "t_dispatch_ms")?,
            t_output_ms: opt_u64(obj.get("t_output_ms"), "t_output_ms")?,
            t_terminal_ms: opt_u64(obj.get("t_terminal_ms"), "t_terminal_ms")?,
            prefill_steps: req_u64(obj, "prefill_steps")?,
            prefill_tokens_min: opt_u64(obj.get("prefill_tokens_min"), "prefill_tokens_min")?,
            prefill_tokens_mean: mean,
            prefill_tokens_max: opt_u64(obj.get("prefill_tokens_max"), "prefill_tokens_max")?,
            prefill_short_nontail: req_u64(obj, "prefill_short_nontail")?,
            prefill_tokens_dispatched: req_u64(obj, "prefill_tokens_dispatched")?,
            prefill_tokens_computed: req_u64(obj, "prefill_tokens_computed")?,
            censored: req_u64(obj, "censored")?,
            phase: req_u64(obj, "phase")?,
            prefill_pos: req_u64(obj, "prefill_pos")?,
            prefill_end: req_u64(obj, "prefill_end")?,
            output_enqueued: req_u64(obj, "output_enqueued")?,
        })
    }
}

fn numbers_only(v: &Value) {
    match v {
        Value::Null | Value::Number(_) => {}
        Value::Object(map) => {
            for child in map.values() {
                numbers_only(child);
            }
        }
        Value::Array(items) => {
            for child in items {
                numbers_only(child);
            }
        }
        other => panic!("response.sched holds a non-number: {other}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::record::ResponseMetrics;

    /// Delayed admission, two skips as one prefill wait, a finished span plus a short in-flight span,
    /// then cancel. A second request reuses the lane, is never dispatched, and does not touch the first.
    #[test]
    fn fairness_delayed_admit_two_skips_partial_cancel() {
        let mut a = RequestSched::unbound();
        a.arrive(4, 5_000_000);
        a.admit(1, 5_000_500);
        a.mark_runnable(Phase::Prefill, 0, 400, 5_000_560);
        a.skip(5_000_700);
        a.skip(5_000_900);
        a.dispatch(Phase::Prefill, 64, false, 5_001_000);
        a.commit_prefill(64, 64, 5_001_050);
        a.enqueue_output(2, 5_001_080);
        a.dispatch(Phase::Prefill, 16, false, 5_001_100);
        a.cancel(Phase::Prefill, 64, 400, 5_001_250);
        // The in-flight 16 was booked by cancel. A late commit must not book it again.
        a.commit_prefill(16, 80, 5_001_300);
        a.cancel(Phase::Prefill, 80, 400, 5_001_400);

        let snap = a.snapshot();
        assert_eq!(snap.req, 4, "ordinal, not the lane");
        assert_eq!(snap.lane, Some(1));
        assert_eq!(snap.queue_ms, 500, "admission queue");
        assert_eq!(snap.runnable_unscheduled_ms, 490, "ready for prefill but not in a span");
        assert_ne!(snap.queue_ms, snap.runnable_unscheduled_ms);
        assert_eq!(snap.prefill_skips, 2);
        assert_eq!(snap.prefill_wait_max_ms, 440, "both skips are one uninterrupted wait");
        assert!(snap.prefill_wait_max_ms > 50, "the later 50 ms wait is shorter");
        assert_eq!(snap.decode_unscheduled_ms, 0);
        assert_eq!(snap.decode_wait_max_ms, 0);
        assert_eq!(snap.decode_skips, 0);
        assert_eq!(snap.t_runnable_ms, Some(5_000_560));
        assert_eq!(snap.t_dispatch_ms, Some(5_001_000));
        assert_eq!(snap.t_output_ms, Some(5_001_080));
        assert_eq!(snap.t_terminal_ms, Some(5_001_250));
        assert_eq!(snap.prefill_steps, 2);
        assert_eq!(snap.prefill_tokens_dispatched, 80);
        assert_eq!(snap.prefill_tokens_computed, 80, "in-flight rows reconciled once");
        assert_eq!(snap.prefill_short_nontail, 1, "16 is short and does not finish the prompt");
        assert_eq!(snap.prefill_tokens_min, Some(16));
        assert_eq!(snap.prefill_tokens_max, Some(64));
        let derived = snap.prefill_tokens_dispatched as f64 / snap.prefill_steps as f64;
        assert_eq!(snap.prefill_tokens_mean, Some(derived));
        assert_eq!(derived, 40.0);
        assert_eq!(snap.censored, 0, "cancel fell during the in-flight span, whose wait had already closed");
        assert_eq!(snap.phase, u64::from(PHASE_PREFILL));
        assert_eq!(snap.prefill_pos, 64);
        assert_eq!(snap.prefill_end, 400);
        assert_eq!(snap.output_enqueued, 2);

        let frozen = snap.clone();
        // Lane 1 is reused by a request that never receives a span.
        let mut b = RequestSched::unbound();
        b.arrive(9, 8_000_000);
        b.admit(1, 8_000_250);
        b.mark_runnable(Phase::Prefill, 0, 128, 8_000_300);
        b.skip(8_000_360);
        b.skip(8_000_420);
        b.cancel(Phase::Prefill, 0, 128, 8_000_500);
        let other = b.snapshot();
        assert_eq!(a.snapshot(), frozen, "the reused lane must not write into request 4");
        assert_eq!(other.req, 9);
        assert_eq!(other.lane, Some(1));
        assert_ne!(other.req, frozen.req);
        assert_eq!(other.queue_ms, 250);
        assert_eq!(other.runnable_unscheduled_ms, 200);
        assert_ne!(other.queue_ms, other.runnable_unscheduled_ms);
        assert_eq!(other.prefill_skips, 2);
        assert_eq!(other.prefill_wait_max_ms, 200);
        assert_eq!(other.prefill_steps, 0);
        assert_eq!(other.prefill_tokens_dispatched, 0);
        assert_eq!(other.prefill_tokens_min, None, "never dispatched: min is unknown");
        assert_eq!(other.prefill_tokens_mean, None);
        assert_eq!(other.prefill_tokens_max, None);
        assert_eq!(other.t_dispatch_ms, None);
        assert_eq!(other.censored, 1, "cancel closed the open prefill wait");
        assert_eq!(other.prefill_pos, 0);
        assert_eq!(other.prefill_end, 128);
        assert_eq!(other.output_enqueued, 0);
        assert_eq!(other.t_runnable_ms, Some(8_000_300));
        assert_eq!(other.t_output_ms, None);
        assert_eq!(other.t_terminal_ms, Some(8_000_500));

        let metrics = ResponseMetrics {
            prompt_tokens: 400,
            completion_tokens: 2,
            ttft_ms: 1,
            total_ms: 2,
            queue_ms: snap.queue_ms,
            prefill_ms: 1,
            decode_ms: 0,
            finish_reason: "cancelled".into(),
            status_code: 499,
            generation_finish_reason: None,
            delivery_status: None,
            reuse: None,
            sched: Some(snap.clone()),
        };
        let body = metrics.to_json();
        numbers_only(&body["sched"]);
        assert_eq!(body["sched"]["req"], 4);
        assert!(body["sched"]["prefill_tokens_min"].is_number());
        let back = ResponseMetrics::from_json(&body).unwrap();
        assert_eq!(back.sched, Some(snap));

        let bare = other.to_json();
        numbers_only(&bare);
        assert!(bare["prefill_tokens_min"].is_null());
        assert_eq!(SchedSnapshot::from_json(&bare).unwrap(), other);
    }
}
