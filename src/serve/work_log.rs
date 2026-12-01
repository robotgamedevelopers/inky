//! Content-free cumulative snapshots in the operator's existing server log.
use super::{Ctx, TurnDelivery};
use serde_json::{json, Value};
use std::sync::atomic::Ordering::Relaxed;
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Default, Eq, PartialEq)]
pub(super) struct Checkpoints {
    pub(super) saved: u64,
    pub(super) evicted: u64,
    pub(super) matched: u64,
    pub(super) credited_tokens: u64,
    pub(super) live: u64,
    pub(super) host_bytes: u64,
}

#[derive(Default)]
pub(super) struct Deliveries {
    returned: u64,
    ok: u64,
    failed_delivery: u64,
    completed_generation: u64,
    with_first_token: u64,
    wall_ms: u64,
    ttft_ms: u64,
    queue_ms: u64,
    prep_ms: u64,
    prefill_ms: u64,
    decode_ms: u64,
    known_credit: u64,
    prompt_with_credit: u64,
    credited_tokens: u64,
}

impl Deliveries {
    pub(super) fn record(&mut self, turn: &TurnDelivery, elapsed: Duration) {
        self.returned += 1;
        self.ok += u64::from(turn.status_code == 200);
        self.failed_delivery += u64::from(turn.status_code == 499);
        self.wall_ms += elapsed.as_millis() as u64;
        if let Some(first) = turn.first_token {
            self.with_first_token += 1;
            self.ttft_ms += first.duration_since(turn.start).as_millis() as u64;
        }
        if turn.generation_finish_reason.is_some() {
            self.completed_generation += 1;
            self.queue_ms += turn.phase_ms.0;
            self.prep_ms += turn.prep_ms;
            self.prefill_ms += turn.phase_ms.1;
            self.decode_ms += turn.phase_ms.2;
        }
        if let Some(credit) = turn.cached_tokens {
            self.known_credit += 1;
            self.credited_tokens += credit as u64;
            self.prompt_with_credit += turn.prompt_tokens as u64;
        }
    }

    fn json(&self) -> Value {
        json!({
            "returned": self.returned, "ok": self.ok, "failed_delivery": self.failed_delivery,
            "completed_generation": self.completed_generation, "with_first_token": self.with_first_token,
            "wall_ms": self.wall_ms, "ttft_ms": self.ttft_ms, "queue_ms": self.queue_ms,
            "prep_ms": self.prep_ms, "prefill_ms": self.prefill_ms, "decode_ms": self.decode_ms,
            "known_credit": self.known_credit, "prompt_with_credit": self.prompt_with_credit,
            "credited_tokens": self.credited_tokens
        })
    }
}

pub(super) fn emit(cx: &Ctx, event: &str) {
    let (requests, lane_us) = {
        let mut m = cx.metrics.lock().unwrap_or_else(|e| e.into_inner());
        (m.deliveries.json(), m.lane_time_us(Instant::now()))
    };
    let (_, share) = cx.health.share();
    let contended = json!({
        "prefill_us": share.prefill_wall_us, "decode_us": share.decode_wall_us,
        "forced_prefill_us": share.forced_prefill_wall_us, "forced_decode_us": share.forced_decode_wall_us,
        "forced_prefill_steps": share.forced_prefill_steps, "forced_decode_steps": share.forced_decode_steps
    });
    let spill = cx.spill_telemetry.as_ref().map(|s| json!({
        "writes": s.writes_committed.load(Relaxed), "reads": s.reads_hit.load(Relaxed),
        "written_bytes": s.bytes_written.load(Relaxed), "restore_us": s.restore_us_total.load(Relaxed),
        "spilled_starts": s.starts_spilled.load(Relaxed), "restored_starts": s.starts_restored.load(Relaxed)
    }));
    let stitch = cx.stitch_telemetry.as_ref().map(|s| json!({
        "hits": s.stitch_hits.load(Relaxed), "tokens": s.stitched_tokens_total.load(Relaxed)
    }));
    let checkpoints = *cx.health.checkpoints.lock().unwrap_or_else(|e| e.into_inner());
    let row = json!({
        "v": 1, "event": event, "time_ms": crate::record::now_ms(),
        "uptime_us": cx.health.origin.elapsed().as_micros() as u64,
        "work": cx.scheduler_work(), "requests": requests, "occupied_lane_us": lane_us,
        "checkpoints": {
            "saved": checkpoints.saved, "evicted": checkpoints.evicted, "matched": checkpoints.matched,
            "credited_tokens": checkpoints.credited_tokens, "live": checkpoints.live,
            "host_bytes": checkpoints.host_bytes,
        }, "contended": contended, "spill": spill, "stitch": stitch,
        "admit_deferrals": cx.deferrals.admit_pool_deferrals.load(Relaxed),
        "step_deferrals": cx.deferrals.step_pool_deferrals.load(Relaxed)
    });
    eprintln!("[serve] work_snapshot {row}");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn delivery_totals_keep_independent_request_denominators() {
        let start = Instant::now();
        let mut turn = TurnDelivery {
            start, first_token: Some(start + Duration::from_millis(8)), prompt_tokens: 128,
            completion_tokens: 5, cached_tokens: Some(0), replay_metrics: false,
            phase_ms: (1, 7, 3), prep_ms: 2, generation_finish_reason: Some("stop"),
            finish_reason: "stop", status_code: 200,
        };
        let mut totals = Deliveries::default();
        totals.record(&turn, Duration::from_millis(14));
        turn.status(499, "cancelled");
        turn.cached_tokens = None;
        turn.first_token = None;
        turn.generation_finish_reason = None;
        totals.record(&turn, Duration::from_millis(40));
        let row = totals.json();
        assert_eq!(row, json!({
            "returned": 2, "ok": 1, "failed_delivery": 1, "completed_generation": 1,
            "with_first_token": 1, "wall_ms": 54, "ttft_ms": 8, "queue_ms": 1,
            "prep_ms": 2, "prefill_ms": 7, "decode_ms": 3, "known_credit": 1,
            "prompt_with_credit": 128, "credited_tokens": 0,
        }));
    }

    #[test]
    fn lifetime_lane_occupancy_survives_interval_summary() {
        let start = Instant::now();
        let mut metrics = crate::serve::timing::Counters::new(start);
        let at = |ms| start + Duration::from_millis(ms);
        metrics.admit(at(0), at(0));
        metrics.admit(at(10), at(0));
        metrics.summarize(at(20), 0);
        metrics.release(at(25));
        assert_eq!(metrics.lane_time_us(at(30)), 45_000);
    }
}
