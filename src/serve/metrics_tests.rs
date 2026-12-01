// Operator metrics: snapshot lines (`INK_METRICS_SNAPSHOT_SECS`) and `GET /metrics` (`INK_OPERATOR_KEY_ENV`).
// Every clock here is passed in: no sleeps, sockets or network.

/// A sink that records what it was offered and can be set full, standing in for the metrics recorder.
#[derive(Default)]
struct FakeSink {
    lines: Mutex<Vec<Value>>,
    full: AtomicBool,
    dropped: AtomicU64,
    write_errors: AtomicU64,
}

impl live::MetricsSink for FakeSink {
    fn offer(&self, _unix_ms: u64, line: &Value) -> bool {
        if self.full.load(Ordering::Relaxed) {
            self.dropped.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        self.lines.lock().unwrap().push(line.clone());
        true
    }

    fn dropped_total(&self) -> u64 {
        self.dropped.load(Ordering::Relaxed)
    }

    fn write_errors_total(&self) -> u64 {
        self.write_errors.load(Ordering::Relaxed)
    }
}

/// The field names of a snapshot line with no spill and no DSpark (Stella's scoreboard reads these).
const SNAPSHOT_FIELDS: &[&str] = &[
    "schema_version",
    "epoch",
    "sample_kind",
    "sample_seq",
    "mono_ms",
    "unix_ms",
    "interval_ms",
    "missed_samples_total",
    "dropped_lines_total",
    "write_errors_total",
    "lanes_configured",
    "lanes_admitted",
    "lanes_active",
    "lanes_restoring",
    "lanes_prefilling",
    "lanes_decoding",
    "queue_waiting",
    "queue_scheduler",
    "request_seq_last",
    "lane_seqs",
    "prompt_rows_prefill_step_total",
    "prompt_rows_decode_step_total",
    "output_tokens_enqueued_total",
    "output_tokens_failed_total",
    "lane_occupied_us_total",
    "prefill_calls_total",
    "prefill_host_wall_us_total",
    "prefill_failed_calls_total",
    "prefill_failed_host_wall_us_total",
    "decode_calls_total",
    "decode_host_wall_us_total",
    "decode_failed_calls_total",
    "decode_failed_host_wall_us_total",
    "verify_calls_total",
    "verify_host_wall_us_total",
    "verify_failed_calls_total",
    "verify_failed_host_wall_us_total",
    "decode_rows_total",
    "verify_target_positions_total",
    "contended_prefill_host_wall_us_total",
    "contended_decode_host_wall_us_total",
    "forced_prefill_steps_total",
    "forced_prefill_host_wall_us_total",
    "forced_decode_steps_total",
    "forced_decode_host_wall_us_total",
    "admit_deferrals_total",
    "step_deferrals_total",
    "process_footprint_bytes",
    "retained_host_bytes",
    "retained_starts",
    "kv_window_slots_used",
    "kv_window_slots_capacity",
    "kv_full_slots_used",
    "kv_full_slots_capacity",
    "reuse_start_matches_total",
    "reuse_cached_tokens_total",
    "reuse_singleflight_rebinds_total",
    "reuse_singleflight_saved_tokens_total",
    "reuse_approx_starts_saved_total",
    "reuse_approx_start_matches_total",
    "reuse_approx_cached_tokens_total",
    "reuse_stitch_hits_total",
    "reuse_stitched_tokens_total",
    "reuse_ikv_quarantined_total",
    "reuse_starts_saved_total",
    "reuse_starts_evicted_total",
    "spill_restores_total",
    "spill_starts_spilled_total",
    "os_page_size_bytes",
    "os_swapins_pages_total",
    "os_swapouts_pages_total",
    "os_swap_used_bytes",
    "os_memory_pressure_level",
    "os_on_ac_power",
    "os_battery_percent",
    "os_power_source_changes_total",
];

fn fixed_os() -> live::OsMemory {
    live::OsMemory {
        page_size_bytes: Some(16_384),
        swapins_total: Some(10),
        swapouts_total: Some(20),
        swap_used_bytes: Some(0),
        memory_pressure_level: Some(1),
        power: Some(live::Power { on_ac: true, battery_percent: None }),
    }
}

fn metrics_ctx() -> (Ctx, Arc<FakeServeClock>, Instant) {
    let clock = FakeServeClock::auto_advancing();
    let (mut cx, _rx) = admission_test_ctx_with_clock(2, 2, QUEUE_WAIT_TIMEOUT, 4, clock.clone());
    let t0 = clock.now();
    cx.health = Arc::new(SchedulerHealth::new(t0));
    cx.metrics = Arc::new(Mutex::new(Counters::new(t0)));
    cx.live.enable();
    cx.live.epoch.store(1_795_000_000_000, Ordering::Relaxed);
    (cx, clock, t0)
}

#[test]
fn snapshot_line_carries_every_field_as_numbers_and_cumulative_totals() {
    let (cx, _clock, t0) = metrics_ctx();
    let sink = FakeSink::default();
    let mut cadence = live::Cadence::new(Duration::from_secs(10));
    let start = snapshot_line(&cx, &mut cadence, live::SampleKind::Start, t0, 1_795_000_000_000, fixed_os(), &sink);
    let obj = start.as_object().unwrap();
    let mut names: Vec<&str> = obj.keys().map(String::as_str).collect();
    let mut want = SNAPSHOT_FIELDS.to_vec();
    if !obj.contains_key("process_footprint_bytes") {
        want.retain(|&f| f != "process_footprint_bytes");
    }
    names.sort_unstable();
    want.sort_unstable();
    assert_eq!(names, want);
    for (k, v) in obj {
        let numeric = v.is_u64()
            || v.as_array().is_some_and(|a| a.iter().all(Value::is_u64))
            || (k == "os_battery_percent" && v.is_null());
        assert!(numeric, "{k} must be a number: {v}");
    }
    assert_eq!(obj["schema_version"], live::METRICS_SCHEMA_VERSION);
    assert_eq!(obj["epoch"], 1_795_000_000_000u64);
    assert_eq!(obj["sample_kind"], 0);
    assert_eq!(obj["sample_seq"], 0);
    assert_eq!(obj["mono_ms"], 0);
    assert_eq!(obj["interval_ms"], 0);
    assert_eq!(obj["prompt_rows_prefill_step_total"], 0);
    assert!(!obj.contains_key("end_censored"), "only the last line says how the epoch ended");

    // Ten seconds of work: two lanes busy for 4 s, one prefill step and a failed decode step.
    {
        let mut m = cx.metrics.lock().unwrap();
        let _ = m.admit(t0 + Duration::from_secs(2), t0);
        let _ = m.admit(t0 + Duration::from_secs(2), t0);
        m.add_input(128, RowPhase::PrefillStep);
        m.add_input(2, RowPhase::DecodeStep);
        m.add_output(9, 1);
        m.release(t0 + Duration::from_secs(6));
        m.release(t0 + Duration::from_secs(6));
    }
    cx.live.step(StepPhase::Prefill, Duration::from_micros(1_500), false);
    cx.live.step(StepPhase::Decode, Duration::from_micros(400), true);
    cx.live.publish_lanes([LaneView::Decoding(41), LaneView::Empty].into_iter());
    cx.seq.store(41, Ordering::Relaxed);
    let t1 = t0 + Duration::from_secs(10);
    let p1 = snapshot_line(&cx, &mut cadence, live::SampleKind::Periodic, t1, 1_795_000_010_000, fixed_os(), &sink);
    assert_eq!(p1["sample_kind"], 1);
    assert_eq!(p1["sample_seq"], 1);
    assert_eq!(p1["mono_ms"], 10_000);
    assert_eq!(p1["interval_ms"], 10_000);
    assert_eq!(p1["missed_samples_total"], 0);
    assert_eq!(p1["prompt_rows_prefill_step_total"], 128);
    assert_eq!(p1["prompt_rows_decode_step_total"], 2);
    assert_eq!(p1["output_tokens_enqueued_total"], 9);
    assert_eq!(p1["output_tokens_failed_total"], 1);
    assert_eq!(p1["lane_occupied_us_total"], 8_000_000, "two lanes for 4 s");
    assert_eq!(p1["prefill_calls_total"], 1);
    assert_eq!(p1["prefill_host_wall_us_total"], 1_500);
    assert_eq!(p1["decode_calls_total"], 0);
    assert_eq!(p1["decode_failed_calls_total"], 1);
    assert_eq!(p1["decode_failed_host_wall_us_total"], 400);
    assert_eq!(p1["lanes_decoding"], 1);
    assert_eq!(p1["lane_seqs"], json!([41, 0]));
    assert_eq!(p1["request_seq_last"], 41);
    assert_eq!(p1["os_swapouts_pages_total"], 20);
    assert_eq!((p1["os_on_ac_power"].as_u64(), p1["os_power_source_changes_total"].as_u64()), (Some(1), Some(0)));

    // The periodic summary log resets its own counts; the snapshot totals never go back.
    let _ = cx.metrics.lock().unwrap().summarize(t1, 0);
    cx.metrics.lock().unwrap().add_input(64, RowPhase::PrefillStep);
    let t2 = t0 + Duration::from_secs(20);
    let p2 = snapshot_line(&cx, &mut cadence, live::SampleKind::Periodic, t2, 1_795_000_020_000, fixed_os(), &sink);
    assert_eq!(p2["prompt_rows_prefill_step_total"], 192);
    assert_eq!(p2["lane_occupied_us_total"], 8_000_000);
}

#[test]
fn snapshots_count_a_missing_sample_a_full_recorder_and_restart_in_a_new_epoch() {
    let (cx, clock, t0) = metrics_ctx();
    let cx = Arc::new(cx);
    let sink = Arc::new(FakeSink::default());
    let snapshots = Snapshots::new(&cx, sink.clone(), Duration::from_secs(10));
    assert!(snapshots.take(live::SampleKind::Start, t0, 1, fixed_os()));
    assert!(snapshots.take(live::SampleKind::Periodic, t0 + Duration::from_secs(10), 2, fixed_os()));
    // The recorder is full for the 20 s sample: it is dropped, never waited on.
    sink.full.store(true, Ordering::Relaxed);
    assert!(snapshots.take(live::SampleKind::Periodic, t0 + Duration::from_secs(20), 3, fixed_os()));
    sink.full.store(false, Ordering::Relaxed);
    // The thread wakes at 51 s: the 30 s and 40 s samples were never taken.
    sink.write_errors.store(1, Ordering::Relaxed);
    assert!(snapshots.take(live::SampleKind::Periodic, t0 + Duration::from_secs(51), 4, fixed_os()));
    assert!(snapshots.take(live::SampleKind::Shutdown, t0 + Duration::from_secs(52), 5, fixed_os()));
    assert!(!snapshots.take(live::SampleKind::Periodic, t0 + Duration::from_secs(60), 6, fixed_os()), "nothing after the last line");
    let lines = sink.lines.lock().unwrap().clone();
    let col = |k: &str| lines.iter().map(|l| l[k].as_u64().unwrap()).collect::<Vec<_>>();
    assert_eq!(col("sample_kind"), [0, 1, 1, 2]);
    assert_eq!(col("sample_seq"), [0, 1, 3, 4], "the dropped line leaves a gap in sample_seq");
    assert_eq!(col("missed_samples_total"), [0, 0, 2, 2]);
    assert_eq!(col("dropped_lines_total"), [0, 0, 1, 1]);
    assert_eq!(col("write_errors_total"), [0, 0, 1, 1]);
    assert_eq!(col("interval_ms"), [0, 10_000, 31_000, 1_000]);

    // A restart is a new process: a new epoch whose sequence and schedule start again.
    let (cx2, _clock2, t0b) = metrics_ctx();
    cx2.live.epoch.store(1_795_000_100_000, Ordering::Relaxed);
    let cx2 = Arc::new(cx2);
    let sink2 = Arc::new(FakeSink::default());
    let again = Snapshots::new(&cx2, sink2.clone(), Duration::from_secs(10));
    assert!(again.take(live::SampleKind::Start, t0b, 7, fixed_os()));
    let first = sink2.lines.lock().unwrap()[0].clone();
    assert_eq!((first["sample_seq"].as_u64(), first["sample_kind"].as_u64()), (Some(0), Some(0)));
    assert_ne!(first["epoch"], lines[0]["epoch"]);
    drop(clock);
}

#[test]
fn metrics_route_opens_only_to_the_operator_key() {
    let clock = FakeServeClock::auto_advancing();
    let (mut cx, _jrx) = admission_test_ctx_with_clock(2, 2, QUEUE_WAIT_TIMEOUT, 4, clock.clone());
    cx.key = Some("api-key".into());
    cx.live.enable();
    let cfg = test_conn_config(clock.clone());
    let get = |cx: &Ctx, path: &str, auth: &str| {
        let head = format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1:8090\r\n{auth}\r\n");
        let (io, st) = ScriptedConnIo::new(head, Vec::new(), clock.clone());
        serve_one_connection(cx, io, &cfg);
        let raw = String::from_utf8(st.lock().unwrap().written.clone()).unwrap();
        let status = raw.get(9..12).unwrap_or_default().to_string();
        (status, raw.split_once("\r\n\r\n").map(|(_, b)| b.to_string()).unwrap_or_default())
    };
    // Without INK_OPERATOR_KEY_ENV there is no /metrics: the API key gets the same 404 as any unknown route.
    let health_before = get(&cx, "/health", "");
    assert_eq!(get(&cx, "/metrics", "Authorization: Bearer api-key\r\n").0, "404");
    assert_eq!(get(&cx, "/metrics", "").0, "401");

    cx.operator_key = Some("operator-key".into());
    for auth in [
        "",
        "Authorization: Bearer api-key\r\n",
        "x-api-key: api-key\r\n",
        "Authorization: Bearer wrong\r\n",
        "Authorization: Basic operator-key\r\n",
    ] {
        let (status, body) = get(&cx, "/metrics", auth);
        assert_eq!(status, "401", "{auth:?}: {body}");
        assert!(!body.contains("lanes_admitted"), "{auth:?} leaked metrics: {body}");
    }
    for auth in ["Authorization: Bearer operator-key\r\n", "x-api-key: operator-key\r\n"] {
        let (status, body) = get(&cx, "/metrics", auth);
        assert_eq!(status, "200", "{auth:?}: {body}");
        let v: Value = serde_json::from_str(&body).unwrap();
        for k in ["schema_version", "epoch", "mono_ms", "lanes_admitted", "prompt_rows_prefill_step_total", "reuse_stitch_hits_total"] {
            assert!(v[k].is_u64(), "{k} missing from /metrics: {body}");
        }
    }
    // The operator key opens nothing else, and /health is unchanged by the flag.
    assert_eq!(get(&cx, "/v1/models", "Authorization: Bearer operator-key\r\n").0, "401");
    let health_after = get(&cx, "/health", "");
    assert_eq!(health_after.0, health_before.0);
    let keys = |b: &str| serde_json::from_str::<Value>(b).unwrap().as_object().unwrap().keys().cloned().collect::<Vec<_>>();
    assert_eq!(keys(&health_after.1), keys(&health_before.1));
    assert!(!health_after.1.contains("reuse_") && !health_after.1.contains("lane_seqs"));

    // An unkeyed loopback server: /metrics still needs the operator key.
    cx.key = None;
    assert_eq!(get(&cx, "/metrics", "").0, "401");
    assert_eq!(get(&cx, "/metrics", "Authorization: Bearer operator-key\r\n").0, "200");
    cx.operator_key = None;
    assert_eq!(get(&cx, "/metrics", "").0, "404");
}


#[test]
fn a_closed_client_counts_its_token_failed_not_enqueued() {
    let (tx, rx) = job_events();
    let (mut sent, mut failed) = (0, 0);
    assert!(!emit_token(&tx, 7, &mut sent, &mut failed), "the first token reaches a live request");
    drop(rx);
    assert!(emit_token(&tx, 8, &mut sent, &mut failed), "the client is gone");
    assert_eq!((sent, failed), (1, 1));
}

#[test]
fn a_last_line_with_requests_in_flight_is_marked_censored() {
    let (cx, _clock, t0) = metrics_ctx();
    let sink = FakeSink::default();
    let mut cadence = live::Cadence::new(Duration::from_secs(10));
    let _ = snapshot_line(&cx, &mut cadence, live::SampleKind::Start, t0, 1, fixed_os(), &sink);
    let drained = snapshot_line(&cx, &mut cadence, live::SampleKind::Shutdown, t0, 2, fixed_os(), &sink);
    assert_eq!((drained["end_censored"].as_u64(), drained["inflight_at_end"].as_u64()), (Some(0), Some(0)));
    cx.active_lanes.store(2, Ordering::Relaxed);
    let mut cadence = live::Cadence::new(Duration::from_secs(10));
    let cut = snapshot_line(&cx, &mut cadence, live::SampleKind::Shutdown, t0, 3, fixed_os(), &sink);
    assert_eq!((cut["end_censored"].as_u64(), cut["inflight_at_end"].as_u64()), (Some(1), Some(2)));
}
