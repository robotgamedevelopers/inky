import copy
import json
from pathlib import Path
import subprocess
import sys
import unittest

from serve_work_report import PREFIX, summarize, timestamp_ms


def snapshot(epoch="sensitive-process-id", uptime=100):
    # Match the Rust emitter's JSON independently of the Python parser's field lists.
    return {
        "v": 1, "event": "interval", "time_ms": 123, "uptime_us": uptime,
        "work": {"epoch": epoch, "input_tokens": 0, "output_tokens": 0, "phases": {
            p: {outcome: {"calls": 0, "work_items": 0, "wall_us": 0} for outcome in ("ok", "error")}
            for p in ("prefill", "decode", "verify", "verify_reject")}},
        "requests": dict.fromkeys(("returned", "ok", "failed_delivery", "completed_generation", "with_first_token",
                                   "wall_ms", "ttft_ms", "queue_ms", "prep_ms", "prefill_ms", "decode_ms",
                                   "known_credit", "prompt_with_credit", "credited_tokens"), 0),
        "occupied_lane_us": 0, "admit_deferrals": 0, "step_deferrals": 0,
        "contended": dict.fromkeys(("prefill_us", "decode_us", "forced_prefill_us", "forced_decode_us",
                                    "forced_prefill_steps", "forced_decode_steps"), 0),
        "spill": None, "stitch": None,
    }


def line(row):
    return PREFIX + json.dumps(row).encode() + b"\n"


def reports(*rows):
    return summarize(map(line, rows))["epochs"]


class WorkReportTest(unittest.TestCase):
    def test_command_phase_and_request_denominators(self):
        first = snapshot()
        last = snapshot(uptime=1_000_100)
        last["work"].update(input_tokens=1200, output_tokens=48)
        phases = last["work"]["phases"]
        phases["prefill"]["ok"].update(calls=2, work_items=1200, wall_us=300_000)
        phases["decode"]["ok"].update(calls=5, work_items=40, wall_us=100_000)
        phases["verify"]["ok"].update(calls=1, work_items=12, wall_us=40_000)
        phases["verify_reject"]["error"].update(calls=1, work_items=3, wall_us=10_000)
        last["occupied_lane_us"] = 3_500_000
        last["requests"].update(returned=6, ok=4, failed_delivery=1, completed_generation=4, with_first_token=5,
                                wall_ms=12_000, ttft_ms=1250, queue_ms=80, prep_ms=16, prefill_ms=5600,
                                decode_ms=900, known_credit=2, prompt_with_credit=1600, credited_tokens=400)
        # Contended work, per-request wall totals and spill I/O are not added to command wall.
        last["contended"]["prefill_us"] = 200_000
        epoch, = reports(first, last)
        it = epoch["interval"]
        self.assertEqual((it["accounted_command_us"], it["unaccounted_us"]), (450_000, 550_000))
        self.assertEqual((it["input_tokens_per_second"], it["output_tokens_per_second"], it["mean_occupied_lanes"]),
                         (1200, 48, 3.5))
        self.assertEqual(it["phases"]["decode"]["ok"]["mean_work_items_per_call"], 8)
        self.assertEqual(it["phases"]["verify_reject"]["error"]["work_items_per_command_second"], 300)
        self.assertIsNone(it["phases"]["verify_reject"]["ok"]["mean_work_items_per_call"])
        self.assertEqual(it["mean_returned_request_timing"], {"wall_ms": 2000, "ttft_ms": 250, "queue_ms": 20,
                                                             "prep_ms": 4, "prefill_ms": 1400, "decode_ms": 225})
        self.assertEqual(it["other_returned_statuses"], 1)
        self.assertEqual(it["returned_without_known_credit"], 4)
        self.assertEqual(it["credited_fraction_of_known_prompt_tokens"], .25)

    def test_epoch_boundaries_single_samples_missing_minutes_and_no_interpolation(self):
        a = snapshot("A-sensitive", 10)
        b = snapshot("B-sensitive", 4)
        c = snapshot("A-sensitive", 180_000_010)
        c["work"]["output_tokens"] = 360
        c["event"] = "scheduler_exit"
        x, y = reports(a, b, c)
        self.assertEqual((x["samples"], x["largest_observed_gap_us"]), (2, 180_000_000))
        self.assertEqual(x["interval"]["output_tokens_per_second"], 2)
        self.assertEqual(y["status"], "single_sample")
        self.assertIsNone(y["interval"])
        self.assertNotIn("sensitive", json.dumps([x, y]))

    def test_negative_intermediate_counter_unknown_phase_and_rollback(self):
        a, b, c = snapshot(uptime=100), snapshot(uptime=150), snapshot(uptime=200)
        a["work"]["phases"]["decode"]["ok"]["wall_us"] = 80
        b["work"]["phases"]["decode"]["ok"]["wall_us"] = 40
        c["work"]["phases"]["decode"]["ok"]["wall_us"] = 160
        c["work"]["phases"]["private-unknown-name"] = {}
        del c["requests"]["ttft_ms"]
        epoch, = reports(a, b, c)
        self.assertEqual(epoch["regressed_counters"], ["decode.ok.wall_us"])
        self.assertEqual(epoch["unavailable_counters"], ["requests.ttft_ms"])
        self.assertTrue(epoch["unrecognized_phase_or_outcome"])
        self.assertNotIn("private-unknown-name", json.dumps(epoch))
        it = epoch["interval"]
        self.assertIsNone(it["phases"]["decode"]["ok"]["wall_us"])
        self.assertIsNone(it["accounted_command_us"])
        self.assertIsNone(it["unaccounted_us"])
        self.assertIsNone(it["credited_fraction_of_known_prompt_tokens"])
        self.assertEqual(reports(c, b, a)[0]["status"], "uptime_regression")
        self.assertEqual(reports(a, a)[0]["status"], "zero_elapsed_uptime")

    def test_command_boundary_excess_is_explicit(self):
        a, b = snapshot(uptime=1000), snapshot(uptime=2000)
        b["work"]["phases"]["decode"]["error"].update(calls=1, wall_us=1500, work_items=4)
        it = reports(a, b)[0]["interval"]
        self.assertEqual(it["command_wall_excess_us"], 500)
        self.assertIsNone(it["unaccounted_us"])

    def test_optional_features_and_checkpoint_gauges(self):
        a, b = snapshot(), snapshot(uptime=5000)
        a["checkpoints"] = {"saved": 5, "evicted": 2, "matched": 4, "credited_tokens": 88,
                            "live": 3, "host_bytes": 2048}
        b["checkpoints"] = {"saved": 7, "evicted": 5, "matched": 6, "credited_tokens": 100,
                            "live": 2, "host_bytes": 1200}
        a["stitch"] = {"hits": 4, "tokens": 40}
        b["stitch"] = {"hits": 6, "tokens": 88}
        epoch, = reports(a, b)
        it = epoch["interval"]
        self.assertEqual(it["spill"], {"status": "disabled"})
        self.assertEqual(it["stitch"], {"status": "enabled", "deltas": {"hits": 2, "tokens": 48}})
        cp = it["checkpoints"]
        self.assertEqual(cp["deltas"], {"saved": 2, "evicted": 3, "matched": 2, "credited_tokens": 12})
        self.assertEqual(cp["gauge_endpoints"]["host_bytes"], {"first": 2048, "last": 1200})
        self.assertEqual(reports(a)[0]["checkpoint_gauges_at_sample"], {"live": 3, "host_bytes": 2048})
        self.assertFalse(epoch["regressed_counters"])
        del a["checkpoints"]
        a["stitch"] = None
        it = reports(a, b)[0]["interval"]
        self.assertEqual(it["stitch"], {"status": "availability_changed"})
        self.assertEqual(it["checkpoints"]["gauge_endpoints"]["live"], {"first": None, "last": 2})
        self.assertNotIn("deltas", it["checkpoints"])
        self.assertEqual(reports(a,a | {"uptime_us": 800})[0]["interval"]["checkpoints"]["status"], "unavailable")

    def test_cancelled_prefill_counters_are_optional_and_monotone(self):
        a, b = snapshot(), snapshot(uptime=5000)
        self.assertEqual(reports(a, b)[0]["interval"]["cancelled_prefill"], {"status": "unavailable"})
        a["work"]["cancelled_prefill"] = {"jobs": 4, "tokens": 200,
                                          "before_first_output_jobs": 2, "before_first_output_tokens": 150}
        b["work"]["cancelled_prefill"] = {"jobs": 6, "tokens": 600,
                                          "before_first_output_jobs": 3, "before_first_output_tokens": 321}
        cancel = reports(a, b)[0]["interval"]["cancelled_prefill"]
        self.assertEqual(cancel["deltas"], {"jobs": 2, "tokens": 400,
                                            "before_first_output_jobs": 1, "before_first_output_tokens": 171})
        b["work"]["cancelled_prefill"]["tokens"] = 0
        report, = reports(a, b)
        self.assertEqual(report["regressed_counters"], ["cancelled_prefill.tokens"])
        self.assertIsNone(report["interval"]["cancelled_prefill"]["deltas"]["tokens"])

    def test_select_wall_clock_window_and_report_actual_endpoints(self):
        rows = [dict(snapshot(uptime=i * 500), time_ms=i * 100) for i in range(4)]
        start = timestamp_ms("1970-01-01T00:00:00.100Z")
        end = timestamp_ms("1969-12-31T19:00:00.250-05:00")
        report = summarize(map(line, rows), start, end)
        epoch, = report["epochs"]
        self.assertEqual((epoch["first_time_ms"], epoch["last_time_ms"]), (100, 200))
        self.assertEqual(epoch["interval"]["elapsed_uptime_us"], 500)

    def test_unknown_or_corrupt_rows_do_not_echo_content(self):
        a = snapshot()
        a["event"] = "sensitive-event-string"
        a["caller"] = "sensitive-caller"
        b = copy.deepcopy(a)
        b["v"] = 7
        data = (b"unrelated sensitive prose\n" + PREFIX + b"bad sensitive payload\n" + line(a) + line(b))
        script = Path(__file__).with_name("serve_work_report.py")
        out = subprocess.run([sys.executable, "-B", str(script)], input=data, capture_output=True)
        self.assertNotEqual(out.returncode, 0)
        self.assertFalse(out.stderr)
        self.assertNotIn(b"sensitive", out.stdout)
        result = json.loads(out.stdout)
        self.assertEqual((result["malformed_snapshot_rows"], result["unsupported_version_rows"]), (1, 1))
        self.assertEqual(result["epochs"][0]["first_event"], "unrecognized")


if __name__ == "__main__":
    unittest.main()
