import hashlib
import tempfile
import unittest
from pathlib import Path

from results import (comparisons, health_metrics, hourly_rates, idle_interval, measurement_for,
                     publish_metrics, replay_row, run_measured_legs, soak_passes, stage_inputs,
                     sweep_result)


class ResultsTest(unittest.TestCase):
    def test_one_rung(self):
        header = "lanes total_tok_s ttft_p50_ms ttft_p95_ms errors retries_429 peak_memory_bytes cards_completed cards_per_hour"
        tsv = header.replace(" ", "\t") + "\n2\t3\t4\t5\t0\t1\tn/a\t2\t30\n"
        self.assertEqual(replay_row(tsv, 2)["peak_memory_bytes"], "n/a")
        for bad in (tsv.replace("30", "nan"), tsv + tsv, tsv.replace("lanes", "concurrency")):
            with self.assertRaises(ValueError):
                replay_row(bad, 2)
        with self.assertRaises(ValueError):
            replay_row(tsv, 4)

    def test_health_units_and_missing_counters(self):
        metrics = health_metrics({"spill_restore_us_total": 2500, "prefill_share": {"wall_us": {"decode": 10}}})
        self.assertEqual(metrics["restore_total_ms"], 2.5)
        self.assertEqual(metrics["admit_deferrals"], 0)
        self.assertEqual(metrics["prefill_share.wall_us.decode"], 10)
        self.assertEqual(metrics["evictions"], "n/a")
        self.assertEqual(health_metrics({"ok": True})["admit_deferrals"], "n/a")

    def test_drift_per_block(self):
        rows = [dict(build=b, repeat=1, rate=r) for b, r in zip("ABBA", [10, 12, 18, 12])]
        result, = comparisons(rows)
        self.assertEqual(result["candidate_minus_base"], 4)
        self.assertEqual(result["base_end_minus_start"], 2)
        rows[1]["rate"] = "n/a"
        self.assertEqual(comparisons(rows)[0]["candidate_minus_base"], "n/a")
        self.assertEqual(comparisons(rows)[0]["base_end_minus_start"], 2)
        with self.assertRaises(ValueError):
            comparisons(rows[:-1])

    def test_first_plateau(self):
        def rows(*pairs):
            return [dict(lanes=w, replay_completions_per_h=r) for w, r in pairs]

        # A dip inside the margin is noise, not a plateau.
        noisy = rows((8, 20), (16, 30), (32, 29))
        self.assertIn("Highest tested width: 32", sweep_result(noisy))
        dipped = rows((8, 20), (16, 30), (32, 20))
        self.assertIn("Use 16", sweep_result(dipped))
        self.assertIn("Highest tested width: 16", sweep_result(noisy[:2]))
        flat = rows((8, 20), (16, 30), (32, 30))
        self.assertIn("First plateau at 32", sweep_result(flat))
        self.assertIn("Use 16", sweep_result(flat))
        small_gain = rows((8, 20), (16, 30), (32, 31))
        self.assertIn("Use 16", sweep_result(small_gain))
        meaningful = rows((8, 20), (16, 30), (32, 32))
        self.assertIn("Highest tested width: 32", sweep_result(meaningful))
        exact_margin = rows((8, 20), (16, 100), (32, 105))
        self.assertIn("Highest tested width: 32", sweep_result(exact_margin))

    def test_hourly_completion_boundaries_and_partial_drain(self):
        events = ["start\t0", "card\t3599999999999", "card\t3600000000000", "end\t5400000000000"]
        report = hourly_rates(events, 9999)
        self.assertEqual([h["replay_completions_per_h"] for h in report], [1, 2])
        self.assertEqual(hourly_rates(events[:-1], 7200)[1]["replay_completions"], 1)
        self.assertEqual(hourly_rates(["start\t0"], 4000)[1]["replay_completions_per_h"], 0)

    def test_sampled_idle_coverage(self):
        self.assertEqual(idle_interval(64, 64, 32, 10), 160)
        self.assertIsNone(idle_interval(64, None, 32, 5))
        with self.assertRaises(ValueError):
            idle_interval(64, 65, 50, 1)


class MeasurementTest(unittest.TestCase):
    def test_one_window_and_the_full_fixture(self):
        self.assertEqual(measurement_for({"busy_window_s": 120}),
                         {"duration_s": 120, "card_set": "fixture"})
        with self.assertRaises(ValueError):
            measurement_for({"busy_window_s": 120, "serve": []})
        with self.assertRaises(ValueError):
            measurement_for({"busy_window_s": 120, "cards_per_lane": 2})
        with self.assertRaises(ValueError):
            measurement_for({"busy_window_s": 0})

    def test_publish_renames_replay_counts(self):
        row = publish_metrics({"cards_completed": "4", "cards_per_hour": "8", "lanes": "2"})
        self.assertEqual(row["replay_completions"], "4")
        self.assertEqual(row["replay_completions_per_h"], "8")
        self.assertNotIn("cards_completed", row)
        self.assertNotIn("cards_per_hour", row)

    def test_soak_passes(self):
        self.assertEqual(soak_passes(10, 4), 2.5)
        with self.assertRaises(ValueError):
            soak_passes(1, 0)

    def test_stage_inputs_hashes_a_copy(self):
        root = Path(tempfile.mkdtemp())
        source = root / "model.bin"
        source.write_bytes(b"abc")
        staged = stage_inputs(root / "inputs", {"model": source})
        copy = root / "inputs" / staged["model"]["file"]
        self.assertEqual(copy.read_bytes(), b"abc")
        self.assertEqual(staged["model"]["sha256"], hashlib.sha256(b"abc").hexdigest())
        self.assertEqual(staged["model"]["file"], "model-model.bin")

    def test_failed_leg_is_kept_and_guard_runs_each_attempt(self):
        calls = {"guard": 0}

        def guard():
            calls["guard"] += 1

        def start_leg(item):
            if item == "bad":
                raise RuntimeError("replay failed")
            return {"lanes": item}, True

        rows, error = run_measured_legs(["ok", "bad", "later"], start_leg, guard)
        self.assertEqual(calls["guard"], 2)
        self.assertEqual([row.get("lanes") for row in rows], ["ok", None])
        self.assertEqual(rows[1]["error"], "replay failed")
        self.assertEqual(error, "replay failed")

    def test_guard_failure_keeps_the_row(self):
        def guard():
            raise RuntimeError("load is high")

        def start_leg(item):
            raise AssertionError("leg must not start")

        rows, error = run_measured_legs([{"leg": 1, "repeat": 1, "build": "A"}], start_leg, guard)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["error"], "load is high")
        self.assertEqual(rows[0]["leg"], 1)
        self.assertEqual(rows[0]["build"], "A")
        self.assertIn("load is high", error)

    def test_invalid_leg_stops_without_dropping_the_row(self):
        rows, error = run_measured_legs(["only"], lambda item: ({"lanes": item}, False), lambda: None)
        self.assertEqual(rows, [{"lanes": "only"}])
        self.assertIn("legs.tsv", error)
