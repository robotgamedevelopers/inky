import unittest

from results import comparisons, health_metrics, hourly_rates, idle_interval, replay_row, sweep_result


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
        rows = [dict(lanes=w, cards_per_hour=r) for w, r in [(8, 20), (16, 30), (32, 29)]]
        self.assertIn("Use 16", sweep_result(rows))
        self.assertIn("Highest tested width: 16", sweep_result(rows[:2]))

    def test_hourly_completion_boundaries_and_partial_drain(self):
        events = ["start\t0", "card\t3599999999999", "card\t3600000000000", "end\t5400000000000"]
        report = hourly_rates(events, 9999)
        self.assertEqual([h["cards_per_hour"] for h in report], [1, 2])
        self.assertEqual(hourly_rates(events[:-1], 7200)[1]["cards_completed"], 1)
        self.assertEqual(hourly_rates(["start\t0"], 4000)[1]["cards_per_hour"], 0)

    def test_sampled_idle_coverage(self):
        self.assertEqual(idle_interval(64, 64, 32, 10), 160)
        self.assertIsNone(idle_interval(64, None, 32, 5))
        with self.assertRaises(ValueError):
            idle_interval(64, 65, 50, 1)
