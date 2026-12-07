import json
import unittest

from spec_crossover import analyze


def trace(pid=123):
    events = [
        dict(t="start", v=1, pid=pid),
        dict(t="step", step=3, epoch_us=1500, launch_mono_us=130, begin_mono_us=100, ready=3,
             kind="verify", disp=[[0, 14], [2, 16]], skip=[[1, 12, "share"]]),
        dict(t="step", step=4, epoch_us=2000, launch_mono_us=210, begin_mono_us=200, ready=1,
             kind="decode", disp=[[0, 14]], skip=[]),
        dict(t="end", lines=4, dropped=0),
    ]
    return [json.dumps(dict(e, seq=i)) for i, e in enumerate(events)]


REPLAY = dict(
    pid=123, arm="dspark", utc_window_ms=[1, 2], mean_occupied_lanes=3.5,
    source_to_replay_request=[dict(server_id=14, prompt=4095), dict(server_id=16, prompt=4096)],
    health_deltas=dict(proposed=10, accepted=2, verify_batches=4),
)
PROBE = dict(pid=123, trace_seq_gaps=0, missing_dispatch_steps=[], trace_footer=dict(dropped=0),
             measured_launches=1, launched_steps_without_complete_interior_cb=[],
             rows=[dict(step=3, phase="verify", width=2, gpu_ns=42, host_ns=58)])


class CrossoverTest(unittest.TestCase):
    def test_joint_dispatch_and_cost_keep_global_acceptance_separate(self):
        report = analyze(REPLAY, trace(), PROBE)
        self.assertEqual(report["window_draft_counters"]["accepted_per_proposed"], 0.2)
        self.assertIsNone(report["acceptance_by_depth_or_width"])
        self.assertEqual({r["input_tokens"] for r in report["dispatch"]["per_lane"]}, {"0-4095", "4096-16383"})
        batch, = report["target_buffer_cost"]["per_batch"]
        self.assertEqual((batch["input_tokens"], batch["ready_lanes"], batch["dispatched_lanes"]), ("multiple", 3, 2))
        self.assertEqual(batch["gpu_ns"], 42)
        self.assertEqual(report["dispatch"]["per_batch"][0]["plan_to_launch_us"], 30)
        self.assertEqual(len(report["dispatch"]["per_batch"]), 1)

    def test_absent_ids_remain_unknown_and_zero_denominator_is_undefined(self):
        unmapped = dict(REPLAY, source_to_replay_request=[dict(server_id=None, prompt=1500)],
                        health_deltas=dict(proposed=0, accepted=0))
        report = analyze(unmapped, trace())
        self.assertEqual(report["requests_without_server_id"], 1)
        self.assertIsNone(report["window_draft_counters"]["accepted_per_proposed"])
        self.assertEqual(report["dispatch"]["per_batch"][0]["input_tokens"], "unknown")
        self.assertEqual(analyze(REPLAY, probe=PROBE)["target_buffer_cost"]["per_batch"][0]["input_tokens"], "unknown")

    def test_rejects_cross_process_or_damaged_joins(self):
        with self.assertRaises(ValueError):
            analyze(REPLAY, trace(2))
        with self.assertRaises(ValueError):
            analyze(REPLAY, trace()[:-1])
        with self.assertRaises(ValueError):
            analyze(REPLAY, trace(), dict(PROBE, rows=[dict(PROBE["rows"][0], width=1)]))
        with self.assertRaises(ValueError):
            analyze(REPLAY, trace(), dict(PROBE, rows=PROBE["rows"] * 2))


if __name__ == "__main__":
    unittest.main()
