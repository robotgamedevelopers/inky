import json
import math
from pathlib import Path
import random
import subprocess
import sys
import struct
import tempfile
import unittest

import token_screen as screen


class QualityScreenTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def dump(self, name, rows, ids=(1, 0, 2, 1)):
        stem = self.root / name
        Path(f"{stem}.tokens").write_text("".join(f"{i}\n" for i in ids))
        Path(f"{stem}.logits").write_bytes(b"".join(struct.pack("<3f", *row) for row in rows))
        return stem

    def test_teacher_forced_distribution_and_special_ids(self):
        a = self.dump("a", [(4, 4, -1), (0, 0, 0)])
        b = self.dump("b", [(8, 8, 3), (0, 0, math.log(2))])
        report = screen.compare(a, b, 3)
        self.assertEqual(report["compared"], 2)
        self.assertEqual(report["first_prefix_length"], 3)
        self.assertEqual(report["argmax_misses"], 1)
        # IDs 0 and 2 can both decode to the same empty string.
        self.assertEqual(report["first_mismatch"], dict(prefix_length=4, reference_id=0, candidate_id=2))
        kl = (2 * math.log(4 / 3) + math.log(2 / 3)) / 3
        self.assertAlmostEqual(report["mean_forward_kl"], kl / 2)
        self.assertAlmostEqual(report["max_forward_kl"], kl)

    def test_cli_parity_gate_and_invalid_inputs_have_distinct_statuses(self):
        a = self.dump("a", [(1, 0, 0)])
        b = self.dump("b", [(0, 1, 0)])
        cmd = [sys.executable, screen.__file__, "compare", str(a), str(b), "--vocab", "3"]
        observed = subprocess.run(cmd, capture_output=True)
        self.assertEqual(observed.returncode, 0)
        self.assertEqual(json.loads(observed.stdout)["argmax_misses"], 1)
        self.assertEqual(subprocess.run(cmd + ["--require-argmax-parity"], capture_output=True).returncode, 1)
        Path(f"{a}.logits").unlink()
        self.assertEqual(subprocess.run(cmd, capture_output=True).returncode, 2)

    def test_rejects_incomparable_or_malformed_dumps(self):
        a = self.dump("a", [(0, 0, 0)])
        with self.assertRaisesRegex(ValueError, "distinct"):
            screen.compare(a, a, 3)
        for b in [self.dump("empty", []), self.dump("long", [(0, 1, 2)] * 2),
                  self.dump("prefix", [(0, 1, 2)], ids=[0, 1, 2, 1]),
                  self.dump("bad-id", [(0, 1, 2)], ids=[3]), self.dump("bad-float", [(0, -math.inf, 0)])]:
            with self.subTest(b=b), self.assertRaises(ValueError):
                screen.compare(a, b, 3)
        b = self.dump("truncated", [(1, 2, 3)])
        Path(f"{b}.logits").write_bytes(bytes(7))
        with self.assertRaises(ValueError):
            screen.compare(a, b, 3)

    def test_exact_and_approximate_repeats_on_ids(self):
        ids = list(range(64)) * 4
        exact, near = screen.repeats(ids, 500)
        self.assertEqual((exact["start"], exact["end"], exact["period"]), (500, 756, 64))
        self.assertEqual(exact, near)
        ids[-51] = 1000
        exact, near = screen.repeats(ids)
        self.assertIsNone(exact)
        self.assertEqual(near["mismatched_pairs"], 1)
        self.assertIsNone(screen.repeats(ids[:-1])[1])
        self.assertEqual(screen.repeats(list(range(500))), (None, None))

    def test_sliding_window_matches_direct_search(self):
        rng = random.Random(13)
        ids = [rng.randrange(3) for _ in range(330)] + list(range(65)) * 4
        exact, near = screen.repeats(ids)
        expected = {}
        for end in range(256, len(ids) + 1):
            for period in range(1, end // 4 + 1):
                start = end - max(256, 4 * period)
                total = end - start - period
                wrong = sum(ids[i] != ids[i - period] for i in range(start + period, end))
                if wrong * 10 <= total:
                    expected.setdefault("near", (start, end, period))
                if wrong == 0:
                    expected.setdefault("exact", (start, end, period))
        for tag, witness in [("near", near), ("exact", exact)]:
            self.assertEqual((witness["start"], witness["end"], witness["period"]), expected[tag])

    def test_native_records_mask_spans_and_exclude_incomplete_evidence(self):
        path = self.root / "records.jsonl"

        def record(ids, spans):
            return {"schema_version": 2, "request": {"content": "private input"},
                    "output": {"token_ids": ids, "server_inserted": spans}}
        path.write_text("\n".join(map(json.dumps, [{"schema_version": 1}, record([1] * 300, None),
            record([1] * 300, [{"start": 150, "len": 1}]), record([1] * 300, [])])))
        report = screen.generation_report(path)
        self.assertEqual((report["scored"], report["unscorable"]), (2, 2))
        self.assertEqual(report["eligible"], 1)
        self.assertIsNone(report["turns"][0]["near_or_exact"])
        self.assertEqual(report["turns"][1]["exact"]["period"], 1)
        self.assertNotIn("private input", json.dumps(report))
        for r in [record([True], []), record([1] * 5, [{"start": 4, "len": 2}]),
                  record([1] * 300, [{"start": 150, "len": 0}]), {"schema_version": 1}]:
            path.write_text(json.dumps(r))
            with self.assertRaises(ValueError):
                screen.generation_report(path)


if __name__ == "__main__":
    unittest.main()
