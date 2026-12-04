"""Tests for scripts/unit_shard.py: the split of the unit tests over ci.yml's unit-shard jobs drops no test."""
import io
import os
from pathlib import Path
import sys
from contextlib import redirect_stderr, redirect_stdout
import stat
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import unit_shard

LISTING = """blockbook::tests::a: test
engine::tests::b: test
serve::tests::c: test
serve::tests::d: test
bench_e: benchmark
serve::block_cache::tests::slow: test
"""

# A stand-in test binary: lists LISTING, and for a run prints one libtest summary in which every test it was asked
# for passed, except that it "forgets" any test named in $FAKE_DROP, as a binary that silently skipped one would.
FAKE_BINARY = r'''#!/usr/bin/env python3
import os, sys
args = sys.argv[1:]
if args[:1] == ["--list"]:
    sys.stdout.write(open(os.environ["FAKE_LISTING"]).read())
    sys.exit(0)
names = [a for a in args if not a.startswith("--")]
drop = os.environ.get("FAKE_DROP", "")
ran = [n for n in names if n != drop]
fail = os.environ.get("FAKE_FAIL") in ran
print(f"test result: {'FAILED' if fail else 'ok'}. {len(ran) - fail} passed; {int(fail)} failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.01s")
sys.exit(101 if fail else 0)
'''


class UnitShardTests(unittest.TestCase):
    def test_listing_keeps_tests_and_drops_benchmarks(self):
        names = unit_shard.list_tests(LISTING)
        self.assertEqual(len(names), 5)
        self.assertNotIn("bench_e", names)
        with self.assertRaises(ValueError):
            unit_shard.list_tests("a: test\na: test\n")

    def test_every_test_is_in_exactly_one_shard_and_slow_tests_spread(self):
        names = [f"m{i % 7}::tests::t{i}" for i in range(500)]
        weights = {names[0]: 20.0, names[1]: 12.0, names[2]: 10.0, names[3]: 10.0}
        for n in range(1, 7):
            shards = unit_shard.partition(names, n, weights)
            self.assertEqual(len(shards), n)
            flat = [t for s in shards for t in s]
            self.assertEqual(sorted(flat), sorted(names))
            self.assertEqual(len(flat), len(set(flat)))
            self.assertEqual(shards, unit_shard.partition(list(reversed(names)), n, weights), "depends on order")
        four = unit_shard.partition(names, 4, weights)
        self.assertEqual(sorted(next(k for k, s in enumerate(four) if t in s) for t in names[:4]), [0, 1, 2, 3])

    def test_the_real_slow_tests_balance_four_shards(self):
        shards = unit_shard.partition(list(unit_shard.SLOW_TESTS), 4)
        loads = [sum(unit_shard.SLOW_TESTS[t] for t in s) for s in shards]
        self.assertLess(max(loads), 30.0, loads)

    def test_shard_spec(self):
        self.assertEqual(unit_shard.parse_shard("2/4"), (2, 4))
        for bad in ("0/4", "5/4", "1/0", "1", "a/b", "1/4/2", " 1/4"):
            with self.assertRaises(ValueError, msg=bad):
                unit_shard.parse_shard(bad)

    def test_result_must_account_for_every_test(self):
        ok = "running 3 tests\ntest result: ok. 2 passed; 0 failed; 1 ignored; 0 measured; 0 filtered out; finished in 0.1s\n"
        self.assertEqual(unit_shard.check_result(ok, 3), (2, 1))
        with self.assertRaises(ValueError):
            unit_shard.check_result(ok, 4)
        with self.assertRaises(ValueError):
            unit_shard.check_result(ok.replace("ok.", "FAILED.").replace("0 failed", "1 failed"), 4)
        with self.assertRaises(ValueError):
            unit_shard.check_result("no summary\n", 0)
        with self.assertRaises(ValueError):
            unit_shard.check_result(ok + ok, 3)

    def run_fake(self, shard, **env):
        with tempfile.TemporaryDirectory() as d:
            listing = Path(d) / "listing.txt"
            listing.write_text(LISTING)
            binary = Path(d) / "inky-unit"
            binary.write_text(FAKE_BINARY)
            binary.chmod(binary.stat().st_mode | stat.S_IXUSR)
            fake_env = {"FAKE_LISTING": str(listing), "FAKE_DROP": env.get("FAKE_DROP", ""),
                        "FAKE_FAIL": env.get("FAKE_FAIL", "")}
            out, err = io.StringIO(), io.StringIO()
            with patch.dict(os.environ, fake_env), redirect_stdout(out), redirect_stderr(err):
                try:
                    rc = unit_shard.main([shard, str(binary)])
                except ValueError as e:
                    return 1, out.getvalue(), str(e)
            return rc, out.getvalue(), err.getvalue()

    def test_shards_run_against_a_test_binary(self):
        total = 0
        for k in (1, 2):
            rc, out, _ = self.run_fake(f"{k}/2")
            self.assertEqual(rc, 0, out)
            total += int(out.split(f"unit shard {k}/2: ")[1].split(" of ")[0])
        self.assertEqual(total, 5)
        # A shard whose binary skipped one of its tests, or failed one, is red.
        shard_of_c = next(k for k, s in enumerate(unit_shard.partition(unit_shard.list_tests(LISTING), 2), 1)
                          if "serve::tests::c" in s)
        rc, _, err = self.run_fake(f"{shard_of_c}/2", FAKE_DROP="serve::tests::c")
        self.assertEqual(rc, 1)
        self.assertIn("passed + 0 ignored of", err)
        rc, _, err = self.run_fake(f"{shard_of_c}/2", FAKE_FAIL="serve::tests::c")
        self.assertEqual(rc, 1)
        self.assertIn("exited 101", err)


if __name__ == "__main__":
    unittest.main()
