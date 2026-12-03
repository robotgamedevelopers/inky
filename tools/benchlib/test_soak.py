import csv
import io
import os
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path

from soak import STILL_RUNNING, ServerExited, recovering_soak, stop_processes, wall_hourly_rates


class Proc:
    def __init__(self, code=None, pid=42):
        self._code = code
        self.returncode = code
        self.pid = pid

    def poll(self):
        return self._code

    def wait(self, timeout=None):
        if self._code is None:
            raise subprocess.TimeoutExpired("proc", timeout)
        return self._code

    def terminate(self):
        if self._code is None:
            self._code = -15
            self.returncode = -15

    def kill(self):
        self.terminate()

    def die(self, code):
        self._code = code
        self.returncode = code


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class SoakAccountingTest(unittest.TestCase):
    def test_downtime_is_inside_the_hourly_window(self):
        rows = wall_hourly_rates([("card", 1_000_000_000)], 7200)
        self.assertEqual([row["replay_completions"] for row in rows], [1, 0])
        self.assertEqual([row["seconds"] for row in rows], [3600, 3600])
        self.assertEqual(rows[0]["replay_completions_per_h"], 1)
        self.assertEqual(rows[1]["replay_completions_per_h"], 0)
        on_deadline = wall_hourly_rates([("card", 7_200_000_000_000)], 7200)
        self.assertEqual(on_deadline[1]["replay_completions"], 1)

    def test_restart_shifts_events_and_keeps_exit_3(self):
        clock = Clock()
        directory = Path(tempfile.mkdtemp())
        phase = {"servers": 0, "replays": 0}
        first = Proc(None, pid=1)
        second = Proc(None, pid=2)

        def launch_server():
            phase["servers"] += 1
            if phase["servers"] == 1:
                clock.t = 0
                return first
            clock.t = 70
            return second

        def wait_ready(server):
            return None

        def launch_replay(remaining, events_path, server):
            phase["replays"] += 1
            if phase["replays"] == 1:
                Path(events_path).write_text("start\t0\ncard\t5000000000\npartial\n")
                return Proc(None, pid=7)
            Path(events_path).write_text("start\t0\ncard\t0\nend\t0\n")
            return Proc(0, pid=8)

        def watch(server, replay):
            if server.pid == 1:
                server.die(3)
                clock.t = 10
                return STILL_RUNNING
            clock.t = 100
            return 0

        outcome = recovering_soak(directory, 100, launch_server, wait_ready, launch_replay, watch,
                                  now=clock)
        self.assertEqual(outcome.status, "completed")
        self.assertEqual(outcome.restarts, 1)
        self.assertEqual(outcome.exits, [3])
        text = (directory / "completion-events.tsv").read_text()
        self.assertIn("card\t5000000000", text)
        self.assertIn("card\t70000000000", text)
        self.assertNotIn("partial", text)
        with (directory / "hourly.tsv").open() as handle:
            row = list(csv.DictReader(handle, delimiter="\t"))[0]
        self.assertEqual(float(row["seconds"]), 100)
        self.assertEqual(int(row["replay_completions"]), 2)
        self.assertEqual(float(row["replay_completions_per_h"]), 72)
        with (directory / "server-exits.tsv").open() as handle:
            exits = list(csv.DictReader(handle, delimiter="\t"))
        self.assertEqual(exits, [{"seq": "1", "returncode": "3", "action": "restart"}])
        if outcome.server is not None:
            outcome.server.terminate()

    def test_restart_cap_stops_and_keeps_the_tripping_exit(self):
        directory = Path(tempfile.mkdtemp())
        launches = []

        def launch_server():
            launches.append(Proc(3, pid=len(launches) + 1))
            return launches[-1]

        def wait_ready(server):
            raise ServerExited(server.poll())

        def launch_replay(remaining, events_path, server):
            raise AssertionError("replay must not start after an exit during readiness")

        def watch(server, replay):
            raise AssertionError("watch must not run")

        outcome = recovering_soak(directory, 3600, launch_server, wait_ready, launch_replay, watch,
                                  cap=5, now=lambda: 0)
        self.assertEqual(outcome.status, "restart cap")
        self.assertEqual(outcome.restarts, 5)
        self.assertEqual(len(launches), 6)
        self.assertEqual(outcome.exits, [3, 3, 3, 3, 3, 3])
        self.assertTrue((directory / "completion-events.tsv").exists())
        self.assertIn("restart cap", (directory / "soak.tsv").read_text())
        with (directory / "server-exits.tsv").open() as handle:
            rows = list(csv.DictReader(handle, delimiter="\t"))
        self.assertEqual(len(rows), 6)
        self.assertEqual(rows[-1]["action"], "cap")
        self.assertEqual(rows[-1]["returncode"], "3")
        self.assertTrue(all(row["action"] == "restart" for row in rows[:-1]))

    def test_cap_keeps_partial_completion_events(self):
        clock = Clock()
        directory = Path(tempfile.mkdtemp())
        generation = {"n": 0}

        def launch_server():
            generation["n"] += 1
            clock.t = generation["n"] * 10
            return Proc(None, pid=generation["n"])

        def wait_ready(server):
            return None

        def launch_replay(remaining, events_path, server):
            Path(events_path).write_text(f"start\t0\ncard\t{server.pid}000\n")
            return Proc(None, pid=100 + server.pid)

        def watch(server, replay):
            server.die(3)
            return STILL_RUNNING

        outcome = recovering_soak(directory, 1000, launch_server, wait_ready, launch_replay, watch,
                                  cap=1, now=clock)
        self.assertEqual(outcome.status, "restart cap")
        self.assertEqual(outcome.restarts, 1)
        self.assertEqual(outcome.exits, [3, 3])
        text = (directory / "completion-events.tsv").read_text()
        self.assertIn("card\t", text)
        self.assertEqual(text.count("card\t"), 2)


class SoakRestartFixtureTest(unittest.TestCase):
    def test_exit_3_restarts_and_preserves_events(self):
        root = Path(tempfile.mkdtemp())
        state = root / "state"
        server_py = root / "server.py"
        replay_py = root / "replay.py"
        server_py.write_text(textwrap.dedent("""\
            import os, sys, time
            from pathlib import Path
            state = Path(sys.argv[1])
            state.mkdir(parents=True, exist_ok=True)
            count_path = state / "count"
            count = int(count_path.read_text()) if count_path.exists() else 0
            count_path.write_text(str(count + 1))
            marker = state / "up"
            marker.write_text(str(os.getpid()))
            (state / "ready").write_text(str(os.getpid()))
            if count == 0:
                time.sleep(0.4)
                marker.unlink(missing_ok=True)
                raise SystemExit(3)
            while True:
                time.sleep(0.2)
            """))
        replay_py.write_text(textwrap.dedent("""\
            import sys, time
            from pathlib import Path
            events, duration_s, marker = sys.argv[1:]
            duration = float(duration_s)
            up = Path(marker)

            with open(events, "w") as handle:
                handle.write("start\\t0\\n")
                handle.write("card\\t1000000\\n")
                handle.flush()
                began = time.monotonic()
                while time.monotonic() - began < duration:
                    if not up.exists():
                        raise SystemExit(0)
                    time.sleep(0.05)
                elapsed = int((time.monotonic() - began) * 1e9)
                handle.write(f"end\\t{elapsed}\\n")
            """))
        directory = root / "leg"

        def launch_server():
            return subprocess.Popen([sys.executable, str(server_py), str(state)])

        def wait_ready(server):
            deadline = time.monotonic() + 3
            ready = state / "ready"
            while time.monotonic() < deadline:
                if server.poll() is not None:
                    raise ServerExited(server.returncode)
                if ready.exists() and ready.read_text().strip() == str(server.pid):
                    return None
                time.sleep(0.02)
            raise TimeoutError("fixture server did not become ready")

        def launch_replay(remaining, events_path, server):
            return subprocess.Popen([sys.executable, str(replay_py), str(events_path), str(remaining), str(state / "up")])

        def watch(server, replay):
            try:
                return replay.wait(timeout=0.1)
            except subprocess.TimeoutExpired:
                return STILL_RUNNING

        outcome = None
        try:
            outcome = recovering_soak(directory, 1.5, launch_server, wait_ready, launch_replay, watch)
            self.assertEqual(outcome.status, "completed")
            self.assertEqual(outcome.restarts, 1)
            self.assertEqual(outcome.exits, [3])
            cards = [line for line in (directory / "completion-events.tsv").read_text().splitlines() if line.startswith("card\t")]
            self.assertGreaterEqual(len(cards), 2)
            stamps = [int(line.split("\t")[1]) for line in cards]
            self.assertLess(stamps[0], stamps[1])
            self.assertIn("restart", (directory / "server-exits.tsv").read_text())
            self.assertNotIn("cap", (directory / "server-exits.tsv").read_text().splitlines()[-1])
        finally:
            if outcome is not None and outcome.server is not None and outcome.server.poll() is None:
                outcome.server.kill()
                outcome.server.wait(timeout=5)


if __name__ == "__main__":
    unittest.main()


class SoakPassesAndStopTest(unittest.TestCase):
    def test_passes_are_completions_over_the_card_set(self):
        clock = Clock()
        directory = Path(tempfile.mkdtemp())

        def launch_server():
            return Proc(None, pid=3)

        def wait_ready(server):
            return None

        def launch_replay(remaining, events_path, server):
            Path(events_path).write_text("start\t0\ncard\t1\ncard\t2\nend\t3\n")
            return Proc(0, pid=4)

        def watch(server, replay):
            clock.t = 10
            return 0

        recovering_soak(directory, 10, launch_server, wait_ready, launch_replay, watch,
                        now=clock, set_size=4)
        with (directory / "soak.tsv").open() as handle:
            row = list(csv.DictReader(handle, delimiter="\t"))[0]
        self.assertEqual(row["replay_completions"], "2")
        self.assertEqual(row["passes"], "0.5")

    def test_stop_processes_terminates_a_live_child(self):
        live = Proc(None, pid=9)
        done = Proc(0, pid=8)
        stop_processes([live, None, done])
        self.assertEqual(live.poll(), -15)
        self.assertEqual(done.poll(), 0)
