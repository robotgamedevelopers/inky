"""Cancel a nightly run whose jobs no runner picks up, instead of letting GitHub hold it queued for 24 hours.

From 2026-11-26 to 2026-12-01 every nightly sat with guard queued until GitHub cancelled it a day later: no runner
with the job's labels would take it, and timeout-minutes counts only from when a job starts. This watcher runs on a
GitHub-hosted runner, so it always starts. It polls the run's jobs; once any job has been queued for --max-queue-minutes
(counted from the watcher's own start, when every job's needs are met), it names each stuck job and its labels, waits for
jobs already running to finish (each is bounded by its own timeout-minutes), cancels the run, and fails red. It exits 0
as soon as no job of the run is waiting for a runner.
"""
import argparse
import json
import subprocess
import sys
import time

WAITING = {"queued", "waiting", "pending", "requested"}


def gh_api(endpoint, method="GET"):
    out = subprocess.run(["gh", "api", "-X", method, endpoint], capture_output=True, text=True, check=False)
    if out.returncode != 0:
        raise RuntimeError(f"gh api {method} {endpoint}: {out.stderr.strip() or out.stdout.strip()}")
    return json.loads(out.stdout) if out.stdout.strip() else {}


def watch(repo, run_id, self_name, max_queue_seconds, poll_seconds=60.0,
          api=gh_api, clock=time.monotonic, sleep_fn=time.sleep, out=sys.stdout):
    started = clock()
    stuck = None
    while True:
        jobs = [j for j in api(f"repos/{repo}/actions/runs/{run_id}/jobs?per_page=100").get("jobs", [])
                if j.get("name") != self_name]
        waiting = [j for j in jobs if j.get("status") in WAITING]
        running = [j for j in jobs if j.get("status") == "in_progress"]
        if stuck is None:
            if not waiting:
                print(f"nightly queue watch: every job has a runner ({len(jobs)} job(s))", file=out, flush=True)
                return 0
            if clock() - started >= max_queue_seconds:
                stuck = waiting
                minutes = max_queue_seconds / 60
                for j in stuck:
                    labels = ", ".join(j.get("labels") or []) or "unknown labels"
                    print(f"::error::{j.get('name')} waited {minutes:.0f} min and no runner took it: "
                          f"no online runner for [{labels}] serves this repository", file=out, flush=True)
        if stuck is not None:
            if not running:
                print(f"nightly queue watch: cancelling run {run_id}", file=out, flush=True)
                api(f"repos/{repo}/actions/runs/{run_id}/cancel", method="POST")
                return 1
            names = ", ".join(j.get("name", "?") for j in running)
            print(f"nightly queue watch: waiting for running job(s) to finish before cancelling: {names}",
                  file=out, flush=True)
        sleep_fn(poll_seconds)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--self", dest="self_name", required=True, help="this watcher's job name, never counted")
    parser.add_argument("--max-queue-minutes", type=float, required=True)
    parser.add_argument("--poll-seconds", type=float, default=60.0)
    args = parser.parse_args(argv)
    return watch(args.repo, args.run_id, args.self_name, args.max_queue_minutes * 60, args.poll_seconds)


if __name__ == "__main__":
    raise SystemExit(main())
