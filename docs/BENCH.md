# Max-width fleet benchmark

Use this replay to diagnose changes in serving throughput, latency, and memory at width. Keep/drop decisions use the standard sprint on the MacBook, with Inky serving wide schema-implementation cards. Compare landed cards per hour and the number of cards passing against a baseline sprint. A completed replay card measures a different event from a passing, landed implementation.

On the reserved M5 MacBook, use the same release model and frozen production fleet capture for the sweep and comparison. The profile in `tools/benchlib/fleet.json` pins the model path, capture path, capture SHA-256, the busy-window length, and the plateau noise margin. The command builds the repository's Go replay client once. It requires Python 3, Go on PATH, a new output directory, and a fleet-admin handoff with port 8096 free. The one-minute load average must be at most one quarter of the logical CPU count and Runner.Worker must be absent. Those checks run again before every leg. The harness holds caffeinate for the run. Fleet administration and wired-limit setup belong to the bench owner.

    tools/bench sweep --base ./inky-base --widths 32,48,64,max --repeats 2 --out ~/bench/sweep-01
    tools/bench ab --base ./inky-base --candidate ./inky-candidate --widths 64 --repeats 3 --out ~/bench/ab-01

Use the width established by the sweep in the second command. The final max rung requests the server limit of 128 and drives the admitted width reported by /health. At each width the sweep takes the median replay completions per hour across repeats. A later rung is a plateau when that median is flat, gains by less than `plateau_margin` (0.05 in the checked-in profile), or falls by more than that margin. The report then recommends the previous width. A dip inside the margin stays on the climbing side. A gain of at least the margin keeps climbing, and the report then identifies the largest tested width and leaves the plateau open.

Each leg launches a new server on loopback from the `live_service` block in `tools/benchlib/fleet.json`. That block is the running v0.2.3 service: queue 64, `--loopcd 0.3`, effort low, context 131072, 16384 tokens, a record directory, and a spill directory. `--lanes` is the rung width. The service itself is started at 32 lanes. The bench passes `--record-dir` and `--spill-dir` to private directories created for the leg, and reuses them if a soak restarts the server. It does not pass `--key-env`. The bench binds loopback, so the local server stays unauthenticated. `scripts/inky-fleet-serve.sh` is a different command (queue 128, no `--loopcd`, no spill directory, recording only when asked, and `--key-env` for its own listener). The bench records the queue, loopcd, record, and spill disagreement and does not launch from the wrapper. Inherited INK_ and INKY_ overrides are cleared, including test pool limits. Every rung replays the full pinned fixture for `busy_window_s` seconds (120 in the checked-in profile). Wider rungs do not receive a larger card count. Readiness, the wired limit, and the server's admission ceiling are checked before replay. The output directory records hashes and copies of the binaries, model, and fixture, plus the profile, health snapshots, server logs, replay TSV, and combined tables. Published completion columns are `replay_completions` and `replay_completions_per_h`. A failing replay still appends its leg row, and the run stops there. Keep captures, paths, logs and raw results on the bench. Only aggregate, reviewed numbers belong in a PR.

Read comparison.tsv or comparison.md by block and metric. The change is mean(B1,B2) minus mean(A1,A2), beside A2 minus A1 in the same units. Each repeat has its own drift estimate. Positive values mean increases, including for latency and errors. Replay errors and a leg with no completed cards invalidate the run. A 429 followed by a successful retry is reported separately. Missing telemetry is shown as n/a. The complete final health snapshot preserves version-specific counters; spill restore time is cumulative milliseconds. Step statistics in the tables retain the server's units.

Run the pure parser and statistics tests with:

    python3 -m unittest discover -s tools/benchlib

Starting a server, consuming a fleet capture, and measuring the MacBook are functional tests and require a reserved bench window. The checked-in tests include a disposable server and replay that exit and restart without binding the bench port.

## Overnight soak

    tools/bench soak --base ./inky-base --widths 64 --hours 8 --out ~/bench/overnight-01

Choose the width established by the sweep. One wall-clock deadline covers the requested hours. The fixture must be present at `~/bench/fixtures/fleet-64k-temp1.jsonl`. Setup verifies its digest before starting a server.

If serve exits, including exit code 3, the leg keeps the completion events already written, starts a new server, and starts a new replay for the time still left. Those events are shifted onto one soak clock. Downtime stays inside the hourly window, so replay completions per hour fall when the server is down. Restart count increases once per recovery. The sixth serve exit stops the soak, leaves the timeline, samples, and exit log in place, and records status `restart cap`. A replay that exits on its own while the server is still up ends the leg without another restart. A hangup or SIGTERM stops the server and the replay. This command does not install a launchd job.

In `leg-1/`, `hourly.tsv` and `hourly.md` count successful cards by soak-clock completion time. Rates use the full wall-clock window, including downtime and a partial final hour. `completion-events.tsv` is the combined timeline. `server-exits.tsv` lists each serve exit and whether it restarted or tripped the cap. `soak.tsv` records status, restarts, replay completions, and passes (completions divided by the number of cards in the fixture). `samples.tsv` tracks sampled RSS bytes, active lanes, and cumulative estimated idle lane-seconds at approximately ten-second intervals. Idle time uses trapezoidal integration between consecutive healthy samples. The observed-seconds column excludes gaps. These samples span replay launch through completion and have their own monotonic clock.

Replay errors invalidate the leg even when the timed replay finishes.
