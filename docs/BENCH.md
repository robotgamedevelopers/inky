# Max-width fleet benchmark

Use this replay to diagnose changes in serving throughput, latency, and memory at width. Keep/drop decisions use Emma’s standard Nova sprint on the MacBook, with Inky serving wide schema-implementation cards. Compare landed cards per hour and the number of cards passing against a baseline sprint. A completed replay card measures a different event from a passing, landed implementation.

On the reserved M5 MacBook, use the same release model and frozen production fleet capture for the sweep and comparison. The profile in `tools/benchlib/fleet.json` pins the model path, capture path and capture SHA-256. The command builds the repository's Go replay client once. It requires Python 3, Go on PATH, a new output directory, and a fleet-admin handoff with port 8096 free. The one-minute load average must be at most one quarter of the logical CPU count and Runner.Worker must be absent. The harness holds caffeinate for the run. Fleet administration and wired-limit setup belong to the bench owner.

    tools/bench sweep --base ./inky-base --widths 32,48,64,max --repeats 2 --out ~/bench/sweep-01
    tools/bench ab --base ./inky-base --candidate ./inky-candidate --widths 64 --repeats 3 --out ~/bench/ab-01

Use the width established by the sweep in the second command. The final max rung requests the server limit of 128 and drives the admitted width reported by /health. At each width the sweep takes median completed cards/hour across repeats and recommends the previous width at the first flat or declining rung. If rates keep climbing, the report identifies the largest tested width and leaves the plateau open.

Each leg launches a new server on loopback using the same versioned profile on port 18096, without authentication, with empty private record and spill directories. It clears inherited INK_ and INKY_ overrides, including test pool limits. Each leg drives ceil(1.5 × admitted width) cards. Readiness and the server's admission ceiling are checked before replay. The output directory records binary digests, profile, individual health snapshots, server logs, replay TSV, and combined tables. Keep captures, paths, logs and raw results on the bench. Only aggregate, reviewed numbers belong in a PR.

Read comparison.tsv or comparison.md by block and metric. The change is mean(B1,B2) minus mean(A1,A2), beside A2 minus A1 in the same units. Each repeat has its own drift estimate. Positive values mean increases, including for latency and errors. Replay errors and incomplete card counts invalidate the run. A 429 followed by a successful retry is reported separately. Missing telemetry is shown as n/a. The complete final health snapshot preserves version-specific counters; spill restore time is cumulative milliseconds. Step statistics in the tables retain the server's units.

Run the pure parser and statistics tests with:

    python3 -m unittest discover -s tools/benchlib

Starting a server, consuming a fleet capture, and measuring the MacBook are functional tests and require a reserved bench window.

## Overnight soak

    tools/bench soak --base ./inky-base --widths 64 --hours 8 --out ~/bench/overnight-01

Choose the width established by the sweep. One server and one continuously fed replay run for the requested hours, then drain cards already in flight. The fixture must be present at `~/bench/fixtures/fleet-64k-temp1.jsonl`. Setup verifies its digest before starting a server.

In `leg-1/`, `hourly.tsv` and `hourly.md` count successful cards by replay completion timestamp. Rates use the observed window length, including a partial final hour during drain. The raw completion timeline is written live. `samples.tsv` tracks sampled RSS bytes, active lanes, and cumulative estimated idle lane-seconds at approximately ten-second intervals. Idle time uses trapezoidal integration between consecutive healthy samples. The observed-seconds column excludes gaps. These samples span replay launch through completion and have their own monotonic clock.

A server exit ends the leg and preserves the timeline and samples. The soak summary records unexpected exits and restart count (zero under this single-process policy). This makes a crash visible when comparing overnight totals. Interrupted runs use elapsed monitoring time for the partial window if the replay end marker is missing. Replay errors invalidate the leg even when the timed replay finishes.
