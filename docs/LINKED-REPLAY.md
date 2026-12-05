# Replay of linked tool turns

Start a fresh, otherwise idle Inky server for each comparable configuration. From `tools/replay`, run:

```sh
go run . --linked --url http://127.0.0.1:8091 \
  --input ../../tests/replay/linked_tool_turns.jsonl --lanes 1,16,64,128
```

This synthetic fixture has two trajectories. One forks into a fast continuation that must emit a tool call and a slow continuation that may answer in text. A successful run must observe at least one return-to-valid-arguments sample. For paired cold-cache runs, restart the server and run one lane count at a time. A sweep in a single process leaves the server cache warm between rungs. The lane count limits concurrent HTTP requests. The server may admit fewer lanes.

## Authorized capture

When using the existing `inky serve --record-dir` recorder, the instrumented agent includes a top-level `inky_link` object in each Chat Completions or Messages request. The recorder preserves it in the request JSON. The originating harness can observe tool execution and must supply the timings. Use a fresh opaque trajectory ID per workflow and turn IDs unique inside that trajectory. IDs are 1–128 ASCII letters, digits, underscores or hyphens. Use one millisecond clock across the capture.

```json
{"trajectory":"r8q","id":"t1","request_ms":1000}
```

```json
{"trajectory":"r8q","id":"t2","parent":"t1","tool_start_ms":1140,"tool_return_ms":1210,"request_ms":1217}
```

Put each object under `inky_link` in its corresponding request. Siblings may name the same parent. Each trajectory has one root. Unlinked historical data still runs in the existing card sweep. Linked mode rejects missing links, cycles, duplicate IDs and impossible tool intervals before dispatch. This format models a tree of turns. For a child waiting on a parallel tool batch from one parent, record the interval from the first tool start to the last required return.

## Workload and measurements

The driver strips linkage, forces streaming, enables replay telemetry, compiles the declared tool schemas and serializes all request bodies before starting each measurement. Roots keep their relative arrival times. When the replayed parent finishes, each child waits its recorded tool duration and then its recorded return-to-request delay. Waiting for an HTTP slot adds to observed return latency. A failed parent blocks its descendants. No actual tool is executed. Child requests replay their recorded histories; this measures serving a fixed workload, not whether the model reproduces a complete live agent trajectory.

JSONL on stdout contains one report per lane count. Every rung drains. HTTP 429 counts as a failed attempt with no retry. A nonzero exit follows the report if any turn failed. Trajectories/hour counts only trajectories whose turns all succeeded. Turns recorded as ending in a tool call, and parents needed by child turns, must emit a valid call. The arguments must form a complete JSON object accepted by the named tool’s declared schema. Schema references within a document are supported; external resource loading is disabled. The driver does not verify the business meaning of the arguments.

- `ReturnToFirstTokenMS` measures from simulated tool return to the first streamed output event with content, reasoning, or tool-call data. Role-only frames and keepalives do not count.
- `ReturnToValidArgsMS` ends when the first schema-valid tool call closes (Messages block stop or Chat tool-call finish). Invalid, truncated and failed turns cannot contribute a latency sample. The report includes failure counts and each distribution's sample count and p50/p95/p99; zero samples yields JSON null.
- `QueueMS` and `PrefillMS` use each completed request's server timing. Fresh and reused prompt tokens come from final usage on that run; the report counts contributing turns. Cache-hidden configurations omit token attribution.
- `RestoreMS` and `SpillBytesWritten` are whole-server cumulative counter differences across the rung: elapsed time summed across successful SSD restores, and bytes committed to spill storage, including rewrites. Use a single tenant. Missing counters produce null. These totals have different denominators from the per-turn distributions.

Record model, chip, server revision/config, client revision, fixture, warm/cold state, and offered versus admitted concurrency with any published comparison. The synthetic timings demonstrate scheduling; they do not estimate real tool-return intervals.

## Prefix retention under memory pressure

Compare the retention branch with its parent on the same mains-powered M5 Max MacBook. Use a fixed linked replay with enough independent multi-turn cards to occupy 16, 24, 32 and 40 lanes. Include a roughly 60K-token head revisited by six lanes, interleaved with unrelated one-off prompts of roughly 2K tokens. Keep sharing namespaces from the capture. Also run one-off-only traffic to measure overhead where reuse cannot help.

Include a second phase that stops revisiting a previously hot head and shifts traffic to new cards. Measure recomputed tokens on the first return to each new card as well as the steady-state total. Once both builds include reply sealing, interleave multi-turn cards so a finished reply head sits unpinned while other lanes force eviction. Replay identical returned token IDs through the sealed boundary. Report the fraction of first returns that reuse the reply head and the repeated tokens recomputed on misses. Compare retention with LRU on the same reply-sealing revision.

For each width and arithmetic mode, run parent, candidate, candidate, parent. Use the same model, input file, seeds, driver revision, lane limit, block pools, retained-host budget and spill settings throughout each group. Restart the server with empty RAM and a fresh spill directory for every run. Choose the pressure budget on the parent, confirm that checkpoints are actually evicted, and use that same budget on the candidate. Keep stitching off and cache usage visible for token accounting.

Use one replay trajectory per card. For the controlled shared-head case, record the known repeated prefix length in tokens for each returning turn. With cache usage visible, sum `max(0, repeated prefix tokens − cached tokens)` over those turns and divide by completed cards. Keep first-use and unrelated turns at zero. This counts repeated prompt tokens evaluated again.

For a capture without known repeated-prefix lengths, run each revision once with ample cache as a reference and verify that checkpoint evictions stay at zero. For each pressure run, report excess prompt tokens evaluated per completed card as `(FreshTokens under pressure − FreshTokens with ample cache) / CompletedTrajectories`. This subtracts the first evaluation of the prompt and new text on later turns. Scheduling and shared prefill can also affect the estimate. Report raw fresh and reused tokens alongside it. Compare only rounds that completed the identical set of cards with usage for every turn, and report failed turns and 429s separately.

Report admitted concurrency, p95 return-to-first-token latency, trajectories/hour, restore time and spill bytes for each round. Expect a benefit where a returning card can bind a checkpoint that LRU would have discarded. Use the paired excess-token and throughput results to decide whether that saving pays for eviction scoring. Confirm landed Flash and Pro cards/hour separately on live sprint work.

On the real-card run, take two or more `/metrics` samples with monotonic timestamps
during sustained maximum width on the same server process. Divide the change in
`reuse_cache_activity_ticks_total` by elapsed seconds. The 64-tick creation grace lasts
approximately `64 / ticks_per_second` seconds at that load. Report the sample
duration, observed active lanes, and rate alongside the measured card return
times. A zero delta gives no finite estimate. Keep startup, drain and restarts
out of the interval. Report `reuse_evictions_ranked_over_lru_total` for each leg: it counts
the evictions where the ranking kept a start plain LRU would have evicted, so a candidate leg
with a zero delta did not exercise the ranking. The parent leg is the same build with
`INK_RETAIN_LRU=1`, whose counter stays at zero.
