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
