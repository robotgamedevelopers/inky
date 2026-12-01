# Layer 7: Private-Network Fleet Serving & Harness Gate

`inky serve` runs on Apple M5 Mac hosts and serves OpenAI Chat Completions (`/v1/chat/completions`) and Anthropic Messages (`/v1/messages`) over loopback or authenticated private networks (RFC 1918, RFC 6598 CGNAT, and RFC 4193 IPv6 ULA, validated by `serve::is_private_ip` in [`src/serve.rs`](../src/serve.rs)).

## Measuring real card throughput with sprint-bench

Run the production agent on fresh copies of the proven card bases. The fleet workers host the agents, their tools, builds and graders. The M5 Max serves inference. Refill client seats as attempts finish, up to the admitted lane count. Record both client concurrency and observed service occupancy.

The score is **distinct cards that pass the public gate and private referee per elapsed wall hour**, alongside **cards passed out of cards attempted**. Count timeouts and failed attempts. Record infrastructure failures and any excluded brief defects separately with their denominators. Report median card time and pass rate by language, plus passing cards per hour for the whole run and for the sustained-width interval. Preserve ramp and drain in the whole-run clock.

For a candidate, pin the card roster and order, bases, harness, model, grader, budget and initial cache conditions. Compare baseline and candidate in mirrored order on the same M5 Max. Record binary revisions, actual admission, health, memory use and per-card verdict changes. The first 174-card default versus exact comparison establishes two mode baselines. A serving optimization needs a separate same-mode comparison. Keep it when throughput gains repeat beyond baseline variation and paired quality holds.

During a slow run, first measure prompt processing and decoding over the same wall interval. Track completed batch size, forced prompt work, time to first token and stalls between output tokens. Compare returning prompts for exact or shifted reuse before changing retention or scheduling policy. A linked turn replay shortens iteration; the final comparison uses independently graded card attempts.

On an authenticated operator `/health` response, take two readings of `prefill_share` from the same server process. Divide the change in `prefill_tokens` by the change in `steps.prefill` for mean prompt batch size. Divide the change in `decode_lanes` by the change in `steps.decode` for mean decode batch width. These counters include successful steps selected while both classes had runnable work. A zero step delta leaves the corresponding mean undefined. Forced steps are already included in their class totals.

For an opt-in recording, use one distinct `X-Inky-Card-Id` per serial agent attempt and verify the proxy preserves it. From one recorder run, with those confirmed IDs listed one per line, run `python3 tools/record_prefix.py --serial-card-ids ids.txt < recording.jsonl` inside the private recording workspace. It compares adjacent turns and reports whether leading messages, tool definitions or system instructions changed, alongside recorded timings. Its prefix measure counts equal JSON messages and bytes. New records include optional `response.cached_tokens` when the completed request can report exact-prefix credit. A measured zero is distinct from an absent field, including in v2.0.4 recordings. Tokenizer-level equality and shifted-span reuse require separate engine observations.

On the first v2.0.4 default run, a five-minute sample averaged **63.81 occupied lanes, 99% GPU utilization and 7.93 emitted tokens/s**. In a separate 97-second window, 28 forced prompt batches consumed **90.84 seconds**, with **4.01 seconds** of contended decode. In the 17-minute interval around those samples, all 75 requests matched to the detailed server log received zero exact-prefix credit. That count leaves both prompt divergence and checkpoint availability open. The [64-lane release profile](releases/v2.0.4.md) starts timing after prefill and remains a useful decode regression test.

### Reconstructing a slow hour

Save the service log for each benchmark arm. The server writes one content-free `[serve] work_snapshot` JSON line at startup, every 60 seconds and when the scheduler returns. From that log, run:

```sh
python3 tools/serve_work_report.py < serve.log
```

To inspect a slow hour, pass `--since 2026-12-01T15:00:00Z --until 2026-12-01T16:00:00Z`. Each epoch reports the first and last sample actually included. The report uses differences between snapshots from the same process. Its duration is the observed uptime interval. A missing first or last sample shortens coverage. A command spanning a sampling boundary books its full duration when the result becomes known. The clip at the beginning or end of a short window can therefore exceed elapsed time. A hardware utilization percentage still requires a hardware sample.

| Question | Readout and denominator |
|---|---|
| What did the scheduler dispatch? | Successful and failed prefill, ordinary decode, speculative verify and verify-rejection commands, attempted work items and host wall time per phase. Work items are prompt tokens, decode lanes, target positions and rejected lanes respectively. Divide successful decode rows by successful decode calls for mean batch width. |
| Where did the time go under competition? | Contended prefill and decode have their own wall clock. Forced work is the subset where the scheduler's bypass ceiling overrode its preference. Queue and HTTP totals span overlapping requests and can exceed elapsed time at width. |
| Did clients benefit? | Count scheduler output per wall second, delivery outcomes, queueing, preparation, prefill, decode and time to first token. Group completed-generation phase times by completed generations and first-token time by responses that reached a first token. HTTP work rejected before response handling is outside these counters. Track actual pass rates separately through the referee. |
| Did a request leave after we computed its prompt? | Compare computed prompt tokens for scheduler-cancelled jobs with all successfully computed prompt rows. Inspect the subset cancelled before any output could be enqueued. A client retry needs its own coordinator attempt ID. |
| Did a cached entry survive? | Compare saves, eviction, matches and credited tokens against checkpoint count and retained host bytes at interval endpoints. Also inspect spill writes, successful restores, restore time and physically stitched tokens when available. An interval total cannot identify an individual miss. |
| What is still unaccounted for? | The remaining wall time can include sampling, cache publication, host coordination, idle waits and measurement boundaries. Polling Metal completion measures host-observed command duration. Use a targeted profile to separate the residual if it is large. |

### Experiments to run on returning tool calls

1. **Distinguish changed prompts from unavailable checkpoints.** Rowan and Johnny proposed comparing appends after tool results against ordinary user-text appends, with the same return delay and competing card completions. The private recorder report groups these observations. If exact credit vanishes only after a schema or message change, isolate that serialization step. If the prompts stay stable while credit falls with delay and evictions rise, compare retention policies within the same memory budget. A definitive per-return attribution also needs tokenizer-level common-prefix length and a direct cache lookup outcome.
2. **Shorten forced prefill when decoders are waiting.** Compare the bounded [contended-prefill candidate](https://github.com/robotgamedevelopers/inky/pull/184) against its parent with the same cache policy. Measure completed prompt tokens per command, decode width, forced wall seconds, output/s, timeouts and passing cards/hour. A prettier prefill/decode split without more passed cards does not justify a rollout.
3. **Price cold file reuse against warm returns.** Replay full, partial, edited and unrelated files. Count pack cost and warm-prefix regressions alongside cold savings. The first native test found that a cartridge can speed a cold slice while costing seconds on an immediate reread. One candidate is selective use for files shared across independent cold cards, with a normal checkpoint built by independently computing the prefix for frequent repeaters. Preserve cache namespace and stitched-state isolation. Include source retrieval and the private referee in quality checks. [Native receipt](FILE-SLICE-REPLAY.md)
4. **Split abandoned work from unavoidable prompt work.** If cancellations before first output consume a substantial fraction of computed prompt rows, measure retries per card and replay their measured deadlines. Test earlier cancellation recognition or shorter batches under backlog only if they recover useful work. Report prompt tokens spent on completed responses as well as saved seconds.

5. **Test whether the Mac is paging at high width.** On the first fast run, two host snapshots 67 minutes apart bracketed 261.6 GiB of swap-outs and 252.0 GiB of swap-ins, in logical 16 KiB pages. Mean occupancy was 62.0 lanes. A separate 46-second interval at 54 lanes reported normal OS pressure and zero swap-outs. The host-wide counters cannot identify which process paged or the physical bytes written. Sample pressure level, incremental swap-in/out, compressor pages, occupied lanes and Inky footprint together throughout each arm. Compare 32, 48 and 64 lanes on the same card mix and cache conditions. Record other machine activity and choose width on passing cards/hour.
6. **Check prefill fragmentation.** Emma suggested counting successful nonterminal prefill spans shorter than a cache block, prompt tokens per span, and wall time for batches containing many small spans. If such spans are common, evaluate block-aligned scheduling under the same budget and starvation bound. A miss in the first cache block alone cannot distinguish early prompt mutation from eviction. Spill was enabled during the measured production run.

## 1. Service Wrapper (`scripts/inky-fleet-serve.sh`)

[`scripts/inky-fleet-serve.sh`](../scripts/inky-fleet-serve.sh) launches `inky serve` bound to `INKY_BIND` (default `127.0.0.1:8096`, or any private-network `IP:PORT` supplied by the operator) with `--key-env INKY_SERVE_KEY`, `--kv8` (`INKY_KV8=1` default; set `INKY_KV8=0` for exact FP16 KV), `--lanes 64` (the M5 Max profile default, configurable with `INKY_LANES`), `-c 16384`, `-n 8192`, `--queue 128`, `--effort low`, and opt-in `--record-dir` (`INKY_RECORD_CARDS=1`):

```sh
INKY_BIND=<inky-host>:8096 INKY_SERVE_KEY="$YOUR_SECRET" \
  scripts/inky-fleet-serve.sh
```

Never hard-code bearer keys in scripts or command lines; pass only the environment variable name to `--key-env` and inject the value via the service supervisor's environment.

## 2. Client & Harness Configuration

Both OpenAI-compatible and Anthropic-compatible coding-agent harnesses share the same server origin and lane pool:

1. **OpenAI Chat Completions (`/v1/chat/completions`, e.g. `opencode`)**:
   - Base URL: `http://<inky-host>:8096/v1`
   - Model ID: `inkling-2-mini` (or `inky/inkling-2-mini`)
   - Auth header: `Authorization: Bearer <key>`
   - Recommended concurrency: match `--lanes` (`64` on M5 Max 128 GB, `32` on M5 Pro 64 GB)

2. **Anthropic Messages (`/v1/messages` & `/v1/messages/count_tokens`, e.g. `claude`)**:
   - Base URL (`ANTHROPIC_BASE_URL`): `http://<inky-host>:8096`
   - Model ID: `inkling-2-mini`
   - Auth header: `Authorization: Bearer <key>` or `x-api-key: <key>`

## 3. Remote Harness Gate (`tests/fleet_gate.sh` & `tests/fleetcheck`)

[`tests/fleet_gate.sh`](../tests/fleet_gate.sh) runs offline Go `-race` sandbox and tool-execution tests (`--offline`) and, when given `INKY_FLEET_URL` (or `--url`), executes a live multi-turn coding-agent card (`read_file` -> `edit_file` -> `run_test`) against the server and verifies `go test -v ./...` passes inside a Bubblewrap sandbox:

```sh
# Offline unit and Bubblewrap sandbox checks:
./tests/fleet_gate.sh --offline

# Live multi-turn coding-agent card verification:
INKY_FLEET_URL=http://<inky-host>:8096 INKY_SERVE_KEY="$YOUR_SECRET" ./tests/fleet_gate.sh
```

Each fleet card runs inside a fresh private fixture directory (`fleetcheck -workdir DIR` overrides the parent directory). The model inspects the failing acceptance test and edits `Clamp` in `mathutil.go`. Every `run_test` verification executes inside a fresh `bwrap` sandbox with a private network namespace, empty initial environment, disposable scratch directory, and a 90-second deadline. A sandbox startup error fails the card.

### Live Bubblewrap-Isolated Fleet Card Receipt (2026-11-25, Linux bench -> M5 Max `v0.2.3` host)

Re-verified with the Bubblewrap-sandboxed `tests/fleetcheck` verifier (`#82`: private network namespace `--unshare-net`, empty initial environment `--clearenv`, read-only acceptance test mount, disposable scratch workspace, 90-second deadline) against live `inky serve v0.2.3` over Tailscale:

- **Client**: a Linux fleet bench (`x86_64`, `bwrap` + Go `1.26.10`)
- **Server**: an M5 Max 128 GB host (`http://<server-tailnet-host>:8096`, `inky v0.2.3`, `max_admitted_lanes: 32`, `kv8: false`)
- **Result**:
  - `GET http://<server-tailnet-host>:8096/health` -> `200 OK` (`{"active_lanes":0,"inflight":0,"kv8":false,"kv_bytes_per_elem":2,"max_admitted_lanes":32,"model_bytes":19365347328,"ok":true,"per_lane_worst_case_bytes":1250339104,"queued_requests":0,"recommended_working_set_bytes":115448725504,...}`)
  - 4-turn Bubblewrap-isolated coding-agent card (`fleet-card-v023-bwrap`):
    - Turn 0: `read_file({"path":"mathutil.go"})` (`ok=true`), `read_file({"path":"mathutil_test.go"})` (`ok=true`)
    - Turn 1: `edit_file({"path":"mathutil.go","old_text":"\tif v > hi {\n\t\treturn lo\n\t}","new_text":"\tif v > hi {\n\t\treturn hi\n\t}"})` (`ok=true`)
    - Turn 2: `run_test({"command":"go test -v ./..."})` inside Bubblewrap sandbox (`ok=true`)
    - Turn 3: final summary (`finish_reason: stop`)
  - `FLEET_CARD_PASS card_id=fleet-card-v023-bwrap turns=4 tools=read_file,edit_file,run_test prompt_tokens=3391 cached_tokens=2304 completion_tokens=302`
  - Final isolated Bubblewrap `go test -v ./...` verification: `--- PASS: TestClamp (0.00s)`, `PASS`, `ok fleetcard 0.003s`

### Qualification Summary

- **Multi-turn `fleetcheck` card (`fleet-card`)**:
  - `GET /health` -> `200 OK` (`ok: true`)
  - 4-turn coding-agent card (`read_file` -> `edit_file` -> `run_test` -> summary): `FLEET_CARD_PASS`, `prompt_tokens=3325`, `cached_tokens=2301`, `completion_tokens=281`, post-card `go test -v ./...` `PASS`.
- **`claude` CLI (`/v1/messages`) & `opencode` CLI (`/v1/chat/completions`)**:
  - End-to-end multi-turn repository repair (`clamp.go` / `clamp_test.go`, `go test -count=1 ./...`) verified in both bare (`1.3K–1.9K` prompt tokens/turn) and full tool-prompt (`8.3K–13.5K` prompt tokens/turn) configurations.

### Recording an individual OpenCode run for replay

`tools/replay/cmd/cardproxy` is an opt-in loopback gateway for one agent run. It forwards the client's authorization unchanged to the selected Inky origin and overwrites `X-Inky-Card-Id` with the run's supplied ID, so each turn is grouped together. Use a fresh unique, non-sensitive ID and a separate gateway for every run, including retries. Every client using this loopback listener receives the same label. Use it only for the assigned run. This is a direct OpenCode route; it does not add identity propagation to a shared multi-worker key proxy.

Build the gateway on the Linux worker from `tools/replay` (`go build -o cardproxy ./cmd/cardproxy`). Start it with `./cardproxy --upstream http://<inky-host>:8096 --card-id <unique-run-id>`, and use the printed loopback origin plus `/v1` as the `baseURL` of the `@ai-sdk/openai-compatible` Inky provider in `OPENCODE_CONFIG_CONTENT`. Supply the server key through an environment variable or secret store, never in a command line or a checked-in configuration. Run OpenCode on an isolated checkout of a public Inky task. Stop the gateway after that run. The gateway does not itself provide authentication or a sandbox; the local client and Inky server retain their own controls.

Enable `--record-dir` on the Inky server in a private directory. The recorder captures request bodies, including prompts and tool results, so treat its files as sensitive even though it omits authentication headers. Preserve the server revision, configuration, unique run ID, task, agent exit and independently checked result alongside the private recording. Check for dropped or failed recorder writes and verify the IDs and turn order before replay. Do not publish raw recordings without an appropriate disclosure review. A real run is not necessarily a successful card, and one card does not establish a representative fleet workload or a lane knee.

Select distinct outstanding public roadmap tasks after checking for concurrent ownership and existing pull requests. Assign each in a separate checkout and independently review its diff and tests. Multiple tasks and runs are needed before treating a replay set as representative. Run the corrected replay from #91 against the candidate machine only after its owner clears the host; retain streaming TTFT samples, observed process footprint, completion/errors, workload provenance and server revision. The existing 20-second TTFT and 4 tok/s per-lane figures are historical selection inputs, not validated regression thresholds.
