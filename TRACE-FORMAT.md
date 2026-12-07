# Dispatch trace format (`INK_DISPATCH_TRACE=1`)

For ownership and scheduler model checks, see the [TLA+ trace format](docs/TRACE-FORMAT.md). To associate work with delivered responses, see the [card record format](docs/RECORD-FORMAT.md).

Internal diagnostic, off by default. It needs `--record-dir DIR`. It does not need `INK_REQUEST_FAIRNESS`:
the trace runs the same `response.sched` transitions but leaves `response.sched` out of the records unless that flag is set.
Neither one changes a scheduling decision.
`inky serve` then writes `DIR/dispatch-YYYYMMDD.jsonl`, one JSON object per line. The file is dated by
UTC day and rotated (`.jsonl.1`, `.2`, ...) like `cards-` and `metrics-`. Lines are batched in memory
(64 KiB or 200 ms, checked at each line) and written by the recorder's thread, never by the step loop.
Batches are also flushed at `start`, at both `idle` lines (the scheduler may block right after `idle begin`),
and at `end`.

Format version 1 (`start.v`). Source: `src/serve/dispatch_trace.rs`.

## Fields on every line

| field | meaning |
|---|---|
| `t` | line type: `start`, `step`, `wait`, `idle`, `end` |
| `seq` | trace line number, from 0 at `start`, gapless. A gap is a dropped line |
| `epoch_us` | wall clock, µs since the Unix epoch (`SystemTime`) |
| `mono_us` | monotonic µs since the scheduler health origin. This is the same origin as `response.sched`, so `mono_us / 1000` and `sched_ms` share one clock |

`seq` and `mono_us` are taken under one lock, so file order is `seq` order and `mono_us` never goes back.

## `start` (first line of a process)

`v` (format version), `pid`, `lanes`, `max_bypass` (W), `prefill_share` (percent), `reasons` (every reason name below).

## `step` (one per scheduler step that reaches the planner, idle and no-dispatch steps included)

| field | meaning |
|---|---|
| `step` | scheduler step number, from 1 |
| `kind` | what ran: `prefill`, `decode`, `mixed` (when `INK_MIXED_STEPS=1` dispatches both classes), `verify` (DSpark), or `none` (nothing was dispatched) |
| `begin_mono_us` | when the planner was called for this step (just before `step::plan` / `step::plan_with_mixed`) |
| `launch_mono_us` | when the step's command buffer was committed to the GPU (just after `cb.commit()`). With `INK_CB_CHUNK` a decode step commits earlier partial buffers, and this is the last one. `null` for `none`, and for a step whose launch never came (a failure between dispatch and commit) |
| `ready` | lanes with work this step: a request holds the lane and it has prefill left, or a decode pending, whether or not a gate let it run |
| `disp` | `[[lane, req], ...]` on homogeneous steps, or `[[lane, req, lane_kind], ...]` when `kind` is `"mixed"` (`lane_kind` is `"decode"` or `"prefill"`, sourced from the dispatched class so a 1-token prefill tail is `"prefill"`, never `"decode"`): what was actually dispatched, after every filter (span block allocation, verify fallback) |
| `skip` | `[[lane, req, reason], ...]`: one entry for each ready lane not dispatched |

A step line is written at its launch, so its `mono_us` is the launch time (or the write time when `launch_mono_us` is null). `ready == len(disp) + len(skip)` on every line. `req` is the request ordinal, the `Job::seq` that `response.sched` and the card record use. Lanes are reused, so use `req` to identify a request.

Reasons, in the order they are checked. Each one is a decision point in the code:

| reason | decision point |
|---|---|
| `restore` | planner state `Admitted` or `Restoring`: the lane's context is still being prepared |
| `lane_state` | another planner state that is not `Ready` |
| `cancelled` | the client is gone |
| `backpressure` | output backpressure: the request's event queue is full |
| `pool_deferred` | `pool_deferred`: KV pool pressure deferred the lane in an earlier step or stitch |
| `ikv_stage` | an `.ikv` stitch is staging on the background worker |
| `singleflight` | it follows another lane's prefill of the same prefix |
| `share` | planner: both classes waited, and the prefill-share credit picked the other class |
| `ceiling` | planner: both classes waited, and a lane of the other class at the bypass ceiling W forced it |
| `tick_policy` | planner: share 0, so decode runs until a prefiller reaches W |
| `budget` | planner: its class ran, but the step token budget or block slots filled first |
| `prefill_cap` | planner: its class ran, but the contended prefill cap (`INK_PREFILL_STEP_CAP`) filled first |
| `pool_exhausted` | planned, but its span blocks could not be allocated, so it was deferred |
| `dropped` | planned, but left out of the dispatch for another reason (a DSpark verify fallback) |

A span that fails (its blocks can never fit, or a failed allocation that is not deferred) fails its request before the step is noted. That request has left its lane, so it is not in `ready` for that step, and it does not appear as `dropped`.

With `INK_MIXED_STEPS=1` (off by default), a contended step may dispatch leading 1-token decode rows alongside prefill spans in one GPU step. When both classes survive block allocation, `kind` is `"mixed"` and each `disp` entry carries its per-lane class (`[lane, req, "decode"]` or `[lane, req, "prefill"]`, sourced from the dispatched slice so even a 1-token prefill tail is tagged `"prefill"`). Because both classes ran, no lane waits on `share`, `ceiling`, or `tick_policy`: unchosen decoders get `budget`, and unchosen prefillers get `prefill_cap` (when `INK_PREFILL_STEP_CAP` shortened prefill room) or `budget`. If `pool_exhausted` defers an entire class, `kind` and `disp` reflect the surviving class (`"decode"`, `"prefill"`, or `"none"` with homogeneous 2-element `disp` entries).

## Where the emitter runs, and which interval a skip explains

One scheduler loop iteration (`scheduler()` in `src/serve.rs`), in order:

1. Restores and stitches complete; the serve gate is evaluated for every lane (`restore` ... `ikv_stage`, then `singleflight`).
2. `begin_mono_us`: the planner runs (`step::plan`), and its `skip` reasons are fixed here.
3. Span blocks are allocated for the planned lanes. A lane that cannot get blocks is deferred (`pool_exhausted`).
4. `note_fairness` runs once for the step with what was actually dispatched. For each lane it applies the `response.sched` transition (`block`, `reopen_if_idle` then `dispatch`, or `skip`), which writes the `wait` lines. It then counts the step and stages the `step` line.
5. The command buffer is committed: `launch_mono_us`, and the `step` line is written.
6. The GPU step runs. On completion, `commit_prefill` or `commit_decode` opens each dispatched request's next wait (a `wait` line, `was: null`).

So a step's `wait` lines come just before its `step` line in `seq`, and the dispatch that closes a wait has `begin_mono_us <= mono_us <= launch_mono_us` of the step that ran it.

**A skip at step N explains the interval after the decision: `[begin_mono_us(N), begin_mono_us(N+1))`.** At `begin(N)` the planner decided the lane does not run in step N. The next chance is the next plan, so the lane waits through step N's host work, GPU time and completion, and the host work before plan N+1, for that reason. It does not explain the time before `begin(N)`.

A request's booked wait `[since, close]` divides like this:

- `[since, first begin after since)`: **before any decision.** The wait opened (usually at a commit, step 6) while no plan had yet considered the request. This is the host time between steps, or the rest of a step already in flight. No skip covers it, and it is reported as its own segment.
- `[begin(k), begin(k+1))` for each step k with the request in `skip`: that step's reason.
- `[begin(last), close]`: the step that dispatched it, from plan to dispatch (allocation and bookkeeping, a few µs).
- A gated request (`block`) has its wait closed at that step. The stretch while it stays gated is not booked in `response.sched`, but its step lines still list it in `skip` with the gate reason, so blocked time is also explained. `reopen_if_idle` opens a new wait when it is runnable again.

`sched_ms` is whole ms on the same origin as `mono_us`. For µs attribution, take the transition's `mono_us`. Use `sched_ms` to reconcile against `response.sched`.

## `wait` (every change to a request's open wait in `response.sched`)

This line is written inside the same `response.sched` transition that books the wait, under the same lock. It is written only when the open wait changed.

| field | meaning |
|---|---|
| `op` | the transition: `mark_runnable`, `reopen_if_idle`, `dispatch`, `block`, `commit_prefill`, `commit_decode`, `cancel`, `finish`, `seal` |
| `req` | request ordinal |
| `lane` | lane, or -1 before admission |
| `sched_ms` | the transition's time on the `response.sched` clock (ms) |
| `was` | the open wait before: `[phase, since_ms]` or `null` |
| `now` | the open wait after: `[phase, since_ms]` or `null` |

A `was` that closes or is replaced was booked from `since_ms` to `sched_ms`. With `cancel` it was censored. `phase` is `prefill`, `decode` or `queue`. To get exact waits with their causes, split each booked interval at the `step` lines in it (by `mono_us`). Every step in which the request's lane appears in `skip` gives the cause of the stretch up to that step.

## `idle`

`ev`: `begin` when the scheduler blocks with no lanes busy and nothing queued, `end` when work wakes it.

## `end` (last line, at scheduler exit or on SIGTERM/SIGINT)

`lines` is the number of lines numbered, this one included. `dropped` is how many of them were dropped: the buffer was over 32 MiB, or the writer queue was full. Coverage is complete when `dropped == 0` and the file holds `lines` lines with `seq` running from 0 to `lines - 1`. A missing `end` means the process died without one (SIGKILL, a crash, power loss). On SIGTERM or SIGINT, serve writes `end` and waits up to 2 s for the writer before the signal ends the process. With the trace on, the stop handler is armed even when `INK_METRICS_SNAPSHOT_SECS` is 0. `end` is written in one critical section with its count, so no line follows it and `lines == seq + 1`.

## Always on: `/health` `dispatch_waits`

`steps`, `no_dispatch_steps`, `ready`, `dispatched`, `skipped: {reason: count}`, summed over every step line above, whether or not the trace is on. `ready == dispatched + sum(skipped)`. With the trace on, `/health` also has `dispatch_trace_lines` and `dispatch_trace_dropped`.

## Wired fixture (real output)

`dispatch_trace_fixture_print` in `src/serve.rs` (`cargo test --bin inky dispatch_trace_fixture_print -- --ignored --nocapture`). It runs the scheduler's own pieces in the scheduler's order: `step::plan`, the serve gate, `note_fairness`, the `response.sched` transitions and `launch`. The workload is three constructed lanes and needs no GPU. A 3 ms sleep stands in for each step's host and GPU time. Its non-sleeping twin, `dispatch_trace_fixture_explains_every_skip_and_sums_to_response_sched`, asserts everything below. It is not the full `scheduler()` loop, which needs the Metal engine.

Lanes: 0 = request 11 (a 256-token prefill), 1 = request 12 (a decoder), 2 = request 13 (a 64-token prefill, the subject). The step budget is 64 tokens (one block), and the prefill share is 60%. Every step charges 1 ms.

- Step 1: the share owes prefill. Request 11 is ahead by lane order and takes the only block, so request 13 waits on `budget`.
- Step 2: the share now owes decode, so request 13 waits on `share`.
- Step 3: request 13 is dispatched.

```
{"t":"start","seq":0,"epoch_us":1796239278747995,"mono_us":1525,"v":1,"pid":98746,"lanes":3,"max_bypass":16,"prefill_share":60,"reasons":["restore","lane_state","cancelled","backpressure","pool_deferred","ikv_stage","singleflight","share","ceiling","tick_policy","budget","prefill_cap","pool_exhausted","dropped"]}
{"t":"wait","seq":1,"epoch_us":1796239278748628,"mono_us":2158,"op":"mark_runnable","req":11,"lane":0,"sched_ms":2,"was":null,"now":["prefill",2]}
{"t":"wait","seq":2,"epoch_us":1796239278748751,"mono_us":2281,"op":"mark_runnable","req":12,"lane":1,"sched_ms":2,"was":null,"now":["decode",2]}
{"t":"wait","seq":3,"epoch_us":1796239278748758,"mono_us":2288,"op":"mark_runnable","req":13,"lane":2,"sched_ms":2,"was":null,"now":["prefill",2]}
{"t":"wait","seq":4,"epoch_us":1796239278757050,"mono_us":10580,"op":"dispatch","req":11,"lane":0,"sched_ms":10,"was":["prefill",2],"now":null}
{"t":"step","seq":5,"epoch_us":1796239278757076,"mono_us":10606,"step":1,"kind":"prefill","begin_mono_us":10545,"ready":3,"disp":[[0,11]],"skip":[[1,12,"share"],[2,13,"budget"]],"launch_mono_us":10606}
{"t":"wait","seq":6,"epoch_us":1796239278768938,"mono_us":22468,"op":"commit_prefill","req":11,"lane":0,"sched_ms":22,"was":null,"now":["prefill",22]}
{"t":"wait","seq":7,"epoch_us":1796239278776954,"mono_us":30484,"op":"dispatch","req":12,"lane":1,"sched_ms":30,"was":["decode",2],"now":null}
{"t":"step","seq":8,"epoch_us":1796239278776969,"mono_us":30499,"step":2,"kind":"decode","begin_mono_us":30458,"ready":3,"disp":[[1,12]],"skip":[[0,11,"share"],[2,13,"share"]],"launch_mono_us":30499}
{"t":"wait","seq":9,"epoch_us":1796239278780931,"mono_us":34461,"op":"commit_decode","req":12,"lane":1,"sched_ms":34,"was":null,"now":["decode",34]}
{"t":"wait","seq":10,"epoch_us":1796239278785104,"mono_us":38634,"op":"dispatch","req":13,"lane":2,"sched_ms":38,"was":["prefill",2],"now":null}
{"t":"step","seq":11,"epoch_us":1796239278785129,"mono_us":38659,"step":3,"kind":"prefill","begin_mono_us":38595,"ready":3,"disp":[[2,13]],"skip":[[0,11,"budget"],[1,12,"share"]],"launch_mono_us":38658}
{"t":"wait","seq":12,"epoch_us":1796239278800209,"mono_us":53738,"op":"commit_prefill","req":13,"lane":2,"sched_ms":53,"was":null,"now":["decode",53]}
{"t":"wait","seq":13,"epoch_us":1796239278800243,"mono_us":53773,"op":"finish","req":13,"lane":2,"sched_ms":53,"was":["decode",53],"now":null}
{"t":"end","seq":14,"epoch_us":1796239278800307,"mono_us":53837,"lines":15,"dropped":0}
```

Terminal `response.sched` of request 13:

```
{"censored":0,"decode_skips":0,"decode_unscheduled_ms":0,"decode_wait_max_ms":0,"lane":2,"output_enqueued":0,"phase":2,"prefill_end":64,"prefill_pos":64,"prefill_short_nontail":0,"prefill_skips":2,"prefill_steps":1,"prefill_tokens_computed":64,"prefill_tokens_dispatched":64,"prefill_tokens_max":64,"prefill_tokens_mean":64.0,"prefill_tokens_min":64,"prefill_wait_max_ms":36,"queue_ms":1,"req":13,"runnable_unscheduled_ms":36,"t_dispatch_ms":38,"t_output_ms":null,"t_runnable_ms":2,"t_terminal_ms":53}
```

Reconciliation: request 13's wait lines book `prefill` from 2 to 38 (`dispatch`, seq 10), which is 36 ms, equal to `runnable_unscheduled_ms` 36. They book `decode` from 53 to 53, which is 0, equal to `decode_unscheduled_ms` 0. `prefill_skips` is 2, matching the two step lines that list it in `skip`. Attribution on the trace clock:

- `[2288, 10545)` µs: before any decision.
- `[10545, 30458)`: `budget` (step 1).
- `[30458, 38595)`: `share` (step 2).
- `[38595, 38634]`: plan to dispatch in step 3.

## `idle` sample

```
{"t":"idle","seq":1,"epoch_us":1796238410144635,"mono_us":823,"ev":"begin"}
{"t":"idle","seq":2,"epoch_us":1796238410144639,"mono_us":827,"ev":"end"}
```
