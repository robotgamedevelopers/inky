# inky roadmap

inky serves Inkling 2 Mini to many coding-agent tasks at once from one process on one Apple silicon machine. The design is in [DESIGN.md](DESIGN.md). The work is built bottom up, one layer at a time: a layer's gates are green before the next layer starts, and nothing in "After the first build" starts before layer 8. At Glenn's direction (2026-11-23) the server (layer 5) was built ahead of the block cache and scheduler, so inky can serve as a provider now; layers 3 and 4 follow underneath it.

<!-- The tables between the nova-work markers are generated from roadmap.sexp by nova-roadmap: edit the data and run `nova-roadmap render`. Everything else on this page is written by hand. -->

## v3.0.5 experiments

Measure Flash and Pro independently by correctly solved cards per wall-clock hour. Start Flash from the v3.0.4 preset on the frozen Fast 24. Compare guided decode with prompt lookup at the stock window, recording actual verifier dispatches and individual pass changes. Test any winning change on Easy 100. Set a separate matched Pro baseline before changing its context, effort, or feature defaults.

## v3.0.6 candidates

These experiments follow the v3.0.5 release decision. The score for a Flash change is verified solves per wall-clock hour on frozen cards. The AMD observations below come from [lbotinelly’s Inkling SoG experiments](https://lbotinelly.github.io/inkling-SoG-ROCm/docs/story.html).

| Candidate | First experiment on Inky |
| --- | --- |
| Workload-aware speculation | Separate prompt lookup and neural drafting. Measure proposed and accepted tokens, verifier work, populated context and active lanes, including the final few cards. Test an opt-in choice of draft window or speculation policy against the same binary with a fixed policy. Keep target attention and the solver deadline fixed. The AMD draft-window sweep showed a crossover with context length. [Measurements](https://github.com/lbotinelly/inkling-SoG-ROCm/blob/1788e40b699f2179001b17b808d960594e09ab06/results/frontier_makdok_levers_win.json) |
| Warm prefix reuse | Compare fresh and prewarmed runs on the same engine with identical prompt bytes and cache scope. Start with Inky’s existing retained checkpoints and the v3.0.5 cold-prefix experiment. Count real rows reused, include preparation or restore time where applicable, and identify the last card to finish. Report the costs of first use and repeated use separately. [Warm RAM and cold measurements](https://github.com/lbotinelly/inkling-SoG-ROCm/blob/1788e40b699f2179001b17b808d960594e09ab06/results/demo_vanilla_vs_kitted_character_v2_win.json) |
| Quality screen for lossy changes | Compare token IDs, including special tokens, at identical input prefixes. Screen long generations for sustained repetition and compare alerts on known loops and successful cards. Use the screen before Fast 24. Native card grades determine promotion. The AMD ten-layer cache-drop trial sped up a short decode and passed retrieval before looping on longer output. [Incident report](https://github.com/lbotinelly/inkling-SoG-ROCm/blob/1788e40b699f2179001b17b808d960594e09ab06/docs/lessons-learned.md#ll-13-unselective-10-swa-kv-drop-fails-parity-and-triggers-prose-looping) |

## After the v3.0.6 Flash sweep

Candidates for future v3.0.x point releases, in priority order. Johnny reviewed request delivery and Aurora reviewed cold-prefix reuse at `e9024e1b`.

1. **Distinguish a stalled write from a client disconnect.** Record when the cumulative 15-second write budget expires. Exercise a slow reader, a disconnected peer and a response deadline on both HTTP APIs. Check the recorded cause and lane release for each. Existing sweep cancellations have ambiguous causes.
2. **Honor the response deadline during admission.** With every lane occupied, use a fake clock to expire each timer first. A response deadline should remove the queued request and record `response_timeout`. A queue timeout should preserve HTTP 429 and its retry guidance. Cover streaming and nonstreaming requests.
3. **Verify cold-prefix restore on Metal.** On M5, compare next-token logits at the same position after a follower restores the producer’s checkpoint and after ordinary prefill. Exercise producer cancellation and checkpoint eviction to verify ordinary prefill resumes correctly. Keep cold-prefix opt-in pending parity and a measured benefit.
4. **Measure the incremental benefit of cold-prefix reuse.** After parity passes, run the same frozen cards with cold-prefix off and on, holding ordinary caching, initial cache state, binary and lane width fixed. Record full-width throughput and verified solves per wall-clock hour including the final card. Reused rows alone cannot establish the saving.
5. **Use the sweep to choose the next speed change.** Replay a representative solver deadline and a matched passing card from the pinned run. Measure time in admission, prefill, decode and delivery before selecting an optimization. Validate it on the frozen panel with unchanged output and report both full-width speed and verified solves per hour.

## Release audit and pending pull requests

The November 24, 2026 audit covers v0.2.2 at `be82ef3` and the six pull requests open at review. The tables track repairs against their intended branches. A check marks a verified baseline result or a landed fix. The source data records the observed behavior, evidence and outstanding qualification for each row.

Johnny Grok's read of that release, written up on 2026-11-25 against main at `d6778fe`, added the rows that were still open after those tables: the 4096 decode reserve, the pool-deferred stall, the agreement and dispatch sentences, the dirty-range test, the shared `count_tokens` pool, and the `ci.sh` sabotage pipelines. The LoopCD lane row already on this page now also records the two tanh paths.

Rowan Claude's audit of the same release at `be82ef3` used 45 blind readers on two models, and separate skeptics checked every finding; 336 findings held. Re-checked on 2026-11-25 against main at `21966b0`, 13 of them were already fixed there and 80 were already tracked by the tables in this section. The six tables under "Rowan's audit" below add the rest, and 8 layer rows that the audit found unproven are set back to not done.

### Cache, admission and scheduler models

<!-- nova-work:audit-cache:start -->

| feature | done |
|---|:---:|
| P1 — Keep SSD checkpoint identities unique across restarts and concurrent opens ([#78](https://github.com/robotgamedevelopers/inky/pull/78)) | ✅ |
| P1 — Charge newly pinned Full and Window blocks before admitting a warm match ([#79](https://github.com/robotgamedevelopers/inky/pull/79)) | ✅ |
| Apply physical KV row limits before accepting the request and size prefill spans to the Window pool ([#79](https://github.com/robotgamedevelopers/inky/pull/79)) | ✅ |
| Reserve every distinct suffix with the lane that will prefill it ([#79](https://github.com/robotgamedevelopers/inky/pull/79)) | ✅ |
| P1 — Restore a long checkpoint and safely prefill a different continuation ([#78](https://github.com/robotgamedevelopers/inky/pull/78)) | ✅ |
| Limit recovery cleanup to temporary files generated by Inky ([#78](https://github.com/robotgamedevelopers/inky/pull/78)) | ✅ |
| Retain disk charges until deletion succeeds or absence is confirmed ([#78](https://github.com/robotgamedevelopers/inky/pull/78)) | ✅ |
| Reserve restore destinations and bound temporary KV memory ([#78](https://github.com/robotgamedevelopers/inky/pull/78)) | ✅ |
| Measure cold SSD restore latency and keep unrelated decoding responsive ([#112](https://github.com/robotgamedevelopers/inky/pull/112)) | ✅ |
| Bound prefix metadata by peak occupancy and preserve stale-handle rejection ([#78](https://github.com/robotgamedevelopers/inky/pull/78)) | ✅ |
| Visit each expired window block once per lane ([#78](https://github.com/robotgamedevelopers/inky/pull/78)) | ✅ |
| Replay live scheduler burst and preemption decisions against their own specification ([#87](https://github.com/robotgamedevelopers/inky/pull/87)) | ✅ |
| Replay live paged-cache ownership through binds, releases, SSD restore and rollback ([#124](https://github.com/robotgamedevelopers/inky/pull/124)) | ✅ |
| Require a nonempty layout-model run on hosts without zsh ([#87](https://github.com/robotgamedevelopers/inky/pull/87)) | ✅ |
| Run a tractable branching PrefixTree model and account for every scheduled check ([#87](https://github.com/robotgamedevelopers/inky/pull/87)) | ✅ |
| Model per-node pins separately from validity of a complete matched path ([#87](https://github.com/robotgamedevelopers/inky/pull/87)) | ✅ |
| Compare SSD-restored and cold generation on an M5 across eviction, restart and branching ([#78](https://github.com/robotgamedevelopers/inky/pull/78), [#112](https://github.com/robotgamedevelopers/inky/pull/112)) | ✅ |
| Reserve each request's real reply budget, or state the 4096 decode cap and the remaining livelock failure | ✅ |
| Wake a pool-deferred lane when the holder can make progress, including before the first window prune ([#112](https://github.com/robotgamedevelopers/inky/pull/112)) | ✅ |
| complete | 100% |

[Source data](roadmap.sexp)

<!-- nova-work:audit-cache:end -->

### Inference, model conversion and tokenization

<!-- nova-work:audit-engine:start -->

| feature | done |
|---|:---:|
| Allow Q8 attention in debug decoding ([#74](https://github.com/robotgamedevelopers/inky/pull/74)) | ✅ |
| Keep assistant text parts separate in the model prompt ([#90](https://github.com/robotgamedevelopers/inky/pull/90)) | ✅ |
| Require complete source and destination tensors ([#74](https://github.com/robotgamedevelopers/inky/pull/74)) | ✅ |
| Preserve the previous model if conversion fails ([#74](https://github.com/robotgamedevelopers/inky/pull/74)) | ✅ |
| Reject nonfinite weights and handle zero reference rows ([#74](https://github.com/robotgamedevelopers/inky/pull/74)) | ✅ |
| Reject unrecognized expert row layouts ([#74](https://github.com/robotgamedevelopers/inky/pull/74)) | ✅ |
| Record the pinned tokenizer and GGUF geometry controls | ✅ |
| Isolate LoopCD transforms by sampling lane ([#86](https://github.com/robotgamedevelopers/inky/pull/86)) | ✅ |
| Apply LoopCD to the first output token ([#86](https://github.com/robotgamedevelopers/inky/pull/86)) | ✅ |
| Propagate nonfinite GPU sampling rows as job errors ([#86](https://github.com/robotgamedevelopers/inky/pull/86)) | ✅ |
| Match CPU sampling at very small positive temperatures ([#86](https://github.com/robotgamedevelopers/inky/pull/86)) | ✅ |
| Check every CLI Metal step before accepting its result ([#83](https://github.com/robotgamedevelopers/inky/pull/83)) | ✅ |
| Preserve valid CLI output after malformed bytes ([#83](https://github.com/robotgamedevelopers/inky/pull/83)) | ✅ |
| Use identical top-k tie handling in direct and draft sampling ([#86](https://github.com/robotgamedevelopers/inky/pull/86)) | ✅ |
| Record fused routing agreement with the original kernels | ✅ |
| Record batched attention and dry-pass state agreement | ✅ |
| Record the 32-lane dispatch-count comparison | ✅ |
| Keep disk and resident attention reductions aligned across staging resizes ([#83](https://github.com/robotgamedevelopers/inky/pull/83)) | ✅ |
| Make the published agreement sentences match the CI gate, and fail inky check on an argmax miss ([#110](https://github.com/robotgamedevelopers/inky/pull/110)) | ✅ |
| Name both decode-dispatch counters in the v0.2.2 note ([#110](https://github.com/robotgamedevelopers/inky/pull/110)) | ✅ |
| Tie the 63/64 dirty-range claim to a real decode step ([#110](https://github.com/robotgamedevelopers/inky/pull/110)) | ✅ |
| complete | 100% |

[Source data](roadmap.sexp)

<!-- nova-work:audit-engine:end -->

### Serving API, fleet tools and release qualification

<!-- nova-work:audit-operations:start -->

| feature | done |
|---|:---:|
| P1 — Isolate model-edited Go during fleet checks ([#82](https://github.com/robotgamedevelopers/inky/pull/82)) | ✅ |
| P1 — Require successful CI on the tagged commit before publication ([#75](https://github.com/robotgamedevelopers/inky/pull/75)) | ✅ |
| Preserve caller files when creating a card workspace ([#82](https://github.com/robotgamedevelopers/inky/pull/82)) | ✅ |
| Require successful tools and independent fleet acceptance tests ([#82](https://github.com/robotgamedevelopers/inky/pull/82)) | ✅ |
| Require an endpoint for a live fleet verdict ([#82](https://github.com/robotgamedevelopers/inky/pull/82)) | ✅ |
| Repeat the live fleet card with the corrected verifier ([#113](https://github.com/robotgamedevelopers/inky/pull/113)) | ✅ |
| Apply the machine profile before clamping serving lanes ([#91](https://github.com/robotgamedevelopers/inky/pull/91)) | ✅ |
| Compute first-token percentiles from observable streamed output ([#91](https://github.com/robotgamedevelopers/inky/pull/91)) | ✅ |
| Separate sampled process footprint from the admission estimate ([#91](https://github.com/robotgamedevelopers/inky/pull/91)) | ✅ |
| Repeat the M5 Max lane sweep with corrected measurements | ✅ |
| Replay both retained recording segments ([#91](https://github.com/robotgamedevelopers/inky/pull/91)) | ✅ |
| Keep unrelated anonymous requests separate across restarts ([#91](https://github.com/robotgamedevelopers/inky/pull/91)) | ✅ |
| Enforce recording byte limits on individual rows ([#91](https://github.com/robotgamedevelopers/inky/pull/91)) | ✅ |
| Stop lane recommendations at a failing measured rung ([#91](https://github.com/robotgamedevelopers/inky/pull/91)) | ✅ |
| Reject negative replay durations before sending traffic ([#91](https://github.com/robotgamedevelopers/inky/pull/91)) | ✅ |
| Validate actual replies and terminal usage before crediting a turn ([#91](https://github.com/robotgamedevelopers/inky/pull/91)) | ✅ |
| Prove the storm reached each target disconnect phase ([#85](https://github.com/robotgamedevelopers/inky/pull/85), [#118](https://github.com/robotgamedevelopers/inky/pull/118)) | ✅ |
| Pass spill settings to the server and prove spill activity ([#85](https://github.com/robotgamedevelopers/inky/pull/85), [#118](https://github.com/robotgamedevelopers/inky/pull/118)) | ✅ |
| Verify the server had active work at the crash point ([#85](https://github.com/robotgamedevelopers/inky/pull/85), [#118](https://github.com/robotgamedevelopers/inky/pull/118)) | ✅ |
| Require valid steady-state health, memory and disk measurements ([#85](https://github.com/robotgamedevelopers/inky/pull/85), [#118](https://github.com/robotgamedevelopers/inky/pull/118)) | ✅ |
| Print effective workload settings in soak receipts ([#85](https://github.com/robotgamedevelopers/inky/pull/85), [#118](https://github.com/robotgamedevelopers/inky/pull/118)) | ✅ |
| Repeat corrected spill, disconnect and crash qualifications on hardware ([#118](https://github.com/robotgamedevelopers/inky/pull/118)) | ✅ |
| Complete the multi-day real-load stability run | ❌ |
| Honor or explicitly reject unsupported tool choices ([#90](https://github.com/robotgamedevelopers/inky/pull/90)) | ✅ |
| Honor or explicitly reject custom generation boundaries ([#90](https://github.com/robotgamedevelopers/inky/pull/90)) | ✅ |
| Keep Chat tool identities unique and resolve old history locally ([#90](https://github.com/robotgamedevelopers/inky/pull/90)) | ✅ |
| Preserve Messages block order through streaming, buffering and replayed history ([#90](https://github.com/robotgamedevelopers/inky/pull/90)) | ✅ |
| Finalize recording after response delivery ([#90](https://github.com/robotgamedevelopers/inky/pull/90)) | ✅ |
| Bound simultaneous authenticated body reads and decoding ([#90](https://github.com/robotgamedevelopers/inky/pull/90)) | ✅ |
| Enforce a wall-clock deadline throughout body ingestion ([#90](https://github.com/robotgamedevelopers/inky/pull/90)) | ✅ |
| Run servecheck units and verify live negative controls ([#75](https://github.com/robotgamedevelopers/inky/pull/75)) | ✅ |
| Prove queue occupancy, rejection and recovery with finite overlapping streams ([#75](https://github.com/robotgamedevelopers/inky/pull/75)) | ✅ |
| Give each M5 serving probe a deadline within the CI suite budget ([#75](https://github.com/robotgamedevelopers/inky/pull/75)) | ✅ |
| Include Rust integration tests in hosted debug CI ([#75](https://github.com/robotgamedevelopers/inky/pull/75)) | ✅ |
| Read the full range of recorder-supported JSONL rows ([#91](https://github.com/robotgamedevelopers/inky/pull/91)) | ✅ |
| Represent generation and delivery outcomes independently ([#90](https://github.com/robotgamedevelopers/inky/pull/90)) | ✅ |
| Keep count_tokens from filling the generation preprocess pool | ✅ |
| Fail ci.sh sabotage probes on the command status, not only on grep ([#110](https://github.com/robotgamedevelopers/inky/pull/110)) | ✅ |
| complete | 97% |

[Source data](roadmap.sexp)

<!-- nova-work:audit-operations:end -->

### Integration decisions for the six audited pull requests

<!-- nova-work:audit-prs:start -->

| feature | done |
|---|:---:|
| PR #37 — Port fixed-split attention to current main ([#88](https://github.com/robotgamedevelopers/inky/pull/88)) | ✅ |
| PR #60 — Qualify chip goldens on integrated arithmetic | ✅ |
| PR #42 — Port speculative scheduler verification ([#80](https://github.com/robotgamedevelopers/inky/pull/80)) | ✅ |
| PR #51 — Port CI scheduling while retaining main gates | ✅ |
| PR #51 — Make TLA coverage inventory prove execution ([#89](https://github.com/robotgamedevelopers/inky/pull/89)) | ✅ |
| PR #53 — Extract and qualify fold changes | ✅ |
| PR #76 — Review and qualify GPU completion checks ([#76](https://github.com/robotgamedevelopers/inky/pull/76)) | ✅ |
| PR #59 — Port private sliding-window scratch isolation ([#81](https://github.com/robotgamedevelopers/inky/pull/81)) | ✅ |
| complete | 100% |

[Source data](roadmap.sexp)

<!-- nova-work:audit-prs:end -->

### Reconciliation of the 23 earlier findings

<!-- nova-work:audit-prior:start -->

| feature | done |
|---|:---:|
| Preserve the prompt window across decode writes | ✅ |
| Protect the helper socket and verify removal and recovery | ✅ |
| Validate GGUF extents, vocabulary and reference tokens | ✅ |
| Require finite KL and full reference position counts | ✅ |
| Reject unusable keys and bound HTTP framing | ✅ |
| Check Metal completion and supported decode shapes | ✅ |
| Release cancelled work and bound stalled output | ✅ |
| Validate token budgets and continue after damaged UTF-8 | ✅ |
| Bound preprocessing before prompt rendering | ✅ |
| Document the lane-dependent preprocessing limit ([#91](https://github.com/robotgamedevelopers/inky/pull/91)) | ✅ |
| Require successful streamed workloads and valid load rates | ✅ |
| Enforce supported context sizes and correct CLI turn accounting | ✅ |
| Reacquire the memory reservation after the helper restarts ([#84](https://github.com/robotgamedevelopers/inky/pull/84)) | ✅ |
| Isolate the retained-window cold reference from the warm cache ([#84](https://github.com/robotgamedevelopers/inky/pull/84)) | ✅ |
| complete | 100% |

[Source data](roadmap.sexp)

<!-- nova-work:audit-prior:end -->

### Release verification and test coverage

<!-- nova-work:audit-checks:start -->

| feature | done |
|---|:---:|
| Verify the published v0.2.2 source and release assets | ✅ |
| Run the released Rust and Go suites | ✅ |
| Verify M5 Max and Pro reference agreement and chip goldens | ✅ |
| Check the published binary and the three-turn RAM cache on M5 Pro | ✅ |
| Replay shipped model traces and their negative controls | ✅ |
| Run helper socket tests independently of checkout path length ([#84](https://github.com/robotgamedevelopers/inky/pull/84)) | ✅ |
| Isolate the helper socket test from concurrent recorder tests ([#91](https://github.com/robotgamedevelopers/inky/pull/91)) | ✅ |
| complete | 100% |

[Source data](roadmap.sexp)

<!-- nova-work:audit-checks:end -->

### Rowan's audit: serving defects

Defects in the server, the root helper, the CLI and the tools that are still open on main.

<!-- nova-work:audit-serve:start -->

| feature | done |
|---|:---:|
| Each peer has a connection cap, and the entire request upload has a deadline ([#100](https://github.com/robotgamedevelopers/inky/pull/100)) | ✅ |
| count_tokens limits request bytes and rendered tokens and uses its own preprocessing permit ([#100](https://github.com/robotgamedevelopers/inky/pull/100)) | ✅ |
| Admission checks shared prefixes in time linear in the prefilling lanes, with no all-pairs rescans while the GPU waits ([#112](https://github.com/robotgamedevelopers/inky/pull/112)) | ✅ |
| inky serve refuses a bind address that is neither loopback nor private, so the binding rule the server and fleet rows state holds ([#111](https://github.com/robotgamedevelopers/inky/pull/111)) | ✅ |
| The recorder queue is bounded in bytes and holds no copy of refused requests ([#111](https://github.com/robotgamedevelopers/inky/pull/111)) | ✅ |
| The fleet script records card traffic only when asked, into a directory git ignores ([#109](https://github.com/robotgamedevelopers/inky/pull/109)) | ✅ |
| inky serve refuses to start when its K/V budget cannot hold one request at the pool's hard floor ([#111](https://github.com/robotgamedevelopers/inky/pull/111)) | ✅ |
| The saved-limit record survives a clock step, so a helper restart always restores the limit it found ([#109](https://github.com/robotgamedevelopers/inky/pull/109)) | ✅ |
| An unkeyed loopback server checks Host, Origin and Content-Type, so a web page in a local browser cannot drive it ([#111](https://github.com/robotgamedevelopers/inky/pull/111)) | ✅ |
| A streaming client that reads too slowly is cut off by a total write deadline and frees its lane ([#111](https://github.com/robotgamedevelopers/inky/pull/111)) | ✅ |
| The accept loop backs off and logs on errors, and the connection cap sits below the descriptor limit ([#109](https://github.com/robotgamedevelopers/inky/pull/109)) | ✅ |
| An allocation that eviction cannot satisfy fails without emptying the cache, and a rolled-back span leaves the cache as it was ([#112](https://github.com/robotgamedevelopers/inky/pull/112)) | ✅ |
| complete | 100% |

[Source data](roadmap.sexp)

<!-- nova-work:audit-serve:end -->

### Rowan's audit: models and trace checks

TLA+ models, trace checks and layout models that do not yet reach the code `inky serve` runs, or that cannot fail as written.

<!-- nova-work:audit-models:start -->

| feature | done |
|---|:---:|
| Replay ServeBlockCache start-point retention, window holds and pruning against the StartTails rules | ✅ |
| Replay and mutate the EntryTree path used by serve, including handle refresh and pruning | ✅ |
| The trace-gate mutants are planted in code inky serve computes with, and each turns its gate red ([#124](https://github.com/robotgamedevelopers/inky/pull/124)) | ✅ |
| The models keep the window rule the server prunes by, and the WindowOffByOne witness reports a real off-by-one ([#114](https://github.com/robotgamedevelopers/inky/pull/114)) | ✅ |
| CacheScheduler models spans that cross block boundaries, as every production prefill chunk does ([#114](https://github.com/robotgamedevelopers/inky/pull/114)) | ✅ |
| CacheScheduler models a start point's recurrent state with its own tier and budget, so StartPointsKept can fail ([#114](https://github.com/robotgamedevelopers/inky/pull/114)) | ✅ |
| The model and the scheduler twin never seal decode-written blocks or keep start points on them, as decision 4 says ([#114](https://github.com/robotgamedevelopers/inky/pull/114)) | ✅ |
| BypassBoundHolds counts pass-overs with an independent ghost counter and is checked at a bypass bound above 1 ([#114](https://github.com/robotgamedevelopers/inky/pull/114)) | ✅ |
| BuildStep waits for an in-flight cold writeback in the model as in the code, so the block keeps its I/O protection ([#114](https://github.com/robotgamedevelopers/inky/pull/114)) | ✅ |
| ColdBlocksSpillable states a spillability condition that a model which never spills would fail ([#114](https://github.com/robotgamedevelopers/inky/pull/114)) | ✅ |
| The in-block address arithmetic the Metal kernels run is bound to the InBlock model by trace or test ([#114](https://github.com/robotgamedevelopers/inky/pull/114)) | ✅ |
| Trace replay checks each step's named action and arguments, so a step that changes nothing is refused ([#114](https://github.com/robotgamedevelopers/inky/pull/114)) | ✅ |
| The kv-disk tier, the sliding-window ring and prefill scratch, rollback_verify and VecAlloc each have a state or layout model ([#114](https://github.com/robotgamedevelopers/inky/pull/114)) | ✅ |
| BlockedSlab slot reuse, stride growth and the packed block-table upload have a layout model run at capacity 3 or 4 ([#114](https://github.com/robotgamedevelopers/inky/pull/114)) | ✅ |
| The slab-packed GPU block-table word has a layout model and a multi-slab test of packing, shader decode and bind order ([#114](https://github.com/robotgamedevelopers/inky/pull/114)) | ✅ |
| complete | 100% |

[Source data](roadmap.sexp)

<!-- nova-work:audit-models:end -->

### Rowan's audit: gates and tests

Gates that do not run, that test a different path from the one served, or that pass without checking what they claim.

<!-- nova-work:audit-gates:start -->

| feature | done |
|---|:---:|
| Lanes in inky serve pass through Queued, Admitted and Restoring, and the Layer 4 rows cite tests of the serving path | ✅ |
| A GPU gate runs LoopCD, the dry weak pass, k_loopcd_blend and a mixed-omega batch, with a planted-bug control ([#86](https://github.com/robotgamedevelopers/inky/pull/86), [#106](https://github.com/robotgamedevelopers/inky/pull/106), [#110](https://github.com/robotgamedevelopers/inky/pull/110)) | ✅ |
| The replay set is real fleet card traffic, and the lane-count knee is derived from it | ✅ |
| Batch-invariance gates run the blocked kernels inky serve uses, past 17 lanes, past 1024 positions and at full-size spans ([#110](https://github.com/robotgamedevelopers/inky/pull/110)) | ✅ |
| servecheck's negative controls plant a fault in the server, so each one shows a probe going red on a real server bug ([#109](https://github.com/robotgamedevelopers/inky/pull/109)) | ✅ |
| The poisoned-slot gate checks poisoned and saved slots after each step, catching stray writes as well as reads ([#110](https://github.com/robotgamedevelopers/inky/pull/110)) | ✅ |
| Tests drive the serve connection handler with chunked, oversized, unauthenticated, slow and over-cap requests ([#111](https://github.com/robotgamedevelopers/inky/pull/111)) | ✅ |
| Admission and handler unit tests run on an injected clock, with no sleeps or wall-clock assertions ([#111](https://github.com/robotgamedevelopers/inky/pull/111)) | ✅ |
| The full-disk and kill steps read the record files back and fail on a torn line ([#111](https://github.com/robotgamedevelopers/inky/pull/111)) | ✅ |
| The soak and fault gates run in a blocking nightly, and the soak fails on 429s under capacity and on a wired limit that never moved | ✅ |
| Every GPU gate in ci.sh has a planted-bug control that CI requires to fail ([#113](https://github.com/robotgamedevelopers/inky/pull/113)) | ✅ |
| complete | 100% |

[Source data](roadmap.sexp)

<!-- nova-work:audit-gates:end -->

### Rowan's audit: CI, release and repository

The self-hosted runner, branch protection, per-pull-request CI time and the nightly gates.

<!-- nova-work:audit-ci:start -->

| feature | done |
|---|:---:|
| The self-hosted M5 runner runs only reviewed code from trusted triggers, as a dedicated unprivileged user | ❌ |
| main is protected by a ruleset: changes land by pull request with cpu, go and m5 green against current main | ✅ |
| Settle the dead-code candidates that are not certain: held for open pull requests, stale attributes and test-only groups ([#124](https://github.com/robotgamedevelopers/inky/pull/124)) | ✅ |
| Remove decode_overwrites_prompt and its unit test ([#118](https://github.com/robotgamedevelopers/inky/pull/118)) | ✅ |
| Remove record::card_id_from_headers and the test lines that call it ([#118](https://github.com/robotgamedevelopers/inky/pull/118)) | ✅ |
| Remove Recorder::with_capacity ([#118](https://github.com/robotgamedevelopers/inky/pull/118)) | ✅ |
| Remove Lane::is_blocked ([#118](https://github.com/robotgamedevelopers/inky/pull/118)) | ✅ |
| Remove Lane::fill_block and Lane::attn_key_offset ([#118](https://github.com/robotgamedevelopers/inky/pull/118)) | ✅ |
| Remove the method Engine::per_lane_worst_case_bytes ([#118](https://github.com/robotgamedevelopers/inky/pull/118)) | ✅ |
| Remove SealedId::index ([#118](https://github.com/robotgamedevelopers/inky/pull/118)) | ✅ |
| Remove BlockPool::zero_slot ([#118](https://github.com/robotgamedevelopers/inky/pull/118)) | ✅ |
| Remove the accessor KeyAddr::kvb ([#118](https://github.com/robotgamedevelopers/inky/pull/118)) | ✅ |
| Remove BlockKind::position_bytes and BlockPool::append with their test ([#118](https://github.com/robotgamedevelopers/inky/pull/118)) | ✅ |
| Remove poolgate::slot_region and its test ([#118](https://github.com/robotgamedevelopers/inky/pull/118)) | ✅ |
| Remove Layer2::candidate_label ([#118](https://github.com/robotgamedevelopers/inky/pull/118)) | ✅ |
| Remove spill::BLOCK_POSITIONS, spill::WINDOW_STRIDE and SpillBlockKind::default_stride ([#118](https://github.com/robotgamedevelopers/inky/pull/118)) | ✅ |
| Remove the getter SpillStore::max_bytes ([#118](https://github.com/robotgamedevelopers/inky/pull/118)) | ✅ |
| Remove ServeBlockCache::set_spill_store and spill_store_mut ([#118](https://github.com/robotgamedevelopers/inky/pull/118)) | ✅ |
| Nightly runs and blocks on every slow gate the roadmap cites: temp1, soak faults, the live fleet card, wide batches and all sabotages | ✅ |
| The per-pull-request Go job runs unit tests with no sockets, sleeps or child processes, inside the time budget ([#109](https://github.com/robotgamedevelopers/inky/pull/109)) | ✅ |
| The cache trace checker's mutant builds and TLC runs leave the per-pull-request job or fit its one-minute budget ([#123](https://github.com/robotgamedevelopers/inky/pull/123)) | ✅ |
| complete | 95% |

[Source data](roadmap.sexp)

<!-- nova-work:audit-ci:end -->

### Rowan's audit: docs that disagree with the code

One row per document, or per section of a large one, covering every finding about it.

<!-- nova-work:audit-docs:start -->

| feature | done |
|---|:---:|
| DESIGN.md and the roadmap state the start-point stride and step building the server runs, one policy the model and gates share ([#113](https://github.com/robotgamedevelopers/inky/pull/113)) | ✅ |
| DESIGN.md's status line and layer table agree with the roadmap, and DSPARK.md cites current line numbers ([#113](https://github.com/robotgamedevelopers/inky/pull/113)) | ✅ |
| tests/ci.sh and DESIGN.md describe what the long-prompt agreement check compares ([#113](https://github.com/robotgamedevelopers/inky/pull/113)) | ✅ |
| DESIGN.md, memd.rs and MemMode.tla say what the code does when the machine sleeps ([#119](https://github.com/robotgamedevelopers/inky/pull/119)) | ✅ |
| docs/README.md documents the engine environment variables that change serving ([#119](https://github.com/robotgamedevelopers/inky/pull/119)) | ✅ |
| Roadmap evidence names files and functions that exist on the path serve runs, and row states match the code ([#125](https://github.com/robotgamedevelopers/inky/pull/125)) | ✅ |
| Release notes and the serve.rs header describe the cross-card reuse and lane states the code has ([#119](https://github.com/robotgamedevelopers/inky/pull/119)) | ✅ |
| LoopCD has a roadmap row, a design section and serve documentation ([#86](https://github.com/robotgamedevelopers/inky/pull/86), [#124](https://github.com/robotgamedevelopers/inky/pull/124)) | ✅ |
| specs/README.md, RESULTS.md and CACHE_SCHEDULER.md describe the models and runs CI has, PrefixTree and the 429 rule included ([#117](https://github.com/robotgamedevelopers/inky/pull/117)) | ✅ |
| Code comments in blocks.rs, prefix.rs, engine.rs, main.rs, poolgate.rs and serve.rs describe what is wired today ([#119](https://github.com/robotgamedevelopers/inky/pull/119)) | ✅ |
| complete | 100% |

[Source data](roadmap.sexp)

<!-- nova-work:audit-docs:end -->

### Rowan's audit: smaller defects

The remaining low findings, grouped so that one small change set can close each row.

<!-- nova-work:audit-small:start -->

| feature | done |
|---|:---:|
| Release tags are protected, the crates.io publish fails loudly without its token, and the token is scoped to release tags ([#123](https://github.com/robotgamedevelopers/inky/pull/123)) | ✅ |
| Merged branches are deleted, open fix branches land or close, and no run on main is cancelled without a verdict | ✅ |
| Every workflow pins actions by SHA and the Rust toolchain by version, and builds with --locked ([#113](https://github.com/robotgamedevelopers/inky/pull/113)) | ✅ |
| CI test steps fail on zero matched tests, and every ignored test runs in a tier or is ledgered ([#119](https://github.com/robotgamedevelopers/inky/pull/119)) | ✅ |
| A job with no M5 runner online fails with a message instead of waiting in the queue ([#123](https://github.com/robotgamedevelopers/inky/pull/123)) | ✅ |
| The fleet script's lane, effort and queue defaults are the ones the lane sweep measured ([#91](https://github.com/robotgamedevelopers/inky/pull/91)) | ✅ |
| The public repository holds no host inventory, network addresses, firewall state, account paths or secret-store layout ([#119](https://github.com/robotgamedevelopers/inky/pull/119)) | ✅ |
| The default tuning budget cannot underflow on a small or unreadable memory size ([#91](https://github.com/robotgamedevelopers/inky/pull/91), [#118](https://github.com/robotgamedevelopers/inky/pull/118)) | ✅ |
| PoisonGate.tla is bound by trace to poolgate, with take, share and release inside the poisoned phase ([#117](https://github.com/robotgamedevelopers/inky/pull/117)) | ✅ |
| The scheduler twin's walks assert drain, reach the disk tier and check invariants, and cancel during restore is modelled ([#117](https://github.com/robotgamedevelopers/inky/pull/117)) | ✅ |
| Trace checkers pin each mutant to the property it names and require every action, spill and restore to appear ([#117](https://github.com/robotgamedevelopers/inky/pull/117)) | ✅ |
| BlockLayout and SpanPins invariants can fail in a healthy run, and each has a witness ([#117](https://github.com/robotgamedevelopers/inky/pull/117)) | ✅ |
| Model bounds hold two blocks, two window slots and two live start points, so the rules they check are exercised ([#117](https://github.com/robotgamedevelopers/inky/pull/117)) | ✅ |
| Every checked property, MemMode liveness included, has a reversed witness that reports that property ([#117](https://github.com/robotgamedevelopers/inky/pull/117)) | ✅ |
| CacheScheduler bounds, invariants and action properties can each fail, and least-recently-used order is visible to the trace ([#117](https://github.com/robotgamedevelopers/inky/pull/117)) | ✅ |
| PrefixTree's bounds tell Full from Window and deepest from shallowest, and its trace cannot pass by its seed alone ([#124](https://github.com/robotgamedevelopers/inky/pull/124)) | ✅ |
| The cache trace walk and parser fail on any error or missing field ([#117](https://github.com/robotgamedevelopers/inky/pull/117)) | ✅ |
| Layer 2 prefill zeroes only its scratch and runs the output-matrix pass only for spans whose logits are read ([#115](https://github.com/robotgamedevelopers/inky/pull/115)) | ✅ |
| Model loading checks tokenizer fields, tensors and UTF-8 before GPU setup, and a changed file cannot alter a running server ([#113](https://github.com/robotgamedevelopers/inky/pull/113)) | ✅ |
| --kv-disk is refused with --kv8, opens its file exclusively, checks snapshot fit, and has a bit-identical gate ([#116](https://github.com/robotgamedevelopers/inky/pull/116)) | ✅ |
| Engine GPU-buffer accessors are bounds-checked or marked unsafe, and no slice outlives its borrow ([#115](https://github.com/robotgamedevelopers/inky/pull/115)) | ✅ |
| LoopCD's weak-logits buffer is allocated up front and counted in the memory budget ([#115](https://github.com/robotgamedevelopers/inky/pull/115)) | ✅ |
| Engine tests check encode_spans_x, the shaders and the Metal argument structs themselves, not copies written in the tests ([#115](https://github.com/robotgamedevelopers/inky/pull/115)) | ✅ |
| A step refuses spans that name the same lane twice, and INK_SPLITS=0 is refused ([#115](https://github.com/robotgamedevelopers/inky/pull/115)) | ✅ |
| Shaders compile in a math mode that keeps the infinities and rounding the exactness claims rely on ([#123](https://github.com/robotgamedevelopers/inky/pull/123)) | ✅ |
| Per-step host work in the block cache stays flat: no path copies at each start point and no CPU zero-fill of every slot ([#120](https://github.com/robotgamedevelopers/inky/pull/120)) | ✅ |
| OpenAI streaming writes each event through a buffer in one send ([#120](https://github.com/robotgamedevelopers/inky/pull/120)) | ✅ |
| Metal kernels use a device-scope acquire in last_tg, dead kernels are gone, and k_attn_b is split-invariant on window layers ([#115](https://github.com/robotgamedevelopers/inky/pull/115)) | ✅ |
| The shader compile test fails when it compiles nothing, compiles every variant, and stays in its working directory ([#115](https://github.com/robotgamedevelopers/inky/pull/115)) | ✅ |
| Dead serve and engine code is gone: kept-prompt lane choice, cross-lane copy and its xcopy gate, stale dead_code marks ([#124](https://github.com/robotgamedevelopers/inky/pull/124)) | ✅ |
| Dead mirrors in blocks.rs, poolgate.rs and cache_scheduler.rs are gone or use the layouts the GPU uses ([#120](https://github.com/robotgamedevelopers/inky/pull/120)) | ✅ |
| The CPU sampler truncates to top_k without sorting the whole candidate set ([#116](https://github.com/robotgamedevelopers/inky/pull/116)) | ✅ |
| CLI flags are validated, --seed 0 is a seed, long prompts are refused, unknown subcommands fail, and the renderer keeps text after bad UTF-8 ([#116](https://github.com/robotgamedevelopers/inky/pull/116)) | ✅ |
| inky serve reports a bad model file or bind address as an error before entering inky mode, and binds every resolved address ([#118](https://github.com/robotgamedevelopers/inky/pull/118)) | ✅ |
| Chat and Messages refuse wrongly typed fields and unrenderable content alike, and their errors state the real limits ([#118](https://github.com/robotgamedevelopers/inky/pull/118)) | ✅ |
| Error tool results tokenize whole, a generated role marker ends the reply, and streaming and non-streaming parse agree ([#120](https://github.com/robotgamedevelopers/inky/pull/120)) | ✅ |
| Chunked bodies under the cap are accepted, and framing errors get a response sent after the body is drained ([#120](https://github.com/robotgamedevelopers/inky/pull/120)) | ✅ |
| Disconnect detection handles half-close and bytes sent after the body ([#120](https://github.com/robotgamedevelopers/inky/pull/120)) | ✅ |
| The admission gate is tested with many waiters and probes sockets outside its lock ([#120](https://github.com/robotgamedevelopers/inky/pull/120)) | ✅ |
| Chat and Messages streams send keep-alives during prefill, hidden thinking and buffered tool calls ([#120](https://github.com/robotgamedevelopers/inky/pull/120)) | ✅ |
| Scheduler-thread waits on the GPU and on spill writes have deadlines, and /health reports a stuck scheduler ([#120](https://github.com/robotgamedevelopers/inky/pull/120)) | ✅ |
| Cached-token counts and restore timing tell a client nothing about other clients' prompt prefixes ([#124](https://github.com/robotgamedevelopers/inky/pull/124)) | ✅ |
| Lane memory is counted once, retained host copies are budgeted, deferrals are counted, and only lanes that cannot progress fail ([#120](https://github.com/robotgamedevelopers/inky/pull/120)) | ✅ |
| A failed rebind leaves the lane consistent, and a start being spilled owns the disk blocks it reuses from the start ([#120](https://github.com/robotgamedevelopers/inky/pull/120)) | ✅ |
| The production scheduler test runs in CI, the stream-poll assertion can fail, and the thinking budget is tested through the scheduler ([#123](https://github.com/robotgamedevelopers/inky/pull/123)) | ✅ |
| memd and spill unit tests use no real sockets, wall-clock time or child processes ([#119](https://github.com/robotgamedevelopers/inky/pull/119)) | ✅ |
| The memd helper and its clients read with timeouts, the accept loop backs off on errors, and the client cap sits below the descriptor limit ([#119](https://github.com/robotgamedevelopers/inky/pull/119)) | ✅ |
| The helper never lowers a higher limit, survives an unparsable saved file, passes its refusal reason, and the model covers that path ([#119](https://github.com/robotgamedevelopers/inky/pull/119)) | ✅ |
| Recorder files are private, never opened through symlinks, and written a whole line at a time ([#119](https://github.com/robotgamedevelopers/inky/pull/119)) | ✅ |
| Recorder turn indexes survive tracker eviction, and the test-only recorder helpers are gone ([#119](https://github.com/robotgamedevelopers/inky/pull/119)) | ✅ |
| tools/replay and tools/load unit tests use no sockets or real time ([#116](https://github.com/robotgamedevelopers/inky/pull/116)) | ✅ |
| tools/inkconvert checks counts and dimensions, refuses a converted base, reports unmatched -q6-tensors, and never wraps a Q8_0 block ([#116](https://github.com/robotgamedevelopers/inky/pull/116)) | ✅ |
| The research scripts and the reference oracle refuse edge inputs instead of crashing ([#116](https://github.com/robotgamedevelopers/inky/pull/116)) | ✅ |
| poolgate requires sharing, reuse and pruning, crosses the 1024 window, and its start-point half has a witness and never skips ([#116](https://github.com/robotgamedevelopers/inky/pull/116)) | ✅ |
| Soak verdicts fail on 429s under capacity, measure leaks net of the model, and require disconnects to stop generation ([#123](https://github.com/robotgamedevelopers/inky/pull/123)) | ✅ |
| serve.sh's one-test check is anchored, and the concurrent tool-call probe checks that its four requests overlapped ([#116](https://github.com/robotgamedevelopers/inky/pull/116)) | ✅ |
| The agreement gate checks the out-of-repo reference against the committed tokens ([#116](https://github.com/robotgamedevelopers/inky/pull/116)) | ✅ |
| The production tokenizer's pre-splitter and Unicode tables have tests against known pieces ([#119](https://github.com/robotgamedevelopers/inky/pull/119)) | ✅ |
| A cleared GPU block-table entry is distinct from slot 1, and release builds validate every block of a span ([#115](https://github.com/robotgamedevelopers/inky/pull/115)) | ✅ |
| Each evaluation measurement row names the job or recorded run that produced it ([#125](https://github.com/robotgamedevelopers/inky/pull/125)) | ✅ |
| complete | 100% |

[Source data](roadmap.sexp)

<!-- nova-work:audit-small:end -->

## Evaluation

What was measured and tried before any design, and the design itself.

<!-- nova-work:evaluation:start -->

| feature | done |
|---|:---:|
| Four real cards at once through inky serve, each landing the merged fix | ✅ |
| Max-context eval: one stream and memory-bounded lanes from 16K to 256K on real code | ✅ |
| Single-stream speed and memory bandwidth measured on an M5 Max | ✅ |
| Separate processes measured as a baseline: 1.35x at best | ✅ |
| Grouping lanes by predicted experts simulated on the routing dumps: about 20% fewer weight bytes | ✅ |
| One real coding-agent card lands through a one-lane OpenAI endpoint | ✅ |
| The batched path calibrated: 58 ms + 0.21 ms per token | ✅ |
| llama.cpp's parallel slots measured as a baseline: flat near 200 tok/s | ✅ |
| The lanes design written | ✅ |
| The batched path shown batch-invariant (inky binv); a one-token batch bug found and fixed | ✅ |
| The design cold-read by a second reader, findings folded in | ✅ |
| complete | 100% |

[Source data](roadmap.sexp)

<!-- nova-work:evaluation:end -->

## Design revision

The cold read's findings, folded into the design before layer 2 starts.

<!-- nova-work:revision:start -->

| feature | done |
|---|:---:|
| The lane table corrected: the cache is read at about 210 GB/s and a lane reads all of it | ✅ |
| The four invariance and attention claims from the cold read measured | ✅ |
| Blocks: a prefix keeps the window blocks and recurrent state that make it a start point | ✅ |
| Blocks: recurrent state kept at prompt ends, every 16 blocks and lane heads, not at every boundary | ✅ |
| Blocks: 64-bit cache addressing through the block table | ✅ |
| Admission: the worst-case memory bound sets the lane limit | ✅ |
| Scheduler: cancel during a step waits for the step | ✅ |
| Tiers: lazy spill of unreferenced blocks, an atomic reservation to restore, a bound for every waiting lane | ✅ |
| Models: one coupled CacheScheduler model, exhaustive in TLC | ✅ |
| Server: earlier turns rendered exactly as sent; no content-keyed map | ✅ |
| Layers 4 and 5 merged; a performance and memory gate inside layer 2 | ✅ |
| Every layer's gate strengthened as the cold read lists | ✅ |
| Decode spans use split-K attention per lane; a many-lane attention kernel is the first follow-on | ✅ |
| complete | 100% |

[Source data](roadmap.sexp)

<!-- nova-work:revision:end -->

## Layer 1: lane state out of the engine

A refactor with no change in behaviour: everything that belongs to one stream moves out of the engine.

<!-- nova-work:layer-1:start -->

| feature | done |
|---|:---:|
| Tests and CI on a Mac runner: the llama.cpp reference-logits check runs on every change | ✅ |
| A lane owns its state (cache, convolution rows, loop-controller state, position); the engine owns only the weights | ✅ |
| Gate: one lane's logit hash is identical to the unmodified engine | ✅ |
| complete | 100% |

[Source data](roadmap.sexp)

<!-- nova-work:layer-1:end -->

## Layer 2: batched step over spans

Many lanes advance in one step, and each expert is read once for all of them. The layer ends with a performance and memory gate, before the cache is built on it.

<!-- nova-work:layer-2:start -->

| feature | done |
|---|:---:|
| Profile of where the batched path's 58 ms fixed cost goes | ✅ |
| One kind of step: it advances a set of (lane, tokens) spans through the batched projections, router, experts and controllers | ✅ |
| Attention per span in two arithmetics — prefill rows and decode steps — each batch-invariant, so prefill chunking never changes a token's numbers | ✅ |
| Each lane's convolution state and cache written by its own span only | ✅ |
| Per-lane sampling with one step in flight, seeded by the request | ✅ |
| Gate: bit-identical cache, state and multi-step logits for a lane alone and in batches of 1, 2, 64, 65 and 129, with prime-sized prefill splits | ✅ |
| Gate: agreement with llama.cpp as CI checks it | ✅ |
| Gate: measured step time and GPU memory at 2K, 20K and 42K context for 1 to 64 lanes, against the lane table | ✅ |
| complete | 100% |

[Source data](roadmap.sexp)

<!-- nova-work:layer-2:end -->

## Layer 3: block cache

The cache becomes a prefix tree of append-only blocks, so identical prefixes are stored and prefilled once.

<!-- nova-work:layer-3:start -->

| feature | done |
|---|:---:|
| CacheScheduler.tla: blocks of both kinds, start points, lanes, the step in flight, budgets; exhaustive in TLC, safety and liveness | ✅ |
| BlockLayout.tla: slot reuse, window sliding and 64-bit table indexing at capacity 3 or 4, with reversed witnesses | ✅ |
| Append-only blocks of 64 positions, window and full kinds, in a pool of GPU buffers | ✅ |
| Attention reads keys through a per-lane block table of 64-bit offsets | ✅ |
| A request matches the deepest start point in a prefix tree of sealed blocks | ✅ |
| Start points: state, full blocks and the window blocks before them, kept at prompt ends and every 2048/4096-token checkpoint in serve | ✅ |
| Unsealed tails private, zero past their length, dropped at the end; pool slots zeroed on reuse | ✅ |
| Gate: the engine's traces are behaviours of both models, checked in CI | ✅ |
| Gate: outputs identical to layer 2 with poisoned pool slots | ✅ |
| complete | 100% |

[Source data](roadmap.sexp)

<!-- nova-work:layer-3:end -->

## Layer 4: scheduler, admission and disk tier

Which lanes share each step, which requests are let in, and which cold blocks leave memory.

<!-- nova-work:layer-4:start -->

| feature | done |
|---|:---:|
| Lane lifecycle: Queued, Admitted, Restoring, Ready, InStep, Finished; Cancelling and Cancelled | ✅ |
| Specify and verify the production decode burst, bounded prefill wait and per-step token budget | ✅ |
| No Ready, Restoring or Queued lane is passed over more than W ticks | ✅ |
| Admission by worst-case memory against the measured budget, a bounded queue, then 429 with Retry-After | ✅ |
| The memory budget read from Metal's recommended working set at start, never passed by hand | ✅ |
| Inky mode: a one-time root helper raises the GPU wired limit while inky runs and restores it when inky's connection closes, crash or not | ✅ |
| Cancel in a step waits for the step's GPU work and disk I/O | ✅ |
| Unreferenced blocks spilled to the SSD lazily under memory pressure, least recently used first | ✅ |
| Restoring reserves the whole working set atomically before reading | ✅ |
| Gate: scheduler traces are behaviours of the model, checked in CI | ✅ |
| Gate: a bimodal workload of 2K and 64K requests under a tight budget; disconnects in mid-step | ✅ |
| Gate: kill -9 in mid-write loses cache and never correctness | ✅ |
| Gate: temperature 1 with fixed seeds gives the same outputs with and without the cache | ✅ |
| complete | 100% |

[Source data](roadmap.sexp)

<!-- nova-work:layer-4:end -->

## Layer 5: server

The endpoint a coding-agent harness talks to.

<!-- nova-work:layer-6:start -->

| feature | done |
|---|:---:|
| OpenAI-compatible chat completions, streaming and not, over the lanes | ✅ |
| The chat template rendered exactly, tested against the GGUF's own template | ✅ |
| Tool declarations, tool calls and tool results translated both ways | ✅ |
| Earlier turns rendered exactly as the client sends them | ✅ |
| A client that disconnects cancels its lane | ✅ |
| A health endpoint, and binding to loopback or a private network only | ✅ |
| Gate: the tracer card and a recorded replay set land through it | ✅ |
| Gate: concurrent cards issuing identical tool calls; disconnects in mid-thinking stop generation | ✅ |
| Gate: memd traces are behaviours of MemMode.tla, checked in CI | ✅ |
| complete | 100% |

[Source data](roadmap.sexp)

<!-- nova-work:layer-6:end -->

## Layer 6: the lane-count sweep

Measure the curve and pick the lane count where adding lanes stops paying.

<!-- nova-work:layer-7:start -->

| feature | done |
|---|:---:|
| Real card traffic recorded as a replay set | ✅ |
| Replay at 8, 16, 32, 48, 64, 96 and 128 lanes: total and per-lane tok/s, memory, cards per hour | ✅ |
| Each candidate machine measured: memory bandwidth, single-stream decode, prefill | ✅ |
| Measure the lane-count knee against streamed first-token latency and observed memory, then apply each machine profile | ✅ |
| complete | 100% |

[Source data](roadmap.sexp)

<!-- nova-work:layer-7:end -->

## Layer 7: fleet wiring

Real work arrives from a fleet of agents.

<!-- nova-work:layer-8:start -->

| feature | done |
|---|:---:|
| A provider entry for an agent fleet: local billing, concurrency equal to the lane count, a priority ceiling | ✅ |
| Harness and tools run on other machines and reach the endpoint over a private network | ✅ |
| Gate: a real low-priority card lands from the fleet | ✅ |
| complete | 100% |

[Source data](roadmap.sexp)

<!-- nova-work:layer-8:end -->

## Layer 8: soak

Run it for days.

<!-- nova-work:layer-9:start -->

| feature | done |
|---|:---:|
| Days under real load with no growth in blocks, memory or disk | ❌ |
| Kills, a full disk and client disconnect storms leave the server correct | ✅ |
| complete | 50% |

[Source data](roadmap.sexp)

<!-- nova-work:layer-9:end -->

## After the first build

Improvements that wait for the layers above. Those that change the model's numbers also wait for the quality replay.

Hardening from a comprehensive audit (Aurora Muse, 2026-11-24, at be82ef3 v0.2.2; the full report was shared on the fleet bus): the last eight rows below. The audit's top finding stands behind them — inky is a genuinely impressive, unusually well-verified niche engine, narrowly locked to M5 and Metal 4, with very large core files and a heavy unsafe and panic surface — so the rows favour reviewability, supply-chain hygiene, and safe serving defaults over new capability.

<!-- nova-work:later:start -->

| feature | done |
|---|:---:|
| The M3 Ultra tuning: decode steps on the non-tensor kernels (later) | ✅ |
| Speculative decoding with Inkling's own DSpark drafter, exact verification: more tokens per cache read at long context (later) | ✅ |
| One attention kernel for every span, split over keys at positions fixed by the cache: decode spans near bus speed, bit-identical to prefill; gate on reference agreement, one reviewed golden rebaseline and bit-identical batch paths (later) | ✅ |
| A kernel for decode-size batches that reads each touched expert once at full bandwidth: up to 2x at 16 to 32 lanes (later) | ✅ |
| Shared-prefix design and measured overlap on four concurrent cards (later) | ✅ |
| Gate: TLC exhausts BlockLayout grouping and CacheScheduler ownership; each reversed witness fails (later) | ✅ |
| Gate for layer-3 blocks and tables: poisoned-slot forks reproduce private K/V bytes and CI validates ownership traces before storage locks (later) | ✅ |
| Grouped prefix reads match private fixed-split logits and goldens bit for bit (later) | ✅ |
| Gate: CI checks grouped tile visits and split partials against BlockLayout and rejects corrupt partial boundaries (later) | ✅ |
| Gate: matched replay measures shared K/V bytes, peak allocation and end-to-end step time (later) | ✅ |
| A quality replay: landed cards run again and compared with a reference route (later) | ✅ |
| The lowest thinking effort that still lands cards, per kind of card (later) | ✅ |
| The 8-bit cache, behind the quality replay (later) | ✅ |
| Far-key pruning on the full-attention passes, behind the quality replay (later) | ✅ |
| Smaller weight quantizations, behind the quality replay (later) | ✅ |
| Tool calls constrained to valid JSON while sampling (later) | ✅ |
| Sampling on the GPU ([#64](https://github.com/robotgamedevelopers/inky/pull/64)) (later) | ✅ |
| General fixes sent upstream to inkling (later) | ❌ |
| Split the largest core files (engine.rs, serve.rs, scheduler.rs, cache_scheduler.rs, spill.rs) behind the TLA trace checks, so each change stays reviewable (later) | ✅ |
| Dependency hygiene in CI: cargo audit and Dependabot, so a vulnerable crate is caught without a human noticing (later) | ✅ |
| Unauthenticated serving is loopback-only: warn loudly or refuse a non-loopback bind with no API key set (later) | ✅ |
| Fuzz the GGUF loader, so a malformed model file cannot panic or corrupt the engine ([#113](https://github.com/robotgamedevelopers/inky/pull/113)) (later) | ✅ |
| Request paths return errors instead of unwrapping, so bad input cannot abort the server (about 1546 unwrap and expect sites at the audit) ([#118](https://github.com/robotgamedevelopers/inky/pull/118)) (later) | ✅ |
| A contributor path for machines without an M5: what can be built and validated where, so outside changes are testable ([#113](https://github.com/robotgamedevelopers/inky/pull/113)) (later) | ✅ |
| Checked rustfmt and clippy configuration in CI, so style survives team growth ([#118](https://github.com/robotgamedevelopers/inky/pull/118)) (later) | ✅ |
| One paragraph in the README on what GPL-3.0 means for embedding inky downstream ([#113](https://github.com/robotgamedevelopers/inky/pull/113)) (later) | ✅ |
| Dedicated isolated macOS user and sandbox for self-hosted M5 CI runners, separate from the owner login (later) | ❌ |
| Pin every GitHub Action in CI workflows by full 40-hex commit SHA rather than mutable major tag ([#113](https://github.com/robotgamedevelopers/inky/pull/113)) (later) | ✅ |
| Short pre-authentication socket header deadline and separate unauthenticated connection budget on non-loopback binds ([#120](https://github.com/robotgamedevelopers/inky/pull/120)) (later) | ✅ |
| Detect memd helper restart or reinstall in running serve processes and re-establish the wired-limit lease (later) | ✅ |
| Planted-bug negative controls for remaining gates (agreement, binv, lanes, dbatch, golden, servecheck), distinct prompts on overlapping reply tests, and 74K real-tokenizer corpus check ([#113](https://github.com/robotgamedevelopers/inky/pull/113)) (later) | ✅ |
| Non-vacuous SlideWindow and disk-pressure prefill positive TLC configs in CacheScheduler, falsifiable Address64 witness in BlockLayout, and a verify/rollback layout model ([#114](https://github.com/robotgamedevelopers/inky/pull/114)) (later) | ✅ |
| Enforce verify batch-arena row capacity (spans * (1 + k) <= lg_rows) and GPU rejection-sampling kernels before wiring DSpark into serve ([#123](https://github.com/robotgamedevelopers/inky/pull/123)) (later) | ✅ |
| Vertical KV axis — 4-bit Walsh-Hadamard + 16-level Lloyd-Max K/V cache (--kv4, default ON) with Key DC-sink folding and exact FP32 ShortConv spill ([#153](https://github.com/robotgamedevelopers/inky/pull/153)) (later) | ✅ |
| Vertical KV axis — Dynamic WHT-2bit-sketch Top-K 64-token Full-block retrieval (--sparse-topk 128, default ON >= 64K) ([#150](https://github.com/robotgamedevelopers/inky/pull/150)) (later) | ✅ |
| Vertical KV axis — HMAC-authenticated .ikv pre-baked cartridges (ikv pack/inspect) and Zero-RoPE shifted-span KV stitching with left/right SWA boundary healing (--kv-stitch, default ON) ([#151](https://github.com/robotgamedevelopers/inky/pull/151)) (later) | ✅ |
| Ultra-long 512K, 1M and 2M context scaling on block-pooled KV4 + Sparse Top-K: lift the 262,080 u32 contiguous cap and widen sketch scoring to 16,384–32,768 blocks (later) | ❌ |
| Time/stride axis — Wide speculative verification (lg_rows >= 512, shared per-lane key-tile staging across 1+k rows) and DSpark neural drafter forward pass (later) | ❌ |
| Time/stride axis — Tool-call grammar token fast-forwarding: advance deterministic forced JSON wrapper/schema token runs in one span instead of one step per token (later) | ❌ |
| Weight/bus axis — Full 256-thread ring weight staging in k_moe_dec_sg8 / k_gemm_dec_sg8 (~50% -> >85% M5 Max bus, 0-bit dbatch diff) and lifting MAX_SPANS to 256 concurrent KV4 lanes (later) | ❌ |
| Weight/tensor axis — M5 Max Int8 tensor-unit prefill GEMMs (W4A8, ~60 TOPS vs ~30 TFLOPS FP16), MMA fixed-split attention, and 3-bit WHT cold MoE expert quantization behind the quality gate (later) | ❌ |
| Duty-cycle axis — Mixed prefill + decode steps in serve: piggyback ready decode rows onto prefill GEMM/MoE/router dispatches instead of interrupting prefill for narrow decode steps (bit-exact) (later) | ❌ |
| Duty-cycle/prefill axis — Dedicated ~256 MiB prefill split-partial scratch buffer and query-row K/V tile sharing in k_attn_fixed_b_blk (50–100x fewer barriered dispatches at 20K–256K+, bit-exact) (later) | ❌ |
| Duty-cycle axis — Zero-dark-GPU step overlap: parallel/GPU top-64 candidate reduction for default top-k/top-p sampling, chunked multi-layer command-buffer commits, and GPU token pre-encoding (later) | ❌ |
| Profile GPU waits between kernels in single-token decode on M5 Max (later) | ❌ |
| Turn-to-turn memory axis — Seal decode-written reply K/V blocks into the prefix cache, mid-span ShortConv state capture (k_state_keep), and cheaper interior start-point window eviction (later) | ❌ |
| Multi-Mac axis — Distributed MoE expert parallelism and sharded KV block pools across unified-memory Macs over Thunderbolt 5 RDMA (later) | ❌ |
| Model-scale axis — Parameterize inky for Inkling 2 Small (594B / 17B active, 384 experts) and Inkling (975B / 41B active) on 512 GB M5 Ultra Mac Studio (and dual-Studio TB5) (later) | ❌ |
| Serve Inkling's shipped expert precision: NVFP4 and MXFP8 experts, bit-exact fast decode, KL check, scored ABBA (later) | ❌ |
| Research: serve Qwen4-35B-A3B (multi-model; rename to tachikoma) (later) | ❌ |
| Research: search over the lane's raw log against compaction (after the effort sweep) (later) | ❌ |
| complete | 66% |

[Source data](roadmap.sexp)

<!-- nova-work:later:end -->

## Research: the next wave

Ideas from Rowan's study of the repo at v2.0.0, Stella Codex's and Emma Gemini's proposals, and Rowan's paper survey (2026-11-28). Each row's note in [roadmap.sexp](roadmap.sexp) gives the mechanism, the reported or measured gain, whether it is exact or lossy, a rough cost and the credit. Lossy rows wait for the quality replay.

<!-- nova-work:research:start -->

| feature | done |
|---|:---:|
| Prefill share by GPU time or TTFT deadline, not ticks | ❌ |
| Bisect the v2.0.0 long-prefill gap (kv4 vs fp16 A/B) | ❌ |
| Batched B=1 serve path matches solo speed | ❌ |
| Crosspath and ArithKnobs for kv4 and sparse-topk | ❌ |
| Decode-size MoE tile fill and skew-aware expert dispatch | ❌ |
| JSON-grammar sampling over the GPU top-k candidates | ❌ |
| Start points at message and tool-result boundaries, with miss-cause counters | ❌ |
| Replay linked tool turns; measure time to the next actionable tool call | ❌ |
| Reply reuse under KV8 and kv4, proven by crosspath | ❌ |
| Keep tool-turn checkpoints by saved time per byte | ❌ |
| Program-aware scheduling with aging | ❌ |
| Census of repeated non-prefix tool chunks before approximate KV reuse | ❌ |
| Suffix, prompt-lookup and schema drafting into DSpark verify spans | ❌ |
| WaveFront self-speculation over Inkling's loops | ❌ |
| Goodput-adaptive speculation length per lane and batch | ❌ |
| Shared-prefix attention for many lanes, with a tensor-core cascade | ❌ |
| M5 tensor-unit kernels for prefill, verify spans and grouped MoE | ❌ |
| Opt-in sliding-window KV history ablation on Flash and Pro | ❌ |
| Cross-loop KV sharing or per-loop KV precision | ❌ |
| Adaptive loop count with continuous depth batching | ❌ |
| Batch-aware expert-union trimming | ❌ |
| 3-bit rotated KV after kv4 | ❌ |
| Reuse sparse top-k selection across loops and adjacent layers | ❌ |
| Tensor-core FlashAttention for long-context prefill | ❌ |
| True hybrid mixed steps: share GEMMs, keep decode attention | ❌ |
| Incremental DecAttnGroup caching and double-buffered step descriptors | ❌ |
| Lift MAX_SPANS from 128 to 256 | ❌ |
| Model-architecture watch: Mixture-of-Loops (MoLT) looped models | ❌ |
| Workload watch: equal-budget multi-agent teams (Recursive Collective Intelligence) served from many inky lanes | ❌ |
| Order-independent exact attention from integer matrix pieces (Ozaki-style splitting) | ❌ |
| Thinking-length steering by a residual edit (effort/overthinking direction), skeptical, Pro-gated | ❌ |
| complete | 0% |

[Source data](roadmap.sexp)

<!-- nova-work:research:end -->

## Width: the best local model for nova-sprint

inky's definition of done, and the work that serves nova-sprint's width plan (many lanes, several on one card), measured by nova-sprint's schema benchmark. Each row's note in [roadmap.sexp](roadmap.sexp) gives the why and the measure.

<!-- nova-work:width:start -->

| feature | done |
|---|:---:|
| Definition of done: the best local model we can run on the MacBook Pro for nova-sprint, measured by the schema benchmark; frozen to maintenance when gains flatten | ❌ |
| Chunked-prefill admission tuned while other lanes decode, with no new kernels first | ❌ |
| Shared prefix KV for lanes working the same card | ❌ |
| Memory per lane, measured at nova-sprint's real contexts and cut where lanes are memory-bound | ❌ |
| Reliability under load: hours at full width with no stall, drop or wrong reply | ❌ |
| Deadline-aware scheduling by per-request slack and TTFT/response budgets (Emma, started) | ❌ |
| Lane sweep W16 / W20 / W24 on correct cards/h and per-card latency (Stella, started) | ❌ |
| DSpark combined with sparse (`--sparse-topk`) and mixed steps, plus fake-exclusion audit (Emma / Johnny / Aurora, started) | ❌ |
| Warm-up rush: cold-start admission and staggered prefill smoothing so 24 cold cards do not all prefill at once (Emma, started) | ❌ |
| Wasted thinking: effort and thinking-budget sweep, and think-steering (`t-research-think-steer`) | ❌ |
| Reuse misses on last turns (`miss_diverged` / `hit_prefix_diverged`): `/v1/messages` echoed thinking ([#239](https://github.com/robotgamedevelopers/inky/pull/239) arm) | ❌ |
| Deadline sources audit and client/harness timeout setup fixes (Johnny) | ❌ |
| `inky`-vs-forks head-to-head on same cards, same Mac, scored on correct cards/h | ❌ |
| Bench conditions capture for repeatable MacBook sprint-bench runs (Stella) | ✅ |
| Per-lane non-finite verify status so batched GPU / CPU speculative verify never over-evicts bystander lanes' healthy cached starts ([#232](https://github.com/robotgamedevelopers/inky/pull/232) follow-up) | ❌ |
| Terminal stream delivery confirmation (`written_unconfirmed` vs confirmed client drain after final frame flush) | ❌ |
| `DFlash2` ~0.5B block-diffusion drafter (`incoai/Inkling-2-Mini-DFlash2`, Apache-2.0): design and speculative arm behind `DSpark` + sparse + mixed | ❌ |
| complete | 5% |

[Source data](roadmap.sexp)

<!-- nova-work:width:end -->

## Mode policy

Decided on 2026-11-29: `--exact` is the frozen reference, the default is fast and lossy but repeatable, nova-sprint's mode is chosen by measurement, and outside speed work comes in only through the lane-width filter.

<!-- nova-work:modes:start -->

| feature | done |
|---|:---:|
| `--exact`: lossless and fully deterministic; the reference, frozen, no speed work | ❌ |
| Default: fast, lossy, deterministic from run to run, checked against `--exact` within a tolerance | ❌ |
| nova-sprint's mode chosen by measurement on the schema benchmark | ❌ |
| Any ErisInky import only through the lane-width filter, after the baseline exists | ❌ |
| complete | 0% |

[Source data](roadmap.sexp)

<!-- nova-work:modes:end -->

## Ideas from sprint-bench (2026-12-01)

Ideas only, from the first sprint-bench runs. Nothing here is started: until inky passes the readiness gate (every request accounted for, no avoidable idle lanes, no runaway turns, reuse as designed, records that agree and join), the work is fixing what is broken.

<!-- nova-work:sprint-bench-ideas:start -->

| feature | done |
|---|:---:|
| Paired comparison against stock llama.cpp v1.1.0 at its best configuration (Johnny's pin), on Stella's frozen 24-card panel, scored as both-green cards/h | ❌ |
| LoopCD sweep on pro cards: omega 0 / 0.3 / 1 / 2, tuned on the tuning half and confirmed on the held-out half | ❌ |
| Effort low / medium / high on pro cards | ❌ |
| Parallel attempts per card (n = 1 / 2 / 4) with distinct recorded seeds and forced divergence; pick by the card's own public checks only, never the referee | ❌ |
| Retry only cards that failed fast (not timeouts) with a new seed; measure the flip rate, which also measures how correlated attempts are | ❌ |
| Worker framing variants (expert frame, plan-test-verify loop, stop when the gates pass), as fixed text early in the prompt | ❌ |
| A larger context window per tier: the GGUF declares 1,048,576 tokens and inky serves 131,072; size KV for a few long pro cards (a mixed budget) and measure quality at depth | ❌ |
| Decode KV-read bandwidth: about 1.9 ms per lane per step at about 210 GB/s effective against 565 peak; profile first (batch 1/4/8/16/24 histogram plus a phase profile) | ❌ |
| Lane count chosen from summed context, not a fixed width (tier-aware serving) | ❌ |
| Loop count 4 against the trained 3 on pro cards (expected worse; a cheap check) | ❌ |
| Share the identical harness prefix (system prompt plus tool definitions, about 10K tokens) across cards, within the reuse isolation rules | ❌ |
| Rare threshold compaction (for example, once at 64K context), keeping append-only reuse | ❌ |
| Runtime LoRA in inky: the adapter applied beside each attention projection at full precision, switchable, never merged into the 8-bit weights | ❌ |
| Score harness-hub's RL-trained Inkling-2-Mini-pi-adapted LoRA on/off on sprint-bench, judged on correct cards/h | ❌ |
| Measure how much of a LoRA update survives a merge and requantise to Q8_0, against runtime application | ❌ |
| Rejection-sampling fine-tuning (RFT): a QLoRA trained on our exact quantised weights from passed, efficient sprint-bench trajectories, on the studio | ❌ |
| Expert iteration: repeat RFT rounds (serve the adapter, keep its new winners, retrain), stepping toward RL | ❌ |
| A separate reviewer LoRA beside the coder LoRA on one base, chosen per request (coder lanes and reader lanes), trained on reader findings that led to fixes plus clean passes | ❌ |
| Real RL (GRPO, verifiable rewards) on short verifiable tasks locally, or on rented GPUs only if Glenn asks | ❌ |
| B=1 decode fast path, and a batched neural drafter (DSpark as tested lost: 2.9% acceptance) | ❌ |
| sprint-bench's bench writes each card's verdict as it finishes (a line per card beside the final report), so an arm stopped early keeps its pass rate (found 2026-12-04: the M4 arm passed its $25 cap with 48 of 68 cards done and no verdicts written until the end) | ❌ |
| A per-arm cost cap enforced automatically: a watcher reads each arm's measured token cost and stops new cards when the cap is reached, in-flight cards finishing and the rest recorded as skipped (written and tested 2026-12-04 as a local bench_trial.py patch; not yet in sprint-bench) | ❌ |
| docs/ROADMAP.md gets marker pairs for the anchor and card-data areas (found 2026-12-04: without them nova-roadmap render refuses, so the page cannot be regenerated) | ✅ |
| complete | 4% |

[Source data](roadmap.sexp)

<!-- nova-work:sprint-bench-ideas:end -->

## The anchor: a proven baseline to clip in to

<!-- nova-work:anchor:start -->

| feature | done |
|---|:---:|
| The anchor build: one commit of sprint-bench/fast with #274, #271 and #276 landed | ❌ |
| Fast-path report recorded: every path on, or off with a stated reason (#263) | ❌ |
| Determinism on the M5: repeat runs bit-identical, single-stream and batched (#276) | ❌ |
| Reference check: next-token distributions match llama.cpp on the same GGUF within measured noise, prefill and decode, default and --kv8 | ❌ |
| Tool-call correctness: the grammar and prompt fixes landed or judged (#221, #224, #194, #239) | ❌ |
| Anchor manifest in the repo: binary hash, model hash, server settings, fast_paths, and every check's receipt | ❌ |
| One scored headline on the anchor: correct cards/h with every card's end cause | ❌ |
| Tagged through inky's release tooling | ❌ |
| After the anchor: every change is a delta against it, faster on the M5 and better on cards or it is reverted | ❌ |
| complete | 0% |

[Source data](roadmap.sexp)

<!-- nova-work:anchor:end -->

## Sprint-bench card data: volume and diversity

<!-- nova-work:card-data:start -->

| feature | done |
|---|:---:|
| Language drivers for the reimplementation and bug-injection tools: C/C++ first, then Rust, C#, JS/TS, Dart | ❌ |
| Port and from-spec cards over serialize, schema, netcode, reliable and the route optimiser | ❌ |
| Heavy work split into ladders of self-contained cards, each with its own check and no dependencies | ❌ |
| Network Next route optimiser cards: a clean spec from the maths, vectors from the spec checked against Go | ❌ |
| Exercism tracks as a floor under every language | ❌ |
| Open-source waves chosen per measured language gap (permissive and copyleft, internal training only) | ❌ |
| CI-failure-to-fix cards, mined before GitHub expires the logs | ❌ |
| Per-split language and project diversity: two families per language, repo cap 35%, a representativeness audit | ❌ |
| Reference-model ladder labels (Flash/Pro/Heavy/Frontier), labels only, when there is budget | ❌ |
| complete | 0% |

[Source data](roadmap.sexp)

<!-- nova-work:card-data:end -->

## v4.0.0: run the model in its released precision

<!-- nova-work:v4:start -->

| feature | done |
|---|:---:|
| Native expert precision: serve the release's NVFP4 (layers 0-19) and MXFP8 (20-23) expert bytes unchanged, with four specialised decode kernels | ❌ |
| Tensor-core decode attention on by default ([#268](https://github.com/robotgamedevelopers/inky/pull/268), INK_TC_ATTN_DEC) | ✅ |
| A better KV cache: the 8-bit cache is the main drift past about 512 tokens; higher precision where it matters, or a better scheme | ❌ |
| v4 built as one target and judged by one scored run on correct cards/h; a quick KL check per piece on the way in | ❌ |
| v3.0.x stays bit-for-bit stable and only gets faster | ❌ |
| complete | 20% |

[Source data](roadmap.sexp)

<!-- nova-work:v4:end -->
