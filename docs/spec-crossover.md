# Speculative decoding by workload

Leo Botinelly observed a draft-window crossover on a Windows RX 7900 XTX. A 4,096-token window increased decode throughput at 88,691 input tokens and reduced it at 29,662. A 16,384-token window gave the shortest whole-request time for the longer input. The measurements were single passes with changed output hashes. Hardware, draft algorithm and workload all matter when choosing a window. [Leo Botinelly’s experiments](https://github.com/lbotinelly/inkling-SoG-ROCm/blob/2604d08767e464c3800035aaf345f48c149ecb3a/docs/story.md)

## Inky experiment

With `inky serve --dspark DRAFT.gguf`, `--dspark-suffix-window N` limits the existing CPU suffix search to the newest N committed tokens. N includes the anchor and must be at least two. Omitting it searches the full history. The eligibility check, greedy proposal and each successive stochastic draft row respect the bound. Candidate search cost and the resulting proposals can both change. A different stochastic proposal can yield a different text at a fixed seed.

The target model retains its complete context for verification. This flag acts on the DSpark suffix fallback only. Indexed prompt lookup and the greedy learned Markov shortlist have separate proposal paths. An adaptive LoopCD lane can also skip drafting. Check for actual clipped searches before interpreting any timing difference. When enabled, `/health` exposes `dspark_suffix_window` and `dspark_suffix_window_clipped_search_inputs`. The latter counts inputs actually shortened across eligibility, proposal construction and rolled stochastic searches. One request can increment it many times.

## Reading an archived replay

```sh
python3 tools/spec_crossover.py result-with-health.json \
    --dispatch dispatch-YYYYMMDD.jsonl \
    --probe phase-widths.json
```

The replay result supplies the process ID, wall-clock measurement bounds, request map and measured health deltas. Both optional files must come from the same process. Supply the command-buffer probe from the same measurement window. Its archived summary omits wall-clock bounds. With both files present, the tool also checks the scheduler step number, phase and width before a join. With only the probe, it can report width and cost but cannot recover prompt lengths for those command buffers. A complete dispatch trace with sequential records and a clean footer is required for the request join.

| Output | What one observation represents |
|---|---|
| `request_counts_by_input_tokens` | The actual number of input tokens reported per replayed request, before generation. Reused prompt tokens are included. |
| `dispatch.per_lane` | One request dispatched in one scheduler step. Phase and lane role, input-token bucket, ready lane count and dispatched width are observed together. Request IDs absent from the replay map contribute to `unknown`. |
| `dispatch.per_batch` | One shared scheduler dispatch. Plan-to-launch wall time is counted once. `multiple` denotes lanes in different or partly unknown input-token buckets. |
| `target_buffer_cost.per_batch` | Complete target command buffers with host encode-through-observed-completion time, and GPU duration where available. The tool reports missing interior buffers separately. These times exclude work outside the recorded buffer. |
| `window_draft_counters` | Accepted and proposed tokens across the measured run. The fraction is undefined for zero proposals. Health snapshots and launch boundaries may differ by a step. |
| `window_mean_occupied_lanes` | Time-averaged occupancy reported by the replay. It can exceed the number of lanes dispatched to a particular verify step. |

The dispatch trace combines speculative sources under `verify`; riders can share a verify step without a lookup hit. Per-step acceptance, draft-window hit coverage and growing KV depth at each decode position are unavailable in the historical schema. The report preserves those limits. In particular, dividing run-wide accepted tokens among prompt buckets in proportion to their dispatch counts would manufacture a crossover.

For an A/B, use matching prompt-depth/workload groups and lane caps, pin the target and drafter, and collect health deltas separately per group. Compare full-history and bounded proposals by correctly solved cards per hour on the same cards, including failures. Timing a target command buffer alone omits suffix search, scheduling and prompt processing.
