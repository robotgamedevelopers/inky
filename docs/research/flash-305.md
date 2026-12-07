# Flash experiments after v3.0.4

The primary measure is native-referee correct cards per wall-clock hour. Use the frozen Fast 24 on the same M5 Max, with 24 lanes, greedy low effort, 600 seconds per card and one first attempt per configuration. The solver clock stops before grading. Keep unsuccessful cards in the denominator. Repeat controls as separate runs. Never combine repeated attempts into a best-of score.

The v3.0.4 configuration scored 230.4/hour in its candidate run and 208.7/hour when selected by the final preset. An arm-specific directory appeared in every initial system message and bash tool description. For future comparisons, give each arm a fresh physical workspace with the same visible path, and verify hashes of the actual first request body on every card. Use distinct model and binary checksums and record effective options, tool calls, thinking tokens, real prefills, the last finishers and feature-specific dispatch counts.

The commands below refer to research build `21fe903e`, whose Flash preset used the v3.0.4 defaults. To reproduce that starting point with v3.0.5, use `--flash --loopcd 0.5 --prompt-lookup --lookup-min3 --packed-verify-head`. The [release notes](../releases/v3.0.5.md) record the selected preset and results.

| Question | Matched configurations |
| --- | --- |
| Does the experimental binary preserve the baseline? | Official v3.0.4 with explicit `--flash`, versus this binary with `--flash` and all new switches off. |
| Is hidden guidance alone enough to keep answers good while lookup runs? | Stock Flash versus `--flash --loopcd 0 --loopcd-hidden 0.3`. Add `--no-prompt-lookup` to the latter to isolate lookup. |
| Can a smaller sampler shortlist preserve guided greedy choices? | Stock Flash versus `--loopcd-greedy-shortlist`. Count eligible rows, shortlist use and fallback. Full weak and strong projections still run. |
| Can cold requests share more exact prefill work? | `--cold-prefix off`, `shadow`, then `on`. Count rendered-token opportunities, checkpoints, successful rebinds and reused rows within the same cache security boundary. |
| Can prompt lookup preserve guided generation? | Stock guided decode with `--draft-k 1`, versus the same setup with `--guided-lookup`. The single-lane pilot uses ordinary guided decode rows; evaluate parity and scheduler overhead before attempting a packed weak-coda verifier. |
| Can Inky finish a request after a sustained exact thinking loop? | `--reasoning-loop off`, `observe`, then `close`. Compare actual forced closes with their independently graded outcomes and record alarms on previously passing cards. |

For a candidate combination, compare both single options and the combination against the same control. Keep the eligibility rules visible. A switch that saw zero work has no measured effect for that experiment. Confirm the strongest combination with the run order reversed. Use Easy 100 as a separate transfer check. Flash and Pro had separate baselines in this research build. v3.0.7 removed the Pro preset. The [performance history](../PERFORMANCE.md) follows the selected configuration through the final release.
