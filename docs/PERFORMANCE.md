# Performance

inky is measured on one metric: **correct cards per hour** on real coding-card work, served by `inky serve` on an Apple M5 Mac. A card is correct when the referee's checks pass on the code the model wrote. Every card is counted with its end cause, so a deadline, a harness stop or an incident is never reported as a model failure, and never dropped.

The tokens-per-second tables, lane-scaling curves and speedup ratios this page used to carry came from synthetic fixtures and kernel micro-benchmarks. They are withdrawn. They remain in the repository history (`git show v2.0.4:docs/PERFORMANCE.md`) and in the `v2.x` release notes, which are marked as superseded.

## inky v3.0.0 (the anchor)

| | |
|---|---|
| Machine | «M5 Max MacBook Pro, 128 GB, on AC power, nothing else running» |
| Build | `v3.0.0`, commit «sha», binary sha256 «…» |
| Model | «GGUF file», sha256 «…» |
| Server | «argv and env, lanes, context», `fast_paths` with `unaccepted == []` |
| Workload | «n» cards from the pinned panel below |
| **Correct cards per hour** | **«x.x»** (95% interval «a–b») |
| End causes | «passed n · failed (model finished, code red) n · deadline n · harness stop n · incident n» |
| By tier | «Pro: passed / total · Flash: passed / total» |

Not yet measured: the M5 Pro (64 GB), which is supported with its own tuning.

## Comparison: inky v3.0.0 against stock llama.cpp (same cards, harness, GGUF and M5 Max, paired)

| Arm | Build | Correct cards/h (95% interval) | Pass rate per card | End causes |
|---|---|---|---|---|
| inky v3.0.0 (anchor) | «sha» | «x.x (a–b)» | «p / n» | «…» |
| stock llama.cpp, best configuration | «commit, argv» | «x.x (a–b)» | «p / n» | «…» |

Whether the difference is significant, and how llama.cpp's configuration was chosen, are in the [v3.0.0 release notes](releases/v3.0.0.md#comparison-inky-v300-against-stock-llamacpp). Earlier sprint-bench-era builds measured on the same setup (6.00 correct cards/h, 95% interval 3.10–10.48, `cc474897` / `c6c2360`; 6.50/h, R4) are listed in the notes as context, with their conditions. The v2.0.0 graphs were synthetic and are withdrawn.

## The dataset

| Source | Repository | Commit | Public |
|---|---|---|---|
| Card panel | «sprint-bench» | «sha» | «yes/no» |
| Card corpus | «sprint-card-corpus» | «sha» | «yes/no» |
| Corpus | «sprint-corpus» | «sha» | «yes/no» |

Panel: family «…», roster «…», order «…», seeds «…».

## Rerunning it

```sh
«build at the anchor commit; start inky serve with the anchor argv/env; run the harness; score»
```

Harness: «solver CLI and version, referee, nova-sprint version».

## Rules for any new number on this page

- It names the machine, the build, the workload, the metric and its interval.
- It links its receipt (run directory, record files, `/health` snapshot).
- A change to the default path is a delta against the anchor, measured on an M5 in mirrored rounds.
