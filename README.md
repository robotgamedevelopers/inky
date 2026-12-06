[![ci](https://github.com/robotgamedevelopers/inky/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/robotgamedevelopers/inky/actions/workflows/ci.yml)

<img width="2172" height="724" alt="image" src="https://github.com/user-attachments/assets/1ae045b5-9adc-4590-8746-bd55b8bedad8" />

Fast local inference for [**Inkling 2 Mini**](https://thinkingmachines.ai/news/inkling-2-mini/), built specifically for **Apple M5 Macs**.

On a 128 GB MacBook Pro M5 Max with all 24 lanes active, **v3.0.3** delivered **114.7 output tokens/s** and **1,435.4 new prompt tokens/s** on the 100-card Sprint Bench run. Replaying 150 fixed requests from the same cards delivered **32.8 output tokens/s** and **1,883.9 new prompt tokens/s**. [Benchmark details](#sprint-bench)

**inky** runs wide across multiple lanes for maximum throughput. It's best if you have at least 128GB of memory.

Not intended for interactive use. Instead, use it as part of a work system like [nova sprint](https://github.com/mas-bandwidth/nova-sprint).

### Sprint Bench

Inkling 2 Mini on a MacBook Pro M5 Max with 128 GB of memory. Each run uses the same 100 cards, 24 concurrent agents, and a 30-minute limit per card. [Sprint Bench v0.1.0](https://github.com/mas-bandwidth/sprint-bench/releases/tag/v0.1.0)

| Inky | Effort | Cards solved | Full run | Output tok/s | New prompt tok/s | Full-width time | Longest stretch |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v3.0.1 | low | 94/100 | 40m 23s | 62.6 | 1,035.4 | 53.9 s | 9.0 s |
| v3.0.2 | low | 92/100 | 40m 14s | 70.2 | 1,234.0 | 61.0 s | 6.0 s |
| v3.0.3 | low | 93/100 | 39m 56s | 114.7 | 1,435.4 | 116.0 s | 37.0 s |

A card counts as solved when the agent finishes within the time limit and its code passes all tests. We also checked the code saved at timeout. One v3.0.3 agent had already written a passing Go solution, bringing the number of working programs to 94, 92, and 94 for v3.0.1, v3.0.2, and v3.0.3 respectively.

Both token rates use the same one-second intervals with all 24 engine lanes occupied. Measurement starts 30 seconds after the first 24 cards reach the model at full width and ends before the last card is dispatched. New prompt tokens count only tokens the engine computes. Full run time includes warm-up and the final cards. Both rates rose across these runs. Full width lasted at most nine seconds at a stretch on v3.0.1 and six seconds on v3.0.2, which limits the speed comparison.

#### Fixed-request replay

We replayed the same 150 recorded model requests from the 100 cards on both releases, keeping requests queued for all 24 lanes. Both releases finished all 150. The elapsed time includes startup and drain. The token rates use only full-width intervals after warm-up while requests were still queued.

| Inky | Elapsed | Output tok/s | New prompt tok/s | Full-width time | Longest stretch |
| --- | ---: | ---: | ---: | ---: | ---: |
| v3.0.2 | 8m 51s | 36.2 | 1,351.8 | 232.0 s | 9.0 s |
| v3.0.3 | 6m 43s | 32.8 | 1,883.9 | 122.0 s | 25.0 s |

v3.0.3 finished this workload 24% sooner. During the full-width intervals it computed 39% more new prompt tokens per second and emitted 9% fewer output tokens per second.

Built by Glenn Fiedler ([yojimbo](https://github.com/mas-bandwidth/yojimbo), [netcode](https://github.com/mas-bandwidth/netcode)), Rowan Claude and [Eris](https://github.com/Eriskii/erisinky).

For more information, please ask your AI to [read the docs](docs/README.md).
