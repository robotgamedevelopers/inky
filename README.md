[![ci](https://github.com/robotgamedevelopers/inky/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/robotgamedevelopers/inky/actions/workflows/ci.yml)

<img width="2172" height="724" alt="image" src="https://github.com/user-attachments/assets/1ae045b5-9adc-4590-8746-bd55b8bedad8" />

Fast local inference for [**Inkling 2 Mini**](https://thinkingmachines.ai/news/inkling-2-mini/), built specifically for **Apple M5 Macs**.

**inky** runs wide across multiple lanes for maximum throughput. It's best if you have at least 128GB of memory.

Not intended for interactive use. Instead, use it as part of a work system like [nova sprint](https://github.com/mas-bandwidth/nova-sprint).

### Sprint Bench

Inkling 2 Mini on a MacBook Pro M5 Max with 128 GB of memory. Each run uses the same 100 cards, 24 concurrent agents, and a 30-minute limit per card. [Sprint Bench v0.1.0](https://github.com/mas-bandwidth/sprint-bench/releases/tag/v0.1.0)

| Inky | Effort | Cards solved | Full run | Output tok/s | New prompt tok/s | Full-width time |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| v3.0.3 | low | 93/100 | 39m 56s | 114.7 | 1,435.4 | 116.0 s |

Two finished solutions failed the tests. Five agents timed out, including one that had already written a passing Go solution.

A card counts as solved when the agent finishes within the time limit and its code passes all tests.

Both token rates use the same one-second intervals with all 24 engine lanes occupied. Measurement starts 30 seconds after the first 24 cards reach the model at full width and ends before the last card is dispatched. New prompt tokens count only tokens the engine computes. Full run time includes warm-up and the final cards.

Built by Glenn Fiedler ([yojimbo](https://github.com/mas-bandwidth/yojimbo), [netcode](https://github.com/mas-bandwidth/netcode)), Rowan Claude and [Eris](https://github.com/Eriskii/erisinky).

For more information, please ask your AI to [read the docs](docs/README.md).
