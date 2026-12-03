[![ci](https://github.com/robotgamedevelopers/inky/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/robotgamedevelopers/inky/actions/workflows/ci.yml)

<img width="2172" height="724" alt="image" src="https://github.com/user-attachments/assets/1ae045b5-9adc-4590-8746-bd55b8bedad8" />

Fast local inference for [**Inkling 2 Mini**](https://thinkingmachines.ai/news/inkling-2-mini/), built specifically for **Apple M5 Macs**.

> **inky targets the M5 family** (M5, M5 Pro, M5 Max, and next the M5 Ultra): its kernels use the M5 GPU's neural accelerators.

With **inky**, you can:

* Run Thinking Machines' Inkling 2 Mini on an M5 Mac
* Serve many coding-agent tasks at once over HTTP from one process
* Run many lanes in one process

## Results on real work

inky v3.0.0 is measured on real coding cards, not synthetic benchmarks: «x.x» correct cards per hour (95% interval «a–b») on «machine», «lanes» lanes, over «n» cards from a pinned card panel. Every card's end cause is counted. See [PERFORMANCE.md](docs/PERFORMANCE.md) for the method and the dataset, and the [v3.0.0 release notes](docs/releases/v3.0.0.md) for what changed and how it was checked.

Built by Glenn Fiedler ([yojimbo](https://github.com/mas-bandwidth/yojimbo), [netcode](https://github.com/mas-bandwidth/netcode)), Rowan Claude and [Eris](https://github.com/Eriskii/erisinky).

For more information, please ask your AI to [read the docs](docs/README.md).
