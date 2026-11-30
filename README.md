[![ci](https://github.com/robotgamedevelopers/inky/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/robotgamedevelopers/inky/actions/workflows/ci.yml)

<img width="2172" height="724" alt="image" src="https://github.com/user-attachments/assets/1ae045b5-9adc-4590-8746-bd55b8bedad8" />

Fast local inference for [**Inkling 2 Mini**](https://thinkingmachines.ai/news/inkling-2-mini/), built specifically for **Apple M5 Macs**.

> **inky targets the M5 family** (M5, M5 Pro, M5 Max, and next the M5 Ultra): its kernels use the M5 GPU's neural accelerators, and every performance number is measured on an M5 Max.

With **inky**, you can:

* Run Thinking Machines' Inkling 2 Mini on an M5 Mac
* Serve many coding-agent tasks at once over HTTP from one process
* Gain additional throughput when using multiple lanes so you get done faster!

**Determinism modes:** `--exact`: lossless and fully deterministic. Default: fast, lossy, run-to-run deterministic.

[![Throughput vs. parallel lanes at 256K context on Apple M5 Max (128 GB)](docs/assets/readme-lanes-speed.svg)](docs/PERFORMANCE.md)

Built by Glenn Fiedler ([yojimbo](https://github.com/mas-bandwidth/yojimbo), [netcode](https://github.com/mas-bandwidth/netcode)), Rowan Claude and [Eris](https://github.com/Eriskii/erisinky).

For more information, please ask your AI to [read the docs](docs/README.md).
