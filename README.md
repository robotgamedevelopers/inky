[![ci](https://github.com/robotgamedevelopers/inky/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/robotgamedevelopers/inky/actions/workflows/ci.yml)

<img width="2172" height="724" alt="image" src="https://github.com/user-attachments/assets/1ae045b5-9adc-4590-8746-bd55b8bedad8" />

Fast local inference for [**Inkling 2 Mini**](https://thinkingmachines.ai/news/inkling-2-mini/), built specifically for **Apple M5 Macs**.

> **inky targets the M5 family** (M5, M5 Pro, M5 Max, and next the M5 Ultra): its kernels use the M5 GPU's neural accelerators.

With **inky**, you can:

* Run Thinking Machines' Inkling 2 Mini on an M5 Mac
* Serve many coding-agent tasks at once over HTTP from one process

## Performance

Measured on real coding cards on «machine», `inky serve` at «lanes» lanes:

| Engine | Correct cards/h (95% interval) | Pass rate |
|---|---|---|
| **inky v3.0.0** | **«x.x» («a–b»)** | «p / n» |
| stock llama.cpp, best configuration, same cards and GGUF | «x.x» («a–b») | «p / n» |

Cards: «n» from «sprint-bench» at «sha». Every card's end cause is counted. To rerun it, and for the receipts, see the [v3.0.0 release notes](docs/releases/v3.0.0.md).

Built by Glenn Fiedler ([yojimbo](https://github.com/mas-bandwidth/yojimbo), [netcode](https://github.com/mas-bandwidth/netcode)), Rowan Claude and [Eris](https://github.com/Eriskii/erisinky).

For more information, please ask your AI to [read the docs](docs/README.md).
