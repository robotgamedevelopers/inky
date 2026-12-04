[![ci](https://github.com/robotgamedevelopers/inky/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/robotgamedevelopers/inky/actions/workflows/ci.yml)

<img width="2172" height="724" alt="image" src="https://github.com/user-attachments/assets/1ae045b5-9adc-4590-8746-bd55b8bedad8" />

Fast local inference for [**Inkling 2 Mini**](https://thinkingmachines.ai/news/inkling-2-mini/), built specifically for **Apple M5 Macs**.

> **inky targets the M5 family** (M5, M5 Pro, M5 Max, and next the M5 Ultra): its kernels use the M5 GPU's neural accelerators.

With **inky**, you can:

* Run Thinking Machines' Inkling 2 Mini on an M5 Mac
* Serve many coding-agent tasks at once over HTTP from one process

## Performance

Measured on real coding cards on a MacBook Pro M5 Max (128 GB), `inky serve` at 24 lanes (`--kv8 --kv-stitch`, 131,072-token context per lane, effort low), over a two-hour scored window:

| Engine | Correct cards/h (95% interval) | Pass rate |
|---|---|---|
| **inky v3.0.0** | **8.00 (4.57–12.99)** | 16 of 30 finished in the window |

16 cards passed both checks (13 Pro, 3 Flash). Of 54 assigned, 1 failed, 13 hit their deadline and 24 were stopped at the cutoff. Scored binary SHA-256 `88db9817…`, `build_sha` `2d94c87e`. For the configuration and receipts, see the [v3.0.0 release notes](docs/releases/v3.0.0.md).

Built by Glenn Fiedler ([yojimbo](https://github.com/mas-bandwidth/yojimbo), [netcode](https://github.com/mas-bandwidth/netcode)), Rowan Claude and [Eris](https://github.com/Eriskii/erisinky).

For more information, please ask your AI to [read the docs](docs/README.md).
