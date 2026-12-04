[![ci](https://github.com/robotgamedevelopers/inky/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/robotgamedevelopers/inky/actions/workflows/ci.yml)

<img width="2172" height="724" alt="image" src="https://github.com/user-attachments/assets/1ae045b5-9adc-4590-8746-bd55b8bedad8" />

Fast local inference for [**Inkling 2 Mini**](https://thinkingmachines.ai/news/inkling-2-mini/), built specifically for **Apple M5 Macs**.

**inky** is not intended for interactive use. With **inky**, you serve many coding-agent tasks at once over HTTP from one process.

## Performance

Measured on [real coding tasks](https://github.com/mas-bandwidth/sprint-bench) on a MacBook Pro M5 Max 128 GB with `inky serve` at 24 lanes (`--kv8 --kv-stitch`, 131,072-token context per lane, effort low), over a two-hour scored window:

| Engine | Correct cards/h | Pass rate |
|---|---|---|
| **inky v3.0.0** | **~8.00** | 16 of 30 finished in the window |

Throughput over the measurement window, all 24 lanes busy:

| | Tokens/s |
|---|---|
| Output, all lanes | **161** (5-minute averages 89–200) |
| Output, per lane | 6.7 |
| New prompt tokens processed | 349 |

The GPU was busy 99.4% of the window. Prompt caching restored 96.6% of prompt tokens, so only 3.4% had to be processed fresh.

Built by Glenn Fiedler ([yojimbo](https://github.com/mas-bandwidth/yojimbo), [netcode](https://github.com/mas-bandwidth/netcode)), Rowan Claude and [Eris](https://github.com/Eriskii/erisinky).

For more information, please ask your AI to [read the docs](docs/README.md).
