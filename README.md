[![ci](https://github.com/robotgamedevelopers/inky/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/robotgamedevelopers/inky/actions/workflows/ci.yml)

<img width="2172" height="724" alt="image" src="https://github.com/user-attachments/assets/1ae045b5-9adc-4590-8746-bd55b8bedad8" />

Fast local inference for [**Inkling 2 Mini**](https://thinkingmachines.ai/news/inkling-2-mini/), built specifically for **Apple M5 Macs**.

**inky** runs wide across multiple lanes for maximum throughput. It's best if you have at least 128GB of memory.

Not intended for interactive use. Instead, use it as part of a work system like [nova sprint](https://github.com/mas-bandwidth/nova-sprint).

Performance on [sprint bench](https://github.com/robotgamedevelopers/sprint-bench) flash tier on a MacBook Pro M5 Max 128GB, 24 lanes wide:

| configuration | correct cards/hour | new prompt tokens/sec | output tokens/sec |
| --- | ---: | ---: | ---: |
| inky v3.0.7 | 248.4 | 765.3 | 222.2 |

Built by Glenn Fiedler ([yojimbo](https://github.com/mas-bandwidth/yojimbo), [netcode](https://github.com/mas-bandwidth/netcode)), Rowan Claude, [Eris](https://github.com/Eriskii/erisinky), [Chris Patil](https://github.com/chrispatil/inkling-2-mini-metal-kernel-tuning), and [Youssof Altoukhi](https://github.com/youssofal/MTPLX).

For more information, please ask your AI to [read the docs](docs/README.md).

If you find this useful, please [support our work](https://patreon.com/masbandwidth).
