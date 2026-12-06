[![ci](https://github.com/robotgamedevelopers/inky/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/robotgamedevelopers/inky/actions/workflows/ci.yml)

<img width="2172" height="724" alt="image" src="https://github.com/user-attachments/assets/1ae045b5-9adc-4590-8746-bd55b8bedad8" />

Fast local inference for [**Inkling 2 Mini**](https://thinkingmachines.ai/news/inkling-2-mini/), built specifically for **Apple M5 Macs**.

**inky** runs wide across multiple lanes for maximum throughput. It's best if you have at least 128GB of memory.

Not intended for interactive use. Instead, use it as part of a work system like [nova sprint](https://github.com/mas-bandwidth/nova-sprint).

### Flash performance

**v3.0.4 Flash solved all 24 cards in 6m 15s, a 66.9% increase in correct cards/hour over vanilla v3.0.3.** Each configuration ran once on the same frozen Fast 24, using the same M5 Max MacBook, model, card order, seeds and ten-minute solver deadline. The native referee checked each submission.

| Configuration | Correct cards | Wall time | Correct cards/hour |
| --- | ---: | ---: | ---: |
| Vanilla v3.0.3 | 23/24 | 10m 00s | 138.0 |
| Candidate with experimental features off | 24/24 | 9m 10s | 157.2 |
| v3.0.4 Flash configuration | 24/24 | 6m 15s | **230.4** |

The measured candidate used the same switches that ship in the Flash preset. [Benchmark details](docs/releases/v3.0.4.md)

### Sprint presets

Use `inky serve --flash` or `inky serve --pro` for a Sprint tier. Both use KV8, KV stitching, 24 lanes, a queue of 128, a 196,608-token context and a 65,536-token output limit. Flash defaults to low effort (0) and a 10-minute response timeout. Pro defaults to max effort (0.99) and a one-hour response timeout. Sprint sets the whole-card deadline separately and should send the matching effort and temperature zero. A card can make several requests.

`inky run` and `inky chat` also accept the presets and use greedy decoding. Put explicit overrides after the preset. Tune each tier on correctly solved cards per wall-clock hour on its own fixed deck, including time spent on failures.

The Flash server preset uses the stock 1,024-token sliding attention window, adaptive LoopCD 0.5 with raw top-two selection, hidden-state contrast 0.3, four-output Q8 projection, and both mixed-prefill scheduling options. It enables prompt lookup with a minimum three-token suffix, four draft tokens and packed verification. Requests with nonzero adaptive LoopCD use ordinary guided decode. To compare lookup on the same preset, use `inky serve --flash --loopcd 0 --loopcd-hidden 0`. To disable lookup and its dependent options, use `--no-prompt-lookup`. Pro has independent defaults. For example, `inky serve --pro -c 131072 --effort high` overrides its context and effort.

Performance on [real coding tasks](https://github.com/robotgamedevelopers/sprint-bench) on a MacBook Pro M5 Max 128GB, 24 lanes wide:

| measurement | tokens/sec |
| --- | :---: |
| Output tokens across all lanes | **114.7** |
| New prompt tokens processed | 1,435.4 |

Built by Glenn Fiedler ([yojimbo](https://github.com/mas-bandwidth/yojimbo), [netcode](https://github.com/mas-bandwidth/netcode)), Rowan Claude, [Eris](https://github.com/Eriskii/erisinky), and [Chris Patil](https://github.com/chrispatil/inkling-2-mini-metal-kernel-tuning), whose Strata kernel tuning work contributed the four-output Q8 projection idea.

[Youssof Altoukhi](https://github.com/youssofal/MTPLX) explored draft-vocabulary shortlists in MTPLX, inspiring the optional neural drafter shortlist.


For more information, please ask your AI to [read the docs](docs/README.md).
