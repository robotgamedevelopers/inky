[![ci](https://github.com/robotgamedevelopers/inky/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/robotgamedevelopers/inky/actions/workflows/ci.yml)

<img width="2172" height="724" alt="image" src="https://github.com/user-attachments/assets/1ae045b5-9adc-4590-8746-bd55b8bedad8" />

Fast local inference for [**Inkling 2 Mini**](https://thinkingmachines.ai/news/inkling-2-mini/), built specifically for **Apple M5 Macs**.

**inky** runs wide across multiple lanes for maximum throughput. It's best if you have at least 128GB of memory.

Not intended for interactive use. Instead, use it as part of a work system like [nova sprint](https://github.com/mas-bandwidth/nova-sprint).

Use `inky serve --flash` or `inky serve --pro` for a Sprint tier. Both use KV8, KV stitching, 24 lanes, a queue of 128, a 196,608-token context and a 65,536-token output limit. Flash defaults to low effort (0) and a 10-minute response timeout. Pro defaults to max effort (0.99) and a one-hour response timeout. Sprint sets the whole-card deadline separately and should send the matching effort and temperature zero. A card can make several requests.

`inky run` and `inky chat` also accept the presets and use greedy decoding. Put explicit overrides after the preset. Tune each tier on correctly solved cards per wall-clock hour on its own fixed deck, including time spent on failures.

The Flash server preset uses the stock 1,024-token sliding attention window, adaptive LoopCD 0.5 with raw top-two selection, hidden-state contrast 0.3, four-output Q8 projection, and both mixed-prefill scheduling options. It enables prompt lookup with a minimum three-token suffix, four draft tokens and packed verification. Requests with nonzero adaptive LoopCD use ordinary guided decode. To compare lookup on the same preset, use `inky serve --flash --loopcd 0 --loopcd-hidden 0`. To disable lookup and its dependent options, use `--no-prompt-lookup`. Pro has independent defaults. For example, `inky serve --pro -c 131072 --effort high` overrides its context and effort.

On the frozen Fast 24, Flash solved 24 cards in 375.0 seconds (230.4 correct cards/hour). Vanilla v3.0.3 solved 23 in 600.0 seconds (138.0/hour). Both runs used the same MacBook, cards, order, seeds and ten-minute solver deadline. [v3.0.4 measurements](docs/releases/v3.0.4.md)

Performance on [real coding tasks](https://github.com/robotgamedevelopers/sprint-bench) on a MacBook Pro M5 Max 128GB, 24 lanes wide:

| measurement | tokens/sec |
| --- | :---: |
| Output tokens across all lanes | **114.7** |
| New prompt tokens processed | 1,435.4 |

Built by Glenn Fiedler ([yojimbo](https://github.com/mas-bandwidth/yojimbo), [netcode](https://github.com/mas-bandwidth/netcode)), Rowan Claude and [Eris](https://github.com/Eriskii/erisinky).

[Youssof Altoukhi](https://github.com/youssofal/MTPLX) explored draft-vocabulary shortlists in MTPLX, inspiring the optional neural drafter shortlist.

[Chris Patil](https://github.com/chrispatil/inkling-2-mini-metal-kernel-tuning) contributed the four-output Q8 projection idea through his Strata kernel tuning work.

For more information, please ask your AI to [read the docs](docs/README.md).
