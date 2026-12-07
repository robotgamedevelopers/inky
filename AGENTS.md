# Working on Inky

Inky serves Inkling 2 Mini to concurrent coding agents on Apple M5 Macs. v3.0.7 is the final planned point release. Maintain this tree for serious fixes. New engine development continues in [Tachikoma](https://github.com/robotgamedevelopers/tachikoma). The [release notes](docs/releases/v3.0.7.md) explain the transition.

## Build and establish a baseline

On macOS, install the toolchain in [rust-toolchain.toml](rust-toolchain.toml). Build from the checkout so the binary can report its source revision. Supply an Inkling 2 Mini GGUF separately. From the repository root:

```sh
cargo build --locked --release
./target/release/inky --version
./target/release/inky serve -m /path/to/model.gguf
```

Bare `inky` starts the same server. Check `GET /health` on the default loopback port 8090 for the build SHA and admitted capacity. Clients share lanes across the Messages and Chat Completions endpoints. For authentication, request limits, streaming and examples see the [operator guide](docs/README.md). The [fleet wrapper](docs/FLEET-SPRINT.md) supplies its own settings.

## What the release selects

| Setting | Ordinary v3.0.7 launch |
| --- | --- |
| Serve, run and chat | Flash preset, KV8, context 196608, reply budget 65536, low effort |
| Guidance and projection | Hidden-state LoopCD 0.3, adaptive logit weight 0, four-output Q8 projection |
| Server scheduling | 24 requested lanes, queue 128, 600-second response timeout, short-prefill-first and mixed LoopCD prefill |
| Cache and drafting | Ordinary prefix reuse available, shifted-span stitching off, prompt lookup off |
| CLI generation | Run and chat select greedy sampling. The server accepts sampling settings per request. |

Start with `select_default_sprint_tier` and `expand_flash_preset` in [src/main.rs](src/main.rs) when diagnosing defaults. `--flash` expands in argument order, so put overrides after it. `--no-preset` exposes the underlying parser defaults. `--exact` selects the deterministic path with FP16 KV. The Pro preset was removed. Keep the two inference modes and the existing public interface. Internal diagnostics and experimental switches have narrower eligibility than the mode itself.

## Follow a change through the code

| If the symptom concerns… | Start here | Check the boundary |
| --- | --- | --- |
| Rendered inputs, tool calls, streaming or cancellation | [server](src/serve.rs), [Messages translation](src/serve/messages.rs), [reply handling](src/serve/reply.rs) | Exercise both HTTP interfaces and client-visible finish reasons. Use the [record schema](docs/RECORD-FORMAT.md) to distinguish generation from successful delivery. |
| Admission, prefill starvation or low decode width | [live step planner](src/serve/step.rs), [dispatch trace](TRACE-FORMAT.md) | Compare active rows and prefill/decode time. The [scheduler spec guide](specs/CACHE_SCHEDULER.md) distinguishes the reference scheduler from the live planner. |
| Prefix hits, stale KV or memory pressure | [block cache](src/serve/block_cache.rs), [checkpoint code](src/serve/checkpoint.rs), [spill](src/spill.rs) | Check namespaces, pinned blocks, private tails and rollback. Run the relevant [ownership and cache trace checks](docs/TRACE-FORMAT.md). |
| Wrong tokens or a GPU regression | [engine](src/engine.rs), [fast-path reporting](src/engine/fast_paths.rs), [Metal kernels](src/kernels.metal), [prefill](src/prefill.metal) | Identify the dispatched path for the actual KV type, width and context. Compare to the exact path and keep lane-leak and stride negative controls. |
| Drafts frequently rejected or never issued | [DSpark](src/dspark.rs), [prompt lookup](src/prompt_lookup.rs), [verify](src/verify.rs) | Count eligible, proposed, verified and accepted work. Include verifier cost and the time to finish the last card. |

The [layer design](docs/DESIGN.md) explains why the pieces fit together. The [optimization history](docs/PERFORMANCE.md) records what earned a place in the release and where to find the unsuccessful trials. Keep frozen paths unless Glenn explicitly approves removal.

## Validate the property being changed

Run `cargo clippy --locked --bins -- -D warnings` and `cargo test --locked --bins --tests` for Rust changes. The [contributor guide](docs/CONTRIBUTING.md) separates portable tests from model-backed M5 checks. Preserve strict exact-mode invariance, golden results and cross-path agreement. For approximate paths check finite logits, command completion, numerical bounds and planted negative controls. For a change to modeled cache or scheduler behavior, update the corresponding trace and reversed witness with the implementation.

Measure inference changes at the intended width on a cool, mains-powered M5. Use matched inputs, reverse the run order and report repeats separately. The decision metric for the fast path is independently verified solves per elapsed hour. Report GPU rows/s and tokens/s alongside it when they explain the result. Preserve the machine, GGUF hash, effective options and panel so another maintainer can repeat the comparison.
