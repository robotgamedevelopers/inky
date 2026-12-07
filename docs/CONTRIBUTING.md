# Contributing Without an M5 Mac

Inky v3.0.7 is in maintenance. Start with the [source map and release defaults](../AGENTS.md). Use a Mac for the main Rust crate, which links Apple frameworks. The portable Go harnesses, standalone parser fuzz target and Rust-to-TLA+ trace checks can also run on Linux. Live inference requires Metal and model weights. M5-specific kernel gates and the published throughput comparisons require an M5.

## What Runs Everywhere vs What Needs an M5

| Machine | Supported Validation |
|---|---|
| **Any Apple Silicon or Intel Mac (no M5 needed)** | Full `cargo build --locked`, `cargo test --locked --bins --tests` (CPU unit tests, HTTP framing/auth/deadline tests, 10,000-mutation GGUF/tokenizer fuzz suite), `cargo publish --locked --dry-run`, all Go `-race` suites, and all TLA+ model & trace-mutation checks. Metal shaders compile at runtime (`newLibraryWithSource`), so compiling and running unit tests requires no M5 GPU or model weights. |
| **Linux (`x86_64` or `aarch64`)** | Workflow/release gate tests (`tests/test_release_ci.py`), Go `-race` suites (`soak_client`, `tools/load`, `tools/inkconvert`, `tests/fleetcheck` with `bubblewrap`, `tests/servecheck`, `tools/replay`), TLA+ model & trace checks (`scripts/check-tla-tiers.sh`, `scripts/check-tla.sh`), and `cargo-fuzz` against `fuzz/fuzz_targets/gguf_load.rs` (GGUF + BPE tokenizer parser without Metal). |
| **Apple M5 Mac (self-hosted nightly CI: `release-cpu`, `unit-extras`, `tla-layout-nightly`, `m5-full`)** | Live GPU logit agreement against `llama.cpp` (`tests/ci.sh`), GPU negative-control sabotage gates (`INK_*_SABOTAGE=1`), long poisoned-pool & SSD-spill gates (`tests/nightly.sh`), golden logit hashes (`tests/golden.sh`), and live `inky serve` HTTP/SSE probes (`tests/serve.sh`, `tests/serve-negative.sh`). |

## 1. macOS (Without an M5 GPU or Model File)

```sh
# CPU unit & integration tests (debug assertions + overflow checks + 10K GGUF/tokenizer fuzzer)
RUSTFLAGS="-D warnings" cargo test --locked --bins --tests

# Verify the serve header policy test runs and passes
cargo test --locked --bins serve_header_policy

# Verify crates.io packaging allowlist and metadata
cargo publish --locked --dry-run
```

## 2. Linux or macOS: Go `-race` Tool & Harness Suites

Requires Go `1.26+` (and `bubblewrap` on Linux for `tests/fleetcheck` sandbox tests):

```sh
python3 tests/test_release_ci.py
go test -race tests/soak_client.go tests/soak_client_test.go
(cd tools/load && go test -race ./...)
(cd tools/inkconvert && go test -race ./...)
(cd tests && go vet ./fleetcheck/... && go test -race ./fleetcheck/...)
(cd tests && go vet ./servecheck && go test -race ./servecheck)
(cd tools/replay && go vet ./... && go test -race ./...)
(cd tools/runnertrust && go vet ./... && go test -race ./... && go run . ../../.github/workflows)
```

## 3. Linux or macOS: TLA+ Models, Reversed Witnesses, and Trace Mutants

Requires Java `21+` (`scripts/check-tla.sh` downloads the SHA-256-pinned `tla2tools.jar` from this repository's `tla-tools-fdffef24` release and verifies it) and `rustc`:

```sh
# Verify every TLA+ spec, witness, and trace mutant is wired into exactly one CI tier
scripts/check-tla-tiers.sh
scripts/check-tla-tiers.sh --self-test

# The per-pull-request tier (.github/workflows/tla.yml runs each layout part and each trace script as a job of its own:
# blocks, blocks-layout, blocks-wide, blocks-bypass, blocks-thinkcap, blocks-defer, blocks-pool, blocks-mixed, grouped, model-NAME, trace-NAME; layout and traces run them all here)
TLA_JAR_CACHE="$HOME/.cache/inky-tla" scripts/check-tla.sh memmode
TLA_JAR_CACHE="$HOME/.cache/inky-tla" scripts/check-tla.sh layout
TLA_JAR_CACHE="$HOME/.cache/inky-tla" scripts/check-tla.sh traces
TLA_JAR_CACHE="$HOME/.cache/inky-tla" scripts/check-tla.sh trace-serve-step   # one trace script alone

# Nightly exhaustive models (requires >= 12 GiB RAM for -Xmx8g on scheduler)
TLA_NIGHTLY=1 TLA_JAR_CACHE="$HOME/.cache/inky-tla" scripts/check-tla.sh layout-nightly
TLA_NIGHTLY=1 TLC_WORKERS=4 TLA_JAR_CACHE="$HOME/.cache/inky-tla" scripts/check-tla.sh scheduler
```

## 4. Linux or macOS: `cargo-fuzz` on GGUF & Tokenizer (`fuzz/`)

`fuzz/` is a standalone workspace targeting `src/gguf.rs` and `src/tokenizer.rs` with zero Metal/`objc2` dependencies:

```sh
cargo +nightly fuzz run --fuzz-dir fuzz gguf_load -- -max_total_time=60
```

## 5. M5 Hardware Gates (Maintainer / Self-Hosted Runner Reference)

On an M5 Mac with `Inkling-2-Mini-Q4_K_M.gguf` and reference logits in `~/inky-ci/ref`:

```sh
cargo build --locked --release
INKY_BIN=./target/release/inky tests/ci.sh full
tests/serve.sh
tests/serve-negative.sh tests/serve.sh
```

`tests/ci.sh pr` runs the quicker subset of `tests/ci.sh full`.

Every pull request, outside ones included, runs the `unit` and `smoke` checks of `.github/workflows/ci.yml` (`unit` passes when clippy, one build of the tests, the integration tests and the four shards of the unit tests in `scripts/unit_shard.py` all passed, each its own job of two minutes or less), the TLA+ tier of `.github/workflows/tla.yml` (every trace check and every model check that fits a job of two minutes or less, one job per part, plus the tier-coverage check) and the few-second `runner-trust` check, all on GitHub-hosted runners. Everything else (the Go suites, the exhaustive `layout-nightly` and `scheduler` TLA+ parts, the unit extras, the release-profile build and every GPU and serve gate) runs in `.github/workflows/nightly.yml` on the fleet's self-hosted runners, on `main` and on `sprint-bench/fast`, and the dependency audit runs daily; no self-hosted runner runs pull-request code. `.github/workflows/runner-trust.yml` keeps it that way: on `pull_request_target` it runs main's `tools/runnertrust` over the pull request's workflow files, on a GitHub-hosted runner, and fails when a job that may run on a self-hosted runner could be started by anything other than `schedule`, `workflow_dispatch` or `push` to main. A job-level `if:` does not count, because on `pull_request` the pull request supplies the workflow file.
