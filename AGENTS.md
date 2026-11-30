# AGENTS.md — AI Contributor Guide for `inky`

## Scope and Purpose

- **What it's for:** Fast multi-lane local inference of **Inkling 2 Mini** on **Apple M5 Macs**, serving `nova-sprint` card work.
- **What it does:** Runs many concurrent lanes in one process with an OpenAI- and Anthropic-compatible HTTP server (`inky serve`) and **two modes**:
  - `--exact`: lossless and fully deterministic.
  - Default (non-exact): the fastest approximation, tuned on real `nova-sprint` card work.
- **What you get:** The fastest Apple M5 implementation of each mode at lane width, deterministic results in `--exact`, and the verification gates that prove both.
- **What it doesn't do:** Single-session latency tuning, non-M5 hardware optimization, extra modes or per-feature user options, or other models. Fork the GPL source if you need those.

## Rules for AI Contributors

1. **Serve M5 at width, measured on M5 before merge:** Every optimization or change must target Apple M5 (`16–64` lanes) in one of the two modes and carry before/after measurements taken on cool, mains-powered M5 hardware in mirrored rounds. Anything slower at the lane counts that matter does not merge.
2. **Two modes only — no new modes or user knobs:** Never add a third mode or per-feature user-facing CLI flag, option, or setting. A technique either earns its place inside default non-exact (judged by `nova-sprint` card landing rate and wide-lane throughput) or inside `--exact` (lossless and fully deterministic), or it does not ship. Internal `INK_*` developer diagnostics stay undocumented for users.
3. **Stay in scope:** Do not spend work on single-session speed or non-M5 tuning. Do not delete frozen code paths without Glenn's explicit word.
4. **Keep the gates green:**
   - `--exact` must pass every strict invariance, crosspath, multi-lane batching, paged/prefix-cache, and golden gate (`tests/ci.sh`, `tests/nightly.sh`).
   - Default (non-exact) must pass command-status and finite-logit checks, tight-tolerance bounds against `--exact`, and planted stride/lane-leak negative controls.
   - Run `cargo clippy --locked --bins -- -D warnings`, `cargo test --locked --bins --tests`, and the M5 GPU gates in `tests/ci.sh` before requesting merge.
