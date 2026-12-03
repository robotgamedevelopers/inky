# v3.0.0 documentation rebuild: inventory and plan (working file, deleted before merge)

Run this after the anchor headline and the llama.cpp comparison are in. Git history keeps everything that is deleted.

## Inventory

Verdicts: **keep** (accurate, current), **rewrite** (rebuild against the anchor code), **delete** (v2-era or synthetic; history keeps it).

| File | Verdict | Why |
|---|---|---|
| `README.md` | rewrite | KISS: what inky is, how to run it, v3 results vs stock llama.cpp with the dataset, how to rerun. The banner image (`user-attachments`) stays unless Glenn says otherwise |
| `AGENTS.md` | keep | contributor rules; check rule 4's gate list against `tests/ci.sh` |
| `docs/README.md` | rewrite | the engine guide from Eris's inkling: the CLI/serve reference stays and is checked against the source; the single-stream speed history ("How it is fast", "Where the limits are", the `--kv-disk` speed table) goes |
| `docs/PERFORMANCE.md` | rewrite | becomes the v3 results page (already a stub on this branch) |
| `docs/DESIGN.md` | rewrite | the lanes design, rebuilt to the anchor code; 16 lines of tok/s and ratios from v0.2/v1 measurements go |
| `docs/LANE-SWEEP.md` | delete | v0.2.15-era synthetic-fixture lane sweep |
| `docs/QUALITY-REPLAY.md` | delete | early quality replay and effort sweep; superseded by sprint-bench scoring |
| `docs/SOAK-QUALIFICATION.md` | delete or fold | layer-8 qualification record; fold any still-true procedure into CONTRIBUTING |
| `docs/FLEET-SPRINT.md` | delete | layer-7 fleet gate on v0.2.3 |
| `docs/SHARED-PREFIX.md` | rewrite or delete | keep only if the shipped code still matches the design |
| `docs/DSPARK.md` | rewrite | opt-in arm: short design and status, no projected speed |
| `docs/LINKED-REPLAY.md` | keep | check against `tools/replay` |
| `docs/RECORD-FORMAT.md` | keep | schema v2; check field names against `src/record.rs` |
| `docs/fast-path-audit.md` | rewrite | regenerate at the anchor commit (it is pinned to `db68d85`); it is the anchor's fast-path receipt |
| `docs/CONTRIBUTING.md` | keep | check commands and CI job names against the workflows |
| `docs/RELEASE-TAG-PROTECTION.md` | keep | matches `release.yml` and `scripts/release_ci.py` |
| `docs/MAIN-NATIVE-RULESET.md` | keep | repository ruleset |
| `docs/DEAD-CODE.md` | keep | ledger; `tests/dead_code_ledger.rs` reads it |
| `docs/TRACE-FORMAT.md`, `TRACE-FORMAT.md` (root) | keep, move | two different formats (TLA+ trace, dispatch trace); move the root file to `docs/DISPATCH-TRACE.md` |
| `docs/ROADMAP.md`, `docs/roadmap.sexp` | keep | rendered roadmap; add the anchor rows' evidence when filled |
| `docs/releases/v0.1.0.md` … `v2.0.4.md` (27 files) | delete | v2-era and earlier notes with synthetic benchmarks; the GitHub releases keep their own bodies |
| `docs/releases/v3.0.0.md` | keep | the skeleton on this branch, filled from receipts |
| `docs/assets/*.svg` (6 charts) | deleted on this branch | synthetic lane and context charts |
| `specs/README.md`, `specs/RESULTS.md`, `specs/CACHE_SCHEDULER.md`, `specs/memmode/README.md` | keep | TLA+ docs; `specs/RESULTS.md` re-run at the anchor commit |
| `ref/*.txt`, `tests/golden-m5-*.txt` | keep | test fixtures, not docs |

Before deleting, check for readers (code comments cite `LANE-SWEEP.md` in `scripts/inky-fleet-serve.sh`, `SHARED-PREFIX.md` in `src/main.rs` and `src/prefix.rs`; repoint them): `git grep` every deleted path in `src`, `tests`, `scripts`, `tools`, `.github` and `docs/roadmap.sexp` evidence. `scripts/release_ci.py` needs only `docs/releases/<tag>.md` for the tag being released, so deleting the old notes does not break the release.

## Rebuild

1. Base: the anchor commit on `sprint-bench/fast`. Do it on one branch, `rowan/docs-v3`, after the numbers are in.
2. KISS. README covers what inky is, how to run it, the v3 results against stock llama.cpp with the dataset, and how to rerun. docs/README.md is the reference. DESIGN.md is how lanes work.
3. Behaviour must match code. Generate or check every list from the source:
   - CLI flags: `inky --help`, `inky serve --help` (and `src/main.rs` `parse_cli_args` / `parse_serve`)
   - `INK_*` variables: user docs name none (AGENTS.md rule 2) except those the release notes call out
   - `/health` and `/v1/models` fields: `health_response_with_auth` and the models handler in `src/serve.rs`
   - record fields: `src/record.rs` against `docs/RECORD-FORMAT.md`
   - defaults: `ServeOpts` defaults and the `tunings/` files
4. No number without a receipt (machine, build, workload, metric, interval).
5. Cold read: a fresh agent with no context reads the rebuilt docs against the code at the anchor commit. It lists every claim that is unsupported, stale or wrong. Fix them, then merge.
6. Then delete this file.
