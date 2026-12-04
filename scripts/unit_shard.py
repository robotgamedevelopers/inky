"""Run one shard of the unit test binary, so ci.yml's unit tests fit jobs of two minutes or less.

usage: unit_shard.py K/N TEST_BINARY [extra libtest args...]

The binary lists its tests (`--list --format terse`); the names are split into N shards, slowest first, each to the
shard with the least expected time so far (longest-processing-time first, ties to the lower shard), and shard K
runs with `--exact`. Every listed test is in exactly one shard, and the shard fails unless libtest reports every one
of its tests as passed or ignored, so no test can drop out of the split unnoticed.
"""
import re
import subprocess
import sys

# Seconds each of the slowest unit tests takes in the test profile (a Mac Studio, 2026-12-04; a GitHub-hosted Mac
# is about 2.6x slower). Only the balance depends on these: a renamed or new test still runs, at DEFAULT_SECONDS.
SLOW_TESTS = {
    "serve::block_cache::tests::multi_span_ikv_staged_stitches_extend_approx_chain_and_retain_reply_start": 20.8,
    "serve::block_cache::tests::kv_stitch_revisits_same_diagonal_past_single_token_edit_for_retained_and_ikv": 12.7,
    "serve::block_cache::tests::ikv_catalog_async_staging_and_corrupt_page_quarantine_preserve_invariants": 10.7,
    "serve::block_cache::tests::file_reuse::file_reuse_warm_repeat_takes_the_warm_path": 10.6,
    "serve::block_cache::tests::async_ikv_stitch_gets_the_same_approximate_provenance_as_a_ram_stitch": 10.4,
    "serve::tests::json_drafts_keep_the_masked_distribution_when_sampled": 7.6,
    "serve::block_cache::tests::kv4_and_sparse_topk_stitch_recomputes_wht2_sketches_for_retained_and_ikv": 6.1,
    "ikv::tests::ikv_roundtrip_inspect_and_unaligned_span_assembly_match_metal_layout": 5.6,
    "engine::sampling_tests::metal_dspark_reject_onehot_drafts_keep_the_target_distribution": 5.5,
    "serve::block_cache::tests::multi_span_retained_stitches_retain_approx_prompt_and_reply_starts": 3.3,
    "serve::block_cache::tests::approximate_starts_are_bound_to_owner_and_auth_scope_and_never_exact": 3.0,
    "serve::tests::snapshot_and_metrics_expose_eviction_causes_budget_and_spill_io_without_touching_health": 2.8,
    "serve::tests::reuse_telemetry_partial_disk_read_hit_with_failed_restore_and_singleflight_rebind": 2.8,
    "ikv::tests::ikv_cartridge_distinguishes_all_effective_backends_precisions_and_legacy_untagged": 2.5,
    "serve::tests::side_call_tools_zero_isolates_owner_prior_and_card_lease_and_reports_side_call_reasons": 2.4,
    "serve::block_cache::tests::sparse_topk_spill_compat_and_restore_sketch_recompute": 2.0,
    "ikv::tests::ikv_rejects_every_non_conformant_cartridge_rule_and_enforces_strict_dir_walk": 1.9,
}
DEFAULT_SECONDS = 0.15

RESULT_RE = re.compile(r"^test result: (\w+)\. (\d+) passed; (\d+) failed; (\d+) ignored; (\d+) measured; (\d+) filtered out")


def parse_shard(spec):
    m = re.fullmatch(r"([1-9][0-9]*)/([1-9][0-9]*)", spec)
    if not m or int(m.group(1)) > int(m.group(2)):
        raise ValueError(f"shard must be K/N with 1 <= K <= N, got {spec!r}")
    return int(m.group(1)), int(m.group(2))


def list_tests(listing):
    """Test names from `--list --format terse` output (benchmarks are not tests)."""
    names = [line[: -len(": test")] for line in listing.splitlines() if line.endswith(": test")]
    if len(set(names)) != len(names):
        raise ValueError("the test binary listed a test twice")
    return names


def partition(names, n, weights=SLOW_TESTS):
    shards = [[] for _ in range(n)]
    loads = [0.0] * n
    for name in sorted(names, key=lambda t: (-weights.get(t, DEFAULT_SECONDS), t)):
        k = min(range(n), key=lambda i: (loads[i], i))
        shards[k].append(name)
        loads[k] += weights.get(name, DEFAULT_SECONDS)
    return [sorted(s) for s in shards]


def check_result(output, expected):
    """The libtest summary must account for every test the shard asked for, each passed or ignored."""
    results = [m for m in map(RESULT_RE.match, output.splitlines()) if m]
    if len(results) != 1:
        raise ValueError(f"expected one libtest summary, found {len(results)}")
    status, passed, failed, ignored = results[0].group(1), *map(int, results[0].group(2, 3, 4))
    if status != "ok" or failed:
        raise ValueError(f"shard failed: {failed} failed")
    if passed + ignored != expected:
        raise ValueError(f"shard ran {passed} passed + {ignored} ignored of {expected} tests")
    return passed, ignored


def main(argv):
    if len(argv) < 2:
        raise ValueError(__doc__.strip().splitlines()[2])
    k, n = parse_shard(argv[0])
    binary, extra = argv[1], argv[2:]
    listing = subprocess.run([binary, "--list", "--format", "terse"], check=True, capture_output=True, text=True)
    names = list_tests(listing.stdout)
    shards = partition(names, n)
    assert sorted(t for s in shards for t in s) == sorted(names)
    mine = shards[k - 1]
    print(f"unit shard {k}/{n}: {len(mine)} of {len(names)} tests", flush=True)
    if not mine:
        return 0
    proc = subprocess.run([binary, *extra, "--exact", *mine], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    sys.stdout.write(proc.stdout)
    if proc.returncode != 0:
        raise ValueError(f"test binary exited {proc.returncode}")
    passed, ignored = check_result(proc.stdout, len(mine))
    print(f"unit shard {k}/{n}: {passed} passed, {ignored} ignored, all {len(mine)} accounted for")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except (ValueError, subprocess.CalledProcessError) as e:
        print(f"unit_shard: {e}", file=sys.stderr)
        sys.exit(1)
