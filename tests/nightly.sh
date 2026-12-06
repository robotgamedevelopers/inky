#!/bin/zsh
# tests/nightly.sh: the long GPU gates, too slow for a pull request; .github/workflows/nightly.yml runs them on the
# M5 Mac after `cargo build --release`. Each line is one gate; every one runs, and any failure fails the night.
#  - planted-bug negative controls for check, binv, lanes, and dbatch (each must exit 1 with its exact failure line;
#    a crash or any other exit code fails the gate).
#  - inky poolgate, long: 17 lanes over ServeBlockCache, prompts of 1067 tokens in chunks of 1 to 256 (across many
#    64-position blocks and past the 1024-token sliding window), 64 greedy decode steps (1131 positions total,
#    exercising sharing, reuse, and live window pruning), every pool slot outside the step poisoned; must give layer 2's
#    outputs bit for bit (with --exact).
#  - SSD spill/restore model logit exactness test (`restored_long_prefix_and_early_fork_match_cold_logits`).
set -e
setopt pipefail
cd "${0:A:h}/.."
B=${INKY_BIN:-./target/release/inky}
REF=${INKY_REF:-$HOME/inky-ci/ref}
fail=0
chk_out=$(INK_CHECK_SABOTAGE=1 "$B" check --ref "$REF/short" -c 4096 2>&1) && chk_rc=0 || chk_rc=$?
if [ "$chk_rc" = 1 ] && print -r -- "$chk_out" | grep -q 'CHECK AGREEMENT FAILED'; then echo "nightly check sabotage: detected, as required"; else echo "FAIL: nightly check sabotage not detected (exit $chk_rc)"; fail=1; fi

binv_out=$(INK_BINV_SABOTAGE=1 INK_SPLITS=0,64 "$B" binv --exact --ref ref/long.tokens -c 4096 2>&1) && binv_rc=0 || binv_rc=$?
if [ "$binv_rc" = 1 ] && print -r -- "$binv_out" | grep -q '^NOT batch invariant$'; then echo "nightly binv sabotage: detected, as required"; else echo "FAIL: nightly binv sabotage not detected (exit $binv_rc)"; fail=1; fi

lanes_out=$(INK_LANES_SABOTAGE=1 INK_PF=2380 "$B" lanes --exact --ref ref/long.tokens -c 4096 2>&1) && lanes_rc=0 || lanes_rc=$?
if [ "$lanes_rc" = 1 ] && print -r -- "$lanes_out" | grep -q '^LANES NOT INDEPENDENT$'; then echo "nightly lanes sabotage: detected, as required"; else echo "FAIL: nightly lanes sabotage not detected (exit $lanes_rc)"; fail=1; fi

db_out=$(INK_DBATCH_SABOTAGE=1 INK_LANES=2 INK_PF=128 INK_DECODE=2 "$B" dbatch --exact --ref ref/long.tokens -c 4096 2>&1) && db_rc=0 || db_rc=$?
if [ "$db_rc" = 1 ] && print -r -- "$db_out" | grep -q '^DBATCH NOT EXACT$'; then echo "nightly dbatch sabotage: detected, as required"; else echo "FAIL: nightly dbatch sabotage not detected (exit $db_rc)"; fail=1; fi

INK_POOLGATE_LANES=17 INK_POOLGATE_CHUNKS=31,1,23,7,17,1,29,64,127,61,1,256,256,193 INK_POOLGATE_DECODE=64 \
    "$B" poolgate --exact --ref ref/long.tokens -c 4096 2>&1 | tail -2 | tee /dev/stderr | grep '^pool gate identical' || { echo "FAIL: poolgate long"; fail=1; }
# A fresh path makes a skipped test or a disconnected trace hook fail the replay.
trace_work=$(mktemp -d "${TMPDIR:-/tmp}/inky-nightly-serve.XXXXXX")
trap 'rm -rf "$trace_work"' EXIT
if trace_result=$(INKY_SCHED_TRACE_OUT="$trace_work/serve.jsonl" cargo test --locked --release --bin inky \
        serve::tests::serve_layer3_three_turn_10k_cached_matches_cold_solo -- --ignored --exact --nocapture 2>&1); then
    print -r -- "$trace_result"
    grep -Eq '^test result: ok\. 1 passed; 0 failed;' <<< "$trace_result" || { echo "FAIL: serve_layer3_three_turn_10k_cached_matches_cold_solo did not match 1 passed; 0 failed" >&2; fail=1; }
    scripts/check-tla.sh --serve-trace "$trace_work/serve.jsonl" || { echo "FAIL: three-turn serve trace"; fail=1; }
else
    print -r -- "$trace_result"
    echo "FAIL: three-turn serve trace"
    fail=1
fi
INK_LANES=24 INK_PF=1152 INK_DECODE=8 INK_FULL_SPAN=4096 \
    $B blockedinv --exact --ref ref/long.tokens -c 4160 2>&1 | tail -1 | tee /dev/stderr | grep -q '^blockedinv exact' || { echo "FAIL: blockedinv long"; fail=1; }
bi_out=$(INK_BLOCKEDINV_SABOTAGE=1 $B blockedinv --exact --ref ref/long.tokens -c 1024 2>&1) && bi_rc=0 || bi_rc=$?
if [ "$bi_rc" = 1 ] && print -r -- "$bi_out" | grep -q 'BLOCKED NOT INVARIANT'; then echo "blockedinv sabotage: detected, as required"; else print -r -- "$bi_out"; echo "FAIL: nightly blockedinv sabotage not detected (exit $bi_rc)"; fail=1; fi
# Expert-grouped decode MoE A/B parity gate across 1..64 lanes (`0` bit difference vs `INK_NO_GRP_MOE=1`).
INK_DB_AB=1 INK_PF=256 INK_DECODE=4 INK_LANES=1,8,16,24,32,64 "$B" dbatch --exact --ref ref/long.tokens -c 4096 2>&1 | tee /dev/stderr | grep -q '^dbatch exact: grouped MoE decode matches INK_NO_GRP_MOE=1 bit for bit$' || { echo "FAIL: dbatch grouped MoE A/B parity"; fail=1; }
# Layer 2 step-time and GPU-memory envelope gate at 2K, 20K, and 42K context (1..=64 fitting lanes) + sabotage negative control.
"$B" perfgate --ref ref/long.tokens -c 43136 2>&1 | tee /dev/stderr | grep -q '^perfgate ok:' || { echo "FAIL: perfgate 2K/20K/42K"; fail=1; }
pg_out=$(INK_PERFGATE_SABOTAGE=1 INK_CTXS=2048 INK_LANES=1,8 INK_STEPS=2 "$B" perfgate --ref ref/long.tokens -c 4096 2>&1) && pg_rc=0 || pg_rc=$?
if [ "$pg_rc" = 1 ] && print -r -- "$pg_out" | grep -q '^PERFGATE FAILED$'; then echo "nightly perfgate sabotage: detected, as required"; else print -r -- "$pg_out"; echo "FAIL: nightly perfgate sabotage not detected (exit $pg_rc)"; fail=1; fi
# Verify a real SSD restore and early prefix fork against both sets of cold model logits.
spill_test=serve::block_cache::tests::spill_model::restored_long_prefix_and_early_fork_match_cold_logits
if spill_result=$(cargo test --locked --release --bin inky "$spill_test" -- --ignored --exact --nocapture 2>&1); then
    grep -Eq '^test result: ok\. 1 passed; 0 failed;' <<< "$spill_result" || { echo "FAIL: $spill_test did not match 1 passed; 0 failed" >&2; fail=1; }
else
    fail=1
fi
print -r -- "$spill_result"
# Verify live `inky serve --spill-dir` SIGKILL mid-spill-write recovery and SSD HTTP parity.
if spill_kill_out=$(cargo test --locked --release --test spill_http_m5 m5_http_spill_sigkill_mid_write_restart_preserves_exact_outputs -- --ignored --exact --nocapture 2>&1); then
    grep -Fq 'test result: ok. 1 passed;' <<< "$spill_kill_out" || fail=1
else
    fail=1
fi
print -r -- "$spill_kill_out"
# Verify M5 native Q8 debug decode, 32K disk-vs-resident split-resize parity, and CLI session error recovery.
for m5_test in \
    engine::tests::debug_single_token_decode_native_checkpoint \
    engine::tests::disk_tier_matches_resident_logits_across_32k_staging_resize_transition \
    engine::tests::full_attn_budget_default_bit_identical_and_pruned_4k_coherent_on_m5 \
    engine::tests::kv4_sparse_topk_4k5_needle_1k_scorer_and_spill_restore_on_m5 \
    engine::kv8_tc_tests::kv8_prefill_and_decode_writers_store_identical_rows \
    engine::kv8_tc_tests::kv8_writer_parity_catches_a_planted_decode_slip \
    engine::kv8_tc_tests::kv8_rows_written_by_prefill_decode_with_the_cpu_row_format \
    engine::kv8_tc_tests::kv8_tc_prefill_attention_sees_exactly_the_keys_of_every_row \
    engine::kv8_tc_tests::kv8_tc_prefill_attention_matches_the_simdgroup_kernels_and_a_cpu_reference \
    engine::kv8_tc_tests::shortened_swa_prefill_matches_cpu_on_misaligned_and_minimal_windows \
    engine::kv8_tc_tests::kv8_tc_prefill_attention_is_bit_identical_to_the_split_major_grid_and_separate_score_tile \
    engine::kv8_tc_tests::kv8_tc_gpu_checks_catch_planted_kernel_slips \
    engine::kv8_tc_tests::kv8_tc_prefill_attention_runs_lanes_of_different_lengths_in_one_batch \
    engine::kv8_tc_tests::kv8_tc_prefill_attention_microbench \
    engine::tests::kv8_decode_written_reuse_kl_against_cold \
    engine::kv8_tc_tests::sparse_prefill::sparse_prefill_off_is_bit_identical_to_the_kernel_without_it \
    engine::kv8_tc_tests::sparse_prefill::sparse_prefill_with_every_block_kept_is_bit_identical_to_dense \
    engine::kv8_tc_tests::sparse_prefill::sparse_prefill_attention_is_exact_over_the_selected_keys \
    engine::kv8_tc_tests::sparse_prefill::sparse_prefill_softmax_is_bit_identical_to_the_per_row_softmax \
    engine::kv8_tc_tests::sparse_prefill::sparse_prefill_selection_finds_planted_needles_and_matches_the_cpu_geometry \
    engine::kv8_tc_tests::tc_prefill_softmax_is_bit_identical_to_the_per_row_softmax \
    engine::kv8_tc_tests::tc_prefill_softmax_reorderings_stay_within_float_rounding_of_the_exact_order \
    engine::kv8_tc_tests::tc_prefill_softmax_microbench \
    engine::kv8_tc_dec_tests::kv8_tc_dec_layer3_solo_and_grouped_match_the_simdgroup_kernels \
    engine::kv8_tc_dec_tests::kv8_tc_dec_layer2_matches_k_attn_and_stores_the_same_row \
    engine::kv8_tc_dec_tests::kv8_tc_dec_sparse_matches_k_attn_sparse_dec \
    engine::kv8_tc_dec_tests::kv8_tc_dec_real_model_kl_against_simdgroup_decode_on_m5 \
    engine::tests::kv8_tc_prefill_matches_scalar_kv8_kl_and_interior_tile_invariants_on_m5 \
    engine::tests::mixed_steps_four_controls_row_and_state_parity_across_64_65_128_thresholds_on_m5 \
    engine::tests::prefill_span_through_checkpoint_keeps_the_split_state_bit_for_bit_on_m5 \
    serve::tests::serve_prefill_through_checkpoints_matches_the_split_token_for_token_on_m5 \
    serve::tests::serve_mixed_steps_match_homogeneous_steps_token_for_token_on_m5 \
    engine::tests::sparse_topk_layer2_step_encoded_ahead_matches_step_by_step_on_m5 \
    engine::tests::sparse_topk_main_bit_parity_and_4k_needle_retrieval_on_m5 \
    engine::tests::sub4bit_quant_metal_kernels_match_cpu_and_save_bytes \
    engine::verify_sparse_tests::sparse_verify_is_lossless_against_sparse_decode_and_keeps_sketches_exact_on_m5 \
    engine::verify_sparse_tests::sparse_verify_rows_are_bit_identical_however_many_share_a_step \
    engine::verify_sparse_tests::verify_controller_down_gemm_decode_sized_matches_prefill_bit_for_bit \
    engine::verify_sparse_tests::verify_row_combine_matches_the_decode_combine_bit_for_bit \
    loopcd_tests::hidden_loopcd_verify_uses_guided_target_and_restores_prefix \
    loopcd_tests::packed_verify_head_matches_each_row \
    engine::tests::sub4bit_quant_real_model_lmhead_logits_cosine_and_top1_on_m5 \
    serve::block_cache::tests::spill_model::kv4_wht_m5_non_regression_kl_fp16_cs_spill_and_sabotage_gate \
    serve::tests::kv_stitch_off_fp16_and_kv8_match_main_f3e062fb_and_ikv_stitch_parity_on_m5 \
    cli_tests::cli_engine_masks_endoftext \
    cli_tests::self_test_gates_mask_endoftext \
    session::tests::greedy_session_argmax_never_emits_the_never_token \
    session::tests::cli_session_kv_disk_recovers_across_tier_entry_and_active_tier_rollback \
    session::tests::cli_session_recovers_from_injected_prefill_and_decode_failures; do
    if m5_out=$(cargo test --locked --release --bin inky "$m5_test" -- --ignored --exact --nocapture 2>&1); then
        grep -Eq '^test result: ok\. 1 passed; 0 failed;' <<< "$m5_out" || { echo "FAIL: $m5_test did not match 1 passed; 0 failed" >&2; fail=1; }
    else
        echo "FAIL: $m5_test" >&2
        fail=1
    fi
    print -r -- "$m5_out"
done
exit $fail
