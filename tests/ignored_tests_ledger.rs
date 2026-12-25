use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let entries = fs::read_dir(dir).expect("read src dir");
    for entry in entries {
        let entry = entry.expect("dir entry");
        let path = entry.path();
        if path.is_dir() {
            collect_rs_files(&path, out);
        } else if path.extension().and_then(|s| s.to_str()) == Some("rs") {
            out.push(path);
        }
    }
}

fn extract_ignored_tests(root: &Path) -> BTreeMap<(String, String), String> {
    let mut files = Vec::new();
    collect_rs_files(&root.join("src"), &mut files);
    files.sort();
    let mut found = BTreeMap::new();
    for file in files {
        let rel = file.strip_prefix(root).unwrap().to_string_lossy().replace('\\', "/");
        let content = fs::read_to_string(&file).expect("read rust source");
        let lines: Vec<&str> = content.lines().collect();
        for (idx, line) in lines.iter().enumerate() {
            let trimmed = line.trim();
            if trimmed.starts_with("#[ignore") {
                let mut fn_name = None;
                for next in lines.iter().skip(idx + 1).take(8) {
                    let nt = next.trim();
                    if let Some(rest) = nt.strip_prefix("fn ") {
                        let name: String =
                            rest.chars().take_while(|c| c.is_ascii_alphanumeric() || *c == '_').collect();
                        if !name.is_empty() {
                            fn_name = Some(name);
                            break;
                        }
                    }
                }
                let name =
                    fn_name.unwrap_or_else(|| panic!("could not find `fn` following #[ignore] at {rel}:{}", idx + 1));
                found.insert((rel.clone(), name), trimmed.to_string());
            }
        }
    }
    found
}

#[test]
fn every_ignored_test_is_ledgered_and_wired_to_a_ci_tier() {
    let root = repo_root();
    let found = extract_ignored_tests(&root);

    // Canonical ledger of every `#[ignore]` test in `src/`: `(file, fn_name, runner_file, needle_in_runner)`.
    let ledger: &[(&str, &str, &str, &str)] = &[
        (
            "src/blocks.rs",
            "gpu_pool_zero_fills_a_taken_slot",
            ".github/workflows/nightly.yml",
            "blocks::tests::gpu_pool_zero_fills_a_taken_slot",
        ),
        (
            "src/blocks.rs",
            "metal_in_slot_formula_matches_key_row_and_inblock_trace_across_full_and_window",
            ".github/workflows/nightly.yml",
            "blocks::tests::metal_in_slot_formula_matches_key_row_and_inblock_trace_across_full_and_window",
        ),
        (
            "src/cache_scheduler/tests.rs",
            "dump_block_layout",
            ".github/workflows/nightly.yml",
            "cache_scheduler::tests::dump_block_layout",
        ),
        (
            "src/cache_scheduler/tests.rs",
            "dump_cache_scheduler",
            ".github/workflows/nightly.yml",
            "cache_scheduler::tests::dump_cache_scheduler",
        ),
        (
            "src/cache_scheduler/tests.rs",
            "walk_cache_scheduler_propagates_trace_errors_on_every_action_and_reaches_drop_slide_spill",
            ".github/workflows/nightly.yml",
            "cache_scheduler::tests::walk_cache_scheduler_propagates_trace_errors_on_every_action_and_reaches_drop_slide_spill",
        ),
        (
            "src/engine/kv8_tc_tests/sparse_prefill.rs",
            "sparse_prefill_off_is_bit_identical_to_the_kernel_without_it",
            "tests/nightly.sh",
            "engine::kv8_tc_tests::sparse_prefill::sparse_prefill_off_is_bit_identical_to_the_kernel_without_it",
        ),
        (
            "src/engine/kv8_tc_tests/sparse_prefill.rs",
            "sparse_prefill_with_every_block_kept_is_bit_identical_to_dense",
            "tests/nightly.sh",
            "engine::kv8_tc_tests::sparse_prefill::sparse_prefill_with_every_block_kept_is_bit_identical_to_dense",
        ),
        (
            "src/engine/kv8_tc_tests/sparse_prefill.rs",
            "sparse_prefill_softmax_is_bit_identical_to_the_per_row_softmax",
            "tests/nightly.sh",
            "engine::kv8_tc_tests::sparse_prefill::sparse_prefill_softmax_is_bit_identical_to_the_per_row_softmax",
        ),
        (
            "src/engine/kv8_tc_tests/sparse_prefill.rs",
            "sparse_prefill_attention_is_exact_over_the_selected_keys",
            "tests/nightly.sh",
            "engine::kv8_tc_tests::sparse_prefill::sparse_prefill_attention_is_exact_over_the_selected_keys",
        ),
        (
            "src/engine/kv8_tc_tests/sparse_prefill.rs",
            "sparse_prefill_selection_finds_planted_needles_and_matches_the_cpu_geometry",
            "tests/nightly.sh",
            "engine::kv8_tc_tests::sparse_prefill::sparse_prefill_selection_finds_planted_needles_and_matches_the_cpu_geometry",
        ),
        (
            "src/engine/kv8_tc_tests.rs",
            "kv8_prefill_and_decode_writers_store_identical_rows",
            "tests/nightly.sh",
            "engine::kv8_tc_tests::kv8_prefill_and_decode_writers_store_identical_rows",
        ),
        (
            "src/engine/kv8_tc_tests.rs",
            "kv8_rows_written_by_prefill_decode_with_the_cpu_row_format",
            "tests/nightly.sh",
            "engine::kv8_tc_tests::kv8_rows_written_by_prefill_decode_with_the_cpu_row_format",
        ),
        (
            "src/engine/kv8_tc_tests.rs",
            "kv8_tc_gpu_checks_catch_planted_kernel_slips",
            "tests/nightly.sh",
            "engine::kv8_tc_tests::kv8_tc_gpu_checks_catch_planted_kernel_slips",
        ),
        (
            "src/engine/kv8_tc_tests.rs",
            "kv8_tc_prefill_attention_matches_the_simdgroup_kernels_and_a_cpu_reference",
            "tests/nightly.sh",
            "engine::kv8_tc_tests::kv8_tc_prefill_attention_matches_the_simdgroup_kernels_and_a_cpu_reference",
        ),
        (
            "src/engine/kv8_tc_tests.rs",
            "kv8_tc_prefill_attention_is_bit_identical_to_the_split_major_grid_and_separate_score_tile",
            "tests/nightly.sh",
            "engine::kv8_tc_tests::kv8_tc_prefill_attention_is_bit_identical_to_the_split_major_grid_and_separate_score_tile",
        ),
        (
            "src/engine/kv8_tc_dec_tests.rs",
            "kv8_tc_dec_layer3_solo_and_grouped_match_the_simdgroup_kernels",
            "tests/nightly.sh",
            "engine::kv8_tc_dec_tests::kv8_tc_dec_layer3_solo_and_grouped_match_the_simdgroup_kernels",
        ),
        (
            "src/engine/kv8_tc_dec_tests.rs",
            "kv8_tc_dec_layer2_matches_k_attn_and_stores_the_same_row",
            "tests/nightly.sh",
            "engine::kv8_tc_dec_tests::kv8_tc_dec_layer2_matches_k_attn_and_stores_the_same_row",
        ),
        (
            "src/engine/kv8_tc_dec_tests.rs",
            "kv8_tc_dec_sparse_matches_k_attn_sparse_dec",
            "tests/nightly.sh",
            "engine::kv8_tc_dec_tests::kv8_tc_dec_sparse_matches_k_attn_sparse_dec",
        ),
        (
            "src/engine/kv8_tc_dec_tests.rs",
            "kv8_tc_dec_real_model_kl_against_simdgroup_decode_on_m5",
            "tests/nightly.sh",
            "engine::kv8_tc_dec_tests::kv8_tc_dec_real_model_kl_against_simdgroup_decode_on_m5",
        ),
        (
            "src/engine/kv8_tc_tests.rs",
            "kv8_tc_prefill_attention_microbench",
            "tests/nightly.sh",
            "engine::kv8_tc_tests::kv8_tc_prefill_attention_microbench",
        ),
        (
            "src/engine/kv8_tc_tests.rs",
            "kv8_tc_prefill_attention_runs_lanes_of_different_lengths_in_one_batch",
            "tests/nightly.sh",
            "engine::kv8_tc_tests::kv8_tc_prefill_attention_runs_lanes_of_different_lengths_in_one_batch",
        ),
        (
            "src/engine/kv8_tc_tests.rs",
            "kv8_tc_prefill_attention_sees_exactly_the_keys_of_every_row",
            "tests/nightly.sh",
            "engine::kv8_tc_tests::kv8_tc_prefill_attention_sees_exactly_the_keys_of_every_row",
        ),
        (
            "src/engine/verify_sparse_tests.rs",
            "sparse_verify_is_lossless_against_sparse_decode_and_keeps_sketches_exact_on_m5",
            "tests/nightly.sh",
            "engine::verify_sparse_tests::sparse_verify_is_lossless_against_sparse_decode_and_keeps_sketches_exact_on_m5",
        ),
        (
            "src/engine/verify_sparse_tests.rs",
            "sparse_verify_rows_are_bit_identical_however_many_share_a_step",
            "tests/nightly.sh",
            "engine::verify_sparse_tests::sparse_verify_rows_are_bit_identical_however_many_share_a_step",
        ),
        (
            "src/engine/verify_sparse_tests.rs",
            "verify_controller_down_gemm_decode_sized_matches_prefill_bit_for_bit",
            "tests/nightly.sh",
            "engine::verify_sparse_tests::verify_controller_down_gemm_decode_sized_matches_prefill_bit_for_bit",
        ),
        (
            "src/engine/verify_sparse_tests.rs",
            "verify_row_combine_matches_the_decode_combine_bit_for_bit",
            "tests/nightly.sh",
            "engine::verify_sparse_tests::verify_row_combine_matches_the_decode_combine_bit_for_bit",
        ),
        (
            "src/engine/kv8_tc_tests.rs",
            "kv8_writer_parity_catches_a_planted_decode_slip",
            "tests/nightly.sh",
            "engine::kv8_tc_tests::kv8_writer_parity_catches_a_planted_decode_slip",
        ),
        (
            "src/engine/lora_tests.rs",
            "lora_kernels_match_the_cpu_reference_on_long_batches",
            ".github/workflows/nightly.yml",
            "engine::lora_tests::lora_kernels_match_the_cpu_reference_on_long_batches",
        ),
        (
            "src/engine/lora_tests.rs",
            "lora_off_is_bit_identical_and_on_moves_prefill_and_decode_alike",
            "tests/ci.sh",
            "engine::lora_tests::lora_off_is_bit_identical_and_on_moves_prefill_and_decode_alike",
        ),
        (
            "src/engine/kv8_tc_tests.rs",
            "tc_prefill_softmax_is_bit_identical_to_the_per_row_softmax",
            "tests/nightly.sh",
            "engine::kv8_tc_tests::tc_prefill_softmax_is_bit_identical_to_the_per_row_softmax",
        ),
        (
            "src/engine/kv8_tc_tests.rs",
            "tc_prefill_softmax_microbench",
            "tests/nightly.sh",
            "engine::kv8_tc_tests::tc_prefill_softmax_microbench",
        ),
        (
            "src/engine/kv8_tc_tests.rs",
            "tc_prefill_softmax_reorderings_stay_within_float_rounding_of_the_exact_order",
            "tests/nightly.sh",
            "engine::kv8_tc_tests::tc_prefill_softmax_reorderings_stay_within_float_rounding_of_the_exact_order",
        ),
        (
            "src/engine/tests.rs",
            "batched_span_logits_match_per_span_logits",
            ".github/workflows/nightly.yml",
            "engine::tests::batched_span_logits_match_per_span_logits",
        ),
        (
            "src/engine/tests.rs",
            "mixed_tail_trim_matches_untrimmed_mixed_step_bit_for_bit_on_m5",
            ".github/workflows/nightly.yml",
            "engine::tests::mixed_tail_trim_matches_untrimmed_mixed_step_bit_for_bit_on_m5",
        ),
        (
            "src/engine/tests.rs",
            "debug_single_token_decode_native_checkpoint",
            "tests/nightly.sh",
            "engine::tests::debug_single_token_decode_native_checkpoint",
        ),
        (
            "src/engine/tests.rs",
            "disk_tier_matches_resident_logits_across_32k_staging_resize_transition",
            "tests/nightly.sh",
            "engine::tests::disk_tier_matches_resident_logits_across_32k_staging_resize_transition",
        ),
        (
            "src/engine/tests.rs",
            "dspark_gpu_guards_and_rejection_sampling_gate",
            ".github/workflows/nightly.yml",
            "engine::tests::dspark_gpu_guards_and_rejection_sampling_gate",
        ),
        (
            "src/engine/tests.rs",
            "engine_encode_decode_64_positions_syncs_once_then_63_zero_steps",
            ".github/workflows/nightly.yml",
            "engine::tests::engine_encode_decode_64_positions_syncs_once_then_63_zero_steps",
        ),
        (
            "src/engine/tests.rs",
            "decode_sg4_4k_and_specialized_kernels_match_generic_bit_for_bit",
            ".github/workflows/nightly.yml",
            "engine::tests::decode_sg4_4k_and_specialized_kernels_match_generic_bit_for_bit",
        ),
        (
            "src/engine/tests.rs",
            "full_attn_budget_default_bit_identical_and_pruned_4k_coherent_on_m5",
            "tests/nightly.sh",
            "engine::tests::full_attn_budget_default_bit_identical_and_pruned_4k_coherent_on_m5",
        ),
        (
            "src/engine/tests.rs",
            "k_attn_b_and_blk_are_split_invariant_across_sliding_window",
            ".github/workflows/nightly.yml",
            "engine::tests::k_attn_b_and_blk_are_split_invariant_across_sliding_window",
        ),
        (
            "src/engine/tests.rs",
            "kv4_sparse_topk_4k5_needle_1k_scorer_and_spill_restore_on_m5",
            "tests/nightly.sh",
            "engine::tests::kv4_sparse_topk_4k5_needle_1k_scorer_and_spill_restore_on_m5",
        ),
        (
            "src/engine/tests.rs",
            "kv8_decode_written_reuse_kl_against_cold",
            "tests/nightly.sh",
            "engine::tests::kv8_decode_written_reuse_kl_against_cold",
        ),
        (
            "src/engine/tests.rs",
            "kv8_tc_prefill_matches_scalar_kv8_kl_and_interior_tile_invariants_on_m5",
            "tests/nightly.sh",
            "engine::tests::kv8_tc_prefill_matches_scalar_kv8_kl_and_interior_tile_invariants_on_m5",
        ),
        (
            "src/engine/tests.rs",
            "loopcd_mixed_batch_preserves_disabled_rows",
            "tests/loopcd-gate.sh",
            "engine::tests::loopcd_mixed_batch_preserves_disabled_rows",
        ),
        (
            "src/engine/tests.rs",
            "metal_shader_declarations_and_compiler_validation",
            ".github/workflows/nightly.yml",
            "engine::tests::metal_shader_declarations_and_compiler_validation",
        ),
        (
            "src/engine/tests.rs",
            "mixed_steps_four_controls_row_and_state_parity_across_64_65_128_thresholds_on_m5",
            "tests/nightly.sh",
            "engine::tests::mixed_steps_four_controls_row_and_state_parity_across_64_65_128_thresholds_on_m5",
        ),
        (
            "src/engine/tests.rs",
            "prefill_span_through_checkpoint_keeps_the_split_state_bit_for_bit_on_m5",
            "tests/nightly.sh",
            "engine::tests::prefill_span_through_checkpoint_keeps_the_split_state_bit_for_bit_on_m5",
        ),
        (
            "src/serve.rs",
            "serve_prefill_through_checkpoints_matches_the_split_token_for_token_on_m5",
            "tests/nightly.sh",
            "serve::tests::serve_prefill_through_checkpoints_matches_the_split_token_for_token_on_m5",
        ),
        (
            "src/serve.rs",
            "serve_mixed_steps_match_homogeneous_steps_token_for_token_on_m5",
            "tests/nightly.sh",
            "serve::tests::serve_mixed_steps_match_homogeneous_steps_token_for_token_on_m5",
        ),
        (
            "src/engine/tests.rs",
            "paged_verify_kv_snapshot_and_restore_covers_all_48_loop_passes",
            ".github/workflows/nightly.yml",
            "engine::tests::paged_verify_kv_snapshot_and_restore_covers_all_48_loop_passes",
        ),
        (
            "src/engine/tests.rs",
            "prefill_moe_sg_per_format_kernels_match_generic_bit_for_bit",
            ".github/workflows/nightly.yml",
            "engine::tests::prefill_moe_sg_per_format_kernels_match_generic_bit_for_bit",
        ),
        (
            "src/engine/tests.rs",
            "prefill_nv4_unpack_matches_the_byte_table",
            ".github/workflows/nightly.yml",
            "engine::tests::prefill_nv4_unpack_matches_the_byte_table",
        ),
        (
            "src/engine/tests.rs",
            "private_prefill_clears_the_last_window_tile_between_lanes",
            "tests/ci.sh",
            "engine::tests::private_prefill_clears_the_last_window_tile_between_lanes",
        ),
        (
            "src/engine/tests.rs",
            "router_handles_nonfinite_scores",
            ".github/workflows/nightly.yml",
            "engine::tests::router_handles_nonfinite_scores",
        ),
        (
            "src/engine/tests.rs",
            "sparse_topk_layer2_step_encoded_ahead_matches_step_by_step_on_m5",
            "tests/nightly.sh",
            "engine::tests::sparse_topk_layer2_step_encoded_ahead_matches_step_by_step_on_m5",
        ),
        (
            "src/engine/tests.rs",
            "sparse_topk_main_bit_parity_and_4k_needle_retrieval_on_m5",
            "tests/nightly.sh",
            "engine::tests::sparse_topk_main_bit_parity_and_4k_needle_retrieval_on_m5",
        ),
        (
            "src/engine/tests.rs",
            "sub4bit_quant_metal_kernels_match_cpu_and_save_bytes",
            "tests/nightly.sh",
            "engine::tests::sub4bit_quant_metal_kernels_match_cpu_and_save_bytes",
        ),
        (
            "src/engine/tests.rs",
            "sub4bit_quant_real_model_lmhead_logits_cosine_and_top1_on_m5",
            "tests/nightly.sh",
            "engine::tests::sub4bit_quant_real_model_lmhead_logits_cosine_and_top1_on_m5",
        ),
        (
            "src/engine/tests.rs",
            "tc_attn_cross_kernel_0ulp_m5",
            ".github/workflows/nightly.yml",
            "engine::tests::tc_attn_cross_kernel_0ulp_m5",
        ),
        (
            "src/n2_attn.rs",
            "packed_gemm_kernels_agree_bit_for_bit",
            ".github/workflows/nightly.yml",
            "n2_attn::tests::packed_gemm_kernels_agree_bit_for_bit",
        ),
        (
            "src/engine/packed/experts_tests.rs",
            "expert_words_hold_the_weights_of_every_rate",
            ".github/workflows/nightly.yml",
            "engine::packed::experts::tests::expert_words_hold_the_weights_of_every_rate",
        ),
        (
            "src/engine/packed/experts_tests.rs",
            "expert_kernels_multiply_by_the_words",
            ".github/workflows/nightly.yml",
            "engine::packed::experts::tests::expert_kernels_multiply_by_the_words",
        ),
        (
            "src/engine/packed/tests.rs",
            "every_packed_kernel_builds",
            ".github/workflows/nightly.yml",
            "engine::packed::tests::every_packed_kernel_builds",
        ),
        // run by hand: no CI runner holds the packed weights
        (
            "src/engine/packed/experts_tests.rs",
            "expert_words_equal_the_golden_experts",
            "tests/packed-model.sh",
            "engine::packed::experts::tests::expert_words_equal_the_golden_experts",
        ),
        (
            "src/engine/packed/tests.rs",
            "a_packed_model_runs_whole_prompts_like_its_gguf",
            "tests/packed-model.sh",
            "engine::packed::tests::a_packed_model_runs_whole_prompts_like_its_gguf",
        ),
        (
            "src/engine/packed/tests.rs",
            "a_packed_model_follows_reference_outputs",
            "tests/packed-model.sh",
            "engine::packed::tests::a_packed_model_follows_reference_outputs",
        ),
        (
            "src/gguf/packed/tests.rs",
            "a_real_packed_file_prepares",
            "tests/packed-model.sh",
            "gguf::packed::tests::a_real_packed_file_prepares",
        ),
        (
            "src/gguf.rs",
            "multi_layer_native_checkpoint_gguf_loads_nv4_gscale_and_mx8",
            ".github/workflows/nightly.yml",
            "gguf::tests::multi_layer_native_checkpoint_gguf_loads_nv4_gscale_and_mx8",
        ),
        (
            "src/serve.rs",
            "guided_lookup_matches_canonical_adaptive_decode_on_m5",
            "tests/nightly.sh",
            "serve::tests::guided_lookup_matches_canonical_adaptive_decode_on_m5",
        ),
        (
            "src/loopcd_tests.rs",
            "hidden_loopcd_verify_uses_guided_target_and_restores_prefix",
            "tests/nightly.sh",
            "loopcd_tests::hidden_loopcd_verify_uses_guided_target_and_restores_prefix",
        ),
        (
            "src/loopcd_tests.rs",
            "packed_verify_head_matches_each_row",
            "tests/nightly.sh",
            "loopcd_tests::packed_verify_head_matches_each_row",
        ),
        (
            "src/loopcd_tests.rs",
            "loopcd_cached_prompt_first_token_and_mixed_tie_isolation",
            "tests/loopcd-gate.sh",
            "loopcd_tests::loopcd_cached_prompt_first_token_and_mixed_tie_isolation",
        ),
        (
            "src/loopcd_tests.rs",
            "loopcd_cli_first_token",
            "tests/loopcd-gate.sh",
            "loopcd_tests::loopcd_cli_first_token",
        ),
        (
            "src/loopcd_tests.rs",
            "loopcd_paged_mixed_lane_state",
            "tests/loopcd-gate.sh",
            "loopcd_tests::loopcd_paged_mixed_lane_state",
        ),
        (
            "src/memd.rs",
            "dropping_client_lease_closes_its_connection",
            ".github/workflows/nightly.yml",
            "memd::tests:: -- --ignored",
        ),
        (
            "src/memd.rs",
            "fake_socket_rebinds_with_private_mode_and_reports_its_peer_uid",
            ".github/workflows/nightly.yml",
            "memd::tests:: -- --ignored",
        ),
        (
            "src/memd.rs",
            "legacy_cleanup_removes_the_socket_and_retries_after_a_directory_error",
            ".github/workflows/nightly.yml",
            "memd::tests:: -- --ignored",
        ),
        ("src/prefix.rs", "prefix_trace_dump", "specs/run_tlc.zsh", "prefix::tests::prefix_trace_dump"),
        (
            "src/sampler.rs",
            "residual_emits_target_argmax_outside_draft_top64_softcap_after_topk",
            ".github/workflows/nightly.yml",
            "sampler::tests::residual_emits_target_argmax_outside_draft_top64_softcap_after_topk",
        ),
        (
            "src/scheduler/tests.rs",
            "bimodal_2k_64k_tight_budget_with_mid_step_disconnects",
            ".github/workflows/nightly.yml",
            "scheduler::tests::bimodal_2k_64k_tight_budget_with_mid_step_disconnects",
        ),
        (
            "src/serve.rs",
            "gguf_embedded_chat_template_matches_serve_prompt_render_token_for_token",
            ".github/workflows/nightly.yml",
            "serve::tests::gguf_embedded_chat_template_matches_serve_prompt_render_token_for_token",
        ),
        (
            "src/serve.rs",
            "kv_stitch_off_fp16_and_kv8_match_main_f3e062fb_and_ikv_stitch_parity_on_m5",
            "tests/nightly.sh",
            "serve::tests::kv_stitch_off_fp16_and_kv8_match_main_f3e062fb_and_ikv_stitch_parity_on_m5",
        ),
        (
            "src/serve.rs",
            "overlap_host_work_drains_rx_preserves_cancel_in_step_pins_and_maintains_spill",
            ".github/workflows/nightly.yml",
            "serve::tests::overlap_host_work_drains_rx_preserves_cancel_in_step_pins_and_maintains_spill",
        ),
        (
            "src/serve.rs",
            "pool_exhausted_replies_resume_as_one_stream_at_the_production_reserve",
            ".github/workflows/nightly.yml",
            "serve::tests::pool_exhausted_replies_resume_as_one_stream_at_the_production_reserve",
        ),
        (
            "src/serve.rs",
            "serve_layer3_three_turn_10k_cached_matches_cold_solo",
            "tests/nightly.sh",
            "serve::tests::serve_layer3_three_turn_10k_cached_matches_cold_solo",
        ),
        (
            "src/serve/block_cache.rs",
            "kv8_64_gib_window_slots_are_not_held_by_earlier_turns_while_full_slots_are_free",
            ".github/workflows/nightly.yml",
            "serve::block_cache::tests::kv8_64_gib_window_slots_are_not_held_by_earlier_turns_while_full_slots_are_free",
        ),
        (
            "src/serve/block_cache.rs",
            "long_spill_restore_keeps_source_and_accepts_early_fork",
            ".github/workflows/nightly.yml",
            "serve::block_cache::tests::long_spill_restore_keeps_source_and_accepts_early_fork",
        ),
        (
            "src/serve/block_cache.rs",
            "maintain_spill_during_gpu_trims_excess_spilled_starts_without_touching_pools",
            ".github/workflows/nightly.yml",
            "serve::block_cache::tests::maintain_spill_during_gpu_trims_excess_spilled_starts_without_touching_pools",
        ),
        (
            "src/serve/block_cache.rs",
            "spill_index_persists_across_reopen_and_async_restore_keeps_decoding_responsive",
            ".github/workflows/nightly.yml",
            "serve::block_cache::tests::spill_index_persists_across_reopen_and_async_restore_keeps_decoding_responsive",
        ),
        (
            "src/serve/block_cache.rs",
            "spill_index_rejects_full_attn_budget_and_model_fingerprint_mismatches",
            ".github/workflows/nightly.yml",
            "serve::block_cache::tests::spill_index_rejects_full_attn_budget_and_model_fingerprint_mismatches",
        ),
        (
            "src/serve/block_cache.rs",
            "spill_read_failure_releases_provisional_blocks_and_preserves_resident_match",
            ".github/workflows/nightly.yml",
            "serve::block_cache::tests::spill_read_failure_releases_provisional_blocks_and_preserves_resident_match",
        ),
        (
            "src/serve/block_cache.rs",
            "spill_retained_start_owns_reused_disk_blocks_across_trim_and_same_tip_overwrite",
            ".github/workflows/nightly.yml",
            "serve::block_cache::tests::spill_retained_start_owns_reused_disk_blocks_across_trim_and_same_tip_overwrite",
        ),
        (
            "src/serve/block_cache.rs",
            "spill_store_eviction_restore_and_corrupt_fallback",
            ".github/workflows/nightly.yml",
            "serve::block_cache::tests::spill_store_eviction_restore_and_corrupt_fallback",
        ),
        (
            "src/serve/block_cache/admission_tests.rs",
            "burst_32_concurrent_65k_prompts_admits_in_under_2ms_with_exact_reference_parity",
            ".github/workflows/nightly.yml",
            "serve::block_cache::admission_tests::burst_32_concurrent_65k_prompts_admits_in_under_2ms_with_exact_reference_parity",
        ),
        (
            "src/serve/block_cache/tests/spill_model.rs",
            "kv4_wht_m5_non_regression_kl_fp16_cs_spill_and_sabotage_gate",
            "tests/nightly.sh",
            "serve::block_cache::tests::spill_model::kv4_wht_m5_non_regression_kl_fp16_cs_spill_and_sabotage_gate",
        ),
        (
            "src/serve/block_cache/tests/spill_model.rs",
            "restored_long_prefix_and_early_fork_match_cold_logits",
            "tests/nightly.sh",
            "serve::block_cache::tests::spill_model::restored_long_prefix_and_early_fork_match_cold_logits",
        ),
        (
            "src/serve.rs",
            "dispatch_trace_fixture_print",
            ".github/workflows/nightly.yml",
            "serve::tests::dispatch_trace_fixture_print",
        ),
        (
            "src/serve.rs",
            "bench_tool_header_mask_wide_catalog",
            ".github/workflows/nightly.yml",
            "serve::tests::bench_tool_header_mask_wide_catalog",
        ),
        (
            "src/serve/dispatch_trace.rs",
            "bench_step_line_cost",
            ".github/workflows/nightly.yml",
            "serve::dispatch_trace::tests::bench_step_line_cost",
        ),
        (
            "src/serve/prompt_lookup_replay.rs",
            "prompt_lookup_replay_acceptance_on_recorded_bodies",
            ".github/workflows/nightly.yml",
            "serve::prompt_lookup_replay::prompt_lookup_replay_acceptance_on_recorded_bodies",
        ),
        ("src/serve/step_trace.rs", "dump", ".github/workflows/nightly.yml", "serve::scheduler_trace::dump"),
        ("src/serve/checkpoint.rs", "dump", "scripts/check-checkpoint-span-traces.sh", "serve::checkpoint::trace::dump"),
        (
            "src/main.rs",
            "cli_engine_masks_endoftext",
            "tests/nightly.sh",
            "cli_tests::cli_engine_masks_endoftext",
        ),
        (
            "src/main.rs",
            "self_test_gates_mask_endoftext",
            "tests/nightly.sh",
            "cli_tests::self_test_gates_mask_endoftext",
        ),
        (
            "src/session.rs",
            "greedy_session_argmax_never_emits_the_never_token",
            "tests/nightly.sh",
            "session::tests::greedy_session_argmax_never_emits_the_never_token",
        ),
        (
            "src/session.rs",
            "cli_session_kv_disk_recovers_across_tier_entry_and_active_tier_rollback",
            "tests/nightly.sh",
            "session::tests::cli_session_kv_disk_recovers_across_tier_entry_and_active_tier_rollback",
        ),
        (
            "src/session.rs",
            "cli_session_recovers_from_injected_prefill_and_decode_failures",
            "tests/nightly.sh",
            "session::tests::cli_session_recovers_from_injected_prefill_and_decode_failures",
        ),
        (
            "src/spill/tests.rs",
            "kill9_mid_write_loses_cache_never_correctness",
            ".github/workflows/nightly.yml",
            "spill::tests::kill9_mid_write_loses_cache_never_correctness",
        ),
        ("src/spill/tests.rs", "kill9_writer_helper", "src/spill/tests.rs", "spill::tests::kill9_writer_helper"),
        (
            "src/tokenizer.rs",
            "real_gguf_tokenizer_74k_corpus_roundtrip_and_determinism",
            ".github/workflows/nightly.yml",
            "tokenizer::tests::real_gguf_tokenizer_74k_corpus_roundtrip_and_determinism",
        ),
    ];

    let expected_keys: BTreeSet<(String, String)> =
        ledger.iter().map(|(f, n, _, _)| ((*f).to_string(), (*n).to_string())).collect();
    let actual_keys: BTreeSet<(String, String)> = found.keys().cloned().collect();
    assert_eq!(
        actual_keys, expected_keys,
        "every #[ignore] test in src/ must appear in tests/ignored_tests_ledger.rs and run in a CI tier"
    );

    for &(src_file, fn_name, runner, needle) in ledger {
        let runner_text = fs::read_to_string(root.join(runner))
            .unwrap_or_else(|e| panic!("failed to read tier runner {runner} for {src_file}::{fn_name}: {e}"));
        assert!(
            runner_text.contains(needle),
            "ignored test {src_file}::{fn_name} missing `{needle}` in tier runner {runner}"
        );
    }
}

#[test]
fn workflow_cargo_commands_use_locked_and_filtered_tests_assert_non_zero_pass_count() {
    let root = repo_root();
    for wf in [".github/workflows/ci.yml", ".github/workflows/nightly.yml"] {
        let content = fs::read_to_string(root.join(wf)).expect("read workflow");
        let lines: Vec<&str> = content.lines().collect();
        for (idx, line) in lines.iter().enumerate() {
            let trimmed = line.trim();
            if trimmed.starts_with('#') {
                continue;
            }
            for sub in ["cargo build", "cargo test", "cargo publish"] {
                if let Some(pos) = trimmed.find(sub) {
                    let tail = &trimmed[pos..];
                    assert!(
                        tail.contains("--locked"),
                        "{wf}:{} `{sub}` invocation missing --locked: {trimmed}",
                        idx + 1
                    );
                }
            }
            // Any filtered `cargo test` (anything other than full `--bins --tests`) must assert `[1-9][0-9]* passed; 0 failed;` nearby.
            if let Some(pos) = trimmed.find("cargo test") {
                let tail = &trimmed[pos..];
                if !tail.contains("--bins --tests") {
                    let window_end = (idx + 6).min(lines.len());
                    let window = lines[idx..window_end].join("\n");
                    assert!(
                        window.contains("passed; 0 failed;"),
                        "{wf}:{} filtered cargo test lacks non-zero `passed; 0 failed;` assertion:\n{window}",
                        idx + 1
                    );
                }
            }
        }
    }
}
