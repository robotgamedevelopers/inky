use super::*;

#[test]
#[ignore = "requires local Inkling-2-Mini GGUF on M5"]
fn decode_lm_head_matches_v203_gemm_h() {
    use objc2_metal::{MTLBuffer, MTLCommandBuffer};

    let model = std::env::var("INKY_TEST_MODEL").unwrap_or_else(|_| crate::default_model());
    let eng = Engine::load(&model, 128);
    assert!(eng.hgemm, "requires the tensor-core lm_head");
    assert!(std::env::var_os("INK_OLD_MOE_DEC").is_none(), "decode must use its own kernels");
    let matrix_rows = eng.output.rows as usize;
    let stride = eng.vocab_pad();
    let k = eng.output.k as usize;
    assert!(eng.n_vocab <= matrix_rows && matrix_rows <= stride);

    // The old and new production dispatchers use different row tile sizes. Feed each
    // the same final half activations and compare every logical FP32 logit in place.
    for lanes in [1usize, 17, 64, 65] {
        let input_words = (lanes * k).div_ceil(2);
        let region_words = lanes * stride + 16;
        let arena_words = input_words + 2 * region_words;
        let arena = eng.gpu.buffer(arena_words * 4);
        let ptr = arena.contents().as_ptr().cast::<u32>();
        let output_offsets = [input_words, input_words + region_words];
        let poisons = [0x7fc0_0001, 0x7fc0_0002];
        {
            // Shared CPU/GPU storage, initialized before committing the command.
            let words = unsafe { std::slice::from_raw_parts_mut(ptr, arena_words) };
            let mut rng = 0x1357_9bdfu32;
            let mut half = || {
                rng ^= rng << 13;
                rng ^= rng >> 17;
                rng ^= rng << 5;
                0x3400 | (rng & 0x83ff)
            };
            for word in &mut words[..input_words] {
                *word = half() | (half() << 16);
            }
            for (offset, poison) in output_offsets.into_iter().zip(poisons) {
                words[offset..offset + region_words].fill(poison);
            }
        }
        let cb = eng.gpu.cmd();
        let enc = Enc::new(&cb);
        eng.bind_eng(&enc);
        enc.buf(&arena, 0, 2);
        let projection = |offset| {
            let mut seg = Engine::hseg(&eng.output, 0, offset as u32);
            seg.ldo = stride as u32;
            seg
        };
        eng.gemm_h(&enc, C_LMHEAD, &[projection(output_offsets[0])], lanes);
        eng.gemm_h_dec(&enc, C_LMHEAD, &[projection(output_offsets[1])], lanes, true);
        enc.end();
        cb.commit();
        cb.waitUntilCompleted();
        Engine::assert_cmd_ok(&cb, "lm_head legacy/decode comparison");

        let words = unsafe { std::slice::from_raw_parts(ptr, arena_words) };
        for (offset, poison) in output_offsets.into_iter().zip(poisons) {
            let region = &words[offset..offset + region_words];
            for row in region[..lanes * stride].chunks_exact(stride) {
                assert!(row[matrix_rows..].iter().all(|&x| x == poison), "overwrote vocab padding");
            }
            assert!(region[lanes * stride..].iter().all(|&x| x == poison), "overwrote end guard");
        }
        for lane in 0..lanes {
            let start = lane * stride;
            let rows = output_offsets.map(|off| &words[off + start..off + start + matrix_rows]);
            for (token, (&want, &got)) in rows[0].iter().zip(rows[1]).enumerate() {
                assert!(f32::from_bits(want).is_finite(), "invalid reference at {lanes}/{lane}/{token}");
                assert_eq!(got, want, "lm_head bit mismatch at width {lanes}, lane {lane}, token {token}");
            }
        }
    }
}
