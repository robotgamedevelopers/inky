use super::*;
use crate::blocks::KvMode;
use crate::tokenizer::Tokenizer;

#[test]
fn packed_scratch_lies_behind_every_other_region() {
    let plain = BArena::new(0, 128, true, 2, 256, 8192);
    let b = plain.with_packed_scratch();
    assert_eq!(b.pk_x[0], plain.end);
    assert!(b.pk_x[1] >= b.pk_x[0] + (128 * NH * HD / 2) as u32 && b.pk_x[2] >= b.pk_x[1] + (128 * E / 2) as u32);
    assert!(b.pk_g >= b.pk_x[2] + (128 * E / 2) as u32 && b.end >= b.pk_g + (128 * crate::n2_attn::down_floats(3072)) as u32);
}

/// Prefills `prompt`, then decodes `steps` tokens one at a time on the batched path, each chosen by `next` from the logits
/// before it. The logits after the prompt and after every token.
fn walk(eng: &Engine, prompt: &[u32], steps: usize, mut next: impl FnMut(usize, &[f32]) -> u32) -> Vec<Vec<f32>> {
    let lane = Lane::new(eng);
    let run = eng.on(&lane);
    run.reserve(prompt.len() + steps + 1, false);
    run.set_tokens(0, prompt);
    eng.ensure_batch(prompt.len().max(64));
    eng.ensure_dbatch(1);
    let submit = |stage: &str, encode: &dyn Fn(&CmdBuf)| {
        let cb = eng.gpu.cmd();
        encode(&cb);
        cb.commit();
        cb.waitUntilCompleted();
        Engine::assert_cmd_ok(&cb, stage);
    };
    submit("prefill", &|cb| eng.encode_spans(cb, &[Span { lane: &lane, p0: 0, t: prompt.len() }], true, false));
    let mut out = vec![eng.arena(eng.ar.logits, eng.n_vocab)];
    for i in 0..steps {
        let at = prompt.len() + i;
        run.set_tokens(at, &[next(i, &out[i])]);
        submit("decode", &|cb| eng.encode_decode(cb, &[Span { lane: &lane, p0: at, t: 1 }], true, false));
        out.push(eng.arena(eng.ba.get().lg, eng.n_vocab));
    }
    out
}

fn top(l: &[f32], never: Option<u32>) -> u32 {
    (0..l.len() as u32).filter(|&i| Some(i) != never).max_by(|&a, &b| l[a as usize].total_cmp(&l[b as usize])).unwrap()
}

/// KL divergence of `q` from `p`, both as logits.
fn kl(p: &[f32], q: &[f32]) -> f64 {
    let soft = |l: &[f32]| {
        let m = f64::from(l.iter().copied().fold(f32::MIN, f32::max));
        let e: Vec<f64> = l.iter().map(|&x| (f64::from(x) - m).exp()).collect();
        let s: f64 = e.iter().sum();
        e.into_iter().map(move |x| x / s).collect::<Vec<f64>>()
    };
    soft(p).iter().zip(soft(q)).filter(|(a, _)| **a > 1e-12).map(|(a, b)| a * (a / b.max(1e-300)).ln()).sum()
}

/// Every kernel a packed model dispatches exists and builds beside the engine's own shaders.
#[test]
#[ignore = "requires a Metal 4 GPU with MetalPerformancePrimitives"]
fn every_packed_kernel_builds() {
    let src = format!(
        "#define KV8 1\n#define SIDE_F16 1\n{}\n{}\n{}",
        include_str!("../../kernels.metal"), include_str!("../../prefill.metal"), shaders()
    );
    let names: Vec<&str> = kernel_names().chain(experts::KERNEL_NAMES.iter().copied()).chain(["k_n2_exp_relay"]).collect();
    Gpu::new_with_lang(&src, &names, true);
}

/// Whole prompts against a GGUF holding the same weights unpacked, adding one packed part at a time. Until the last stage
/// the rest is borrowed from that GGUF, so a difference belongs to the parts named. `INKY_PACKED_MODEL` is the packed
/// file, `INKY_UNPACKED_GGUF` its conversion, made with the same `TRELLIS_GAIN`.
#[test]
#[ignore = "needs a packed weight file and its GGUF conversion"]
fn a_packed_model_runs_whole_prompts_like_its_gguf() {
    let var = |k: &str| std::env::var(k).unwrap_or_else(|_| panic!("{k}"));
    let (packed, unpacked) = (var("INKY_PACKED_MODEL"), var("INKY_UNPACKED_GGUF"));
    let steps = 48;
    let prepare = |path: &str| Engine::prepare_model(path, 4096, LaneStore::Contiguous).unwrap();
    let prompts = [
        "Write a haiku about the sea.",
        "Write a Python function that merges two sorted lists, then explain its cost.",
        "Prove that there are infinitely many primes.",
        "List five rivers in Europe as JSON with name and length_km.",
        "为什么天空是蓝色的？请用中文回答。", // rarer tokens: the trellis tiers of both vocabulary matrices
    ];
    // one engine at a time: each maps tens of GB for the GPU
    let (tokens, want) = {
        let eng = prepare(&unpacked).into_engine_mode(KvMode::Fp16, 4096).unwrap();
        let tk = Tokenizer::load(&eng.g);
        let mut all = (Vec::new(), Vec::new());
        for p in prompts {
            let prompt = tk.encode(&format!("<|message_user|><|content_text|>{p}<|end_message|>"), true);
            let mut forced = Vec::new();
            all.1.push(walk(&eng, &prompt, steps, |_, l| {
                forced.push(top(l, tk.endoftext()));
                forced[forced.len() - 1]
            }));
            println!("GGUF: {:?}", String::from_utf8_lossy(&forced.iter().flat_map(|&t| tk.decode_bytes(t)).collect::<Vec<_>>()));
            all.0.push((prompt, forced));
        }
        all
    };
    // (stage, borrow the experts, borrow the vocabulary)
    for (stage, experts, vocabulary) in [
        ("attention", true, true), ("attention and experts", false, true), ("attention and vocabulary", true, false),
        ("everything", false, false),
    ] {
        let model = prepare(&packed);
        let model = if experts || vocabulary { model.borrow(prepare(&unpacked), experts, vocabulary) } else { model };
        let eng = model.into_engine_mode(KvMode::Fp16, 4096).unwrap();
        let never = Tokenizer::load(&eng.g).endoftext();
        let (mut n, mut same, mut sum, mut worst) = (0, 0, 0.0, 0.0f64);
        for ((prompt, forced), want) in tokens.iter().zip(&want) {
            for (i, (g, w)) in walk(&eng, prompt, steps, |i, _| forced[i]).iter().zip(want).enumerate() {
                assert!(g.iter().all(|x| x.is_finite()), "{stage}: position {i}");
                let d = kl(w, g);
                n += 1;
                same += usize::from(top(g, never) == top(w, never));
                sum += d;
                worst = worst.max(d);
            }
        }
        println!("packed {stage}: {n} positions, same top token at {same}, mean KL {:.6}, worst {worst:.6}", sum / f64::from(n));
        assert!(sum / f64::from(n) < 0.01 && same as f64 > 0.95 * f64::from(n), "{stage}");
    }
}

/// Greedy outputs of another runtime for the same weights, followed token by token. `INKY_REFERENCE_OUTPUTS` is a JSON
/// list of `{id, prompt_ids, output_ids}`.
#[test]
#[ignore = "needs a packed weight file and reference outputs"]
fn a_packed_model_follows_reference_outputs() {
    let var = |k: &str| std::env::var(k).unwrap_or_else(|_| panic!("{k}"));
    let list: serde_json::Value =
        serde_json::from_slice(&std::fs::read(var("INKY_REFERENCE_OUTPUTS")).unwrap()).unwrap();
    let model = Engine::prepare_model(&var("INKY_PACKED_MODEL"), 4096, LaneStore::Contiguous).unwrap();
    let eng = model.into_engine_mode(KvMode::Fp16, 4096).unwrap();
    let tk = Tokenizer::load(&eng.g);
    let ids = |v: &serde_json::Value| v.as_array().unwrap().iter().map(|t| t.as_u64().unwrap() as u32).collect::<Vec<_>>();
    let (mut n, mut same, mut whole) = (0, 0, 0);
    let list = list.as_array().unwrap();
    for r in list {
        let (prompt, output) = (ids(&r["prompt_ids"]), ids(&r["output_ids"]));
        let mut hits = 0;
        walk(&eng, &prompt, output.len(), |i, l| {
            hits += usize::from(top(l, tk.endoftext()) == output[i]);
            output[i]
        });
        println!("{}: {hits} of {} tokens", r["id"], output.len());
        (n, same, whole) = (n + output.len(), same + hits, whole + usize::from(hits == output.len()));
    }
    println!("{same} of {n} tokens ({:.2}%), {whole} of {} outputs whole", 100.0 * same as f64 / n as f64, list.len());
    assert!(same as f64 > 0.985 * n as f64);
}
