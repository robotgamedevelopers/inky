use super::*;
use crate::blocks::KvMode;
use crate::tokenizer::Tokenizer;

/// Host rotation: orthogonal (keeps length and dot products) and equal to the definition on a small case.
#[test]
fn host_rotation_matches_its_definition() {
    // n = 2 blocks of 4; Q a 2 x 2 rotation by atan(3/4)
    let (sg, q) = ([1.0f32, -1.0, 1.0, 1.0, -1.0, 1.0, -1.0, 1.0], [0.8f32, 0.6, -0.6, 0.8]);
    let x = [1.0f32, 2.0, -3.0, 0.5, 4.0, 0.0, 1.0, -2.0];
    let mut y = x;
    rotate_row(&mut y, &sg, &q, 4);
    for c in 0..2 {
        for b in 0..4usize {
            let want: f32 = (0..2).flat_map(|a| (0..4usize).map(move |j| (a, j))).map(|(a, j)| {
                let sign = if (b & j).count_ones() % 2 == 1 { -1.0 } else { 1.0 };
                q[c * 2 + a] * sign * 0.5 * sg[a * 4 + j] * x[a * 4 + j]
            }).sum();
            assert!((y[c * 4 + b] - want).abs() < 1e-6, "{c} {b}: {} {want}", y[c * 4 + b]);
        }
    }
    let norm = |v: &[f32]| v.iter().map(|a| a * a).sum::<f32>();
    assert!((norm(&x) - norm(&y)).abs() < 1e-5);
}

#[test]
fn packed_scratch_lies_behind_every_other_region() {
    let plain = BArena::new(0, 128, true, 2, 256, 8192);
    let b = plain.with_packed_scratch();
    assert_eq!(b.pk_x[0], plain.end);
    assert!(b.pk_x[1] >= b.pk_x[0] + (128 * NH * HD / 2) as u32 && b.pk_x[2] >= b.pk_x[1] + (128 * E / 2) as u32);
    assert!(b.pk_u >= b.pk_x[2] + (128 * E / 2) as u32 && b.end >= b.pk_u + (KSPLIT * 128 * MAX_RANK) as u32);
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

/// Whole prompts against a GGUF holding the same weights unpacked. What the packed engine borrows comes from that GGUF in
/// both runs, so any difference is made by the packed paths alone. `INKY_PACKED_MODEL` is the packed file,
/// `INKY_UNPACKED_GGUF` its conversion, made with the same `TRELLIS_GAIN`.
fn runs_whole_prompts_like_its_gguf(borrow: impl FnOnce(PreparedModel, PreparedModel) -> PreparedModel) {
    let var = |k: &str| std::env::var(k).unwrap_or_else(|_| panic!("{k}"));
    let (packed, unpacked) = (var("INKY_PACKED_MODEL"), var("INKY_UNPACKED_GGUF"));
    let steps = 48;
    let prepare = |path: &str| Engine::validate_model(path, 4096, LaneStore::Contiguous).unwrap();
    let prompts = [
        "Write a haiku about the sea.",
        "Write a Python function that merges two sorted lists, then explain its cost.",
        "Prove that there are infinitely many primes.",
        "List five rivers in Europe as JSON with name and length_km.",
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
    let eng = borrow(prepare(&packed), prepare(&unpacked)).into_engine_mode(KvMode::Fp16, 4096).unwrap();
    let never = Tokenizer::load(&eng.g).endoftext();
    let (mut n, mut same, mut sum, mut worst) = (0, 0, 0.0, 0.0f64);
    for ((prompt, forced), want) in tokens.iter().zip(&want) {
        for (i, (g, w)) in walk(&eng, prompt, steps, |i, _| forced[i]).iter().zip(want).enumerate() {
            assert!(g.iter().all(|x| x.is_finite()), "position {i}");
            let d = kl(w, g);
            if d > 0.02 {
                let (a, b) = (top(w, never), top(g, never));
                println!("prompt of {} tokens, step {i}: KL {d:.4}; GGUF {a} ({:.3}, {:.3}) packed {b} ({:.3}, {:.3})",
                    prompt.len(), w[a as usize], w[b as usize], g[a as usize], g[b as usize]);
            }
            n += 1;
            same += usize::from(top(g, never) == top(w, never));
            sum += d;
            worst = worst.max(d);
        }
    }
    println!("{n} positions: same top token at {same}, mean KL {:.6}, worst {worst:.6}", sum / f64::from(n));
    assert!(sum / f64::from(n) < 0.01 && same as f64 > 0.95 * f64::from(n));
}

#[test]
#[ignore = "needs a packed weight file and its GGUF conversion"]
fn packed_attention_runs_whole_prompts_like_its_gguf() {
    runs_whole_prompts_like_its_gguf(PreparedModel::borrow_experts_and_vocabulary);
}

#[test]
#[ignore = "needs a packed weight file and its GGUF conversion"]
fn packed_experts_run_whole_prompts_like_their_gguf() {
    runs_whole_prompts_like_its_gguf(PreparedModel::borrow_vocabulary);
}
