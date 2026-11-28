//! Grammar-forced runs decode exactly as one-token decoding does (t-later-grammar-fastforward).
//!
//! A fake model maps each token prefix to logits. One-token decoding samples one row per step;
//! spliced decoding drafts `ToolCallGrammar::forced_draft`, computes the rows a span over
//! `pending, draft..` would (`rows[r]` = the model after `prefix ++ draft[..r]`), and keeps what
//! `Active::accept_forced_rows` keeps. Both must commit the same tokens, fail at the same token, and
//! leave the sampler's stream at the same draw, for every model, sampler and draft cap below.

use super::*;

#[derive(Clone, Copy, Debug)]
enum Model {
    /// Follows a canonical tool call (`script`), straying on a hash of the prefix.
    Script,
    /// Follows the canonical tool call exactly.
    Follow,
    /// Pure noise over the admitted tokens.
    Noise,
    /// Prefers whitespace tokens wherever JSON admits them.
    Spaces,
    /// Prefers single-byte tokens: the model's tokenization differs from the canonical draft's.
    ByteSplit,
    /// Like `Script`, but the row after `n` tokens is non-finite.
    PoisonAt(usize),
}

fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn logits(model: Model, tk: &Tokenizer, prefix: &[u32], script: &[u32]) -> Vec<f32> {
    let h = prefix.iter().fold(0x1234_5678u64, |h, &t| mix(h ^ t as u64).wrapping_add(0x9E37_79B9_7F4A_7C15));
    let mut row: Vec<f32> = (0..tk.vocab_len() as u64).map(|id| ((mix(h ^ id) >> 40) as f32 / (1u64 << 24) as f32) * 4.0 - 2.0).collect();
    match model {
        Model::Script | Model::Follow | Model::PoisonAt(_) => {
            if let Model::PoisonAt(n) = model {
                if prefix.len() == n {
                    row[3] = f32::NAN;
                }
            }
            if prefix.len() < script.len() && script[..prefix.len()] == *prefix && (matches!(model, Model::Follow) || !mix(h).is_multiple_of(7)) {
                row[script[prefix.len()] as usize] += 9.0;
            }
        }
        Model::Noise => {}
        Model::Spaces | Model::ByteSplit => {
            for id in 0..tk.vocab_len() as u32 {
                let b = tk.decode_bytes(id);
                let ws = !b.is_empty() && b.iter().all(|c| b" \n\t".contains(c));
                if (matches!(model, Model::Spaces) && ws && !mix(h).is_multiple_of(3)) || (matches!(model, Model::ByteSplit) && b.len() == 1) {
                    row[id as usize] += 4.0;
                }
            }
            if prefix.len() < script.len() && script[..prefix.len()] == *prefix {
                row[script[prefix.len()] as usize] += 3.0;
            }
        }
    }
    row
}

/// The byte tokenizer with the merges a real BPE vocabulary has for compact tool-call JSON, so the
/// canonical draft holds multi-byte tokens (`{"`, `name`, `":"`, `file_path`, ...).
fn merged_tokenizer() -> Tokenizer {
    let mut tk = Tokenizer::for_byte_test();
    let mut rank = 0;
    let mut merge = |tk: &mut Tokenizer, l: &str, r: &str| {
        rank += 1;
        tk.add_test_merge(l, r, rank);
    };
    for (l, r) in [("{", "\""), ("\"", ":"), ("\":", "\""), ("\"", ","), ("\",", "\""), ("}", "}"), ("\"", "}")] {
        merge(&mut tk, l, r);
    }
    for word in ["name", "args", "file_path", "Read"] {
        let chars: Vec<String> = word.chars().map(String::from).collect();
        let mut acc = chars[0].clone();
        for c in &chars[1..] {
            merge(&mut tk, &acc, c);
            acc.push_str(c);
        }
    }
    tk
}

fn active(tk: &Tokenizer, sp: &Specials, temp: f32, top_k: usize, top_p: f32) -> Active {
    let (cx, _) = admission_test_ctx(1);
    let permit = cx.admission.try_acquire().unwrap();
    let (out, _events) = job_events();
    let req = json!({"tools": [{"type": "function", "function": {"name": "Read", "parameters": {
        "type": "object", "properties": {"file_path": {"type": "string"}},
        "required": ["file_path"], "additionalProperties": false}}}]});
    let catalog = crate::json_grammar::ToolCatalog::from_request(&req).unwrap();
    let job = Job::new(1, Instant::now(), vec![sp.msg_user, sp.end], 4096, temp, top_k, top_p, 7, 0, 0.0, 0, out, permit)
        .with_tool_catalog(Some(catalog.clone()));
    let _ = tk;
    Active {
        pf_end: 2,
        n_past: 2,
        cached: 0,
        gen: 0,
        restoring_target: None,
        timing: Counters::new(Instant::now()).admit(Instant::now(), Instant::now()),
        sampler: Sampler::new(temp, top_k, top_p, 0.0, 7),
        draft_sampler: Sampler::draft(temp, top_k, top_p, 0.0, 7),
        think: ThinkBudget::new(0),
        tool_grammar: Some(crate::json_grammar::ToolCallGrammar::new(catalog)),
        pending: None,
        emit_q: VecDeque::new(),
        history: Vec::new(),
        track_history: false,
        job,
    }
}

struct Run {
    toks: Vec<u32>,
    err: Option<&'static str>,
    rows_read: usize,
    spans: usize,
    tail: Vec<u32>,
}

/// Decode one tool call from just after `<|content_invoke_tool_json|>` until the lane leaves the
/// JSON, a stop, the budget, or an error. `cap` is the draft cap (the verify span's rows less one);
/// `None` is one-token decoding.
fn decode(model: Model, tk: &Tokenizer, sampler: (f32, usize, f32), cap: Option<usize>, budget: usize) -> Run {
    let sp = test_sp(tk);
    let vocab = crate::json_grammar::VocabBytes::from_tokenizer(tk);
    let stop = [tk.eos, sp.end_sampling, sp.msg_user, sp.msg_system, sp.msg_tool];
    let mut a = active(tk, &sp, sampler.0, sampler.1, sampler.2);
    a.commit_sampled_token(sp.msg_model, &sp, &vocab, tk.eos);
    for t in tk.encode("Read", false) {
        a.commit_sampled_token(t, &sp, &vocab, tk.eos);
    }
    a.commit_sampled_token(sp.c_tool, &sp, &vocab, tk.eos);
    let mut script = tk.encode(r#"{"name":"Read","args":{"file_path":"/src/main.rs"}}"#, false);
    script.push(sp.end);
    let mut run = Run { toks: Vec::new(), err: None, rows_read: 0, spans: 0, tail: Vec::new() };
    while run.toks.len() < budget && !a.uses_gpu_gumbel() && run.err.is_none() {
        let left = budget - run.toks.len();
        let Some(cap) = cap else {
            // One-token decoding, as the decode step does it.
            let row = logits(model, tk, &run.toks, &script);
            run.rows_read += 1;
            run.spans += 1;
            match a.sample_cpu_token(&row, 0.0, &sp, &vocab) {
                Ok(t) => {
                    a.commit_sampled_token(t, &sp, &vocab, tk.eos);
                    run.toks.push(a.pending.unwrap());
                }
                Err(e) => run.err = Some(e),
            }
            if run.toks.last().is_some_and(|t| stop.contains(t)) || a.uses_gpu_gumbel() {
                break;
            }
            continue;
        };
        let draft = a.tool_grammar.as_ref().unwrap().forced_draft(tk, sp.end, cap.min(left - 1));
        let rows: Vec<Vec<f32>> = (0..=draft.len())
            .map(|r| logits(model, tk, &[&run.toks[..], &draft[..r]].concat(), &script))
            .collect();
        let refs: Vec<&[f32]> = rows.iter().map(Vec::as_slice).collect();
        let (kept, err) = a.accept_forced_rows(&refs, &draft, 0.0, &sp, &vocab, tk.eos, &stop, left);
        run.rows_read += kept.len() + usize::from(err.is_some());
        run.spans += 1;
        run.toks.extend_from_slice(&kept);
        run.err = err;
        if kept.last().is_some_and(|t| stop.contains(t)) {
            break;
        }
    }
    // The sampler's stream must sit at the same draw: sample a fixed unmasked row a few times.
    let fixed: Vec<f32> = (0..tk.vocab_len() as u64).map(|i| (mix(i) % 1000) as f32 / 250.0).collect();
    run.tail = (0..6).map(|_| a.sampler.sample_next_with_ban_and_softcap(&fixed, None, 0.0).unwrap()).collect();
    run
}

#[test]
fn spliced_forced_runs_commit_exactly_what_one_token_decoding_commits() {
    let tk = merged_tokenizer();
    let models = [Model::Follow, Model::Script, Model::Noise, Model::Spaces, Model::ByteSplit, Model::PoisonAt(5), Model::PoisonAt(17)];
    // Greedy, CPU top-k, CPU top-p, and the full-vocab sampler that leaves JSON for GPU Gumbel.
    let samplers = [(0.0, 0, 1.0), (0.8, 40, 1.0), (1.0, 0, 0.9), (1.0, 0, 1.0)];
    let mut by_cap = [(0usize, 0usize, 0usize); 4];
    for model in models {
        for sampler in samplers {
            for budget in [3usize, 9, 64] {
                let one = decode(model, &tk, sampler, None, budget);
                assert_eq!(one.spans, one.toks.len() + usize::from(one.err.is_some()));
                for (ci, cap) in [1usize, 2, 7, 15].into_iter().enumerate() {
                    let spliced = decode(model, &tk, sampler, Some(cap), budget);
                    let at = format!("{model:?} sampler {sampler:?} budget {budget} cap {cap}");
                    assert_eq!(spliced.toks, one.toks, "tokens differ: {at}");
                    assert_eq!(spliced.err, one.err, "errors differ: {at}");
                    assert_eq!(spliced.tail, one.tail, "sampler stream differs: {at}");
                    assert_eq!(spliced.rows_read, one.rows_read, "rows sampled differ: {at}");
                    if matches!(model, Model::Follow) && sampler.0 == 0.0 && budget == 64 {
                        by_cap[ci].0 += spliced.toks.len();
                        by_cap[ci].1 += spliced.spans;
                        by_cap[ci].2 += one.spans;
                    }
                }
            }
        }
    }
    for (cap, (toks, spans, steps)) in [1, 2, 7, 15].iter().zip(by_cap) {
        eprintln!("canonical tool call (greedy), draft cap {cap}: {toks} tokens in {spans} spans ({steps} one-token steps; synthetic tokenizer and model)");
    }
    let (toks, spans, _) = by_cap[3];
    assert!(spans * 2 <= toks, "forced runs must advance several tokens per span: {toks} tokens, {spans} spans");
}

#[test]
fn a_poisoned_row_inside_a_span_fails_at_the_same_token() {
    let tk = merged_tokenizer();
    let one = decode(Model::PoisonAt(6), &tk, (0.0, 0, 1.0), None, 64);
    let spliced = decode(Model::PoisonAt(6), &tk, (0.0, 0, 1.0), Some(15), 64);
    assert_eq!(one.err, Some("model returned non-finite logits"));
    assert_eq!(one.toks.len(), 6);
    assert_eq!((spliced.toks, spliced.err), (one.toks, one.err));
    assert!(spliced.spans < one.spans, "the poisoned row was reached inside a span");
}

#[test]
fn the_run_ends_when_the_lane_leaves_json_for_gpu_gumbel() {
    let tk = merged_tokenizer();
    let sp = test_sp(&tk);
    let vocab = crate::json_grammar::VocabBytes::from_tokenizer(&tk);
    let mut a = active(&tk, &sp, 1.0, 0, 1.0);
    a.commit_sampled_token(sp.msg_model, &sp, &vocab, tk.eos);
    for t in tk.encode("Read", false) {
        a.commit_sampled_token(t, &sp, &vocab, tk.eos);
    }
    a.commit_sampled_token(sp.c_tool, &sp, &vocab, tk.eos);
    for t in tk.encode(r#"{"name":"Read","args":{"file_path":"/x""#, false) {
        a.commit_sampled_token(t, &sp, &vocab, tk.eos);
    }
    let draft = a.tool_grammar.as_ref().unwrap().forced_draft(&tk, sp.end, 15);
    assert_eq!(draft, [tk.encode("}}", false), vec![sp.end]].concat());
    // Every row strongly prefers its draft token; the row after `<|end_message|>` would be sampled by
    // GPU Gumbel in the decode step, so it must not be read here.
    let mut rows: Vec<Vec<f32>> = draft.iter().map(|&t| {
        let mut row = vec![-9.0f32; tk.vocab_len()];
        row[t as usize] = 9.0;
        row
    }).collect();
    rows.push(vec![f32::NAN; tk.vocab_len()]);
    let refs: Vec<&[f32]> = rows.iter().map(Vec::as_slice).collect();
    let stop = [tk.eos, sp.end_sampling];
    let (kept, err) = a.accept_forced_rows(&refs, &draft, 0.0, &sp, &vocab, tk.eos, &stop, 64);
    assert_eq!((kept, err), (draft, None));
    assert!(a.uses_gpu_gumbel());
}
