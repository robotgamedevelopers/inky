//! Offline prompt-lookup acceptance on recorded request bodies (an ignored test; no GPU, no sockets).
//!
//! Each body is a whole agent conversation. It is rendered once with the serving chat template and the
//! GGUF's tokenizer; every assistant message in it is a stream the model generated, with everything
//! before it as that turn's history. `prompt_lookup::replay` then counts how many of those tokens prompt
//! lookup would have drafted and had accepted at `k = 3, 5, 8`.
//!
//! ```text
//! INKY_TEST_MODEL=/path/Inkling-2-Mini-Q4_K_M.gguf INKY_PL_REPLAY_BODIES=/path/bodies \
//!   cargo test --locked --bin inky prompt_lookup_replay -- --ignored --nocapture
//! ```

use super::*;
use crate::prompt_lookup::ReplayStats;

/// `(history, generated)` for every assistant message of a rendered conversation: generation starts
/// after the `<|message_model|>` marker and runs through the message's `<|end_message|>`.
fn assistant_segments(toks: &[u32], sp: &Specials) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < toks.len() {
        if toks[i] == sp.msg_model {
            let start = i + 1;
            let mut end = start;
            while end < toks.len() && toks[end] != sp.end {
                end += 1;
            }
            let end = (end + 1).min(toks.len());
            if end > start {
                out.push((start, end));
            }
            i = end;
        } else {
            i += 1;
        }
    }
    out
}

/// A drafting policy replayed offline.
#[derive(Clone, Copy, Debug)]
enum Policy {
    /// The current `--dspark` suffix drafter, greedy branch (temp 0): longest suffix up to `ngram_order`
    /// (4), its most recent occurrence, continuation copied from history only.
    DsparkGreedy,
    /// The current `--dspark` suffix drafter as agent traffic runs it (temp 1, top_k 64, top_p 0.95):
    /// each draft is *sampled* from soft suffix boosts over every order's hits. Counted as accepted when
    /// the sampled draft equals the recorded token (one draw of the coupling; a soft `q` is accepted with
    /// `min(1, p/q)`, so this is the right order of magnitude, not exact).
    DsparkSampled,
    /// `INK_PROMPT_LOOKUP`: rolling-hash index, longest suffix up to 8, one-hot draft, proposals that run
    /// on into repeats; propose only when the match is at least `min_order` tokens.
    PromptLookup { min_order: usize },
}

fn replay_policy(
    policy: Policy,
    prompt: &[u32],
    generated: &[u32],
    k: usize,
    drafter: &crate::dspark::DsparkDrafter,
    seed: u64,
) -> ReplayStats {
    match policy {
        Policy::PromptLookup { min_order } => {
            let mut idx = crate::prompt_lookup::PromptLookup::new();
            crate::prompt_lookup::replay_with(prompt, generated, k, |h, k| {
                idx.sync(h);
                idx.propose(h, k).filter(|p| p.order >= min_order).map(|p| (p.tokens, p.order))
            })
        }
        Policy::DsparkGreedy | Policy::DsparkSampled => {
            let sampled = matches!(policy, Policy::DsparkSampled);
            let mut ds = crate::sampler::Sampler::draft(if sampled { 1.0 } else { 0.0 }, 64, 0.95, 0.0, seed);
            crate::prompt_lookup::replay_with(prompt, generated, k, |h, k| {
                let p = drafter.propose(h, k, sampled, None, &mut ds);
                (!p.tokens.is_empty()).then_some((p.tokens, 0))
            })
        }
    }
}

#[test]
#[ignore = "needs INKY_TEST_MODEL (tokenizer) and INKY_PL_REPLAY_BODIES (recorded request bodies)"]
fn prompt_lookup_replay_acceptance_on_recorded_bodies() {
    let model = std::env::var("INKY_TEST_MODEL").expect("INKY_TEST_MODEL");
    let dir = std::env::var("INKY_PL_REPLAY_BODIES").expect("INKY_PL_REPLAY_BODIES");
    let g = crate::gguf::Gguf::open(&model).expect("open gguf");
    let tk = Tokenizer::load(&g);
    let sp = Specials::try_from_tokenizer(&tk).expect("specials");
    let n_vocab = tk.vocab_len();
    // The current drafter as `--dspark` loads a suffix GGUF (ngram_order 4, the loader's default).
    std::fs::create_dir_all("target").expect("target dir");
    let gguf = std::path::Path::new("target").join(format!("pl-replay-suffix-{}.gguf", std::process::id()));
    crate::dspark::write_suffix_dspark_gguf(&gguf, n_vocab, 64, 4).expect("suffix gguf");
    let drafter = crate::dspark::DsparkDrafter::load(&gguf, n_vocab, 64, 0).expect("load suffix drafter");
    let _ = std::fs::remove_file(&gguf);

    let mut segments: Vec<(Vec<u32>, usize, usize, bool)> = Vec::new(); // (rendered, start, end, last in body)
    let mut paths: Vec<_> =
        std::fs::read_dir(&dir).expect("bodies dir").filter_map(|e| e.ok().map(|e| e.path())).collect();
    paths.sort();
    let mut seen = std::collections::HashSet::new();
    let (mut bodies, mut rendered_tokens) = (0usize, 0usize);
    for p in &paths {
        let Ok(text) = std::fs::read_to_string(p) else { continue };
        let Ok(req) = serde_json::from_str::<Value>(&text) else { continue };
        // Chat-completions bodies render as sent; Anthropic `/v1/messages` bodies are translated first.
        let (chat, cont) = if req.get("system").is_some() {
            translate_messages(&req).unwrap_or((req.clone(), Vec::new()))
        } else {
            (req.clone(), Vec::new())
        };
        let Ok(toks) = render_limited(&tk, &sp, &chat, "medium", usize::MAX / 2, &cont) else { continue };
        bodies += 1;
        rendered_tokens += toks.len();
        let segs = assistant_segments(&toks, &sp);
        let n = segs.len();
        for (si, (a, b)) in segs.into_iter().enumerate() {
            // Conversations share earlier turns: each generated message counts once.
            if seen.insert(toks[a..b].to_vec()) {
                segments.push((toks.clone(), a, b, si + 1 == n));
            }
        }
    }
    let gen_tokens: usize = segments.iter().map(|s| s.2 - s.1).sum();
    eprintln!(
        "[prompt-lookup replay] bodies={bodies} rendered_tokens={rendered_tokens} unique_assistant_messages={} generated_tokens={gen_tokens}",
        segments.len()
    );
    // `INKY_PL_REPLAY_FAST=1` skips the current drafter's sampled branch (it rescans the history per token).
    let fast = std::env::var_os("INKY_PL_REPLAY_FAST").is_some();
    let policies: Vec<Policy> = [
        Policy::DsparkGreedy,
        Policy::DsparkSampled,
        Policy::PromptLookup { min_order: 1 },
        Policy::PromptLookup { min_order: 2 },
        Policy::PromptLookup { min_order: 3 },
    ]
    .into_iter()
    .filter(|p| !(fast && matches!(p, Policy::DsparkSampled)))
    .collect();
    for policy in policies {
        for k in [3usize, 5, 8] {
            let mut st = ReplayStats::default();
            for (si, (toks, a, b, _)) in segments.iter().enumerate() {
                st.add(&replay_policy(policy, &toks[..*a], &toks[*a..*b], k, &drafter, si as u64));
            }
            let g = st.generated.max(1) as f64;
            eprintln!(
                "[prompt-lookup replay] {policy:?} k={k}: predicted {:.1}% of generated tokens; tokens/step {:.3}; \
                 steps with a proposal {:.1}%; accepted/proposed {:.1}% ({} / {}); accept-length hist {:?}",
                100.0 * st.accepted as f64 / g,
                st.generated as f64 / st.steps.max(1) as f64,
                100.0 * st.steps_with_match as f64 / st.steps.max(1) as f64,
                100.0 * st.accepted as f64 / st.proposed.max(1) as f64,
                st.accepted,
                st.proposed,
                st.accept_hist,
            );
            if matches!(policy, Policy::PromptLookup { min_order: 1 }) {
                let orders: Vec<String> = st
                    .by_order
                    .iter()
                    .enumerate()
                    .skip(1)
                    .map(|(n, &(steps, acc))| {
                        format!("n={n}: {steps} steps {:.2} acc/step", acc as f64 / steps.max(1) as f64)
                    })
                    .collect();
                eprintln!("[prompt-lookup replay]   by match length: {}", orders.join("; "));
            }
        }
    }
    // Where the predictable tokens are: tool-call JSON (after `<|content_invoke_tool_json|>`) is drafted by
    // neither the DSpark path nor prompt lookup today (a lane with open JSON grammar does not draft).
    for k in [3usize, 5, 8] {
        let (mut free, mut json) = (ReplayStats::default(), ReplayStats::default());
        for (toks, a, b, _) in &segments {
            let c = (*a..*b).find(|&i| toks[i] == sp.c_tool).unwrap_or(*b);
            free.add(&replay_policy(Policy::PromptLookup { min_order: 1 }, &toks[..*a], &toks[*a..c], k, &drafter, 0));
            json.add(&replay_policy(Policy::PromptLookup { min_order: 1 }, &toks[..c], &toks[c..*b], k, &drafter, 0));
        }
        for (label, st) in [("outside tool-call JSON", &free), ("inside tool-call JSON", &json)] {
            eprintln!(
                "[prompt-lookup replay] PromptLookup k={k} {label}: {} tokens, predicted {:.1}%, tokens/step {:.3}",
                st.generated,
                100.0 * st.accepted as f64 / st.generated.max(1) as f64,
                st.generated as f64 / st.steps.max(1) as f64
            );
        }
    }
    assert!(bodies > 0, "no bodies rendered from {dir}");
}
