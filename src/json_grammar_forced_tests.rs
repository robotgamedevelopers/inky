//! Grammar-forced runs (t-later-grammar-fastforward): `AutoState::forced_byte` against a brute force
//! over all 256 bytes, `ToolCallGrammar::forced_bytes` / `forced_draft` on adversarial schemas, and
//! `accept_run`'s keep rule. The decode-equivalence proof drives `serve::Active` in
//! `src/serve/forced_run_tests.rs`.

use super::*;
use serde_json::json;

// `Tokenizer::for_byte_test` special ids, in its declaration order.
const MSG_MODEL: u32 = 1;
const C_THINK: u32 = 5;
const C_TEXT: u32 = 4;
const C_TOOL: u32 = 7;
const END: u32 = 8;
const END_SAMPLING: u32 = 9;
const EOS: u32 = 10;

fn catalog() -> Arc<ToolCatalog> {
    ToolCatalog::from_request(&json!({"tools": [
        {"type": "function", "function": {"name": "Read", "parameters": {
            "type": "object",
            "properties": {"file_path": {"type": "string"}},
            "required": ["file_path"],
            "additionalProperties": false}}},
        {"type": "function", "function": {"name": "Glob", "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}, "path_glob": {"type": "integer"}, "pa": {"type": "boolean"}},
            "required": ["path"],
            "additionalProperties": false}}},
        {"type": "function", "function": {"name": "名前", "parameters": {
            "type": "object",
            "properties": {"é1": {"type": "null"}, "è2": {"type": "boolean"}, "日本": {"type": "object",
                "properties": {"k": {"type": "array"}}, "required": ["k"], "additionalProperties": false}},
            "required": ["日本"],
            "additionalProperties": false}}},
        {"type": "function", "function": {"name": "we\"ird\\tool", "parameters": {
            "type": "object", "properties": {"q": {"type": ["string", "null"]}}}}}
    ]}))
    .unwrap()
}

fn observe(g: &mut ToolCallGrammar, tok: u32, vocab: &VocabBytes) {
    g.observe_token(tok, vocab, MSG_MODEL, C_THINK, C_TEXT, C_TOOL, END, END_SAMPLING, EOS);
}

/// A lane that has emitted `<|message_model|>tool<|content_invoke_tool_json|>` and then `json`'s bytes.
fn lane_after(tk: &Tokenizer, vocab: &VocabBytes, tool: &str, json: &[u8]) -> ToolCallGrammar {
    let mut g = ToolCallGrammar::new(catalog());
    observe(&mut g, MSG_MODEL, vocab);
    for t in tk.encode(tool, false) {
        observe(&mut g, t, vocab);
    }
    observe(&mut g, C_TOOL, vocab);
    assert!(g.is_in_json());
    // `for_byte_test` has one token per byte and no merges, so any byte string, even one that stops
    // inside a character, is a token sequence.
    for &b in json {
        let t = (0..tk.vocab_len() as u32)
            .find(|&id| vocab.non_special_bytes(id) == Some(&[b][..]))
            .unwrap();
        assert!(g.allows_token(t, vocab, END), "test prefix byte {b:#x} rejected");
        observe(&mut g, t, vocab);
    }
    g
}

fn forced(tool: &str, json: &[u8]) -> (Vec<u8>, bool) {
    let tk = Tokenizer::for_byte_test();
    let vocab = VocabBytes::from_tokenizer(&tk);
    lane_after(&tk, &vocab, tool, json).forced_bytes(512)
}

#[test]
fn wrapper_keys_names_and_closers_are_forced_and_whitespace_never_is() {
    // The first wrapper key is the model's choice (`name` or `args`); everything after its first byte
    // up to the first free string is forced: the key rest, `:`, the fixed name, `,`, `"args":{`, and
    // the only argument key.
    assert_eq!(forced("Read", b"").0, b"{\"");
    assert_eq!(forced("Read", b"{\"n"), (br#"ame":"Read","args":{"file_path":""#.to_vec(), false));
    // Whitespace the model chose does not stop the run; the grammar still admits one non-space byte.
    assert_eq!(forced("Read", b"{ \"name\" :").0, br#""Read","args":{"file_path":""#);
    // Closers and the end of the object.
    assert_eq!(forced("Read", br#"{"name":"Read","args":{"file_path":"/x""#), (b"}}".to_vec(), true));
    // `args` first: only `args` is required, so `,` (then `name`) and `}` are both open.
    assert_eq!(forced("Read", br#"{"args":{"file_path":"/x"}"#), (Vec::new(), false));
    // A free string, an open number and a complete object force nothing.
    assert_eq!(forced("Read", br#"{"name":"Read","args":{"file_path":"/"#).0, b"");
    assert_eq!(forced("Read", br#"{"name":"Read","args":{"file_path":"/x"}}"#), (Vec::new(), true));
}

#[test]
fn ambiguous_prefix_keys_stop_where_candidates_diverge() {
    // `pa`, `path`, `path_glob`: after `p` only `a` is admitted; after `pa` the key may close or go on.
    assert_eq!(forced("Glob", br#"{"name":"Glob","args":{"p"#).0, b"a");
    assert_eq!(forced("Glob", br#"{"name":"Glob","args":{"pat"#).0, b"h");
    // `path` is required and unseen, so `pa` (a boolean) may come first: `"`, `t` both open.
    assert_eq!(forced("Glob", br#"{"name":"Glob","args":{"pa"#).0, b"");
    // Once `path` is seen only `pa` and `path_glob` remain; both continue with `a`.
    assert_eq!(forced("Glob", br#"{"name":"Glob","args":{"path":"x","p"#).0, b"a");
    // A boolean value's literal tail is forced after its first byte.
    assert_eq!(forced("Glob", br#"{"name":"Glob","args":{"path":"x","pa":f"#).0, b"alse");
}

#[test]
fn unicode_names_and_keys_sharing_a_lead_byte_end_on_a_character_boundary() {
    let tk = Tokenizer::for_byte_test();
    let vocab = VocabBytes::from_tokenizer(&tk);
    // The fixed tool name is forced whole, multi-byte characters included.
    let g = lane_after(&tk, &vocab, "名前", "{\"name\":\"".as_bytes());
    assert_eq!(g.forced_bytes(512).0, "名前\",\"args\":{\"".as_bytes());
    assert_eq!(g.forced_draft(&tk, END, 64), tk.encode("名前\",\"args\":{\"", false));
    // `é1` and `è2` share the lead byte 0xC3: the byte run is that one byte, inside a character, so
    // the draft, which keeps whole characters only, is empty; after 0xC3 the keys diverge.
    let g = lane_after(&tk, &vocab, "名前", "{\"name\":\"名前\",\"args\":{\"日本\":{\"k\":[]},\"".as_bytes());
    assert_eq!(g.forced_bytes(512).0, vec![0xC3]);
    assert!(g.forced_draft(&tk, END, 64).is_empty());
    let g = lane_after(&tk, &vocab, "名前", &["{\"name\":\"名前\",\"args\":{\"日本\":{\"k\":[]},\"".as_bytes(), &[0xC3]].concat());
    assert_eq!(g.forced_bytes(512).0, b"");
    // `日本` is the only key starting 0xE6: its other five bytes, `"`, `:`, `{`, `"k":[` are forced.
    let g = lane_after(&tk, &vocab, "名前", "{\"name\":\"名前\",\"args\":{\"".as_bytes());
    assert_eq!(g.forced_bytes(512).0, b"");
    let g = lane_after(&tk, &vocab, "名前", &["{\"name\":\"名前\",\"args\":{\"".as_bytes(), &[0xE6]].concat());
    let (bytes, _) = g.forced_bytes(512);
    assert_eq!(bytes, "\u{65e5}\u{672c}\":{\"k\":[".as_bytes()[1..].to_vec());
    // The model stopped inside a character: the run starts with a continuation byte, so no draft.
    assert!(g.forced_draft(&tk, END, 64).is_empty());
    // A run that ends inside a character keeps its whole characters only.
    let g = lane_after(&tk, &vocab, "名前", "{\"name\":\"名前\",\"args\":{\"日本\":{\"k\":[]},\"è".as_bytes());
    assert_eq!(g.forced_draft(&tk, END, 64), tk.encode("2\":", false));
}

#[test]
fn escaped_tool_names_are_forced_as_escaped_json() {
    let (bytes, _) = forced("we\"ird\\tool", b"{\"name\":\"w");
    assert_eq!(bytes, br#"e\"ird\\tool","args":{"#);
}

#[test]
fn draft_appends_end_message_when_the_object_closes_and_respects_the_row_cap() {
    let tk = Tokenizer::for_byte_test();
    let vocab = VocabBytes::from_tokenizer(&tk);
    let g = lane_after(&tk, &vocab, "Read", br#"{"name":"Read","args":{"file_path":"/x""#);
    let mut want = tk.encode("}}", false);
    want.push(END);
    assert_eq!(g.forced_draft(&tk, END, 64), want);
    assert_eq!(g.forced_draft(&tk, END, 1), want[..1]);
    assert!(g.forced_draft(&tk, END, 0).is_empty());
    // Outside a tool-call span nothing is forced.
    let idle = ToolCallGrammar::new(catalog());
    assert_eq!(idle.forced_bytes(512), (Vec::new(), false));
    assert!(idle.forced_draft(&tk, END, 64).is_empty());
}

fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Every non-whitespace byte `s` admits.
fn admitted(s: &AutoState, arena: &SchemaArena, limits: GrammarLimits) -> Vec<u8> {
    (0u8..=255)
        .filter(|&b| !is_json_ws(b))
        .filter(|&b| {
            let mut n = *s;
            n.step_byte(b, arena, limits)
        })
        .collect()
}

#[test]
fn forced_byte_agrees_with_all_256_bytes_on_every_state_of_random_walks() {
    let cat = catalog();
    let mut roots: Vec<u16> = cat.tools.iter().map(|t| t.wrapper_schema).collect();
    roots.push(cat.fallback_wrapper_schema);
    roots.push(NO_SCHEMA);
    let mut rng = 0x6E6F_7661u64;
    let (mut states, mut forced_states) = (0usize, 0usize);
    for limits in [GrammarLimits::DEFAULT, GrammarLimits::adversarial_test()] {
        for &root in &roots {
            for _walk in 0..300 {
                let mut s = AutoState::new(root);
                for _ in 0..160 {
                    let adm = admitted(&s, &cat.arena, limits);
                    let open = matches!(
                        s.phase,
                        Phase::InString(StrMode::Free) | Phase::InNumber { .. } | Phase::InKey(KeyMode::Free { .. })
                    );
                    let got = s.forced_byte(&cat.arena, limits);
                    states += 1;
                    match got {
                        Some(b) => {
                            forced_states += 1;
                            assert_eq!(adm, vec![b], "forced byte {b:#x} is not the only admitted byte in {:?}", s.phase);
                        }
                        None if !open => assert_ne!(adm.len(), 1, "missed forced byte {adm:?} in {:?}", s.phase),
                        None => {}
                    }
                    // Mostly follow admitted bytes; sometimes whitespace, to cover ws runs and limits.
                    let r = splitmix(&mut rng);
                    let pick = if adm.is_empty() || r.is_multiple_of(11) { b" \n\t"[(r % 3) as usize] } else { adm[(r >> 8) as usize % adm.len()] };
                    let mut n = s;
                    if n.step_byte(pick, &cat.arena, limits) {
                        s = n;
                    } else if adm.is_empty() {
                        break;
                    }
                }
            }
        }
    }
    eprintln!("forced_byte: {states} states checked, {forced_states} forced");
    assert!(forced_states > 1000, "walks reached too few forced states: {forced_states}");
}

#[test]
fn accept_run_keeps_through_the_first_mismatch_and_stops_on_end_or_error() {
    let rows = |picks: &'static [u32], ends: &'static [bool]| move |r: usize| -> Result<(u32, bool), &'static str> {
        if picks[r] == 0 { Err("bad row") } else { Ok((picks[r], ends[r])) }
    };
    // Every draft token confirmed: all rows, the last row's token is the bonus.
    assert_eq!(accept_run(&[1, 2, 3], rows(&[1, 2, 3, 9], &[false; 4])), (vec![1, 2, 3, 9], None));
    // The sampled token differs at row 1: it is kept, rows after it are not read.
    assert_eq!(accept_run(&[1, 2, 3], rows(&[1, 5, 0, 0], &[false; 4])), (vec![1, 5], None));
    // A stop at row 1 ends the run even though the draft matched.
    assert_eq!(accept_run(&[1, 2, 3], rows(&[1, 2, 0, 0], &[false, true, false, false])), (vec![1, 2], None));
    // A row that fails keeps what came before and reports the error.
    assert_eq!(accept_run(&[1, 2, 3], rows(&[1, 2, 0, 0], &[false; 4])), (vec![1, 2], Some("bad row")));
    // An empty draft is one-token decoding.
    assert_eq!(accept_run(&[], rows(&[7], &[false])), (vec![7], None));
}
