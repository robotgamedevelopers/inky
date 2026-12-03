//! Standalone CPU trace generator binding the real `src/serve/think_cap.rs`,
//! real `src/json_grammar.rs` (`ToolCallGrammar`, `ToolCatalog`, `VocabBytes`),
//! real `Specials`, real `LiveCounters`, real `ThinkBudget`, real multi-token
//! speculative verify commit loop, and real `TurnDelivery` count reconciliation
//! from `src/serve.rs` / `src/serve/live.rs` directly to `specs/ThinkCap.tla`.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

pub mod tokenizer {
    pub const SPECIAL_STRS: [&str; 12] = [
        "<|message_user|>",
        "<|message_model|>",
        "<|message_system|>",
        "<|message_tool|>",
        "<|content_text|>",
        "<|content_thinking|>",
        "<|content_xml|>",
        "<|content_invoke_tool_json|>",
        "<|end_message|>",
        "<|content_model_end_sampling|>",
        "<|endoftext|>",
        "<|eos|>",
    ];

    pub const ID_THINK_BODY: u32 = 12;
    pub const ID_BRIDGE_TOK: u32 = 13;
    pub const ID_TEXT_BODY: u32 = 14;
    pub const ID_HEADER_TOK: u32 = 15;
    pub const ID_JSON_BODY: u32 = 16;

    pub struct Tokenizer {
        entries: Vec<(Vec<u8>, bool)>,
        pub eos: u32,
    }

    impl Tokenizer {
        pub fn new() -> Self {
            let mut entries: Vec<(Vec<u8>, bool)> =
                SPECIAL_STRS.iter().map(|s| (s.as_bytes().to_vec(), true)).collect();
            entries.push((b"t".to_vec(), false));                        // 12: ThinkBody
            entries.push((b"b".to_vec(), false));                        // 13: BridgeTok
            entries.push((b"a".to_vec(), false));                        // 14: TextBody
            entries.push((b"fn".to_vec(), false));                       // 15: HeaderTok
            entries.push((br#"{"name":"fn","args":{}}"#.to_vec(), false)); // 16: JsonBody
            let eos = 11;
            Self { entries, eos }
        }

        pub fn vocab_len(&self) -> usize {
            self.entries.len()
        }

        pub fn is_special(&self, id: u32) -> bool {
            self.entries.get(id as usize).is_some_and(|e| e.1)
        }

        pub fn decode_bytes(&self, id: u32) -> Vec<u8> {
            self.entries[id as usize].0.clone()
        }

        pub fn endoftext(&self) -> Option<u32> {
            Some(10)
        }

        pub fn encode(&self, s: &str, special: bool) -> Vec<u32> {
            if special {
                for (idx, &sp) in SPECIAL_STRS.iter().enumerate() {
                    if s == sp {
                        return vec![idx as u32];
                    }
                }
            }
            if s.is_empty() {
                return Vec::new();
            }
            s.bytes().map(|_| ID_BRIDGE_TOK).collect()
        }
    }
}

use tokenizer::Tokenizer;

#[allow(dead_code)]
mod dispatch_trace {
    #[derive(Default)]
    pub struct DispatchCounters;
    pub struct DispatchTrace;
}

#[allow(dead_code)]
mod block_cache {
    #[derive(Default)]
    pub struct CacheStats;
}

#[allow(dead_code)]
mod live_mod {
    use super::block_cache::CacheStats;
    use super::{AtomicBool, AtomicU64, AtomicUsize, Mutex};
    include!("live_extracted.rs");
}

use live_mod::LiveCounters;

#[allow(dead_code)]
#[path = "json_grammar.rs"]
pub mod json_grammar;

include!("specials_extracted.rs");

#[allow(dead_code)]
#[path = "think_cap.rs"]
mod think_cap;

include!("think_budget_extracted.rs");

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tok {
    MsgModel,
    CThink,
    ThinkBody,
    BridgeTok,
    CText,
    TextBody,
    HeaderTok,
    CTool,
    JsonBody,
    End,
    EndSampling,
    RoleStop,
}

impl Tok {
    fn to_id(self, sp: &Specials) -> u32 {
        match self {
            Tok::MsgModel => sp.msg_model,
            Tok::CThink => sp.c_think,
            Tok::ThinkBody => tokenizer::ID_THINK_BODY,
            Tok::BridgeTok => tokenizer::ID_BRIDGE_TOK,
            Tok::CText => sp.c_text,
            Tok::TextBody => tokenizer::ID_TEXT_BODY,
            Tok::HeaderTok => tokenizer::ID_HEADER_TOK,
            Tok::CTool => sp.c_tool,
            Tok::JsonBody => tokenizer::ID_JSON_BODY,
            Tok::End => sp.end,
            Tok::EndSampling => sp.end_sampling,
            Tok::RoleStop => sp.msg_user,
        }
    }

    fn from_id(id: u32, sp: &Specials) -> Self {
        if id == sp.msg_model {
            Tok::MsgModel
        } else if id == sp.c_think {
            Tok::CThink
        } else if id == tokenizer::ID_THINK_BODY {
            Tok::ThinkBody
        } else if id == tokenizer::ID_BRIDGE_TOK {
            Tok::BridgeTok
        } else if id == sp.c_text {
            Tok::CText
        } else if id == tokenizer::ID_TEXT_BODY {
            Tok::TextBody
        } else if id == tokenizer::ID_HEADER_TOK {
            Tok::HeaderTok
        } else if id == sp.c_tool {
            Tok::CTool
        } else if id == tokenizer::ID_JSON_BODY {
            Tok::JsonBody
        } else if id == sp.end {
            Tok::End
        } else if id == sp.end_sampling {
            Tok::EndSampling
        } else if sp.is_role_stop(id) {
            Tok::RoleStop
        } else {
            panic!("unknown token id {id}")
        }
    }

    fn tla_name(self) -> &'static str {
        match self {
            Tok::MsgModel => "MsgModel",
            Tok::CThink => "CThink",
            Tok::ThinkBody => "ThinkBody",
            Tok::BridgeTok => "BridgeTok",
            Tok::CText => "CText",
            Tok::TextBody => "TextBody",
            Tok::HeaderTok => "HeaderTok",
            Tok::CTool => "CTool",
            Tok::JsonBody => "JsonBody",
            Tok::End => "End",
            Tok::EndSampling => "EndSampling",
            Tok::RoleStop => "RoleStop",
        }
    }

    fn is_closer(self) -> bool {
        matches!(
            self,
            Tok::RoleStop | Tok::CText | Tok::CTool | Tok::MsgModel | Tok::End | Tok::EndSampling
        )
    }
}

struct ProgStub {
    scheduler_touched: bool,
    thinking_tokens: usize,
    answer_tokens: usize,
}

fn delivery_counts(reply_counter: &ThinkBudget, prog: &ProgStub) -> (usize, usize) {
    let mut thinking_tokens = reply_counter.used;
    let mut answer_tokens = reply_counter.answer_tokens;
    include!("delivery_merge_extracted.rs");
    (thinking_tokens, answer_tokens)
}

fn build_tool_catalog() -> Arc<json_grammar::ToolCatalog> {
    use serde_json::Value;
    let mut fn_obj = BTreeMap::new();
    fn_obj.insert("name".to_string(), Value::String("fn".to_string()));
    let mut params = BTreeMap::new();
    params.insert("type".to_string(), Value::String("object".to_string()));
    fn_obj.insert("parameters".to_string(), Value::Object(params));
    let mut tool_item = BTreeMap::new();
    tool_item.insert("type".to_string(), Value::String("function".to_string()));
    tool_item.insert("function".to_string(), Value::Object(fn_obj));
    let mut root = BTreeMap::new();
    root.insert("tools".to_string(), Value::Array(vec![Value::Object(tool_item)]));
    json_grammar::ToolCatalog::from_request(&Value::Object(root)).expect("valid tool catalog")
}

fn inspect_real_grammar(
    g: &json_grammar::ToolCallGrammar,
    vocab: &json_grammar::VocabBytes,
    sp: &Specials,
) -> (&'static str, bool, bool) {
    let dbg = format!("{g:?}");
    let mode = if g.is_in_json() {
        "Json"
    } else if dbg.contains("mode: Header") {
        "Header"
    } else {
        "Idle"
    };
    let header_has_tok = mode == "Header" && !dbg.contains("header_buf: []");
    let json_ready = g.is_in_json() && g.allows_token(sp.end, vocab, sp.end);
    (mode, header_has_tok, json_ready)
}

struct VerifyJobStub {
    max: usize,
}

struct VerifyLaneStub {
    job: VerifyJobStub,
    gen: usize,
    think: ThinkBudget,
    tool_grammar: Option<json_grammar::ToolCallGrammar>,
}

include!("verify_lane_extracted.rs");

struct VerifyEngineStub {
    max_ctx: usize,
}

fn run_extracted_verify_loop(
    a: &mut VerifyLaneStub,
    raw_emitted: Vec<u32>,
    sp: &Specials,
    tk: &Tokenizer,
    vocab_bytes: &json_grammar::VocabBytes,
    live: &LiveCounters,
    stop: &[u32],
) -> Vec<u32> {
    let eng = VerifyEngineStub { max_ctx: 4096 };
    let p0 = 0usize;
    let mut final_emitted = Vec::with_capacity(raw_emitted.len());
    // The walk drives a DSpark round (drafts verified without the grammar mask), so the lane is not one of
    // prompt lookup's grammar-verified `json_lanes` and a round stops where the lane enters JSON.
    let json_lanes = [false];
    let si = 0usize;
    include!("verify_commit_extracted.rs");
    final_emitted
}

struct Harness {
    tk: Tokenizer,
    sp: Specials,
    vocab: json_grammar::VocabBytes,
    stop_ids: [u32; 5],
    req_budget: usize,
    max_gen: usize,
    max_gen_domain_max: usize,
    answer_room: usize,
    bridge_len: usize,
    think: ThinkBudget,
    reply_counter: ThinkBudget,
    grammar: json_grammar::ToolCallGrammar,
    live: LiveCounters,
    gen: usize,
    post_stop_checked: bool,
    think_span_emitted: usize,
    cont_at_cap: bool,
    last_committed_close_msg_model: bool,
    post_close_tokens: usize,
    done_reason: &'static str,
}

impl Harness {
    fn new(
        req_budget: usize,
        max_gen: usize,
        answer_room: usize,
        bridge_len: usize,
        max_gen_domain_max: usize,
    ) -> Self {
        let tk = Tokenizer::new();
        let sp = Specials::try_from_tokenizer(&tk).expect("specials from trace tokenizer");
        let _ = (sp.c_xml, sp.endoftext);
        let vocab = json_grammar::VocabBytes::from_tokenizer(&tk);
        let stop_ids = [tk.eos, sp.end_sampling, sp.msg_user, sp.msg_system, sp.msg_tool];
        let bridge: Vec<u32> = vec![Tok::BridgeTok.to_id(&sp); bridge_len];
        let pol = think_cap::ThinkCapPolicy::new(answer_room, &bridge, &sp);
        let think = ThinkBudget::with_policy(req_budget, max_gen, pol.answer_room, pol.close);
        // As the scheduler builds it (`with_marks`): the grammar masks and rewrites with the served specials.
        let grammar = json_grammar::ToolCallGrammar::new(build_tool_catalog()).with_marks(sp.span_marks());
        Self {
            tk,
            sp,
            vocab,
            stop_ids,
            req_budget,
            max_gen,
            max_gen_domain_max,
            answer_room,
            bridge_len,
            think,
            reply_counter: ThinkBudget::new(0),
            grammar,
            live: LiveCounters::default(),
            gen: 0,
            post_stop_checked: false,
            think_span_emitted: 0,
            cont_at_cap: false,
            last_committed_close_msg_model: false,
            post_close_tokens: 0,
            done_reason: "none",
        }
    }

    fn close_from_tla(&self) -> usize {
        let unbounded = self.max_gen_domain_max + 10;
        if self.req_budget == 0 {
            return unbounded;
        }
        // Probe `think.room.must_close(at)` directly from the real `Room` instance inside `self.think`.
        for at in 0..=self.max_gen_domain_max {
            if self.think.room.must_close(at) {
                return at;
            }
        }
        unbounded
    }

    fn step_raw(&mut self, raw_tok: Tok) {
        assert_eq!(self.done_reason, "none");
        assert!(self.gen < self.max_gen);
        if self.grammar.is_in_json() {
            let rid = raw_tok.to_id(&self.sp);
            assert!(
                self.grammar.allows_token(rid, &self.vocab, self.sp.end),
                "raw token {raw_tok:?} rejected by real ToolCallGrammar in Json mode"
            );
        }
        let was_forcing = self.think.is_forcing();
        let was_hit = self.think.hit_at.is_some();
        let pre_in_think = self.think.in_think;
        let pre_role_stopped = self.think.role_stopped;
        let pre_seen = self.think.seen;
        let pre_used = self.think.used;
        let over = pre_used >= self.think.budget || self.think.room.must_close(pre_seen);

        if !was_forcing && pre_in_think && self.req_budget > 0 && over && !raw_tok.is_closer() {
            self.cont_at_cap = true;
        }

        let obs_id = self.think.observe_eos(raw_tok.to_id(&self.sp), &self.sp, self.tk.eos);
        self.think.publish(&self.live);
        let _ = self.reply_counter.observe_eos(obs_id, &self.sp, self.tk.eos);
        self.grammar.observe_token(
            obs_id,
            &self.vocab,
            self.sp.msg_model,
            self.sp.c_think,
            self.sp.c_text,
            self.sp.c_tool,
            self.sp.end,
            self.sp.end_sampling,
            self.tk.eos,
        );
        let obs_tok = Tok::from_id(obs_id, &self.sp);
        let fired_cap_now = !was_forcing && !was_hit && self.think.hit_at.is_some();
        let forced_rehit = !was_forcing && was_hit && obs_tok != raw_tok;

        if !was_forcing && !fired_cap_now && !forced_rehit && !pre_role_stopped && pre_in_think && !raw_tok.is_closer() {
            self.think_span_emitted += 1;
        }

        self.gen += 1;
        self.last_committed_close_msg_model =
            (was_forcing || fired_cap_now || forced_rehit) && !self.think.is_forcing() && obs_tok == Tok::MsgModel;
        if !was_forcing && !fired_cap_now && !forced_rehit && was_hit {
            self.post_close_tokens += 1;
        }

        if self.stop_ids.contains(&obs_id) {
            self.done_reason = "stop";
        } else if self.gen >= self.max_gen {
            self.done_reason = "length";
        }
    }

    fn post_role_stop_observe(&mut self, raw_tok: Tok) {
        assert!(!self.post_stop_checked);
        let obs_id = self.think.observe_eos(raw_tok.to_id(&self.sp), &self.sp, self.tk.eos);
        self.think.publish(&self.live);
        let _ = self.reply_counter.observe_eos(obs_id, &self.sp, self.tk.eos);
        self.post_stop_checked = true;
    }

    /// Runs a `1 + draft_k` speculative proposal: if `think.draft_ok(draft_k)` and `!grammar.is_in_json()`,
    /// masks all `1 + draft_k` candidates under a SINGLE step-start `ban_token` and commits through the
    /// real extracted `src/serve.rs` verify loop, emitting each committed step into `states`.
    /// Otherwise falls back to single-token decode (re-evaluating `ban_token` per step).
    fn drive_verify_or_decode(&mut self, proposed: &[Tok], states: &mut Vec<String>) {
        assert!(!proposed.is_empty());
        let draft_k = proposed.len() - 1;
        let rem = self.max_gen.saturating_sub(self.gen);
        if draft_k >= 1 && rem > draft_k && !self.grammar.is_in_json() && self.think.draft_ok(draft_k) {
            let step_ban = self.think.ban_token(&self.sp);
            let raw_emitted: Vec<u32> = proposed
                .iter()
                .map(|&t| {
                    let id = t.to_id(&self.sp);
                    if Some(id) == step_ban { self.sp.c_text } else { id }
                })
                .collect();

            let mut lane_clone = VerifyLaneStub {
                job: VerifyJobStub { max: self.max_gen },
                gen: self.gen,
                think: self.think.clone(),
                tool_grammar: Some(self.grammar.clone()),
            };
            let live_clone = LiveCounters::default();
            let final_emitted = run_extracted_verify_loop(
                &mut lane_clone,
                raw_emitted.clone(),
                &self.sp,
                &self.tk,
                &self.vocab,
                &live_clone,
                &self.stop_ids,
            );
            assert!(!final_emitted.is_empty());
            for &rid in &raw_emitted[..final_emitted.len()] {
                let chosen = Tok::from_id(rid, &self.sp);
                self.step_raw(chosen);
                states.push(self.format_state("Step", Some(chosen)));
            }
            assert_eq!(self.think.seen, lane_clone.think.seen);
            assert_eq!(self.think.used, lane_clone.think.used);
            assert_eq!(self.think.in_think, lane_clone.think.in_think);
            assert_eq!(self.think.banned, lane_clone.think.banned);
            assert_eq!(self.think.hit_at, lane_clone.think.hit_at);
            assert_eq!(
                self.grammar.is_in_json(),
                lane_clone.tool_grammar.as_ref().unwrap().is_in_json()
            );
        } else {
            for &t in proposed {
                if self.done_reason != "none" {
                    break;
                }
                let banned_c_think = self.think.ban_token(&self.sp) == Some(self.sp.c_think);
                let chosen = if self.grammar.is_in_json() && t == Tok::ThinkBody {
                    Tok::JsonBody
                } else if t == Tok::CThink && banned_c_think {
                    Tok::CText
                } else if t == Tok::ThinkBody && self.think.mode == 2 {
                    Tok::TextBody
                } else {
                    t
                };
                self.step_raw(chosen);
                states.push(self.format_state("Step", Some(chosen)));
            }
        }
    }

    fn format_state(&self, action: &str, raw_tok: Option<Tok>) -> String {
        let forcing_str = self
            .think
            .forcing
            .iter()
            .map(|&id| format!("\"{}\"", Tok::from_id(id, &self.sp).tla_name()))
            .collect::<Vec<_>>()
            .join(", ");
        let b = |v: bool| if v { "TRUE" } else { "FALSE" };
        let draft_str = (1usize..=4)
            .map(|k| b(self.think.draft_ok(k)))
            .collect::<Vec<_>>()
            .join(", ");
        let hit = self.think.hit_at.map_or(-1isize, |u| u as isize);
        let raw = raw_tok.map_or("MsgModel", |t| t.tla_name());
        let prog = ProgStub {
            scheduler_touched: true,
            thinking_tokens: self.think.used,
            answer_tokens: self.think.answer_tokens,
        };
        let (rec_think, rec_ans) = delivery_counts(&self.reply_counter, &prog);
        let (gm, hht_b, jr_b) = inspect_real_grammar(&self.grammar, &self.vocab, &self.sp);
        let hht = b(hht_b);
        let jr = b(jr_b);
        let hits = self.live.think_budget_hits.load(Ordering::Relaxed);
        let clamp = self.live.think_cap_room_clamped.load(Ordering::Relaxed);
        let p_tool = self.live.think_cap_tool_calls.load(Ordering::Relaxed);
        let p_ans = self.live.think_cap_answer_tokens.load(Ordering::Relaxed);
        format!(
            "[action |-> \"{action}\", raw_tok |-> \"{raw}\", \
             req_budget |-> {rb}, max_gen |-> {mg}, answer_room |-> {ar}, bridge_len |-> {bl}, \
             eff_budget |-> {eb}, close_from |-> {cf}, room_clamped |-> {rc}, \
             seen |-> {seen}, gen |-> {gen}, \
             in_think |-> {it}, entered_think |-> {et}, role_stopped |-> {rs}, post_stop_checked |-> {psc}, \
             used |-> {used}, think_span_emitted |-> {tse}, recorded_thinking |-> {rt}, \
             hard_banned |-> {hb}, think_banned |-> {tb}, draft_ok_vec |-> <<{draft_str}>>, \
             hit_at |-> {hit}, cont_at_cap |-> {cac}, mode |-> {mode}, forcing |-> <<{forcing_str}>>, \
             grammar_mode |-> \"{gm}\", header_has_tok |-> {hht}, json_ready |-> {jr}, \
             last_committed_close_msg_model |-> {lcc}, post_close_tokens |-> {pct}, \
             answer_tokens |-> {at}, cap_answer_tokens |-> {cat}, cap_tool_call |-> {ctc}, \
             published_hits |-> {ph}, published_clamp |-> {pc}, \
             published_tool |-> {pt}, published_cap_answer |-> {pca}, done_reason |-> \"{dr}\"]",
            rb = self.req_budget,
            mg = self.max_gen,
            ar = self.answer_room,
            bl = self.bridge_len,
            eb = self.think.budget,
            cf = self.close_from_tla(),
            rc = b(self.think.clamped),
            seen = self.think.seen,
            gen = self.gen,
            it = b(self.think.in_think),
            et = b(self.think.entered_think),
            rs = b(self.think.role_stopped),
            psc = b(self.post_stop_checked),
            used = self.think.used,
            tse = self.think_span_emitted,
            rt = rec_think,
            hb = b(self.think.banned),
            tb = b(self.think.ban_token(&self.sp).is_some()),
            cac = b(self.cont_at_cap),
            mode = self.think.mode,
            lcc = b(self.last_committed_close_msg_model),
            pct = self.post_close_tokens,
            at = rec_ans,
            cat = self.think.cap_answer_tokens,
            ctc = b(self.think.cap_tool_call),
            ph = hits,
            pc = clamp,
            pt = p_tool,
            pca = p_ans,
            dr = self.done_reason,
        )
    }
}

const DOMAIN_MAX_GEN: usize = 14;

fn record_walk(
    req_budget: usize,
    max_gen: usize,
    answer_room: usize,
    bridge_len: usize,
    toks: &[Tok],
) -> (Harness, Vec<String>) {
    let mut h = Harness::new(req_budget, max_gen, answer_room, bridge_len, DOMAIN_MAX_GEN);
    let mut states = vec![h.format_state("Init", None)];
    for &t in toks {
        if h.done_reason != "none" {
            break;
        }
        h.drive_verify_or_decode(&[t], &mut states);
    }
    (h, states)
}

fn main() {
    let mut traces = Vec::new();
    let mut saw_hit = false;
    let mut saw_natural_closers = true;
    let mut saw_bridge = false;
    let mut saw_clamp_entered = false;
    let mut saw_clamp_skipped = false;
    let mut saw_reentry = false;
    let mut saw_nested_cthink = false;
    let mut saw_verify = false;
    let mut saw_role_stop_freeze = false;
    let mut saw_tiny_ban = false;

    // 1. Cap hit + bridge=0 + real ToolCallGrammar HeaderTok("fn") -> CTool -> JsonBody -> End
    let (h1, t1) = record_walk(
        1,
        9,
        2,
        0,
        &[
            Tok::MsgModel,
            Tok::CThink,
            Tok::ThinkBody,
            Tok::ThinkBody,   // forced End
            Tok::EndSampling, // forced MsgModel (raw stop ignored)
            Tok::HeaderTok,
            Tok::CTool,
            Tok::JsonBody,
            Tok::End,
        ],
    );
    saw_hit |= h1.live.think_budget_hits.load(Ordering::Relaxed) == 1
        && h1.think.cap_tool_call
        && h1.live.think_cap_tool_calls.load(Ordering::Relaxed) == 1
        && h1.think.cap_answer_tokens == 1
        && h1.live.think_cap_answer_tokens.load(Ordering::Relaxed) == 1;
    traces.push(t1);

    // 2. Room-clamped budget (`req_budget=4, max_gen=8, answer_room=2` -> `eff=2, clamped=true`)
    let (h2, t2) = record_walk(
        4,
        8,
        2,
        0,
        &[
            Tok::MsgModel,
            Tok::CThink,
            Tok::ThinkBody,
            Tok::ThinkBody,
            Tok::ThinkBody,
            Tok::EndSampling,
            Tok::CText,
            Tok::TextBody,
        ],
    );
    saw_clamp_entered |= h2.live.think_cap_room_clamped.load(Ordering::Relaxed) == 1;
    traces.push(t2);

    // 3. Non-empty bridge=2 (`req_budget=1, max_gen=8, answer_room=0`) -> forced [Bridge, Bridge, End, MsgModel] -> CTool -> JsonBody
    let (h3, t3) = record_walk(
        1,
        8,
        0,
        2,
        &[
            Tok::MsgModel,
            Tok::CThink,
            Tok::ThinkBody,
            Tok::ThinkBody,
            Tok::ThinkBody,
            Tok::ThinkBody,
            Tok::EndSampling,
            Tok::CTool,
        ],
    );
    saw_bridge |= h3.live.think_budget_hits.load(Ordering::Relaxed) == 1 && h3.bridge_len == 2;
    traces.push(t3);

    // 4. Every natural closer at `used == eff_budget` (`End`, `EndSampling`, `RoleStop` + post-stop freeze, `CText`, `CTool`, `MsgModel`)
    for closer in [Tok::End, Tok::EndSampling, Tok::RoleStop, Tok::CText, Tok::CTool, Tok::MsgModel] {
        let mut h = Harness::new(1, 8, 2, 0, DOMAIN_MAX_GEN);
        let mut st = vec![h.format_state("Init", None)];
        for t in [Tok::MsgModel, Tok::CThink, Tok::ThinkBody, closer] {
            h.drive_verify_or_decode(&[t], &mut st);
        }
        if closer == Tok::RoleStop && h.done_reason == "stop" {
            h.post_role_stop_observe(Tok::CText);
            st.push(h.format_state("PostRoleStopObserve", Some(Tok::CText)));
            saw_role_stop_freeze = h.think.role_stopped && h.think.mode == 0 && h.think.answer_tokens == 0;
        } else if closer == Tok::CTool {
            h.drive_verify_or_decode(&[Tok::JsonBody], &mut st);
            h.drive_verify_or_decode(&[Tok::End], &mut st);
        } else if closer == Tok::CText {
            h.drive_verify_or_decode(&[Tok::TextBody], &mut st);
            h.drive_verify_or_decode(&[Tok::EndSampling], &mut st);
        } else if closer == Tok::MsgModel {
            h.drive_verify_or_decode(&[Tok::CText], &mut st);
            h.drive_verify_or_decode(&[Tok::TextBody], &mut st);
        } else if closer == Tok::End {
            h.drive_verify_or_decode(&[Tok::MsgModel], &mut st);
            h.drive_verify_or_decode(&[Tok::CText], &mut st);
            h.drive_verify_or_decode(&[Tok::TextBody], &mut st);
        }
        saw_natural_closers &= h.live.think_budget_hits.load(Ordering::Relaxed) == 0 && !h.think.in_think;
        traces.push(st);
    }

    // 5. Room-clamped budget where turn skips thinking and executes a tool call + text (`cap_tool_call` & `cap_answer_tokens` stay 0)
    let (h5, t5) = record_walk(
        4,
        7,
        2,
        0,
        &[Tok::MsgModel, Tok::HeaderTok, Tok::CTool, Tok::JsonBody, Tok::End, Tok::EndSampling],
    );
    saw_clamp_skipped |= h5.think.clamped
        && !h5.think.entered_think
        && h5.live.think_cap_room_clamped.load(Ordering::Relaxed) == 0
        && !h5.think.cap_tool_call
        && h5.think.cap_answer_tokens == 0;
    traces.push(t5);

    // 6. Exact clamp boundary `FirstMsgLimit == req_budget` (`req_budget=2, max_gen=8, answer_room=2` -> `clamped == false`)
    let (h6, t6) = record_walk(
        2,
        8,
        2,
        0,
        &[
            Tok::MsgModel,
            Tok::CThink,
            Tok::ThinkBody,
            Tok::End,
            Tok::MsgModel,
            Tok::CText,
            Tok::TextBody,
            Tok::EndSampling,
        ],
    );
    let saw_clamp_boundary = !h6.think.clamped && h6.live.think_cap_room_clamped.load(Ordering::Relaxed) == 0;
    traces.push(t6);

    // 7. `min(answer_room, max_gen / 2)` separation (`answer_room = 16` at `max_gen = 8, 9, 10`)
    for mg in [8usize, 9, 10] {
        let (_, tm) = record_walk(
            4,
            mg,
            16,
            0,
            &[
                Tok::MsgModel,
                Tok::CThink,
                Tok::ThinkBody,
                Tok::ThinkBody,
                Tok::EndSampling,
                Tok::CText,
                Tok::TextBody,
                Tok::TextBody,
                Tok::TextBody,
                Tok::TextBody,
            ],
        );
        traces.push(tm);
    }

    // 8. Multi-message thinking re-entry after natural `<|end_message|>` AND opening thinking after text (`#241`)
    let (h8a, t8a) = record_walk(
        3,
        12,
        2,
        0,
        &[
            Tok::MsgModel,
            Tok::CThink,
            Tok::ThinkBody,
            Tok::End,
            Tok::MsgModel,
            Tok::CThink,
            Tok::ThinkBody,
            Tok::ThinkBody,
            Tok::ThinkBody, // cap hit at shared budget=3
            Tok::EndSampling,
            Tok::CText,
            Tok::TextBody,
        ],
    );
    let (h8b, t8b) = record_walk(
        5,
        10,
        2,
        0,
        &[
            Tok::MsgModel,
            Tok::CText,
            Tok::End,
            Tok::MsgModel,
            Tok::CThink,    // opens at seen=4 (CloseFrom=6)
            Tok::ThinkBody, // seen=5, used=1
            Tok::ThinkBody, // seen=6 == CloseFrom -> forced close!
            Tok::EndSampling,
            Tok::CText,
            Tok::TextBody,
        ],
    );
    saw_reentry |= h8a.think.used == 3
        && h8a.live.think_budget_hits.load(Ordering::Relaxed) == 1
        && h8b.think.used == 1
        && h8b.live.think_budget_hits.load(Ordering::Relaxed) == 1
        && h8b.post_close_tokens == 2;
    traces.push(t8a);
    traces.push(t8b);

    // 9. Nested `<|content_thinking|>` inside `in_think` counts against `used` (`#241` cold-review fix #1)
    let (h9, t9) = record_walk(
        2,
        10,
        2,
        0,
        &[
            Tok::MsgModel,
            Tok::CThink,
            Tok::CThink,    // nested CThink -> used = 1, think_span_emitted = 1
            Tok::ThinkBody, // used = 2, think_span_emitted = 2
            Tok::ThinkBody, // cap hit at used == 2!
            Tok::EndSampling,
            Tok::CText,
            Tok::TextBody,
        ],
    );
    saw_nested_cthink |= h9.think.used == 2 && h9.think_span_emitted == 2 && h9.think.hit_at == Some(2);
    traces.push(t9);

    // 10. Multi-token speculative verify (`draft_k = 2` & `draft_k = 4`, Hole A + Hole B + `entered_json` break)
    {
        // 10a: Allowed `draft_k = 2` verify step `[MsgModel, CThink, ThinkBody]`, natural close, then verify stopping on `CTool` (`entered_json`)
        let mut h = Harness::new(4, 14, 2, 0, DOMAIN_MAX_GEN);
        let mut st = vec![h.format_state("Init", None)];
        h.drive_verify_or_decode(&[Tok::MsgModel, Tok::CThink, Tok::ThinkBody], &mut st);
        h.drive_verify_or_decode(&[Tok::End], &mut st);
        // Batch `[MsgModel, HeaderTok, CTool, ThinkBody]` (`draft_k = 3`): verify loop MUST break right after `CTool` (`entered_json`)!
        h.drive_verify_or_decode(&[Tok::MsgModel, Tok::HeaderTok, Tok::CTool, Tok::ThinkBody], &mut st);
        h.drive_verify_or_decode(&[Tok::JsonBody], &mut st);
        h.drive_verify_or_decode(&[Tok::End], &mut st);
        saw_verify |= h.grammar.allows_token(h.sp.msg_model, &h.vocab, h.sp.end) && h.gen == 9;
        traces.push(st);

        // 10b (Hole A): `used = 3, budget = 4, in_think = false` -> 5-token (`draft_k = 4`) proposal `[CThink, ThinkBody, End, MsgModel, CThink]`
        let mut h_a = Harness::new(4, 14, 2, 0, DOMAIN_MAX_GEN);
        let mut st_a = vec![h_a.format_state("Init", None)];
        for t in [Tok::MsgModel, Tok::CThink, Tok::ThinkBody, Tok::ThinkBody, Tok::ThinkBody, Tok::End, Tok::MsgModel] {
            h_a.drive_verify_or_decode(&[t], &mut st_a);
        }
        h_a.drive_verify_or_decode(
            &[Tok::CThink, Tok::ThinkBody, Tok::End, Tok::MsgModel, Tok::CThink],
            &mut st_a,
        );
        traces.push(st_a);

        // 10c (Hole B): `in_think = true, seen = CloseFrom - 1` (`max_gen = 10, answer_room = 2` -> `CloseFrom = 6`, `seen = 5`)
        let mut h_b = Harness::new(5, 10, 2, 0, DOMAIN_MAX_GEN);
        let mut st_b = vec![h_b.format_state("Init", None)];
        for t in [Tok::MsgModel, Tok::CThink, Tok::ThinkBody, Tok::ThinkBody, Tok::ThinkBody] {
            h_b.drive_verify_or_decode(&[t], &mut st_b);
        }
        // Now at `seen = 5 == CloseFrom - 1, in_think = true`: propose `[ThinkBody, ThinkBody]` (`draft_k = 1`)
        h_b.drive_verify_or_decode(&[Tok::ThinkBody, Tok::ThinkBody], &mut st_b);
        traces.push(st_b);
    }

    // 11. Tiny `max_gen <= 5` (`mg in [1, 4, 5, 6]`, `req_budget = 3, answer_room = 2, bridge_len = 0`)
    for mg in [1usize, 4, 5, 6] {
        let (hm, tm) = record_walk(
            3,
            mg,
            2,
            0,
            &[
                Tok::MsgModel,
                Tok::CThink,
                Tok::ThinkBody,
                Tok::ThinkBody,
                Tok::ThinkBody,
                Tok::ThinkBody,
            ],
        );
        if mg == 5 && !hm.think.entered_think {
            saw_tiny_ban = true;
        }
        traces.push(tm);
    }

    // 12. Unlimited budget (`req_budget = 0, max_gen = 8`)
    let (_, t12) = record_walk(
        0,
        8,
        2,
        0,
        &[
            Tok::MsgModel,
            Tok::CThink,
            Tok::ThinkBody,
            Tok::ThinkBody,
            Tok::End,
            Tok::MsgModel,
            Tok::CText,
            Tok::TextBody,
        ],
    );
    traces.push(t12);

    println!("-------------------------- MODULE ThinkCapTraceData --------------------------");
    println!("EXTENDS Integers");
    println!("Traces == <<");
    for (i, tr) in traces.iter().enumerate() {
        let sep = if i + 1 < traces.len() { "," } else { "" };
        println!("  <<");
        for (j, st) in tr.iter().enumerate() {
            let ssep = if j + 1 < tr.len() { "," } else { "" };
            println!("    {st}{ssep}");
        }
        println!("  >>{sep}");
    }
    println!(">>");
    println!("=============================================================================");

    eprintln!(
        "thinkcap walks: {} traces (hit={}, closers={}, bridge={}, clamp_in={}, clamp_skip={}, reentry={}, nested_cthink={}, verify={}, role_stop={}, tiny_ban={})",
        traces.len(),
        saw_hit,
        saw_natural_closers,
        saw_bridge,
        saw_clamp_entered,
        saw_clamp_skipped,
        saw_reentry,
        saw_nested_cthink,
        saw_verify,
        saw_role_stop_freeze,
        saw_tiny_ban,
    );
    if !(saw_hit
        && saw_natural_closers
        && saw_bridge
        && saw_clamp_entered
        && saw_clamp_skipped
        && saw_clamp_boundary
        && saw_reentry
        && saw_nested_cthink
        && saw_verify
        && saw_role_stop_freeze
        && saw_tiny_ban)
    {
        eprintln!("COVERAGE GAP in thinkcap walks");
    }
}
