//! Decode model replies and build Anthropic response blocks.

use super::{Specials, Tokenizer};
use serde_json::{json, Value};

/// `Tool`'s flag: its arguments did not parse and went out as `{"_unparsed": ...}`. `Truncated`: the reply ended
/// inside a tool body, which never becomes a call; it carries the call's header and the body's raw text.
enum ReplyPart { Text(String), Thinking(String), Tool(String, Value, bool), Truncated(String, String) }

/// The call's name and arguments, and whether the arguments fell back to `{"_unparsed": <text>}`: a body that is
/// not JSON, or has a number serde_json would not read exactly (`json_grammar::read_call_body`).
fn parse_tool_call(header: &[u8], body: &[u8]) -> (String, Value, bool) {
    let s = String::from_utf8_lossy(body);
    let v = crate::json_grammar::read_call_body(&s);
    // The header is read as the grammar reads it (trimmed), so a call whose body omits `"name"` goes out under
    // the tool the grammar matched, not ` Read`.
    let name = v["name"]
        .as_str()
        .map(str::to_owned)
        .unwrap_or_else(|| crate::json_grammar::header_tool_name(header).into_owned());
    let parsed = v["args"].is_object();
    let args = if parsed { v["args"].clone() } else { json!({"_unparsed": s}) };
    (name, args, !parsed)
}

/// Visit complete blocks in generation order. Final text is retained on length stops;
/// a truncated tool body must never become a call.
fn visit_reply(tk: &Tokenizer, sp: &Specials, toks: &[u32], mut emit: impl FnMut(ReplyPart)) {
    #[derive(PartialEq)] enum M { Header, Think, Text, Tool, None }
    let (mut mode, mut cur, mut header, mut text_acc) = (M::None, Vec::<u8>::new(), Vec::<u8>::new(), String::new());
    let flush_open = |mode: &M, cur: &mut Vec<u8>, text_acc: &mut String, emit: &mut dyn FnMut(ReplyPart)| {
        match mode {
            M::Think => {
                text_acc.push_str(&take_stream_text(cur, true));
                emit(ReplyPart::Thinking(std::mem::take(text_acc)));
            }
            M::Text => {
                text_acc.push_str(&take_stream_text(cur, true));
                emit(ReplyPart::Text(std::mem::take(text_acc)));
            }
            _ => {
                cur.clear();
                text_acc.clear();
            }
        }
    };
    for &t in toks {
        if sp.is_role_stop(t) {
            flush_open(&mode, &mut cur, &mut text_acc, &mut emit);
            mode = M::None;
            break;
        }
        let ends = t == sp.end || t == sp.end_sampling || t == tk.eos;
        if t == sp.msg_model || t == sp.c_think || t == sp.c_text || t == sp.c_tool || ends {
            if t == sp.c_text && mode == M::Text {
                text_acc.push_str(&take_stream_text(&mut cur, true));
                continue;
            }
            match mode {
                M::Text | M::Think => flush_open(&mode, &mut cur, &mut text_acc, &mut emit),
                M::Tool if ends => {
                    let (name, args, unparsed) = parse_tool_call(&header, &cur);
                    emit(ReplyPart::Tool(name, args, unparsed));
                    cur.clear();
                }
                _ => cur.clear(),
            }
            mode = if t == sp.msg_model { header.clear(); M::Header }
                else if t == sp.c_think { M::Think } else if t == sp.c_text { M::Text }
                else if t == sp.c_tool { M::Tool } else { M::None };
        } else {
            match mode { M::Header => header.extend(tk.decode_bytes(t)), M::None => {}, _ => cur.extend(tk.decode_bytes(t)) }
        }
    }
    if mode == M::Tool {
        emit(ReplyPart::Truncated(String::from_utf8_lossy(&header).into_owned(), String::from_utf8_lossy(&cur).into_owned()));
    }
    flush_open(&mode, &mut cur, &mut text_acc, &mut emit);
}

/// Tool calls in a finished reply: how many went out as `{"_unparsed": ...}`, and whether it ended inside a tool
/// body (dropped, never a call). The same reading `parse`, `anthropic_content` and `BlockStream` make.
pub(super) fn tool_call_tally(tk: &Tokenizer, sp: &Specials, toks: &[u32]) -> (u64, bool) {
    let (mut unparsed, mut truncated) = (0, false);
    visit_reply(tk, sp, toks, |part| match part {
        ReplyPart::Tool(_, _, true) => unparsed += 1,
        ReplyPart::Truncated(..) => truncated = true,
        _ => {}
    });
    (unparsed, truncated)
}

/// Chat represents text, reasoning and tool calls in separate fields.
pub(super) struct Parsed { pub(super) text: String, pub(super) thinking: String, pub(super) calls: Vec<(String, Value)> }
pub(super) fn parse(tk: &Tokenizer, sp: &Specials, toks: &[u32]) -> Parsed {
    let mut p = Parsed { text: String::new(), thinking: String::new(), calls: Vec::new() };
    visit_reply(tk, sp, toks, |part| match part {
        ReplyPart::Text(s) => p.text.push_str(&s),
        ReplyPart::Thinking(s) => p.thinking.push_str(&s),
        ReplyPart::Tool(name, args, _) => p.calls.push((name, args)),
        ReplyPart::Truncated(..) => {}
    });
    p
}

/// `output.server_inserted[].cause` for the forced thinking close (`think_cap`).
pub(super) const SERVER_INSERTED_THINK_CLOSE: &str = "think_budget_close";

/// The reply as a schema v2 record output: the same reading `parse` makes, with a call whose arguments did not
/// parse kept as its raw body (not `{"_unparsed": ...}`), a length-cut tool body kept apart, and the token ids.
/// `inserted` is `(start, len, cause)` of tokens the server put in the reply (the forced thinking close), kept
/// only as far as `toks` reaches. Runs on the request thread after the reply went out, only when `--record-dir` is on.
pub(super) fn record_output(
    tk: &Tokenizer,
    sp: &Specials,
    toks: &[u32],
    finish_reason: Option<&str>,
    inserted: Option<(usize, usize, &str)>,
) -> crate::record::RecordedOutput {
    use crate::record::RecordedToolCall;
    let mut out = crate::record::RecordedOutput {
        finish_reason: finish_reason.map(str::to_owned),
        token_ids: toks.to_vec(),
        server_inserted: inserted
            .and_then(|(start, len, cause)| {
                let len = len.min(toks.len().saturating_sub(start));
                (len > 0).then(|| crate::record::InsertedSpan { start, len, cause: cause.to_owned() })
            })
            .into_iter()
            .collect::<Vec<_>>()
            .into(),
        ..Default::default()
    };
    visit_reply(tk, sp, toks, |part| match part {
        ReplyPart::Text(s) => out.content.push_str(&s),
        ReplyPart::Thinking(s) => out.reasoning.push_str(&s),
        ReplyPart::Tool(name, mut args, unparsed) => out.tool_calls.push(if unparsed {
            let raw = match args.get_mut("_unparsed").map(Value::take) {
                Some(Value::String(raw)) => raw,
                _ => String::new(),
            };
            RecordedToolCall { name, arguments: None, arguments_raw: Some(raw) }
        } else {
            RecordedToolCall { name, arguments: Some(args), arguments_raw: None }
        }),
        ReplyPart::Truncated(name, raw) => {
            out.truncated_tool_call = Some(RecordedToolCall { name, arguments: None, arguments_raw: Some(raw) })
        }
    });
    out
}

/// The reply's stop reason: a tool call outranks the length stop, as the chat path's finish reason does.
pub(super) fn anthropic_stop_reason(has_calls: bool, reason: &str) -> &'static str {
    if has_calls { "tool_use" } else if reason == "length" { "max_tokens" } else { "end_turn" }
}

pub(super) fn tool_use_id(nonce: &str, seq: u64, i: usize) -> String { format!("toolu_{nonce}_{seq}_{i}") }

/// The `signature` a thinking block carries. Anthropic's is an opaque token its API checks when the block comes
/// back; inky checks nothing (thinking blocks in a sent history are dropped before rendering), so this only keeps
/// the block's shape for a client that expects the field.
pub(super) const THINKING_SIGNATURE: &str = "inky";

/// Messages represents each thinking, text or tool block in generation order. A thinking part with no text
/// is no block.
pub(super) fn anthropic_content(tk: &Tokenizer, sp: &Specials, toks: &[u32], nonce: &str, seq: u64) -> Vec<Value> {
    let mut content = Vec::new();
    let mut calls = 0;
    visit_reply(tk, sp, toks, |part| match part {
        ReplyPart::Text(text) => content.push(json!({"type": "text", "text": text})),
        ReplyPart::Tool(name, args, _) => {
            content.push(json!({"type": "tool_use", "id": tool_use_id(nonce, seq, calls), "name": name, "input": args}));
            calls += 1;
        }
        ReplyPart::Thinking(text) => {
            if !text.is_empty() {
                content.push(json!({"type": "thinking", "thinking": text, "signature": THINKING_SIGNATURE}));
            }
        }
        ReplyPart::Truncated(..) => {}
    });
    content
}

/// Usage in Anthropic's split: `input_tokens` is the part of the prompt no lane reused,
/// `cache_read_input_tokens` the part it did, so the two sum to the prompt.
pub(super) fn anthropic_usage(prompt: usize, cached: usize, gen: usize) -> Value {
    json!({"input_tokens": prompt.saturating_sub(cached), "output_tokens": gen,
           "cache_creation_input_tokens": 0, "cache_read_input_tokens": cached})
}

/// The final streaming usage, carried by `message_delta`: the same split as a
/// non-streaming reply. `message_start` is sent before the lane's reuse is known and
/// provisionally reports the whole prompt as `input_tokens`; the delta's split
/// supersedes it, so the client's final accounting sums to the prompt, not to the
/// prompt plus its cached part a second time.
pub(super) fn streaming_delta_usage(prompt: usize, cached: usize, gen: usize) -> Value { anthropic_usage(prompt, cached, gen) }

pub(super) fn sse_text(event: &str, data: &Value) -> String { format!("event: {event}\ndata: {data}\n\n") }

pub(super) fn take_stream_text(pend: &mut Vec<u8>, end: bool) -> String {
    let mut text = String::new();
    crate::stream_text::stream_text(pend, end, |s| text.push_str(s));
    text
}

/// A streamed reply as content blocks, fed one generated token at a time. Thinking and text stream
/// as they decode; a tool call is buffered to its end and sent whole, since its JSON wraps the
/// arguments the block must stream on their own.
///
/// Thinking streams as a `thinking` block, so the client sees a thinking turn making progress as
/// content events and not only as pings. The block opens at the first thinking text, so a
/// thinking part with no text is no block, here as in `anthropic_content`.
pub(super) struct BlockStream { nonce: String, seq: u64, next: usize, pub(super) calls: usize, text_index: usize, open_text: bool,
                     think_index: usize, open_think: bool,
                     mode: u8, pend: Vec<u8>, header: Vec<u8>, tool: Vec<u8>, in_header: bool, stopped: bool }
impl BlockStream {
    pub(super) fn new(nonce: &str, seq: u64) -> BlockStream {
        BlockStream { nonce: nonce.to_string(), seq, next: 0, calls: 0, text_index: 0, open_text: false, think_index: 0, open_think: false,
                      mode: 0, pend: vec![], header: vec![], tool: vec![], in_header: false, stopped: false }
    }
    /// Thinking text decoded so far, as a delta; opens the thinking block at the first of it.
    fn think_delta(&mut self, out: &mut Vec<String>, end: bool) {
        let text = take_stream_text(&mut self.pend, end);
        if text.is_empty() { return; }
        if !self.open_think {
            self.think_index = self.next; self.next += 1; self.open_think = true;
            out.push(sse_text("content_block_start", &json!({"type": "content_block_start", "index": self.think_index,
                "content_block": {"type": "thinking", "thinking": "", "signature": ""}})));
        }
        out.push(sse_text("content_block_delta", &json!({"type": "content_block_delta", "index": self.think_index,
            "delta": {"type": "thinking_delta", "thinking": text}})));
    }
    /// Ends the thinking part the reply is in, if it is in one: its last text, its signature, its stop.
    fn close_think(&mut self, out: &mut Vec<String>) {
        if self.mode != 1 { return; }
        self.think_delta(out, true);
        if self.open_think {
            out.push(sse_text("content_block_delta", &json!({"type": "content_block_delta", "index": self.think_index,
                "delta": {"type": "signature_delta", "signature": THINKING_SIGNATURE}})));
            out.push(sse_text("content_block_stop", &json!({"type": "content_block_stop", "index": self.think_index})));
            self.open_think = false;
        }
        self.pend.clear();
    }
    /// Ends whichever of the thinking or the text block is open. Thinking first: `close_text` clears the bytes
    /// both decode from.
    fn close_open(&mut self, out: &mut Vec<String>) {
        self.close_think(out);
        self.close_text(out);
    }
    fn flush_text(&mut self, out: &mut Vec<String>) {
        if !self.open_text { self.pend.clear(); return; }
        let text = take_stream_text(&mut self.pend, false);
        if !text.is_empty() {
            out.push(sse_text("content_block_delta", &json!({"type": "content_block_delta", "index": self.text_index,
                "delta": {"type": "text_delta", "text": text}})));
        }
    }
    fn close_text(&mut self, out: &mut Vec<String>) {
        if self.open_text {
            let text = take_stream_text(&mut self.pend, true);
            if !text.is_empty() {
                out.push(sse_text("content_block_delta", &json!({"type": "content_block_delta", "index": self.text_index,
                    "delta": {"type": "text_delta", "text": text}})));
            }
            out.push(sse_text("content_block_stop", &json!({"type": "content_block_stop", "index": self.text_index})));
            self.open_text = false;
        }
        self.pend.clear();
    }
    fn emit_tool(&mut self, out: &mut Vec<String>) {
        let (name, args, _) = parse_tool_call(&self.header, &self.tool);
        let index = self.next; self.next += 1;
        let id = tool_use_id(&self.nonce, self.seq, self.calls); self.calls += 1;
        out.push(sse_text("content_block_start", &json!({"type": "content_block_start", "index": index,
            "content_block": {"type": "tool_use", "id": id, "name": name, "input": {}}})));
        out.push(sse_text("content_block_delta", &json!({"type": "content_block_delta", "index": index,
            "delta": {"type": "input_json_delta", "partial_json": args.to_string()}})));
        out.push(sse_text("content_block_stop", &json!({"type": "content_block_stop", "index": index})));
        self.tool.clear();
    }
    pub(super) fn on_token(&mut self, tk: &Tokenizer, sp: &Specials, t: u32) -> Vec<String> {
        if self.stopped { return Vec::new(); }
        let mut out = Vec::new();
        if sp.is_role_stop(t) {
            if self.mode == 3 { self.tool.clear(); }
            self.close_open(&mut out);
            self.mode = 0;
            self.in_header = false;
            self.stopped = true;
            return out;
        }
        if t == sp.msg_model { self.close_open(&mut out); self.mode = 0; self.in_header = true; self.header.clear(); return out; }
        if t == sp.c_think { self.close_open(&mut out); self.mode = 1; self.in_header = false; return out; }
        if t == sp.c_text {
            self.close_think(&mut out);
            if self.open_text {
                let text = take_stream_text(&mut self.pend, true);
                if !text.is_empty() {
                    out.push(sse_text("content_block_delta", &json!({"type": "content_block_delta", "index": self.text_index,
                        "delta": {"type": "text_delta", "text": text}})));
                }
            } else {
                self.text_index = self.next; self.next += 1; self.open_text = true;
                out.push(sse_text("content_block_start", &json!({"type": "content_block_start", "index": self.text_index,
                    "content_block": {"type": "text", "text": ""}})));
            }
            self.mode = 2; self.in_header = false; return out;
        }
        if t == sp.c_tool { self.close_open(&mut out); self.mode = 3; self.in_header = false; self.tool.clear(); return out; }
        if t == sp.end || t == sp.end_sampling || t == tk.eos {
            if self.mode == 3 { self.emit_tool(&mut out); }
            self.close_open(&mut out);
            self.mode = 0; self.in_header = false; return out;
        }
        let b = tk.decode_bytes(t);
        match self.mode {
            1 => { self.pend.extend(&b); self.think_delta(&mut out, false); }
            2 => { self.pend.extend(&b); self.flush_text(&mut out); }
            3 => self.tool.extend(&b),
            _ if self.in_header => self.header.extend(&b),
            _ => {}
        }
        out
    }
    /// whatever block is still open when the reply ends. A tool call still open here was
    /// cut short (a length stop sends no end token): it is dropped, never emitted as a
    /// tool_use, exactly as `parse` drops a trailing call with no end. `calls` therefore
    /// counts completed calls only, and the stop reason derives from it alone.
    pub(super) fn close_all(&mut self) -> Vec<String> {
        let mut out = Vec::new();
        if self.mode == 3 { self.tool.clear(); self.mode = 0; }
        self.close_open(&mut out);
        self.mode = 0;
        out
    }
}

// ------------------------------------------------------------------------------------------------- scheduler

#[cfg(test)]
mod tests {
    use super::*;

    /// The grammar matches tool `Read` for the header ` Read`; a body without `"name"` must go out as `Read`.
    #[test]
    fn a_padded_header_without_a_body_name_goes_out_under_the_trimmed_name() {
        let tk = Tokenizer::for_byte_test();
        let sp = Specials::try_from_tokenizer(&tk).unwrap();
        let mut toks = vec![sp.msg_model];
        toks.extend(tk.encode(" Read", false));
        toks.push(sp.c_tool);
        toks.extend(tk.encode(r#"{"args":{"path":"a"}}"#, false));
        toks.push(sp.end);

        let parsed = parse(&tk, &sp, &toks);
        assert_eq!(parsed.calls.len(), 1);
        assert_eq!(parsed.calls[0].0, "Read");
        assert_eq!(parsed.calls[0].1, json!({"path": "a"}));
        let content = anthropic_content(&tk, &sp, &toks, "test", 1);
        assert!(content.iter().any(|c| c["type"] == "tool_use" && c["name"] == "Read"), "{content:?}");

        let mut bs = BlockStream::new("test", 1);
        let mut names = Vec::new();
        for &t in &toks {
            for raw in bs.on_token(&tk, &sp, t) {
                let data = raw.split("\ndata: ").nth(1).unwrap().trim_end();
                let ev: Value = serde_json::from_str(data).unwrap();
                if ev["content_block"]["type"] == "tool_use" {
                    names.push(ev["content_block"]["name"].clone());
                }
            }
        }
        assert_eq!(names, vec![json!("Read")]);
    }

    #[test]
    fn consecutive_content_text_flushes_incomplete_utf8_matching_block_stream() {
        let tk = Tokenizer::for_byte_test();
        let sp = Specials::try_from_tokenizer(&tk).unwrap();
        let byte_tok = |b: u8| tk.eos + 1 + u32::from(b);

        // Split 3-byte UTF-8 Euro sign (E2 82 AC) across consecutive <|content_text|> markers.
        let toks = [sp.c_text, byte_tok(0xE2), sp.c_text, byte_tok(0x82), byte_tok(0xAC), sp.end];

        let parsed = parse(&tk, &sp, &toks);
        let content = anthropic_content(&tk, &sp, &toks, "test", 1);

        let mut bs = BlockStream::new("test", 1);
        let mut events: Vec<Value> = Vec::new();
        for &t in &toks {
            for raw in bs.on_token(&tk, &sp, t) {
                let data = raw.split("\ndata: ").nth(1).unwrap().trim_end();
                events.push(serde_json::from_str(data).unwrap());
            }
        }
        for raw in bs.close_all() {
            let data = raw.split("\ndata: ").nth(1).unwrap().trim_end();
            events.push(serde_json::from_str(data).unwrap());
        }
        let bs_starts = events.iter().filter(|e| e["type"] == "content_block_start").count();
        let bs_text: String = events
            .iter()
            .filter(|e| e["delta"]["type"] == "text_delta")
            .map(|e| e["delta"]["text"].as_str().unwrap())
            .collect();

        assert_eq!(bs_starts, 1);
        assert_eq!(bs_text, "\u{FFFD}\u{FFFD}\u{FFFD}");
        assert_eq!(parsed.text, bs_text);
        assert_eq!(content, vec![json!({"type": "text", "text": "\u{FFFD}\u{FFFD}\u{FFFD}"})]);

        // Normal ASCII split across consecutive <|content_text|> stays in one text block.
        let ascii_toks = [sp.c_text, byte_tok(b'H'), byte_tok(b'i'), sp.c_text, byte_tok(b'!'), sp.end];
        assert_eq!(parse(&tk, &sp, &ascii_toks).text, "Hi!");
        assert_eq!(anthropic_content(&tk, &sp, &ascii_toks, "test", 2), vec![json!({"type": "text", "text": "Hi!"})]);
    }

    #[test]
    fn record_output_keeps_reasoning_calls_parse_failures_and_a_cut_tool_body() {
        let tk = Tokenizer::for_byte_test();
        let sp = Specials::try_from_tokenizer(&tk).unwrap();
        let bytes = |s: &str| s.bytes().map(|b| tk.eos + 1 + u32::from(b)).collect::<Vec<_>>();
        let mut toks = vec![sp.c_think];
        toks.extend(bytes("Read it first."));
        toks.extend([sp.end, sp.msg_model, sp.c_tool]);
        toks.extend(bytes(r#"{"name":"read_file","args":{"path":"a.rs"}}"#));
        toks.extend([sp.end, sp.msg_model, sp.c_tool]);
        toks.extend(bytes(r#"{"name":"run","args":[1"#));
        toks.extend([sp.end, sp.msg_model, sp.c_text]);
        toks.extend(bytes("Done."));
        toks.extend([sp.end, sp.msg_model, sp.c_tool]);
        toks.extend(bytes(r#"{"name":"edit","ar"#));
        let out = record_output(&tk, &sp, &toks, Some("length"), None);
        assert_eq!(out.reasoning, "Read it first.");
        assert_eq!(out.content, "Done.");
        assert_eq!(out.token_ids, toks);
        assert_eq!(out.finish_reason.as_deref(), Some("length"));
        assert_eq!(out.tool_calls.len(), 2);
        assert_eq!(out.tool_calls[0].name, "read_file");
        assert_eq!(out.tool_calls[0].arguments, Some(json!({"path": "a.rs"})));
        assert_eq!(out.tool_calls[0].arguments_raw, None);
        assert_eq!(out.tool_calls[1].arguments, None);
        assert_eq!(out.tool_calls[1].arguments_raw.as_deref(), Some(r#"{"name":"run","args":[1"#));
        let cut = out.truncated_tool_call.expect("cut tool body");
        assert_eq!((cut.arguments, cut.arguments_raw.as_deref()), (None, Some(r#"{"name":"edit","ar"#)));
        // The record reads the reply the way the chat reply does.
        let p = parse(&tk, &sp, &toks);
        assert_eq!((p.text.as_str(), p.thinking.as_str(), p.calls.len()), ("Done.", "Read it first.", 2));
        // A turn that never finished records no finish reason.
        assert_eq!(record_output(&tk, &sp, &toks[..3], None, None).finish_reason, None);
        assert_eq!(out.server_inserted, Some(vec![]), "always written, empty when nothing was inserted");
        // A forced span is kept as far as the delivered tokens reach, and dropped past their end.
        let cut = |start, len| record_output(&tk, &sp, &toks[..4], None, Some((start, len, SERVER_INSERTED_THINK_CLOSE))).server_inserted.unwrap();
        assert_eq!(cut(2, 5).iter().map(|r| (r.start, r.len)).collect::<Vec<_>>(), [(2, 2)]);
        assert!(cut(4, 2).is_empty());
    }

    /// The record's assistant message, as a client sends it back next turn (docs/RECORD-FORMAT.md, "Rendering
    /// an output back"): `reasoning` as `reasoning_content`, `content`, each call's `arguments` as its JSON text.
    fn recorded_message(out: &crate::record::RecordedOutput) -> Value {
        let mut m = json!({"role": "assistant", "content": out.content});
        if !out.reasoning.is_empty() {
            m["reasoning_content"] = json!(out.reasoning);
        }
        if !out.tool_calls.is_empty() {
            m["tool_calls"] = out
                .tool_calls
                .iter()
                .enumerate()
                .map(|(i, c)| {
                    let args = c.arguments.as_ref().expect("a parsed call").to_string();
                    json!({"id": format!("call_{i}"), "type": "function", "function": {"name": c.name, "arguments": args}})
                })
                .collect();
        }
        m
    }

    /// Round trip: a reply as the model writes it (the chat template's own rendering of an assistant message,
    /// stop token included) is recorded, the record is rendered back through the template, and the tokens are
    /// the recorded `token_ids` exactly. Where the reading is lossy, the doc says so; this pins what is exact.
    #[test]
    fn recorded_output_renders_back_through_the_chat_template_to_its_token_ids() {
        let tk = Tokenizer::for_byte_test();
        let sp = Specials::try_from_tokenizer(&tk).unwrap();
        let user = json!({"role": "user", "content": "fix the failing test"});
        let prefix = super::super::prompt::render(&tk, &sp, &json!({"messages": [user]}), "low").unwrap();
        let assistant = |m: &Value| {
            let full = super::super::prompt::render(&tk, &sp, &json!({"messages": [user, m]}), "low").unwrap();
            assert_eq!(full[..prefix.len()], prefix[..], "the assistant turn renders after the prompt");
            full[prefix.len()..].to_vec()
        };
        let call = |name: &str, args: Value| json!({"id": "c", "type": "function", "function": {"name": name, "arguments": args.to_string()}});
        let cases = [
            json!({"role": "assistant", "content": "Done."}),
            json!({"role": "assistant", "content": "It passes now.", "reasoning_content": "The assert is off by one.\n\"x\" \u{e9}\u{1F600}"}),
            json!({"role": "assistant", "content": null, "reasoning_content": "Read it first.", "tool_calls": [call("read_file", json!({"path": "src/lib.rs"}))]}),
            json!({"role": "assistant", "content": "Two calls.", "reasoning_content": "Plan.",
                   "tool_calls": [call("read_file", json!({"path": "a.rs", "range": [1, 40]})), call("run_test", json!({"name": "t", "opts": {"q": true}}))]}),
        ];
        for m in &cases {
            let generated = assistant(m);
            assert_eq!(generated.last(), Some(&sp.end_sampling), "the reply ends on its stop token");
            let out = record_output(&tk, &sp, &generated, Some("stop"), None);
            assert_eq!(out.token_ids, generated);
            assert_eq!(assistant(&recorded_message(&out)), out.token_ids, "round trip of {m}");
        }
        // Not exact, by construction: tool arguments are re-serialized with sorted keys, so a model that wrote
        // them in another order renders back differently. `token_ids` stays the exact sequence to train on.
        let mut generated = assistant(&json!({"role": "assistant", "content": null, "tool_calls": [call("f", json!({}))]}));
        let body_at = generated.iter().position(|&t| t == sp.c_tool).unwrap() + 1;
        let end_at = generated.iter().rposition(|&t| t == sp.end).unwrap();
        generated.splice(body_at..end_at, tk.encode(r#"{"name":"f","args":{"b":1,"a":2}}"#, false));
        let out = record_output(&tk, &sp, &generated, Some("stop"), None);
        assert_eq!(out.tool_calls[0].arguments, Some(json!({"a": 2, "b": 1})));
        assert_ne!(assistant(&recorded_message(&out)), out.token_ids);
    }

    #[test] fn stream_utf8_recovers_and_flushes_incomplete_sequences() {
        let mut pend = vec![0xff, b'h', b'i', 0xe2, 0x82];
        assert_eq!(take_stream_text(&mut pend, false), "�hi");
        assert_eq!(pend, vec![0xe2, 0x82]);
        pend.push(0xac);
        assert_eq!(take_stream_text(&mut pend, false), "€");
        pend.extend([0xe2, 0x82]);
        assert_eq!(take_stream_text(&mut pend, true), "�");
        assert!(pend.is_empty());
        let mut bs = BlockStream::new("test", 1);
        bs.open_text = true;
        bs.pend = vec![0xff, b'h', b'i', 0xe2];
        let mut events = Vec::new();
        bs.flush_text(&mut events);
        bs.close_text(&mut events);
        let text: String = events.iter().filter_map(|event| {
            let v: Value = serde_json::from_str(event.split("\ndata: ").nth(1)?.trim_end()).ok()?;
            v["delta"]["text"].as_str().map(str::to_owned)
        }).collect();
        assert_eq!(text, "�hi�");
    }
}
