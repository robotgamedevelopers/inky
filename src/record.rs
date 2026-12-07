//! Opt-in traffic recorder (`--record-dir`) for `inky serve`.
//!
//! Writes newline-delimited JSON (`cards-YYYYMMDD.jsonl`, mode `0600` on Unix) from a bounded
//! background channel so request/decode threads never stall on disk I/O. Auth headers
//! (`Authorization`, `Cookie`, `x-api-key`) are never recorded. The same writer, rotation and
//! permissions carry the operator metrics snapshots (`metrics-YYYYMMDD.jsonl`, `INK_METRICS_SNAPSHOT_SECS`).
//! The card row format, schema v1 and v2, is documented in `docs/RECORD-FORMAT.md`.

use serde_json::{json, Value};
use std::collections::{HashMap, VecDeque};
use std::fs::{self, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{sync_channel, SyncSender, TrySendError};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{SystemTime, UNIX_EPOCH};

/// The schema `inky serve` writes today. v2 adds the generated assistant output (`output`), the effective sampling
/// settings (`sampling`) and the adapter id (`adapter_id`) to every v1 field; v1 rows still parse (the three are
/// absent). See `docs/RECORD-FORMAT.md`.
pub const SCHEMA_VERSION: u32 = 2;

fn is_positive_segment_num(seg: &str) -> bool {
    !seg.is_empty()
        && !seg.starts_with('0')
        && seg.bytes().all(|b| b.is_ascii_digit())
        && seg.parse::<u64>().is_ok()
}

/// Which dated JSONL family a recorder writes: request records or metrics snapshots. Each family
/// rotates into numbered segments (`.jsonl.1`, `.2`, ...) and repairs only its own files, without pruning.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecordFamily {
    Cards,
    Metrics,
    /// Scheduler dispatch trace lines (`dispatch-YYYYMMDD.jsonl`, `INK_DISPATCH_TRACE`).
    Dispatch,
}

impl RecordFamily {
    fn prefix(self) -> &'static str {
        match self {
            RecordFamily::Cards => "cards-",
            RecordFamily::Metrics => "metrics-",
            RecordFamily::Dispatch => "dispatch-",
        }
    }

    fn owns(self, name: &str) -> bool {
        let Some(rest) = name.strip_prefix(self.prefix()) else { return false };
        if rest.ends_with(".jsonl") {
            return rest.len() > ".jsonl".len();
        }
        if let Some((stem, seg)) = rest.split_once(".jsonl.") {
            return !stem.is_empty() && is_positive_segment_num(seg);
        }
        false
    }

    /// Whether `line` (without its newline) is a whole row of this family.
    fn valid_line(self, line: &[u8]) -> bool {
        let Ok(v) = serde_json::from_slice::<Value>(line) else { return false };
        match self {
            RecordFamily::Cards => RecordEntry::from_json(&v).is_ok(),
            RecordFamily::Metrics | RecordFamily::Dispatch => v.is_object(),
        }
    }
}
pub const DEFAULT_MAX_FILE_BYTES: u64 = 100 * 1024 * 1024;
pub const DEFAULT_QUEUE_CAPACITY: usize = 1024;
pub const DEFAULT_MAX_QUEUE_BYTES: usize = 64 * 1024 * 1024;
const MAX_TRACKED_CARDS: usize = 16_384;
const MAX_CARD_ID_LEN: usize = 128;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeliveryStatus {
    Written,
    Failed,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct ResponseMetrics {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub ttft_ms: u64,
    pub total_ms: u64,
    pub queue_ms: u64,
    pub prefill_ms: u64,
    pub decode_ms: u64,
    pub finish_reason: String,
    pub status_code: u16,
    pub generation_finish_reason: Option<String>,
    pub delivery_status: Option<DeliveryStatus>,
    /// Where the request's saved work came from and what it saved (token counts and ms only; never prompt text).
    pub reuse: Option<Value>,
    /// Per-request scheduler fairness (`response.sched`). Absent on records written before this field.
    pub sched: Option<crate::fairness::SchedSnapshot>,
    /// Monotonic server request ordinal (`response.request_id`), echoed on the wire in `X-Inky-Request-Id` and `"inky_request_id"`.
    pub request_id: Option<u64>,
    /// Error message when a request was rejected or timed out.
    pub error_reason: Option<String>,
    /// Thinking-channel body tokens emitted during generation.
    pub thinking_tokens: Option<usize>,
    /// Answer/tool body tokens emitted during generation.
    pub answer_tokens: Option<usize>,
    /// One-based output position and period of the first confirmed token repetition.
    pub reasoning_loop_alarm_at: Option<usize>,
    pub reasoning_loop_period: Option<usize>,
    /// One-based output position at which that alarm inserted a close.
    pub reasoning_loop_close_at: Option<usize>,
    /// Whether `ThinkBudget` capped thinking on this turn.
    pub think_budget_hit: Option<bool>,
    /// Thinking token count at which `ThinkBudget` fired, when `think_budget_hit == Some(true)`.
    pub think_budget_at: Option<usize>,
    /// Thinking budget the turn ran with after answer room lowered it; present only when the turn thought
    /// under a budget.
    pub think_budget_effective: Option<usize>,
    /// Answer/tool body tokens emitted after the forced thinking close, when `think_budget_hit == Some(true)`.
    pub thinking_cap_answer_tokens: Option<usize>,
    /// Whether a tool call followed the forced thinking close, when `think_budget_hit == Some(true)`.
    pub thinking_cap_tool_call: Option<bool>,
    /// Active scheduler phase (`"queue"`, `"restore"`, `"prefill"`, `"decode"`) when a `499` turn stopped.
    pub cancel_phase: Option<String>,
    /// Prompt token positions ready (`n_past`) when the turn finished or was cancelled.
    pub prefilled_tokens: Option<usize>,
    /// Validated `X-Client-Request-Id` (`1..=128` printable ASCII bytes), omitted when absent or invalid.
    pub client_request_id: Option<String>,
    /// Whether HTTP response status + headers were written and flushed to the client socket (`Ok(())`).
    pub headers_sent: Option<bool>,
    /// Draws where the `<|endoftext|>` mask removed it from the candidate set (greedy argmax or sampled top-k),
    /// in total and split. Rows the GPU samples whole (`k_gumbel`, `k_dspark_reject`) are not counted.
    pub eot_masked_opportunities: Option<u64>,
    pub eot_masked_opportunities_greedy: Option<u64>,
    pub eot_masked_opportunities_sampled: Option<u64>,
    /// `<|endoftext|>` tokens sent to the client on any path; must be 0.
    pub eot_selected_or_emitted: Option<u64>,
    /// Tool calls whose arguments went out as `{"_unparsed": ...}`.
    pub tool_call_parse_fallback: Option<u64>,
    /// 1 when a length stop cut a tool body off, so it never became a call.
    pub tool_call_dropped_at_length: Option<u64>,
}

/// The `ResponseMetrics` counters written as optional `u64` fields, by JSON key.
macro_rules! response_counters {
    ($m:ident) => {
        $m!(eot_masked_opportunities);
        $m!(eot_masked_opportunities_greedy);
        $m!(eot_masked_opportunities_sampled);
        $m!(eot_selected_or_emitted);
        $m!(tool_call_parse_fallback);
        $m!(tool_call_dropped_at_length);
    };
}

impl ResponseMetrics {
    pub fn to_json(&self) -> Value {
        let mut response = json!({
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "ttft_ms": self.ttft_ms,
            "total_ms": self.total_ms,
            "queue_ms": self.queue_ms,
            "prefill_ms": self.prefill_ms,
            "decode_ms": self.decode_ms,
            "finish_reason": self.finish_reason,
            "status_code": self.status_code,
        });
        if let Some(reason) = &self.generation_finish_reason {
            response["generation_finish_reason"] = json!(reason);
        }
        if let Some(delivery) = self.delivery_status {
            response["delivery_status"] = json!(match delivery {
                DeliveryStatus::Written => "written",
                DeliveryStatus::Failed => "failed",
            });
        }
        if let Some(reuse) = &self.reuse {
            response["reuse"] = reuse.clone();
        }
        if let Some(sched) = &self.sched {
            response["sched"] = sched.to_json();
        }
        if let Some(request_id) = self.request_id {
            response["request_id"] = json!(request_id);
        }
        if let Some(error_reason) = &self.error_reason {
            response["error_reason"] = json!(error_reason);
        }
        if let Some(thinking_tokens) = self.thinking_tokens {
            response["thinking_tokens"] = json!(thinking_tokens);
        }
        if let Some(answer_tokens) = self.answer_tokens {
            response["answer_tokens"] = json!(answer_tokens);
        }
        if let Some(at) = self.reasoning_loop_alarm_at {
            response["reasoning_loop_alarm_at"] = json!(at);
            response["reasoning_loop_period"] = json!(self.reasoning_loop_period);
            if let Some(close_at) = self.reasoning_loop_close_at {
                response["reasoning_loop_close_at"] = json!(close_at);
            }
        }
        if let Some(think_budget_hit) = self.think_budget_hit {
            response["think_budget_hit"] = json!(think_budget_hit);
        }
        if let Some(think_budget_at) = self.think_budget_at {
            response["think_budget_at"] = json!(think_budget_at);
        }
        if let Some(v) = self.think_budget_effective {
            response["think_budget_effective"] = json!(v);
        }
        if let Some(v) = self.thinking_cap_answer_tokens {
            response["thinking_cap_answer_tokens"] = json!(v);
        }
        if let Some(v) = self.thinking_cap_tool_call {
            response["thinking_cap_tool_call"] = json!(v);
        }
        if let Some(cancel_phase) = &self.cancel_phase {
            response["cancel_phase"] = json!(cancel_phase);
        }
        if let Some(prefilled_tokens) = self.prefilled_tokens {
            response["prefilled_tokens"] = json!(prefilled_tokens);
        }
        if let Some(client_request_id) = &self.client_request_id {
            response["client_request_id"] = json!(client_request_id);
        }
        if let Some(headers_sent) = self.headers_sent {
            response["headers_sent"] = json!(headers_sent);
        }
        macro_rules! put {
            ($f:ident) => {
                if let Some(n) = self.$f {
                    response[stringify!($f)] = json!(n);
                }
            };
        }
        response_counters!(put);
        response
    }

    pub fn from_json(v: &Value) -> Result<Self, String> {
        let obj = v.as_object().ok_or("response must be a JSON object")?;
        let parse_opt_usize = |key: &str| -> Result<Option<usize>, String> {
            obj.get(key)
                .map(|x| {
                    x.as_u64()
                        .and_then(|n| usize::try_from(n).ok())
                        .ok_or_else(|| format!("invalid response.{key}"))
                })
                .transpose()
        };
        let prompt_tokens = obj
            .get("prompt_tokens")
            .and_then(|x| x.as_u64())
            .and_then(|x| usize::try_from(x).ok())
            .ok_or("response.prompt_tokens missing or invalid")?;
        let completion_tokens = obj
            .get("completion_tokens")
            .and_then(|x| x.as_u64())
            .and_then(|x| usize::try_from(x).ok())
            .ok_or("response.completion_tokens missing or invalid")?;
        let ttft_ms = obj
            .get("ttft_ms")
            .and_then(|x| x.as_u64())
            .ok_or("response.ttft_ms missing or invalid")?;
        let total_ms = obj
            .get("total_ms")
            .and_then(|x| x.as_u64())
            .ok_or("response.total_ms missing or invalid")?;
        let queue_ms = obj.get("queue_ms").and_then(|x| x.as_u64()).unwrap_or(0);
        let prefill_ms = obj.get("prefill_ms").and_then(|x| x.as_u64()).unwrap_or(0);
        let decode_ms = obj.get("decode_ms").and_then(|x| x.as_u64()).unwrap_or(0);
        let finish_reason = obj
            .get("finish_reason")
            .and_then(|x| x.as_str())
            .ok_or("response.finish_reason missing or invalid")?
            .to_string();
        let status_code = obj
            .get("status_code")
            .and_then(|x| x.as_u64())
            .and_then(|x| u16::try_from(x).ok())
            .ok_or("response.status_code missing or invalid")?;
        let generation_finish_reason = obj.get("generation_finish_reason")
            .map(|v| v.as_str().map(str::to_owned).ok_or("invalid response.generation_finish_reason"))
            .transpose()?;
        let delivery_status = match obj.get("delivery_status") {
            None => None,
            Some(v) if v == "written" => Some(DeliveryStatus::Written),
            Some(v) if v == "failed" => Some(DeliveryStatus::Failed),
            Some(_) => return Err("invalid response.delivery_status".into()),
        };
        let request_id = obj
            .get("request_id")
            .map(|x| x.as_u64().ok_or("invalid response.request_id"))
            .transpose()?;
        let error_reason = obj
            .get("error_reason")
            .map(|x| x.as_str().map(str::to_owned).ok_or("invalid response.error_reason"))
            .transpose()?;
        let thinking_tokens = parse_opt_usize("thinking_tokens")?;
        let answer_tokens = parse_opt_usize("answer_tokens")?;
        let think_budget_hit = obj
            .get("think_budget_hit")
            .map(|x| x.as_bool().ok_or("invalid response.think_budget_hit"))
            .transpose()?;
        let think_budget_at = parse_opt_usize("think_budget_at")?;
        let think_budget_effective = parse_opt_usize("think_budget_effective")?;
        let thinking_cap_answer_tokens = parse_opt_usize("thinking_cap_answer_tokens")?;
        let thinking_cap_tool_call = obj
            .get("thinking_cap_tool_call")
            .map(|x| x.as_bool().ok_or("invalid response.thinking_cap_tool_call"))
            .transpose()?;
        let cancel_phase = obj
            .get("cancel_phase")
            .map(|x| x.as_str().map(str::to_owned).ok_or("invalid response.cancel_phase"))
            .transpose()?;
        let prefilled_tokens = parse_opt_usize("prefilled_tokens")?;
        let client_request_id = obj
            .get("client_request_id")
            .map(|x| x.as_str().map(str::to_owned).ok_or("invalid response.client_request_id"))
            .transpose()?;
        let headers_sent = obj
            .get("headers_sent")
            .map(|x| x.as_bool().ok_or("invalid response.headers_sent"))
            .transpose()?;
        let mut out = Self {
            generation_finish_reason,
            delivery_status,
            reuse: obj.get("reuse").cloned(),
            sched: obj.get("sched").map(crate::fairness::SchedSnapshot::from_json).transpose()?,
            request_id,
            error_reason,
            thinking_tokens,
            answer_tokens,
            reasoning_loop_alarm_at: parse_opt_usize("reasoning_loop_alarm_at")?,
            reasoning_loop_period: parse_opt_usize("reasoning_loop_period")?,
            reasoning_loop_close_at: parse_opt_usize("reasoning_loop_close_at")?,
            think_budget_hit,
            think_budget_at,
            think_budget_effective,
            thinking_cap_answer_tokens,
            thinking_cap_tool_call,
            cancel_phase,
            prefilled_tokens,
            client_request_id,
            headers_sent,
            prompt_tokens,
            completion_tokens,
            ttft_ms,
            total_ms,
            queue_ms,
            prefill_ms,
            decode_ms,
            finish_reason,
            status_code,
            ..Self::default()
        };
        macro_rules! get {
            ($f:ident) => {
                out.$f = obj
                    .get(stringify!($f))
                    .map(|x| x.as_u64().ok_or(concat!("invalid response.", stringify!($f))))
                    .transpose()?;
            };
        }
        response_counters!(get);
        Ok(out)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct RecordEntry {
    pub schema_version: u32,
    pub recorded_at_ms: u64,
    pub card_id: String,
    pub turn_index: u64,
    pub endpoint: String,
    pub request: Value,
    pub response: ResponseMetrics,
    /// v2: the assistant output exactly as generated. Absent on v1 rows and on turns that never generated.
    pub output: Option<RecordedOutput>,
    /// v2: the sampling settings the turn ran with. Absent on v1 rows and on requests rejected before sampling.
    pub sampling: Option<SamplingSettings>,
    /// v2: the LoRA adapter the turn ran under; `None` (written as `null`) for the base model.
    pub adapter_id: Option<String>,
}

/// One tool call in a recorded output. A call whose arguments parsed carries them as the JSON object in
/// `arguments`; one whose did not (sent to the client as `{"_unparsed": ...}`) has `arguments: None` and the
/// model's raw tool body in `arguments_raw`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RecordedToolCall {
    pub name: String,
    pub arguments: Option<Value>,
    pub arguments_raw: Option<String>,
}

impl RecordedToolCall {
    fn to_json(&self) -> Value {
        let mut v = json!({"name": self.name, "arguments": self.arguments});
        if let Some(raw) = &self.arguments_raw {
            v["arguments_raw"] = json!(raw);
        }
        v
    }

    fn from_json(v: &Value, what: &str) -> Result<Self, String> {
        let name = v["name"].as_str().ok_or_else(|| format!("{what}.name missing or invalid"))?.to_owned();
        let arguments = match v.get("arguments") {
            None | Some(Value::Null) => None,
            Some(a) if a.is_object() => Some(a.clone()),
            Some(_) => return Err(format!("{what}.arguments must be an object or null")),
        };
        let arguments_raw = v
            .get("arguments_raw")
            .map(|r| r.as_str().map(str::to_owned).ok_or_else(|| format!("invalid {what}.arguments_raw")))
            .transpose()?;
        if arguments.is_none() && arguments_raw.is_none() {
            return Err(format!("{what} needs arguments or arguments_raw"));
        }
        Ok(Self { name, arguments, arguments_raw })
    }
}

/// A run of output tokens the server put in the reply itself rather than the model sampling them: `len` token ids
/// from `token_ids[start]`, and why (`"think_budget_close"`: the forced thinking close of `think_cap`). Training
/// must mask them out of the loss; the model did not choose them.
#[derive(Clone, Debug, PartialEq)]
pub struct InsertedSpan {
    pub start: usize,
    pub len: usize,
    pub cause: String,
}

/// The assistant output of one turn, as generated: the answer text, the thinking text, the tool calls, the
/// generation's finish reason and the generated token ids (control tokens included; the prompt is not).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RecordedOutput {
    pub content: String,
    pub reasoning: String,
    pub tool_calls: Vec<RecordedToolCall>,
    /// A tool body a length stop cut off. It never became a call and was not sent as one.
    pub truncated_tool_call: Option<RecordedToolCall>,
    /// The generation's own finish reason (`response.generation_finish_reason`); `None` when it never finished.
    pub finish_reason: Option<String>,
    pub token_ids: Vec<u32>,
    /// The tokens in `token_ids` the server inserted (in order, not overlapping); empty when the model sampled all.
    /// inky always writes it (`Some`); `None` is a row that lacks the key (damaged, hand-edited or exported), which
    /// the lenient reader accepts and [`RecordEntry::training_sample`] refuses.
    pub server_inserted: Option<Vec<InsertedSpan>>,
}

impl RecordedOutput {
    pub fn to_json(&self) -> Value {
        let mut v = json!({
            "content": self.content,
            "reasoning": self.reasoning,
            "tool_calls": self.tool_calls.iter().map(RecordedToolCall::to_json).collect::<Vec<_>>(),
            "finish_reason": self.finish_reason,
            "token_ids": self.token_ids,
        });
        if let Some(spans) = &self.server_inserted {
            v["server_inserted"] =
                spans.iter().map(|r| json!({"start": r.start, "len": r.len, "cause": r.cause})).collect::<Vec<_>>().into();
        }
        if let Some(t) = &self.truncated_tool_call {
            v["truncated_tool_call"] = t.to_json();
        }
        v
    }

    pub fn from_json(v: &Value) -> Result<Self, String> {
        let obj = v.as_object().ok_or("output must be a JSON object")?;
        let text = |key: &str| -> Result<String, String> {
            obj.get(key).and_then(Value::as_str).map(str::to_owned).ok_or_else(|| format!("output.{key} missing or invalid"))
        };
        let tool_calls = obj
            .get("tool_calls")
            .and_then(Value::as_array)
            .ok_or("output.tool_calls missing or invalid")?
            .iter()
            .map(|c| RecordedToolCall::from_json(c, "output.tool_calls[]"))
            .collect::<Result<Vec<_>, _>>()?;
        let truncated_tool_call = obj
            .get("truncated_tool_call")
            .map(|c| RecordedToolCall::from_json(c, "output.truncated_tool_call"))
            .transpose()?;
        let finish_reason = match obj.get("finish_reason") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) => Some(s.clone()),
            Some(_) => return Err("invalid output.finish_reason".into()),
        };
        let token_ids = obj
            .get("token_ids")
            .and_then(Value::as_array)
            .ok_or("output.token_ids missing or invalid")?
            .iter()
            .map(|t| t.as_u64().and_then(|n| u32::try_from(n).ok()).ok_or("invalid output.token_ids[]"))
            .collect::<Result<Vec<_>, _>>()?;
        // Optional on read (a row without it is `None`); inky always writes it, and training requires it.
        let mut server_inserted = None;
        if let Some(spans) = obj.get("server_inserted") {
            let found = server_inserted.insert(Vec::new());
            let mut next = 0usize;
            for r in spans.as_array().ok_or("output.server_inserted must be an array")? {
                let n = |key: &str| {
                    r[key].as_u64().and_then(|n| usize::try_from(n).ok()).ok_or_else(|| format!("invalid output.server_inserted[].{key}"))
                };
                let (start, len) = (n("start")?, n("len")?);
                let cause = r["cause"].as_str().ok_or("invalid output.server_inserted[].cause")?.to_owned();
                if len == 0 || start < next || start.checked_add(len).is_none_or(|end| end > token_ids.len()) {
                    return Err("output.server_inserted[] out of order or outside token_ids".into());
                }
                next = start + len;
                found.push(InsertedSpan { start, len, cause });
            }
        }
        Ok(Self {
            content: text("content")?,
            reasoning: text("reasoning")?,
            tool_calls,
            truncated_tool_call,
            finish_reason,
            token_ids,
            server_inserted,
        })
    }
}

/// The sampling settings a turn ran with, after defaults and clamps: what a replay needs to draw the same way.
#[derive(Clone, Debug, PartialEq)]
pub struct SamplingSettings {
    pub temperature: f64,
    pub top_p: f64,
    /// `0` means no top-k cut.
    pub top_k: usize,
    pub seed: u64,
    /// Where the seed came from: `"request"` (the request's own `seed`), `"exact"` (`--exact`'s hash of the
    /// prompt and settings) or `"fresh"` (a per-request random seed).
    pub seed_source: String,
    /// The generation cap the turn ran with, after the context clamp.
    pub max_tokens: usize,
}

impl SamplingSettings {
    pub fn to_json(&self) -> Value {
        json!({
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "seed": self.seed,
            "seed_source": self.seed_source,
            "max_tokens": self.max_tokens,
        })
    }

    pub fn from_json(v: &Value) -> Result<Self, String> {
        let num = |key: &str| v[key].as_f64().ok_or_else(|| format!("sampling.{key} missing or invalid"));
        let uint = |key: &str| v[key].as_u64().ok_or_else(|| format!("sampling.{key} missing or invalid"));
        Ok(Self {
            temperature: num("temperature")?,
            top_p: num("top_p")?,
            top_k: usize::try_from(uint("top_k")?).map_err(|_| "invalid sampling.top_k")?,
            seed: uint("seed")?,
            seed_source: v["seed_source"].as_str().ok_or("sampling.seed_source missing or invalid")?.to_owned(),
            max_tokens: usize::try_from(uint("max_tokens")?).map_err(|_| "invalid sampling.max_tokens")?,
        })
    }
}

/// One finished v2 turn as training data: the generated ids, per id whether it is in the loss (`false` for the
/// tokens the server inserted), and the adapter that generated them. The prompt is not here: re-render `request`
/// (see docs/RECORD-FORMAT.md).
#[derive(Clone, Debug, PartialEq)]
pub struct TrainingSample<'a> {
    pub token_ids: &'a [u32],
    pub loss_mask: Vec<bool>,
    /// `adapter_id`: `None` for a base-model trajectory, else the LoRA adapter's `<dir>@<fingerprint>`. A training
    /// pipeline separates the two (an adapter's own samples are on-policy for it, not for the base).
    pub adapter_id: Option<&'a str>,
}

impl RecordEntry {
    /// The strict reader for training: a v2 row that finished (status 200, a generation finish reason) with its
    /// `output.server_inserted` present (`[]` or spans) and consistent with `response.think_budget_hit`. Anything
    /// else is refused, never guessed at: a row missing the field could otherwise train on a forced close as if the
    /// model had chosen it. Replay and the metrics readers stay lenient (`from_json`). The reference for an
    /// external training reader; inky itself does not train.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn training_sample(&self) -> Result<TrainingSample<'_>, String> {
        if self.schema_version < 2 {
            return Err(format!("schema_version {} has no generated output", self.schema_version));
        }
        let out = self.output.as_ref().ok_or("no output")?;
        let spans = out.server_inserted.as_ref().ok_or("output.server_inserted missing: the forced tokens are unknown")?;
        if self.response.status_code != 200 || out.finish_reason.is_none() {
            return Err(format!("unfinished turn (status {}, finish_reason {:?})", self.response.status_code, out.finish_reason));
        }
        let closed = spans.iter().any(|r| r.cause == "think_budget_close");
        if self.response.think_budget_hit.unwrap_or(false) != closed {
            return Err("response.think_budget_hit disagrees with output.server_inserted".into());
        }
        let mut loop_spans = spans.iter().filter(|r| r.cause == "reasoning_loop_close");
        let loop_at = loop_spans.next().map(|r| r.start.checked_add(1).ok_or("invalid loop close position")).transpose()?;
        if self.response.reasoning_loop_close_at != loop_at || loop_spans.next().is_some() {
            return Err("response.reasoning_loop_close_at disagrees with output.server_inserted".into());
        }
        let mut loss_mask = vec![true; out.token_ids.len()];
        for r in spans {
            let span = loss_mask.get_mut(r.start..r.start + r.len).ok_or("output.server_inserted outside token_ids")?;
            span.fill(false);
        }
        Ok(TrainingSample { token_ids: &out.token_ids, loss_mask, adapter_id: self.adapter_id.as_deref() })
    }
    pub fn to_json(&self) -> Value {
        let mut v = json!({
            "schema_version": self.schema_version,
            "recorded_at_ms": self.recorded_at_ms,
            "card_id": self.card_id,
            "turn_index": self.turn_index,
            "endpoint": self.endpoint,
            "request": sanitize_request_body(&self.request),
            "response": self.response.to_json(),
        });
        if self.schema_version >= 2 {
            v["adapter_id"] = json!(self.adapter_id);
            if let Some(sampling) = &self.sampling {
                v["sampling"] = sampling.to_json();
            }
            if let Some(output) = &self.output {
                v["output"] = output.to_json();
            }
        }
        v
    }

    pub fn from_json(v: &Value) -> Result<Self, String> {
        let obj = v.as_object().ok_or("record entry must be a JSON object")?;
        let schema_version = obj
            .get("schema_version")
            .and_then(|x| x.as_u64())
            .and_then(|x| u32::try_from(x).ok())
            .ok_or("schema_version missing or invalid")?;
        let recorded_at_ms = obj
            .get("recorded_at_ms")
            .and_then(|x| x.as_u64())
            .ok_or("recorded_at_ms missing or invalid")?;
        let card_id = obj
            .get("card_id")
            .and_then(|x| x.as_str())
            .ok_or("card_id missing or invalid")?
            .to_string();
        let turn_index = obj
            .get("turn_index")
            .and_then(|x| x.as_u64())
            .ok_or("turn_index missing or invalid")?;
        let endpoint = obj
            .get("endpoint")
            .and_then(|x| x.as_str())
            .unwrap_or("/v1/chat/completions")
            .to_string();
        let request = obj
            .get("request")
            .cloned()
            .ok_or("request missing")?;
        let response = ResponseMetrics::from_json(obj.get("response").ok_or("response missing")?)?;
        // v1 rows have none of the v2 fields; a v2 field on any row is read whatever its version says.
        let output = obj.get("output").filter(|o| !o.is_null()).map(RecordedOutput::from_json).transpose()?;
        let sampling = obj.get("sampling").filter(|o| !o.is_null()).map(SamplingSettings::from_json).transpose()?;
        let adapter_id = match obj.get("adapter_id") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) => Some(s.clone()),
            Some(_) => return Err("invalid adapter_id".into()),
        };
        Ok(Self {
            schema_version,
            recorded_at_ms,
            card_id,
            turn_index,
            endpoint,
            request,
            response,
            output,
            sampling,
            adapter_id,
        })
    }
}

pub fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

/// Converts Unix epoch milliseconds to UTC `YYYYMMDD`.
pub fn yyyymmdd_utc(recorded_at_ms: u64) -> String {
    let secs = (recorded_at_ms / 1000) as i64;
    let z = secs.div_euclid(86_400) + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = y + if m <= 2 { 1 } else { 0 };
    format!("{y:04}{m:02}{d:02}")
}

/// Validates and normalizes `X-Inky-Card-Id`; rejects empty or control-character values.
/// The card id as an approximate-reuse owner: the whole trimmed id, or None when absent, empty, holding a
/// control character, or over 128 bytes. Unlike `sanitize_card_id` (a display label for the record), it never
/// truncates, so ids that differ after byte 128 are refused, never merged.
pub fn owner_card_id(raw: Option<&str>) -> Option<String> {
    let trimmed = raw?.trim();
    if trimmed.is_empty() || trimmed.len() > MAX_CARD_ID_LEN || trimmed.bytes().any(|b| b < 0x20 || b == 0x7f) {
        return None;
    }
    Some(trimmed.to_owned())
}

/// Validates `X-Client-Request-Id` after trimming outer ASCII spaces: requires `1..=128` printable
/// ASCII bytes (`0x20..=0x7E`), rejecting empty/whitespace-only, control bytes, and non-ASCII UTF-8.
pub fn sanitize_client_request_id(raw: Option<&str>) -> Option<String> {
    let trimmed = raw?.trim_matches(' ');
    if trimmed.is_empty()
        || trimmed.len() > MAX_CARD_ID_LEN
        || !trimmed.bytes().all(|b| (0x20..=0x7E).contains(&b))
    {
        return None;
    }
    Some(trimmed.to_owned())
}

pub fn sanitize_card_id(raw: Option<&str>) -> Option<String> {
    let trimmed = raw?.trim();
    if trimmed.is_empty() || trimmed.bytes().any(|b| b < 0x20 || b == 0x7f) {
        return None;
    }
    let mut out = String::new();
    for ch in trimmed.chars() {
        if out.len() + ch.len_utf8() > MAX_CARD_ID_LEN {
            break;
        }
        out.push(ch);
    }
    (!out.is_empty()).then_some(out)
}

fn is_sensitive_key(key: &str) -> bool {
    matches!(
        key.to_ascii_lowercase().as_str(),
        "authorization" | "cookie" | "set-cookie" | "x-api-key" | "api_key" | "proxy-authorization"
    )
}

/// Returns a copy of the request JSON with any accidental auth-style top-level keys stripped.
pub fn sanitize_request_body(req: &Value) -> Value {
    match req {
        Value::Object(map) => {
            let mut clean = serde_json::Map::with_capacity(map.len());
            for (k, v) in map {
                if !is_sensitive_key(k) {
                    clean.insert(k.clone(), v.clone());
                }
            }
            Value::Object(clean)
        }
        _ => req.clone(),
    }
}

/// Parses newline-delimited JSON records, ignoring blank lines.
#[cfg(test)]
pub fn parse_jsonl(input: &str) -> Result<Vec<RecordEntry>, String> {
    let mut out = Vec::new();
    for (idx, line) in input.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let val: Value = serde_json::from_str(trimmed)
            .map_err(|e| format!("line {}: invalid JSON: {e}", idx + 1))?;
        let entry = RecordEntry::from_json(&val)
            .map_err(|e| format!("line {}: {e}", idx + 1))?;
        out.push(entry);
    }
    Ok(out)
}

/// Groups recorded turns by `card_id`, ordering each card's turns by `(turn_index, recorded_at_ms)`
/// and ordering cards by their earliest `(recorded_at_ms, card_id)`.
#[cfg(test)]
pub fn group_by_card(entries: &[RecordEntry]) -> Vec<Vec<RecordEntry>> {
    let mut grouped: HashMap<&str, Vec<RecordEntry>> = HashMap::new();
    for e in entries {
        grouped.entry(e.card_id.as_str()).or_default().push(e.clone());
    }
    let mut cards: Vec<Vec<RecordEntry>> = grouped
        .into_values()
        .map(|mut turns| {
            turns.sort_by_key(|t| (t.turn_index, t.recorded_at_ms));
            turns
        })
        .collect();
    cards.sort_by(|a, b| {
        let ka = (a[0].recorded_at_ms, a[0].card_id.as_str());
        let kb = (b[0].recorded_at_ms, b[0].card_id.as_str());
        ka.cmp(&kb)
    });
    cards
}

const EVICTED_FLOOR_BUCKETS: usize = 4096;

fn card_floor_slot(card_id: &str) -> usize {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in card_id.as_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x100000001b3);
    }
    (h as usize) & (EVICTED_FLOOR_BUCKETS - 1)
}

struct TurnTracker {
    /// `card_id -> (next_turn, last_touch_stamp)`
    entries: HashMap<String, (u64, u64)>,
    lru: VecDeque<(u64, String)>,
    tick: u64,
    max_cards: usize,
    /// Fixed-size high-water floor across evicted cards so an evicted `card_id` never resets to `0`
    /// or collides with any previously issued `turn_index` for that `card_id`.
    evicted_floor: Box<[u64; EVICTED_FLOOR_BUCKETS]>,
}

impl Default for TurnTracker {
    fn default() -> Self {
        Self::with_max_cards(MAX_TRACKED_CARDS)
    }
}

impl TurnTracker {
    fn with_max_cards(max_cards: usize) -> Self {
        Self {
            entries: HashMap::new(),
            lru: VecDeque::new(),
            tick: 0,
            max_cards: max_cards.max(1),
            evicted_floor: Box::new([0u64; EVICTED_FLOOR_BUCKETS]),
        }
    }

    fn compact_lru(&mut self) {
        self.lru.retain(|(stamp, id)| {
            self.entries.get(id).is_some_and(|&(_, cur_stamp)| cur_stamp == *stamp)
        });
    }

    fn evict_one(&mut self) {
        while let Some((stamp, oldest_id)) = self.lru.pop_front() {
            if self.entries.get(&oldest_id).is_some_and(|&(_, cur_stamp)| cur_stamp == stamp) {
                if let Some((evicted_next, _)) = self.entries.remove(&oldest_id) {
                    let slot = card_floor_slot(&oldest_id);
                    self.evicted_floor[slot] = self.evicted_floor[slot].max(evicted_next);
                }
                return;
            }
        }
    }

    fn next_for(&mut self, card_id: &str) -> u64 {
        self.tick = self.tick.wrapping_add(1);
        let stamp = self.tick;
        if let Some((turn, cur_stamp)) = self.entries.get_mut(card_id) {
            let cur = *turn;
            *turn = cur.saturating_add(1);
            *cur_stamp = stamp;
            self.lru.push_back((stamp, card_id.to_string()));
            if self.lru.len() > self.max_cards.saturating_mul(4).max(64) {
                self.compact_lru();
            }
            return cur;
        }
        if self.entries.len() >= self.max_cards {
            self.evict_one();
        }
        let initial = self.evicted_floor[card_floor_slot(card_id)];
        self.lru.push_back((stamp, card_id.to_string()));
        self.entries.insert(card_id.to_string(), (initial.saturating_add(1), stamp));
        initial
    }
}

struct Stats {
    written: AtomicUsize,
    dropped: AtomicUsize,
    write_errors: AtomicUsize,
    rotations: AtomicUsize,
}

impl Stats {
    fn new() -> Self {
        Self {
            written: AtomicUsize::new(0),
            dropped: AtomicUsize::new(0),
            write_errors: AtomicUsize::new(0),
            rotations: AtomicUsize::new(0),
        }
    }
}

struct QueuedRecord {
    recorded_at_ms: u64,
    bytes: Vec<u8>,
    queued_bytes: Arc<AtomicUsize>,
}

impl Drop for QueuedRecord {
    fn drop(&mut self) {
        self.queued_bytes.fetch_sub(self.bytes.len(), Ordering::Release);
    }
}

pub struct Recorder {
    family: RecordFamily,
    tx: Option<SyncSender<QueuedRecord>>,
    worker: Option<JoinHandle<()>>,
    anonymous_nonce: String,
    next_card_seq: AtomicU64,
    turns: Mutex<TurnTracker>,
    queued_bytes: Arc<AtomicUsize>,
    max_queue_bytes: usize,
    stats: Arc<Stats>,
}

impl Recorder {
    #[cfg(test)]
    pub fn new(dir: PathBuf) -> Self {
        Self::with_options(dir, DEFAULT_QUEUE_CAPACITY, DEFAULT_MAX_FILE_BYTES)
    }

    pub fn with_options(dir: PathBuf, capacity: usize, max_file_bytes: u64) -> Self {
        Self::with_limits(dir, capacity, DEFAULT_MAX_QUEUE_BYTES, max_file_bytes)
    }

    pub fn with_limits(
        dir: PathBuf,
        capacity: usize,
        max_queue_bytes: usize,
        max_file_bytes: u64,
    ) -> Self {
        Self::for_family(RecordFamily::Cards, dir, capacity, max_queue_bytes, max_file_bytes)
    }

    /// A recorder for metrics snapshot lines (`metrics-YYYYMMDD.jsonl`): the same bounded queue, writer
    /// thread, `0600` files, `0700` directory, rotation and pruning as request records.
    pub fn metrics(dir: PathBuf, capacity: usize, max_file_bytes: u64) -> Self {
        Self::for_family(RecordFamily::Metrics, dir, capacity, DEFAULT_MAX_QUEUE_BYTES, max_file_bytes)
    }

    /// A recorder for scheduler dispatch trace batches (`dispatch-YYYYMMDD.jsonl`, `INK_DISPATCH_TRACE`).
    pub fn dispatch(dir: PathBuf) -> Self {
        Self::for_family(RecordFamily::Dispatch, dir, DEFAULT_QUEUE_CAPACITY, DEFAULT_MAX_QUEUE_BYTES, DEFAULT_MAX_FILE_BYTES)
    }

    fn for_family(
        family: RecordFamily,
        dir: PathBuf,
        capacity: usize,
        max_queue_bytes: usize,
        max_file_bytes: u64,
    ) -> Self {
        let (tx, rx) = sync_channel::<QueuedRecord>(capacity.max(1));
        let stats = Arc::new(Stats::new());
        let queued_bytes = Arc::new(AtomicUsize::new(0));
        let worker_stats = stats.clone();
        let worker = std::thread::spawn(move || {
            let mut dir_ready = false;
            while let Ok(item) = rx.recv() {
                if !dir_ready {
                    match ensure_private_record_dir(&dir) {
                        Ok(()) => {
                            let _ = repair_existing_record_files(&dir, family);
                            dir_ready = true;
                        }
                        Err(e) => {
                            let n = worker_stats.write_errors.fetch_add(1, Ordering::Relaxed) + 1;
                            if n == 1 || n.is_power_of_two() {
                                eprintln!("[record] failed to create {} (errors={n}): {e}", dir.display());
                            }
                            continue;
                        }
                    }
                }
                if let Err(e) =
                    append_serialized_entry(&dir, family, item.recorded_at_ms, &item.bytes, max_file_bytes, &worker_stats)
                {
                    let n = worker_stats.write_errors.fetch_add(1, Ordering::Relaxed) + 1;
                    if n == 1 || n.is_power_of_two() {
                        eprintln!("[record] write failed in {} (errors={n}): {e}", dir.display());
                    }
                }
            }
        });
        Self {
            family,
            tx: Some(tx),
            worker: Some(worker),
            anonymous_nonce: crate::serve::startup_nonce(),
            next_card_seq: AtomicU64::new(1),
            turns: Mutex::new(TurnTracker::default()),
            queued_bytes,
            max_queue_bytes: max_queue_bytes.max(1),
            stats,
        }
    }

    /// Assigns `(card_id, turn_index)` for an incoming request.
    /// Requests carrying `X-Inky-Card-Id` share a monotonic per-card `turn_index`.
    pub fn allocate_turn(&self, header_card_id: Option<&str>) -> (String, u64) {
        if let Some(id) = sanitize_card_id(header_card_id) {
            let turn = self.turns.lock().unwrap_or_else(|p| p.into_inner()).next_for(&id);
            return (id, turn);
        }
        let seq = self.next_card_seq.fetch_add(1, Ordering::Relaxed);
        (format!("card-{}-{seq}", self.anonymous_nonce), 0)
    }

    fn note_drop(&self, reason: &str) {
        let n = self.stats.dropped.fetch_add(1, Ordering::Relaxed) + 1;
        if n == 1 || n.is_power_of_two() {
            eprintln!("[record] {reason}; dropped {n} record(s)");
        }
    }

    fn try_reserve_bytes(&self, len: usize) -> bool {
        if len > self.max_queue_bytes {
            return false;
        }
        let mut cur = self.queued_bytes.load(Ordering::Relaxed);
        loop {
            let Some(next) = cur.checked_add(len) else { return false };
            if next > self.max_queue_bytes {
                return false;
            }
            match self.queued_bytes.compare_exchange_weak(
                cur,
                next,
                Ordering::Acquire,
                Ordering::Relaxed,
            ) {
                Ok(_) => return true,
                Err(actual) => cur = actual,
            }
        }
    }

    /// Enqueues an entry without blocking the caller. Returns `false` if the bounded channel or
    /// byte budget (`max_queue_bytes`) was full.
    pub fn record(&self, entry: RecordEntry) -> bool {
        debug_assert_eq!(self.family, RecordFamily::Cards);
        self.record_value(entry.recorded_at_ms, &entry.to_json())
    }

    /// Enqueues one JSON line dated `recorded_at_ms` without blocking the caller: `false`, and a
    /// counted drop, when the bounded channel or byte budget is full.
    pub fn record_value(&self, recorded_at_ms: u64, value: &Value) -> bool {
        let Some(tx) = &self.tx else { return false };
        let mut bytes = match serde_json::to_vec(value) {
            Ok(b) => b,
            Err(_) => {
                self.stats.write_errors.fetch_add(1, Ordering::Relaxed);
                return false;
            }
        };
        bytes.push(b'\n');
        if !self.try_reserve_bytes(bytes.len()) {
            self.note_drop("queue byte budget full");
            return false;
        }
        let item = QueuedRecord {
            recorded_at_ms,
            bytes,
            queued_bytes: self.queued_bytes.clone(),
        };
        match tx.try_send(item) {
            Ok(()) => true,
            Err(TrySendError::Full(_item)) => {
                self.note_drop("queue full");
                false
            }
            Err(TrySendError::Disconnected(_item)) => false,
        }
    }

    /// Enqueues already serialized newline-terminated lines (one batch, one write) without
    /// blocking: `false`, and a counted drop, when the bounded channel or byte budget is full.
    pub fn record_bytes(&self, recorded_at_ms: u64, bytes: Vec<u8>) -> bool {
        debug_assert!(bytes.ends_with(b"\n"));
        let Some(tx) = &self.tx else { return false };
        if !self.try_reserve_bytes(bytes.len()) {
            self.note_drop("queue byte budget full");
            return false;
        }
        let item = QueuedRecord { recorded_at_ms, bytes, queued_bytes: self.queued_bytes.clone() };
        match tx.try_send(item) {
            Ok(()) => true,
            Err(TrySendError::Full(_item)) => {
                self.note_drop("queue full");
                false
            }
            Err(TrySendError::Disconnected(_item)) => false,
        }
    }

    pub fn queued_bytes(&self) -> usize {
        self.queued_bytes.load(Ordering::Acquire)
    }

    /// Waits up to `wait` for every queued record to be written and flushed to disk.
    pub fn finish(&self, wait: std::time::Duration) {
        let deadline = std::time::Instant::now() + wait;
        while self.queued_bytes() > 0 && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
    }

    pub fn written_count(&self) -> usize {
        self.stats.written.load(Ordering::Relaxed)
    }

    pub fn dropped_count(&self) -> usize {
        self.stats.dropped.load(Ordering::Relaxed)
    }

    pub fn write_error_count(&self) -> usize {
        self.stats.write_errors.load(Ordering::Relaxed)
    }

    pub fn rotation_count(&self) -> usize {
        self.stats.rotations.load(Ordering::Relaxed)
    }
}

impl Drop for Recorder {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

fn ensure_private_record_dir(dir: &Path) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::{DirBuilderExt, MetadataExt, PermissionsExt};
        let existed = fs::symlink_metadata(dir).is_ok();
        let mut builder = fs::DirBuilder::new();
        builder.recursive(true).mode(0o700);
        match builder.create(dir) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(e),
        }
        let meta = fs::symlink_metadata(dir)?;
        if !meta.file_type().is_dir() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("record directory {} must be a real directory, not a symlink", dir.display()),
            ));
        }
        if !existed {
            fs::set_permissions(dir, fs::Permissions::from_mode(0o700))?;
        } else if meta.mode() & 0o077 != 0 {
            // Strip any group/other permissions without adding write bits to a read-only directory.
            fs::set_permissions(dir, fs::Permissions::from_mode(meta.mode() & 0o700))?;
        }
        Ok(())
    }
    #[cfg(not(unix))]
    {
        fs::create_dir_all(dir)
    }
}

fn rotate_if_needed(
    dir: &Path,
    filename: &str,
    path: &Path,
    needed_bytes: u64,
    max_file_bytes: u64,
    stats: &Stats,
) -> std::io::Result<()> {
    if max_file_bytes == 0 {
        return Ok(());
    }
    let existing_len = match fs::symlink_metadata(path) {
        Ok(m) if m.file_type().is_file() => m.len(),
        Ok(_) => {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("record file {} must be a regular file, not a symlink", path.display()),
            ));
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => 0,
        Err(e) => return Err(e),
    };
    if existing_len > 0 && existing_len.saturating_add(needed_bytes) > max_file_bytes {
        let seg_prefix = format!("{filename}.");
        let mut max_seg = 0u64;
        for item in fs::read_dir(dir)? {
            let item = item?;
            let name = item.file_name().to_string_lossy().into_owned();
            let seg_num = name
                .strip_prefix(&seg_prefix)
                .filter(|seg| is_positive_segment_num(seg))
                .and_then(|seg| seg.parse::<u64>().ok());
            if let Some(n) = seg_num {
                max_seg = max_seg.max(n);
            }
        }
        let next_seg = max_seg
            .checked_add(1)
            .ok_or_else(|| std::io::Error::other("record rotation segment overflow"))?;
        let rotated = dir.join(format!("{filename}.{next_seg}"));
        match fs::symlink_metadata(&rotated) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Ok(_) => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::AlreadyExists,
                    format!("rotated record segment {} already exists", rotated.display()),
                ));
            }
            Err(e) => return Err(e),
        }
        fs::rename(path, &rotated)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&rotated, fs::Permissions::from_mode(0o600))?;
        }
        stats.rotations.fetch_add(1, Ordering::Relaxed);
    }
    Ok(())
}

/// Truncates any incomplete or invalid trailing JSONL fragment in `path` (such as a partial write
/// left behind by `SIGKILL` or an earlier `ENOSPC`), returning the repaired byte length.
#[cfg(test)]
pub fn repair_torn_jsonl_file(path: &Path) -> std::io::Result<u64> {
    repair_torn_family_file(path, RecordFamily::Cards)
}

fn repair_torn_family_file(path: &Path, family: RecordFamily) -> std::io::Result<u64> {
    match fs::symlink_metadata(path) {
        Ok(m) if m.file_type().is_file() => {}
        Ok(_) => {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("record file {} must be a regular file, not a symlink", path.display()),
            ));
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(0),
        Err(e) => return Err(e),
    }
    let mut opts = OpenOptions::new();
    opts.read(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.custom_flags(libc::O_NOFOLLOW);
    }
    let mut file = match opts.open(path) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(0),
        Err(e) => return Err(e),
    };
    let orig_len = file.metadata()?.len();
    let mut len = orig_len;
    let mut buf = [0u8; 64 * 1024];
    while len > 0 {
        // Scan backwards from `len - 1` to find the start of the final line so we do not read
        // an entire 100 MiB segment into memory during normal appends.
        let mut scan_end = len - 1;
        let mut last_line_start = 0u64;
        while scan_end > 0 {
            let chunk_len = scan_end.min(buf.len() as u64) as usize;
            let chunk_pos = scan_end - chunk_len as u64;
            file.seek(SeekFrom::Start(chunk_pos))?;
            file.read_exact(&mut buf[..chunk_len])?;
            if let Some(rel) = buf[..chunk_len].iter().rposition(|&b| b == b'\n') {
                last_line_start = chunk_pos + rel as u64 + 1;
                break;
            }
            scan_end = chunk_pos;
        }
        let tail_len = usize::try_from(len - last_line_start)
            .map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidData, "record line exceeds usize"))?;
        let mut tail = vec![0u8; tail_len];
        file.seek(SeekFrom::Start(last_line_start))?;
        file.read_exact(&mut tail)?;
        let valid_last_line = tail.ends_with(b"\n") && family.valid_line(&tail[..tail.len() - 1]);
        if valid_last_line {
            break;
        }
        len = last_line_start;
    }
    if len != orig_len {
        file.set_len(len)?;
        file.sync_data()?;
    }
    Ok(len)
}

fn repair_existing_record_files(dir: &Path, family: RecordFamily) -> std::io::Result<()> {
    for item in fs::read_dir(dir)? {
        let item = item?;
        let name = item.file_name().to_string_lossy().into_owned();
        if family.owns(&name) {
            let _ = repair_torn_family_file(&item.path(), family)?;
        }
    }
    Ok(())
}

#[cfg(test)]
fn format_jsonl_line(entry: &RecordEntry) -> std::io::Result<Vec<u8>> {
    let mut buf = serde_json::to_vec(&entry.to_json())
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    buf.push(b'\n');
    Ok(buf)
}

#[cfg(test)]
fn write_whole_line<W: Write>(writer: &mut W, line_with_nl: &[u8]) -> std::io::Result<()> {
    debug_assert!(line_with_nl.ends_with(b"\n"));
    writer.write_all(line_with_nl)
}

#[cfg(test)]
fn append_entry(
    dir: &Path,
    entry: &RecordEntry,
    max_file_bytes: u64,
    stats: &Stats,
) -> std::io::Result<()> {
    let line = format_jsonl_line(entry)?;
    append_serialized_entry(dir, RecordFamily::Cards, entry.recorded_at_ms, &line, max_file_bytes, stats)
}

fn append_serialized_entry(
    dir: &Path,
    family: RecordFamily,
    recorded_at_ms: u64,
    line_with_nl: &[u8],
    max_file_bytes: u64,
    stats: &Stats,
) -> std::io::Result<()> {
    debug_assert!(line_with_nl.ends_with(b"\n"));
    let needed_bytes = line_with_nl.len() as u64;
    if max_file_bytes != 0 && needed_bytes > max_file_bytes {
        let n = stats.dropped.fetch_add(1, Ordering::Relaxed) + 1;
        if n == 1 || n.is_power_of_two() {
            eprintln!("[record] {needed_bytes}-byte row exceeds {max_file_bytes}-byte file limit (dropped={n})");
        }
        return Ok(());
    }
    let filename = format!("{}{}.jsonl", family.prefix(), yyyymmdd_utc(recorded_at_ms));
    let path = dir.join(&filename);
    let _ = repair_torn_family_file(&path, family)?;
    rotate_if_needed(dir, &filename, &path, needed_bytes, max_file_bytes, stats)?;
    let mut opts = OpenOptions::new();
    opts.create(true).read(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600).custom_flags(libc::O_NOFOLLOW);
    }
    let mut file = opts.open(&path)?;
    let meta = file.metadata()?;
    if !meta.is_file() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("record file {} is not a regular file", path.display()),
        ));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::{MetadataExt, PermissionsExt};
        if meta.mode() & 0o777 != 0o600 {
            file.set_permissions(fs::Permissions::from_mode(0o600))?;
        }
    }
    let prior_len = file.seek(SeekFrom::End(0))?;
    if let Err(e) = file.write_all(line_with_nl).and_then(|()| file.flush()) {
        let _ = file.set_len(prior_len);
        return Err(e);
    }
    stats.written.fetch_add(1, Ordering::Relaxed);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        static SEQ: AtomicU64 = AtomicU64::new(1);
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join("record-test-scratch")
            .join(format!("inky-record-{tag}-{pid}-{n}"))
    }

    #[test]
    fn owner_card_id_refuses_rather_than_truncates() {
        let at_cap = "a".repeat(MAX_CARD_ID_LEN);
        assert_eq!(owner_card_id(Some(&at_cap)).as_deref(), Some(at_cap.as_str()));
        let x = format!("{at_cap}x");
        let y = format!("{at_cap}y");
        assert_eq!(owner_card_id(Some(&x)), None, "over 128 bytes: no owner, so no approximate reuse");
        assert_eq!(owner_card_id(Some(&y)), None);
        assert_eq!(owner_card_id(Some("  card-1  ")).as_deref(), Some("card-1"));
        assert_eq!(owner_card_id(Some("bad\nid")), None);
        assert_eq!(owner_card_id(Some("")), None);
        assert_eq!(owner_card_id(None), None);
        // The record label still truncates, for display only.
        assert_eq!(sanitize_card_id(Some(&x)), sanitize_card_id(Some(&y)));
    }

    #[test]
    fn response_reuse_round_trips_and_carries_no_prompt_text() {
        let reuse = json!({"source": "approx", "common_prefix": 6208, "restore_at": 6208, "prefilled_rows": 300,
            "restore_ms": 2, "owner_bound": true});
        let m = ResponseMetrics {
            prompt_tokens: 6564, completion_tokens: 5, ttft_ms: 1, total_ms: 2, queue_ms: 0, prefill_ms: 1, decode_ms: 1,
            finish_reason: "stop".into(), status_code: 200, generation_finish_reason: None, delivery_status: None,
            reuse: Some(reuse.clone()),
            sched: None,
                ..ResponseMetrics::default()
        };
        let v = m.to_json();
        assert_eq!(v["reuse"], reuse);
        assert_eq!(ResponseMetrics::from_json(&v).unwrap(), m);
        for (_, x) in v["reuse"].as_object().unwrap() {
            assert!(x.is_number() || x.is_boolean() || x.as_str().is_some_and(|s| s.len() <= 8), "counts only");
        }
    }

    #[test]
    fn yyyymmdd_utc_handles_epoch_leap_days_and_dates() {
        assert_eq!(yyyymmdd_utc(0), "19700101");
        // 2024-02-29 12:00:00 UTC (leap day)
        assert_eq!(yyyymmdd_utc(1_709_208_000_000), "20240229");
        // 2026-11-24 18:00:00 UTC
        assert_eq!(yyyymmdd_utc(1_795_543_200_000), "20261124");
    }

    #[test]
    fn private_dir_rejects_symlinks_and_writes_whole_lines_at_once() {
        use std::os::unix::fs::{symlink, MetadataExt};

        let base = temp_dir("security");
        let _ = fs::remove_dir_all(&base);
        let dir = base.join("records");
        ensure_private_record_dir(&dir).unwrap();
        assert_eq!(fs::symlink_metadata(&dir).unwrap().mode() & 0o777, 0o700);

        // Symlinked --record-dir is refused.
        let symlink_dir = base.join("records-link");
        symlink(&dir, &symlink_dir).unwrap();
        assert!(ensure_private_record_dir(&symlink_dir).is_err());

        let sample = RecordEntry {
            schema_version: SCHEMA_VERSION,
            recorded_at_ms: 1_795_543_200_000, // 20261124
            card_id: "card-sec".into(),
            turn_index: 0,
            endpoint: "/v1/chat/completions".into(),
            output: None,
            sampling: None,
            adapter_id: None,
            request: json!({"messages": [{"role": "user", "content": "hi"}]}),
            response: ResponseMetrics {
                prompt_tokens: 4,
                completion_tokens: 2,
                ttft_ms: 10,
                total_ms: 20,
                queue_ms: 1,
                prefill_ms: 9,
                decode_ms: 10,
                finish_reason: "stop".into(),
                status_code: 200,
                generation_finish_reason: None,
                delivery_status: None,
                reuse: None,
            sched: None,
                ..ResponseMetrics::default()
            },
        };

        // Planted symlink at cards-20261124.jsonl must be refused without touching victim.
        let victim = base.join("victim.txt");
        fs::write(&victim, b"untouched").unwrap();
        let planted = dir.join("cards-20261124.jsonl");
        symlink(&victim, &planted).unwrap();
        let stats = Stats::new();
        assert!(append_entry(&dir, &sample, DEFAULT_MAX_FILE_BYTES, &stats).is_err());
        assert_eq!(fs::read(&victim).unwrap(), b"untouched");
        fs::remove_file(&planted).unwrap();

        // Real regular file is created with mode 0o600 and written in one whole-line write call.
        append_entry(&dir, &sample, DEFAULT_MAX_FILE_BYTES, &stats).unwrap();
        assert_eq!(fs::symlink_metadata(&planted).unwrap().mode() & 0o777, 0o600);

        struct CountingWriter {
            writes: usize,
            buf: Vec<u8>,
        }
        impl Write for CountingWriter {
            fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
                self.writes += 1;
                self.buf.extend_from_slice(data);
                Ok(data.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let formatted = format_jsonl_line(&sample).unwrap();
        let mut cw = CountingWriter { writes: 0, buf: Vec::new() };
        write_whole_line(&mut cw, &formatted).unwrap();
        assert_eq!(cw.writes, 1, "JSONL line + newline must be written in a single write call");
        assert!(cw.buf.ends_with(b"\n"));
        assert_eq!(parse_jsonl(std::str::from_utf8(&cw.buf).unwrap()).unwrap(), vec![sample]);

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn turn_tracker_preserves_monotonic_turns_across_lru_and_eviction() {
        let mut tracker = TurnTracker::with_max_cards(4);
        assert_eq!(tracker.next_for("active-card"), 0);
        assert_eq!(tracker.next_for("one-shot-1"), 0);
        assert_eq!(tracker.next_for("one-shot-2"), 0);
        assert_eq!(tracker.next_for("one-shot-3"), 0);
        // Touching active-card promotes it in LRU so incoming cards evict one-shot-1..3 instead.
        assert_eq!(tracker.next_for("active-card"), 1);
        for i in 4..=6 {
            assert_eq!(tracker.next_for(&format!("one-shot-{i}")), 0);
            assert_eq!(tracker.next_for("active-card"), (i - 2) as u64);
        }

        // Now force eviction of active-card itself by flooding > max_cards distinct cards.
        let last_before_evict = tracker.next_for("active-card");
        for i in 100..120 {
            let _ = tracker.next_for(&format!("flood-{i}"));
        }
        assert!(!tracker.entries.contains_key("active-card"), "active-card was evicted under flood");
        let resumed = tracker.next_for("active-card");
        assert!(
            resumed > last_before_evict,
            "evicted card turn_index ({resumed}) must remain strictly greater than prior turn ({last_before_evict})"
        );
        assert_eq!(tracker.next_for("active-card"), resumed + 1);
    }

    #[test]
    fn jsonl_round_trip_preserves_request_and_response_metrics() {
        let entry = RecordEntry {
            schema_version: SCHEMA_VERSION,
            recorded_at_ms: 1_795_543_200_123,
            card_id: "card-abc".into(),
            turn_index: 2,
            endpoint: "/v1/chat/completions".into(),
            output: None,
            sampling: None,
            adapter_id: None,
            request: json!({
                "model": "inkling-2-mini",
                "messages": [
                    {"role": "user", "content": "Read main.rs"},
                    {"role": "assistant", "content": null, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read", "arguments": "{\"path\":\"main.rs\"}"}}]},
                    {"role": "tool", "tool_call_id": "c1", "content": "fn main() {}"}
                ],
                "tools": [{"type": "function", "function": {"name": "read"}}],
                "tool_choice": "auto",
                "temperature": 0.25,
                "max_tokens": 512,
                "thinking_budget": 128,
                "stream": true
            }),
            response: ResponseMetrics {
                prompt_tokens: 240,
                completion_tokens: 64,
                ttft_ms: 19,
                total_ms: 410,
                queue_ms: 3,
                prefill_ms: 15,
                decode_ms: 391,
                finish_reason: "stop".into(),
                status_code: 200,
                generation_finish_reason: None,
                delivery_status: None,
                reuse: None,
            sched: None,
                ..ResponseMetrics::default()
            },
        };
        let line = serde_json::to_string(&entry.to_json()).unwrap();
        let parsed = parse_jsonl(&format!("{line}\n")).unwrap();
        assert_eq!(parsed, vec![entry]);
    }

    fn v2_entry() -> RecordEntry {
        RecordEntry {
            schema_version: SCHEMA_VERSION,
            recorded_at_ms: 1_795_543_200_123,
            card_id: "card-v2".into(),
            turn_index: 3,
            endpoint: "/v1/chat/completions".into(),
            request: json!({"messages": [{"role": "user", "content": "fix the test"}], "reasoning_effort": "low"}),
            response: ResponseMetrics {
                prompt_tokens: 900,
                completion_tokens: 40,
                finish_reason: "tool_calls".into(),
                generation_finish_reason: Some("tool_calls".into()),
                status_code: 200,
                think_budget_hit: Some(true),
                ..ResponseMetrics::default()
            },
            output: Some(RecordedOutput {
                content: "Running the tests.".into(),
                reasoning: "The test fails on line 3; read it first.\n\"quoted\" \u{1F600}".into(),
                tool_calls: vec![
                    RecordedToolCall {
                        name: "read_file".into(),
                        arguments: Some(json!({"path": "src/lib.rs", "range": [1, 40]})),
                        arguments_raw: None,
                    },
                    RecordedToolCall { name: "run_test".into(), arguments: None, arguments_raw: Some("{\"name\":\"run_test\",\"args\":".into()) },
                ],
                truncated_tool_call: Some(RecordedToolCall {
                    name: String::new(),
                    arguments: None,
                    arguments_raw: Some("{\"name\":\"edit_file\",\"args\":{\"pa".into()),
                }),
                finish_reason: Some("tool_calls".into()),
                token_ids: vec![200_005, 12, 0, u32::MAX, 7],
                server_inserted: Some(vec![InsertedSpan { start: 1, len: 2, cause: "think_budget_close".into() }]),
            }),
            sampling: Some(SamplingSettings {
                temperature: 0.7,
                top_p: 0.95,
                top_k: 64,
                seed: u64::MAX,
                seed_source: "fresh".into(),
                max_tokens: 8192,
            }),
            adapter_id: None,
        }
    }

    #[test]
    fn v2_round_trips_output_reasoning_tool_calls_parse_failures_and_sampling() {
        let entry = v2_entry();
        let line = serde_json::to_string(&entry.to_json()).unwrap();
        let parsed = parse_jsonl(&format!("{line}\n")).unwrap();
        assert_eq!(parsed, vec![entry.clone()]);
        // The wire shape readers rely on: arguments as an object, a parse failure as null plus its raw text,
        // the adapter written even when there is none, every token id exact.
        let v: Value = serde_json::from_str(&line).unwrap();
        assert_eq!(v["schema_version"], 2);
        assert_eq!(v["adapter_id"], Value::Null);
        assert_eq!(v["output"]["tool_calls"][0]["arguments"]["range"][1], 40);
        assert!(v["output"]["tool_calls"][0].get("arguments_raw").is_none());
        assert_eq!(v["output"]["tool_calls"][1]["arguments"], Value::Null);
        assert_eq!(v["output"]["tool_calls"][1]["arguments_raw"], "{\"name\":\"run_test\",\"args\":");
        assert_eq!(v["output"]["token_ids"][3], u64::from(u32::MAX));
        assert_eq!(v["sampling"]["seed"], u64::MAX);
        assert_eq!(v["output"]["server_inserted"], json!([{"start": 1, "len": 2, "cause": "think_budget_close"}]));
        assert!(cards_line_valid(&line));
        // An adapter id round-trips too.
        let mut tuned = entry;
        tuned.adapter_id = Some("lora-sb-0001".into());
        assert_eq!(RecordEntry::from_json(&tuned.to_json()).unwrap(), tuned);
        // Malformed v2 fields are refused, not guessed at.
        for (path, bad) in [
            ("token_ids", json!([1, -2])),
            ("tool_calls", json!([{"name": "f"}])),
            ("tool_calls", json!([{"name": "f", "arguments": "{}"}])),
            ("reasoning", json!(null)),
            ("server_inserted", json!([{"start": 4, "len": 2, "cause": "x"}])),
            ("server_inserted", json!([{"start": 0, "len": 0, "cause": "x"}])),
            ("server_inserted", json!([{"start": 2, "len": 1, "cause": "x"}, {"start": 1, "len": 1, "cause": "x"}])),
            ("server_inserted", json!([{"start": 0, "len": 1}])),
        ] {
            let mut v = v2_entry().to_json();
            v["output"][path] = bad;
            assert!(RecordEntry::from_json(&v).is_err(), "output.{path} {}", v["output"][path]);
        }
        // A row without `server_inserted` still reads (replay and metrics are lenient), as `None`.
        let mut v = v2_entry().to_json();
        v["output"].as_object_mut().unwrap().remove("server_inserted");
        assert_eq!(RecordEntry::from_json(&v).unwrap().output.unwrap().server_inserted, None);
    }

    #[test]
    fn reasoning_loop_training_masks_and_receipts_roundtrip() {
        let mut entry = v2_entry();
        entry.response.think_budget_hit = Some(false);
        entry.response.reasoning_loop_alarm_at = Some(1);
        entry.response.reasoning_loop_period = Some(1);
        entry.response.reasoning_loop_close_at = Some(2);
        let spans = entry.output.as_mut().unwrap().server_inserted.as_mut().unwrap();
        spans[0].cause = "reasoning_loop_close".into();
        let row = RecordEntry::from_json(&entry.to_json()).unwrap();
        assert_eq!(row.response.reasoning_loop_period, Some(1));
        assert_eq!(row.training_sample().unwrap().loss_mask, [true, false, false, true, true]);
        entry.output.as_mut().unwrap().server_inserted.as_mut().unwrap().clear();
        assert!(entry.training_sample().is_err(), "missing inserted span");
        entry.response.reasoning_loop_close_at = None;
        assert_eq!(entry.training_sample().unwrap().loss_mask, [true; 5], "observe does not replace a draw");
    }

    #[test]
    fn training_reads_only_finished_v2_rows_with_their_inserted_tokens_masked() {
        let entry = v2_entry();
        let sample = entry.training_sample().unwrap();
        assert_eq!(sample.token_ids, entry.output.as_ref().unwrap().token_ids);
        assert_eq!(sample.loss_mask, [true, false, false, true, true], "the forced close is out of the loss");
        let read = |v: Value| RecordEntry::from_json(&v).unwrap().training_sample().map(|s| s.loss_mask);
        assert_eq!(read(entry.to_json()).unwrap(), sample.loss_mask, "through the JSON row too");
        // The adapter rides along, so base and adapter trajectories can be kept apart: null is the base model.
        assert_eq!(sample.adapter_id, None);
        let mut tuned = entry.clone();
        tuned.adapter_id = Some("inkling-pi@00000000deadbeef".into());
        let row = RecordEntry::from_json(&tuned.to_json()).unwrap();
        assert_eq!(row.training_sample().unwrap().adapter_id, Some("inkling-pi@00000000deadbeef"));

        // Regression: a v2 row that lost `output.server_inserted` (here a cap hit) is refused for training,
        // never read as "nothing inserted".
        let mut v = entry.to_json();
        v["output"].as_object_mut().unwrap().remove("server_inserted");
        assert!(read(v).unwrap_err().contains("server_inserted missing"));
        // An explicit [] trains, all of it in the loss, when no cap was hit; [] on a cap hit is refused.
        let mut v = entry.to_json();
        v["output"]["server_inserted"] = json!([]);
        assert!(read(v.clone()).unwrap_err().contains("disagrees"));
        v["response"]["think_budget_hit"] = json!(false);
        assert_eq!(read(v).unwrap(), [true; 5]);
        // Unfinished turns, v1 rows and rows without output are refused.
        let mut v = entry.to_json();
        v["output"]["finish_reason"] = Value::Null;
        assert!(read(v).is_err());
        let mut v = entry.to_json();
        v["response"]["status_code"] = json!(500);
        assert!(read(v).is_err());
        let mut v = entry.to_json();
        v["schema_version"] = json!(1);
        assert!(read(v).is_err());
        let mut v = entry.to_json();
        v.as_object_mut().unwrap().remove("output");
        assert!(read(v).is_err());
    }

    #[test]
    fn v1_rows_still_parse_and_v1_entries_write_no_v2_fields() {
        // A row exactly as a v1 server wrote it (tools/replay/testdata/sample_cards.jsonl's shape).
        let v1 = r#"{"schema_version":1,"recorded_at_ms":1000,"card_id":"c","turn_index":0,"endpoint":"/v1/chat/completions","request":{"messages":[{"role":"user","content":"hi"}]},"response":{"prompt_tokens":5,"completion_tokens":5,"ttft_ms":1,"total_ms":2,"finish_reason":"stop","status_code":200}}"#;
        let parsed = parse_jsonl(v1).unwrap();
        assert_eq!(parsed.len(), 1);
        let e = &parsed[0];
        assert_eq!(e.schema_version, 1);
        assert!(e.output.is_none() && e.sampling.is_none() && e.adapter_id.is_none());
        assert!(cards_line_valid(v1));
        let back = e.to_json();
        for key in ["output", "sampling", "adapter_id"] {
            assert!(back.get(key).is_none(), "a v1 entry writes no {key}");
        }
        // v1 and v2 rows mix in one file (a day that spans the upgrade).
        let v2 = serde_json::to_string(&v2_entry().to_json()).unwrap();
        let both = parse_jsonl(&format!("{v1}\n{v2}\n")).unwrap();
        assert_eq!(both.iter().map(|e| e.schema_version).collect::<Vec<_>>(), vec![1, 2]);
    }

    fn cards_line_valid(line: &str) -> bool {
        RecordFamily::Cards.valid_line(line.as_bytes())
    }

    #[test]
    fn historical_metrics_do_not_infer_outcomes_from_the_http_status() {
        for (code, finish) in [(200, "stop"), (499, "cancelled")] {
            let old = json!({"prompt_tokens": 10, "completion_tokens": 4, "ttft_ms": 5, "total_ms": 12,
                "status_code": code, "finish_reason": finish});
            let metrics = ResponseMetrics::from_json(&old).unwrap();
            assert_eq!(metrics.delivery_status, None);
            assert_eq!(metrics.generation_finish_reason, None);
            assert!(metrics.to_json().get("delivery_status").is_none());
            assert!(metrics.to_json().get("generation_finish_reason").is_none());
        }
    }

    #[test]
    fn multi_turn_card_id_grouping_orders_turns_per_card() {
        let mk = |card: &str, turn: u64, ts: u64| RecordEntry {
            schema_version: SCHEMA_VERSION,
            recorded_at_ms: ts,
            card_id: card.into(),
            turn_index: turn,
            endpoint: "/v1/chat/completions".into(),
            output: None,
            sampling: None,
            adapter_id: None,
            request: json!({"messages": [{"role": "user", "content": format!("{card}-{turn}")}]}),
            response: ResponseMetrics {
                prompt_tokens: 10,
                completion_tokens: 5,
                ttft_ms: 1,
                total_ms: 5,
                queue_ms: 0,
                prefill_ms: 0,
                decode_ms: 0,
                finish_reason: "stop".into(),
                status_code: 200,
                generation_finish_reason: None,
                delivery_status: None,
                reuse: None,
            sched: None,
                ..ResponseMetrics::default()
            },
        };
        let entries = vec![
            mk("card-b", 1, 2000),
            mk("card-a", 1, 1500),
            mk("card-b", 0, 1100),
            mk("card-a", 0, 1000),
        ];
        let grouped = group_by_card(&entries);
        assert_eq!(grouped.len(), 2);
        assert_eq!(grouped[0][0].card_id, "card-a");
        assert_eq!(grouped[0].iter().map(|e| e.turn_index).collect::<Vec<_>>(), vec![0, 1]);
        assert_eq!(grouped[1][0].card_id, "card-b");
        assert_eq!(grouped[1].iter().map(|e| e.turn_index).collect::<Vec<_>>(), vec![0, 1]);
    }

    #[test]
    fn recorder_writes_0600_jsonl_and_tracks_turns_by_card_id() {
        let dir = temp_dir("perms");
        let _ = fs::remove_dir_all(&dir);
        let ts = 1_795_543_200_000u64; // 2026-11-24
        {
            let rec = Recorder::new(dir.clone());
            let (c1, t0) = rec.allocate_turn(Some("coding-card-99"));
            let (c2, t1) = rec.allocate_turn(Some("coding-card-99"));
            let (anon1, ta1) = rec.allocate_turn(None);
            let (anon2, ta2) = rec.allocate_turn(None);
            assert_eq!((c1.as_str(), t0), ("coding-card-99", 0));
            assert_eq!((c2.as_str(), t1), ("coding-card-99", 1));
            assert_ne!(anon1, anon2);
            assert_eq!((ta1, ta2), (0, 0));

            for (cid, turn) in [(c1, t0), (c2, t1)] {
                assert!(rec.record(RecordEntry {
                    schema_version: SCHEMA_VERSION,
                    recorded_at_ms: ts + turn * 100,
                    card_id: cid,
                    turn_index: turn,
                    endpoint: "/v1/chat/completions".into(),
                    output: None,
                    sampling: None,
                    adapter_id: None,
                    request: json!({"messages": [{"role": "user", "content": format!("turn {turn}")}], "stream": false}),
                    response: ResponseMetrics {
                        prompt_tokens: 20,
                        completion_tokens: 10,
                        ttft_ms: 12,
                        total_ms: 42,
                        queue_ms: 0,
                        prefill_ms: 0,
                        decode_ms: 0,
                        finish_reason: "stop".into(),
                        status_code: 200,
                        generation_finish_reason: None,
                        delivery_status: None,
                        reuse: None,
            sched: None,
                ..ResponseMetrics::default()
                    },
                }));
            }
        }
        let file = dir.join("cards-20261124.jsonl");
        let content = fs::read_to_string(&file).unwrap();
        let parsed = parse_jsonl(&content).unwrap();
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[0].turn_index, 0);
        assert_eq!(parsed[1].turn_index, 1);

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&file).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600, "recorded JSONL must have 0600 permissions");
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn anonymous_cards_stay_distinct_after_recorder_restart() {
        let dir = temp_dir("anonymous-restart");
        let first = Recorder::new(dir.clone()).allocate_turn(None);
        let second = Recorder::new(dir).allocate_turn(None);
        assert_eq!((first.1, second.1), (0, 0));
        assert_ne!(first.0, second.0);
    }

    #[test]
    fn drops_oversized_jsonl_rows_before_rotation() {
        let dir = temp_dir("row-limit");
        let entry = RecordEntry {
            schema_version: SCHEMA_VERSION,
            recorded_at_ms: 0,
            card_id: "limit".into(),
            turn_index: 0,
            endpoint: "/v1/chat/completions".into(),
            output: None,
            sampling: None,
            adapter_id: None,
            request: json!({"text": ""}),
            response: ResponseMetrics::from_json(&json!({
                "prompt_tokens": 1, "completion_tokens": 1, "ttft_ms": 1, "total_ms": 1,
                "queue_ms": 0, "prefill_ms": 0, "decode_ms": 0, "finish_reason": "stop", "status_code": 200,
            })).unwrap(),
        };
        let max_bytes = serde_json::to_vec(&entry.to_json()).unwrap().len() as u64 + 1;
        let recorder = Recorder::with_options(dir.clone(), 4, max_bytes);
        let stats = recorder.stats.clone();
        assert!(recorder.record(entry.clone()));
        let mut oversized = entry.clone();
        oversized.request = json!({"text": "x"});
        assert!(recorder.record(oversized));
        drop(recorder);

        assert_eq!(stats.written.load(Ordering::Relaxed), 1);
        assert_eq!(stats.dropped.load(Ordering::Relaxed), 1);
        assert_eq!(stats.write_errors.load(Ordering::Relaxed), 0);
        assert_eq!(stats.rotations.load(Ordering::Relaxed), 0);
        let file = dir.join("cards-19700101.jsonl");
        assert_eq!(fs::metadata(&file).unwrap().len(), max_bytes);
        assert_eq!(parse_jsonl(&fs::read_to_string(file).unwrap()).unwrap(), vec![entry]);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn auth_headers_and_keys_are_never_recorded() {
        let dir = temp_dir("auth");
        let _ = fs::remove_dir_all(&dir);
        let ts = 1_795_543_200_000u64;
        {
            let rec = Recorder::new(dir.clone());
            let (cid, turn) = rec.allocate_turn(sanitize_card_id(Some("card-safe-1")).as_deref());
            rec.record(RecordEntry {
                schema_version: SCHEMA_VERSION,
                recorded_at_ms: ts,
                card_id: cid,
                turn_index: turn,
                endpoint: "/v1/chat/completions".into(),
                output: None,
                sampling: None,
                adapter_id: None,
                request: json!({
                    "Authorization": "Bearer leaked-in-body",
                    "Cookie": "secret=cookie",
                    "X-Api-Key": "sk-secret-api-key-999",
                    "messages": [{"role": "user", "content": "hello"}],
                    "stream": false
                }),
                response: ResponseMetrics {
                    prompt_tokens: 5,
                    completion_tokens: 3,
                    ttft_ms: 4,
                    total_ms: 9,
                    queue_ms: 0,
                    prefill_ms: 0,
                    decode_ms: 0,
                    finish_reason: "stop".into(),
                    status_code: 200,
                    generation_finish_reason: None,
                    delivery_status: None,
                    reuse: None,
            sched: None,
                ..ResponseMetrics::default()
                },
            });
        }
        let content = fs::read_to_string(dir.join("cards-20261124.jsonl")).unwrap();
        assert!(!content.contains("sk-secret-api-key-999"));
        assert!(!content.contains("leaked-in-body"));
        assert!(!content.contains("secret=cookie"));
        assert!(content.contains("card-safe-1"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn write_error_is_graceful_and_does_not_panic() {
        let base = temp_dir("err");
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();
        let blocker_file = base.join("not-a-directory");
        fs::write(&blocker_file, b"occupied").unwrap();

        let rec = Recorder::new(blocker_file.join("nested"));
        let ok = rec.record(RecordEntry {
            schema_version: SCHEMA_VERSION,
            recorded_at_ms: 1_795_543_200_000,
            card_id: "card-err".into(),
            turn_index: 0,
            endpoint: "/v1/chat/completions".into(),
            output: None,
            sampling: None,
            adapter_id: None,
            request: json!({"messages": [{"role": "user", "content": "hi"}]}),
            response: ResponseMetrics {
                prompt_tokens: 1,
                completion_tokens: 1,
                ttft_ms: 1,
                total_ms: 1,
                queue_ms: 0,
                prefill_ms: 0,
                decode_ms: 0,
                finish_reason: "stop".into(),
                status_code: 200,
                generation_finish_reason: None,
                delivery_status: None,
                reuse: None,
            sched: None,
                ..ResponseMetrics::default()
            },
        });
        assert!(ok);
        let errs = {
            // Wait for background thread to process via drop? We check before/after drop via Arc stats or helper.
            // Dropping joins the worker cleanly, so check via stats handle captured first.
            let stats = rec.stats.clone();
            drop(rec);
            stats.write_errors.load(Ordering::Relaxed)
        };
        assert_eq!(errs, 1, "write error must be counted without panicking");
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn bounded_channel_drops_without_blocking_when_full() {
        let dir = temp_dir("bounded");
        let _ = fs::remove_dir_all(&dir);
        let (tx, _rx) = sync_channel::<QueuedRecord>(1);
        let rec = Recorder {
            family: RecordFamily::Cards,
            tx: Some(tx),
            worker: None,
            anonymous_nonce: "test".into(),
            next_card_seq: AtomicU64::new(1),
            turns: Mutex::new(TurnTracker::default()),
            queued_bytes: Arc::new(AtomicUsize::new(0)),
            max_queue_bytes: DEFAULT_MAX_QUEUE_BYTES,
            stats: Arc::new(Stats::new()),
        };
        let mk = || RecordEntry {
            schema_version: SCHEMA_VERSION,
            recorded_at_ms: 1_795_543_200_000,
            card_id: "c".into(),
            turn_index: 0,
            endpoint: "/v1/chat/completions".into(),
            output: None,
            sampling: None,
            adapter_id: None,
            request: json!({"messages": []}),
            response: ResponseMetrics {
                prompt_tokens: 0,
                completion_tokens: 0,
                ttft_ms: 0,
                total_ms: 0,
                queue_ms: 0,
                prefill_ms: 0,
                decode_ms: 0,
                finish_reason: "stop".into(),
                status_code: 200,
                generation_finish_reason: None,
                delivery_status: None,
                reuse: None,
            sched: None,
                ..ResponseMetrics::default()
            },
        };
        assert!(rec.record(mk()));
        assert!(rec.queued_bytes() > 0);
        assert!(!rec.record(mk()), "full bounded queue must drop non-blockingly");
        assert_eq!(rec.dropped_count(), 1);
    }

    #[test]
    fn bounded_queue_bytes_drops_when_byte_cap_reached_and_releases_on_pop() {
        let (tx, rx) = sync_channel::<QueuedRecord>(64);
        let mk = |pad: usize| RecordEntry {
            schema_version: SCHEMA_VERSION,
            recorded_at_ms: 1_795_543_200_000,
            card_id: "card-bytes".into(),
            turn_index: 0,
            endpoint: "/v1/chat/completions".into(),
            output: None,
            sampling: None,
            adapter_id: None,
            request: json!({"messages": [{"role": "user", "content": "x".repeat(pad)}]}),
            response: ResponseMetrics {
                prompt_tokens: 1,
                completion_tokens: 1,
                ttft_ms: 1,
                total_ms: 1,
                queue_ms: 0,
                prefill_ms: 0,
                decode_ms: 0,
                finish_reason: "stop".into(),
                status_code: 200,
                generation_finish_reason: None,
                delivery_status: None,
                reuse: None,
            sched: None,
                ..ResponseMetrics::default()
            },
        };
        let sample_len = serde_json::to_vec(&mk(200).to_json()).unwrap().len() + 1;
        let rec = Recorder {
            family: RecordFamily::Cards,
            tx: Some(tx),
            worker: None,
            anonymous_nonce: "test".into(),
            next_card_seq: AtomicU64::new(1),
            turns: Mutex::new(TurnTracker::default()),
            queued_bytes: Arc::new(AtomicUsize::new(0)),
            max_queue_bytes: sample_len * 2 + 16,
            stats: Arc::new(Stats::new()),
        };

        // Single entry larger than max_queue_bytes is dropped without reserving bytes.
        assert!(!rec.record(mk(sample_len * 3)));
        assert_eq!(rec.queued_bytes(), 0);
        assert_eq!(rec.dropped_count(), 1);

        // Two normal entries fit; third exceeds max_queue_bytes even though 62 channel slots remain.
        assert!(rec.record(mk(200)));
        assert_eq!(rec.queued_bytes(), sample_len);
        assert!(rec.record(mk(200)));
        assert_eq!(rec.queued_bytes(), sample_len * 2);
        assert!(!rec.record(mk(200)), "must drop when queued byte cap is exceeded");
        assert_eq!(rec.queued_bytes(), sample_len * 2);
        assert_eq!(rec.dropped_count(), 2);

        // Popping and dropping one queued item releases its bytes so another entry can enqueue.
        let popped = rx.try_recv().unwrap();
        drop(popped);
        assert_eq!(rec.queued_bytes(), sample_len);
        assert!(rec.record(mk(200)));
        assert_eq!(rec.queued_bytes(), sample_len * 2);
    }

    #[test]
    fn repair_torn_jsonl_file_truncates_partial_tail_before_append() {
        let dir = temp_dir("torn");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let ts = 1_795_543_200_000u64; // 2026-11-24
        let path = dir.join("cards-20261124.jsonl");
        let mk = |turn: u64| RecordEntry {
            schema_version: SCHEMA_VERSION,
            recorded_at_ms: ts + turn,
            card_id: "card-torn".into(),
            turn_index: turn,
            endpoint: "/v1/chat/completions".into(),
            output: None,
            sampling: None,
            adapter_id: None,
            request: json!({"messages": [{"role": "user", "content": format!("turn {turn}")}]}),
            response: ResponseMetrics {
                prompt_tokens: 4,
                completion_tokens: 2,
                ttft_ms: 1,
                total_ms: 3,
                queue_ms: 0,
                prefill_ms: 1,
                decode_ms: 2,
                finish_reason: "stop".into(),
                status_code: 200,
                generation_finish_reason: None,
                delivery_status: None,
                reuse: None,
            sched: None,
                ..ResponseMetrics::default()
            },
        };
        let mut raw = Vec::new();
        for turn in [0u64, 1u64] {
            raw.extend_from_slice(&serde_json::to_vec(&mk(turn).to_json()).unwrap());
            raw.push(b'\n');
        }
        let clean_len = raw.len() as u64;
        // Simulate SIGKILL / ENOSPC leaving an unterminated partial JSON fragment at EOF.
        raw.extend_from_slice(br#"{"schema_version":1,"recorded_at_ms":1795543200999,"card_id":"torn"#);
        fs::write(&path, &raw).unwrap();

        let repaired_len = repair_torn_jsonl_file(&path).unwrap();
        assert_eq!(repaired_len, clean_len);
        assert_eq!(parse_jsonl(&fs::read_to_string(&path).unwrap()).unwrap().len(), 2);

        // Simulate a corrupted newline-terminated tail and verify Recorder repairs it on startup/append.
        let mut with_corrupt_nl = fs::read(&path).unwrap();
        with_corrupt_nl.extend_from_slice(b"{\"schema_version\":1,\"broken\n");
        fs::write(&path, &with_corrupt_nl).unwrap();
        {
            let rec = Recorder::new(dir.clone());
            assert!(rec.record(mk(2)));
        }
        let final_content = fs::read_to_string(&path).unwrap();
        assert!(final_content.ends_with('\n'));
        let entries = parse_jsonl(&final_content).unwrap();
        assert_eq!(entries.iter().map(|e| e.turn_index).collect::<Vec<_>>(), vec![0, 1, 2]);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn repair_torn_jsonl_file_strips_multiple_trailing_corrupt_and_blank_lines() {
        let dir = temp_dir("torn-multi");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let ts = 1_795_543_200_000u64;
        let path = dir.join("cards-20261124.jsonl");
        let valid_entry = RecordEntry {
            schema_version: SCHEMA_VERSION,
            recorded_at_ms: ts,
            card_id: "card-multi".into(),
            turn_index: 0,
            endpoint: "/v1/chat/completions".into(),
            output: None,
            sampling: None,
            adapter_id: None,
            request: json!({"messages": [{"role": "user", "content": "hi"}]}),
            response: ResponseMetrics {
                prompt_tokens: 4,
                completion_tokens: 2,
                ttft_ms: 1,
                total_ms: 3,
                queue_ms: 0,
                prefill_ms: 1,
                decode_ms: 2,
                finish_reason: "stop".into(),
                status_code: 200,
                generation_finish_reason: None,
                delivery_status: None,
                reuse: None,
            sched: None,
                ..ResponseMetrics::default()
            },
        };
        let mut valid_line = serde_json::to_vec(&valid_entry.to_json()).unwrap();
        valid_line.push(b'\n');
        let clean_len = valid_line.len() as u64;

        // Case 1: valid line followed by corrupt line and trailing blank lines.
        let mut raw = valid_line.clone();
        raw.extend_from_slice(b"{\"schema_version\":1,\"broken\n\n\n");
        fs::write(&path, &raw).unwrap();
        assert_eq!(repair_torn_jsonl_file(&path).unwrap(), clean_len);
        assert_eq!(parse_jsonl(&fs::read_to_string(&path).unwrap()).unwrap().len(), 1);

        // Case 2: valid line followed by two corrupt lines (last unterminated).
        let mut raw2 = valid_line;
        raw2.extend_from_slice(b"not-json\n{\"schema_version\":1,\"truncated");
        fs::write(&path, &raw2).unwrap();
        assert_eq!(repair_torn_jsonl_file(&path).unwrap(), clean_len);
        assert_eq!(parse_jsonl(&fs::read_to_string(&path).unwrap()).unwrap().len(), 1);

        // Case 3: only corrupt/blank lines -> truncates cleanly to 0 bytes.
        fs::write(&path, b"corrupt1\n\ncorrupt2\n").unwrap();
        assert_eq!(repair_torn_jsonl_file(&path).unwrap(), 0);
        assert!(parse_jsonl(&fs::read_to_string(&path).unwrap()).unwrap().is_empty());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn recorder_rotates_numbered_segments_and_retains_all_days() {
        assert!(RecordFamily::Cards.owns("cards-20261124.jsonl"));
        assert!(RecordFamily::Cards.owns("cards-20261124.jsonl.1"));
        assert!(RecordFamily::Cards.owns("cards-20261124.jsonl.2"));
        assert!(RecordFamily::Cards.owns("cards-20261124.jsonl.25"));
        assert!(!RecordFamily::Cards.owns("cards-20261124.jsonl.0"));
        assert!(!RecordFamily::Cards.owns("cards-20261124.jsonl.01"));
        assert!(!RecordFamily::Cards.owns("cards-20261124.jsonl.abc"));
        assert!(!RecordFamily::Cards.owns("metrics-20261124.jsonl.2"));
        assert!(RecordFamily::Metrics.owns("metrics-20261124.jsonl.3"));

        let dir = temp_dir("rotate");
        let _ = fs::remove_dir_all(&dir);
        let max_bytes = 900u64;
        let day1 = 1_795_543_200_000u64; // 2026-11-24
        let day2 = day1 + 86_400_000;
        let day3 = day2 + 86_400_000;
        let mk = |ts: u64, turn: u64| RecordEntry {
            schema_version: SCHEMA_VERSION,
            recorded_at_ms: ts,
            card_id: "card-rot".into(),
            turn_index: turn,
            endpoint: "/v1/chat/completions".into(),
            output: None,
            sampling: None,
            adapter_id: None,
            request: json!({"messages": [{"role": "user", "content": format!("rotation payload turn {turn} with padding text")}]}),
            response: ResponseMetrics {
                prompt_tokens: 20,
                completion_tokens: 10,
                ttft_ms: 5,
                total_ms: 25,
                queue_ms: 0,
                prefill_ms: 0,
                decode_ms: 0,
                finish_reason: "stop".into(),
                status_code: 200,
                generation_finish_reason: None,
                delivery_status: None,
                reuse: None,
                sched: None,
                ..ResponseMetrics::default()
            },
        };
        let stats = {
            let rec = Recorder::with_options(dir.clone(), 64, max_bytes);
            let s = rec.stats.clone();
            for i in 0..20u64 {
                assert!(rec.record(mk(day1 + i, i)));
            }
            drop(rec);
            s
        };
        assert_eq!(stats.write_errors.load(Ordering::Relaxed), 0);
        assert_eq!(stats.written.load(Ordering::Relaxed), 20);
        let day1_rotations = stats.rotations.load(Ordering::Relaxed);
        assert!(day1_rotations >= 3, "expected >= 3 numbered rotations on day 1, got {day1_rotations}");

        let active = dir.join("cards-20261124.jsonl");
        let seg1 = dir.join("cards-20261124.jsonl.1");
        let seg2 = dir.join("cards-20261124.jsonl.2");
        let seg3 = dir.join("cards-20261124.jsonl.3");
        assert!(active.exists() && seg1.exists() && seg2.exists() && seg3.exists(), "must retain numbered .1, .2, .3 segments plus active .jsonl");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            for p in [&active, &seg1, &seg2, &seg3] {
                assert_eq!(fs::metadata(p).unwrap().permissions().mode() & 0o777, 0o600);
            }
        }

        let collect_turns = || -> Vec<u64> {
            let mut turns = Vec::new();
            let mut paths: Vec<_> = fs::read_dir(&dir)
                .unwrap()
                .filter_map(|e| e.ok())
                .filter(|e| RecordFamily::Cards.owns(&e.file_name().to_string_lossy()))
                .map(|e| e.path())
                .collect();
            paths.sort();
            for p in paths {
                let entries = parse_jsonl(&fs::read_to_string(&p).unwrap()).unwrap();
                turns.extend(entries.into_iter().map(|e| e.turn_index));
            }
            turns.sort_unstable();
            turns
        };
        assert_eq!(collect_turns(), (0..20u64).collect::<Vec<_>>(), "zero Day 1 records may be overwritten on rotation");

        // Advance across days and verify zero files or rows are ever pruned/deleted.
        {
            let rec = Recorder::with_options(dir.clone(), 64, max_bytes);
            for i in 0..8u64 {
                assert!(rec.record(mk(day2 + i, 100 + i)));
            }
            for i in 0..8u64 {
                assert!(rec.record(mk(day3 + i, 200 + i)));
            }
        }
        assert!(dir.join("cards-20261124.jsonl").exists() && seg1.exists() && seg2.exists(), "oldest day segments must never be deleted");
        assert!(dir.join("cards-20261125.jsonl").exists(), "day 2 must remain");
        assert!(dir.join("cards-20261126.jsonl").exists(), "day 3 must remain");
        let mut expected_all: Vec<u64> = (0..20u64).collect();
        expected_all.extend(100..108u64);
        expected_all.extend(200..208u64);
        assert_eq!(collect_turns(), expected_all, "all 36 records across all 3 days must be preserved");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn recorder_counts_unwritable_output_file_errors_without_panicking() {
        let timestamp = 1_795_543_200_000;
        let dir = temp_dir("blocked-output");
        let _ = fs::remove_dir_all(&dir);
        // Opening a directory for append fails independently of the test runner's UID.
        fs::create_dir_all(dir.join(format!("cards-{}.jsonl", yyyymmdd_utc(timestamp)))).unwrap();

        let rec = Recorder::with_options(dir.clone(), 16, DEFAULT_MAX_FILE_BYTES);
        let stats = rec.stats.clone();
        for i in 0..4u64 {
            assert!(rec.record(RecordEntry {
                schema_version: SCHEMA_VERSION,
                recorded_at_ms: timestamp + i,
                card_id: "card-blocked".into(),
                turn_index: i,
                endpoint: "/v1/chat/completions".into(),
                output: None,
                sampling: None,
                adapter_id: None,
                request: json!({"messages": [{"role": "user", "content": "hi"}]}),
                response: ResponseMetrics {
                    prompt_tokens: 1,
                    completion_tokens: 1,
                    ttft_ms: 1,
                    total_ms: 1,
                    queue_ms: 0,
                    prefill_ms: 0,
                    decode_ms: 0,
                    finish_reason: "stop".into(),
                    status_code: 200,
                    generation_finish_reason: None,
                    delivery_status: None,
                    reuse: None,
            sched: None,
                ..ResponseMetrics::default()
                },
            }));
        }
        drop(rec);
        let _ = fs::remove_dir_all(&dir);
        assert_eq!(stats.written.load(Ordering::Relaxed), 0);
        assert_eq!(stats.write_errors.load(Ordering::Relaxed), 4);
    }

    #[test]
    fn metrics_family_writes_its_own_0600_files_and_leaves_cards_alone() {
        let dir = temp_dir("metrics-family");
        let _ = fs::remove_dir_all(&dir);
        let day1 = 1_795_543_200_000u64; // 2026-11-24
        fs::create_dir_all(&dir).unwrap();
        let cards = dir.join("cards-20261120.jsonl");
        fs::write(&cards, "{\"not\": \"a card\"}\n").unwrap();
        // A torn tail from a killed writer is cut back to the last whole line before appending.
        let metrics_day1 = dir.join("metrics-20261124.jsonl");
        fs::write(&metrics_day1, "{\"sample_seq\":0}\n{\"sample_se").unwrap();
        {
            let rec = Recorder::metrics(dir.clone(), 64, 200);
            for i in 0..12u64 {
                assert!(rec.record_value(day1 + i, &json!({"sample_seq": i + 1, "pad": 1_000_000_000u64})));
            }
        }
        let lines: Vec<Value> = fs::read_to_string(&metrics_day1)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert!(!lines.is_empty());
        assert!(dir.join("metrics-20261124.jsonl.1").exists(), "metrics rotate like cards");
        assert_eq!(fs::read_to_string(&cards).unwrap(), "{\"not\": \"a card\"}\n", "cards files are not touched");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(fs::metadata(&metrics_day1).unwrap().permissions().mode() & 0o777, 0o600);
            assert_eq!(fs::metadata(&dir).unwrap().permissions().mode() & 0o777, 0o700);
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn sanitize_client_request_id_accepts_printable_ascii_and_rejects_invalid_inputs() {
        assert_eq!(sanitize_client_request_id(None), None);
        assert_eq!(sanitize_client_request_id(Some("")), None);
        assert_eq!(sanitize_client_request_id(Some("   ")), None);
        assert_eq!(
            sanitize_client_request_id(Some("  0123456789abcdef0123456789abcdef  ")),
            Some("0123456789abcdef0123456789abcdef".into())
        );
        assert_eq!(sanitize_client_request_id(Some("req 123")), Some("req 123".into()));
        let max_128 = "a".repeat(128);
        assert_eq!(sanitize_client_request_id(Some(&max_128)), Some(max_128.clone()));
        assert_eq!(sanitize_client_request_id(Some(&"a".repeat(129))), None);
        for bad in ["abc\n", "abc\r", "abc\t", "\t", "abc\0", "abc\x07", "abc\x7f", "café", "\u{00A0}abc"] {
            assert_eq!(sanitize_client_request_id(Some(bad)), None, "must reject {bad:?}");
        }

        let m = ResponseMetrics {
            prompt_tokens: 10,
            completion_tokens: 4,
            ttft_ms: 2,
            total_ms: 8,
            finish_reason: "stop".into(),
            status_code: 200,
            client_request_id: Some(max_128.clone()),
            headers_sent: Some(true),
            ..ResponseMetrics::default()
        };
        let v = m.to_json();
        assert_eq!(v["client_request_id"].as_str(), Some(max_128.as_str()));
        assert_eq!(v["headers_sent"].as_bool(), Some(true));
        assert_eq!(ResponseMetrics::from_json(&v).unwrap(), m);
    }

    #[test]
    fn eot_and_tool_call_counters_round_trip_and_stay_absent_when_unset() {
        let m = ResponseMetrics {
            finish_reason: "stop".into(),
            status_code: 200,
            eot_masked_opportunities: Some(5),
            eot_masked_opportunities_greedy: Some(2),
            eot_masked_opportunities_sampled: Some(3),
            eot_selected_or_emitted: Some(0),
            tool_call_parse_fallback: Some(1),
            tool_call_dropped_at_length: Some(1),
            ..ResponseMetrics::default()
        };
        let v = m.to_json();
        assert_eq!(v["eot_masked_opportunities"], 5);
        assert_eq!(v["eot_selected_or_emitted"], 0);
        assert_eq!(ResponseMetrics::from_json(&v).unwrap(), m);
        let bare = ResponseMetrics { finish_reason: "stop".into(), status_code: 200, ..ResponseMetrics::default() };
        let v = bare.to_json();
        assert!(v.get("eot_selected_or_emitted").is_none() && v.get("tool_call_parse_fallback").is_none());
        assert_eq!(ResponseMetrics::from_json(&v).unwrap(), bare);
        let mut bad = m.to_json();
        bad["tool_call_dropped_at_length"] = json!("one");
        assert!(ResponseMetrics::from_json(&bad).is_err());
    }

    #[test]
    fn finish_drains_queued_cards_to_disk_without_dropping_recorder() {
        let dir = temp_dir("finish-drain");
        let _ = fs::remove_dir_all(&dir);
        let rec = Recorder::new(dir.clone());
        let ts = 1_775_653_200_000u64;
        for turn in 0..16u64 {
            let entry = RecordEntry {
                schema_version: SCHEMA_VERSION,
                recorded_at_ms: ts,
                card_id: "card-finish".into(),
                turn_index: turn,
                endpoint: "/v1/chat/completions".into(),
                output: None,
                sampling: None,
                adapter_id: None,
                request: json!({"messages": [{"role": "user", "content": format!("turn-{turn}")}]}),
                response: ResponseMetrics {
                    prompt_tokens: 8,
                    completion_tokens: 2,
                    ttft_ms: 1,
                    total_ms: 3,
                    finish_reason: "stop".into(),
                    status_code: 200,
                    ..ResponseMetrics::default()
                },
            };
            assert!(rec.record(entry));
        }
        rec.finish(std::time::Duration::from_secs(2));
        assert_eq!(rec.queued_bytes(), 0, "Recorder::finish must drain all queued bytes before returning");
        assert_eq!(rec.written_count(), 16, "Recorder::finish must complete all disk writes before returning");
        assert_eq!(rec.dropped_count(), 0);
        assert_eq!(rec.write_error_count(), 0);
        let path = dir.join(format!("cards-{}.jsonl", yyyymmdd_utc(ts)));
        let entries = parse_jsonl(&fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(entries.len(), 16);
        drop(rec);
        let _ = fs::remove_dir_all(&dir);
    }
}
