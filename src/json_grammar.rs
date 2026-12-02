//! Byte-level RFC 8259 JSON pushdown grammar mask for constrained tool-call sampling.
//!
//! Tracks active tool-call spans (`<|message_model|><header><|content_invoke_tool_json|> ... <|end_message|>`)
//! per serving lane and masks out any vocabulary token whose UTF-8 bytes would make the partial JSON
//! syntactically or schema-structurally invalid, or that would emit `<|end_message|>` before the root
//! JSON object `{...}` is balanced and complete.

use crate::tokenizer::Tokenizer;
use serde_json::Value;
use std::sync::Arc;

const MAX_DEPTH_CAP: usize = 32;
/// Compiled object schemas per request: each tool takes a wrapper, its arguments and one per nested
/// object property, so an agent's 40-odd tools need well over 64. Indices are `u16`.
const MAX_SCHEMAS: usize = 4096;
/// One fixed string per tool name.
const MAX_FIXED_STRINGS: usize = 1024;
const MAX_SCHEMA_PROPS: usize = 64;
const NO_SCHEMA: u16 = u16::MAX;
const NO_FIXED_STR: u16 = u16::MAX;

/// Configurable structural bounds so adversarial logit distributions cannot hold open
/// unbounded containers, strings, or structural whitespace runs indefinitely while real
/// tool calls retain generous limits (including multi-space pretty-printed JSON).
#[derive(Clone, Copy, Debug)]
pub struct GrammarLimits {
    pub max_depth: u8,
    pub max_container_items: u16,
    pub max_string_bytes: u32,
    pub max_ws_run: u8,
}

impl GrammarLimits {
    pub const DEFAULT: Self = Self {
        max_depth: 28,
        max_container_items: 1024,
        max_string_bytes: 256 * 1024,
        max_ws_run: 64,
    };

    #[cfg(test)]
    pub const fn adversarial_test() -> Self {
        Self {
            max_depth: 8,
            max_container_items: 8,
            max_string_bytes: 48,
            max_ws_run: 4,
        }
    }
}

impl Default for GrammarLimits {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Contiguous precomputed vocabulary byte lookup table (zero per-step heap allocations),
/// plus startup token-class bitsets that resolve common JSON grammar states in O(1).
pub struct VocabBytes {
    data: Vec<u8>,
    offsets: Vec<u32>,
    special_bits: Vec<u64>,
    /// Non-special, non-empty tokens whose bytes are all RFC 8259 JSON whitespace.
    json_ws_bits: Vec<u64>,
    /// Non-special, non-empty tokens for which every byte returns `StrStep::Continue`
    /// starting from `StrSubState::new()` (no closing `"`, no unescaped control byte,
    /// no invalid UTF-8 or escape sequence).
    str_interior_bits: Vec<u64>,
    /// Non-special, non-empty tokens that hit `StrStep::Invalid` before `StrStep::Closed`
    /// starting from `StrSubState::new()`.
    str_invalid_fresh_bits: Vec<u64>,
    vocab_len: usize,
}

impl VocabBytes {
    pub fn from_tokenizer(tk: &Tokenizer) -> Self {
        let n = tk.vocab_len();
        let mut total_bytes = 0usize;
        for id in 0..n {
            if !tk.is_special(id as u32) {
                total_bytes += tk.decode_bytes(id as u32).len();
            }
        }
        Self::build_from_iter(n, total_bytes, |id| {
            if tk.is_special(id as u32) {
                None
            } else {
                Some(tk.decode_bytes(id as u32))
            }
        })
    }

    fn build_from_iter<F>(n: usize, total_bytes: usize, mut get_bytes: F) -> Self
    where
        F: FnMut(usize) -> Option<Vec<u8>>,
    {
        let words = n.div_ceil(64);
        let mut data = Vec::with_capacity(total_bytes);
        let mut offsets = Vec::with_capacity(n + 1);
        let mut special_bits = vec![0u64; words];
        let mut json_ws_bits = vec![0u64; words];
        let mut str_interior_bits = vec![0u64; words];
        let mut str_invalid_fresh_bits = vec![0u64; words];
        for id in 0..n {
            offsets.push(data.len() as u32);
            let word = id / 64;
            let bit = 1u64 << (id % 64);
            match get_bytes(id) {
                None => {
                    special_bits[word] |= bit;
                }
                Some(bytes) => {
                    if !bytes.is_empty() {
                        if bytes.iter().all(|&b| is_json_ws(b)) {
                            json_ws_bits[word] |= bit;
                        }
                        let mut ss = StrSubState::new();
                        let mut all_continue = true;
                        let mut invalid_before_close = false;
                        for &b in &bytes {
                            match ss.step(b, u32::MAX) {
                                StrStep::Continue => {}
                                StrStep::Closed => {
                                    all_continue = false;
                                    break;
                                }
                                StrStep::Invalid => {
                                    all_continue = false;
                                    invalid_before_close = true;
                                    break;
                                }
                            }
                        }
                        if all_continue {
                            str_interior_bits[word] |= bit;
                        } else if invalid_before_close {
                            str_invalid_fresh_bits[word] |= bit;
                        }
                    }
                    data.extend_from_slice(&bytes);
                }
            }
        }
        offsets.push(data.len() as u32);
        Self {
            data,
            offsets,
            special_bits,
            json_ws_bits,
            str_interior_bits,
            str_invalid_fresh_bits,
            vocab_len: n,
        }
    }

    #[cfg(test)]
    pub(crate) fn from_test_entries(entries: &[Option<&[u8]>]) -> Self {
        let total_bytes: usize = entries.iter().filter_map(|e| e.map(|b| b.len())).sum();
        Self::build_from_iter(entries.len(), total_bytes, |id| {
            entries[id].map(|b| b.to_vec())
        })
    }

    #[inline]
    pub fn is_special(&self, id: u32) -> bool {
        let idx = id as usize;
        if idx >= self.vocab_len {
            return true;
        }
        (self.special_bits[idx / 64] & (1u64 << (idx % 64))) != 0
    }

    #[inline]
    fn bit_set(bits: &[u64], id: u32, vocab_len: usize) -> bool {
        let idx = id as usize;
        idx < vocab_len && (bits[idx / 64] & (1u64 << (idx % 64))) != 0
    }

    /// True iff `id` is a non-special, non-empty token consisting solely of JSON whitespace.
    #[inline]
    pub fn is_json_ws_token(&self, id: u32) -> bool {
        Self::bit_set(&self.json_ws_bits, id, self.vocab_len)
    }

    /// True iff `id` is a non-special, non-empty token that stays inside a free JSON string
    /// (never closing or erroring) when started at a clean byte/escape boundary.
    #[inline]
    pub fn is_str_interior(&self, id: u32) -> bool {
        Self::bit_set(&self.str_interior_bits, id, self.vocab_len)
    }

    /// True iff `id` is a non-special, non-empty token that always fails free-string validation
    /// before closing when started at a clean byte/escape boundary.
    #[inline]
    pub fn is_str_invalid_fresh(&self, id: u32) -> bool {
        Self::bit_set(&self.str_invalid_fresh_bits, id, self.vocab_len)
    }

    /// Non-special vocabulary token bytes, or `None` for special / out-of-range IDs.
    #[inline]
    pub fn non_special_bytes(&self, id: u32) -> Option<&[u8]> {
        let idx = id as usize;
        if idx >= self.vocab_len || self.is_special(id) {
            return None;
        }
        let s = self.offsets[idx] as usize;
        let e = self.offsets[idx + 1] as usize;
        Some(&self.data[s..e])
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TypeMask(u8);

impl TypeMask {
    const OBJ: Self = Self(1 << 0);
    const ARR: Self = Self(1 << 1);
    const STR: Self = Self(1 << 2);
    const NUM: Self = Self(1 << 3);
    const INT: Self = Self(1 << 4);
    const BOOL: Self = Self(1 << 5);
    const NULL: Self = Self(1 << 6);
    const CONTAINERS: Self = Self((1 << 0) | (1 << 1));
    const ANY: Self = Self((1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 5) | (1 << 6));

    #[inline]
    const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }

    #[inline]
    const fn bitor(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[inline]
    const fn without_containers_if_possible(self) -> Self {
        let prims = self.0 & !Self::CONTAINERS.0;
        if prims != 0 {
            Self(prims)
        } else {
            self
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PropValueSpec {
    mask: TypeMask,
    nested_schema: u16,
    fixed_str: u16,
}

impl PropValueSpec {
    const fn any() -> Self {
        Self {
            mask: TypeMask::ANY,
            nested_schema: NO_SCHEMA,
            fixed_str: NO_FIXED_STR,
        }
    }

    const fn object(nested_schema: u16) -> Self {
        Self {
            mask: TypeMask::OBJ,
            nested_schema,
            fixed_str: NO_FIXED_STR,
        }
    }

    const fn fixed_string(fixed_str: u16) -> Self {
        Self {
            mask: TypeMask::STR,
            nested_schema: NO_SCHEMA,
            fixed_str,
        }
    }
}

#[derive(Clone, Debug)]
struct PropSpec {
    escaped: Vec<u8>,
    spec: PropValueSpec,
}

#[derive(Clone, Debug)]
struct ObjectSchema {
    props: Vec<PropSpec>,
    required_mask: u64,
    allow_additional: bool,
}

impl ObjectSchema {
    #[inline]
    fn all_props_mask(&self) -> u64 {
        let n = self.props.len().min(MAX_SCHEMA_PROPS);
        if n == 64 {
            u64::MAX
        } else {
            (1u64 << n) - 1
        }
    }

    #[inline]
    fn required_satisfied(&self, seen_mask: u64) -> bool {
        (seen_mask & self.required_mask) == self.required_mask
    }

    #[inline]
    fn unseen_mask(&self, seen_mask: u64) -> u64 {
        self.all_props_mask() & !seen_mask
    }

    #[inline]
    fn can_add_more_keys(&self, seen_mask: u64) -> bool {
        self.allow_additional || self.unseen_mask(seen_mask) != 0
    }
}

/// Immutable arena of compiled object schemas and fixed string literals for a request.
#[derive(Clone, Debug, Default)]
pub struct SchemaArena {
    schemas: Vec<ObjectSchema>,
    fixed_strings: Vec<Vec<u8>>,
}

fn json_escaped_inner(s: &str) -> Vec<u8> {
    let quoted = serde_json::to_string(s).expect("JSON string serialization");
    quoted.as_bytes()[1..quoted.len() - 1].to_vec()
}

impl SchemaArena {
    fn intern_fixed_str(&mut self, s: &str) -> u16 {
        if self.fixed_strings.len() >= MAX_FIXED_STRINGS {
            return NO_FIXED_STR;
        }
        let esc = json_escaped_inner(s);
        if let Some(pos) = self.fixed_strings.iter().position(|x| x == &esc) {
            return pos as u16;
        }
        let idx = self.fixed_strings.len() as u16;
        self.fixed_strings.push(esc);
        idx
    }

    fn compile_prop_value(&mut self, schema: &Value, depth: usize) -> PropValueSpec {
        let Some(obj) = schema.as_object() else {
            return PropValueSpec::any();
        };
        // Schemas using combinators (`anyOf`, `oneOf`, `allOf`, `$ref`, untyped `enum`) remain permissive
        // unless an explicit JSON `"type"` is declared.
        let Some(ty_val) = obj.get("type") else {
            if obj.contains_key("properties") || obj.contains_key("required") {
                let nested = if depth < 6 {
                    self.compile_object_schema(schema, depth + 1)
                } else {
                    NO_SCHEMA
                };
                return PropValueSpec::object(nested);
            }
            return PropValueSpec::any();
        };
        let parse_one = |name: &str| -> Option<TypeMask> {
            match name {
                "object" => Some(TypeMask::OBJ),
                "array" => Some(TypeMask::ARR),
                "string" => Some(TypeMask::STR),
                "number" => Some(TypeMask::NUM),
                "integer" => Some(TypeMask::INT),
                "boolean" => Some(TypeMask::BOOL),
                "null" => Some(TypeMask::NULL),
                _ => None,
            }
        };
        let mut mask = TypeMask(0);
        match ty_val {
            Value::String(s) => {
                let Some(m) = parse_one(s) else {
                    return PropValueSpec::any();
                };
                mask = m;
            }
            Value::Array(items) => {
                for item in items {
                    let Some(s) = item.as_str().and_then(parse_one) else {
                        return PropValueSpec::any();
                    };
                    mask = mask.bitor(s);
                }
                if mask.0 == 0 {
                    return PropValueSpec::any();
                }
            }
            _ => return PropValueSpec::any(),
        }
        let nested_schema = if mask.contains(TypeMask::OBJ) && depth < 6 {
            self.compile_object_schema(schema, depth + 1)
        } else {
            NO_SCHEMA
        };
        PropValueSpec {
            mask,
            nested_schema,
            fixed_str: NO_FIXED_STR,
        }
    }

    pub fn compile_object_schema(&mut self, schema: &Value, depth: usize) -> u16 {
        if self.schemas.len() >= MAX_SCHEMAS {
            return NO_SCHEMA;
        }
        let Some(obj) = schema.as_object() else {
            return NO_SCHEMA;
        };
        let allow_additional = !matches!(obj.get("additionalProperties"), Some(Value::Bool(false)));
        let mut prop_names: Vec<String> = Vec::new();
        let mut required_names: Vec<String> = Vec::new();
        if let Some(req_arr) = obj.get("required").and_then(Value::as_array) {
            for r in req_arr {
                if let Some(name) = r.as_str() {
                    if !required_names.iter().any(|x| x == name) && required_names.len() < MAX_SCHEMA_PROPS {
                        required_names.push(name.to_owned());
                    }
                    if !prop_names.iter().any(|x| x == name) && prop_names.len() < MAX_SCHEMA_PROPS {
                        prop_names.push(name.to_owned());
                    }
                }
            }
        }
        let props_map = obj.get("properties").and_then(Value::as_object);
        if let Some(pm) = props_map {
            for k in pm.keys() {
                if !prop_names.iter().any(|x| x == k) && prop_names.len() < MAX_SCHEMA_PROPS {
                    prop_names.push(k.clone());
                }
            }
        }
        if prop_names.is_empty() && allow_additional {
            return NO_SCHEMA;
        }
        let mut props = Vec::with_capacity(prop_names.len());
        let mut required_mask = 0u64;
        for (idx, name) in prop_names.iter().enumerate() {
            let spec = props_map
                .and_then(|pm| pm.get(name))
                .map(|sub| self.compile_prop_value(sub, depth))
                .unwrap_or_else(PropValueSpec::any);
            if required_names.iter().any(|r| r == name) {
                required_mask |= 1u64 << idx;
            }
            props.push(PropSpec {
                escaped: json_escaped_inner(name),
                spec,
            });
        }
        if self.schemas.len() >= MAX_SCHEMAS {
            return NO_SCHEMA;
        }
        let id = self.schemas.len() as u16;
        self.schemas.push(ObjectSchema {
            props,
            required_mask,
            allow_additional,
        });
        id
    }

    fn build_tool_wrapper_schema(&mut self, fixed_tool_name: Option<&str>, args_schema: u16) -> u16 {
        let name_spec = match fixed_tool_name.filter(|s| !s.is_empty()) {
            Some(name) => {
                let fs = self.intern_fixed_str(name);
                if fs != NO_FIXED_STR {
                    PropValueSpec::fixed_string(fs)
                } else {
                    PropValueSpec {
                        mask: TypeMask::STR,
                        nested_schema: NO_SCHEMA,
                        fixed_str: NO_FIXED_STR,
                    }
                }
            }
            None => PropValueSpec {
                mask: TypeMask::STR,
                nested_schema: NO_SCHEMA,
                fixed_str: NO_FIXED_STR,
            },
        };
        let args_spec = PropValueSpec::object(args_schema);
        let props = vec![
            PropSpec {
                escaped: b"name".to_vec(),
                spec: name_spec,
            },
            PropSpec {
                escaped: b"args".to_vec(),
                spec: args_spec,
            },
        ];
        // `parse_tool_call` in `src/serve/reply.rs` requires `"args"` to be a JSON object and reads
        // optional `"name"` (falling back to the header name when omitted).
        let id = self.schemas.len() as u16;
        self.schemas.push(ObjectSchema {
            props,
            required_mask: 1u64 << 1,
            allow_additional: false,
        });
        id
    }
}

#[derive(Clone, Debug)]
struct ToolEntry {
    name: String,
    wrapper_schema: u16,
}

/// Pre-compiled request tool catalog shared via `Arc` on `Job`.
#[derive(Clone, Debug)]
pub struct ToolCatalog {
    arena: SchemaArena,
    tools: Vec<ToolEntry>,
    fallback_wrapper_schema: u16,
}

impl ToolCatalog {
    /// Extract tool definitions from either OpenAI `/v1/chat/completions` (`tools[].function.{name, parameters}`)
    /// or Anthropic `/v1/messages` (`tools[].{name, input_schema}`). Returns `None` when no tools are present.
    pub fn from_request(req: &Value) -> Option<Arc<Self>> {
        let arr = req.get("tools")?.as_array()?;
        if arr.is_empty() {
            return None;
        }
        let mut arena = SchemaArena::default();
        let mut raw_tools: Vec<(String, Option<&Value>)> = Vec::new();
        for item in arr {
            if let Some(func) = item.get("function").and_then(Value::as_object) {
                if let Some(name) = func.get("name").and_then(Value::as_str).filter(|s| !s.is_empty()) {
                    raw_tools.push((name.to_owned(), func.get("parameters")));
                    continue;
                }
            }
            if let Some(obj) = item.as_object() {
                if let Some(name) = obj.get("name").and_then(Value::as_str).filter(|s| !s.is_empty()) {
                    raw_tools.push((name.to_owned(), obj.get("input_schema").or_else(|| obj.get("parameters"))));
                }
            }
        }
        let mut tools = Vec::with_capacity(raw_tools.len());
        for (name, params) in raw_tools {
            if arena.schemas.len() + 2 >= MAX_SCHEMAS {
                break;
            }
            let args_schema = params
                .map(|p| arena.compile_object_schema(p, 0))
                .unwrap_or(NO_SCHEMA);
            let wrapper_schema = arena.build_tool_wrapper_schema(Some(&name), args_schema);
            tools.push(ToolEntry {
                name,
                wrapper_schema,
            });
        }
        let fallback_wrapper_schema = if tools.len() == 1 {
            tools[0].wrapper_schema
        } else {
            arena.build_tool_wrapper_schema(None, NO_SCHEMA)
        };
        Some(Arc::new(Self {
            arena,
            tools,
            fallback_wrapper_schema,
        }))
    }
}

#[inline]
fn is_json_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r')
}

#[inline]
fn hex_nibble(b: u8) -> Option<u16> {
    match b {
        b'0'..=b'9' => Some((b - b'0') as u16),
        b'a'..=b'f' => Some((b - b'a' + 10) as u16),
        b'A'..=b'F' => Some((b - b'A' + 10) as u16),
        _ => None,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EscState {
    None,
    Backslash,
    Hex { digits: u8, val: u16, after_high: bool },
    NeedLowBackslash,
    NeedLowU,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct StrSubState {
    utf8_need: u8,
    utf8_first_min: u8,
    utf8_first_max: u8,
    esc: EscState,
    byte_len: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StrStep {
    Continue,
    Closed,
    Invalid,
}

impl StrSubState {
    const fn new() -> Self {
        Self {
            utf8_need: 0,
            utf8_first_min: 0x80,
            utf8_first_max: 0xBF,
            esc: EscState::None,
            byte_len: 0,
        }
    }

    #[inline]
    fn step(&mut self, b: u8, max_bytes: u32) -> StrStep {
        if self.utf8_need > 0 {
            if b < self.utf8_first_min || b > self.utf8_first_max {
                return StrStep::Invalid;
            }
            self.utf8_need -= 1;
            self.utf8_first_min = 0x80;
            self.utf8_first_max = 0xBF;
            self.byte_len = self.byte_len.saturating_add(1);
            return StrStep::Continue;
        }

        match self.esc {
            EscState::None => {
                if b == b'"' {
                    return StrStep::Closed;
                }
                if self.byte_len >= max_bytes {
                    return StrStep::Invalid;
                }
                if b == b'\\' {
                    self.esc = EscState::Backslash;
                    self.byte_len = self.byte_len.saturating_add(1);
                    return StrStep::Continue;
                }
                if b < 0x20 {
                    // Unescaped U+0000..=U+001F control characters are forbidden by RFC 8259 §7.
                    return StrStep::Invalid;
                }
                if b < 0x80 {
                    self.byte_len = self.byte_len.saturating_add(1);
                    return StrStep::Continue;
                }
                // RFC 3629 multi-byte UTF-8 lead byte validation.
                match b {
                    0xC2..=0xDF => {
                        self.utf8_need = 1;
                        self.utf8_first_min = 0x80;
                        self.utf8_first_max = 0xBF;
                    }
                    0xE0 => {
                        self.utf8_need = 2;
                        self.utf8_first_min = 0xA0;
                        self.utf8_first_max = 0xBF;
                    }
                    0xE1..=0xEC | 0xEE..=0xEF => {
                        self.utf8_need = 2;
                        self.utf8_first_min = 0x80;
                        self.utf8_first_max = 0xBF;
                    }
                    0xED => {
                        // Exclude UTF-16 surrogates U+D800..=U+DFFF (ED A0..=BF).
                        self.utf8_need = 2;
                        self.utf8_first_min = 0x80;
                        self.utf8_first_max = 0x9F;
                    }
                    0xF0 => {
                        self.utf8_need = 3;
                        self.utf8_first_min = 0x90;
                        self.utf8_first_max = 0xBF;
                    }
                    0xF1..=0xF3 => {
                        self.utf8_need = 3;
                        self.utf8_first_min = 0x80;
                        self.utf8_first_max = 0xBF;
                    }
                    0xF4 => {
                        // Exclude > U+10FFFF (F4 90..=BF).
                        self.utf8_need = 3;
                        self.utf8_first_min = 0x80;
                        self.utf8_first_max = 0x8F;
                    }
                    _ => return StrStep::Invalid,
                }
                self.byte_len = self.byte_len.saturating_add(1);
                StrStep::Continue
            }
            EscState::Backslash => {
                self.byte_len = self.byte_len.saturating_add(1);
                match b {
                    b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {
                        self.esc = EscState::None;
                        StrStep::Continue
                    }
                    b'u' => {
                        self.esc = EscState::Hex {
                            digits: 0,
                            val: 0,
                            after_high: false,
                        };
                        StrStep::Continue
                    }
                    _ => StrStep::Invalid,
                }
            }
            EscState::Hex {
                digits,
                val,
                after_high,
            } => {
                let Some(nib) = hex_nibble(b) else {
                    return StrStep::Invalid;
                };
                // Reject lone low surrogates (0xDC00..=0xDFFF when !after_high) and non-low
                // surrogates (outside 0xDC00..=0xDFFF when after_high) at the earliest hex digit
                // so no partial prefix ever reaches a dead end.
                if after_high {
                    if digits == 0 && nib != 0xD {
                        return StrStep::Invalid;
                    }
                    if digits == 1 && nib < 0xC {
                        return StrStep::Invalid;
                    }
                } else if digits == 1 && val == 0xD && nib >= 0xC {
                    return StrStep::Invalid;
                }
                let next_val = (val << 4) | nib;
                let next_digits = digits + 1;
                self.byte_len = self.byte_len.saturating_add(1);
                if next_digits == 4 {
                    if !after_high && (0xD800..=0xDBFF).contains(&next_val) {
                        self.esc = EscState::NeedLowBackslash;
                    } else {
                        self.esc = EscState::None;
                    }
                } else {
                    self.esc = EscState::Hex {
                        digits: next_digits,
                        val: next_val,
                        after_high,
                    };
                }
                StrStep::Continue
            }
            EscState::NeedLowBackslash => {
                if b != b'\\' {
                    return StrStep::Invalid;
                }
                self.byte_len = self.byte_len.saturating_add(1);
                self.esc = EscState::NeedLowU;
                StrStep::Continue
            }
            EscState::NeedLowU => {
                if b != b'u' {
                    return StrStep::Invalid;
                }
                self.byte_len = self.byte_len.saturating_add(1);
                self.esc = EscState::Hex {
                    digits: 0,
                    val: 0,
                    after_high: true,
                };
                StrStep::Continue
            }
        }
    }
}

/// Most integer digits a number may carry: 19 fit `u64` (and `i64` below 9.2e18), so serde_json
/// reads them back exactly rather than as a rounded `f64`.
const MAX_INT_DIGITS: u8 = 19;
/// Largest decimal magnitude a number may reach: with `m` integer digits and exponent `e`, the
/// value is below `10^(m + e)`, so `m + e <= 308` stays under `f64::MAX` (~1.8e308) and
/// serde_json parses it (it refuses an overflowing literal, which would make the call unparsed).
const MAX_DECIMAL_MAGNITUDE: u16 = 308;

/// `mag` is the count of integer digits (0 for a leading `0`), carried so the exponent can be bounded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NumStage {
    Sign,
    Zero,
    Int { digits: u8 },
    FracNeedDigit { mag: u8 },
    Frac { digits: u8, mag: u8 },
    ExpSignOrDigit { mag: u8 },
    ExpNeedDigit { mag: u8, neg: bool },
    Exp { digits: u8, val: u16, mag: u8, neg: bool },
}

impl NumStage {
    #[inline]
    fn is_complete(self) -> bool {
        matches!(
            self,
            Self::Zero | Self::Int { .. } | Self::Frac { .. } | Self::Exp { .. }
        )
    }

    /// The exponent after appending digit `d`, if the number stays parseable.
    #[inline]
    fn exp_digit(digits: u8, val: u16, mag: u8, neg: bool, d: u8) -> Option<Self> {
        if digits >= 4 {
            return None;
        }
        let next = val * 10 + u16::from(d);
        if !neg && u16::from(mag) + next > MAX_DECIMAL_MAGNITUDE {
            return None;
        }
        Some(Self::Exp { digits: digits + 1, val: next, mag, neg })
    }

    #[inline]
    fn step_digit_or_part(&mut self, b: u8, int_only: bool) -> bool {
        let next = match *self {
            Self::Sign => match b {
                // Disallow `-0` for `int_only` so Rust `serde_json` `i64`/`as_i64` consumers never receive float `-0.0`.
                b'0' if !int_only => Some(Self::Zero),
                b'1'..=b'9' => Some(Self::Int { digits: 1 }),
                _ => None,
            },
            Self::Zero => match b {
                _ if int_only => None,
                b'.' => Some(Self::FracNeedDigit { mag: 0 }),
                b'e' | b'E' => Some(Self::ExpSignOrDigit { mag: 0 }),
                _ => None,
            },
            Self::Int { digits } => match b {
                b'0'..=b'9' if digits < MAX_INT_DIGITS => Some(Self::Int { digits: digits + 1 }),
                b'.' if !int_only => Some(Self::FracNeedDigit { mag: digits }),
                b'e' | b'E' if !int_only => Some(Self::ExpSignOrDigit { mag: digits }),
                _ => None,
            },
            Self::FracNeedDigit { mag } => b.is_ascii_digit().then_some(Self::Frac { digits: 1, mag }),
            Self::Frac { digits, mag } => match b {
                b'0'..=b'9' if digits < 16 => Some(Self::Frac { digits: digits + 1, mag }),
                b'e' | b'E' => Some(Self::ExpSignOrDigit { mag }),
                _ => None,
            },
            Self::ExpSignOrDigit { mag } => match b {
                b'+' => Some(Self::ExpNeedDigit { mag, neg: false }),
                b'-' => Some(Self::ExpNeedDigit { mag, neg: true }),
                b'0'..=b'9' => Self::exp_digit(0, 0, mag, false, b - b'0'),
                _ => None,
            },
            Self::ExpNeedDigit { mag, neg } => {
                if b.is_ascii_digit() {
                    Self::exp_digit(0, 0, mag, neg, b - b'0')
                } else {
                    None
                }
            }
            Self::Exp { digits, val, mag, neg } => {
                if b.is_ascii_digit() {
                    Self::exp_digit(digits, val, mag, neg, b - b'0')
                } else {
                    None
                }
            }
        };
        match next {
            Some(stage) => {
                *self = stage;
                true
            }
            None => false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Frame {
    Empty,
    Obj {
        schema_idx: u16,
        seen_mask: u64,
        items: u16,
    },
    Arr {
        items: u16,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum KeyMode {
    Restricted {
        schema_idx: u16,
        cand_mask: u64,
        pos: u16,
    },
    Free {
        schema_idx: u16,
        cand_mask: u64,
        pos: u16,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StrMode {
    Free,
    Fixed { fixed_str: u16, pos: u16 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    BeforeRoot,
    ObjExpectKeyOrEnd,
    ObjExpectKey,
    InKey(KeyMode),
    ObjExpectColon(PropValueSpec),
    ExpectValue(PropValueSpec),
    ArrExpectValOrEnd,
    ArrExpectVal,
    InString(StrMode),
    InNumber { stage: NumStage, int_only: bool },
    InLit { target: [u8; 5], len: u8, pos: u8 },
    AfterValue,
    Complete,
}

#[derive(Clone, Copy, Debug)]
struct AutoState {
    phase: Phase,
    stack: [Frame; MAX_DEPTH_CAP],
    depth: u8,
    str_sub: StrSubState,
    root_schema: u16,
    ws_run: u8,
}

impl AutoState {
    fn new(root_schema: u16) -> Self {
        Self {
            phase: Phase::BeforeRoot,
            stack: [Frame::Empty; MAX_DEPTH_CAP],
            depth: 0,
            str_sub: StrSubState::new(),
            root_schema,
            ws_run: 0,
        }
    }

    #[inline]
    fn accept_ws(&mut self, limits: GrammarLimits) -> bool {
        if self.ws_run >= limits.max_ws_run {
            false
        } else {
            self.ws_run += 1;
            true
        }
    }

    #[inline]
    fn is_complete(&self) -> bool {
        matches!(self.phase, Phase::Complete)
    }

    #[inline]
    fn top(&self) -> Frame {
        self.stack[(self.depth - 1) as usize]
    }

    #[inline]
    fn top_mut(&mut self) -> &mut Frame {
        &mut self.stack[(self.depth - 1) as usize]
    }

    fn push_obj(&mut self, schema_idx: u16, arena: &SchemaArena) -> bool {
        if self.depth as usize >= MAX_DEPTH_CAP {
            return false;
        }
        self.stack[self.depth as usize] = Frame::Obj {
            schema_idx,
            seen_mask: 0,
            items: 0,
        };
        self.depth += 1;
        let has_req = schema_idx != NO_SCHEMA
            && !arena.schemas[schema_idx as usize].required_satisfied(0);
        self.phase = if has_req {
            Phase::ObjExpectKey
        } else {
            Phase::ObjExpectKeyOrEnd
        };
        true
    }

    fn push_arr(&mut self) -> bool {
        if self.depth as usize >= MAX_DEPTH_CAP {
            return false;
        }
        self.stack[self.depth as usize] = Frame::Arr { items: 0 };
        self.depth += 1;
        self.phase = Phase::ArrExpectValOrEnd;
        true
    }

    fn pop_container(&mut self) {
        self.depth -= 1;
        self.stack[self.depth as usize] = Frame::Empty;
        if self.depth == 0 {
            self.phase = Phase::Complete;
        } else {
            self.phase = Phase::AfterValue;
        }
    }

    fn begin_key(&mut self, arena: &SchemaArena) -> bool {
        let Frame::Obj {
            schema_idx,
            seen_mask,
            items,
        } = self.top()
        else {
            return false;
        };
        let next_items = items.saturating_add(1);
        *self.top_mut() = Frame::Obj {
            schema_idx,
            seen_mask,
            items: next_items,
        };
        self.str_sub = StrSubState::new();
        if schema_idx == NO_SCHEMA {
            self.phase = Phase::InKey(KeyMode::Free {
                schema_idx: NO_SCHEMA,
                cand_mask: 0,
                pos: 0,
            });
            return true;
        }
        let schema = &arena.schemas[schema_idx as usize];
        let unseen = schema.unseen_mask(seen_mask);
        if !schema.required_satisfied(seen_mask) || !schema.allow_additional {
            if unseen == 0 {
                return false;
            }
            self.phase = Phase::InKey(KeyMode::Restricted {
                schema_idx,
                cand_mask: unseen,
                pos: 0,
            });
            true
        } else {
            self.phase = Phase::InKey(KeyMode::Free {
                schema_idx,
                cand_mask: unseen,
                pos: 0,
            });
            true
        }
    }

    fn start_value(&mut self, b: u8, mut spec: PropValueSpec, arena: &SchemaArena, limits: GrammarLimits) -> bool {
        if is_json_ws(b) {
            return self.accept_ws(limits);
        }
        self.ws_run = 0;
        if self.depth >= limits.max_depth {
            spec.mask = spec.mask.without_containers_if_possible();
        }
        match b {
            b'{' if spec.mask.contains(TypeMask::OBJ) => self.push_obj(spec.nested_schema, arena),
            b'[' if spec.mask.contains(TypeMask::ARR) => self.push_arr(),
            b'"' if spec.mask.contains(TypeMask::STR) => {
                self.str_sub = StrSubState::new();
                if spec.fixed_str != NO_FIXED_STR {
                    self.phase = Phase::InString(StrMode::Fixed {
                        fixed_str: spec.fixed_str,
                        pos: 0,
                    });
                } else {
                    self.phase = Phase::InString(StrMode::Free);
                }
                true
            }
            b'-' if spec.mask.contains(TypeMask::NUM) || spec.mask.contains(TypeMask::INT) => {
                let int_only = !spec.mask.contains(TypeMask::NUM);
                self.phase = Phase::InNumber {
                    stage: NumStage::Sign,
                    int_only,
                };
                true
            }
            b'0' if spec.mask.contains(TypeMask::NUM) || spec.mask.contains(TypeMask::INT) => {
                let int_only = !spec.mask.contains(TypeMask::NUM);
                self.phase = Phase::InNumber {
                    stage: NumStage::Zero,
                    int_only,
                };
                true
            }
            b'1'..=b'9' if spec.mask.contains(TypeMask::NUM) || spec.mask.contains(TypeMask::INT) => {
                let int_only = !spec.mask.contains(TypeMask::NUM);
                self.phase = Phase::InNumber {
                    stage: NumStage::Int { digits: 1 },
                    int_only,
                };
                true
            }
            b't' if spec.mask.contains(TypeMask::BOOL) => {
                self.phase = Phase::InLit {
                    target: *b"true\0",
                    len: 4,
                    pos: 1,
                };
                true
            }
            b'f' if spec.mask.contains(TypeMask::BOOL) => {
                self.phase = Phase::InLit {
                    target: *b"false",
                    len: 5,
                    pos: 1,
                };
                true
            }
            b'n' if spec.mask.contains(TypeMask::NULL) => {
                self.phase = Phase::InLit {
                    target: *b"null\0",
                    len: 4,
                    pos: 1,
                };
                true
            }
            _ => false,
        }
    }

    fn step_after_value(&mut self, b: u8, arena: &SchemaArena, limits: GrammarLimits) -> bool {
        if is_json_ws(b) {
            return self.accept_ws(limits);
        }
        self.ws_run = 0;
        match self.top() {
            Frame::Obj {
                schema_idx,
                seen_mask,
                items,
            } => {
                let (req_ok, more_ok) = if schema_idx == NO_SCHEMA {
                    (true, items < limits.max_container_items)
                } else {
                    let s = &arena.schemas[schema_idx as usize];
                    let req_sat = s.required_satisfied(seen_mask);
                    let more = if !req_sat {
                        s.unseen_mask(seen_mask) != 0
                    } else {
                        items < limits.max_container_items && s.can_add_more_keys(seen_mask)
                    };
                    (req_sat, more)
                };
                match b {
                    b',' if more_ok => {
                        self.phase = Phase::ObjExpectKey;
                        true
                    }
                    b'}' if req_ok => {
                        self.pop_container();
                        true
                    }
                    _ => false,
                }
            }
            Frame::Arr { items } => match b {
                b',' if items < limits.max_container_items => {
                    self.phase = Phase::ArrExpectVal;
                    true
                }
                b']' => {
                    self.pop_container();
                    true
                }
                _ => false,
            },
            Frame::Empty => false,
        }
    }

    fn step_byte(&mut self, b: u8, arena: &SchemaArena, limits: GrammarLimits) -> bool {
        match self.phase {
            Phase::BeforeRoot => {
                if is_json_ws(b) {
                    return self.accept_ws(limits);
                }
                if b == b'{' {
                    self.ws_run = 0;
                    return self.push_obj(self.root_schema, arena);
                }
                false
            }
            Phase::ObjExpectKeyOrEnd => {
                if is_json_ws(b) {
                    return self.accept_ws(limits);
                }
                self.ws_run = 0;
                if b == b'}' {
                    let Frame::Obj {
                        schema_idx,
                        seen_mask,
                        ..
                    } = self.top()
                    else {
                        return false;
                    };
                    if schema_idx != NO_SCHEMA
                        && !arena.schemas[schema_idx as usize].required_satisfied(seen_mask)
                    {
                        return false;
                    }
                    self.pop_container();
                    return true;
                }
                if b == b'"' {
                    let can_key = match self.top() {
                        Frame::Obj {
                            schema_idx,
                            seen_mask,
                            items,
                        } => {
                            items < limits.max_container_items
                                && (schema_idx == NO_SCHEMA
                                    || arena.schemas[schema_idx as usize].can_add_more_keys(seen_mask))
                        }
                        _ => false,
                    };
                    return can_key && self.begin_key(arena);
                }
                false
            }
            Phase::ObjExpectKey => {
                if is_json_ws(b) {
                    return self.accept_ws(limits);
                }
                if b == b'"' {
                    self.ws_run = 0;
                    return self.begin_key(arena);
                }
                false
            }
            Phase::InKey(mode) => match mode {
                KeyMode::Restricted {
                    schema_idx,
                    cand_mask,
                    pos,
                } => {
                    let schema = &arena.schemas[schema_idx as usize];
                    let pos_usize = pos as usize;
                    if b == b'"' {
                        let mut matched_idx: Option<usize> = None;
                        let mut m = cand_mask;
                        while m != 0 {
                            let j = m.trailing_zeros() as usize;
                            m &= m - 1;
                            if schema.props[j].escaped.len() == pos_usize {
                                matched_idx = Some(j);
                                break;
                            }
                        }
                        if let Some(j) = matched_idx {
                            if let Frame::Obj { seen_mask, .. } = self.top_mut() {
                                *seen_mask |= 1u64 << j;
                            }
                            self.phase = Phase::ObjExpectColon(schema.props[j].spec);
                            return true;
                        }
                    }
                    let mut next_mask = 0u64;
                    let mut m = cand_mask;
                    while m != 0 {
                        let j = m.trailing_zeros() as usize;
                        m &= m - 1;
                        if schema.props[j].escaped.get(pos_usize) == Some(&b) {
                            next_mask |= 1u64 << j;
                        }
                    }
                    if next_mask == 0 || pos == u16::MAX {
                        return false;
                    }
                    self.phase = Phase::InKey(KeyMode::Restricted {
                        schema_idx,
                        cand_mask: next_mask,
                        pos: pos + 1,
                    });
                    true
                }
                KeyMode::Free {
                    schema_idx,
                    cand_mask,
                    pos,
                } => match self.str_sub.step(b, limits.max_string_bytes) {
                    StrStep::Invalid => false,
                    StrStep::Closed => {
                        let mut val_spec = PropValueSpec::any();
                        if schema_idx != NO_SCHEMA && cand_mask != 0 {
                            let schema = &arena.schemas[schema_idx as usize];
                            let pos_usize = pos as usize;
                            let mut m = cand_mask;
                            while m != 0 {
                                let j = m.trailing_zeros() as usize;
                                m &= m - 1;
                                if schema.props[j].escaped.len() == pos_usize {
                                    if let Frame::Obj { seen_mask, .. } = self.top_mut() {
                                        *seen_mask |= 1u64 << j;
                                    }
                                    val_spec = schema.props[j].spec;
                                    break;
                                }
                            }
                        }
                        self.phase = Phase::ObjExpectColon(val_spec);
                        true
                    }
                    StrStep::Continue => {
                        let mut next_mask = 0u64;
                        if schema_idx != NO_SCHEMA && cand_mask != 0 && (pos as usize) < usize::from(u16::MAX) {
                            let schema = &arena.schemas[schema_idx as usize];
                            let pos_usize = pos as usize;
                            let mut m = cand_mask;
                            while m != 0 {
                                let j = m.trailing_zeros() as usize;
                                m &= m - 1;
                                if schema.props[j].escaped.get(pos_usize) == Some(&b) {
                                    next_mask |= 1u64 << j;
                                }
                            }
                        }
                        self.phase = Phase::InKey(KeyMode::Free {
                            schema_idx,
                            cand_mask: next_mask,
                            pos: pos.saturating_add(1),
                        });
                        true
                    }
                },
            },
            Phase::ObjExpectColon(spec) => {
                if is_json_ws(b) {
                    return self.accept_ws(limits);
                }
                if b == b':' {
                    self.ws_run = 0;
                    self.phase = Phase::ExpectValue(spec);
                    return true;
                }
                false
            }
            Phase::ExpectValue(spec) => self.start_value(b, spec, arena, limits),
            Phase::ArrExpectValOrEnd => {
                if is_json_ws(b) {
                    return self.accept_ws(limits);
                }
                self.ws_run = 0;
                if b == b']' {
                    self.pop_container();
                    return true;
                }
                if let Frame::Arr { items } = self.top_mut() {
                    if *items >= limits.max_container_items {
                        return false;
                    }
                    *items += 1;
                }
                self.start_value(b, PropValueSpec::any(), arena, limits)
            }
            Phase::ArrExpectVal => {
                if is_json_ws(b) {
                    return self.accept_ws(limits);
                }
                self.ws_run = 0;
                if let Frame::Arr { items } = self.top_mut() {
                    *items = items.saturating_add(1);
                }
                self.start_value(b, PropValueSpec::any(), arena, limits)
            }
            Phase::InString(mode) => match mode {
                StrMode::Free => match self.str_sub.step(b, limits.max_string_bytes) {
                    StrStep::Continue => true,
                    StrStep::Closed => {
                        self.phase = Phase::AfterValue;
                        true
                    }
                    StrStep::Invalid => false,
                },
                StrMode::Fixed { fixed_str, pos } => {
                    let target = &arena.fixed_strings[fixed_str as usize];
                    let pos_usize = pos as usize;
                    if pos_usize == target.len() {
                        if b == b'"' {
                            self.phase = Phase::AfterValue;
                            true
                        } else {
                            false
                        }
                    } else if target[pos_usize] == b {
                        self.phase = Phase::InString(StrMode::Fixed {
                            fixed_str,
                            pos: pos + 1,
                        });
                        true
                    } else {
                        false
                    }
                }
            },
            Phase::InNumber { mut stage, int_only } => {
                if stage.step_digit_or_part(b, int_only) {
                    self.phase = Phase::InNumber { stage, int_only };
                    return true;
                }
                if !stage.is_complete() {
                    return false;
                }
                self.phase = Phase::AfterValue;
                self.step_after_value(b, arena, limits)
            }
            Phase::InLit { target, len, pos } => {
                if target[pos as usize] != b {
                    return false;
                }
                if pos + 1 == len {
                    self.phase = Phase::AfterValue;
                } else {
                    self.phase = Phase::InLit {
                        target,
                        len,
                        pos: pos + 1,
                    };
                }
                true
            }
            Phase::AfterValue => self.step_after_value(b, arena, limits),
            Phase::Complete => {
                if is_json_ws(b) {
                    self.accept_ws(limits)
                } else {
                    false
                }
            }
        }
    }
}

/// Standalone byte-level JSON object pushdown grammar (root `{ ... }` with optional schema).
#[cfg(test)]
#[derive(Clone, Debug)]
pub struct JsonObjectGrammar {
    arena: Arc<SchemaArena>,
    state: AutoState,
    limits: GrammarLimits,
}

#[cfg(test)]
impl JsonObjectGrammar {
    pub fn new() -> Self {
        Self {
            arena: Arc::new(SchemaArena::default()),
            state: AutoState::new(NO_SCHEMA),
            limits: GrammarLimits::DEFAULT,
        }
    }

    pub fn with_schema(schema: &Value) -> Self {
        let mut arena = SchemaArena::default();
        let root = arena.compile_object_schema(schema, 0);
        Self {
            arena: Arc::new(arena),
            state: AutoState::new(root),
            limits: GrammarLimits::DEFAULT,
        }
    }

    pub fn with_limits(mut self, limits: GrammarLimits) -> Self {
        self.limits = limits;
        self
    }

    #[inline]
    pub fn is_complete(&self) -> bool {
        self.state.is_complete()
    }

    #[inline]
    pub fn accepts_bytes(&self, bytes: &[u8]) -> bool {
        let mut next = self.state;
        for &b in bytes {
            if !next.step_byte(b, &self.arena, self.limits) {
                return false;
            }
        }
        true
    }

    #[inline]
    pub fn advance_bytes(&mut self, bytes: &[u8]) -> bool {
        let mut next = self.state;
        for &b in bytes {
            if !next.step_byte(b, &self.arena, self.limits) {
                return false;
            }
        }
        self.state = next;
        true
    }
}

// Inline `Copy` state avoids heap allocation per candidate token during masked sampling.
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Copy, Debug)]
enum SpanMode {
    Idle,
    Header,
    Json(AutoState),
}

/// Per-lane tool-call span tracker & JSON pushdown mask.
///
/// Tracks `<|message_model|><tool_name><|content_invoke_tool_json|>` -> activates [`AutoState`]
/// over the JSON body -> permits `<|end_message|>` (`end_tok`) ONLY once the root `{...}` object
/// is balanced and complete -> returns to `Idle` after `<|end_message|>`.
#[derive(Clone, Debug)]
pub struct ToolCallGrammar {
    catalog: Arc<ToolCatalog>,
    header_buf: Vec<u8>,
    dynamic_arena: Option<SchemaArena>,
    mode: SpanMode,
    limits: GrammarLimits,
}

impl ToolCallGrammar {
    pub fn new(catalog: Arc<ToolCatalog>) -> Self {
        Self {
            catalog,
            header_buf: Vec::with_capacity(64),
            dynamic_arena: None,
            mode: SpanMode::Idle,
            limits: GrammarLimits::DEFAULT,
        }
    }

    #[cfg(test)]
    pub fn with_limits(mut self, limits: GrammarLimits) -> Self {
        self.limits = limits;
        self
    }

    /// True while the lane is actively generating tokens inside `<|content_invoke_tool_json|> ... <|end_message|>`.
    #[inline]
    pub fn is_in_json(&self) -> bool {
        matches!(self.mode, SpanMode::Json(_))
    }

    #[inline]
    fn active_arena(&self) -> &SchemaArena {
        self.dynamic_arena.as_ref().unwrap_or(&self.catalog.arena)
    }

    /// Whether `token_id` is syntactically/structurally valid at the current position.
    ///
    /// Uses precomputed `VocabBytes` class bitsets and first-byte pre-filters to resolve
    /// common accepts and rejects in O(1) without copying `AutoState` (~260 bytes).
    #[inline]
    pub fn allows_token(&self, token_id: u32, vocab: &VocabBytes, end_tok: u32) -> bool {
        let SpanMode::Json(state) = &self.mode else {
            return true;
        };
        if token_id == end_tok {
            return state.is_complete();
        }
        let Some(bytes) = vocab.non_special_bytes(token_id) else {
            return false;
        };
        if bytes.is_empty() {
            return false;
        }
        let arena = self.active_arena();
        let b0 = bytes[0];
        match state.phase {
            Phase::Complete => {
                return vocab.is_json_ws_token(token_id)
                    && (state.ws_run as usize) + bytes.len() <= (self.limits.max_ws_run as usize);
            }
            Phase::InString(StrMode::Free) | Phase::InKey(KeyMode::Free { .. }) => {
                if state.str_sub.utf8_need == 0 && state.str_sub.esc == EscState::None {
                    if vocab.is_str_interior(token_id)
                        && u64::from(state.str_sub.byte_len) + bytes.len() as u64
                            <= u64::from(self.limits.max_string_bytes)
                    {
                        return true;
                    }
                    if vocab.is_str_invalid_fresh(token_id) {
                        return false;
                    }
                }
            }
            Phase::BeforeRoot => {
                if !is_json_ws(b0) && b0 != b'{' {
                    return false;
                }
            }
            Phase::ObjExpectKeyOrEnd => {
                if !is_json_ws(b0) && b0 != b'}' && b0 != b'"' {
                    return false;
                }
            }
            Phase::ObjExpectKey => {
                if !is_json_ws(b0) && b0 != b'"' {
                    return false;
                }
            }
            Phase::ObjExpectColon(_) => {
                if !is_json_ws(b0) && b0 != b':' {
                    return false;
                }
            }
            Phase::AfterValue => {
                if !is_json_ws(b0) && !matches!(b0, b',' | b'}' | b']') {
                    return false;
                }
            }
            Phase::ExpectValue(_) | Phase::ArrExpectVal => {
                if !is_json_ws(b0)
                    && !matches!(b0, b'{' | b'[' | b'"' | b'-' | b'0'..=b'9' | b't' | b'f' | b'n')
                {
                    return false;
                }
            }
            Phase::ArrExpectValOrEnd => {
                if !is_json_ws(b0)
                    && !matches!(
                        b0,
                        b']' | b'{' | b'[' | b'"' | b'-' | b'0'..=b'9' | b't' | b'f' | b'n'
                    )
                {
                    return false;
                }
            }
            Phase::InLit { target, pos, .. } => {
                if b0 != target[pos as usize] {
                    return false;
                }
            }
            Phase::InString(StrMode::Fixed { fixed_str, pos }) => {
                let target = &arena.fixed_strings[fixed_str as usize];
                let expected = if (pos as usize) == target.len() {
                    b'"'
                } else {
                    target[pos as usize]
                };
                if b0 != expected {
                    return false;
                }
            }
            Phase::InNumber { stage, int_only } => {
                let mut probe = stage;
                if !probe.step_digit_or_part(b0, int_only)
                    && !(stage.is_complete()
                        && (is_json_ws(b0) || matches!(b0, b',' | b'}' | b']')))
                {
                    return false;
                }
            }
            Phase::InKey(KeyMode::Restricted {
                schema_idx,
                cand_mask,
                pos,
            }) => {
                if b0 != b'"' {
                    let schema = &arena.schemas[schema_idx as usize];
                    let pos_usize = pos as usize;
                    let mut m = cand_mask;
                    let mut any = false;
                    while m != 0 {
                        let j = m.trailing_zeros() as usize;
                        m &= m - 1;
                        if schema.props[j].escaped.get(pos_usize) == Some(&b0) {
                            any = true;
                            break;
                        }
                    }
                    if !any {
                        return false;
                    }
                }
            }
        }
        let mut next = *state;
        for &b in bytes {
            if !next.step_byte(b, arena, self.limits) {
                return false;
            }
        }
        true
    }

    #[cfg(test)]
    fn allows_token_ref(&self, token_id: u32, vocab: &VocabBytes, end_tok: u32) -> bool {
        let SpanMode::Json(state) = &self.mode else {
            return true;
        };
        if token_id == end_tok {
            return state.is_complete();
        }
        let Some(bytes) = vocab.non_special_bytes(token_id) else {
            return false;
        };
        if bytes.is_empty() {
            return false;
        }
        let arena = self.active_arena();
        let mut next = *state;
        for &b in bytes {
            if !next.step_byte(b, arena, self.limits) {
                return false;
            }
        }
        true
    }

    /// Advance the lane's span state with the emitted token `tok`.
    #[allow(clippy::too_many_arguments)]
    pub fn observe_token(
        &mut self,
        tok: u32,
        vocab: &VocabBytes,
        msg_model_tok: u32,
        c_think_tok: u32,
        c_text_tok: u32,
        c_tool_tok: u32,
        end_tok: u32,
        end_sampling_tok: u32,
        eos_tok: u32,
    ) {
        if tok == msg_model_tok {
            self.header_buf.clear();
            self.dynamic_arena = None;
            self.mode = SpanMode::Header;
            return;
        }
        if tok == c_think_tok
            || tok == c_text_tok
            || tok == end_tok
            || tok == end_sampling_tok
            || tok == eos_tok
        {
            self.header_buf.clear();
            self.dynamic_arena = None;
            self.mode = SpanMode::Idle;
            return;
        }
        if tok == c_tool_tok {
            let header = std::str::from_utf8(&self.header_buf)
                .ok()
                .map(str::trim)
                .unwrap_or("");
            self.dynamic_arena = None;
            let root_schema = if let Some(entry) = self.catalog.tools.iter().find(|t| t.name == header) {
                entry.wrapper_schema
            } else if !header.is_empty() {
                let mut dyn_arena = SchemaArena::default();
                let root = dyn_arena.build_tool_wrapper_schema(Some(header), NO_SCHEMA);
                self.dynamic_arena = Some(dyn_arena);
                root
            } else {
                self.catalog.fallback_wrapper_schema
            };
            self.mode = SpanMode::Json(AutoState::new(root_schema));
            return;
        }
        match &mut self.mode {
            SpanMode::Idle => {}
            SpanMode::Header => {
                if let Some(bytes) = vocab.non_special_bytes(tok) {
                    if self.header_buf.len() + bytes.len() <= 256 {
                        self.header_buf.extend_from_slice(bytes);
                    }
                }
            }
            SpanMode::Json(state) => {
                if let Some(bytes) = vocab.non_special_bytes(tok) {
                    let arena_ptr: *const SchemaArena =
                        self.dynamic_arena.as_ref().unwrap_or(&self.catalog.arena);
                    // SAFETY: `arena_ptr` borrows `self.dynamic_arena` or `self.catalog.arena`, neither
                    // of which is mutated while advancing `state` (`Copy`).
                    let arena = unsafe { &*arena_ptr };
                    let mut next = *state;
                    for &b in bytes {
                        let ok = next.step_byte(b, arena, self.limits);
                        debug_assert!(ok, "observed token violated active ToolCallGrammar");
                        if !ok {
                            break;
                        }
                    }
                    *state = next;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sampler::Sampler;
    use serde_json::json;

    #[test]
    fn accepts_valid_nested_json_escapes_surrogates_and_utf8_across_splits() {
        let valid = r#" {
            "str": "hello \"world\" \\ \/ \b\f\n\r\t \u0041 \uD83D\uDE80 café 日本語",
            "nums": [0, -0, 42, -17, 3.14159, -0.001, 1e9, 2.5E-4, -9e+12],
            "lits": [true, false, null],
            "nested": {"empty_obj": {}, "empty_arr": [], "deep": [{"k": "v"}]}
        } "#;
        let bytes = valid.as_bytes();
        // Verify full-slice acceptance AND arbitrary 1..3-byte chunk splits (including mid-UTF-8!).
        for step in [1usize, 2, 3, 5, 7] {
            let mut g = JsonObjectGrammar::new();
            for chunk in bytes.chunks(step) {
                assert!(!g.is_complete() || chunk.iter().all(|&b| is_json_ws(b)));
                assert!(g.advance_bytes(chunk), "rejected valid chunk {chunk:?} (step={step})");
            }
            assert!(g.is_complete(), "expected complete JSON at step={step}");
        }
        let parsed: Value = serde_json::from_str(valid).unwrap();
        assert_eq!(parsed["nested"]["deep"][0]["k"], "v");

        let schema = json!({"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]});
        let schema_g = JsonObjectGrammar::with_schema(&schema).with_limits(GrammarLimits::DEFAULT);
        assert!(schema_g.accepts_bytes(br#"{"a": 1}"#));
        assert!(!schema_g.accepts_bytes(br#"{"a": "bad"}"#));
    }

    #[test]
    fn rejects_malformed_json_and_invalid_utf8_or_surrogates() {
        let invalid_cases: &[(&str, &[u8])] = &[
            ("unquoted key", br#"{foo: 1}"#),
            ("single-quoted string", br#"{"a": 'hi'}"#),
            ("trailing comma in object", br#"{"a": 1,}"#),
            ("trailing comma in array", br#"{"a": [1, 2,]}"#),
            ("double comma", br#"{"a": [1,,2]}"#),
            ("leading zero integer", br#"{"a": 01}"#),
            ("negative leading zero", br#"{"a": -01}"#),
            ("bare decimal point", br#"{"a": .5}"#),
            ("trailing decimal point", br#"{"a": 1.}"#),
            ("incomplete exponent", br#"{"a": 1e}"#),
            ("raw newline in string", b"{\"a\": \"line1\nline2\"}"),
            ("raw nul in string", b"{\"a\": \"bad\x00\"}"),
            ("bad escape", br#"{"a": "\x41"}"#),
            ("lone low surrogate", br#"{"a": "\uDC00"}"#),
            ("high surrogate without low", br#"{"a": "\uD83Dx"}"#),
            ("high surrogate followed by high", br#"{"a": "\uD83D\uD83D"}"#),
            ("overlong utf8 C0", b"{\"a\": \"\xC0\xAF\"}"),
            ("surrogate utf8 ED A0 80", b"{\"a\": \"\xED\xA0\x80\"}"),
            ("out of range utf8 F4 90 80 80", b"{\"a\": \"\xF4\x90\x80\x80\"}"),
            ("root array instead of object", br#"[1, 2, 3]"#),
            ("extra brace after root", br#"{"a": 1}}"#),
            ("concatenated objects", br#"{"a": 1}{"b": 2}"#),
        ];

        for &(label, case) in invalid_cases {
            let mut g = JsonObjectGrammar::new();
            let accepted_all = g.advance_bytes(case);
            assert!(
                !accepted_all || !g.is_complete(),
                "grammar should reject {label}: {:?}",
                String::from_utf8_lossy(case)
            );
        }

        // Unclosed containers and truncated literals/numbers are never `is_complete()`.
        for incomplete in [
            br#"{"#.as_slice(),
            br#"{"a""#.as_slice(),
            br#"{"a":"#.as_slice(),
            br#"{"a": 1"#.as_slice(),
            br#"{"a": [1, 2"#.as_slice(),
            br#"{"a": tru"#.as_slice(),
            br#"{"a": 1."#.as_slice(),
        ] {
            let mut g = JsonObjectGrammar::new();
            assert!(g.advance_bytes(incomplete));
            assert!(!g.is_complete(), "unclosed input marked complete: {:?}", String::from_utf8_lossy(incomplete));
        }
    }

    #[test]
    fn enforces_tool_schema_required_keys_types_and_end_token_boundary() {
        let tk = Tokenizer::for_byte_test();
        let vocab = VocabBytes::from_tokenizer(&tk);
        let msg_model = tk.encode("<|message_model|>", true)[0];
        let c_think = tk.encode("<|content_thinking|>", true)[0];
        let c_text = tk.encode("<|content_text|>", true)[0];
        let c_tool = tk.encode("<|content_invoke_tool_json|>", true)[0];
        let end = tk.encode("<|end_message|>", true)[0];
        let end_sampling = tk.encode("<|content_model_end_sampling|>", true)[0];

        let req = json!({
            "tools": [{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string"},
                            "days": {"type": "integer"}
                        },
                        "required": ["city"],
                        "additionalProperties": false
                    }
                }
            }]
        });
        let catalog = ToolCatalog::from_request(&req).unwrap();
        let mut g = ToolCallGrammar::new(catalog);
        assert!(!g.is_in_json());

        let step = |g: &mut ToolCallGrammar, tok: u32| {
            g.observe_token(tok, &vocab, msg_model, c_think, c_text, c_tool, end, end_sampling, tk.eos);
        };

        step(&mut g, msg_model);
        for tok in tk.encode("get_weather", false) {
            step(&mut g, tok);
        }
        assert!(!g.is_in_json());
        step(&mut g, c_tool);
        assert!(g.is_in_json());
        assert!(!g.allows_token(end, &vocab, end), "premature <|end_message|> before JSON must be blocked");

        // Advance `{"name":"get_weather","args":{` and verify `}` is blocked before required `"city"`.
        for tok in tk.encode(r#"{"name":"get_weather","args":{"#, false) {
            assert!(g.allows_token(tok, &vocab, end));
            step(&mut g, tok);
        }
        let close_brace = tk.encode("}", false)[0];
        assert!(!g.allows_token(close_brace, &vocab, end), "closing args before required 'city' must be rejected");

        // Optional `"days"` must be an integer, not a string or float.
        for tok in tk.encode(r#""days":"#, false) {
            assert!(g.allows_token(tok, &vocab, end));
            step(&mut g, tok);
        }
        let quote_tok = tk.encode("\"", false)[0];
        assert!(!g.allows_token(quote_tok, &vocab, end), "string value for integer property 'days' must be rejected");
        for tok in tk.encode("3", false) {
            assert!(g.allows_token(tok, &vocab, end));
            step(&mut g, tok);
        }
        let dot_tok = tk.encode(".", false)[0];
        assert!(!g.allows_token(dot_tok, &vocab, end), "decimal point for integer property 'days' must be rejected");
        assert!(!g.allows_token(close_brace, &vocab, end), "still missing required 'city'");

        // Emit `,"city":"Seattle"}}` and verify `<|end_message|>` unlocks ONLY after root `}` closes.
        for tok in tk.encode(r#","city":"Seattle"}"#, false) {
            assert!(g.allows_token(tok, &vocab, end));
            step(&mut g, tok);
            assert!(!g.allows_token(end, &vocab, end), "<|end_message|> must remain blocked before outer '}}'");
        }
        assert!(g.allows_token(close_brace, &vocab, end));
        step(&mut g, close_brace);
        assert!(g.allows_token(end, &vocab, end), "<|end_message|> must unlock once outer JSON object completes");
        step(&mut g, end);
        assert!(!g.is_in_json(), "grammar must reset to idle after <|end_message|>");
    }

    #[test]
    fn hundred_of_hundred_adversarial_random_logit_tool_calls_parse_valid_json() {
        let tk = Tokenizer::for_byte_test();
        let vocab = VocabBytes::from_tokenizer(&tk);
        let msg_model = tk.encode("<|message_model|>", true)[0];
        let c_think = tk.encode("<|content_thinking|>", true)[0];
        let c_text = tk.encode("<|content_text|>", true)[0];
        let c_tool = tk.encode("<|content_invoke_tool_json|>", true)[0];
        let end = tk.encode("<|end_message|>", true)[0];
        let end_sampling = tk.encode("<|content_model_end_sampling|>", true)[0];

        let req = json!({
            "tools": [{
                "type": "function",
                "function": {
                    "name": "search_repo",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string"},
                            "max_results": {"type": "integer"},
                            "case_sensitive": {"type": "boolean"},
                            "filters": {"type": "object"}
                        },
                        "required": ["query", "max_results"]
                    }
                }
            }]
        });
        let catalog = ToolCatalog::from_request(&req).unwrap();
        let vocab_len = tk.vocab_len();
        let mut logits = vec![0.0f32; vocab_len];

        // Tokens that frequently break naive JSON generators: boost them adversarially on odd trials!
        let traps: Vec<u32> = [
            end,
            msg_model,
            c_tool,
            tk.eos,
            tk.encode(",", false)[0],
            tk.encode("}", false)[0],
            tk.encode("]", false)[0],
            tk.encode(":", false)[0],
            tk.encode("\\", false)[0],
            tk.encode("0", false)[0],
            tk.encode(".", false)[0],
            tk.encode("\n", false)[0],
            tk.encode("\x00", false)[0],
        ]
        .into_iter()
        .collect();

        let mut rng_state = 0xD1CE_CAFE_BAAD_F00Du64;
        let mut next_f32 = || -> f32 {
            rng_state ^= rng_state >> 12;
            rng_state ^= rng_state << 25;
            rng_state ^= rng_state >> 27;
            let u = rng_state.wrapping_mul(0x2545F4914F6CDD1D) >> 40;
            (u as f32 / ((1u32 << 24) as f32)) * 8.0 - 4.0
        };

        for trial in 0..100u64 {
            let mut g = ToolCallGrammar::new(catalog.clone()).with_limits(GrammarLimits::adversarial_test());
            g.observe_token(msg_model, &vocab, msg_model, c_think, c_text, c_tool, end, end_sampling, tk.eos);
            for tok in tk.encode("search_repo", false) {
                g.observe_token(tok, &vocab, msg_model, c_think, c_text, c_tool, end, end_sampling, tk.eos);
            }
            g.observe_token(c_tool, &vocab, msg_model, c_think, c_text, c_tool, end, end_sampling, tk.eos);

            let temp = if trial % 5 == 0 { 0.0 } else { 1.1 };
            let mut sampler = Sampler::new(temp, 64, 0.98, 0.0, 10_000 + trial);
            let mut emitted_bytes = Vec::new();
            let mut finished_with_end = false;

            for step_idx in 0..2048usize {
                for x in logits.iter_mut() {
                    *x = next_f32();
                }
                if trial % 2 == 1 {
                    // Actively try to force premature <|end_message|>, trailing commas, unclosed braces,
                    // control chars, leading zeros, and bare backslashes!
                    for &trap in &traps {
                        logits[trap as usize] = 18.0 + (step_idx % 5) as f32;
                    }
                }
                let tok = sampler
                    .sample_next_filtered(&logits, None, 0.0, |id| g.allows_token(id, &vocab, end))
                    .unwrap_or_else(|e| panic!("trial {trial} step {step_idx} failed to sample: {e}"));
                g.observe_token(tok, &vocab, msg_model, c_think, c_text, c_tool, end, end_sampling, tk.eos);
                if tok == end {
                    finished_with_end = true;
                    break;
                }
                emitted_bytes.extend_from_slice(&tk.decode_bytes(tok));
            }

            assert!(finished_with_end, "trial {trial} did not reach <|end_message|>; partial={:?}", String::from_utf8_lossy(&emitted_bytes));
            let body_str = std::str::from_utf8(&emitted_bytes)
                .unwrap_or_else(|e| panic!("trial {trial} emitted invalid UTF-8 {emitted_bytes:?}: {e}"));
            let parsed: Value = serde_json::from_str(body_str)
                .unwrap_or_else(|e| panic!("trial {trial} emitted invalid JSON {body_str:?}: {e}"));
            assert_eq!(
                parsed.get("name").and_then(Value::as_str).unwrap_or("search_repo"),
                "search_repo",
                "trial {trial}: unexpected tool name in {parsed}"
            );
            let args = parsed
                .get("args")
                .and_then(Value::as_object)
                .unwrap_or_else(|| panic!("trial {trial}: missing args object in {parsed}"));
            assert!(args.get("query").and_then(Value::as_str).is_some(), "trial {trial}: missing string 'query' in {parsed}");
            assert!(args.get("max_results").and_then(Value::as_i64).is_some(), "trial {trial}: missing integer 'max_results' in {parsed}");
        }
    }

    #[test]
    fn restricted_key_with_escaped_quote_and_rfc8259_numbers() {
        let accepts_full = |g: &JsonObjectGrammar, s: &str| {
            let mut c = g.clone();
            c.advance_bytes(s.as_bytes()) && c.is_complete()
        };
        // 1. Restricted required property name containing an escaped quote (`a"b`).
        let schema: Value = serde_json::json!({
            "type": "object",
            "properties": {
                "a\"b": { "type": "string" }
            },
            "required": ["a\"b"],
            "additionalProperties": false
        });
        let g = JsonObjectGrammar::with_schema(&schema);
        assert!(accepts_full(&g, r#"{"a\"b":"ok"}"#), "escaped quote inside restricted key must be accepted");
        assert!(!accepts_full(&g, r#"{"a":"ok"}"#), "unmatched prefix must still be rejected");

        // 2. Integer `-0` and 3-digit / 4-digit exponents on number fields.
        let num_schema: Value = serde_json::json!({
            "type": "object",
            "properties": {
                "n": { "type": "integer" },
                "x": { "type": "number" }
            },
            "required": ["n", "x"],
            "additionalProperties": false
        });
        let ng = JsonObjectGrammar::with_schema(&num_schema);
        assert!(accepts_full(&ng, r#"{"n":0,"x":1e100}"#));
        assert!(accepts_full(&ng, r#"{"n":-42,"x":1e-308}"#));
        assert!(accepts_full(&ng, r#"{"n":0,"x":-0}"#), "number fields accept -0");
        assert!(!accepts_full(&ng, r#"{"n":-0,"x":1}"#), "integer fields disallow -0 (parsed as float -0.0 by serde_json)");
        assert!(!accepts_full(&ng, r#"{"n":-0.0,"x":1}"#), "integer must still reject fraction after -0");
        assert!(!accepts_full(&ng, r#"{"n":-01,"x":1}"#), "integer must still reject leading zero -01");
    }

    #[test]
    fn vocab_bitsets_and_fast_path_match_reference_across_all_phases() {
        const END_TOK: u32 = 0;
        const MSG_MODEL: u32 = 1;
        const C_TOOL: u32 = 2;
        const C_TEXT: u32 = 3;
        const C_THINK: u32 = 4;
        const END_SAMP: u32 = 5;
        const EOS: u32 = 6;

        let entries: Vec<Option<&[u8]>> = vec![
            None,                             // 0: END_TOK
            None,                             // 1: MSG_MODEL
            None,                             // 2: C_TOOL
            None,                             // 3: C_TEXT
            None,                             // 4: C_THINK
            None,                             // 5: END_SAMP
            None,                             // 6: EOS
            Some(b""),                        // 7: empty non-special
            Some(b" "),                       // 8: single ws
            Some(b"  \t\r\n"),                // 9: multi ws (5 bytes > adversarial max_ws_run=4)
            Some(b"  \n"),                    // 10: multi ws (3 bytes)
            Some(b"{"),                       // 11
            Some(b"}"),                       // 12
            Some(b"["),                       // 13
            Some(b"]"),                       // 14
            Some(b":"),                       // 15
            Some(b","),                       // 16
            Some(b"\""),                      // 17
            Some(b"hello"),                   // 18: plain ascii string interior
            Some(b"a\"b"),                    // 19: closes string then extra byte
            Some(b"ok\"}"),                   // 20: closes string then }
            Some(b"ok\","),                   // 21: closes string then ,
            Some(b"ok\":"),                   // 22: closes key then :
            Some(b"\\n"),                     // 23: valid escape
            Some(b"\\\""),                    // 24: valid escaped quote
            Some(b"\\"),                      // 25: trailing backslash (stays in Backslash)
            Some(b"\\x"),                     // 26: invalid escape
            Some(b"\\u"),                     // 27: incomplete unicode escape
            Some(b"\\u0041"),                 // 28: valid unicode escape
            Some(b"\\uD83D"),                 // 29: high surrogate waiting for low
            Some(b"\\uD83D\\uDE80"),          // 30: valid surrogate pair
            Some(b"\\uDC00"),                 // 31: lone low surrogate (invalid)
            Some(b"\\uD83D\\u0041"),          // 32: high surrogate followed by non-low (invalid)
            Some(b"\x00"),                    // 33: NUL control byte (invalid in string)
            Some(b"abc\x1fdef"),              // 34: control byte mid-token (invalid in string)
            Some(b"\"\x00"),                  // 35: closes string BEFORE control byte!
            Some("é".as_bytes()),             // 36: valid 2-byte UTF-8
            Some("🚀".as_bytes()),            // 37: valid 4-byte UTF-8
            Some(&[0xC3]),                    // 38: partial 2-byte UTF-8 lead
            Some(&[0xA9]),                    // 39: lone UTF-8 continuation
            Some(&[0xC0, 0xAF]),              // 40: overlong UTF-8
            Some(&[0xED, 0xA0, 0x80]),        // 41: UTF-8 surrogate (invalid)
            Some(&[0xF4, 0x90, 0x80, 0x80]),  // 42: > U+10FFFF (invalid)
            Some(b"0"),                       // 43
            Some(b"1"),                       // 44
            Some(b"-"),                       // 45
            Some(b"-0"),                      // 46
            Some(b"-42"),                     // 47
            Some(b".5"),                      // 48
            Some(b"e+10"),                    // 49
            Some(b"true"),                    // 50
            Some(b"tr"),                      // 51
            Some(b"ue"),                      // 52
            Some(b"false"),                   // 53
            Some(b"null"),                    // 54
            Some(b"name"),                    // 55
            Some(b"args"),                    // 56
            Some(b"query"),                   // 57
            Some(b"n"),                       // 58
            Some(b"x"),                       // 59
            Some(b"arr"),                     // 60
            Some(b"flag"),                    // 61
            Some(b"extra"),                   // 62
            Some(b"my_tool"),                 // 63
            Some(b"my_"),                     // 64
            Some(b"tool"),                    // 65
            Some(b"\"name\":\"my_tool\""),    // 66
            Some(b"{\"name\":\"my_tool\","),  // 67
            Some(b"  }"),                     // 68
            Some(b"  ]"),                     // 69
            Some(b"123}"),                    // 70
            Some(b"123,"),                    // 71
            Some(b"123 "),                    // 72
            Some(b"123abc"),                  // 73
            Some(b"\"key\":1"),               // 74
            Some(b"0041"),                    // 75
            Some(b"\\uDE80"),                 // 76
        ];
        let vocab = VocabBytes::from_test_entries(&entries);

        // Sanity-check bitset classifications directly.
        assert!(!vocab.is_json_ws_token(0));
        assert!(!vocab.is_json_ws_token(7));
        assert!(vocab.is_json_ws_token(8));
        assert!(vocab.is_json_ws_token(9));
        assert!(vocab.is_json_ws_token(10));
        assert!(!vocab.is_json_ws_token(68));

        assert!(vocab.is_str_interior(18));
        assert!(vocab.is_str_interior(23));
        assert!(vocab.is_str_interior(25));
        assert!(vocab.is_str_interior(29));
        assert!(vocab.is_str_interior(30));
        assert!(vocab.is_str_interior(36));
        assert!(vocab.is_str_interior(37));
        assert!(vocab.is_str_interior(38));
        assert!(!vocab.is_str_interior(17));
        assert!(!vocab.is_str_interior(19));
        assert!(!vocab.is_str_interior(26));
        assert!(!vocab.is_str_interior(35));

        assert!(vocab.is_str_invalid_fresh(26));
        assert!(vocab.is_str_invalid_fresh(31));
        assert!(vocab.is_str_invalid_fresh(32));
        assert!(vocab.is_str_invalid_fresh(33));
        assert!(vocab.is_str_invalid_fresh(34));
        assert!(vocab.is_str_invalid_fresh(39));
        assert!(vocab.is_str_invalid_fresh(40));
        assert!(vocab.is_str_invalid_fresh(41));
        assert!(vocab.is_str_invalid_fresh(42));
        // Token 35 starts with `"` (closes the string before `\x00`) so it MUST NOT be flagged invalid_fresh.
        assert!(!vocab.is_str_invalid_fresh(35));

        let req = serde_json::json!({
            "tools": [{
                "type": "function",
                "function": {
                    "name": "my_tool",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": { "type": "string" },
                            "n": { "type": "integer" },
                            "x": { "type": "number" },
                            "arr": { "type": "array" },
                            "flag": { "type": "boolean" },
                            "extra": { "type": "object", "additionalProperties": true }
                        },
                        "required": ["query", "n"]
                    }
                }
            }]
        });
        let catalog = ToolCatalog::from_request(&req).expect("tool catalog");
        let check_all = |g: &ToolCallGrammar, label: &str| {
            for id in 0..=(entries.len() as u32 + 2) {
                let got = g.allows_token(id, &vocab, END_TOK);
                let exp = g.allows_token_ref(id, &vocab, END_TOK);
                assert_eq!(got, exp, "mismatch at state {label:?} for token id={id}");
            }
        };

        let limits = GrammarLimits {
            max_depth: 6,
            max_container_items: 8,
            max_string_bytes: 8,
            max_ws_run: 4,
        };

        // 1. Idle and Header modes.
        let mut g = ToolCallGrammar::new(Arc::clone(&catalog)).with_limits(limits);
        check_all(&g, "idle");
        g.observe_token(MSG_MODEL, &vocab, MSG_MODEL, C_THINK, C_TEXT, C_TOOL, END_TOK, END_SAMP, EOS);
        check_all(&g, "header_empty");
        g.observe_token(63, &vocab, MSG_MODEL, C_THINK, C_TEXT, C_TOOL, END_TOK, END_SAMP, EOS);
        check_all(&g, "header_named");

        // Enter Json mode via C_TOOL and walk prefixes covering every Phase & boundary.
        let prefixes: &[(&str, &[u8])] = &[
            ("before_root", b""),
            ("before_root_ws", b"   "),
            ("before_root_ws_full", b"    "),
            ("obj_expect_key_or_end", b"{"),
            ("in_key_restricted_0", b"{\""),
            ("in_key_restricted_1", b"{\"na"),
            ("in_key_restricted_full", b"{\"name"),
            ("obj_expect_colon", b"{\"name\""),
            ("expect_value_fixed_str", b"{\"name\":"),
            ("in_str_fixed_0", b"{\"name\":\""),
            ("in_str_fixed_mid", b"{\"name\":\"my_"),
            ("in_str_fixed_end", b"{\"name\":\"my_tool"),
            ("after_value_obj", b"{\"name\":\"my_tool\""),
            ("obj_expect_key", b"{\"name\":\"my_tool\","),
            ("args_obj", b"{\"name\":\"my_tool\",\"args\":{"),
            ("in_str_free_fresh", b"{\"name\":\"my_tool\",\"args\":{\"query\":\""),
            ("in_str_free_near_limit_7", b"{\"name\":\"my_tool\",\"args\":{\"query\":\"1234567"),
            ("in_str_free_at_limit_8", b"{\"name\":\"my_tool\",\"args\":{\"query\":\"12345678"),
            ("in_str_free_backslash", b"{\"name\":\"my_tool\",\"args\":{\"query\":\"a\\"),
            ("in_str_free_hex", b"{\"name\":\"my_tool\",\"args\":{\"query\":\"\\u00"),
            ("in_str_free_high_surrogate", b"{\"name\":\"my_tool\",\"args\":{\"query\":\"\\uD83D"),
            ("in_str_free_partial_utf8", b"{\"name\":\"my_tool\",\"args\":{\"query\":\"\xC3"),
            ("in_num_int_expect", b"{\"name\":\"my_tool\",\"args\":{\"query\":\"a\",\"n\":"),
            ("in_num_int_sign", b"{\"name\":\"my_tool\",\"args\":{\"query\":\"a\",\"n\":-"),
            ("in_num_int_zero", b"{\"name\":\"my_tool\",\"args\":{\"query\":\"a\",\"n\":0"),
            ("in_num_int_digits", b"{\"name\":\"my_tool\",\"args\":{\"query\":\"a\",\"n\":12"),
            ("in_num_float_sign", b"{\"name\":\"my_tool\",\"args\":{\"query\":\"a\",\"n\":1,\"x\":-"),
            ("in_num_float_zero", b"{\"name\":\"my_tool\",\"args\":{\"query\":\"a\",\"n\":1,\"x\":0"),
            ("in_num_float_dot", b"{\"name\":\"my_tool\",\"args\":{\"query\":\"a\",\"n\":1,\"x\":0."),
            ("in_num_float_frac", b"{\"name\":\"my_tool\",\"args\":{\"query\":\"a\",\"n\":1,\"x\":0.5"),
            ("in_num_float_exp_e", b"{\"name\":\"my_tool\",\"args\":{\"query\":\"a\",\"n\":1,\"x\":1e"),
            ("in_num_float_exp_sign", b"{\"name\":\"my_tool\",\"args\":{\"query\":\"a\",\"n\":1,\"x\":1e+"),
            ("in_num_float_exp_dig", b"{\"name\":\"my_tool\",\"args\":{\"query\":\"a\",\"n\":1,\"x\":1e+2"),
            ("arr_expect_val_or_end", b"{\"name\":\"my_tool\",\"args\":{\"query\":\"a\",\"n\":1,\"arr\":["),
            ("arr_after_val", b"{\"name\":\"my_tool\",\"args\":{\"query\":\"a\",\"n\":1,\"arr\":[1"),
            ("arr_expect_val", b"{\"name\":\"my_tool\",\"args\":{\"query\":\"a\",\"n\":1,\"arr\":[1,"),
            ("in_lit_true", b"{\"name\":\"my_tool\",\"args\":{\"query\":\"a\",\"n\":1,\"flag\":tr"),
            ("in_lit_false", b"{\"name\":\"my_tool\",\"args\":{\"query\":\"a\",\"n\":1,\"flag\":fa"),
            ("in_lit_null", b"{\"name\":\"my_tool\",\"args\":{\"query\":\"a\",\"n\":1,\"arr\":[nu"),
            ("in_key_free_fresh", b"{\"name\":\"my_tool\",\"args\":{\"query\":\"a\",\"n\":1,\"extra\":{\""),
            ("in_key_free_near_limit", b"{\"name\":\"my_tool\",\"args\":{\"query\":\"a\",\"n\":1,\"extra\":{\"1234567"),
            ("in_key_free_backslash", b"{\"name\":\"my_tool\",\"args\":{\"query\":\"a\",\"n\":1,\"extra\":{\"a\\"),
            ("complete_ws_0", b"{\"name\":\"my_tool\",\"args\":{\"query\":\"a\",\"n\":1}}"),
            ("complete_ws_2", b"{\"name\":\"my_tool\",\"args\":{\"query\":\"a\",\"n\":1}}  "),
            ("complete_ws_4", b"{\"name\":\"my_tool\",\"args\":{\"query\":\"a\",\"n\":1}}    "),
        ];

        for &(label, prefix) in prefixes {
            let mut st = ToolCallGrammar::new(Arc::clone(&catalog)).with_limits(limits);
            st.observe_token(MSG_MODEL, &vocab, MSG_MODEL, C_THINK, C_TEXT, C_TOOL, END_TOK, END_SAMP, EOS);
            st.observe_token(63, &vocab, MSG_MODEL, C_THINK, C_TEXT, C_TOOL, END_TOK, END_SAMP, EOS);
            st.observe_token(C_TOOL, &vocab, MSG_MODEL, C_THINK, C_TEXT, C_TOOL, END_TOK, END_SAMP, EOS);
            if let SpanMode::Json(ref mut auto) = st.mode {
                let arena = &catalog.arena;
                for &b in prefix {
                    assert!(
                        auto.step_byte(b, arena, limits),
                        "prefix {label:?} failed at byte {b:#x}"
                    );
                }
            } else {
                panic!("expected Json mode for {label}");
            }
            check_all(&st, label);
        }

        // Verify the subtle byte_len == max_string_bytes - 1 boundary directly:
        // `\n` (token 23, 2 bytes) and `é` (token 36, 2 bytes) start at byte_len=7 < 8 and
        // continue via escape/utf8 continuation without hitting the EscState::None check.
        let mut edge = ToolCallGrammar::new(Arc::clone(&catalog)).with_limits(limits);
        edge.observe_token(MSG_MODEL, &vocab, MSG_MODEL, C_THINK, C_TEXT, C_TOOL, END_TOK, END_SAMP, EOS);
        edge.observe_token(63, &vocab, MSG_MODEL, C_THINK, C_TEXT, C_TOOL, END_TOK, END_SAMP, EOS);
        edge.observe_token(C_TOOL, &vocab, MSG_MODEL, C_THINK, C_TEXT, C_TOOL, END_TOK, END_SAMP, EOS);
        if let SpanMode::Json(ref mut auto) = edge.mode {
            for &b in b"{\"name\":\"my_tool\",\"args\":{\"query\":\"1234567" {
                assert!(auto.step_byte(b, &catalog.arena, limits));
            }
        }
        assert!(edge.allows_token(23, &vocab, END_TOK));
        assert!(edge.allows_token(36, &vocab, END_TOK));
        assert!(!edge.allows_token(18, &vocab, END_TOK));
    }

    /// Every number the grammar lets through must come back out of `parse_tool_call` (serde_json) as the
    /// same number: an exponent that overflows f64 turns the whole call into `{"_unparsed": ...}`, and a
    /// 19-digit integer (a nanosecond Unix time, a snowflake ID) must not be cut to 18 digits.
    #[test]
    fn accepted_numbers_parse_and_nineteen_digit_integers_fit() {
        let schema = json!({
            "type": "object",
            "properties": {"x": {"type": "number"}, "n": {"type": "integer"}},
            "additionalProperties": false
        });
        let g = JsonObjectGrammar::with_schema(&schema);
        let accepts = |s: &str| {
            let mut c = g.clone();
            c.advance_bytes(s.as_bytes()) && c.is_complete()
        };
        for doc in [
            r#"{"x":1e400}"#,
            r#"{"x":-9e9999}"#,
            r#"{"x":123456789012345678e300}"#,
            r#"{"x":1.5e308}"#,
            r#"{"x":2e308}"#,
            r#"{"x":0.5e309}"#,
            r#"{"x":1e-400}"#,
            r#"{"x":1e+0400}"#,
            r#"{"x":1e308}"#,
        ] {
            if accepts(doc) {
                assert!(serde_json::from_str::<Value>(doc).is_ok(), "grammar accepted {doc} but serde_json cannot parse it");
            }
        }
        assert!(accepts(r#"{"x":9.9e307}"#), "magnitudes below 1e308 stay open");
        assert!(accepts(r#"{"x":1e-308}"#));
        assert!(accepts(r#"{"x":12.5e306}"#), "1.25e307 is a finite f64");
        assert!(accepts(r#"{"n":1733100000000000000}"#), "19-digit integers fit u64 and must not be cut");
        assert!(accepts(r#"{"x":1733100000000000000}"#));
        assert!(!accepts(r#"{"n":17331000000000000000000000000000000}"#), "integers stay bounded");
    }

    /// A request with many tools must keep every tool in the catalog, with its argument schema:
    /// a tool left out gets an unchecked dynamic wrapper, so its arguments are never constrained.
    #[test]
    fn catalog_keeps_every_tool_schema_past_sixty_four_schemas() {
        let tools: Vec<Value> = (0..40)
            .map(|i| {
                json!({"type": "function", "function": {"name": format!("tool{i}"), "parameters": {
                    "type": "object",
                    "properties": {
                        "count": {"type": "integer"},
                        "opts": {"type": "object", "properties": {"deep": {"type": "boolean"}}}
                    },
                    "required": ["count"],
                    "additionalProperties": false
                }}})
            })
            .collect();
        let catalog = ToolCatalog::from_request(&json!({"tools": tools})).unwrap();
        assert_eq!(catalog.tools.len(), 40, "every requested tool must be in the catalog");
        let last = catalog.tools.iter().find(|t| t.name == "tool39").expect("tool39 in the catalog");
        let run = |doc: &str| {
            let mut st = AutoState::new(last.wrapper_schema);
            doc.bytes().all(|b| st.step_byte(b, &catalog.arena, GrammarLimits::DEFAULT)) && st.is_complete()
        };
        assert!(run(r#"{"name":"tool39","args":{"count":3}}"#));
        assert!(!run(r#"{"name":"tool39","args":{"count":"three"}}"#), "tool39's integer must be enforced");
        assert!(!run(r#"{"name":"tool39","args":{}}"#), "tool39's required key must be enforced");
    }
}
