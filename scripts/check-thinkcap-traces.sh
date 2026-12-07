#!/usr/bin/env bash
# Bind the real `src/serve/think_cap.rs`, `src/json_grammar.rs` (`ToolCallGrammar`),
# `Specials`, `LiveCounters`, `ThinkBudget`, multi-token speculative verify loop,
# the drawn-token commit (`observe_drawn_token`, #224's marker rewrite), and
# `TurnDelivery` count reconciliation in `src/serve.rs` directly to
# `specs/ThinkCap.tla` (`U64, U158, U179`), and reject 24 single-line mutations
# across `src/serve/think_cap.rs`, `src/serve.rs` and `src/json_grammar.rs`.
# CPU-only: rustc and Java.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
: "${TLA2TOOLS_JAR:?set TLA2TOOLS_JAR to the pinned tla2tools.jar}"
jar=$(cd "$(dirname "$TLA2TOOLS_JAR")" && pwd)/$(basename "$TLA2TOOLS_JAR")
work=$(mktemp -d "${TMPDIR:-/tmp}/inky-thinkcap.XXXXXX")
trap 'rm -rf "$work"' EXIT HUP INT TERM

orig_tc=$work/think_cap.original.rs
orig_sv=$work/serve.original.rs
orig_jg=$work/json_grammar.original.rs
orig_lv=$work/live.original.rs
cp "$root/src/serve/think_cap.rs" "$orig_tc"
cp "$root/src/serve.rs" "$orig_sv"
cp "$root/src/json_grammar.rs" "$orig_jg"
cp "$root/src/serve/live.rs" "$orig_lv"

cat > "$work/serde_json.rs" <<'EOF'
use std::collections::BTreeMap;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Value {
    Null,
    Bool(bool),
    String(String),
    Array(Vec<Value>),
    Object(BTreeMap<String, Value>),
}

impl Value {
    pub fn as_object(&self) -> Option<&BTreeMap<String, Value>> {
        match self {
            Self::Object(m) => Some(m),
            _ => None,
        }
    }
    pub fn as_array(&self) -> Option<&[Value]> {
        match self {
            Self::Array(a) => Some(a),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s),
            _ => None,
        }
    }
    pub fn get(&self, key: &str) -> Option<&Value> {
        self.as_object()?.get(key)
    }
}

/// serde_json compares a `Value` with a string as the string it holds (`tool_choice == "none"`).
impl PartialEq<str> for Value {
    fn eq(&self, other: &str) -> bool {
        self.as_str() == Some(other)
    }
}
impl PartialEq<&str> for Value {
    fn eq(&self, other: &&str) -> bool {
        self.as_str() == Some(*other)
    }
}

/// `json_grammar::read_call_body` (the reply path, which no thinkcap walk reaches) reads with these. The stub
/// reads numbers as Rust parses them and refuses every document: only the signatures must match.
pub trait FromJson: Sized {
    fn from_json(s: &str) -> Result<Self, &'static str>;
}
impl FromJson for f64 {
    fn from_json(s: &str) -> Result<Self, &'static str> {
        s.parse().map_err(|_| "not a number")
    }
}
impl FromJson for Value {
    fn from_json(_: &str) -> Result<Self, &'static str> {
        Err("the thinkcap stub reads no documents")
    }
}
pub fn from_str<T: FromJson>(s: &str) -> Result<T, &'static str> {
    T::from_json(s)
}
pub fn from_slice<T: FromJson>(b: &[u8]) -> Result<T, &'static str> {
    T::from_json(std::str::from_utf8(b).map_err(|_| "not UTF-8")?)
}

pub fn to_string(s: &str) -> Result<String, &'static str> {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    Ok(out)
}
EOF
rustc --edition=2021 -O --crate-type rlib "$work/serde_json.rs" -o "$work/libserde_json.rlib"

extract_slices() {
    local sv=$1 lv=$2 dir=$3
    python3 -c '
import pathlib, sys
sv = pathlib.Path(sys.argv[1]).read_text()
lv = pathlib.Path(sys.argv[2]).read_text()
dir_p = pathlib.Path(sys.argv[3])

sp_s = sv.index("#[derive(Clone, Copy)]\nstruct Specials {")
sp_e = sv.index("#[cfg(test)]\nfn special(", sp_s)
(dir_p / "specials_extracted.rs").write_text(sv[sp_s:sp_e])

tb_s = sv.index("/// Hard thinking-token budget state machine.")
tb_e = sv.index("#[derive(Clone, Debug)]\nstruct LiveJobProgress {", tb_s)
(dir_p / "think_budget_extracted.rs").write_text(sv[tb_s:tb_e])

vc_s = sv.index("let rem_budget = a\n")
vc_e = sv.index("let n_keep = final_emitted.len().clamp(1, 1 + k);", vc_s)
(dir_p / "verify_commit_extracted.rs").write_text("{\n" + sv[vc_s:vc_e] + "}\n")

# The lane methods the verify loop calls (the commit of a drawn token, the mask test), as methods of the stub.
nu_s = sv.index("    fn next_token_unmasked(&self) -> bool {")
nu_e = sv.index("\n    }\n", nu_s) + len("\n    }\n")
od_s = sv.index("    fn observe_drawn_token(")
od_e = sv.index("\n    }\n", od_s) + len("\n    }\n")
(dir_p / "verify_lane_extracted.rs").write_text("impl VerifyLaneStub {\n" + sv[nu_s:nu_e] + sv[od_s:od_e] + "}\n")

dm_s = sv.index("// The scheduler\x27s counts are exact:")
dm_e = sv.index("\n        }\n", dm_s) + len("\n        }\n")
(dir_p / "delivery_merge_extracted.rs").write_text("{\n" + sv[dm_s:dm_e] + "}\n")

lv_s = lv.index("/// Calls and untruncated host wall time")
lv_e = lv.index("impl LiveCounters {", lv_s)
(dir_p / "live_extracted.rs").write_text(lv[lv_s:lv_e])
' "$sv" "$lv" "$dir"
}

run_trace() {
    local dir=$1 warn_flag=${2:-}
    mkdir -p "$dir/javatmp"
    cp "$root"/specs/{ThinkCap.tla,ThinkCapTrace.tla,ThinkCapTrace.cfg} "$dir/"
    cp "$root/scripts/thinkcap-traces.rs" "$dir/main.rs"
    cp "$root/src/serve/reasoning_loop.rs" "$dir/reasoning_loop.rs"
    extract_slices "$dir/serve.rs" "$orig_lv" "$dir"
    : > "$dir/tlc.log"
    : > "$dir/walk.log"
    rustc --edition=2021 $warn_flag -O \
        --extern serde_json="$work/libserde_json.rlib" \
        "$dir/main.rs" -o "$dir/generate" 2> "$dir/rustc.log" || { cat "$dir/rustc.log" >&2; return 1; }
    "$dir/generate" > "$dir/ThinkCapTraceData.tla" 2> "$dir/walk.log" || { cat "$dir/walk.log" >&2; return 1; }
    (cd "$dir" && "${TLC_JAVA:-java}" "-Djava.io.tmpdir=$dir/javatmp" \
        -Xmx2g -XX:+UseParallelGC -cp "$jar" tlc2.TLC \
        -workers 1 -metadir "$dir/states" \
        -config ThinkCapTrace.cfg ThinkCapTrace.tla) > "$dir/tlc.log" 2>&1
}

check_production() {
    local dir=$work/production
    mkdir "$dir"
    cp "$orig_tc" "$dir/think_cap.rs"
    cp "$orig_sv" "$dir/serve.rs"
    cp "$orig_jg" "$dir/json_grammar.rs"
    if ! run_trace "$dir" "-D warnings"; then cat "$dir/tlc.log" "$dir/walk.log" >&2; return 1; fi
    grep -Fq 'Model checking completed. No error has been found.' "$dir/tlc.log" || { cat "$dir/tlc.log" >&2; return 1; }
    if grep -q 'COVERAGE GAP' "$dir/walk.log"; then cat "$dir/walk.log" >&2; return 1; fi
    { grep -Em1 '^[0-9,]+ states generated' "$dir/tlc.log"; cat "$dir/walk.log"; } > "$dir/result"
}

check_mutant() {
    local name=$1 target_file=$2 expected=$3 old=$4 new=$5 dir=$work/$1 status
    mkdir "$dir"
    cp "$orig_tc" "$dir/think_cap.rs"
    cp "$orig_sv" "$dir/serve.rs"
    cp "$orig_jg" "$dir/json_grammar.rs"
    python3 -c '
import pathlib, sys
dst, old, new = sys.argv[1:4]
p = pathlib.Path(dst)
s = p.read_text()
if s.count(old) != 1:
    sys.stderr.write(f"ERROR: mutant target not unique ({s.count(old)} matches) for {old!r}\n")
    sys.exit(1)
p.write_text(s.replace(old, new, 1))
' "$dir/$target_file" "$old" "$new"
    if run_trace "$dir"; then
        echo "ERROR: $name unexpectedly passed TLC trace checking" >&2
        return 1
    else
        status=$?
    fi
    local matched=0
    if [[ $expected == "ActionConforms" ]]; then
        if grep -Eq "Error: (Action property ActionConforms is violated\.|Temporal properties were violated\.)" "$dir/tlc.log"; then
            matched=1
        fi
    elif grep -Fq "Error: $expected" "$dir/tlc.log"; then
        matched=1
    fi
    if [[ $status != 12 && $status != 13 ]] || [[ $matched != 1 ]]; then
        cat "$dir/tlc.log" "$dir/walk.log" >&2
        echo "ERROR: $name did not fail with pinned 'Error: $expected' (exit $status)" >&2
        return 1
    fi
    echo "$name rejected as required: Error: $expected" > "$dir/result"
}

names=()
cmds=()
queue_job() {
    names+=("$1")
    shift
    cmds+=("$(printf '%q ' "$@")")
}

queue_job production check_production

# 1. Firing forced close on natural closer at `over` (`src/serve.rs`)
queue_job false-hit-at-boundary check_mutant false-hit-at-boundary serve.rs \
    'Invariant CapHitOnlyOnContinuedThinking is violated.' \
    'self.in_think && continues_thinking && (cap_close || loop_close)' \
    'self.in_think && (cap_close || loop_close)'

# 2. `.max(1)` without `Budget::NoThinking` when `limit == 0` (`src/serve/think_cap.rs`)
queue_job tiny-max-gen-hole check_mutant tiny-max-gen-hole think_cap.rs \
    'Invariant InitConforms is violated' \
    '        Budget::NoThinking' \
    '        Budget::Cap { tokens: 1, clamped: 1 < budget }'

# 3. Taking `reply_counter.used.max(...)` on scheduler-touched turns (`src/serve.rs`)
queue_job bridge-in-reply-counter check_mutant bridge-in-reply-counter serve.rs \
    'Invariant BridgeCountedAsNeither is violated.' \
    '        if prog.scheduler_touched {
            thinking_tokens = prog.thinking_tokens;' \
    '        if false && prog.scheduler_touched {
            thinking_tokens = prog.thinking_tokens;'

# 4. Eagerly setting `unpublished_clamp` before `<|content_thinking|>` (`src/serve.rs`)
queue_job clamp-before-thinking check_mutant clamp-before-thinking serve.rs \
    'Invariant ClampCountedOnlyOnThinking is violated.' \
    'Self { budget: tokens, clamped, room, close, ..Self::default() }' \
    'Self { budget: tokens, clamped, room, unpublished_clamp: clamped, close, ..Self::default() }'

# 5. F1: Dropping dynamic `used >= budget || !room.may_open(seen)` ban (`src/serve.rs`)
queue_job reentry-no-room-ban check_mutant reentry-no-room-ban serve.rs \
    'Invariant ThinkBanAndDraftExact is violated' \
    'self.banned || (self.budget > 0 && (self.used >= self.budget || !self.room.may_open(self.seen)))' \
    'self.banned'

# 6. F2a: Omitting `.min(max_gen / 2)` in `Room::new` (`src/serve/think_cap.rs`)
queue_job room-no-half-cap check_mutant room-no-half-cap think_cap.rs \
    'Invariant InitConforms is violated' \
    'let room = answer_room.min(max_gen / 2);' \
    'let room = answer_room;'

# 7. F2a: Mutating `max_gen / 2` to `max_gen / 3` in `Room::new` (`src/serve/think_cap.rs`)
queue_job room-third-cap check_mutant room-third-cap think_cap.rs \
    'Invariant InitConforms is violated' \
    'let room = answer_room.min(max_gen / 2);' \
    'let room = answer_room.min(max_gen / 3);'

# 8. F2b: Ignoring non-empty `bridge` in `close_len` (`src/serve.rs`)
queue_job close-ignore-bridge check_mutant close-ignore-bridge serve.rs \
    'Invariant InitConforms is violated' \
    '    fn with_policy(requested: usize, max_gen: usize, answer_room: usize, close: Arc<[u32]>) -> Self {
        let close_len = if close.is_empty() { 2 } else { close.len() };' \
    '    fn with_policy(requested: usize, max_gen: usize, answer_room: usize, close: Arc<[u32]>) -> Self {
        let close_len = 2;'

# 9. F2c: Mutating `limit < budget` clamp boundary to `limit <= budget` (`src/serve/think_cap.rs`)
queue_job clamp-le-boundary check_mutant clamp-le-boundary think_cap.rs \
    'Invariant InitConforms is violated' \
    '    } else if limit < budget {' \
    '    } else if limit <= budget {'

# 10. #241 Cold-Review Fix #1: Nested `<|content_thinking|>` inside `in_think` skipping `used += 1` (`be9dd086` `src/serve.rs`)
queue_job nested-cthink-free check_mutant nested-cthink-free serve.rs \
    'Invariant BridgeCountedAsNeither is violated.' \
    '        } else if tok == sp.c_think && !self.in_think {' \
    '        } else if tok == sp.c_think {'

# 11. #241 Cold-Review Fix #2: `be9dd086` `draft_ok` formula with 5-token re-entry & `close_from - 1` holes (`src/serve.rs`)
queue_job be9dd086-draft-ok check_mutant be9dd086-draft-ok serve.rs \
    'Invariant InitConforms is violated' \
    '        if self.in_think {
            self.used.saturating_add(draft_k) < self.budget
                && !self.room.must_close(self.seen.saturating_add(draft_k))
                && (self.think_banned() || self.room.may_open(self.seen.saturating_add(draft_k)))
        } else {
            self.think_banned()
                || (self.used.saturating_add(draft_k.saturating_sub(1)) < self.budget
                    && self.room.may_open(self.seen.saturating_add(draft_k)))
        }' \
    '        let within_budget = !self.in_think || self.used.saturating_add(draft_k) < self.budget;
        within_budget && (self.think_banned() || self.room.may_open(self.seen.saturating_add(draft_k)))'

# 12. F4: Dropping `end_sampling` from `continues_thinking` (`src/serve.rs`)
queue_job continues-drop-end-sampling check_mutant continues-drop-end-sampling serve.rs \
    'Invariant CapHitOnlyOnContinuedThinking is violated.' \
    '            || tok == sp.end_sampling' \
    '            || false'

# 13. F4: Dropping `c_text` from `continues_thinking` (`src/serve.rs`)
queue_job continues-drop-c-text check_mutant continues-drop-c-text serve.rs \
    'Invariant CapHitOnlyOnContinuedThinking is violated.' \
    '            || tok == sp.c_text' \
    '            || false'

# 14. F4: Dropping `msg_model` from `continues_thinking` (`src/serve.rs`)
queue_job continues-drop-msg-model check_mutant continues-drop-msg-model serve.rs \
    'Invariant CapHitOnlyOnContinuedThinking is violated.' \
    '            || tok == sp.msg_model' \
    '            || false'

# 15. F4: Dropping `role_stopped` latch (`src/serve.rs`)
queue_job drop-role-stopped check_mutant drop-role-stopped serve.rs \
    'ActionConforms' \
    '            self.role_stopped = true;' \
    '            self.role_stopped = false;'

# 16. F4: Recording `cap_tool_call` without a prior cap hit (`src/serve.rs`)
queue_job cap-tool-without-hit check_mutant cap-tool-without-hit serve.rs \
    'Invariant CapHitOnlyOnContinuedThinking is violated.' \
    '            if self.hit_at.is_some() && !self.cap_tool_call {' \
    '            if !self.cap_tool_call {'

# 17. #224: `committed_token` never rewrites a misplaced tool marker (`src/json_grammar.rs`)
queue_job no-marker-rewrite check_mutant no-marker-rewrite json_grammar.rs \
    'Invariant ToolHeaderOffered is violated.' \
    '        if tok != m.c_tool || !self.catalog.mask {' \
    '        if true {'

# 18. #224: the header mask lets the tool marker follow any header, not only an exact offered name (`src/json_grammar.rs`)
queue_job header-marker-any-name check_mutant header-marker-any-name json_grammar.rs \
    'Invariant MaskConforms is violated.' \
    '            return self.header_is_offered_name();' \
    '            return true;'

# 19. #224: the header mask lets a content marker follow name bytes (`src/json_grammar.rs`)
queue_job header-content-after-name check_mutant header-content-after-name json_grammar.rs \
    'Invariant MaskConforms is violated.' \
    '            return pos == 0 || lo == hi;' \
    '            return true;'

# 20. #224: the header mask lets any bytes into the header (`src/json_grammar.rs`)
queue_job header-any-bytes check_mutant header-any-bytes json_grammar.rs \
    'Invariant MaskConforms is violated.' \
    '        !bytes.is_empty() && lo < hi && self.catalog.continues(lo, hi, pos, bytes)' \
    '        !bytes.is_empty()'

# 21. #224: the drawn-token commit skips the marker rewrite (`src/serve.rs`, `observe_drawn_token`)
queue_job commit-skips-rewrite check_mutant commit-skips-rewrite serve.rs \
    'Invariant ToolHeaderOffered is violated.' \
    '            Some(grammar) if !self.think.is_forcing() => grammar.committed_token(raw_tok),' \
    '            Some(_) if !self.think.is_forcing() => raw_tok,'

# 22. #224: a verify round runs on past a rewritten marker (`src/serve.rs`)
queue_job verify-past-rewrite check_mutant verify-past-rewrite serve.rs \
    'ActionConforms' \
    '                                                        if obs != raw_tok' \
    '                                                        if false'

# 23. #224: a verify round runs on into a masked header or JSON body (`src/serve.rs`)
queue_job verify-into-mask check_mutant verify-into-mask serve.rs \
    'ActionConforms' \
    'let entered_mask = !guided_pilot && !json_lanes[si] && !a.next_token_unmasked();' \
    'let entered_mask = false;'

# 24. #224: a masked header counts as unmasked (only JSON is constrained) (`src/serve.rs`)
queue_job header-unmasked-lane check_mutant header-unmasked-lane serve.rs \
    'ActionConforms' \
    '        !self.tool_grammar.as_ref().is_some_and(|g| g.is_constrained())' \
    '        !self.tool_grammar.as_ref().is_some_and(|g| g.is_in_json())'

max_jobs=6
failed=0
total=${#names[@]}
idx=0
while (( idx < total )); do
    pids=()
    batch_indices=()
    while (( idx < total && ${#pids[@]} < max_jobs )); do
        eval "${cmds[$idx]}" &
        pids+=($!)
        batch_indices+=("$idx")
        idx=$(( idx + 1 ))
    done
    for bi in "${!pids[@]}"; do
        j=${batch_indices[$bi]}
        if ! wait "${pids[$bi]}"; then
            echo "FAILED: ${names[$j]}" >&2
            failed=1
        fi
    done
done

for j in "${!names[@]}"; do
    if [[ -f "$work/${names[$j]}/result" ]]; then
        cat "$work/${names[$j]}/result"
    fi
done

[[ $failed = 0 ]] || exit 1
echo "thinkcap traces conform to ThinkCap.tla; all $(( total - 1 )) pinned mutations of src/serve/think_cap.rs, src/serve.rs & src/json_grammar.rs rejected."
