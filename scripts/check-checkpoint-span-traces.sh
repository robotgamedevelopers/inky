#!/usr/bin/env bash
# Model-check the production checkpoint rules (src/serve/checkpoint.rs) over real step-planner decisions against
# specs/ServeCheckpointSpanTrace.tla, then pin each single-line mutation of those rules to the frame TLC rejects.
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
: "${TLA2TOOLS_JAR:?set TLA2TOOLS_JAR to the pinned tla2tools.jar}"
jar=$(cd "$(dirname "$TLA2TOOLS_JAR")" && pwd)/$(basename "$TLA2TOOLS_JAR")
work=$(mktemp -d "${TMPDIR:-/tmp}/inky-ckpt-span.XXXXXX")
trap 'rm -rf "$work"' EXIT

cp "$root/specs/ServeCheckpointSpanTrace.tla" "$root/specs/ServeCheckpointSpanTrace.cfg" "$work/"
cat > "$work/ServeCheckpointSpanTraceData.tla" <<'TLA'
---- MODULE ServeCheckpointSpanTraceData ----
LOCAL INSTANCE Json
Frames == ndJsonDeserialize("frames.jsonl")
====
TLA

record_count() { awk 'END {print NR}' "$1"; }

# Expect TLC to explore one distinct state per frame and exhaust the queue, or, for a mutant, to reject frame $3.
check_trace() {
    local name=$1 expected=$2 witness=${3:-} status=0
    local log="$work/tlc.log"
    (cd "$work" && "${TLC_JAVA:-java}" -Xmx1g -XX:+UseParallelGC -cp "$jar" tlc2.TLC \
        -noGenerateSpecTE -workers 1 -metadir "$work/$name-states" ServeCheckpointSpanTrace) > "$log" 2>&1 || status=$?
    if [[ -n "$witness" ]]; then
        if [[ "$status" = 12 ]] &&
            grep -Eq '^Error: Invariant AgreesWithCheckpointRule is violated(\.| by the initial state:)$' "$log" &&
            grep -Fxq "frame = $witness" "$log"; then
            echo "$name: TLC rejected the mutated rule at frame $witness"
            return
        fi
    elif [[ "$status" = 0 ]] && grep -Fq 'Model checking completed. No error has been found.' "$log" &&
        tr -d ',' < "$log" | grep -E "^[0-9]+ states generated $expected distinct states found 0 states left on queue\.$" >/dev/null; then
        echo "$name: TLC checked all $expected frames"
        return
    fi
    cat "$log" >&2
    echo "$name: unexpected TLC result (exit $status, $expected frames)" >&2
    local frame
    frame=$(awk '/^frame = [0-9]+$/ {n=$3} END {print n}' "$log")
    if [[ -n "$frame" ]]; then
        sed -n "${frame}p" "$work/frames.jsonl" >&2
    fi
    return 1
}

# The step planner and the checkpoint rules, compiled alone (no Metal), as the serving scheduler calls them.
mkdir "$work/serve"
cp "$root/src/scheduler.rs" "$work/scheduler.rs"
cp -R "$root/src/scheduler" "$work/scheduler"
printf '%s\n' 'mod scheduler;' 'mod serve;' > "$work/driver.rs"
printf '%s\n' 'pub(crate) mod checkpoint;' > "$work/serve.rs"
compile() {
    rustc --edition 2021 --test --cfg standalone_checkpoint -A dead_code -A unexpected_cfgs \
        "$work/driver.rs" -o "$work/driver"
}
dump_seed() {
    INKY_CKPT_TRACE_OUT="$work/seed.jsonl" INKY_CKPT_TRACE_SEED="$1" \
        "$work/driver" --exact serve::checkpoint::trace::dump --ignored > "$work/driver.log" || {
            cat "$work/driver.log" >&2; return 1;
        }
    cat "$work/seed.jsonl" >> "$work/frames.jsonl"
    rm "$work/seed.jsonl"
}

cp "$root/src/serve/checkpoint.rs" "$work/serve/checkpoint.rs"
compile
"$work/driver" serve::checkpoint:: | tee "$work/driver.log"
grep -Eq "test result: ok\. [0-9]+ passed; 0 failed" "$work/driver.log"
# Seeds 0..39: one to four lanes, budgets of 64 to 4096 tokens, prompts across both EVERY strides; seeds = 3 mod 4
# run the split rule (INK_PREFILL_CKPT_SPLIT=1).
: > "$work/frames.jsonl"
for seed in {0..39}; do dump_seed "$seed"; done
check_trace production "$(record_count "$work/frames.jsonl")"

# Change only the checkpoint source in the temporary build; keep the generator, capture and specification.
check_mutant() {
    local name=$1 seed=$2 before=$3 after=$4 witness=$5
    MUT_FROM="$before" MUT_TO="$after" perl -0e '
        local $/; open my $in, "<", $ARGV[0] or die; my $src = <$in>;
        my $n = () = $src =~ /\Q$ENV{MUT_FROM}\E/g;
        $n == 1 or die "mutation target must occur exactly once in $ARGV[0]: $ENV{MUT_FROM}\n";
        $src =~ s/\Q$ENV{MUT_FROM}\E/$ENV{MUT_TO}/;
        open my $out, ">", $ARGV[1] or die; print $out $src;
    ' "$root/src/serve/checkpoint.rs" "$work/serve/checkpoint.rs"
    compile
    : > "$work/frames.jsonl"
    dump_seed "$seed"
    check_trace "$name" "$(record_count "$work/frames.jsonl")" "$witness"
}

# The split rule served with spans running through (the target ignores the switch).
check_mutant through-ignored 3 '    if through {
        pf_end' '    if true {
        pf_end' 1
# Spans run through, but the target stays the next checkpoint: the tail is a step of its own again.
check_mutant target-split 6 '    if through {
        pf_end' '    if false {
        pf_end' 1
# Only the first checkpoint inside a span is kept.
check_mutant first-only 6 '        out.push(c);
        p = c;' '        out.push(c);
        return out;' 2
# A checkpoint in the span's last block (the prompt checkpoint before its tail) not kept.
check_mutant last-block-dropped 6 'if c <= p || c >= p0 + t {' 'if c <= p || c + BLOCK >= p0 + t {' 1
# A crossed checkpoint keeps the state at the span's end.
check_mutant keep-at-end 6 'parts.push((lo, c, StateAt::Kept(c - p0)));' 'parts.push((lo, c, StateAt::End));' 1
# The prompt checkpoint loses its reason: a through span would not keep it.
check_mutant prompt-dropped 6 'if (prompt_ckpt > 0 && end == prompt_ckpt) || end == prompt_len {' 'if end == prompt_len {' 1
