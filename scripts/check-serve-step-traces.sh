#!/usr/bin/env bash
# Model-check decisions recorded at the serving scheduler's production planning entry point.
# With --replay, check a v3 JSONL capture from the GPU-backed scheduler test.
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
: "${TLA2TOOLS_JAR:?set TLA2TOOLS_JAR to the pinned tla2tools.jar}"
jar=$(cd "$(dirname "$TLA2TOOLS_JAR")" && pwd)/$(basename "$TLA2TOOLS_JAR")
work=$(mktemp -d "${TMPDIR:-/tmp}/inky-serve-step.XXXXXX")
trap 'rm -rf "$work"' EXIT

cp "$root/specs/ServeStepTrace.tla" "$root/specs/ServeStepTrace.cfg" "$work/"
cat > "$work/ServeStepTraceData.tla" <<'TLA'
---- MODULE ServeStepTraceData ----
LOCAL INSTANCE Json
Frames == ndJsonDeserialize("frames.jsonl")
====
TLA

record_count() { awk 'END {print NR}' "$1"; }

# Expect TLC to explore one distinct state per record and exhaust the queue.
check_trace() {
    local name=$1 expected=$2 witness=${3:-} status=0
    local log="$work/tlc.log"
    (cd "$work" && "${TLC_JAVA:-java}" -Xmx1g -XX:+UseParallelGC -cp "$jar" tlc2.TLC \
        -noGenerateSpecTE -workers 1 -metadir "$work/$name-states" ServeStepTrace) > "$log" 2>&1 || status=$?
    if [[ -n "$witness" ]]; then
        if [[ "$status" = 12 ]] &&
            grep -Eq '^Error: Invariant AgreesWithPlannerPolicy is violated(\.| by the initial state:)$' "$log" &&
            grep -Fxq "frame = $witness" "$log"; then
            echo "$name: TLC rejected the mutated planner at decision $witness"
            return
        fi
    elif [[ "$status" = 0 ]] && grep -Fq 'Model checking completed. No error has been found.' "$log" &&
        tr -d ',' < "$log" | grep -E "^[0-9]+ states generated $expected distinct states found 0 states left on queue\.$" >/dev/null; then
        echo "$name: TLC checked all $expected planner decisions"
        return
    fi
    cat "$log" >&2
    echo "$name: unexpected TLC result (exit $status, $expected input frames)" >&2
    local frame
    frame=$(awk '/^frame = [0-9]+$/ {n=$3} END {print n}' "$log")
    if [[ -n "$frame" ]]; then
        sed -n "${frame}p" "$work/frames.jsonl" >&2
    fi
    return 1
}

if [[ $# != 0 ]]; then
    [[ $# = 2 && "$1" = --replay ]] || { echo "usage: $0 [--replay TRACE.jsonl]" >&2; exit 2; }
    cp -- "$2" "$work/frames.jsonl"
    count=$(record_count "$work/frames.jsonl")
    [[ "$count" -gt 0 ]] || { echo "empty trace: $2" >&2; exit 1; }
    check_trace replay "$count"
    exit 0
fi

# Mirror the production module hierarchy so --test enables the very same recorder.
mkdir "$work/serve"
cp "$root"/src/serve/{step,step_trace}.rs "$work/serve/"
cat > "$work/driver.rs" <<'RUST'
mod scheduler;
mod serve;
RUST
cat > "$work/serve.rs" <<'RUST'
mod step;
#[path = "serve/step_trace.rs"]
mod scheduler_trace;
RUST

compile() { rustc --edition 2021 --test -A dead_code "$work/driver.rs" -o "$work/driver"; }
dump_seed() {
    local seed=$1
    INKY_SCHED_TRACE_OUT="$work/seed.jsonl" INKY_SCHED_TRACE_SEED="$seed" \
        "$work/driver" --exact serve::scheduler_trace::dump --ignored > "$work/driver.log" || {
            cat "$work/driver.log" >&2; return 1;
        }
    [[ $(grep -c '"kind":"plan"' "$work/seed.jsonl") = 64 ]] || {
        echo "seed $seed: expected 64 decisions" >&2; return 1;
    }
    cat "$work/seed.jsonl" >> "$work/frames.jsonl"
    rm "$work/seed.jsonl"
}

cp "$root/src/scheduler.rs" "$work/scheduler.rs"
cp -R "$root/src/scheduler" "$work/scheduler"
compile
"$work/driver" serve::scheduler_trace:: | tee "$work/driver.log"
grep -Fq "3 passed; 0 failed" "$work/driver.log"
# 18446744073709551614 is the arrivals workload (W + 2 lanes, src/serve/step_trace.rs).
for seed in {0..31} 18446744073709551615 18446744073709551614 18446744073709551613; do dump_seed "$seed"; done
check_trace production "$(record_count "$work/frames.jsonl")"

# Change only the scheduler source in the temporary build; keep the input generator,
# capture, and TLC specification identical to the green run.
check_mutant() {
    local name=$1 seed=$2 before=$3 after=$4 witness=$5
    MUT_FROM="$before" MUT_TO="$after" perl -0e '
        local $/; open my $in, "<", $ARGV[0] or die; my $src = <$in>;
        my $n = () = $src =~ /\Q$ENV{MUT_FROM}\E/g;
        $n == 1 or die "mutation target must occur exactly once in $ARGV[0]: $ENV{MUT_FROM}\n";
        $src =~ s/\Q$ENV{MUT_FROM}\E/$ENV{MUT_TO}/;
        open my $out, ">", $ARGV[1] or die; print $out $src;
    ' "$root/src/scheduler.rs" "$work/scheduler.rs"
    compile
    : > "$work/frames.jsonl"
    dump_seed "$seed"
    check_trace "$name" "$(record_count "$work/frames.jsonl")" "$witness"
}
# Seed 0 runs the tick policy (share 0); seed 1 runs the default share.
check_mutant never-preempt 0 'let prefill_ceiling = pw >= self.max_bypass && dw < pw;' 'let prefill_ceiling = false;' 31
check_mutant frozen-age 0 'self.wait_ticks[i] = self.wait_ticks[i].saturating_add(1);' 'self.wait_ticks[i] = self.wait_ticks[i];' 1
check_mutant late-reserve 18446744073709551614 'Some(dw) if dw + 1 >= self.max_bypass => self.max_bypass - 1,' 'Some(dw) if dw > self.max_bypass => self.max_bypass - 1,' 35
check_mutant stale-age 18446744073709551613 '*wait = (*wait).min(rested);' 'let _ = rested;' 33
check_mutant ignore-credit 1 'let share_owed = self.prefill_share > 0 && self.credit >= 0;' 'let share_owed = self.prefill_share > 0;' 4
check_mutant unclamped-time 1 'let t = elapsed_us.clamp(1, SHARE_CHARGE_CAP_US) as i64;' 'let t = elapsed_us as i64;' 34
check_mutant mixed-charges-credit 18446744073709551613 'let mixed_pending = None;' 'let mixed_pending = Some(StepClass::Prefill);' 1
