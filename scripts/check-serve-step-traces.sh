#!/usr/bin/env bash
# Model-check decisions recorded at the serving scheduler's production planning entry point.
# With --replay, check a v5 JSONL capture from the GPU-backed scheduler test.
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
grep -Fq "5 passed; 0 failed" "$work/driver.log"
# Workloads of src/serve/step_trace.rs: the random walk on seeds 0..31 and u64::MAX, and on
# 415, 567 and 597 (budgets of one block and a part with two prefillers at the ceiling: c2a26ce
# passed the second over a 17th time); 18446744073709551614 the arrivals (W + 2 lanes, the full
# chunk), ...612 the same arrivals at a 48-token budget (the reserve at W - 1), and ...611 the
# built ceiling workload (a lane paused at W, two owed prefillers sharing one block and a part);
# ...613 the mixed-step walk (INK_MIXED_STEPS: 2 decoders and 24 prefillers, cap 64, mixing off
# for ticks 40..47).
arrivals=18446744073709551614 reserve=18446744073709551612 ceiling=18446744073709551611
mixed=18446744073709551613
for seed in {0..31} 18446744073709551615 415 567 597 $arrivals $reserve $ceiling $mixed; do dump_seed "$seed"; done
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
check_mutant late-reserve $reserve 'Some(dw) if dw + 1 >= self.max_bypass => self.max_bypass - 1,' 'Some(dw) if dw > self.max_bypass => self.max_bypass - 1,' 35
check_mutant stale-age $ceiling '*wait = (*wait).min(rested);' 'let _ = rested;' 33
check_mutant ignore-credit 1 'let share_owed = self.prefill_share > 0 && self.credit >= 0;' 'let share_owed = self.prefill_share > 0;' 4
check_mutant unclamped-time 1 'let t = elapsed_us.clamp(1, SHARE_CHARGE_CAP_US) as i64;' 'let t = elapsed_us as i64;' 34
# The aligned path. c2a26ce's rule: whole spans only, and an owed lane without one waits.
check_mutant owed-lane-waits $ceiling 'let every_owed_lane_has_a_whole_span = picked.len() >= ceiling_cnt;' 'let every_owed_lane_has_a_whole_span = true;' 33
check_mutant no-owed-token $ceiling 'reserved + min_t + ceiling_cnt.saturating_sub(idx + 1) > budget {' 'reserved + min_t > budget {' 93
check_mutant fit-at-budget 415 'reserved + min_t + ceiling_cnt.saturating_sub(idx + 1) > budget {' 'reserved + min_t + ceiling_cnt.saturating_sub(idx + 1) >= budget {' 1
check_mutant skip-unfit 415 'ceiling_cnt.saturating_sub(idx + 1) > budget {
                        break;' 'ceiling_cnt.saturating_sub(idx + 1) > budget {
                        continue;' 35
check_mutant block-short $ceiling 'let t = max_tokens.min(rem) / align * align;' 'let t = (max_tokens.min(rem) / align).saturating_sub(1) * align;' 37
check_mutant one-block-unaligned 1 'let aligned = block_align > 0 && budget >= block_align;' 'let aligned = block_align > 0 && budget > block_align;' 85
check_mutant leftover-youngest $arrivals 'for (i, min_t) in picked {' 'for (i, min_t) in picked.into_iter().rev() {' 5
check_mutant leftover-kept $arrivals 'leftover -= t - min_t;' 'let _ = t - min_t;' 5
# The contended prefill cap: the per-lane floor lifts it, and it never lengthens a step.
check_mutant cap-below-floor $reserve 'contended_prefill_limit.max(need_dec' 'contended_prefill_limit.min(need_dec' 1
check_mutant cap-ignored 11 'contended_prefill_limit.max(need_dec' 'usize::MAX.max(need_dec' 94
check_mutant floor-dropped 597 'contended_prefill_limit.max(need_dec.len() + need_pf.len())' 'contended_prefill_limit.max(1)' 111
# Mixed steps: a mixed step charges no class; the cap is lifted for owed prefillers.
check_mutant mixed-charges-credit $mixed 'let mixed_pending = None;' 'let mixed_pending = Some(StepClass::Prefill);' 1
check_mutant mixed-cap-ignores-ceiling $mixed 'let pf_b = raw_room.min(contended_prefill_limit.max(urgent_pf_tokens).max(first_pf_min));' 'let pf_b = raw_room.min(contended_prefill_limit.max(first_pf_min));' 33
