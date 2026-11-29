#!/usr/bin/env bash
# CPU-only: no Cargo, Metal, root or network access.
# Bind src/serve/pipeline.rs (the decode lookahead's bookkeeping) to specs/DecodePipeline.tla: compile it
# alone into scripts/pipeline-traces.rs, record seeded random walks of a simulated serve loop, and replay
# them through specs/DecodePipelineTrace.tla (every state satisfies the model's invariants, every step is
# one of its actions). Each named single-line mutation of the production file must fail TLC with its pinned
# error. `check-pipeline-traces.sh --list` prints the run names and runs nothing.
set -euo pipefail
mutants=(no-discard early-release lookahead-behind-host-read one-region admit-in-flight)
case ${1:-} in
    '') ;;
    --list) printf '%s\n' production "${mutants[@]}"; exit 0 ;;
    *) echo "usage: check-pipeline-traces.sh [--list]" >&2; exit 2 ;;
esac
root=$(cd "$(dirname "$0")/.." && pwd)
: "${TLA2TOOLS_JAR:?set TLA2TOOLS_JAR to the pinned tla2tools.jar}"
jar=$(cd "$(dirname "$TLA2TOOLS_JAR")" && pwd)/$(basename "$TLA2TOOLS_JAR")
work=$(mktemp -d "${TMPDIR:-/tmp}/inky-pipeline-traces.XXXXXX")
trap 'rm -rf "$work"' EXIT
seeds=${INKY_PIPELINE_SEEDS:-128}

setup() {
    mkdir "$work/$1"
    cp "$root"/specs/{DecodePipeline.tla,DecodePipelineTrace.tla,DecodePipelineTrace.cfg} "$work/$1/"
    cp "$root/src/serve/pipeline.rs" "$root/scripts/pipeline-traces.rs" "$work/$1/"
}
run_trace() {
    local dir=$1
    rustc --edition 2021 -A dead_code -C debug-assertions=on -C opt-level=1 "$dir/pipeline-traces.rs" -o "$dir/generate" \
        2> "$dir/rustc.log" || { cat "$dir/rustc.log" >&2; return 1; }
    "$dir/generate" "$seeds" 96 > "$dir/DecodePipelineTraceData.tla" 2> "$dir/walks.log" || { cat "$dir/walks.log" >&2; return 1; }
    (cd "$dir" && "${TLC_JAVA:-java}" -Xmx1g -XX:+UseSerialGC -cp "$jar" tlc2.TLC -noGenerateSpecTE -workers 1 \
        -metadir "$dir/states" -config DecodePipelineTrace.cfg DecodePipelineTrace.tla) > "$dir/tlc.log" 2>&1
}
mutate() {
    local dir=$1 from to
    case $2 in
        no-discard)
            from='if s.lanes.contains(&lane) && !s.dropped.contains(&lane) {'
            to='if false && s.lanes.contains(&lane) && !s.dropped.contains(&lane) {' ;;
        early-release)
            from='        !self.in_flight(lane)'
            to='        let _ = lane; true' ;;
        lookahead-behind-host-read)
            from='if newest.kind != StepKind::Decode || newest.host_reads {'
            to='if newest.kind != StepKind::Decode {' ;;
        one-region)
            from='region: (newest.region + 1) % DECODE_REGIONS'
            to='region: newest.region' ;;
        admit-in-flight)
            from='pub(crate) fn may_admit(&self) -> bool {
        self.q.is_empty()'
            to='pub(crate) fn may_admit(&self) -> bool {
        true' ;;
        *) echo "unknown mutant $2" >&2; return 1 ;;
    esac
    MUT_FROM="$from" MUT_TO="$to" perl -0pi -e \
        '$n = () = /\Q$ENV{MUT_FROM}\E/g; die "mutation target must occur exactly once\n" unless $n == 1; s/\Q$ENV{MUT_FROM}\E/$ENV{MUT_TO}/' \
        "$dir/pipeline.rs"
}
expected_for() {
    case $1 in
        no-discard)                 echo 'Action property StepConforms is violated.' ;;
        early-release)              echo 'Action property StepConforms is violated.' ;;
        lookahead-behind-host-read) echo 'Action property StepConforms is violated.' ;;
        one-region)                 echo 'Invariant NoWriteRace is violated.' ;;
        admit-in-flight)            echo 'Action property StepConforms is violated.' ;;
    esac
}

setup production
if ! run_trace "$work/production"; then cat "$work/production/tlc.log" >&2; exit 1; fi
grep -q 'Model checking completed. No error has been found.' "$work/production/tlc.log" || {
    cat "$work/production/tlc.log" >&2; exit 1;
}
echo "production: $(cat "$work/production/walks.log"); $(grep -E 'distinct states found' "$work/production/tlc.log")"
for m in "${mutants[@]}"; do
    setup "$m"
    mutate "$work/$m" "$m"
    expected=$(expected_for "$m")
    if run_trace "$work/$m"; then echo "ERROR: $m passed trace checking" >&2; exit 1; else status=$?; fi
    if [[ $status != 12 && $status != 13 ]] || ! grep -Fxq "Error: $expected" "$work/$m/tlc.log"; then
        cat "$work/$m/tlc.log" >&2; echo "ERROR: $m did not fail with pinned 'Error: $expected' (exit $status)" >&2; exit 1
    fi
    echo "$m rejected (TLC exit $status): Error: $expected"
done
