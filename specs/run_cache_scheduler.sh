#!/bin/sh
# Run exhaustive CacheScheduler safety + liveness checks on a bench;
# every positive run must exhaust with 0 errors and each reversed witness must fail for its own property.
set -eu

root=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)

if [ -n "${TLC_JAR:-}" ]; then
    jar=$TLC_JAR
elif [ -r "/opt/tla/tla2tools.jar" ]; then
    jar="/opt/tla/tla2tools.jar"
else
    jar="$HOME/sdk/tla/tla2tools.jar"
fi

if [ -n "${TLC_JAVA:-}" ]; then
    java_bin=$TLC_JAVA
elif [ -x "$HOME/sdk/bin/java" ]; then
    java_bin="$HOME/sdk/bin/java"
else
    java_bin="java"
fi

output=${TLC_OUTPUT:-"$PWD/tlc-cache-scheduler-results"}
workers=${TLC_WORKERS:-8}
# --list prints the run names and runs nothing (scripts/check-tla-tiers.sh reads it).
list=0
case ${1:-} in
    '') ;;
    --list) list=1 ;;
    *) echo "usage: run_cache_scheduler.sh [--list]" >&2; exit 2 ;;
esac
if [ "$list" = 0 ]; then
    mkdir -p "$output"
    output=$(CDPATH= cd -- "$output" && pwd)
    [ -r "$jar" ] || { echo "Missing TLC jar: $jar" >&2; exit 1; }
fi

now_ms() {
    if date +%s%3N 2>/dev/null | grep -Eq '^[0-9]+$'; then
        date +%s%3N
    else
        perl -MTime::HiRes=time -e 'printf "%d\n", int(time()*1000)'
    fi
}

check_run() {
    [ "$list" = 0 ] || { echo "$1"; return 0; }
    name=$1
    module=$2
    kind=${3:-pass}
    expected=${4:-}
    log="$output/$name.log"
    t0=$(now_ms)

    if (cd "$output" && "$java_bin" -XX:+UseParallelGC -Xmx8g -cp "$jar" tlc2.TLC \
        -noGenerateSpecTE -workers "$workers" -metadir "$output/$name-states" \
        -config "$root/$name.cfg" "$root/$module.tla") >"$log" 2>&1; then
        rc=0
    else
        rc=$?
    fi

    t1=$(now_ms)
    elapsed_ms=$(( t1 - t0 ))
    elapsed_s=$(awk -v ms="$elapsed_ms" 'BEGIN { printf "%.3f", ms / 1000.0 }')

    ok=true
    grep -Eq "^[0-9,]+ states generated, [0-9,]+ distinct states found" "$log" || ok=false
    grep -q "^Finished in " "$log" || ok=false

    case "$kind" in
        pass)
            [ "$rc" -eq 0 ] || ok=false
            if grep -q "^Error:" "$log"; then ok=false; fi
            grep -Fxq "Model checking completed. No error has been found." "$log" || ok=false
            grep -q "0 states left on queue\." "$log" || ok=false
            label="PASS"
            ;;
        invariant)
            [ "$rc" -ne 0 ] || ok=false
            [ "$(grep -c "^Error: " "$log" || true)" = "2" ] || ok=false
            grep -Fxq "Error: Invariant $expected is violated." "$log" || ok=false
            grep -Fxq "Error: The behavior up to this point is:" "$log" || ok=false
            grep -q "^State 2:" "$log" || ok=false
            label="$expected violated"
            ;;
        action)
            [ "$rc" -ne 0 ] || ok=false
            [ "$(grep -c "^Error: " "$log" || true)" = "2" ] || ok=false
            grep -Fxq "Error: Action property $expected is violated." "$log" || ok=false
            grep -Fxq "Error: The behavior up to this point is:" "$log" || ok=false
            grep -q "^State 2:" "$log" || ok=false
            label="$expected violated"
            ;;
        temporal)
            [ "$rc" -ne 0 ] || ok=false
            grep -Eq "^Error: Temporal propert(ies were|y [A-Za-z0-9_]+ was) violated\.$" "$log" || ok=false
            grep -Fq "$expected" "$log" || ok=false
            label="LiveRequestResolves violated"
            ;;
        named-temporal)
            [ "$rc" -ne 0 ] || ok=false
            if ! grep -Fxq "Error: Temporal property $expected was violated." "$log"; then
                # Older TLC omits the name. This config has exactly one temporal property.
                grep -Fxq "Error: Temporal properties were violated." "$log" || ok=false
                [ "$(awk '$1 == "PROPERTY" || $1 == "PROPERTIES" { print }' "$root/$name.cfg")" = "PROPERTY $expected" ] || ok=false
            fi
            grep -q '^State 2:' "$log" || ok=false
            label="$expected violated"
            ;;
        *)
            ok=false
            label="unknown"
            ;;
    esac

    if [ "$ok" != "true" ]; then
        echo "Unexpected result for $name (exit $rc); inspect $log" >&2
        exit 1
    fi

    counts=$(awk '/^[0-9,]+ states generated, [0-9,]+ distinct states found/ { print $1 " | " $4; exit }' "$log")
    printf "%s | %s | %s | %s\n" "$name" "$counts" "$elapsed_s" "$label"
}

[ "$list" = 1 ] || echo "run | generated | distinct | wall seconds | result"
check_run CacheScheduler CacheScheduler pass
check_run CacheSchedulerQueue CacheScheduler pass
check_run CacheSchedulerQueue2 CacheScheduler pass
check_run CacheSchedulerTwoPrefixes CacheScheduler pass
check_run CacheSchedulerRetention CacheScheduler pass
check_run ReusedBeforeOneOff CacheScheduler action ActionKeepReusedBeforeOneOff
check_run FreshBeforeExpired CacheScheduler action ActionKeepFreshBeforeExpired
check_run HostTrimLive CacheScheduler action ActionHostTrimProtectsLive
check_run DeferredHostTrim DeferredHostTrim pass
check_run HostTrimNoRetry DeferredHostTrim named-temporal ContendedDebtDrains
check_run HostTrimUnboundedGrowth DeferredHostTrim invariant DebtBound
check_run CacheSchedulerMaxPos8 CacheScheduler pass
check_run CacheSchedulerDecodePriority CacheScheduler pass
check_run CacheSchedulerQueuedBypass CacheScheduler pass
check_run CacheSchedulerBypass2 CacheScheduler pass
check_run CacheSchedulerMultiBlockSpan CacheScheduler pass
check_run CacheSchedulerOversizeWindow CacheScheduler pass
check_run CacheSchedulerCancelRestore CacheScheduler pass
check_run CacheSchedulerPrefillShare CacheScheduler pass
check_run CacheSchedulerPrefillShare23 CacheScheduler pass
check_run CancelInStep CacheScheduler invariant StepBlocksInMemoryAndOwned
check_run CancelInRestore CacheScheduler invariant StepBlocksInMemoryAndOwned
check_run RestoreSplitBudget CacheScheduler temporal 'a :> "Restoring" @@ b :> "Restoring"'
check_run BoundaryWindowDropped CacheScheduler invariant LaneHistoryCovered
check_run UnprunedWindow CacheScheduler invariant BudgetsAndReservations
check_run DecodeStalledByPrefill CacheScheduler action ActionDecodePriority
check_run QueuedBypassedByStep CacheScheduler invariant BypassBoundHolds
check_run DeferredTied429 CacheScheduler action ActionNoQueuedRefusal
check_run EagerHotWriteback CacheScheduler action ActionLazyColdWriteback
check_run StartStateDropped CacheScheduler invariant StartPointsKept
check_run DecodeBlockSealed CacheScheduler invariant NoDecodeBlocksSealed
check_run WritebackClobbered CacheScheduler action ActionWritebackProtected
check_run SpillDisabled CacheScheduler invariant ColdBlocksSpillable
check_run SealedShortLength CacheScheduler invariant SealedValid
check_run DirtyPrivTail CacheScheduler invariant UnsealedPrivateInvisibleZero
check_run StaleRefCount CacheScheduler invariant RefCountMatchesReferrers
check_run StepOverBudget CacheScheduler invariant StepBudgetHolds
check_run QueueOverflow CacheScheduler invariant QueueBounded
check_run SealedMutated CacheScheduler action ActionSealedImmutable
check_run PrefillShareStarved CacheScheduler invariant PrefillShareFloor
check_run DecodeShareStarved CacheScheduler invariant DecodeShareFloor
check_run ShareTargetInfeasible CacheScheduler invariant PrefillShareFloor
