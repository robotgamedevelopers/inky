#!/usr/bin/env bash
# zsh specs/run_tlc.zsh remains a supported entry point. The queue uses Bash 3+.
if [ -z "${BASH_VERSION:-}" ]; then exec bash "$0" "$@"; fi
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")" && pwd)
self=$root/run_tlc.zsh
jar=${TLC_JAR:-$HOME/sdk/tla/tla2tools.jar}
java=${TLC_JAVA:-$HOME/sdk/bin/java}
mode=run
case ${1:-} in
    '') ;;
    --list) mode=list ;;
    --one) mode=one ;;  # internal: one queued run, started by xargs below
    *) echo >&2 "usage: run_tlc.zsh [--list]"; exit 2 ;;
esac
if [[ $mode != list ]]; then
    output=${TLC_OUTPUT:-$PWD/tlc-results}
    mkdir -p "$output"
    output=$(cd -- "$output" && pwd)
    [[ -r "$jar" ]] || { echo >&2 "Missing TLC jar: $jar"; exit 1; }
    if [[ $mode = run ]] && command -v rustc >/dev/null 2>&1; then
        (cd "$root/.." && rustc --version >/dev/null)
    fi
fi

# TLC_ONLY=<modules> runs only the checks of those modules; TLC_EXCEPT=<modules> runs every other check (comma lists).
# TLC_NIGHTLY_ONLY=1 selects only the slow nightly checks (PrefixTree, StartTails3) and PrefixTree trace mutants.
# TLC_NAMES=<checks> runs only the named checks, TLC_EXCEPT_NAMES=<checks> leaves the named checks out (comma lists of
# check names, the first word after check). TLC_CHECK_WORKERS (default 1) is the TLC -workers of every check, so a
# heavy check alone in a CI job can use the whole runner.
# scripts/check-tla.sh splits its layout part this way into parallel CI jobs. A selection that runs nothing, or names
# a module or check that does not exist, fails.
only=${TLC_ONLY:-} except=${TLC_EXCEPT:-} nightly_only=${TLC_NIGHTLY_ONLY:-} ran=0
only_names=${TLC_NAMES:-} except_names=${TLC_EXCEPT_NAMES:-}
check_workers=${TLC_CHECK_WORKERS:-1}
[[ $check_workers =~ ^[1-9][0-9]*$ ]] || { echo >&2 "run_tlc.zsh: TLC_CHECK_WORKERS must be a positive integer"; exit 1; }
seen=, seen_names=,
queue=()

now() { perl -MTime::HiRes=time -e 'print time'; }
elapsed_since() { perl -MTime::HiRes=time -e 'printf "%.3f", time - $ARGV[0]' "$1"; }

# Compile the production prefix walk with the host slot records. Each case gets
# its own model and generated trace, so concurrent runs never modify the checkout.
prepare_prefix_trace() {
    local name=$1 dir=$2 from to
    cp "$root"/{PrefixTree.tla,PrefixTreeTrace.tla,PrefixTreeTrace.cfg} "$dir/"
    cp "$root/../src/prefix.rs" "$dir/"
    case $name in
        mutant-no-evict)
            from='.filter(|(_, h)| h.entries().any(|e| self.records.generation(e.slot(), e.kind()) != Some(e.generation())))'
            to='.filter(|(_, _h)| false)' ;;
        mutant-full-match)
            from='!tokens.is_empty() && m.at == tokens.len()'
            to='false && m.at == tokens.len()' ;;
        mutant-ref-leak)
            from='self.records.drop_ref(e.slot(), e.kind(), e.generation())'
            to='Ok::<(), BlockError>(())' ;;
        mutant-kind-mixup)
            from='self.records.generation(e.slot(), e.kind()) != Some(e.generation())'
            to='self.records.generation(e.slot(), BlockKind::Full) != Some(e.generation())' ;;
    esac
    if [[ -n ${from:-} ]]; then
        MUT_FROM="$from" MUT_TO="$to" perl -0pi -e \
            's/\Q$ENV{MUT_FROM}\E/$ENV{MUT_TO}/ or die "plant not applied\n"' "$dir/prefix.rs"
    fi
    printf '%s\n' 'extern crate blocks;' 'mod prefix;' > "$dir/main.rs"
    rustc --edition=2021 --extern blocks="$dir/libblocks.rlib" -A dead_code --test "$dir/main.rs" -o "$dir/walk"
    rm -f "$dir/PrefixTreeTraceData.tla"
    INKY_PREFIX_TRACE_OUT="$dir/PrefixTreeTraceData.tla" "$dir/walk" \
        --exact prefix::tests::prefix_trace_dump --ignored > "$dir/walk.log"
    grep -Fq 'test result: ok. 1 passed;' "$dir/walk.log" && [[ -s "$dir/PrefixTreeTraceData.tla" ]] || { echo >&2 "prefix trace dump failed: $name"; exit 1; }
}

# Use the same address generator as "inky inblock-trace", without linking Metal.
prepare_inblock_trace() {
    local name=$1 dir=$2
    cp "$root/InBlockTrace.tla" "$root/$name.cfg" "$dir/"
    printf '%s\n' 'fn main() -> std::io::Result<()> {' \
        '    blocks::write_inblock_trace(&std::env::args().nth(1).unwrap())' '}' > "$dir/main.rs"
    rustc --edition=2021 --extern blocks="$dir/libblocks.rlib" "$dir/main.rs" -o "$dir/generate"
    rm -f "$dir/InBlockTraceData.tla"
    "$dir/generate" "$dir/InBlockTraceData.tla"
}

# Use the same address generator as "inky kv4-layout-trace", without linking Metal.
prepare_kv4_trace() {
    local name=$1 dir=$2
    cp "$root/Kv4LayoutTrace.tla" "$root/$name.cfg" "$dir/"
    printf '%s\n' 'fn main() -> std::io::Result<()> {' \
        '    blocks::write_kv4_layout_trace(&std::env::args().nth(1).unwrap())' '}' > "$dir/main.rs"
    rustc --edition=2021 --extern blocks="$dir/libblocks.rlib" "$dir/main.rs" -o "$dir/generate"
    rm -f "$dir/Kv4LayoutTraceData.tla"
    "$dir/generate" "$dir/Kv4LayoutTraceData.tla"
}

# Use the same generator as "inky verify-window-trace", without linking Metal.
prepare_verify_window_trace() {
    local name=$1 dir=$2
    cp "$root/VerifyWindowRing.tla" "$root/VerifyWindowRingTrace.tla" "$root/$name.cfg" "$dir/"
    printf '%s\n' 'fn main() -> std::io::Result<()> {' \
        '    blocks::write_verify_window_trace(&std::env::args().nth(1).unwrap())' '}' > "$dir/main.rs"
    rustc --edition=2021 --extern blocks="$dir/libblocks.rlib" "$dir/main.rs" -o "$dir/generate"
    rm -f "$dir/VerifyWindowRingTraceData.tla"
    "$dir/generate" "$dir/VerifyWindowRingTraceData.tla"
}

# run_one NAME MODULE EXPECTED KIND: one TLC run; EXPECTED is - for a run that must pass. Its table row goes to
# $output/NAME.result, which exists only when the run gave exactly the expected result.
run_one() {
    local name=$1 module=$2 expected=$3 kind=$4 log="$output/$1.log"
    local specdir=$root config=$name workers=$check_workers
    if [[ $name = PrefixTreeNightly ]]; then workers=${TLC_WORKERS:-1}; fi
    if [[ $expected = - ]]; then expected=; fi
    if [[ $module = PrefixTreeTrace || $module = InBlockTrace || $module = Kv4LayoutTrace || $module = VerifyWindowRingTrace ]]; then
        specdir=$output/$name-trace
        mkdir -p "$specdir"
        rustc --edition=2021 --cfg standalone_blocks --crate-type rlib \
            "$root/../src/blocks.rs" -o "$specdir/libblocks.rlib"
        if [[ $module = PrefixTreeTrace ]]; then
            config=PrefixTreeTrace
            prepare_prefix_trace "$name" "$specdir"
        elif [[ $module = Kv4LayoutTrace ]]; then
            prepare_kv4_trace "$name" "$specdir"
        elif [[ $module = VerifyWindowRingTrace ]]; then
            prepare_verify_window_trace "$name" "$specdir"
        else
            prepare_inblock_trace "$name" "$specdir"
        fi
    fi
    local started elapsed rc
    local jvm_tmp="$output/$name-tmp"
    mkdir -p "$jvm_tmp" "$output/$name-states"
    local te_arg=()
    if "$java" "-Djava.io.tmpdir=$jvm_tmp" -cp "$jar" tlc2.TLC -h 2>&1 | grep -Fq -- '-noGenerateSpecTE'; then
        te_arg=(-noGenerateSpecTE)
    fi
    started=$(now)
    if [[ $kind = simulation ]]; then
        "$java" "-Djava.io.tmpdir=$jvm_tmp" -XX:+UseParallelGC -Xmx4g -cp "$jar" tlc2.TLC ${te_arg[@]+"${te_arg[@]}"} \
            -workers 1 -metadir "$output/$name-states" -simulate num=256 -depth 128 -seed 431273 \
            -config "$root/$name.cfg" "$root/$module.tla" >"$log" 2>&1
        grep '^Progress: .*256 traces generated (trace length: mean=128,' "$log" > "$output/$name.result"
        return
    fi
    if "$java" "-Djava.io.tmpdir=$jvm_tmp" -XX:+UseParallelGC -Xmx4g -cp "$jar" tlc2.TLC ${te_arg[@]+"${te_arg[@]}"} \
        -workers "$workers" -metadir "$output/$name-states" \
        -config "$specdir/$config.cfg" "$specdir/$module.tla" >"$log" 2>&1; then
        rc=0
    else
        rc=$?
    fi
    elapsed=$(elapsed_since "$started")
    if [[ $kind = trace-mutant ]]; then
        if [[ $rc -eq 0 ]] || ! grep -Fxq "Error: $expected." "$log"; then
            echo >&2 "$name failed to produce its $expected witness; inspect $log"
            exit 1
        fi
        printf "%s | red as required (%s)\n" "$name" "$expected" > "$output/$name.result"
        return
    fi
    local ok=true
    # An initial-state violation stops before TLC prints a state count.
    if [[ $kind != initial ]]; then
        grep -Eq "^[0-9,]+ states generated, [0-9,]+ distinct states found" "$log" || ok=false
    fi
    grep -q "^Finished in " "$log" || ok=false
    if [[ -n "$expected" ]]; then
        [[ $rc -ne 0 ]] || ok=false
        # An initial-state violation is one Error line. A reached state adds
        # "The behavior up to this point is:" so the count is two.
        local want_errors=2
        if [[ $kind = initial ]]; then
            want_errors=1
        fi
        [[ $(grep -c "^Error: " "$log" || true) = $want_errors ]] || ok=false
        if [[ $kind = temporal ]]; then
            # Older TLC reports an unnamed temporal violation. The witness
            # config must name precisely the requested property in that case.
            if ! grep -Fxq "Error: Temporal property $expected was violated." "$log"; then
                grep -Fxq "Error: Temporal properties were violated." "$log" || ok=false
                [[ $(awk '/^PROPERTY / {print substr($0,10)}' "$root/$name.cfg") = "$expected" ]] || ok=false
            fi
            grep -Fxq "Error: The following behavior constitutes a counter-example:" "$log" || ok=false
            grep -Eq '^State [0-9]+: Stuttering$' "$log" || ok=false
        elif [[ $kind = initial ]]; then
            grep -Fxq "Error: Invariant $expected is violated by the initial state:" "$log" || ok=false
        else
            grep -Fxq "Error: Invariant $expected is violated." "$log" || ok=false
            grep -Fxq "Error: The behavior up to this point is:" "$log" || ok=false
        fi
        if [[ $kind != initial ]]; then
            grep -q "^State 2:" "$log" || ok=false
        fi
    else
        [[ $rc -eq 0 ]] || ok=false
        if grep -q "^Error:" "$log"; then ok=false; fi
        grep -Fxq "Model checking completed. No error has been found." "$log" || ok=false
        if [[ $module = InBlockTrace ]]; then
            # SmallTrace (48) + MetalFull (240) + MetalWin (1,200) = 1,488 distinct states.
            grep -Eq '^[0-9,]+ states generated, 1,?488 distinct states found, 0 states left on queue\.' "$log" || ok=false
        elif [[ $module = Kv4LayoutTrace ]]; then
            # Kv4FullTrace (720) + Kv4WinTrace (360) + Kv4DcTrace (144) = 1,224 distinct states.
            grep -Eq '^[0-9,]+ states generated, 1,?224 distinct states found, 0 states left on queue\.' "$log" || ok=false
        fi
    fi
    if [[ $ok != true ]]; then
        echo >&2 "Unexpected result for $name (exit $rc); inspect $log"
        exit 1
    fi
    if [[ $module = InBlockTrace ]] && ! cmp -s "$specdir/InBlockTraceData.tla" "$root/InBlockTraceData.tla"; then
        echo >&2 "InBlockTraceData.tla is stale; regenerate it with inky inblock-trace. Fresh trace: $specdir/InBlockTraceData.tla"
        exit 1
    fi
    if [[ $module = Kv4LayoutTrace ]] && ! cmp -s "$specdir/Kv4LayoutTraceData.tla" "$root/Kv4LayoutTraceData.tla"; then
        echo >&2 "Kv4LayoutTraceData.tla is stale; regenerate it with inky kv4-layout-trace. Fresh trace: $specdir/Kv4LayoutTraceData.tla"
        exit 1
    fi
    if [[ $module = VerifyWindowRingTrace ]] && ! cmp -s "$specdir/VerifyWindowRingTraceData.tla" "$root/VerifyWindowRingTraceData.tla"; then
        echo >&2 "VerifyWindowRingTraceData.tla is stale; regenerate it with inky verify-window-trace. Fresh trace: $specdir/VerifyWindowRingTraceData.tla"
        exit 1
    fi
    local counts
    if [[ $kind = initial ]]; then
        counts="- | -"
    else
        counts=$(awk "/^[0-9,]+ states generated, [0-9,]+ distinct states found/ { print \$1 \" | \" \$4 }" "$log")
    fi
    printf "%s | %s | %s | %s\n" "$name" "$counts" "$elapsed" "${expected:-PASS}" > "$output/$name.result"
}
if [[ $mode = one ]]; then run_one "${@:2}"; exit 0; fi

select_check() {
    local name=$1 module=$2 expected=${3:-} kind=${4:-invariant}
    seen_names="$seen_names$name,"
    if [[ -n $only && ",$only," != *",$module,"* ]] || [[ -n $except && ",$except," == *",$module,"* ]]; then
        return 0
    fi
    if [[ -n $only_names && ",$only_names," != *",$name,"* ]] || [[ -n $except_names && ",$except_names," == *",$name,"* ]]; then
        return 0
    fi
    ran=$(( ran + 1 )); seen="$seen$module,"
    queue+=("$name" "$module" "${expected:--}" "$kind")
}

check() {
    [[ -z $nightly_only ]] || return 0
    select_check "$@"
}

check_nightly() {
    if [[ -n $nightly_only || ${TLA_NIGHTLY:-0} = 1 || -n ${TLC_NIGHTLY:-} ]]; then
        select_check "$@"
    fi
}

check PrefixTreeFast PrefixTree
check PrefixTreeEvictFast PrefixTree
check PrefixTreeShallow PrefixTree DeepestStart
check PrefixTreeStale PrefixTree ResultLive
check PrefixTreeKindMixup PrefixTree ResultLive
check PrefixTreeFirstToken PrefixTree MatchExact
check PrefixTreeAnyParent PrefixTree ResultIsStart
check PrefixTreePartial PrefixTree StartOnBoundary
check PrefixTreeLeak PrefixTree RefsSettledAfterSeek
check PrefixTreeReuseHeld PrefixTree HeldNeverStale
check PrefixTreeStaleInsert PrefixTree NoBadInsert
check PrefixTreeTrace PrefixTreeTrace
# The 21-node full config has at least 6^20 slot assignments. Nightly CI
# exhausts bounded branching with slot reuse (PrefixTreeNightly) and simulates
# the explicit 21-sealed-node PrefixTree.cfg configuration under one switch (TLA_NIGHTLY=1).
check_nightly PrefixTreeNightly PrefixTree
check_nightly PrefixTree PrefixTree - simulation
check_nightly mutant-no-evict PrefixTreeTrace 'Deadlock reached' trace-mutant
check_nightly mutant-full-match PrefixTreeTrace 'Deadlock reached' trace-mutant
check_nightly mutant-ref-leak PrefixTreeTrace 'Invariant PoolBooks is violated' trace-mutant
check_nightly mutant-kind-mixup PrefixTreeTrace 'Deadlock reached' trace-mutant
check BlockLayout3 BlockLayout
check BlockLayout4 BlockLayout
check BlockLayoutHigh BlockLayout
check BlockLayoutKv8 BlockLayout
check StaleEntry BlockLayout GenerationMatches
check WindowOffByOne BlockLayout WindowCovered
check FullDropped BlockLayout FullCovered
check SpanTooSmall BlockLayout SpanPinned
check StartReleased BlockLayout StartRetained
check TailNotZeroed BlockLayout TailPrivateZero
check WrongTableIndex BlockLayout TableIndex
check Truncate32 BlockLayout Address64
check SlotOverlap BlockLayout Address64
check SlabWord SlabWord
check SlabWordKv8 SlabWord
check SlabWordUnmasked SlabWord ShaderPtrResolves
check SlabWordWrongBind SlabWord ShaderPtrResolves
check SlabWordOverflow SlabWord NoOffsetClobbersSlab
check SlabWordFifthSlab SlabWord SlabCountBounded
check BlockedSlab3 BlockedSlab
check BlockedSlab4 BlockedSlab
check BlockedSlabFlatGrow BlockedSlab SyncedMatchesCpu
check BlockedSlabNoReuseZero BlockedSlab CleanSlotZeroed
check BlockedSlabMissedDirty BlockedSlab SyncedMatchesCpu
check VecAlloc10 VecAlloc
check VecAlloc7 VecAlloc
check VecAlloc6 VecAlloc NoPoolExhaustion
check VecAllocUnpinnedWeak VecAlloc NeverOverwritesLive
check VerifyRollback VerifyRollback
check VerifyOffByOneCs VerifyRollback ConvMatchesSequential
check VerifyKeepRejectedKv VerifyRollback RejectedTailRestored
check VerifySealRejected VerifyRollback NoRejectedSeal
check KvDiskTier KvDiskTier
check KvDiskNoOverlap KvDiskTier SplitBoundaryAligned
check KvDiskStagingRace KvDiskTier StagingHalfSafe
check SwaRing SwaRing
check SwaRingShortWriteback SwaRing RingHoldsExactWindow
check SpanPins512 SpanPins
check SpanPins17 SpanPins Covered
check SpanPinsOverBound SpanPins BoundHolds
check SpanPinsMax24 SpanPins MaximumIs25
# Serve step planner bypass bound (src/scheduler.rs ServeStepPlanner): independent ghost, exact counter.
check ServeStepBypassW1 ServeStepBypass
check ServeStepBypassW1Ticks ServeStepBypass
check ServeStepBypass3 ServeStepBypass
check ServeStepBypass4 ServeStepBypass
check ServeStepBypassTicks ServeStepBypass
check ServeStepBypassW3 ServeStepBypass
check BypassOldRuleW1 ServeStepBypass BypassBound
check BypassOldRule ServeStepBypass BypassBound
check BypassOldRuleBackpressure ServeStepBypass BypassBound
check BypassNoReserveW1 ServeStepBypass BypassBound
check BypassNoReserve ServeStepBypass BypassBound
check BypassStaleAge ServeStepBypass BypassBound
check BypassNeverPreempt ServeStepBypass BypassBound
check BypassShareOverCeiling ServeStepBypass BypassBound
check BypassSmallBudget ServeStepBypass BypassBound
check BypassSmallBudgetW2 ServeStepBypass BypassBound
check BypassAlignedWait ServeStepBypass BypassBound
# Serve's block allocation after the plan (ServeStepPlanner::unserve): ServeStepBypass plus a deferral step.
# Fold into ServeStepBypass once PR 222 lands.
check ServeStepDeferW1 ServeStepDefer
check ServeStepDeferW1Ticks ServeStepDefer
check ServeStepDefer3 ServeStepDefer
check ServeStepDefer4 ServeStepDefer
check ServeStepDeferTicks ServeStepDefer
check ServeStepDeferW3 ServeStepDefer
check DeferAgePlusOneW1 ServeStepDefer BypassBound
check DeferAgePlusOne ServeStepDefer BypassBound
check DeferAgePlusOneTicks ServeStepDefer BypassBound
check GroupedLayout3 GroupedLayout
check GroupedLayout4 GroupedLayout
check LocalMatch GroupedLayout VisitedKeys
check DonorWindow GroupedLayout VisitedKeys
check TilePartial GroupedLayout OrderedPartials
check Restage GroupedLayout StagedOnce
check StalledTraversal GroupedLayout TraversalCompletes temporal
check AdvanceUnfair GroupedLayout TraversalCompletes temporal
# Negative control: the redundant-load mutant must keep both output invariants,
# so only StagedOnce can see it. Restage above proves the same mutant is live.
check RestageOutputs GroupedLayout
check SplitArena3 SplitArena
check SplitArena4 SplitArena
check SplitArena6 SplitArena
check SplitEdgeDropped SplitArena CombineReadsOwn
check SplitRowsUnbounded SplitArena WritesInArena
check SplitPrefillDecodePart SplitArena DecodeLogitsIntact
check SplitPrefillUnfloored SplitArena RowsPositive initial
check StartTails2 StartTails
check LaneStaleGen StartTails LaneCovered
check UnheldWindow StartTails StartRetained
check PrunedUnderStart StartTails StartRetained
check TailOverread StartTails ReadsWritten
check ReuseNotZeroed StartTails TailPrivateZero
check DanglingHead StartTails HeadsConsistent
# Three slots per kind takes about a minute on one worker: the nightly workflow runs it via layout-nightly.
check_nightly StartTails3 StartTails
check PoisonGate3 PoisonGate
check PoisonGate4 PoisonGate
check PoisonUnguarded PoisonGate NoFalsePoison
check PoisonNoSave PoisonGate LiveIntact
check PoisonOwnedOnly PoisonGate Coverage
check PoisonNoZero PoisonGate NoFalsePoison
check ScratchTail3 ScratchTail
check ScratchTail4 ScratchTail
check ScratchTailOneSpan ScratchTail
check ScratchTailNoZero ScratchTail NoForeignRead
check InBlock InBlock
check InBlockKv8 InBlock
check InBlockMajor InBlock Ordered
check InBlockMajorCollide InBlock NoCollision
check InBlockAddrCol InBlock NoCollision
check InBlockTrace InBlockTrace
check InBlockTraceKv8 InBlockTrace
check Kv4Layout3 Kv4Layout
check Kv4Layout4 Kv4Layout
check Kv4LayoutRowOverlap Kv4Layout NoCollision
check Kv4LayoutScaleOut Kv4Layout Inside
check Kv4LayoutDcCollide Kv4Layout NoCollision
check Kv4LayoutTrace Kv4LayoutTrace
check SparseTopk3 SparseTopk
check SparseTopk4 SparseTopk
check SparseTopk5 SparseTopk
check SparseTopkNoPassthrough SparseTopk PassthroughExact
check SparseTopkStaleSketch SparseTopk SketchesFreshBeforeScore
check SparseTopkSpillDirty SparseTopk SketchesFreshBeforeScore
check SparseTopkMixedJump SparseTopk SketchesFreshBeforeScore
check SparseTopkBadRank SparseTopk TopKOptimal
check SparseTopkChunkDrop SparseTopk TopKOptimal
check SparseTopkLayoutOverlap SparseTopk SketchLayoutDisjoint
check SparseTopkDroppedAnchor SparseTopk AnchorsAndRecentPinned
check SparseTopkDroppedRecent SparseTopk AnchorsAndRecentPinned
check SparseTopkUnsorted SparseTopk SelectedSortedUnique
check KvStitch3 KvStitch
check KvStitch4 KvStitch
check KvStitchCrossNs KvStitch NamespaceIsolated
check KvStitchDanglingEvict KvStitch StitchedSlotLive
check KvStitchShortHeal KvStitch HealingWindowCovered
check KvStitchShortLeftHeal KvStitch HealingWindowCovered
check KvStitchContaminate KvStitch ExactCacheUncontaminated
check KvStitchNoQuarantine KvStitch QuarantinedIkvDisabled
check ApproxStarts ApproxStarts
check ApproxStartsIgnoreOwner ApproxStarts ApproxOwned
check ApproxStartsIntoExact ApproxStarts ExactOnlyExact
check ApproxStartsExactMode ApproxStarts ApproxOwned
check ApproxStartsAnonymous ApproxStarts ApproxOwned
check ApproxStartsRestitch ApproxStarts NoChainedStitch
check ChunkedCommit ChunkedCommit
check ChunkedCommit2 ChunkedCommit
check ChunkedCommitLastOnly ChunkedCommit OkImpliesAllDone
check ChunkedCommitEarlyTail ChunkedCommit SampleAfterChunks
check ChunkedCommitNoDrain ChunkedCommit DrainedBeforeEncode
check ChunkedCommitLateWrite ChunkedCommit NoWriteRace
check VerifyWindowRing3 VerifyWindowRing
check VerifyWindowRing4 VerifyWindowRing
check VerifyWindowSyncPrevPos VerifyWindowRing SyncTargetResident
check VerifyWindowSyncBeforePrune VerifyWindowRing GpuNoDanglingSlot
check VerifyWindowOverPrune VerifyWindowRing NextStepWindowResident
check VerifyWindowRingTrace VerifyWindowRingTrace
check CardStartLease CardStartLease
check CardStartLeaseHardPin CardStartLease NoFalseExhaustion
check CardStartLeaseIgnoreLease CardStartLease LeasedProtectedWhenUnleasedSuffices
check CardStartLeaseKeepOldTurns CardStartLease PriorTurnImmediatelyUnleased
check CardStartLeaseAdmitStrips CardStartLease NoSavePreservesPriorTurnLease
check CardStartLeaseLeaseEvery CardStartLease EveryOnlyNeverLeased
check CardStartLeaseNoHold CardStartLease HeldLatestStartLeased
check CardStartLeaseNoRefresh CardStartLease ReleasedStartLeasedForWindow
check CardStartLeaseCancelKeeps CardStartLease CancelledCardNeverLeased
check CardStartLeaseRetention CardStartLease
check CardStartLeaseIgnoreCredit CardStartLease RecentKeptOverStaleWhenUnleased
check CardStartLeaseCreditOverLease CardStartLease LeasedProtectedWhenUnleasedSuffices
check CardStartLeaseSupersedeLatest CardStartLease SupersededNeverLeased
check GpuStepTimeout GpuStepTimeout
check GpuStepTimeoutEarlyReclaim GpuStepTimeout PinSafety
check GpuStepTimeoutFastFailQueue GpuStepTimeout QueuedPreservedAcrossCompletedPinHold
check GpuStepTimeoutLeakQueueOnError GpuStepTimeout QueuedFailedOnGpuErrorOrShutdown
check GpuStepTimeoutBadQueuedCount GpuStepTimeout MetricsQueuedExact
check KvPoolCap KvPoolCap
check KvPoolCapLanesClamp KvPoolCap LanesUnclampedWhenCapFits
check KvPoolCapStarveWindow KvPoolCap SlidingWindowUnlocked
check KvPoolCapAdmitOverPool KvPoolCap QueuedAlwaysPoolSatisfiable
check KvPoolCapDeferWithoutEvict KvPoolCap EvictBeforeDefer
check KvPoolCapSubRolloverStranded KvPoolCap SubRolloverPaired
check KvPoolCapHostOverride KvPoolCap
check KvPoolCapIgnoreHostOverride KvPoolCap HostRetentionInsideBudget
check KvPoolCapIgnoreHostOverrideCapped KvPoolCap HostRetentionInsideBudget
# The two K/V slot classes at the code's carve, and what holds the window class (src/serve/block_cache.rs
# release_superseded_turn_starts, INK_RELEASE_SUPERSEDED_STARTS). KvWindowPins and the KeepSuperseded witness run
# at the production slot ratio with 16 window slots a start; the rest at a small capacity.
check KvWindowPins KvWindowPins
check KvWindowPinsSmall KvWindowPins
check KvWindowPinsKeepSuperseded KvWindowPins WaitingCardKeepsNewestStart
check KvWindowPinsSmallKeepSuperseded KvWindowPins WaitingCardKeepsNewestStart
check KvWindowPinsUnbounded KvWindowPins ChainPinsBounded
check KvWindowPinsReleaseAll KvWindowPins CompletedTurnKeepsItsStart
check KvWindowPinsCancelReleases KvWindowPins CancelledTurnKeepsItsStart
check ThinkCap ThinkCap
check ThinkCapReach ThinkCap NoCapToolAnswerReached
check ThinkCapReentryHole ThinkCap NoDeadThinkingAtStop
check ThinkCapNestedCThinkFree ThinkCap BridgeCountedAsNeither
check ThinkCapDraftBoundaryHole ThinkCap ThinkBanAndDraftExact
check ThinkCapNoHalfCap ThinkCap ThinkBanAndDraftExact initial
check ThinkCapThirdCap ThinkCap NoDeadThinkingAtStop
check ThinkCapIgnoreBridgeLen ThinkCap NoDeadThinkingAtStop
check ThinkCapClampLeBoundary ThinkCap ClampCountedOnlyOnThinking
check ThinkCapFalseHitAtBoundary ThinkCap CapHitOnlyOnContinuedThinking
check ThinkCapTinyMaxGenHole ThinkCap NoDeadThinkingAtStop
check ThinkCapBridgeCounted ThinkCap BridgeCountedAsNeither
check ThinkCapEagerClamp ThinkCap ClampCountedOnlyOnThinking
check ThinkCapToolWithoutHit ThinkCap CapHitOnlyOnContinuedThinking
check ThinkCapCloseNoMsgModel ThinkCap GrammarHeaderOnCloseDone
check ThinkCapRewriteReach ThinkCap NoRewriteThenToolReached
check ThinkCapPre224 ThinkCap ToolHeaderOffered
check ThinkCapNoMarkerRewrite ThinkCap ToolHeaderOffered
check ThinkCapNoHeaderMask ThinkCap HeaderIsNamePrefix
# Spill write-behind (src/serve/block_cache.rs queue_spill .. commit_pending_spill, src/spill/writer.rs): the
# scheduler pins, queues and never waits; the writer reads only pinned blocks.
check SpillWriteBehind SpillWriteBehind
check SpillWriteBehind2 SpillWriteBehind
check SpillWriteBehindLive SpillWriteBehind
check SpillWriteBehindEarlyUnpin SpillWriteBehind NoReuseWhileRead
check SpillWriteBehindFlagCancel SpillWriteBehind NoReuseWhileRead
check SpillWriteBehindSilentDrop SpillWriteBehind NoSilentLoss
check SpillWriteBehindSyncWrite SpillWriteBehind SchedulerNeverWaits
check SpillWriteBehindTrimAtQueue SpillWriteBehind ColdGivesWayOnlyToLanded
check SpillWriteBehindUnbounded SpillWriteBehind QueueBounded
check SpillWriteBehindNoDeadline SpillWriteBehind PendingSettles temporal
# KV pool livelock escape: preempt and requeue (src/serve.rs preempt_for_pool, choose_preempt_victim).
check PoolPreempt PoolPreempt
check PoolPreempt3 PoolPreempt
check PoolPreempt3Lanes PoolPreempt
check PoolPreemptStall PoolPreempt
check PoolPreemptStitch PoolPreempt
check PoolPreemptFailVictim PoolPreempt FailOnlyAsLastResort
check PoolPreemptResendPending PoolPreempt NoTokenTwice
check PoolPreemptRestartReply PoolPreempt NoTokenTwice
check PoolPreemptQueueBehind PoolPreempt QueueOrder
check PoolPreemptDropRequeue PoolPreempt PreemptedResumes temporal
check PoolPreemptResumeUnchecked PoolPreempt NoRequestFailed
check PoolPreemptIgnoreClient PoolPreempt EscapeOnlyAtLivelock
check PoolPreemptStitchDefer PoolPreempt NoFalseDeferral
check ServeMixedStep3 ServeMixedStep
check ServeMixedStepCap4 ServeMixedStep
check ServeMixedStepDyn4 ServeMixedStep
check ServeMixedStepReach ServeMixedStep NoMixedStep
check ServeMixedStepCapNoLift ServeMixedStep BypassBound
check ServeMixedStepSmallChunk ServeMixedStep BypassBound
check ServeMixedStepNoReserve ServeMixedStep BypassBound
check ServeMixedStepStarvePf ServeMixedStep PrefillProgressOnMixed
check ServeMixedStepOverChunk ServeMixedStep ChunkBound
check ServeMixedStepDoubleWall ServeMixedStep SingleWallCharge
check ServeCheckpointSpan ServeCheckpointSpan
check ServeCheckpointSpanSplit ServeCheckpointSpan
check ServeCheckpointSpanSplitTail ServeCheckpointSpan TailRides
check ServeCheckpointSpanKeepEnd ServeCheckpointSpan StartStateIsItsPosition
check ServeCheckpointSpanFirstOnly ServeCheckpointSpan StartsAreTheSplitOnes

(( ran > 0 )) || { echo >&2 "run_tlc.zsh: no check selected (TLC_ONLY=$only TLC_EXCEPT=$except TLC_NAMES=$only_names TLC_EXCEPT_NAMES=$except_names TLC_NIGHTLY_ONLY=$nightly_only)"; exit 1; }
for names_var in "$only_names" "$except_names"; do
    [[ -n $names_var ]] || continue
    IFS=, read -r -a requested_names <<< "$names_var"
    for n in "${requested_names[@]}"; do
        [[ $seen_names = *",$n,"* ]] || { echo >&2 "run_tlc.zsh: TLC_NAMES or TLC_EXCEPT_NAMES names $n, which is no check"; exit 1; }
    done
done
if [[ -n $only ]]; then
    IFS=, read -r -a requested <<< "$only"
    for module in "${requested[@]}"; do
        [[ $seen = *",$module,"* ]] || { echo >&2 "run_tlc.zsh: TLC_ONLY names $module, which has no check"; exit 1; }
    done
fi
names=()
for (( i=0; i<${#queue[@]}; i+=4 )); do names+=("${queue[i]}"); done
if [[ $mode = list ]]; then
    printf '%s\n' "${names[@]}"
    exit 0
fi

njobs=${TLC_JOBS:-$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN)}
[[ $njobs =~ ^[1-9][0-9]*$ ]] || { echo >&2 "run_tlc.zsh: TLC_JOBS must be a positive integer"; exit 1; }
for name in "${names[@]}"; do rm -f "$output/$name.result"; done
export TLC_JAR=$jar TLC_JAVA=$java TLC_OUTPUT=$output
started=$(now)
xrc=0
printf '%s\0' "${queue[@]}" | xargs -0 -n 4 -P "$njobs" bash "$self" --one || xrc=$?
echo "run | generated | distinct | wall seconds | result"
failed=
for name in "${names[@]}"; do
    if [[ -s $output/$name.result ]]; then cat "$output/$name.result"; else failed="$failed $name"; fi
done
printf "%d runs, %d at a time: %s s wall\n" "${#names[@]}" "$njobs" "$(elapsed_since "$started")"
if [[ -n $failed || $xrc != 0 ]]; then
    echo >&2 "run_tlc.zsh: failed:$failed (xargs exit $xrc)"
    exit 1
fi
