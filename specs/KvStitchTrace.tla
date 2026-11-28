--------------------------- MODULE KvStitchTrace ---------------------------
\* Code-emitted trace conformance specification for production Zero-RoPE
\* shifted-span KV stitching in `ServeBlockCache` (`src/serve/block_cache.rs`).
\*
\* Checks namespace isolation (`plan_stitches` & `apply_stitch_plan`),
\* `BlockPools` slot reference conservation across aligned zero-copy & unaligned
\* row-copy stitches, live pinned stitched slots across source `RetainedStart`
\* eviction, `>= 1,024`-token (`EXT`) SWA + `cs` healing-tail bounds, and
\* suppression of premature `EVERY` checkpoints inside incomplete healing tails.

EXTENDS Integers, Sequences, FiniteSets, KvStitchTraceData

VARIABLES traceIdx, step

vars == <<traceIdx, step>>

CurTrace == Traces[traceIdx]
Row == CurTrace[step]

ValidOps == {
    "init",
    "retain_source",
    "ns_check",
    "stitch_aligned",
    "evict_source_while_stitched",
    "stitch_unaligned",
    "heal_mid_every",
    "heal_complete",
    "release_lane",
    "shutdown"
}

Init ==
    /\ traceIdx \in 1..Len(Traces)
    /\ step = 1
    /\ Row.op = "init"

Next ==
    \/ /\ step < Len(CurTrace)
       /\ step' = step + 1
       /\ UNCHANGED traceIdx
    \/ /\ step = Len(CurTrace)
       /\ UNCHANGED vars

Spec == Init /\ [][Next]_vars

TypeOK ==
    /\ traceIdx \in 1..Len(Traces)
    /\ step \in 1..Len(CurTrace)
    /\ Row.op \in ValidOps
    /\ Len(Row.fullRefs) = Row.numFull
    /\ Len(Row.winRefs) = Row.numWin
    /\ Len(Row.tableFullRefs) = Row.numFull
    /\ Len(Row.tableWinRefs) = Row.numWin
    /\ Len(Row.actualStartFullRefs) = Row.numFull
    /\ Len(Row.actualStartWinRefs) = Row.numWin

\* Cross-namespace queries never return a stitch plan or bind another tenant's blocks.
NamespaceIsolated ==
    /\ Row.crossNsPlans = 0
    /\ Row.crossNsApplied = FALSE

\* Every active lane table entry (including zero-copy stitched slots after source eviction) remains live.
StitchedSlotLive ==
    /\ Row.allLaneEntriesLive = TRUE
    /\ Row.allStartEntriesLiveSealed = TRUE
    /\ Row.expiredWinPresent = FALSE

\* Exact conservation of Full and Window pool references across stitches, evictions, and healing.
RefConservation ==
    /\ \A s \in 1..Row.numFull :
        Row.fullRefs[s] = Row.tableFullRefs[s] + Row.actualStartFullRefs[s]
    /\ \A s \in 1..Row.numWin :
        Row.winRefs[s] = Row.tableWinRefs[s] + Row.actualStartWinRefs[s]
    /\ Row.startFullRefs = Row.actualStartFullRefs
    /\ Row.startWinRefs = Row.actualStartWinRefs

\* Every applied stitch reserves >= 1,024 tokens (`EXT`) for exact SWA + `cs` boundary healing on 64-token boundaries.
HealingWindowCovered ==
    (Row.op \in {"stitch_aligned", "stitch_unaligned"}) =>
        /\ Row.healStart > Row.stitchStart
        /\ Row.stitchStart % 64 = 0
        /\ Row.healStart % 64 = 0
        /\ Row.spanEnd - Row.healStart >= 1024

\* No checkpoint is ever saved at `pos < min_start_pos` (`heal_start + 1024`) before SWA healing completes.
SavedCheckpointsHealed ==
    Row.unhealedStartSaved = FALSE

=============================================================================
