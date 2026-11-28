--------------------------- MODULE KvStitchTrace ---------------------------
\* Code-emitted trace conformance specification for production Zero-RoPE
\* shifted-span KV stitching (`src/serve/block_cache.rs` + `src/ikv.rs`).
\*
\* Verifies structural state invariants directly over emitted `ServeBlockCache`,
\* `BlockPools`, `LaneBlockState`, and `IkvCatalog` snapshots:
\* - `NamespaceIsolated`: cross-tenant & isolated-namespace `.ikv` queries plan 0 spans and apply FALSE
\* - `StitchedSlotLive`: active lane block-table entries (including zero-copy stitched slots after
\*   source `RetainedStart` eviction) remain live and generation-matched
\* - `RefConservation`: `fullRefs = tableFullRefs + actualStartFullRefs` across aligned zero-copy,
\*   unaligned row-copy, `.ikv` stitches, corrupt-page rollback, and release
\* - `HealingWindowCovered`: `stitchStart - spanStart >= 1024` (`LEFT_HEAL_TOKENS`) and
\*   `spanEnd - healStart >= 1536` (`MIN_HEAL_TOKENS`) from real `StitchSpanPlan`
\* - `ExactCacheUncontaminated`: stitched lanes set `stitched_approx = TRUE` and leave `EntryTree`,
\*   `starts`, and `stitch_index` completely uncontaminated across `EVERY` and `PROMPT` boundaries
\* - `QuarantinedIkvDisabled`: runtime `.ikv` page SHA-256 failure quarantines the cartridge immediately

EXTENDS Integers, Sequences, FiniteSets, KvStitchTraceData

VARIABLES traceIdx, step

vars == <<traceIdx, step>>

CurTrace == Traces[traceIdx]
Row == CurTrace[step]

ValidOps == {
    "init",
    "retain_source",
    "ns_plan_miss",
    "ns_apply_reject",
    "stitch_aligned",
    "stitch_unaligned",
    "evict_source_while_stitched",
    "post_stitch_prefill_provenance",
    "ikv_ns_miss",
    "ikv_stitch_unaligned",
    "ikv_corrupt_quarantine",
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
    /\ Len(Row.laneApprox) = 2
    /\ Len(Row.laneSealedLen) = 2

\* Cross-namespace queries (`queryNs # donorNs`) never plan or apply another tenant's / `.ikv`'s blocks.
NamespaceIsolated ==
    (Row.hasDonor = TRUE /\ Row.queryNs # Row.donorNs) =>
        /\ Row.plannedCount = 0
        /\ Row.applied = FALSE

\* Every active lane table entry (including zero-copy stitched slots after source eviction) remains live.
StitchedSlotLive ==
    /\ Row.allLaneEntriesLive = TRUE
    /\ Row.allStartEntriesLiveSealed = TRUE
    /\ Row.expiredWinPresent = FALSE

\* Exact conservation of Full and Window pool references across stitches, evictions, and rollbacks.
RefConservation ==
    /\ \A s \in 1..Row.numFull :
        Row.fullRefs[s] = Row.tableFullRefs[s] + Row.actualStartFullRefs[s]
    /\ \A s \in 1..Row.numWin :
        Row.winRefs[s] = Row.tableWinRefs[s] + Row.actualStartWinRefs[s]
    /\ Row.startFullRefs = Row.actualStartFullRefs
    /\ Row.startWinRefs = Row.actualStartWinRefs

\* Every applied stitch reserves >= 1,024 tokens (`LEFT_HEAL_TOKENS`) at the left SWA boundary and
\* >= 1,536 tokens (`MIN_HEAL_TOKENS` = 512 shock-absorber + 1,024 SWA) at the right healing ramp.
HealingWindowCovered ==
    (Row.op \in {"stitch_aligned", "stitch_unaligned", "ikv_stitch_unaligned"}) =>
        /\ Row.healStart > Row.stitchStart
        /\ Row.stitchStart % 64 = 0
        /\ Row.healStart % 64 = 0
        /\ Row.stitchStart - Row.spanStart >= 1024
        /\ Row.spanEnd - Row.healStart >= 1536

\* Stitched lanes set `stitched_approx = TRUE` and never contaminate `EntryTree`, `starts`, or `stitch_index`.
ExactCacheUncontaminated ==
    /\ (Row.op \in {"stitch_aligned", "stitch_unaligned", "ikv_stitch_unaligned"} =>
            /\ Row.laneApprox[Row.activeLane] = TRUE
            /\ Row.laneSealedLen[Row.activeLane] = Row.preStitchSealedLen)
    /\ (Row.op = "post_stitch_prefill_provenance" =>
            /\ Row.laneApprox[2] = TRUE
            /\ Row.laneSealedLen[2] = Row.preStitchSealedLen
            /\ Row.retainedStarts = Row.preStitchStarts
            /\ Row.treeNodes = Row.preStitchTreeNodes
            /\ Row.stitchBuckets = Row.preStitchBuckets)

\* Runtime `.ikv` page SHA-256 failure rolls back cleanly, quarantines the cartridge, and disables replanning.
QuarantinedIkvDisabled ==
    (Row.op = "ikv_corrupt_quarantine") =>
        /\ Row.applied = FALSE
        /\ Row.ikvCartQuarantined = TRUE
        /\ Row.ikvQuarantinedStat >= 1
        /\ Row.plannedCount = 0

=============================================================================
