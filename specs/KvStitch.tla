------------------------------ MODULE KvStitch ------------------------------
\* TLA+ model of Zero-RoPE shifted-span KV stitching (`--kv-stitch` / `--ikv-dir`):
\* - Namespace-isolated `RetainedStart` index (`ns \in Namespaces`) and fleet `.ikv` (`ns = 0` only)
\* - `BlockPools::full` slot reference conservation (`poolRefs = laneRefs + startRefs`), lowest-free
\*   slot allocation (`MaxGen = 2` reuse), and LRU start eviction
\* - Zero-copy aligned `Full` slot sharing (`sStart % B = 0`) + unaligned (`sStart % B # 0`) straddled
\*   `nBlks + 1` donor-block assembly + `.ikv` cartridge stitching + runtime corrupt-page quarantine
\* - Provenance isolation (`laneApprox`, `ExactCacheUncontaminated`, `NoChainedStitch`): stitched lanes
\*   never publish `RetainedStart`s or `EntryTree` nodes, preventing exact-cache contamination and chaining
\* - Dual boundary ramps: `>= LeftW` (`LEFT_HEAL_TOKENS = 1,024`) left SWA ramp (`stitchStart - spanStart >= LeftW`)
\*   plus zero-filled `Window` guard binding (`laneWinGuard`) and `>= W` (`MIN_HEAL_TOKENS = 1,536`) right
\*   healing ramp (`spanEnd - healStart >= W`)

EXTENDS Integers, Sequences, FiniteSets

CONSTANTS PoolCap, B, LeftW, W, MinStitch, PromptTokens, MaxGen, MaxStarts, Bug

ASSUME /\ PoolCap \in {3, 4}
       /\ B = 2
       /\ LeftW = 1
       /\ W = 2
       /\ MinStitch = 5
       /\ PromptTokens = 6
       /\ MaxGen >= 1
       /\ MaxStarts >= 1
       /\ Bug \in {
            "none",
            "cross_ns_leak",
            "evict_pinned_slot",
            "short_left_heal",
            "short_heal_tail",
            "contaminate_exact_cache",
            "skip_ikv_quarantine"
          }

Slots == 1..PoolCap
Lanes == {1, 2}
Namespaces == {0, 1}
Checkpoints == {4, 6}

VARIABLES
    poolRefs,
    slotGen,
    laneNs,
    laneCursor,
    laneApprox,
    laneDonorApprox,
    laneWinGuard,
    laneSlots,
    laneStitchSrcNs,
    laneLastSpanStart,
    laneLastStitchStart,
    laneLastHeal,
    laneLastSpanEnd,
    ikvQuarantined,
    ikvFailedOnce,
    laneUsedQuarantined,
    starts

vars == <<
    poolRefs,
    slotGen,
    laneNs,
    laneCursor,
    laneApprox,
    laneDonorApprox,
    laneWinGuard,
    laneSlots,
    laneStitchSrcNs,
    laneLastSpanStart,
    laneLastStitchStart,
    laneLastHeal,
    laneLastSpanEnd,
    ikvQuarantined,
    ikvFailedOnce,
    laneUsedQuarantined,
    starts
>>

CountSlotInSeq(s, seq) ==
    Cardinality({i \in 1..Len(seq) : seq[i][1] = s})

LaneRefCount(s) ==
    CountSlotInSeq(s, laneSlots[1]) + CountSlotInSeq(s, laneSlots[2])

RECURSIVE SumStartsSlot(_, _)
SumStartsSlot(s, S) ==
    IF S = {} THEN 0
    ELSE LET st == CHOOSE x \in S : TRUE
         IN CountSlotInSeq(s, st.slots) + SumStartsSlot(s, S \ {st})

StartRefCount(s) == SumStartsSlot(s, starts)

StitchStart(sStart) ==
    IF Bug = "short_left_heal"
    THEN ((sStart + B - 1) \div B) * B
    ELSE ((sStart + LeftW + B - 1) \div B) * B

HealStart(sEnd) ==
    IF Bug = "short_heal_tail"
    THEN ((sEnd - (W \div 2)) \div B) * B
    ELSE ((sEnd - W) \div B) * B

StartEntriesLive(st) ==
    \A i \in 1..Len(st.slots) :
        LET sg == st.slots[i]
        IN poolRefs[sg[1]] >= 1 /\ slotGen[sg[1]] = sg[2]

FreeSlots == {s \in Slots : poolRefs[s] = 0 /\ slotGen[s] < MaxGen}

LowestFree(S) == CHOOSE s \in S : \A s2 \in S : s <= s2

Init ==
    /\ poolRefs = [s \in Slots |-> 0]
    /\ slotGen = [s \in Slots |-> 0]
    /\ laneNs = [l \in Lanes |-> 0]
    /\ laneCursor = [l \in Lanes |-> 0]
    /\ laneApprox = [l \in Lanes |-> FALSE]
    /\ laneDonorApprox = [l \in Lanes |-> FALSE]
    /\ laneWinGuard = [l \in Lanes |-> FALSE]
    /\ laneSlots = [l \in Lanes |-> <<>>]
    /\ laneStitchSrcNs = [l \in Lanes |-> -1]
    /\ laneLastSpanStart = [l \in Lanes |-> 0]
    /\ laneLastStitchStart = [l \in Lanes |-> 0]
    /\ laneLastHeal = [l \in Lanes |-> 0]
    /\ laneLastSpanEnd = [l \in Lanes |-> 0]
    /\ ikvQuarantined = FALSE
    /\ ikvFailedOnce = FALSE
    /\ laneUsedQuarantined = [l \in Lanes |-> FALSE]
    /\ starts = {}

Admit(l, ns) ==
    /\ Len(laneSlots[l]) = 0
    /\ laneCursor[l] = 0
    /\ ns \in Namespaces
    /\ laneNs[l] # ns
    /\ laneNs' = [laneNs EXCEPT ![l] = ns]
    /\ UNCHANGED <<poolRefs, slotGen, laneCursor, laneApprox, laneDonorApprox,
                   laneWinGuard, laneSlots, laneStitchSrcNs, laneLastSpanStart,
                   laneLastStitchStart, laneLastHeal, laneLastSpanEnd,
                   ikvQuarantined, ikvFailedOnce, laneUsedQuarantined, starts>>

PrefillBlock(l) ==
    /\ laneCursor[l] < PromptTokens
    /\ FreeSlots # {}
    /\ LET s == LowestFree(FreeSlots)
           g == slotGen[s] + 1
           nextCur == laneCursor[l] + B
       IN /\ slotGen' = [slotGen EXCEPT ![s] = g]
          /\ poolRefs' = [poolRefs EXCEPT ![s] = 1]
          /\ laneSlots' = [laneSlots EXCEPT ![l] = Append(@, <<s, g>>)]
          /\ laneCursor' = [laneCursor EXCEPT ![l] = nextCur]
          /\ laneWinGuard' = [laneWinGuard EXCEPT ![l] =
                                IF laneLastHeal[l] > 0 /\ nextCur >= laneLastHeal[l] + W
                                THEN FALSE
                                ELSE @]
          /\ UNCHANGED <<laneNs, laneApprox, laneDonorApprox, laneStitchSrcNs,
                         laneLastSpanStart, laneLastStitchStart, laneLastHeal,
                         laneLastSpanEnd, ikvQuarantined, ikvFailedOnce,
                         laneUsedQuarantined, starts>>

\* Aligned shift (`sStart % B = 0`): zero-copy shares `nBlks` physical `Full` slots from `st`.
ZeroCopyStitchFromStart(l, st, sStart, sEnd) ==
    /\ st \in starts
    /\ StartEntriesLive(st)
    /\ sStart = 0
    /\ sEnd \in MinStitch..PromptTokens
    /\ sEnd - sStart >= MinStitch
    /\ IF Bug = "cross_ns_leak" THEN TRUE ELSE st.ns = laneNs[l]
    /\ LET stStart == StitchStart(sStart)
           hlStart == HealStart(sEnd)
           nBlks == (hlStart - stStart) \div B
           srcBlk == ((stStart - sStart) \div B) + 1
       IN /\ hlStart >= stStart + B
          /\ (srcBlk + nBlks - 1) <= Len(st.slots)
          /\ laneCursor[l] = stStart
          /\ Len(laneSlots[l]) = stStart \div B
          /\ LET shared == SubSeq(st.slots, srcBlk, srcBlk + nBlks - 1)
             IN /\ poolRefs' = [s \in Slots |->
                                  poolRefs[s] + CountSlotInSeq(s, shared)]
                /\ laneSlots' = [laneSlots EXCEPT ![l] = @ \o shared]
                /\ laneCursor' = [laneCursor EXCEPT ![l] = hlStart]
                /\ laneApprox' = [laneApprox EXCEPT ![l] = TRUE]
                /\ laneDonorApprox' = [laneDonorApprox EXCEPT ![l] = st.approx]
                /\ laneWinGuard' = [laneWinGuard EXCEPT ![l] = TRUE]
                /\ laneStitchSrcNs' = [laneStitchSrcNs EXCEPT ![l] = st.ns]
                /\ laneLastSpanStart' = [laneLastSpanStart EXCEPT ![l] = sStart]
                /\ laneLastStitchStart' = [laneLastStitchStart EXCEPT ![l] = stStart]
                /\ laneLastHeal' = [laneLastHeal EXCEPT ![l] = hlStart]
                /\ laneLastSpanEnd' = [laneLastSpanEnd EXCEPT ![l] = sEnd]
                /\ UNCHANGED <<slotGen, laneNs, ikvQuarantined, ikvFailedOnce,
                               laneUsedQuarantined, starts>>

\* Unaligned shift (`sStart = 1`, `sStart % B # 0`): straddles `nBlks + 1` live donor blocks in `st`
\* and allocates `nBlks` private `Full` slots via `LowestFree`.
UnalignedStitchFromStart(l, st) ==
    /\ st \in starts
    /\ StartEntriesLive(st)
    /\ IF Bug = "cross_ns_leak" THEN TRUE ELSE st.ns = laneNs[l]
    /\ LET sStart == 1
           sEnd == PromptTokens
           stStart == StitchStart(sStart)
           hlStart == HealStart(sEnd)
           nBlks == (hlStart - stStart) \div B
           srcPagesNeeded == nBlks + 1
       IN /\ hlStart >= stStart + B
          /\ srcPagesNeeded <= Len(st.slots)
          /\ laneCursor[l] = stStart
          /\ Len(laneSlots[l]) = stStart \div B
          /\ nBlks = 1
          /\ FreeSlots # {}
          /\ LET s1 == LowestFree(FreeSlots)
                 g1 == slotGen[s1] + 1
             IN /\ slotGen' = [slotGen EXCEPT ![s1] = g1]
                /\ poolRefs' = [poolRefs EXCEPT ![s1] = 1]
                /\ laneSlots' = [laneSlots EXCEPT ![l] = Append(@, <<s1, g1>>)]
          /\ laneCursor' = [laneCursor EXCEPT ![l] = hlStart]
          /\ laneApprox' = [laneApprox EXCEPT ![l] = TRUE]
          /\ laneDonorApprox' = [laneDonorApprox EXCEPT ![l] = st.approx]
          /\ laneWinGuard' = [laneWinGuard EXCEPT ![l] = TRUE]
          /\ laneStitchSrcNs' = [laneStitchSrcNs EXCEPT ![l] = st.ns]
          /\ laneLastSpanStart' = [laneLastSpanStart EXCEPT ![l] = sStart]
          /\ laneLastStitchStart' = [laneLastStitchStart EXCEPT ![l] = stStart]
          /\ laneLastHeal' = [laneLastHeal EXCEPT ![l] = hlStart]
          /\ laneLastSpanEnd' = [laneLastSpanEnd EXCEPT ![l] = sEnd]
          /\ UNCHANGED <<laneNs, ikvQuarantined, ikvFailedOnce,
                         laneUsedQuarantined, starts>>

\* Fleet `.ikv` cartridge stitch (`ns = 0` only, blocked once `ikvQuarantined = TRUE`).
IkvStitch(l, sStart, sEnd) ==
    /\ ~ikvQuarantined
    /\ IF Bug = "cross_ns_leak" THEN TRUE ELSE laneNs[l] = 0
    /\ sStart \in {0, 1}
    /\ sEnd \in MinStitch..PromptTokens
    /\ sEnd - sStart >= MinStitch
    /\ LET stStart == StitchStart(sStart)
           hlStart == HealStart(sEnd)
           nBlks == (hlStart - stStart) \div B
       IN /\ hlStart >= stStart + B
          /\ laneCursor[l] = stStart
          /\ Len(laneSlots[l]) = stStart \div B
          /\ Cardinality(FreeSlots) >= nBlks
          /\ nBlks = 1 =>
               LET s1 == LowestFree(FreeSlots)
                   g1 == slotGen[s1] + 1
               IN /\ slotGen' = [slotGen EXCEPT ![s1] = g1]
                  /\ poolRefs' = [poolRefs EXCEPT ![s1] = 1]
                  /\ laneSlots' = [laneSlots EXCEPT ![l] = Append(@, <<s1, g1>>)]
          /\ nBlks = 2 =>
               LET s1 == LowestFree(FreeSlots)
                   s2 == LowestFree(FreeSlots \ {s1})
                   g1 == slotGen[s1] + 1
                   g2 == slotGen[s2] + 1
               IN /\ slotGen' = [slotGen EXCEPT ![s1] = g1, ![s2] = g2]
                  /\ poolRefs' = [poolRefs EXCEPT ![s1] = 1, ![s2] = 1]
                  /\ laneSlots' = [laneSlots EXCEPT ![l] =
                                     @ \o << <<s1, g1>>, <<s2, g2>> >>]
          /\ nBlks \in {1, 2}
          /\ laneCursor' = [laneCursor EXCEPT ![l] = hlStart]
          /\ laneApprox' = [laneApprox EXCEPT ![l] = TRUE]
          /\ laneDonorApprox' = [laneDonorApprox EXCEPT ![l] = FALSE]
          /\ laneWinGuard' = [laneWinGuard EXCEPT ![l] = TRUE]
          /\ laneStitchSrcNs' = [laneStitchSrcNs EXCEPT ![l] = 0]
          /\ laneLastSpanStart' = [laneLastSpanStart EXCEPT ![l] = sStart]
          /\ laneLastStitchStart' = [laneLastStitchStart EXCEPT ![l] = stStart]
          /\ laneLastHeal' = [laneLastHeal EXCEPT ![l] = hlStart]
          /\ laneLastSpanEnd' = [laneLastSpanEnd EXCEPT ![l] = sEnd]
          /\ laneUsedQuarantined' = [laneUsedQuarantined EXCEPT ![l] = ikvFailedOnce]
          /\ UNCHANGED <<laneNs, ikvQuarantined, ikvFailedOnce, starts>>

\* Runtime `.ikv` page checksum failure: rolls back reserved slots cleanly and latches `ikvQuarantined`.
IkvCorruptFallback(l) ==
    /\ ~ikvQuarantined
    /\ ~ikvFailedOnce
    /\ laneNs[l] = 0
    /\ laneCursor[l] \in {0, 2}
    /\ ikvFailedOnce' = TRUE
    /\ ikvQuarantined' = IF Bug = "skip_ikv_quarantine" THEN FALSE ELSE TRUE
    /\ UNCHANGED <<poolRefs, slotGen, laneNs, laneCursor, laneApprox,
                   laneDonorApprox, laneWinGuard, laneSlots, laneStitchSrcNs,
                   laneLastSpanStart, laneLastStitchStart, laneLastHeal,
                   laneLastSpanEnd, laneUsedQuarantined, starts>>

SaveCheckpoint(l) ==
    /\ laneCursor[l] \in Checkpoints
    /\ Len(laneSlots[l]) = laneCursor[l] \div B
    /\ Cardinality(starts) < MaxStarts
    /\ IF Bug = "contaminate_exact_cache"
       THEN TRUE
       ELSE ~laneApprox[l]
    /\ LET rec == [
             ns |-> laneNs[l],
             slots |-> laneSlots[l],
             pos |-> laneCursor[l],
             approx |-> laneApprox[l]
           ]
       IN /\ rec \notin starts
          /\ starts' = starts \cup {rec}
          /\ poolRefs' = [s \in Slots |->
                            poolRefs[s] + CountSlotInSeq(s, laneSlots[l])]
          /\ UNCHANGED <<slotGen, laneNs, laneCursor, laneApprox,
                         laneDonorApprox, laneWinGuard, laneSlots,
                         laneStitchSrcNs, laneLastSpanStart,
                         laneLastStitchStart, laneLastHeal, laneLastSpanEnd,
                         ikvQuarantined, ikvFailedOnce, laneUsedQuarantined>>

EvictStart(st) ==
    /\ st \in starts
    /\ starts' = starts \ {st}
    /\ IF Bug = "evict_pinned_slot"
       THEN /\ poolRefs' = [s \in Slots |->
                              IF CountSlotInSeq(s, st.slots) > 0
                              THEN 0
                              ELSE poolRefs[s]]
            /\ slotGen' = [s \in Slots |->
                             IF CountSlotInSeq(s, st.slots) > 0 /\ LaneRefCount(s) > 0
                             THEN slotGen[s] + 1
                             ELSE slotGen[s]]
       ELSE /\ poolRefs' = [s \in Slots |->
                              poolRefs[s] - CountSlotInSeq(s, st.slots)]
            /\ UNCHANGED slotGen
    /\ UNCHANGED <<laneNs, laneCursor, laneApprox, laneDonorApprox,
                   laneWinGuard, laneSlots, laneStitchSrcNs, laneLastSpanStart,
                   laneLastStitchStart, laneLastHeal, laneLastSpanEnd,
                   ikvQuarantined, ikvFailedOnce, laneUsedQuarantined>>

ReleaseLane(l) ==
    /\ Len(laneSlots[l]) > 0
    /\ poolRefs' = [s \in Slots |->
                      poolRefs[s] - CountSlotInSeq(s, laneSlots[l])]
    /\ laneSlots' = [laneSlots EXCEPT ![l] = <<>>]
    /\ laneCursor' = [laneCursor EXCEPT ![l] = 0]
    /\ laneApprox' = [laneApprox EXCEPT ![l] = FALSE]
    /\ laneDonorApprox' = [laneDonorApprox EXCEPT ![l] = FALSE]
    /\ laneWinGuard' = [laneWinGuard EXCEPT ![l] = FALSE]
    /\ laneStitchSrcNs' = [laneStitchSrcNs EXCEPT ![l] = -1]
    /\ laneLastSpanStart' = [laneLastSpanStart EXCEPT ![l] = 0]
    /\ laneLastStitchStart' = [laneLastStitchStart EXCEPT ![l] = 0]
    /\ laneLastHeal' = [laneLastHeal EXCEPT ![l] = 0]
    /\ laneLastSpanEnd' = [laneLastSpanEnd EXCEPT ![l] = 0]
    /\ laneUsedQuarantined' = [laneUsedQuarantined EXCEPT ![l] = FALSE]
    /\ UNCHANGED <<slotGen, laneNs, ikvQuarantined, ikvFailedOnce, starts>>

Next ==
    \/ \E l \in Lanes, ns \in Namespaces : Admit(l, ns)
    \/ \E l \in Lanes : PrefillBlock(l)
    \/ \E l \in Lanes, st \in starts, s1 \in MinStitch..PromptTokens :
         ZeroCopyStitchFromStart(l, st, 0, s1)
    \/ \E l \in Lanes, st \in starts :
         UnalignedStitchFromStart(l, st)
    \/ \E l \in Lanes, s0 \in {0, 1}, s1 \in MinStitch..PromptTokens :
         IkvStitch(l, s0, s1)
    \/ \E l \in Lanes : IkvCorruptFallback(l)
    \/ \E l \in Lanes : SaveCheckpoint(l)
    \/ \E st \in starts : EvictStart(st)
    \/ \E l \in Lanes : ReleaseLane(l)

Spec == Init /\ [][Next]_vars

TypeOK ==
    /\ poolRefs \in [Slots -> 0..6]
    /\ slotGen \in [Slots -> 0..(MaxGen + 1)]
    /\ laneNs \in [Lanes -> Namespaces]
    /\ laneCursor \in [Lanes -> 0..PromptTokens]
    /\ laneApprox \in [Lanes -> BOOLEAN]
    /\ laneDonorApprox \in [Lanes -> BOOLEAN]
    /\ laneWinGuard \in [Lanes -> BOOLEAN]
    /\ laneStitchSrcNs \in [Lanes -> Namespaces \cup {-1}]
    /\ laneLastSpanStart \in [Lanes -> 0..PromptTokens]
    /\ laneLastStitchStart \in [Lanes -> 0..PromptTokens]
    /\ laneLastHeal \in [Lanes -> 0..PromptTokens]
    /\ laneLastSpanEnd \in [Lanes -> 0..PromptTokens]
    /\ ikvQuarantined \in BOOLEAN
    /\ ikvFailedOnce \in BOOLEAN
    /\ laneUsedQuarantined \in [Lanes -> BOOLEAN]

\* Tenant B (`laneNs[l]`) never stitches `Full` KV from Tenant A's namespace or from `.ikv` (`ns = 0`) when isolated.
NamespaceIsolated ==
    \A l \in Lanes :
        laneStitchSrcNs[l] # -1 => laneStitchSrcNs[l] = laneNs[l]

\* Every slot bound in an active lane's block table (including zero-copy stitched slots) stays live and unretired.
StitchedSlotLive ==
    \A l \in Lanes :
        \A i \in 1..Len(laneSlots[l]) :
            LET sg == laneSlots[l][i]
            IN poolRefs[sg[1]] >= 1 /\ slotGen[sg[1]] = sg[2]

\* Pool reference counts equal active lane references plus retained start-point references.
RefConservation ==
    \A s \in Slots :
        poolRefs[s] = LaneRefCount(s) + StartRefCount(s)

\* Every stitch reserves `>= LeftW` tokens at the left SWA boundary, `>= W` tokens on a `B`-block
\* boundary at the right healing ramp, and binds the zeroed `Window` guard.
HealingWindowCovered ==
    \A l \in Lanes :
        laneLastHeal[l] > 0 =>
            /\ laneLastStitchStart[l] - laneLastSpanStart[l] >= LeftW
            /\ laneLastSpanEnd[l] - laneLastHeal[l] >= W
            /\ laneLastStitchStart[l] % B = 0
            /\ laneLastHeal[l] % B = 0
            /\ (laneCursor[l] = laneLastHeal[l] => laneWinGuard[l] = TRUE)

\* Shared `starts` (`EntryTree` + `RetainedStart`) hold 100% genuine exact prefill only (never post-stitch blocks).
ExactCacheUncontaminated ==
    \A st \in starts : st.approx = FALSE

\* Stitches never chain onto stitches (`donor.approx` is always `FALSE`).
NoChainedStitch ==
    \A l \in Lanes : laneDonorApprox[l] = FALSE

\* Once a runtime `.ikv` page checksum fails, the cartridge is quarantined and never stitched again.
QuarantinedIkvDisabled ==
    /\ (ikvFailedOnce => ikvQuarantined)
    /\ (\A l \in Lanes : laneUsedQuarantined[l] = FALSE)

=============================================================================
