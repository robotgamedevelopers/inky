------------------------------ MODULE KvStitch ------------------------------
\* TLA+ model of Zero-RoPE shifted-span KV stitching (`--kv-stitch` / `--ikv-dir`):
\* - Namespace-isolated `RetainedStart` index (`ns \in Namespaces`) and fleet `.ikv` (`ns = 0` only)
\* - `BlockPools::full` slot reference conservation (`poolRefs = laneRefs + startRefs`) and LRU eviction
\* - Zero-copy aligned `Full` slot sharing (`s_start % B = 0`) + unaligned / `.ikv` slot allocation
\* - `1,024`-token (`W`) SWA + `cs` boundary-healing index math (`stitch_start`, `heal_start`, `min_start_pos`)

EXTENDS Integers, Sequences, FiniteSets

CONSTANTS PoolCap, B, W, MinStitch, PromptTokens, MaxGen, MaxStarts, Bug

ASSUME /\ PoolCap \in {3, 4}
       /\ B = 2
       /\ W = 2
       /\ MinStitch = 4
       /\ PromptTokens = 6
       /\ MaxGen >= 1
       /\ MaxStarts >= 1
       /\ Bug \in {
            "none",
            "cross_ns_leak",
            "evict_pinned_slot",
            "short_heal_tail",
            "save_unhealed_ckpt"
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
    laneMinStart,
    laneSlots,
    laneStitchSrcNs,
    laneLastHeal,
    laneLastSpanEnd,
    starts

vars == <<
    poolRefs,
    slotGen,
    laneNs,
    laneCursor,
    laneMinStart,
    laneSlots,
    laneStitchSrcNs,
    laneLastHeal,
    laneLastSpanEnd,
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

StitchStart(sStart) == ((sStart + B - 1) \div B) * B

HealStart(sEnd) ==
    IF Bug = "short_heal_tail"
    THEN ((sEnd - (W \div 2)) \div B) * B
    ELSE ((sEnd - W) \div B) * B

StartEntriesLive(st) ==
    \A i \in 1..Len(st.slots) :
        LET sg == st.slots[i]
        IN poolRefs[sg[1]] >= 1 /\ slotGen[sg[1]] = sg[2]

FreeSlots == {s \in Slots : poolRefs[s] = 0 /\ slotGen[s] < MaxGen}

Init ==
    /\ poolRefs = [s \in Slots |-> 0]
    /\ slotGen = [s \in Slots |-> 0]
    /\ laneNs = [l \in Lanes |-> 0]
    /\ laneCursor = [l \in Lanes |-> 0]
    /\ laneMinStart = [l \in Lanes |-> 0]
    /\ laneSlots = [l \in Lanes |-> <<>>]
    /\ laneStitchSrcNs = [l \in Lanes |-> -1]
    /\ laneLastHeal = [l \in Lanes |-> 0]
    /\ laneLastSpanEnd = [l \in Lanes |-> 0]
    /\ starts = {}

Admit(l, ns) ==
    /\ Len(laneSlots[l]) = 0
    /\ laneCursor[l] = 0
    /\ ns \in Namespaces
    /\ laneNs' = [laneNs EXCEPT ![l] = ns]
    /\ UNCHANGED <<poolRefs, slotGen, laneCursor, laneMinStart, laneSlots,
                   laneStitchSrcNs, laneLastHeal, laneLastSpanEnd, starts>>

PrefillBlock(l) ==
    /\ laneCursor[l] < PromptTokens
    /\ \E s \in FreeSlots :
        LET g == slotGen[s] + 1
        IN /\ slotGen' = [slotGen EXCEPT ![s] = g]
           /\ poolRefs' = [poolRefs EXCEPT ![s] = 1]
           /\ laneSlots' = [laneSlots EXCEPT ![l] = Append(@, <<s, g>>)]
           /\ laneCursor' = [laneCursor EXCEPT ![l] = @ + B]
           /\ UNCHANGED <<laneNs, laneMinStart, laneStitchSrcNs,
                          laneLastHeal, laneLastSpanEnd, starts>>

ZeroCopyStitchFromStart(l, st, sStart, sEnd) ==
    /\ st \in starts
    /\ StartEntriesLive(st)
    /\ sStart \in 0..2
    /\ sStart % B = 0
    /\ sEnd \in 4..PromptTokens
    /\ sEnd - sStart >= MinStitch
    /\ IF Bug = "cross_ns_leak" THEN TRUE ELSE st.ns = laneNs[l]
    /\ LET stStart == StitchStart(sStart)
           hlStart == HealStart(sEnd)
           nBlks == (hlStart - stStart) \div B
       IN /\ hlStart >= stStart + B
          /\ hlStart <= st.pos
          /\ laneCursor[l] = stStart
          /\ Len(laneSlots[l]) = stStart \div B
          /\ LET shared == SubSeq(st.slots, 1, nBlks)
             IN /\ poolRefs' = [s \in Slots |->
                                  poolRefs[s] + CountSlotInSeq(s, shared)]
                /\ laneSlots' = [laneSlots EXCEPT ![l] = @ \o shared]
                /\ laneCursor' = [laneCursor EXCEPT ![l] = hlStart]
                /\ laneMinStart' = [laneMinStart EXCEPT ![l] =
                                      IF hlStart + W > @ THEN hlStart + W ELSE @]
                /\ laneStitchSrcNs' = [laneStitchSrcNs EXCEPT ![l] = st.ns]
                /\ laneLastHeal' = [laneLastHeal EXCEPT ![l] = hlStart]
                /\ laneLastSpanEnd' = [laneLastSpanEnd EXCEPT ![l] = sEnd]
                /\ UNCHANGED <<slotGen, laneNs, starts>>

CopyOrIkvStitch(l, srcNs, sStart, sEnd) ==
    /\ srcNs \in Namespaces
    /\ IF Bug = "cross_ns_leak" THEN TRUE ELSE srcNs = laneNs[l]
    /\ sStart \in 0..2
    /\ sEnd \in 4..PromptTokens
    /\ sEnd - sStart >= MinStitch
    /\ LET stStart == StitchStart(sStart)
           hlStart == HealStart(sEnd)
           nBlks == (hlStart - stStart) \div B
       IN /\ hlStart >= stStart + B
          /\ laneCursor[l] = stStart
          /\ Len(laneSlots[l]) = stStart \div B
          /\ nBlks = 1 =>
               \E s1 \in FreeSlots :
                 LET g1 == slotGen[s1] + 1
                 IN /\ slotGen' = [slotGen EXCEPT ![s1] = g1]
                    /\ poolRefs' = [poolRefs EXCEPT ![s1] = 1]
                    /\ laneSlots' = [laneSlots EXCEPT ![l] = Append(@, <<s1, g1>>)]
          /\ nBlks = 2 =>
               \E s1 \in FreeSlots :
                 \E s2 \in (FreeSlots \ {s1}) :
                   LET g1 == slotGen[s1] + 1
                       g2 == slotGen[s2] + 1
                   IN /\ slotGen' = [slotGen EXCEPT ![s1] = g1, ![s2] = g2]
                      /\ poolRefs' = [poolRefs EXCEPT ![s1] = 1, ![s2] = 1]
                      /\ laneSlots' = [laneSlots EXCEPT ![l] =
                                         @ \o << <<s1, g1>>, <<s2, g2>> >>]
          /\ nBlks \in {1, 2}
          /\ laneCursor' = [laneCursor EXCEPT ![l] = hlStart]
          /\ laneMinStart' = [laneMinStart EXCEPT ![l] =
                                IF hlStart + W > @ THEN hlStart + W ELSE @]
          /\ laneStitchSrcNs' = [laneStitchSrcNs EXCEPT ![l] = srcNs]
          /\ laneLastHeal' = [laneLastHeal EXCEPT ![l] = hlStart]
          /\ laneLastSpanEnd' = [laneLastSpanEnd EXCEPT ![l] = sEnd]
          /\ UNCHANGED <<laneNs, starts>>

SaveCheckpoint(l) ==
    /\ laneCursor[l] \in Checkpoints
    /\ Len(laneSlots[l]) = laneCursor[l] \div B
    /\ Cardinality(starts) < MaxStarts
    /\ IF Bug = "save_unhealed_ckpt"
       THEN TRUE
       ELSE laneCursor[l] >= laneMinStart[l]
    /\ LET rec == [
             ns |-> laneNs[l],
             slots |-> laneSlots[l],
             pos |-> laneCursor[l],
             healed |-> (laneCursor[l] >= laneMinStart[l])
           ]
       IN /\ rec \notin starts
          /\ starts' = starts \cup {rec}
          /\ poolRefs' = [s \in Slots |->
                            poolRefs[s] + CountSlotInSeq(s, laneSlots[l])]
          /\ UNCHANGED <<slotGen, laneNs, laneCursor, laneMinStart, laneSlots,
                         laneStitchSrcNs, laneLastHeal, laneLastSpanEnd>>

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
    /\ UNCHANGED <<laneNs, laneCursor, laneMinStart, laneSlots,
                   laneStitchSrcNs, laneLastHeal, laneLastSpanEnd>>

ReleaseLane(l) ==
    /\ Len(laneSlots[l]) > 0
    /\ poolRefs' = [s \in Slots |->
                      poolRefs[s] - CountSlotInSeq(s, laneSlots[l])]
    /\ laneSlots' = [laneSlots EXCEPT ![l] = <<>>]
    /\ laneCursor' = [laneCursor EXCEPT ![l] = 0]
    /\ laneMinStart' = [laneMinStart EXCEPT ![l] = 0]
    /\ laneStitchSrcNs' = [laneStitchSrcNs EXCEPT ![l] = -1]
    /\ laneLastHeal' = [laneLastHeal EXCEPT ![l] = 0]
    /\ laneLastSpanEnd' = [laneLastSpanEnd EXCEPT ![l] = 0]
    /\ UNCHANGED <<slotGen, laneNs, starts>>

Next ==
    \/ \E l \in Lanes, ns \in Namespaces : Admit(l, ns)
    \/ \E l \in Lanes : PrefillBlock(l)
    \/ \E l \in Lanes, st \in starts, s0 \in 0..2, s1 \in 4..PromptTokens :
         ZeroCopyStitchFromStart(l, st, s0, s1)
    \/ \E l \in Lanes, ns \in Namespaces, s0 \in 0..2, s1 \in 4..PromptTokens :
         CopyOrIkvStitch(l, ns, s0, s1)
    \/ \E l \in Lanes : SaveCheckpoint(l)
    \/ \E st \in starts : EvictStart(st)
    \/ \E l \in Lanes : ReleaseLane(l)

Spec == Init /\ [][Next]_vars

TypeOK ==
    /\ poolRefs \in [Slots -> 0..6]
    /\ slotGen \in [Slots -> 0..(MaxGen + 1)]
    /\ laneNs \in [Lanes -> Namespaces]
    /\ laneCursor \in [Lanes -> 0..PromptTokens]
    /\ laneMinStart \in [Lanes -> 0..(PromptTokens + W)]
    /\ laneStitchSrcNs \in [Lanes -> Namespaces \cup {-1}]
    /\ laneLastHeal \in [Lanes -> 0..PromptTokens]
    /\ laneLastSpanEnd \in [Lanes -> 0..PromptTokens]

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

\* Every stitch reserves at least `W` (`1,024` tokens) of exact SWA + `cs` healing tail on a `B`-block boundary.
HealingWindowCovered ==
    \A l \in Lanes :
        laneLastHeal[l] > 0 =>
            /\ laneLastSpanEnd[l] - laneLastHeal[l] >= W
            /\ laneLastHeal[l] % B = 0

\* No `RetainedStart` is ever saved inside an incomplete `< W` post-stitch SWA healing tail.
SavedCheckpointsHealed ==
    \A st \in starts : st.healed = TRUE

=============================================================================
