---------------------------- MODULE SparseTopk ----------------------------
\* Lifecycle of BlockKind::Full WHT-2bit page sketches and dynamic Top-K
\* sparse decode selection (src/blocks.rs, src/engine.rs, src/kernels.metal).
\*
\* Each 64-token Full pool slot tracks:
\*   - generation `gen[s]` and reference count `refs[s]` in `BlockPool`;
\*   - ground-truth KV content version `kvVer[s]` and true WHT-2bit score `trueScore[s]`;
\*   - sidecar sketch version `skVer[s]` (`0` = cleared/dirty, else the KV version
\*     summarized into `skScore[s]`).
\*
\* Decode invariant (`sparse_full_decode_plan` + `k_score_full_sketch_dec`):
\*   - BudgetBlocks == Anchors + Recent + TopK.
\*   - Short-context passthrough: whenever `nblks <= BudgetBlocks`, sparse scoring
\*     is skipped completely and decode attends exact dense `0..(nblks - 1)`.
\*   - Active sparse retrieval: whenever `nblks > BudgetBlocks`, any dirty/restored
\*     slot (`skVer[s] = 0`) is rebuilt from KV before scoring (`k_build_full_sketch_slots`),
\*     anchors `0..(Anchors - 1)` and recent `(nblks - Recent)..(nblks - 1)` are pinned,
\*     exact Top-K far blocks in `Anchors..(nblks - Recent - 1)` are chosen by
\*     `(skScore DESC, blk ASC)`, and `selected` is compacted in strictly ascending
\*     block-index order for deterministic split-K reduction.
\*
\* `Bug` selects reversed negative witnesses:
\*   "nopassthrough" runs sparse selection at `nblks = BudgetBlocks`: PassthroughExact fails.
\*   "stalesketch"   reusing a freed slot forgets to reset `skVer[s]` to 0, leaving the
\*                   prior generation's sketch version/score live: SketchesFreshBeforeScore fails.
\*   "spilldirty"    SSD restore marks `skVer[s] = 0` dirty, but decode omits dirty-slot
\*                   catch-up before scoring: SketchesFreshBeforeScore fails.
\*   "dropanchor"    omits pinned prefix anchor blocks: AnchorsAndRecentPinned fails.
\*   "droprecent"    omits pinned recent window blocks: AnchorsAndRecentPinned fails.
\*   "unsorted"      emits `Anchor \o Recent \o TopK` without ascending block compaction:
\*                   SelectedSortedUnique fails.
EXTENDS Integers, FiniteSets, Sequences, TLC

CONSTANTS Capacity, MaxGen, Anchors, Recent, TopK, MaxBlocks, Bug

ASSUME /\ Capacity \in Nat \ {0}
       /\ MaxGen \in Nat \ {0}
       /\ Anchors \in Nat
       /\ Recent \in Nat \ {0}
       /\ TopK \in Nat \ {0}
       /\ MaxBlocks > Anchors + Recent + TopK
       /\ MaxBlocks <= Capacity
       /\ Bug \in {"none", "nopassthrough", "stalesketch", "spilldirty",
                   "dropanchor", "droprecent", "unsorted"}

Slots == 1..Capacity
Blocks == 0..(MaxBlocks - 1)
Scores == 1..2
BudgetBlocks == Anchors + Recent + TopK

VARIABLES gen, refs, kvVer, trueScore, skVer, skScore, nblks, bt, btGen, mode, selected
vars == <<gen, refs, kvVer, trueScore, skVer, skScore, nblks, bt, btGen, mode, selected>>

SortAsc(S) ==
  [i \in 1..Cardinality(S) |->
    CHOOSE x \in S : Cardinality({y \in S : y < x}) = i - 1]

SeqSet(seq) == {seq[i] : i \in 1..Len(seq)}

RankBetter(scoreFn, b1, b2) ==
  \/ scoreFn[b1] > scoreFn[b2]
  \/ (scoreFn[b1] = scoreFn[b2] /\ b1 < b2)

TopKFar(F, scoreFn) ==
  {b \in F : Cardinality({x \in F \ {b} : RankBetter(scoreFn, x, b)}) < TopK}

TypeOK ==
  /\ gen \in [Slots -> 0..MaxGen]
  /\ refs \in [Slots -> 0..1]
  /\ kvVer \in [Slots -> 0..MaxGen]
  /\ trueScore \in [Slots -> {0} \cup Scores]
  /\ skVer \in [Slots -> 0..MaxGen]
  /\ skScore \in [Slots -> {0} \cup Scores]
  /\ nblks \in 0..MaxBlocks
  /\ bt \in [Blocks -> {0} \cup Slots]
  /\ btGen \in [Blocks -> 0..MaxGen]
  /\ mode \in {"idle", "passthrough", "sparse"}
  /\ selected \in Seq(Blocks)

Init ==
  /\ gen = [s \in Slots |-> 0]
  /\ refs = [s \in Slots |-> 0]
  /\ kvVer = [s \in Slots |-> 0]
  /\ trueScore = [s \in Slots |-> 0]
  /\ skVer = [s \in Slots |-> 0]
  /\ skScore = [s \in Slots |-> 0]
  /\ nblks = 0
  /\ bt = [b \in Blocks |-> 0]
  /\ btGen = [b \in Blocks |-> 0]
  /\ mode = "idle"
  /\ selected = <<>>

\* Allocate free Full slot `s`, bump its generation, write block `nblks` KV (`score = sc`),
\* and build its WHT-2bit sketch (unless `Bug = "stalesketch"` forgets to clear a reused slot's old sketch).
AppendBlock(s, sc) ==
  /\ nblks < MaxBlocks
  /\ s \in Slots /\ refs[s] = 0 /\ gen[s] < MaxGen
  /\ sc \in Scores
  /\ LET g1 == gen[s] + 1
         keepStale == (Bug = "stalesketch" /\ gen[s] > 0 /\ skVer[s] > 0)
     IN /\ gen' = [gen EXCEPT ![s] = g1]
        /\ refs' = [refs EXCEPT ![s] = 1]
        /\ kvVer' = [kvVer EXCEPT ![s] = g1]
        /\ trueScore' = [trueScore EXCEPT ![s] = sc]
        /\ skVer' = [skVer EXCEPT ![s] = IF keepStale THEN @ ELSE g1]
        /\ skScore' = [skScore EXCEPT ![s] = IF keepStale THEN @ ELSE sc]
        /\ bt' = [bt EXCEPT ![nblks] = s]
        /\ btGen' = [btGen EXCEPT ![nblks] = g1]
        /\ nblks' = nblks + 1
        /\ mode' = "idle"
        /\ selected' = <<>>

\* Evict mapped block `b` to SSD and restore its KV bytes into slot `s` (`on_slot_restored_from_spill`
\* marks `skVer'[s] = 0` dirty so GPU `k_build_full_sketch_slots` rebuilds it before scoring).
SpillRestoreBlock(b, s) ==
  /\ b \in 0..(nblks - 1)
  /\ LET old == bt[b]
     IN /\ old \in Slots
        /\ s \in Slots /\ (s = old \/ refs[s] = 0) /\ gen[s] < MaxGen
        /\ LET g1 == gen[s] + 1
               sc == trueScore[old]
           IN /\ gen' = [gen EXCEPT ![s] = g1]
              /\ refs' = [x \in Slots |-> IF x = s THEN 1 ELSE IF x = old THEN 0 ELSE refs[x]]
              /\ kvVer' = [kvVer EXCEPT ![s] = g1]
              /\ trueScore' = [trueScore EXCEPT ![s] = sc]
              /\ skVer' = [skVer EXCEPT ![s] = 0]
              /\ skScore' = [skScore EXCEPT ![s] = 0]
              /\ bt' = [bt EXCEPT ![b] = s]
              /\ btGen' = [btGen EXCEPT ![b] = g1]
              /\ UNCHANGED nblks
              /\ mode' = "idle"
              /\ selected' = <<>>

\* End/reset the lane, releasing all mapped Full slots back to the pool for reuse.
ResetLane ==
  /\ nblks > 0
  /\ refs' = [s \in Slots |-> 0]
  /\ nblks' = 0
  /\ bt' = [b \in Blocks |-> 0]
  /\ btGen' = [b \in Blocks |-> 0]
  /\ mode' = "idle"
  /\ selected' = <<>>
  /\ UNCHANGED <<gen, kvVer, trueScore, skVer, skScore>>

\* Execute one full-attention decode step over `0..(nblks - 1)`.
DecodeStep ==
  /\ nblks > 0
  /\ LET forceSparse == (Bug = "nopassthrough" /\ nblks = BudgetBlocks /\ nblks > Anchors + Recent)
         usePassthrough == (nblks <= BudgetBlocks /\ ~forceSparse)
     IN IF usePassthrough
        THEN /\ mode' = "passthrough"
             /\ selected' = [i \in 1..nblks |-> i - 1]
             /\ UNCHANGED <<gen, refs, kvVer, trueScore, skVer, skScore, nblks, bt, btGen>>
        ELSE LET mappedSlots == {bt[b] : b \in 0..(nblks - 1)}
                 skVer1 == [s \in Slots |->
                             IF Bug # "spilldirty" /\ s \in mappedSlots /\ skVer[s] = 0
                             THEN kvVer[s]
                             ELSE skVer[s]]
                 skScore1 == [s \in Slots |->
                               IF Bug # "spilldirty" /\ s \in mappedSlots /\ skVer[s] = 0
                               THEN trueScore[s]
                               ELSE skScore[s]]
                 blkScore == [b \in 0..(nblks - 1) |-> skScore1[bt[b]]]
                 anchorSet == IF Bug = "dropanchor" THEN {} ELSE 0..(Anchors - 1)
                 recentSet == IF Bug = "droprecent" THEN {} ELSE (nblks - Recent)..(nblks - 1)
                 farSet == Anchors..(nblks - Recent - 1)
                 topkSet == TopKFar(farSet, blkScore)
                 selUnion == anchorSet \cup topkSet \cup recentSet
                 selSeq == IF Bug = "unsorted"
                           THEN SortAsc(anchorSet) \o SortAsc(recentSet) \o SortAsc(topkSet)
                           ELSE SortAsc(selUnion)
             IN /\ skVer' = skVer1
                /\ skScore' = skScore1
                /\ mode' = "sparse"
                /\ selected' = selSeq
                /\ UNCHANGED <<gen, refs, kvVer, trueScore, nblks, bt, btGen>>

Next ==
  \/ \E s \in Slots, sc \in Scores : AppendBlock(s, sc)
  \/ \E b \in Blocks, s \in Slots : SpillRestoreBlock(b, s)
  \/ ResetLane
  \/ DecodeStep

Spec == Init /\ [][Next]_vars

\* 1. Short-context passthrough runs iff `nblks <= BudgetBlocks`, attending exact `0..(nblks - 1)`.
PassthroughExact ==
  /\ (mode = "passthrough") =>
       /\ nblks <= BudgetBlocks
       /\ selected = [i \in 1..nblks |-> i - 1]
  /\ (mode = "sparse") => nblks > BudgetBlocks

\* 2. Every block scored or attended in sparse mode has a fresh current-generation sketch matching KV.
SketchesFreshBeforeScore ==
  (mode = "sparse") =>
    \A b \in 0..(nblks - 1) :
      LET s == bt[b]
      IN /\ s \in Slots
         /\ btGen[b] = gen[s]
         /\ kvVer[s] = gen[s]
         /\ skVer[s] = kvVer[s]
         /\ skScore[s] = trueScore[s]

\* 3. Every anchor block `0..(Anchors - 1)` and recent block `(nblks - Recent)..(nblks - 1)` is retained.
AnchorsAndRecentPinned ==
  (mode = "sparse") =>
    /\ (0..(Anchors - 1)) \subseteq SeqSet(selected)
    /\ ((nblks - Recent)..(nblks - 1)) \subseteq SeqSet(selected)

\* 4. Selected block indices are strictly ascending (unique + deterministic split-K order) and exact-sized.
SelectedSortedUnique ==
  /\ (mode # "idle") =>
       \A i \in 1..(Len(selected) - 1) : selected[i] < selected[i + 1]
  /\ (mode = "sparse") => Len(selected) = BudgetBlocks

\* 5. Sparse Top-K chooses the exact highest-scoring far blocks (with deterministic ascending tie-break).
TopKOptimal ==
  (mode = "sparse") =>
    LET farSet == Anchors..(nblks - Recent - 1)
        chosenFar == SeqSet(selected) \cap farSet
        droppedFar == farSet \ chosenFar
        blkScore == [b \in 0..(nblks - 1) |-> skScore[bt[b]]]
    IN /\ Cardinality(chosenFar) = TopK
       /\ \A bc \in chosenFar, bd \in droppedFar : RankBetter(blkScore, bc, bd)
=============================================================================
