--------------------------- MODULE ServeStepTrace ---------------------------
\* One frame per invocation of the step planner used by serve ("plan"), and one per step-time
\* charge ("charge"). The workload supplies runnable and pending flags, both positions and the
\* measured step times. The plan, wait counters and share credit on return are observations
\* checked against the policy below (specs/CacheScheduler.tla, ServeSteps = TRUE;
\* specs/ServeMixedStep.tla when f.mixed = TRUE).
EXTENDS Integers, Sequences, FiniteSets, ServeStepTraceData

VARIABLE frame
Init == frame = 1
Next == IF frame < Len(Frames) THEN frame' = frame + 1 ELSE UNCHANGED frame
Spec == Init /\ [][Next]_frame

Min(a, b) == IF a < b THEN a ELSE b
Max(a, b) == IF a > b THEN a ELSE b

\* Deterministic priority inside a phase: an older wait wins, then lane ID.
Before(f, i, j) ==
    \/ f.before[i] > f.before[j]
    \/ /\ f.before[i] = f.before[j]
       /\ i < j

RECURSIVE Tokens(_, _)
Tokens(f, lanes) ==
    IF lanes = {} THEN 0 ELSE
        LET i == CHOOSE lane \in lanes : TRUE
        IN f.spans[i] + Tokens(f, lanes \ {i})

RECURSIVE SortLanes(_, _)
SortLanes(f, S) ==
    IF S = {} THEN <<>>
    ELSE LET best == CHOOSE i \in S : \A j \in S \ {i} : Before(f, i, j)
         IN  <<best>> \o SortLanes(f, S \ {best})

\* Largest span ending on a block boundary, or the prompt's final tail (src/scheduler.rs:aligned_span).
AlignedSpan(nPast, pfEnd, maxTok, align) ==
    LET rem == IF pfEnd > nPast THEN pfEnd - nPast ELSE 0
        mis == IF align > 0 THEN nPast % align ELSE 0
        dist == align - mis
        tBlk == (Min(maxTok, rem) \div align) * align
    IN  IF rem = 0 \/ maxTok <= 0 \/ align = 0 THEN 0
        ELSE IF mis # 0 THEN
            IF rem <= dist THEN (IF rem <= maxTok THEN rem ELSE 0)
            ELSE (IF dist <= maxTok THEN dist ELSE 0)
        ELSE IF rem <= maxTok THEN rem
        ELSE IF tBlk >= align THEN tBlk ELSE 0

RECURSIVE PickedPrefix(_, _, _)
PickedPrefix(f, seq, remBudget) ==
    IF seq = <<>> THEN <<>>
    ELSE LET i == Head(seq)
             minT == AlignedSpan(f.pos[i], f.endPos[i], f.align, f.align)
         IN  IF minT = 0 \/ minT > remBudget THEN <<>>
             ELSE <<[lane |-> i, minT |-> minT]>> \o PickedPrefix(f, Tail(seq), remBudget - minT)

RECURSIVE SumMinT(_)
SumMinT(picked) ==
    IF picked = <<>> THEN 0 ELSE Head(picked).minT + SumMinT(Tail(picked))

RECURSIVE ExpandPicked(_, _, _)
ExpandPicked(f, picked, leftover) ==
    IF picked = <<>> THEN [x \in {} |-> 0]
    ELSE LET h == Head(picked)
             i == h.lane
             t == AlignedSpan(f.pos[i], f.endPos[i], h.minT + leftover, f.align)
             rest == ExpandPicked(f, Tail(picked), leftover - (t - h.minT))
         IN  [x \in ({i} \cup DOMAIN rest) |-> IF x = i THEN t ELSE rest[x]]

\* Both classes waiting: prefill when its share credit is >= 0 and no decoder is at the ceiling,
\* or when a prefiller reached the ceiling ahead of every decoder. Share 0 is the tick policy.
Phase(f, decode, prefill) ==
    IF decode = {} THEN IF prefill = {} THEN "idle" ELSE "prefill"
    ELSE IF prefill = {} THEN "decode"
    ELSE LET prefillCeiling == /\ \E i \in prefill : f.before[i] = f.ceiling
                               /\ \A i \in decode : f.before[i] < f.ceiling
             decodeCeiling  == \E i \in decode : f.before[i] = f.ceiling
             shareOwed      == f.share > 0 /\ f.credit >= 0
         IN  IF prefillCeiling \/ (shareOwed /\ ~decodeCeiling) THEN "prefill" ELSE "decode"

\* Reserve a slot for every prefiller at the ceiling, and at the ceiling - 1 when an unserved
\* decoder is at the ceiling - 1 (it reaches the ceiling in this step and runs next).
ReserveAt(f, unservedDecode) ==
    IF \E i \in unservedDecode : f.before[i] + 1 >= f.ceiling THEN f.ceiling - 1 ELSE f.ceiling

\* Unaligned or sub-block (< align) prefill fallback: one-token ceiling reservation.
UnalignedPrefillSpan(f, prefill, unservedDecode, pfBudget, i) ==
    LET earlier == {j \in prefill : Before(f, j, i)}
        left == Max(1, pfBudget) - Tokens(f, earlier)
        owed == {j \in prefill : Before(f, i, j) /\ f.before[j] >= ReserveAt(f, unservedDecode)}
        remaining == f.endPos[i] - f.pos[i]
        grant == Min(remaining, Max(1, left - Cardinality(owed)))
    IN  IF left <= 0 THEN 0
        ELSE IF /\ f.align > 0 /\ grant > f.align /\ grant < remaining
             THEN grant - ((f.pos[i] + grant) % f.align)
             ELSE grant

PrefillSpansMap(f, prefill, unservedDecode, pfBudget) ==
    IF prefill = {} THEN [x \in {} |-> 0]
    ELSE IF f.align = 0 \/ pfBudget < f.align THEN
        [i \in prefill |-> UnalignedPrefillSpan(f, prefill, unservedDecode, pfBudget, i)]
    ELSE
        LET pfSeq == SortLanes(f, prefill)
            picked == PickedPrefix(f, pfSeq, pfBudget)
            reserved == SumMinT(picked)
            expanded == ExpandPicked(f, picked, pfBudget - reserved)
        IN  [i \in prefill |-> IF i \in DOMAIN expanded THEN expanded[i] ELSE 0]

MixedEnabled(f) == "mixed" \in DOMAIN f /\ f.mixed = TRUE

ValidPlan(f) ==
    LET lanes == DOMAIN f.runnable
        decode == {i \in lanes : f.runnable[i] /\ f.pending[i] /\ f.pos[i] >= f.endPos[i]}
        prefill == {i \in lanes : f.runnable[i] /\ f.pos[i] < f.endPos[i]}
        contended == decode # {} /\ prefill # {}
        rawPhase == Phase(f, decode, prefill)
        firstPf == IF prefill # {} THEN Head(SortLanes(f, prefill)) ELSE 0
        firstPfMin == IF prefill = {} THEN 0
                      ELSE IF f.align > 0 THEN AlignedSpan(f.pos[firstPf], f.endPos[firstPf], f.align, f.align)
                      ELSE 1
        wantMode == IF rawPhase = "prefill" /\ decode # {} /\ MixedEnabled(f) /\ firstPfMin > 0 /\ f.budget > firstPfMin
                    THEN "mixed"
                    ELSE rawPhase
        decCap == IF wantMode = "decode" THEN Max(1, f.budget)
                  ELSE IF wantMode = "mixed" THEN f.budget - firstPfMin
                  ELSE 0
        decChosen == {i \in decode : Cardinality({j \in decode : Before(f, j, i)}) < decCap}
        unservedDec == decode \ decChosen
        pfBudget == IF wantMode = "prefill" THEN f.budget
                    ELSE IF wantMode = "mixed" THEN f.budget - Cardinality(decChosen)
                    ELSE 0
        pfMap == IF wantMode \in {"prefill", "mixed"}
                 THEN PrefillSpansMap(f, prefill, unservedDec, pfBudget)
                 ELSE [x \in {} |-> 0]
        wantSpan(i) == IF i \in decChosen THEN 1
                       ELSE IF i \in DOMAIN pfMap THEN pfMap[i]
                       ELSE 0
    IN  /\ lanes # {}
        /\ DOMAIN f.pending = lanes
        /\ \A s \in {f.before, f.after, f.pos, f.endPos, f.starts, f.spans} : DOMAIN s = lanes
        /\ f.ceiling = 16 /\ f.budget \in Nat /\ f.align \in Nat
        /\ f.share \in 0..100
        /\ f.mode = wantMode
        \* A homogeneous contended step leaves its class to be charged; mixed and uncontended steps leave "none" (0 credit delta on mixed).
        /\ f.cls = IF contended /\ wantMode \in {"decode", "prefill"} THEN wantMode ELSE "none"
        /\ f.creditAfter = IF contended THEN f.credit ELSE 0
        /\ \A i \in lanes :
               /\ f.before[i] \in 0..f.ceiling /\ f.after[i] \in 0..f.ceiling
               /\ f.runnable[i] \in BOOLEAN /\ f.pending[i] \in BOOLEAN
               /\ f.pos[i] \in Nat /\ f.endPos[i] \in Nat
               /\ f.spans[i] = wantSpan(i)
               /\ f.starts[i] = IF f.spans[i] > 0 THEN f.pos[i] ELSE 0
               \* The counter is exact; a lane that sits out the step keeps its age, capped at
               \* the ceiling - 1. `before` in 0..ceiling on the next frame is the bypass bound.
               /\ f.after[i] = IF f.spans[i] > 0 THEN 0
                               ELSE IF i \in decode \cup prefill
                                    THEN f.before[i] + 1
                                    ELSE Min(f.before[i], f.ceiling - 1)

\* Decode time adds share * t, prefill time subtracts (100 - share) * t, t clamped to 1..cap,
\* and the credit stays within one capped step either side of zero.
ValidCharge(f) ==
    LET t == Min(f.cap, Max(1, f.elapsed))
        delta == IF f.cls = "decode" THEN f.share * t ELSE -((100 - f.share) * t)
    IN  /\ f.share \in 0..100 /\ f.elapsed \in Nat /\ f.cap = 4000000
        /\ f.creditAfter = IF f.cls = "none" THEN f.credit
                           ELSE Max(-((100 - f.share) * f.cap), Min(f.share * f.cap, f.credit + delta))

\* Within one capture (seq > 0) the credit carries over from the previous frame, and a charge
\* consumes exactly the class the previous plan left (or nothing after another charge).
Chained(f, g) ==
    /\ f.credit = g.creditAfter
    /\ f.share = g.share
    /\ f.kind = "charge" => f.cls = (IF g.kind = "plan" THEN g.cls ELSE "none")

ValidFrame(k) ==
    LET f == Frames[k]
    IN  /\ f.version = 3
        /\ f.seq \in Nat
        /\ f.seq = 0 => f.credit = 0
        /\ f.seq > 0 => k > 1 /\ Frames[k - 1].seq = f.seq - 1 /\ Chained(f, Frames[k - 1])
        /\ CASE f.kind = "plan"   -> ValidPlan(f)
             [] f.kind = "charge" -> ValidCharge(f)
             [] OTHER             -> FALSE

AgreesWithPlannerPolicy == IF Len(Frames) = 0 THEN FALSE ELSE ValidFrame(frame)
=============================================================================
