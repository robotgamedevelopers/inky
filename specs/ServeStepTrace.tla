--------------------------- MODULE ServeStepTrace ---------------------------
\* One frame per invocation of the step planner used by serve ("plan"), and one per step-time
\* charge ("charge"). The workload supplies runnable and pending flags, both positions and the
\* measured step times. The plan, wait counters and share credit on return are observations
\* checked against the policy below (specs/CacheScheduler.tla, ServeSteps = TRUE).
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

\* A prefill step reserves a token for every prefiller at the ceiling, and at the ceiling - 1
\* when a decoder is at the ceiling - 1 (it reaches the ceiling in this step and runs next).
ReserveAt(f, decode) ==
    IF \E i \in decode : f.before[i] + 1 >= f.ceiling THEN f.ceiling - 1 ELSE f.ceiling

\* The planner's aligned_span: the largest span of at most m tokens from n that ends on a block
\* boundary, or is the prompt's final tail. A start inside a block stops at the next boundary.
\* 0 when no such span fits.
AlignedSpan(n, e, m, a) ==
    LET rem == e - n
    IN  IF rem <= 0 \/ m = 0 THEN 0
        ELSE IF n % a # 0
             THEN LET dist == a - (n % a)
                  IN  IF rem <= dist THEN (IF rem <= m THEN rem ELSE 0)
                      ELSE (IF dist <= m THEN dist ELSE 0)
        ELSE IF rem <= m THEN rem
        ELSE LET t == (Min(m, rem) \div a) * a
             IN  IF t >= a THEN t ELSE 0

\* The smallest span a prefiller can take in an aligned step: one block, or less to reach a boundary or its end.
MinSpan(f, i) == AlignedSpan(f.pos[i], f.endPos[i], f.align, f.align)

RECURSIVE SumMin(_, _)
SumMin(f, lanes) ==
    IF lanes = {} THEN 0 ELSE
        LET i == CHOOSE lane \in lanes : TRUE
        IN MinSpan(f, i) + SumMin(f, lanes \ {i})

\* An aligned prefill step (align > 0, budget >= align) takes prefillers in priority order while
\* their minimum spans fit the budget, and stops at the first that does not (it waits; it is not
\* given a shorter span). The budget left after those minimums goes to the picked lanes in order.
Picked(f, candidates) ==
    {j \in candidates : SumMin(f, {k \in candidates : Before(f, k, j)} \cup {j}) <= f.budget}

AlignedGrant(f, candidates, i) ==
    LET picked == Picked(f, candidates)
        earlier == {j \in picked : Before(f, j, i)}
        leftover == f.budget - SumMin(f, picked) - (Tokens(f, earlier) - SumMin(f, earlier))
    IN  IF i \notin picked THEN 0
        ELSE AlignedSpan(f.pos[i], f.endPos[i], MinSpan(f, i) + leftover, f.align)

\* Each earlier lane has a uniquely determined allocation. Use its observed
\* span to compute the residual budget; its own equation is checked as well.
Span(f, candidates, decode, i) ==
    IF i \notin candidates THEN 0 ELSE
    IF f.mode = "prefill" /\ f.align > 0 /\ f.budget >= f.align THEN AlignedGrant(f, candidates, i) ELSE
        LET earlier == {j \in candidates : Before(f, j, i)}
            left == Max(1, f.budget) - Tokens(f, earlier)
            owed == {j \in candidates : Before(f, i, j) /\ f.before[j] >= ReserveAt(f, decode)}
            remaining == f.endPos[i] - f.pos[i]
            grant == Min(remaining, Max(1, left - Cardinality(owed)))
        IN  IF left <= 0 THEN 0
            ELSE IF f.mode = "decode" THEN 1
            ELSE IF /\ f.align > 0 /\ grant > f.align /\ grant < remaining
                 THEN grant - ((f.pos[i] + grant) % f.align)
                 ELSE grant

ValidPlan(f) ==
    LET lanes == DOMAIN f.runnable
        decode == {i \in lanes : f.runnable[i] /\ f.pending[i] /\ f.pos[i] >= f.endPos[i]}
        prefill == {i \in lanes : f.runnable[i] /\ f.pos[i] < f.endPos[i]}
        contended == decode # {} /\ prefill # {}
        candidates == CASE f.mode = "decode" -> decode
                        [] f.mode = "prefill" -> prefill
                        [] OTHER -> {}
    IN  /\ lanes # {}
        /\ DOMAIN f.pending = lanes
        /\ \A s \in {f.before, f.after, f.pos, f.endPos, f.starts, f.spans} : DOMAIN s = lanes
        /\ f.ceiling = 16 /\ f.budget \in Nat /\ f.align \in Nat
        /\ f.share \in 0..100
        /\ f.mode = Phase(f, decode, prefill)
        \* A contended step leaves its class to be charged; otherwise the credit restarts at 0.
        /\ f.cls = IF contended THEN f.mode ELSE "none"
        /\ f.creditAfter = IF contended THEN f.credit ELSE 0
        /\ \A i \in lanes :
               /\ f.before[i] \in 0..f.ceiling /\ f.after[i] \in 0..f.ceiling
               /\ f.runnable[i] \in BOOLEAN /\ f.pending[i] \in BOOLEAN
               /\ f.pos[i] \in Nat /\ f.endPos[i] \in Nat
               /\ f.spans[i] = Span(f, candidates, decode, i)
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
