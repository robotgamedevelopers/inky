--------------------------- MODULE ServeStepTrace ---------------------------
\* One frame per invocation of the step planner used by serve ("plan"), and one per step-time
\* charge ("charge"). The workload supplies runnable and pending flags, both positions and the
\* measured step times. The plan, wait counters and share credit on return are observations
\* checked against the policy below (specs/CacheScheduler.tla, ServeSteps = TRUE). With mixed
\* steps (INK_MIXED_STEPS, f.mixed) a prefill-phase step also carries the decoders: the abstract
\* policy is specs/ServeMixedStep.tla, and this module binds the planner's exact slicing to it.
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

\* A prefill step owes a span to every prefiller at the ceiling, and at the ceiling - 1 when a
\* decoder is at the ceiling - 1 (it reaches the ceiling in this step and runs next).
\* In a mixed step only the decoders it leaves out count: the ones it serves do not age.
ReserveAt(f, decode) ==
    IF \E i \in decode : f.before[i] + 1 >= f.ceiling THEN f.ceiling - 1 ELSE f.ceiling
Owed(f, candidates, decode) == {j \in candidates : f.before[j] >= ReserveAt(f, decode)}

\* The lanes of S ahead of i in the step's order, and behind it.
Ahead(f, S, i) == {j \in S : Before(f, j, i)}
Behind(f, S, i) == {j \in S : Before(f, i, j)}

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

\* The smallest whole span a prefiller can take: one block, or less to reach a boundary or its end.
MinSpan(f, i) == AlignedSpan(f.pos[i], f.endPos[i], f.align, f.align)

RECURSIVE SumMin(_, _)
SumMin(f, lanes) ==
    IF lanes = {} THEN 0 ELSE
        LET i == CHOOSE lane \in lanes : TRUE
        IN MinSpan(f, i) + SumMin(f, lanes \ {i})

\* With a block alignment and a budget of at least one block, whole spans go out in priority
\* order: a lane is picked while its minimum fits the budget and still leaves one token for
\* every owed lane behind it, and the first lane that does not fit ends the round.
Fits(f, B, candidates, owed, k) ==
    SumMin(f, Ahead(f, candidates, k) \cup {k}) + Cardinality(Behind(f, owed, k)) <= B
Picked(f, B, candidates, owed) ==
    IF f.align > 0 /\ B >= f.align
    THEN {j \in candidates : \A k \in Ahead(f, candidates, j) \cup {j} : Fits(f, B, candidates, owed, k)}
    ELSE {}

\* Every owed lane has a whole span: the lanes left out wait (none is owed, and none is given a
\* shorter span), and the budget the minimums left goes to the picked lanes in order. Each earlier
\* lane has a uniquely determined allocation; its observed span gives the residual budget, and
\* its own equation is checked as well.
WholeGrant(f, B, picked, i) ==
    LET earlier == Ahead(f, picked, i)
        leftover == B - SumMin(f, picked) - (Tokens(f, earlier) - SumMin(f, earlier))
    IN  AlignedSpan(f.pos[i], f.endPos[i], MinSpan(f, i) + leftover, f.align)

\* A token grant: what is left, less one token for every owed lane behind, and at least a token.
\* A grant of more than a block that does not finish the prompt is cut back to a block boundary.
TokenGrant(f, B, candidates, owed, i) ==
    LET left == Max(1, B) - Tokens(f, Ahead(f, candidates, i))
        remaining == f.endPos[i] - f.pos[i]
        grant == Min(remaining, Max(1, left - Cardinality(Behind(f, owed, i))))
    IN  IF left <= 0 THEN 0
        ELSE IF /\ f.align > 0 /\ grant > f.align /\ grant < remaining
             THEN grant - ((f.pos[i] + grant) % f.align)
             ELSE grant

\* The bound comes before alignment. When an owed lane is left without a whole span (and with no
\* alignment, or a budget below one block, where nothing is picked), the picked lanes keep exactly
\* their minimum and every other lane takes a token grant in order: an owed lane is never made to
\* wait for a block.
PrefillSpan(f, B, candidates, decode, i) ==
    LET owed == Owed(f, candidates, decode)
        picked == Picked(f, B, candidates, owed)
        whole == f.align > 0 /\ B >= f.align /\ owed \subseteq picked
    IN  IF whole THEN (IF i \in picked THEN WholeGrant(f, B, picked, i) ELSE 0)
        ELSE IF i \in picked THEN MinSpan(f, i)
        ELSE TokenGrant(f, B, candidates, owed, i)

\* ---- Mixed steps (INK_MIXED_STEPS) ----
\* f.mixed: this step may mix (the switch is on, no DSpark, no LoopCD lane); f.mixedSteps: the
\* switch itself. A prefill-phase step with decoders waiting mixes when the step budget has room
\* for the first prefiller's smallest whole span (`first_pf_min`) and more.
\* `first_pf_min`: the oldest prefiller's smallest whole span (one token without alignment).
FirstPfMin(f, prefill) ==
    IF prefill = {} THEN 0
    ELSE LET first == CHOOSE i \in prefill : \A j \in prefill \ {i} : Before(f, i, j)
         IN  IF f.align > 0 THEN MinSpan(f, first) ELSE 1
Mixes(f, decode, prefill) ==
    /\ f.mixed = TRUE
    /\ Phase(f, decode, prefill) = "prefill"
    /\ decode # {}
    /\ FirstPfMin(f, prefill) > 0
    /\ f.stepBudget > FirstPfMin(f, prefill)
\* The decoders a mixed step serves: the first stepBudget - first_pf_min in order, one row each.
MixedDecode(f, decode, prefill) ==
    {i \in decode : Cardinality(Ahead(f, decode, i)) < f.stepBudget - FirstPfMin(f, prefill)}
\* The tokens of the prefillers owed a span (`urgent`): their smallest whole spans (a token each
\* without alignment). The cap is lifted to fund them, so the cap never breaks the bound.
RECURSIVE UrgentTokens(_, _)
UrgentTokens(f, owed) ==
    IF owed = {} THEN 0 ELSE
        LET i == CHOOSE lane \in owed : TRUE
        IN (IF f.align > 0 THEN MinSpan(f, i) ELSE 1) + UrgentTokens(f, owed \ {i})
CapLimit(f) == IF f.prefillCap > 0 THEN f.prefillCap ELSE f.stepBudget
\* A mixed step's prefill budget: the room the decode rows leave, cut by the cap, which never goes
\* below first_pf_min or the owed prefillers' whole spans.
MixedPrefillBudget(f, decode, prefill) ==
    LET served == MixedDecode(f, decode, prefill)
        owed == Owed(f, prefill, decode \ served)
    IN  Min(f.stepBudget - Cardinality(served),
            Max(CapLimit(f), Max(UrgentTokens(f, owed), FirstPfMin(f, prefill))))

\* A decode step takes the first Max(1, budget) decoders in order, one token each. A mixed step
\* gives its decoders one row each and its prefill budget to the prefillers, which are sliced
\* exactly as in a prefill step, owing a span only for the decoders it leaves out.
Span(f, decode, prefill, i) ==
    CASE f.mode = "decode" ->
            IF i \notin decode THEN 0
            ELSE IF Max(1, f.budget) - Tokens(f, Ahead(f, decode, i)) <= 0 THEN 0 ELSE 1
      [] f.mode = "prefill" ->
            IF i \notin prefill THEN 0 ELSE PrefillSpan(f, f.budget, prefill, decode, i)
      [] f.mode = "mixed" ->
            LET served == MixedDecode(f, decode, prefill)
            IN  IF i \in served THEN 1
                ELSE IF i \notin prefill THEN 0
                ELSE PrefillSpan(f, MixedPrefillBudget(f, decode, prefill), prefill, decode \ served, i)
      [] OTHER -> 0

\* The contended prefill cap (0: none) shortens only a prefill step taken while a decoder waits,
\* and never below one token for every runnable lane; with the mixed switch on (a step that may
\* not mix this time) never below the owed prefillers' whole spans either. A mixed step's budget
\* is its decode rows plus its prefill budget.
EffectiveBudget(f, decode, prefill) ==
    CASE f.mode = "mixed" ->
            Cardinality(MixedDecode(f, decode, prefill)) + MixedPrefillBudget(f, decode, prefill)
      [] f.mode = "prefill" /\ decode # {} ->
            LET urgent == IF f.mixedSteps THEN UrgentTokens(f, Owed(f, prefill, decode)) ELSE 0
            IN  Min(f.stepBudget, Max(CapLimit(f), Max(Cardinality(decode) + Cardinality(prefill), urgent)))
      [] OTHER -> f.stepBudget

\* The bypass bound's one condition: the budget covers a token for every runnable lane. serve
\* keeps it (it refuses more lanes than its prefill chunk, and the cap has the floor above).
\* Alignment is no condition: the bound holds at every such budget, whole blocks or not.
Covered(f, decode, prefill) == f.budget >= Cardinality(decode \cup prefill)

ValidPlan(f) ==
    LET lanes == DOMAIN f.runnable
        decode == {i \in lanes : f.runnable[i] /\ f.pending[i] /\ f.pos[i] >= f.endPos[i]}
        prefill == {i \in lanes : f.runnable[i] /\ f.pos[i] < f.endPos[i]}
        contended == decode # {} /\ prefill # {}
    IN  /\ lanes # {}
        /\ DOMAIN f.pending = lanes
        /\ \A s \in {f.before, f.after, f.pos, f.endPos, f.starts, f.spans} : DOMAIN s = lanes
        /\ f.ceiling = 16 /\ f.align \in Nat
        /\ f.stepBudget \in Nat /\ f.prefillCap \in Nat
        /\ f.budget = EffectiveBudget(f, decode, prefill)
        /\ f.share \in 0..100
        /\ f.mixed \in BOOLEAN /\ f.mixedSteps \in BOOLEAN /\ (f.mixed => f.mixedSteps)
        /\ f.mode = IF Mixes(f, decode, prefill) THEN "mixed" ELSE Phase(f, decode, prefill)
        \* A contended homogeneous step leaves its class to be charged; otherwise the credit restarts
        \* at 0. A mixed step charges nothing: the decoders ride it, so it bypasses no one, and the
        \* cap bounds what its prefill adds to their step (specs/ServeMixedStep.tla).
        /\ f.cls = IF contended /\ f.mode # "mixed" THEN f.mode ELSE "none"
        /\ f.creditAfter = IF contended THEN f.credit ELSE 0
        /\ \A i \in lanes :
               \* The bypass bound: no lane is ever older than the ceiling after a covered step. A
               \* step with fewer tokens than runnable lanes may pass one more time over a lane it
               \* cannot fund; nothing is claimed after it, so it must be the last plan of its capture
               \* (the next frame's `before` is within the ceiling again).
               /\ f.before[i] \in 0..f.ceiling
               /\ f.after[i] \in 0..(IF Covered(f, decode, prefill) THEN f.ceiling ELSE f.ceiling + 1)
               /\ f.runnable[i] \in BOOLEAN /\ f.pending[i] \in BOOLEAN
               /\ f.pos[i] \in Nat /\ f.endPos[i] \in Nat
               /\ f.spans[i] = Span(f, decode, prefill, i)
               /\ f.starts[i] = IF f.spans[i] > 0 THEN f.pos[i] ELSE 0
               \* The counter is exact; a lane that sits out the step keeps its age, capped at
               \* the ceiling - 1.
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
    IN  /\ f.version = 5
        /\ f.seq \in Nat
        /\ f.seq = 0 => f.credit = 0
        /\ f.seq > 0 => k > 1 /\ Frames[k - 1].seq = f.seq - 1 /\ Chained(f, Frames[k - 1])
        /\ CASE f.kind = "plan"   -> ValidPlan(f)
             [] f.kind = "charge" -> ValidCharge(f)
             [] OTHER             -> FALSE

AgreesWithPlannerPolicy == IF Len(Frames) = 0 THEN FALSE ELSE ValidFrame(frame)
=============================================================================
