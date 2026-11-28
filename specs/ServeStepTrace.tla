--------------------------- MODULE ServeStepTrace ---------------------------
\* One frame per invocation of the step planner used by serve. The workload
\* supplies runnable and pending flags and both positions. The plan and wait counters on return
\* are observations checked against the policy below.
\*
\* A step is decode, prefill or mixed. The phase rule picks decode or prefill as before. With
\* `mix > 0` a step of either phase also carries the other kind: a decode-phase step fills what
\* the step budget leaves after its decode rows with up to `mix` prefill tokens, and a prefill-phase
\* step carries ready decoders, one token each, while keeping one token for every ceiling
\* prefiller. Decode rows are charged against the step budget like prefill tokens.
EXTENDS Naturals, Sequences, FiniteSets, ServeStepTraceData

VARIABLE frame
Init == frame = 1
Next == IF frame < Len(Frames) THEN frame' = frame + 1 ELSE UNCHANGED frame
Spec == Init /\ [][Next]_frame

Min(a, b) == IF a < b THEN a ELSE b
Max(a, b) == IF a > b THEN a ELSE b

\* Deterministic priority inside a kind: an older wait wins, then lane ID.
Before(f, i, j) ==
    \/ f.before[i] > f.before[j]
    \/ /\ f.before[i] = f.before[j]
       /\ i < j

RECURSIVE Tokens(_, _)
Tokens(f, lanes) ==
    IF lanes = {} THEN 0 ELSE
        LET i == CHOOSE lane \in lanes : TRUE
        IN f.spans[i] + Tokens(f, lanes \ {i})

Phase(f, decode, prefill) ==
    IF decode = {} THEN IF prefill = {} THEN "idle" ELSE "prefill"
    ELSE IF /\ \E i \in prefill : f.before[i] = f.ceiling
            /\ \A i \in decode : f.before[i] < f.ceiling
         THEN "prefill" ELSE "decode"

\* The first `cap` decoders in priority order get one token each.
DecSpan(f, decode, cap, i) ==
    IF Cardinality({j \in decode : Before(f, j, i)}) < cap THEN 1 ELSE 0

\* Each earlier prefiller has a uniquely determined allocation. Use its observed
\* span to compute what is left of `room`; its own equation is checked as well.
PfSpan(f, prefill, room, i) ==
    LET earlier == {j \in prefill : Before(f, j, i)}
        left == room - Tokens(f, earlier)
        owed == {j \in prefill : Before(f, i, j) /\ f.before[j] = f.ceiling}
        remaining == f.endPos[i] - f.pos[i]
        grant == Min(remaining, Max(1, left - Cardinality(owed)))
    IN  IF left <= 0 THEN 0
        ELSE IF /\ f.align > 0 /\ grant > f.align /\ grant < remaining
             THEN grant - ((f.pos[i] + grant) % f.align)
             ELSE grant

ValidFrame(f) ==
    LET lanes == DOMAIN f.runnable
        decode == {i \in lanes : f.runnable[i] /\ f.pending[i] /\ f.pos[i] >= f.endPos[i]}
        prefill == {i \in lanes : f.runnable[i] /\ f.pos[i] < f.endPos[i]}
        budget == Max(1, f.budget)
        phase == Phase(f, decode, prefill)
        mixing == f.mix > 0
        ceilingCount == Cardinality({i \in prefill : f.before[i] = f.ceiling})
        decCap == CASE phase = "decode" -> budget
                    [] phase = "prefill" /\ mixing -> Max(0, budget - Max(1, ceilingCount))
                    [] OTHER -> 0
        nDec == Min(Cardinality(decode), decCap)
        room == CASE phase = "decode" /\ mixing -> Min(f.mix, budget - nDec)
                  [] phase = "prefill" -> budget - nDec
                  [] OTHER -> 0
        prefillServed == \E i \in prefill : f.spans[i] > 0
        mode == IF phase = "idle" THEN "idle"
                ELSE IF nDec > 0 THEN IF prefillServed THEN "mixed" ELSE "decode"
                ELSE "prefill"
    IN  /\ f.version = 3 /\ lanes # {}
        /\ DOMAIN f.pending = lanes
        /\ \A s \in {f.before, f.after, f.pos, f.endPos, f.starts, f.spans} : DOMAIN s = lanes
        /\ f.ceiling = 16 /\ f.budget \in Nat /\ f.align \in Nat /\ f.mix \in Nat
        /\ f.mode = mode
        /\ \A i \in lanes :
               /\ f.before[i] \in 0..f.ceiling
               /\ f.runnable[i] \in BOOLEAN /\ f.pending[i] \in BOOLEAN
               /\ f.pos[i] \in Nat /\ f.endPos[i] \in Nat
               /\ f.spans[i] = CASE i \in decode -> DecSpan(f, decode, decCap, i)
                                 [] i \in prefill -> PfSpan(f, prefill, room, i)
                                 [] OTHER -> 0
               /\ f.starts[i] = IF f.spans[i] > 0 THEN f.pos[i] ELSE 0
               /\ f.after[i] = IF f.spans[i] > 0 THEN 0
                               ELSE IF i \in decode \cup prefill
                                    THEN Min(f.ceiling, f.before[i] + 1)
                                    ELSE f.before[i]

AgreesWithPlannerPolicy == IF Len(Frames) = 0 THEN FALSE ELSE ValidFrame(Frames[frame])
=============================================================================
