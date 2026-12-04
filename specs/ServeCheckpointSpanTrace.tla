---------------------- MODULE ServeCheckpointSpanTrace ----------------------
\* One frame per runnable lane per step of the production checkpoint rules (src/serve/checkpoint.rs, trace::walk) over
\* real ServeStepPlanner decisions: the lane's position, prompt end and approximate path, its planner input
\* (step_pf_target), the span planned for it, the checkpoints the span runs through (span_checkpoints) and the starts
\* its parts keep (finish_parts, start_reasons), each with the position whose conv state it holds. Each frame is
\* checked against the rule of specs/ServeCheckpointSpan.tla with serve's constants (64-token blocks, EVERY every
\* 2048 tokens up to 16,384 and every 4096 after).
EXTENDS Integers, Sequences, FiniteSets, ServeCheckpointSpanTraceData

VARIABLE frame
Init == frame = 1
Next == IF frame < Len(Frames) THEN frame' = frame + 1 ELSE UNCHANGED frame
Spec == Init /\ [][Next]_frame

Block == 64
EarlyEvery == 2048
LateEvery == 4096
EarlyLimit == 16384

Min(a, b) == IF a < b THEN a ELSE b

PromptCkpt(e) == ((e - 1) \div Block) * Block
IsEvery(x) == x > 0 /\ x % Block = 0 /\ IF x <= EarlyLimit THEN x % EarlyEvery = 0 ELSE x % LateEvery = 0

\* effective_pf_target
Eff(p, e) ==
    IF p >= e \/ e = 0 THEN e
    ELSE LET pc == PromptCkpt(e)
             stride == IF p < EarlyLimit THEN EarlyEvery ELSE LateEvery
         IN  IF p >= pc THEN e ELSE Min(((p \div stride) + 1) * stride, pc)

\* step_pf_target
Target(p, e, through) == IF through THEN e ELSE Eff(p, e)

\* A position a split prefill from p stops at on the way to e: the next one Eff gives from any earlier stop. Those are
\* the stride boundaries below the prompt checkpoint, and the prompt checkpoint (a block multiple below e).
IsStop(x, e) == x > 0 /\ x < e /\ x % Block = 0 /\ (x = PromptCkpt(e) \/ (x < PromptCkpt(e) /\ Eff(x - 1, e) = x))

\* The block boundaries strictly inside [p, p + t) that are stops.
Crossed(p, t, e) ==
    {k * Block : k \in ((p \div Block) + 1)..((p + t - 1) \div Block)} \cap {x \in 1..e : IsStop(x, e)}

\* start_reasons
Reason(x, e, approx) ==
    x > 0 /\ x % Block = 0 /\ ((x = PromptCkpt(e) /\ PromptCkpt(e) > 0) \/ x = e \/ (~approx /\ IsEvery(x)))

SeqSet(s) == {s[i] : i \in DOMAIN s}

F == Frames[frame]

\* The planner input is the step's target: the prompt end with spans running through checkpoints, the next checkpoint
\* without.
TargetAgrees == F.target = Target(F.pos, F.end, F.through)

\* The span stays inside its target.
SpanInsideTarget == F.span >= 0 /\ F.pos + F.span <= F.target

\* The checkpoints the span runs through: every stop strictly inside it, in order, each once. None without `through`.
CheckpointsAgree ==
    /\ SeqSet(F.ckpts) = IF F.span = 0 THEN {} ELSE Crossed(F.pos, F.span, F.end)
    /\ Len(F.ckpts) = Cardinality(SeqSet(F.ckpts))
    /\ \A i \in 1..(Len(F.ckpts) - 1) : F.ckpts[i] < F.ckpts[i + 1]
    /\ ~F.through => Len(F.ckpts) = 0

\* The starts its parts keep: one at each part end with a reason, holding the conv state of that very position.
StartsAgree ==
    LET ends == IF F.span = 0 THEN {} ELSE SeqSet(F.ckpts) \cup {F.pos + F.span}
    IN  /\ {s[1] : s \in SeqSet(F.starts)} = {x \in ends : Reason(x, F.end, F.approx)}
        /\ \A s \in SeqSet(F.starts) : s[2] = s[1]
        /\ Len(F.starts) = Cardinality(SeqSet(F.starts))

AgreesWithCheckpointRule == TargetAgrees /\ SpanInsideTarget /\ CheckpointsAgree /\ StartsAgree
==============================================================================
