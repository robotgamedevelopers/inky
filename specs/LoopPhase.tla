----------------------------- MODULE LoopPhase -----------------------------
\* The lane phase scheduler of docs/LOOP-PHASE.md (a design, not shipped code).
\*
\* Inkling 2 Mini runs one token through N_SLOT = 48 layer executions: the
\* prelude (physical layers 0..5), the loop body (physical layers 6..17) N_PASS
\* = 3 times, then the coda (18..23); src/engine.rs encode_spans_x, slot_of.
\* Each execution has its own K/V and ShortConv slot. Today one decode step
\* runs every lane through all 48 executions. The phased scheduler runs each
\* lane through one STAGE per step (a stage is a contiguous run of executions,
\* here abstracted to one slot), so lanes at different stages share a step and,
\* where their stages map to the same physical layer, a weight read.
\*
\* The model abstracts the 48 slots to S = NPass + 2 stages: 1 = prelude,
\* 2..NPass+1 = loop passes (one physical layer group, "loop"), S = coda, whose
\* end samples the token. A lane carries its own stage; groups are only a way
\* to pick stages and are not modelled as state the lane must match.
\*
\* Per-row inputs identical to running alone: when lane l runs stage s of its
\* token k, a solo run would read (a) slot s's K/V holding exactly positions
\* 0..k-1 of lane l (kv[l][s] = k), (b) the activations written by stage s-1 of
\* the same token, or the previous token's sample for s = 1 (last[l]), and
\* (c) slot s itself, not another row's slot (the engine's pass_idx and cs_slot
\* are per-dispatch uniforms today, so a phased dispatch must make them per row).
\*
\* Reversed witnesses (each fails the named property):
\*   Bug = "joinmid":     a joining lane takes an active lane's stage so it is
\*                        "in phase" with that group: skips stages  -> PassOrder
\*   Bug = "resume":      a lane paused mid-token resumes at the stage of the
\*                        group it is put in: runs a stage twice or skips one
\*                                                                  -> PassOrder
\*   Bug = "uniformslot": every row of a step reads the slot of the step's
\*                        lowest lane (today's uniform pass_idx)    -> InputsSolo
\*   Bug = "starve":      the planner only fires a step when some lane is
\*                        at stage 1 (steps driven by admission), so
\*                        lanes all mid-token wait forever         -> NoStarve
EXTENDS Naturals, Sequences, FiniteSets

CONSTANTS Lanes, NPass, Tokens, MaxRows, Bug
ASSUME /\ Lanes \subseteq 1..4 /\ Lanes # {}
       /\ NPass \in 1..3 /\ Tokens \in 1..3 /\ MaxRows \in 1..4
       /\ Bug \in {"none", "joinmid", "resume", "uniformslot", "starve"}

S == NPass + 2
Stages == 1..S
\* the physical layer group a stage reads its weights from
Phys(s) == IF s = 1 THEN "prelude" ELSE IF s = S THEN "coda" ELSE "loop"
\* what a solo run has produced just before stage s of token k: <<token, stage>>
Pred(k, s) == IF s = 1 THEN <<k, 0>> ELSE <<k, s - 1>>

VARIABLES
    st,     \* "idle" | "active" | "paused"
    stage,  \* the stage this lane runs next
    tok,    \* tokens this session has completed
    hist,   \* stages run for the current token, in order
    kv,     \* kv[l][s]: positions written into slot s for lane l
    last,   \* <<token, stage>> of the newest activations of lane l
    bad,    \* some row ran with inputs a solo run would not have read
    ran     \* lanes in the last step (for the reader)
vars == <<st, stage, tok, hist, kv, last, bad, ran>>

Active == {l \in Lanes : st[l] = "active"}
Live == {l \in Lanes : st[l] # "idle"}

TypeOK ==
    /\ st \in [Lanes -> {"idle", "active", "paused"}]
    /\ stage \in [Lanes -> Stages]
    /\ tok \in [Lanes -> 0..Tokens]
    /\ hist \in [Lanes -> Seq(Stages)]
    /\ kv \in [Lanes -> [Stages -> Nat]]
    /\ last \in [Lanes -> Nat \X (0..S)]
    /\ bad \in BOOLEAN
    /\ ran \subseteq Lanes

Fresh(l) ==
    /\ tok' = [tok EXCEPT ![l] = 0]
    /\ hist' = [hist EXCEPT ![l] = <<>>]
    /\ kv' = [kv EXCEPT ![l] = [s \in Stages |-> 0]]
    /\ last' = [last EXCEPT ![l] = <<0, 0>>]

Init ==
    /\ st = [l \in Lanes |-> "idle"]
    /\ stage = [l \in Lanes |-> 1]
    /\ tok = [l \in Lanes |-> 0]
    /\ hist = [l \in Lanes |-> <<>>]
    /\ kv = [l \in Lanes |-> [s \in Stages |-> 0]]
    /\ last = [l \in Lanes |-> <<0, 0>>]
    /\ bad = FALSE
    /\ ran = {}

\* A new session (its prompt prefilled elsewhere) joins between steps. Its first
\* stage is 1, whatever stage the other lanes are at.
Join(l) ==
    /\ st[l] = "idle"
    /\ Cardinality(Live) < MaxRows
    /\ st' = [st EXCEPT ![l] = "active"]
    /\ IF Bug = "joinmid" /\ Active # {}
       THEN \E m \in Active : stage' = [stage EXCEPT ![l] = stage[m]]
       ELSE stage' = [stage EXCEPT ![l] = 1]
    /\ Fresh(l)
    /\ UNCHANGED <<bad, ran>>

\* Cancel or finish: any time; the lane's state is dropped.
Leave(l) ==
    /\ st[l] # "idle"
    /\ st' = [st EXCEPT ![l] = "idle"]
    /\ UNCHANGED <<stage, tok, hist, kv, last, bad, ran>>

\* Preemption (e.g. a prefill takes the lane's slot) keeps the lane's state.
Pause(l) ==
    /\ st[l] = "active"
    /\ st' = [st EXCEPT ![l] = "paused"]
    /\ UNCHANGED <<stage, tok, hist, kv, last, bad, ran>>

\* The correct resume continues at the lane's own stage.
Resume(l) ==
    /\ st[l] = "paused"
    /\ st' = [st EXCEPT ![l] = "active"]
    /\ IF Bug = "resume" /\ Active # {}
       THEN \E m \in Active : stage' = [stage EXCEPT ![l] = stage[m]]
       ELSE UNCHANGED stage
    /\ UNCHANGED <<tok, hist, kv, last, bad, ran>>

Lowest(R) == CHOOSE l \in R : \A m \in R : l <= m

\* One phased step: every lane of R runs its own stage, in one set of dispatches.
RunStep(R) ==
    LET ok(l) == /\ kv[l][stage[l]] = tok[l]
                 /\ last[l] = Pred(tok[l], stage[l])
                 /\ (Bug = "uniformslot" => stage[Lowest(R)] = stage[l])
        ends(l) == stage[l] = S
    IN
    /\ bad' = (bad \/ \E l \in R : ~ok(l))
    /\ kv' = [l \in Lanes |-> IF l \in R
                               THEN [kv[l] EXCEPT ![stage[l]] = @ + 1]
                               ELSE kv[l]]
    /\ last' = [l \in Lanes |-> IF l \in R
                                 THEN (IF ends(l) THEN <<tok[l] + 1, 0>> ELSE <<tok[l], stage[l]>>)
                                 ELSE last[l]]
    /\ hist' = [l \in Lanes |-> IF l \in R
                                 THEN (IF ends(l) THEN <<>> ELSE Append(hist[l], stage[l]))
                                 ELSE hist[l]]
    /\ tok' = [l \in Lanes |-> IF l \in R /\ ends(l) THEN tok[l] + 1 ELSE tok[l]]
    /\ stage' = [l \in Lanes |-> IF l \in R THEN (IF ends(l) THEN 1 ELSE stage[l] + 1) ELSE stage[l]]
    \* a lane that has produced its last token leaves
    /\ st' = [l \in Lanes |-> IF l \in R /\ ends(l) /\ tok[l] + 1 = Tokens THEN "idle" ELSE st[l]]
    /\ ran' = R

Step ==
    /\ Active # {}
    \* "starve": the planner only fires a step when some lane starts a token
    /\ (Bug = "starve" => \E l \in Active : stage[l] = 1)
    /\ RunStep(Active)

Next ==
    \/ Step
    \/ \E l \in Lanes : Join(l) \/ Leave(l) \/ Pause(l) \/ Resume(l)

Spec == Init /\ [][Next]_vars /\ WF_vars(Step)

\* Every lane's stages run in order 1..S, none skipped or doubled.
PassOrder ==
    \A l \in Live :
        /\ hist[l] = [i \in 1..Len(hist[l]) |-> i]
        /\ stage[l] = Len(hist[l]) + 1

\* Every row read exactly what it would have read running alone.
InputsSolo == ~bad

\* K/V of every slot advances by one position per token: slots of stages
\* already run this token hold tok + 1 positions, the rest tok.
KvInStep ==
    \A l \in Live : \A s \in Stages :
        kv[l][s] = tok[l] + (IF s < stage[l] THEN 1 ELSE 0)

\* No starvation: an active lane does not stay at one stage forever.
NoStarve ==
    \A l \in Lanes : \A s \in Stages :
        (st[l] = "active" /\ stage[l] = s) ~> (st[l] # "active" \/ stage[l] # s)
=============================================================================
