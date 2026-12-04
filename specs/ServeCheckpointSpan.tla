------------------------- MODULE ServeCheckpointSpan -------------------------
\* Prefill spans and start-point checkpoints (src/serve/checkpoint.rs, ServeBlockCache::finish_prefill_span_through,
\* Engine::keep_span_states). A lane prefills its prompt from a restore point to its end in spans the step planner
\* slices (budget shares, block alignment: specs/ServeStepTrace.tla binds the exact slicing). The block cache keeps a
\* start point, with the lane's conv state, at every checkpoint the prefill passes: the prompt's last block boundary
\* (PROMPT), the periodic stride (EVERY) and a block-aligned end.
\*
\* Split (Through = FALSE, the earlier rule): every span stops at the next checkpoint (effective_pf_target), so the
\* state at the checkpoint is the lane's state at the span's end. A prompt's last partial block is then a step of its
\* own even when the span before it had room for it: in the v3.0.0 W24 plateau 763 of 2,743 prefill steps were that
\* alone, while every decoder waited.
\* Through (Through = TRUE): a span runs to the prompt's end, bounded only by the step budget (step_pf_target). The
\* engine keeps the conv state at each checkpoint it crosses inside the step, and the span is finished as the spans the
\* checkpoints used to split it into (finish_parts). The starts, and their states, are the split's.
EXTENDS Integers, FiniteSets

CONSTANTS
    Lanes,      \* lane IDs
    Block,      \* tokens per cache block (64)
    Every,      \* periodic checkpoint stride, a multiple of Block (2048 / 4096)
    Ends,       \* prompt ends a lane may have
    Restores,   \* block-aligned restore points a lane may start from
    Budget,     \* step token budget shared by the step's spans
    Through,    \* TRUE: spans run through checkpoints (this change); FALSE: they stop at each
    Bug         \* "none" | "keep_end" (a crossed checkpoint keeps the span's end state)
                \*        | "first_only" (only the first crossed checkpoint is finished as a split)

ASSUME Block > 0 /\ Every > 0 /\ Every % Block = 0 /\ Budget >= Block
ASSUME Bug \in {"none", "keep_end", "first_only"}

VARIABLES
    pos,     \* next position to prefill
    endp,    \* prompt end
    rest,    \* restore point the prefill started from
    starts,  \* retained start points: [lane, at, st] with st the position whose conv state was kept
    spare,   \* budget share the lane's last span left unused (-1 before its first span)
    waste,   \* ghost: a step ran a lane's last partial block alone though its previous span had room for it
    crossed  \* ghost: checkpoints crossed inside one span, most in any step so far

vars == <<pos, endp, rest, starts, spare, waste, crossed>>

Min(a, b) == IF a < b THEN a ELSE b

PromptCkpt(e) == ((e - 1) \div Block) * Block

\* effective_pf_target: the next checkpoint a split span stops at.
Eff(p, e) ==
    IF p >= e THEN e
    ELSE LET pc == PromptCkpt(e)
         IN  IF p >= pc THEN e ELSE Min(((p \div Every) + 1) * Every, pc)

\* The positions Eff stops at on the way to e.
IsStop(x, e) == x < e /\ x > 0 /\ (x = PromptCkpt(e) \/ (x % Every = 0 /\ x < PromptCkpt(e)))

\* step_pf_target
Target(p, e) == IF Through THEN e ELSE Eff(p, e)

\* The planner's aligned_span (specs/ServeStepTrace.tla, AlignedSpan) with alignment Block.
AlignedSpan(n, e, m) ==
    LET rem == e - n
    IN  IF rem <= 0 \/ m = 0 THEN 0
        ELSE IF n % Block # 0
             THEN LET dist == Block - (n % Block)
                  IN  IF rem <= dist THEN (IF rem <= m THEN rem ELSE 0)
                      ELSE (IF dist <= m THEN dist ELSE 0)
        ELSE IF rem <= m THEN rem
        ELSE LET t == (Min(m, rem) \div Block) * Block
             IN  IF t >= Block THEN t ELSE 0

\* span_checkpoints: the checkpoints strictly inside [p, p + t).
Crossed(p, t, e) == {x \in (p + 1)..(p + t - 1) : IsStop(x, e)}

\* finish_parts: the ends of the parts the span is finished as, and whose state each keeps.
PartEnds(p, t, e) ==
    LET cs == Crossed(p, t, e)
        kept == IF Bug = "first_only" /\ cs # {}
                THEN {CHOOSE x \in cs : \A y \in cs : x <= y}
                ELSE cs
    IN  kept \cup {p + t}
StateAt(p, t, x) == IF x = p + t \/ Bug = "keep_end" THEN p + t ELSE x

\* start_reasons: a start is kept where a part ends on a block boundary at PROMPT, EVERY, or the prompt's end.
Reason(x, e) == x > 0 /\ x % Block = 0 /\ (x = PromptCkpt(e) \/ x = e \/ x % Every = 0)

RECURSIVE Sum(_, _)
Sum(f, S) == IF S = {} THEN 0 ELSE LET l == CHOOSE x \in S : TRUE IN f[l] + Sum(f, S \ {l})

Runnable == {l \in Lanes : pos[l] < endp[l]}

Init ==
    /\ endp \in [Lanes -> Ends]
    /\ rest \in [Lanes -> Restores]
    /\ \A l \in Lanes : rest[l] < endp[l]
    /\ pos = rest
    /\ starts = {}
    /\ spare = [l \in Lanes |-> -1]
    /\ waste = FALSE
    /\ crossed = 0

\* One step: some runnable lanes, each with a share of the budget and a span the planner's rule gives it.
Step ==
    \E S \in (SUBSET Runnable) \ {{}} :
    \E m \in [S -> 1..Budget] :
        LET t == [l \in S |-> AlignedSpan(pos[l], Target(pos[l], endp[l]), m[l])]
        IN  /\ Sum(m, S) <= Budget
            /\ \A l \in S : t[l] > 0
            /\ starts' = starts \cup UNION {
                   {[lane |-> l, at |-> x, st |-> StateAt(pos[l], t[l], x)] :
                       x \in {y \in PartEnds(pos[l], t[l], endp[l]) : Reason(y, endp[l])}} : l \in S}
            /\ waste' = (waste \/ \E l \in S :
                   /\ pos[l] = PromptCkpt(endp[l]) /\ endp[l] % Block # 0
                   /\ pos[l] + t[l] = endp[l]
                   /\ spare[l] >= t[l])
            /\ crossed' = LET c == {Cardinality(Crossed(pos[l], t[l], endp[l])) : l \in S}
                          IN  IF \E k \in c : k > crossed THEN CHOOSE k \in c : \A j \in c : j <= k ELSE crossed
            /\ pos' = [l \in Lanes |-> IF l \in S THEN pos[l] + t[l] ELSE pos[l]]
            /\ spare' = [l \in Lanes |-> IF l \in S THEN m[l] - t[l] ELSE spare[l]]
            /\ UNCHANGED <<endp, rest>>

Next == Step \/ (Runnable = {} /\ UNCHANGED vars)

Spec == Init /\ [][Next]_vars /\ WF_vars(Step)

TypeOK ==
    /\ pos \in [Lanes -> Nat]
    /\ \A l \in Lanes : rest[l] <= pos[l] /\ pos[l] <= endp[l]
    /\ spare \in [Lanes -> -1..Budget]
    /\ waste \in BOOLEAN
    /\ crossed \in Nat

\* Each start keeps the conv state of its own position, not of the end of the span that passed it.
StartStateIsItsPosition == \A s \in starts : s.st = s.at

\* The starts are exactly the split rule's: one at every checkpoint (or block-aligned end) the prefill has passed.
StartsAreTheSplitOnes ==
    \A l \in Lanes :
        {s.at : s \in {r \in starts : r.lane = l}} = {x \in (rest[l] + 1)..pos[l] : Reason(x, endp[l])}

\* The split rule never crosses a checkpoint inside a span.
SplitNeverCrosses == ~Through => crossed = 0

\* No step runs a prompt's last partial block alone when the span before it had room for it.
TailRides == ~waste

\* Every prompt is prefilled.
AllPrefilled == <>(\A l \in Lanes : pos[l] = endp[l])
==============================================================================
