--------------------------- MODULE ServeStepBypass ---------------------------
\* The bypass bound of the serving step planner, `ServeStepPlanner::plan_and_begin_step` in
\* src/scheduler.rs, with its counter arithmetic as written: every step is all decode or all
\* prefill, and no runnable lane may be passed over more than W consecutive steps.
\*
\* `wait` is the planner's own counter (`wait_ticks`). `ghost` is independent of it: it counts
\* one missed service for every runnable lane a step does not serve, and restarts when the lane
\* is served or not runnable (the regression test in src/scheduler/tests.rs counts the same way).
\* It saturates at W + 1, which is enough to show a violation. BypassBound checks it after every
\* scheduling decision.
\*
\* Lanes are 1..N (ties go to the lower lane, as in the code). The environment between steps
\* admits, finishes and cancels lanes, moves a served prefiller to decoding, and makes any lane
\* runnable or not when Backpressure (client backpressure, pool and cache deferrals; otherwise every
\* lane with work is runnable). The share credit is arbitrary:
\* `owed` may be TRUE or FALSE at every contended decision, so the bound holds for any step times.
\* Budget is the step's token budget (serve's prefill chunk) and every served lane takes at
\* least one token: a decode step serves the Budget longest-waiting decoders, and a prefill step
\* the k longest-waiting prefillers for some k <= Budget that covers the reserved ones (as far as
\* Budget allows). The bound is a theorem only for Budget >= N, which serve enforces (it refuses
\* more lanes than the chunk); `BypassSmallBudget` is the witness that it fails below that.
\*
\* Block alignment does not change the rule. serve slices prefill into whole spans (one 64-token
\* block, or less to reach a boundary or the prompt's end), and a step of B tokens holds at most
\* B \div 64 of them. The reserved (owed) prefillers are served all the same: whole spans go out
\* only while a token stays for every owed lane behind, and an owed lane left without one takes a
\* part-block span of at least a token. So an aligned prefill step is still some `Prefix(pf, k)`
\* with k covering the reserved lanes, and the bound needs no block-sized budget, only Budget >= N.
\*
\* Bug selects a reversed witness; each is one change against the code:
\*   "old_rule"     15d7e83: counter saturates at W, reservation at W only, stale ages kept
\*   "no_reserve"   the exact counter without the W - 1 reservation (widening alone)
\*   "stale_age"    no cap at W - 1 on lanes that sit out a step
\*   "never_preempt" no prefill ceiling: prefill only when the share is owed (starves prefill)
\*   "share_over_ceiling" the share ignores a decoder at W (starves decode)
\*   "aligned_wait" c2a26ce: whole spans only, and an owed lane without one waits. The step funds
\*                  one whole span (a budget of one block and a part, 104 tokens), so of two
\*                  prefillers that reach W together the second is passed over a W + 1st time
EXTENDS Integers, FiniteSets

CONSTANTS N, W, Budget, Share, Backpressure, Bug
ASSUME /\ N \in Nat /\ N >= 1
       /\ W \in Nat /\ W >= 1
       /\ Budget \in Nat /\ Budget >= 1
       /\ Share \in BOOLEAN /\ Backpressure \in BOOLEAN
       /\ Bug \in {"none", "old_rule", "no_reserve", "stale_age", "never_preempt", "share_over_ceiling",
                  "aligned_wait"}

Lanes == 1..N
Min(a, b) == IF a < b THEN a ELSE b
Max(a, b) == IF a > b THEN a ELSE b

VARIABLES cls, run, wait, ghost, served, phase
vars == <<cls, run, wait, ghost, served, phase>>

Init ==
    /\ cls    = [l \in Lanes |-> "idle"]
    /\ run    = [l \in Lanes |-> FALSE]
    /\ wait   = [l \in Lanes |-> 0]
    /\ ghost  = [l \in Lanes |-> 0]
    /\ served = [l \in Lanes |-> FALSE]
    /\ phase  = "env"

\* Between steps. A lane leaving for idle is finished or cancelled (`on_finish`, `request_cancel`:
\* wait 0); an idle lane may be admitted (`finish_restore`: wait 0). Only a served prefiller can
\* finish its prompt and start decoding.
NextCls(l) ==
    CASE cls[l] = "idle"    -> {"idle", "prefill", "decode"}
      [] cls[l] = "prefill" -> IF served[l] THEN {"prefill", "decode", "idle"} ELSE {"prefill", "idle"}
      [] cls[l] = "decode"  -> {"decode", "idle"}

Env ==
    /\ phase = "env"
    /\ \E c \in [Lanes -> {"idle", "prefill", "decode"}], r \in [Lanes -> BOOLEAN] :
          /\ \A l \in Lanes : c[l] \in NextCls(l)
          /\ \A l \in Lanes : c[l] = "idle" => ~r[l]
          /\ ~Backpressure => \A l \in Lanes : r[l] = (c[l] # "idle")
          /\ cls'   = c
          /\ run'   = r
          /\ wait'  = [l \in Lanes |-> IF c[l] # cls[l] /\ (c[l] = "idle" \/ cls[l] = "idle") THEN 0 ELSE wait[l]]
          /\ ghost' = [l \in Lanes |-> IF c[l] = "idle" \/ ~r[l] THEN 0 ELSE ghost[l]]
    /\ served' = [l \in Lanes |-> FALSE]
    /\ phase'  = "plan"

\* Sort order of both step kinds: the longer wait first, then the lower lane.
Before(m, l) == wait[m] > wait[l] \/ (wait[m] = wait[l] /\ m < l)
Prefix(S, k) == {l \in S : Cardinality({m \in S : Before(m, l)}) < k}
MaxWait(S)   == CHOOSE w \in {wait[l] : l \in S} : \A u \in {wait[l] : l \in S} : w >= u

\* `wait_ticks[i] + 1` for a bypassed lane: the old counter saturated at W.
Bumped(w) == IF Bug = "old_rule" THEN Min(w + 1, W) ELSE w + 1
\* A lane that sits out a step (not runnable) is not bypassed; its age is capped at W - 1.
Rested(w) == IF Bug \in {"old_rule", "stale_age"} THEN w ELSE Min(w, W - 1)

Plan ==
    /\ phase = "plan"
    /\ LET dec  == {l \in Lanes : cls[l] = "decode" /\ run[l]}
           pf   == {l \in Lanes : cls[l] = "prefill" /\ run[l]}
           cand == dec \cup pf
       IN  \E owed \in (IF Share THEN BOOLEAN ELSE {FALSE}) :
           \E chosen \in SUBSET cand :
             /\ IF cand = {} THEN chosen = {}
                ELSE LET dw == IF dec = {} THEN -1 ELSE MaxWait(dec)
                         pw == IF pf = {} THEN -1 ELSE MaxWait(pf)
                         prefillCeiling == Bug # "never_preempt" /\ pw >= W /\ dw < pw
                         shareTurn == owed /\ (Bug = "share_over_ceiling" \/ dw < W)
                         decode == IF pf = {} THEN TRUE
                                   ELSE IF dec = {} THEN FALSE
                                   ELSE ~(prefillCeiling \/ shareTurn)
                         \* Reserve a token for every prefiller at W, and at W - 1 when a decoder is
                         \* at W - 1: after this prefill step that decoder is at W and must run next.
                         reserveAt == IF Bug \notin {"old_rule", "no_reserve"} /\ dw + 1 >= W THEN W - 1 ELSE W
                         reserved == {l \in pf : wait[l] >= reserveAt}
                     IN  IF decode THEN chosen = Prefix(dec, Budget)
                         ELSE IF Bug = "aligned_wait" THEN chosen = Prefix(pf, 1)
                         ELSE \E k \in Max(1, Min(Cardinality(reserved), Budget))..Min(Cardinality(pf), Budget) :
                                  chosen = Prefix(pf, k)
             /\ wait'   = [l \in Lanes |-> IF l \in chosen THEN 0
                                           ELSE IF l \in cand THEN Bumped(wait[l])
                                           ELSE Rested(wait[l])]
             /\ ghost'  = [l \in Lanes |-> IF l \in chosen THEN 0
                                           ELSE IF l \in cand THEN Min(ghost[l] + 1, W + 1)
                                           ELSE 0]
             /\ served' = [l \in Lanes |-> l \in chosen]
    /\ phase' = "env"
    /\ UNCHANGED <<cls, run>>

Next == Env \/ Plan
Spec == Init /\ [][Next]_vars

TypeOK ==
    /\ cls \in [Lanes -> {"idle", "prefill", "decode"}]
    /\ run \in [Lanes -> BOOLEAN]
    /\ wait \in [Lanes -> Nat]
    /\ ghost \in [Lanes -> 0..(W + 1)]
    /\ served \in [Lanes -> BOOLEAN]
    /\ phase \in {"env", "plan"}

\* No runnable lane is passed over more than W consecutive steps, of either class.
BypassBound == \A l \in Lanes : ghost[l] <= W
\* The planner's counter never under-counts, and with the fix it never passes W.
CounterCovers == \A l \in Lanes : wait[l] >= ghost[l]
CounterBound == \A l \in Lanes : wait[l] <= W
=============================================================================
