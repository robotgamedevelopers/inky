-------------------------- MODULE DeferredHostTrim --------------------------
EXTENDS Integers, FiniteSets

CONSTANTS Lanes, Budget, Bug
ASSUME /\ Cardinality(Lanes) = 2 /\ Budget = 3
       /\ Bug \in {"none", "skip_release_retry", "grow_while_over"}

Shared == <<0, 0>>
Key(l, i) == <<l, i>>
Starts == {Shared} \cup {Key(l, i) : l \in Lanes, i \in 1..2}

\* Both lanes follow a common prefix, then publish two distinct deeper starts.
\* Units represent the host bytes charged for a publication (two for the shared
\* checkpoint, one for each private checkpoint), independent of K/V slot bytes.
Bytes(s) == Cardinality(s) + (IF Shared \in s THEN 1 ELSE 0)
MaxGrowth == 2
VARIABLES stage, kept
vars == <<stage, kept>>
Active(st) == {l \in Lanes : st[l] \in 1..3}
Held(st) == (IF Active(st) = {} THEN {} ELSE {Shared}) \cup
            UNION {{Key(l, i) : i \in 1..(st[l] - 1)} : l \in Active(st)}

\* Exhaust the production trim loop in the same scheduler event. Ranking among
\* eligible victims is separately checked by CacheScheduler; all orders are
\* permitted here. A shared start remains held until its last lane releases.
RECURSIVE Trimmed(_, _)
Trimmed(s, protected) ==
    IF Bytes(s) <= Budget \/ s \ protected = {}
    THEN {s}
    ELSE UNION {Trimmed(s \ {v}, protected) : v \in s \ protected}

Init == /\ stage = [l \in Lanes |-> 0] /\ kept = {}
Advance(l) ==
    /\ stage[l] < 3
    /\ stage' = [stage EXCEPT ![l] = @ + 1]
    /\ LET k == IF stage[l] = 0 THEN Shared ELSE Key(l, stage[l])
       IN IF Bytes(kept) <= Budget \/ Bug = "grow_while_over"
          THEN kept' \in Trimmed(kept \cup {k}, Held(stage') \cup {k})
          ELSE kept' = kept

Release(l) ==
    /\ l \in Active(stage)
    /\ stage' = [stage EXCEPT ![l] = 4]
    /\ IF Bug = "skip_release_retry" THEN kept' = kept
       ELSE kept' \in Trimmed(kept, Held(stage'))

Next == \E l \in Lanes : Advance(l) \/ Release(l)
\* One finite cohort; active lanes eventually finish or cancel. No further
\* publications are needed to trigger repayment once a lane releases.
Spec == Init /\ [][Next]_vars /\ (\A l \in Lanes : WF_vars(Release(l)))
TypeOK == /\ stage \in [Lanes -> 0..4] /\ kept \subseteq Starts
DebtBound == Bytes(kept) <= Budget + MaxGrowth
Contended == /\ Active(stage) = Lanes /\ Bytes(kept) > Budget
             /\ \A l \in Lanes : Key(l, 1) \in kept
DebtDrains == (Bytes(kept) > Budget) ~> (Bytes(kept) <= Budget)
ContendedDebtDrains == Contended ~> (Bytes(kept) <= Budget)
ProtectHeld == [][\A k \in kept \cap Held(stage') : k \in kept']_vars
=============================================================================
