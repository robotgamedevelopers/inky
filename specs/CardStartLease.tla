---------------------------- MODULE CardStartLease ----------------------------
\* TLA+ model of the soft card-turn start lease (`INK_CARD_LEASE_SECS`, src/serve/block_cache.rs:
\* `leased_starts`, `select_eviction_victims`, `enforce_retained_host_budget`,
\* `enforce_approx_scope_cap`, `evict_one_lru_start_inner`).
\*
\* Each card (`owner # 0`) advances a monotonic `owner_turn` across turns:
\* - Starts saved in the same turn (`PROMPT` and `turn_end`) share `save_owner_turn`, so both
\*   remain Tier-1 leased across the card's tool-execution gap (`clock < used_at + LeaseTicks`).
\* - Binding an existing start refreshes its lease only if it belongs to the same owner or has no
\*   active lease from another owner; once that owner saves any start in the new turn,
\*   `latestTurn[owner]` advances to `save_owner_turn`, immediately dropping all prior-turn starts
\*   back to Tier-0 unleased (`PriorTurnImmediatelyUnleased`).
\* - Eviction orders candidates by `(IsLeased(s), s.tick)` (Tier-0 unleased before Tier-1 leased,
\*   oldest LRU tick first within each tier), protecting leased starts whenever any unleased start
\*   suffices (`LeasedProtectedWhenUnleasedSuffices`).
\* - `reclaimable_slots` counts both Tier-0 and Tier-1 unpinned starts: when pool capacity is full
\*   and every resident start is actively leased, slot allocation evicts the oldest-tick Tier-1
\*   leased start rather than raising `PoolExhausted` (`NoFalseExhaustion`).
\*
\* Reversed witnesses (`Bug`):
\* - `"hard_pin"` (`CardStartLeaseHardPin.cfg`) -> excludes leased starts from reclaimable slots,
\*   violating `NoFalseExhaustion`.
\* - `"ignore_lease"` (`CardStartLeaseIgnoreLease.cfg`) -> orders victims by `tick` alone without
\*   the lease tier, violating `LeasedProtectedWhenUnleasedSuffices`.
\* - `"keep_old_turns"` (`CardStartLeaseKeepOldTurns.cfg`) -> keeps prior-turn starts leased until
\*   clock expiry even after the owner advances to a newer turn, violating
\*   `PriorTurnImmediatelyUnleased`.

EXTENDS Integers, FiniteSets

CONSTANTS Owners, PoolCap, LeaseTicks, MaxSteps, MaxClock, Bug

ASSUME /\ Owners \subseteq Nat /\ 0 \in Owners /\ Owners \ {0} # {}
       /\ PoolCap \in Nat \ {0}
       /\ LeaseTicks \in Nat \ {0}
       /\ MaxSteps \in Nat \ {0}
       /\ MaxClock \in Nat \ {0}
       /\ Bug \in {"none", "hard_pin", "ignore_lease", "keep_old_turns"}

Phases == {"anon", "prompt", "turn_end", "bound"}

StartRecords ==
    [id: 1..MaxSteps,
     owner: Owners,
     turn: 0..(2 * MaxSteps),
     used_at: 0..MaxClock,
     tick: 1..MaxSteps,
     phase: Phases]

VARIABLES
    starts,
    clock,
    nextTick,
    nextTurn,
    latestTurn,
    openTurn,
    brokeTierOrder,
    falseExhausted

vars == <<starts, clock, nextTick, nextTurn, latestTurn, openTurn, brokeTierOrder, falseExhausted>>

TypeOK ==
    /\ starts \subseteq StartRecords
    /\ Cardinality(starts) <= PoolCap
    /\ clock \in 0..MaxClock
    /\ nextTick \in 1..(MaxSteps + 1)
    /\ nextTurn \in 1..(2 * MaxSteps + 1)
    /\ latestTurn \in [Owners -> 0..(2 * MaxSteps)]
    /\ openTurn \in [Owners -> 0..(2 * MaxSteps)]
    /\ brokeTierOrder \in BOOLEAN
    /\ falseExhausted \in BOOLEAN

Init ==
    /\ starts = {}
    /\ clock = 0
    /\ nextTick = 1
    /\ nextTurn = 1
    /\ latestTurn = [o \in Owners |-> 0]
    /\ openTurn = [o \in Owners |-> 0]
    /\ brokeTierOrder = FALSE
    /\ falseExhausted = FALSE

IsLeasedAt(st, lt, now) ==
    /\ st.owner # 0
    /\ st.turn # 0
    /\ \/ st.turn = lt[st.owner]
       \/ Bug = "keep_old_turns"
    /\ now < st.used_at + LeaseTicks

IsLeased(st) == IsLeasedAt(st, latestTurn, clock)

UnleasedSet(ss, lt, now) == { s \in ss : ~IsLeasedAt(s, lt, now) }

FreeSlots(ss) == PoolCap - Cardinality(ss)

EffectiveReclaimable(ss, lt, now) ==
    IF Bug = "hard_pin" THEN
        FreeSlots(ss) + Cardinality(UnleasedSet(ss, lt, now))
    ELSE
        FreeSlots(ss) + Cardinality(ss)

VictimBefore(a, b, lt, now) ==
    IF Bug = "ignore_lease" THEN
        a.tick < b.tick
    ELSE
        LET la == IsLeasedAt(a, lt, now)
            lb == IsLeasedAt(b, lt, now)
        IN \/ (~la /\ lb)
           \/ (la = lb /\ a.tick < b.tick)

IsBestVictim(v, ss, lt, now) ==
    /\ v \in ss
    /\ \A other \in ss : other = v \/ VictimBefore(v, other, lt, now)

SaveAnonStart ==
    /\ nextTick <= MaxSteps
    /\ IF EffectiveReclaimable(starts, latestTurn, clock) = 0 THEN
           /\ falseExhausted' = (FreeSlots(starts) + Cardinality(starts) >= 1)
           /\ UNCHANGED <<starts, clock, nextTick, nextTurn, latestTurn, openTurn, brokeTierOrder>>
       ELSE
           LET newSt == [id |-> nextTick, owner |-> 0, turn |-> 0,
                         used_at |-> 0, tick |-> nextTick, phase |-> "anon"]
           IN IF Cardinality(starts) < PoolCap THEN
                  /\ starts' = starts \cup {newSt}
                  /\ nextTick' = nextTick + 1
                  /\ UNCHANGED <<clock, nextTurn, latestTurn, openTurn, brokeTierOrder, falseExhausted>>
              ELSE
                  \E v \in starts :
                      /\ IsBestVictim(v, starts, latestTurn, clock)
                      /\ brokeTierOrder' = (brokeTierOrder \/
                            (IsLeasedAt(v, latestTurn, clock) /\ UnleasedSet(starts, latestTurn, clock) # {}))
                      /\ starts' = (starts \ {v}) \cup {newSt}
                      /\ nextTick' = nextTick + 1
                      /\ UNCHANGED <<clock, nextTurn, latestTurn, openTurn, falseExhausted>>

SaveCardPromptStart(o) ==
    /\ o \in Owners \ {0}
    /\ nextTick <= MaxSteps
    /\ nextTurn <= 2 * MaxSteps
    /\ LET t  == nextTurn
           lt == [latestTurn EXCEPT ![o] = t]
           op == [openTurn EXCEPT ![o] = t]
           newSt == [id |-> nextTick, owner |-> o, turn |-> t,
                     used_at |-> clock, tick |-> nextTick, phase |-> "prompt"]
       IN IF EffectiveReclaimable(starts, lt, clock) = 0 THEN
              /\ falseExhausted' = (FreeSlots(starts) + Cardinality(starts) >= 1)
              /\ latestTurn' = lt
              /\ openTurn' = op
              /\ nextTurn' = nextTurn + 1
              /\ UNCHANGED <<starts, clock, nextTick, brokeTierOrder>>
          ELSE IF Cardinality(starts) < PoolCap THEN
              /\ starts' = starts \cup {newSt}
              /\ nextTick' = nextTick + 1
              /\ nextTurn' = nextTurn + 1
              /\ latestTurn' = lt
              /\ openTurn' = op
              /\ UNCHANGED <<clock, brokeTierOrder, falseExhausted>>
          ELSE
              \E v \in starts :
                  /\ IsBestVictim(v, starts, lt, clock)
                  /\ brokeTierOrder' = (brokeTierOrder \/
                        (IsLeasedAt(v, lt, clock) /\ UnleasedSet(starts, lt, clock) # {}))
                  /\ starts' = (starts \ {v}) \cup {newSt}
                  /\ nextTick' = nextTick + 1
                  /\ nextTurn' = nextTurn + 1
                  /\ latestTurn' = lt
                  /\ openTurn' = op
                  /\ UNCHANGED <<clock, falseExhausted>>

SaveCardTurnEndStart(o) ==
    /\ o \in Owners \ {0}
    /\ openTurn[o] # 0
    /\ openTurn[o] = latestTurn[o]
    /\ nextTick <= MaxSteps
    /\ LET t == openTurn[o]
           op == [openTurn EXCEPT ![o] = 0]
           newSt == [id |-> nextTick, owner |-> o, turn |-> t,
                     used_at |-> clock, tick |-> nextTick, phase |-> "turn_end"]
       IN IF EffectiveReclaimable(starts, latestTurn, clock) = 0 THEN
              /\ falseExhausted' = (FreeSlots(starts) + Cardinality(starts) >= 1)
              /\ openTurn' = op
              /\ UNCHANGED <<starts, clock, nextTick, nextTurn, latestTurn, brokeTierOrder>>
          ELSE IF Cardinality(starts) < PoolCap THEN
              /\ starts' = starts \cup {newSt}
              /\ nextTick' = nextTick + 1
              /\ openTurn' = op
              /\ UNCHANGED <<clock, nextTurn, latestTurn, brokeTierOrder, falseExhausted>>
          ELSE
              \E v \in starts :
                  /\ IsBestVictim(v, starts, latestTurn, clock)
                  /\ brokeTierOrder' = (brokeTierOrder \/
                        (IsLeasedAt(v, latestTurn, clock) /\ UnleasedSet(starts, latestTurn, clock) # {}))
                  /\ starts' = (starts \ {v}) \cup {newSt}
                  /\ nextTick' = nextTick + 1
                  /\ openTurn' = op
                  /\ UNCHANGED <<clock, nextTurn, latestTurn, falseExhausted>>

BindStart(o, s) ==
    /\ o \in Owners
    /\ s \in starts
    /\ nextTick <= MaxSteps
    /\ IF o = 0 THEN
           /\ starts' = (starts \ {s}) \cup {[s EXCEPT !.tick = nextTick]}
           /\ nextTick' = nextTick + 1
           /\ UNCHANGED <<clock, nextTurn, latestTurn, openTurn, brokeTierOrder, falseExhausted>>
       ELSE
           /\ nextTurn <= 2 * MaxSteps
           /\ LET t == nextTurn
                  lt == [latestTurn EXCEPT ![o] = t]
                  op == [openTurn EXCEPT ![o] = 0]
                  canClaim == (s.owner = o) \/ ~IsLeasedAt(s, latestTurn, clock)
                  updated == IF canClaim
                             THEN [s EXCEPT !.owner = o, !.turn = t, !.used_at = clock,
                                            !.tick = nextTick, !.phase = "bound"]
                             ELSE [s EXCEPT !.tick = nextTick]
              IN /\ starts' = (starts \ {s}) \cup {updated}
                 /\ nextTick' = nextTick + 1
                 /\ nextTurn' = nextTurn + 1
                 /\ latestTurn' = lt
                 /\ openTurn' = op
                 /\ UNCHANGED <<clock, brokeTierOrder, falseExhausted>>

DemandScratchSlot ==
    /\ starts # {}
    /\ IF EffectiveReclaimable(starts, latestTurn, clock) = 0 THEN
           /\ falseExhausted' = (FreeSlots(starts) + Cardinality(starts) >= 1)
           /\ UNCHANGED <<starts, clock, nextTick, nextTurn, latestTurn, openTurn, brokeTierOrder>>
       ELSE IF FreeSlots(starts) >= 1 THEN
           UNCHANGED vars
       ELSE
           \E v \in starts :
               /\ IsBestVictim(v, starts, latestTurn, clock)
               /\ brokeTierOrder' = (brokeTierOrder \/
                     (IsLeasedAt(v, latestTurn, clock) /\ UnleasedSet(starts, latestTurn, clock) # {}))
               /\ starts' = starts \ {v}
               /\ UNCHANGED <<clock, nextTick, nextTurn, latestTurn, openTurn, falseExhausted>>

AdvanceClock ==
    /\ clock < MaxClock
    /\ clock' = clock + 1
    /\ UNCHANGED <<starts, nextTick, nextTurn, latestTurn, openTurn, brokeTierOrder, falseExhausted>>

Next ==
    \/ SaveAnonStart
    \/ \E o \in Owners \ {0} : SaveCardPromptStart(o)
    \/ \E o \in Owners \ {0} : SaveCardTurnEndStart(o)
    \/ \E o \in Owners, s \in starts : BindStart(o, s)
    \/ DemandScratchSlot
    \/ AdvanceClock

Spec == Init /\ [][Next]_vars

NoFalseExhaustion == ~falseExhausted

LeasedProtectedWhenUnleasedSuffices == ~brokeTierOrder

PriorTurnImmediatelyUnleased ==
    \A s \in starts :
        (s.owner # 0 /\ s.turn < latestTurn[s.owner]) => ~IsLeased(s)

LatestTurnStartsCoLeased ==
    \A s \in starts :
        (s.owner # 0 /\ s.turn # 0 /\ s.turn = latestTurn[s.owner] /\ clock < s.used_at + LeaseTicks)
            => IsLeased(s)

ExpiredOrAnonNeverLeased ==
    \A s \in starts :
        (s.owner = 0 \/ clock >= s.used_at + LeaseTicks) => ~IsLeased(s)
=============================================================================
