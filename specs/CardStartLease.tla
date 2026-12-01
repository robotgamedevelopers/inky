---------------------------- MODULE CardStartLease ----------------------------
\* TLA+ model of the soft card-turn start lease (`INK_CARD_LEASE_SECS`, src/serve/block_cache.rs:
\* `leased_starts`, `select_eviction_victims`, `enforce_retained_host_budget`,
\* `enforce_approx_scope_cap`, `evict_one_lru_start_inner`).
\*
\* Lease-scope invariants:
\* - Only `PROMPT` and `turn_end` starts (`(reasons & PROMPT) != 0`) are lease-eligible; exact
\*   `EVERY`-only checkpoints (`(reasons & PROMPT) == 0`) never advance `latest_owner_turn` and
\*   never enter the leased tier (`EveryOnlyNeverLeased`).
\* - `latest_owner_turn` advances ONLY when a turn actually saves a lease-eligible start:
\*   same-owner short (`<= 1` token), cache-miss, or cancelled/released turns that save nothing
\*   never strip the preceding saved turn's lease (`NoSavePreservesPriorTurnLease`), while binding
\*   a card's own latest saved start refreshes its `last_used_ms` TTL in place without unleasing
\*   its sibling `PROMPT`/`turn_end` start (`LatestTurnStartsCoLeased`).
\* - Once an owner saves a newer turn's lease-eligible start, all prior-turn starts drop back to
\*   Tier-0 unleased immediately (`PriorTurnImmediatelyUnleased`).
\* - Eviction orders candidates by `(IsLeased(s), s.tick)` (`LeasedProtectedWhenUnleasedSuffices`)
\*   while `reclaimable_slots` counts both Tier-0 and Tier-1 starts (`NoFalseExhaustion`).
\*
\* Reversed witnesses (`Bug`):
\* - `"hard_pin"` (`CardStartLeaseHardPin.cfg`) -> violates `NoFalseExhaustion`
\* - `"ignore_lease"` (`CardStartLeaseIgnoreLease.cfg`) -> violates `LeasedProtectedWhenUnleasedSuffices`
\* - `"keep_old_turns"` (`CardStartLeaseKeepOldTurns.cfg`) -> violates `PriorTurnImmediatelyUnleased`
\* - `"admit_strips"` (`CardStartLeaseAdmitStrips.cfg`) -> violates `NoSavePreservesPriorTurnLease`
\* - `"lease_every"` (`CardStartLeaseLeaseEvery.cfg`) -> violates `EveryOnlyNeverLeased`

EXTENDS Integers, FiniteSets

CONSTANTS Owners, PoolCap, LeaseTicks, MaxSteps, MaxClock, Bug

ASSUME /\ Owners \subseteq Nat /\ 0 \in Owners /\ Owners \ {0} # {}
       /\ PoolCap \in Nat \ {0}
       /\ LeaseTicks \in Nat \ {0}
       /\ MaxSteps \in Nat \ {0}
       /\ MaxClock \in Nat \ {0}
       /\ Bug \in {"none", "hard_pin", "ignore_lease", "keep_old_turns", "admit_strips", "lease_every"}

Phases == {"anon", "every", "prompt", "turn_end"}
LeasePhases == IF Bug = "lease_every" THEN {"every", "prompt", "turn_end"} ELSE {"prompt", "turn_end"}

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
    lastSavedTurn,
    openTurn,
    brokeTierOrder,
    falseExhausted

vars == <<starts, clock, nextTick, nextTurn, latestTurn, lastSavedTurn, openTurn, brokeTierOrder, falseExhausted>>

TypeOK ==
    /\ starts \subseteq StartRecords
    /\ Cardinality(starts) <= PoolCap
    /\ clock \in 0..MaxClock
    /\ nextTick \in 1..(MaxSteps + 1)
    /\ nextTurn \in 1..(2 * MaxSteps + 1)
    /\ latestTurn \in [Owners -> 0..(2 * MaxSteps)]
    /\ lastSavedTurn \in [Owners -> 0..(2 * MaxSteps)]
    /\ openTurn \in [Owners -> 0..(2 * MaxSteps)]
    /\ brokeTierOrder \in BOOLEAN
    /\ falseExhausted \in BOOLEAN

Init ==
    /\ starts = {}
    /\ clock = 0
    /\ nextTick = 1
    /\ nextTurn = 1
    /\ latestTurn = [o \in Owners |-> 0]
    /\ lastSavedTurn = [o \in Owners |-> 0]
    /\ openTurn = [o \in Owners |-> 0]
    /\ brokeTierOrder = FALSE
    /\ falseExhausted = FALSE

IsLeasedAt(st, lt, now) ==
    /\ st.phase \in LeasePhases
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
           /\ UNCHANGED <<starts, clock, nextTick, nextTurn, latestTurn, lastSavedTurn, openTurn, brokeTierOrder>>
       ELSE
           LET newSt == [id |-> nextTick, owner |-> 0, turn |-> 0,
                         used_at |-> 0, tick |-> nextTick, phase |-> "anon"]
           IN IF Cardinality(starts) < PoolCap THEN
                  /\ starts' = starts \cup {newSt}
                  /\ nextTick' = nextTick + 1
                  /\ UNCHANGED <<clock, nextTurn, latestTurn, lastSavedTurn, openTurn, brokeTierOrder, falseExhausted>>
              ELSE
                  \E v \in starts :
                      /\ IsBestVictim(v, starts, latestTurn, clock)
                      /\ brokeTierOrder' = (brokeTierOrder \/
                            (IsLeasedAt(v, latestTurn, clock) /\ UnleasedSet(starts, latestTurn, clock) # {}))
                      /\ starts' = (starts \ {v}) \cup {newSt}
                      /\ nextTick' = nextTick + 1
                      /\ UNCHANGED <<clock, nextTurn, latestTurn, lastSavedTurn, openTurn, falseExhausted>>

\* Exact EVERY-only checkpoint (`(reasons & PROMPT) == 0`), even on an owned lane `o # 0`.
SaveEveryOnly(o) ==
    /\ o \in Owners
    /\ nextTick <= MaxSteps
    /\ nextTurn <= 2 * MaxSteps
    /\ LET bugLease == (Bug = "lease_every" /\ o # 0)
           t  == IF bugLease THEN nextTurn ELSE 0
           lt == IF bugLease THEN [latestTurn EXCEPT ![o] = t] ELSE latestTurn
           nt == IF bugLease THEN nextTurn + 1 ELSE nextTurn
           newSt == [id |-> nextTick,
                     owner |-> IF bugLease THEN o ELSE 0,
                     turn |-> t,
                     used_at |-> IF bugLease THEN clock ELSE 0,
                     tick |-> nextTick,
                     phase |-> "every"]
       IN IF EffectiveReclaimable(starts, lt, clock) = 0 THEN
              /\ falseExhausted' = (FreeSlots(starts) + Cardinality(starts) >= 1)
              /\ latestTurn' = lt
              /\ nextTurn' = nt
              /\ UNCHANGED <<starts, clock, nextTick, lastSavedTurn, openTurn, brokeTierOrder>>
          ELSE IF Cardinality(starts) < PoolCap THEN
              /\ starts' = starts \cup {newSt}
              /\ nextTick' = nextTick + 1
              /\ nextTurn' = nt
              /\ latestTurn' = lt
              /\ UNCHANGED <<clock, lastSavedTurn, openTurn, brokeTierOrder, falseExhausted>>
          ELSE
              \E v \in starts :
                  /\ IsBestVictim(v, starts, lt, clock)
                  /\ brokeTierOrder' = (brokeTierOrder \/
                        (IsLeasedAt(v, lt, clock) /\ UnleasedSet(starts, lt, clock) # {}))
                  /\ starts' = (starts \ {v}) \cup {newSt}
                  /\ nextTick' = nextTick + 1
                  /\ nextTurn' = nt
                  /\ latestTurn' = lt
                  /\ UNCHANGED <<clock, lastSavedTurn, openTurn, falseExhausted>>

\* Same-owner short (`<= 1`-token), cache-miss, or cancelled turn that saves no lease-eligible start.
AdmitNoSave(o) ==
    /\ o \in Owners \ {0}
    /\ nextTurn <= 2 * MaxSteps
    /\ IF Bug = "admit_strips" THEN
           /\ latestTurn' = [latestTurn EXCEPT ![o] = nextTurn]
           /\ nextTurn' = nextTurn + 1
           /\ openTurn' = [openTurn EXCEPT ![o] = 0]
           /\ UNCHANGED <<starts, clock, nextTick, lastSavedTurn, brokeTierOrder, falseExhausted>>
       ELSE
           /\ openTurn' = [openTurn EXCEPT ![o] = 0]
           /\ UNCHANGED <<starts, clock, nextTick, nextTurn, latestTurn, lastSavedTurn, brokeTierOrder, falseExhausted>>

SaveCardPromptStart(o) ==
    /\ o \in Owners \ {0}
    /\ nextTick <= MaxSteps
    /\ nextTurn <= 2 * MaxSteps
    /\ LET t   == nextTurn
           lt  == [latestTurn EXCEPT ![o] = t]
           lst == [lastSavedTurn EXCEPT ![o] = t]
           op  == [openTurn EXCEPT ![o] = t]
           newSt == [id |-> nextTick, owner |-> o, turn |-> t,
                     used_at |-> clock, tick |-> nextTick, phase |-> "prompt"]
       IN IF EffectiveReclaimable(starts, lt, clock) = 0 THEN
              /\ falseExhausted' = (FreeSlots(starts) + Cardinality(starts) >= 1)
              /\ latestTurn' = lt
              /\ lastSavedTurn' = lst
              /\ openTurn' = op
              /\ nextTurn' = nextTurn + 1
              /\ UNCHANGED <<starts, clock, nextTick, brokeTierOrder>>
          ELSE IF Cardinality(starts) < PoolCap THEN
              /\ starts' = starts \cup {newSt}
              /\ nextTick' = nextTick + 1
              /\ nextTurn' = nextTurn + 1
              /\ latestTurn' = lt
              /\ lastSavedTurn' = lst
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
                  /\ lastSavedTurn' = lst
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
              /\ UNCHANGED <<starts, clock, nextTick, nextTurn, latestTurn, lastSavedTurn, brokeTierOrder>>
          ELSE IF Cardinality(starts) < PoolCap THEN
              /\ starts' = starts \cup {newSt}
              /\ nextTick' = nextTick + 1
              /\ openTurn' = op
              /\ UNCHANGED <<clock, nextTurn, latestTurn, lastSavedTurn, brokeTierOrder, falseExhausted>>
          ELSE
              \E v \in starts :
                  /\ IsBestVictim(v, starts, latestTurn, clock)
                  /\ brokeTierOrder' = (brokeTierOrder \/
                        (IsLeasedAt(v, latestTurn, clock) /\ UnleasedSet(starts, latestTurn, clock) # {}))
                  /\ starts' = (starts \ {v}) \cup {newSt}
                  /\ nextTick' = nextTick + 1
                  /\ openTurn' = op
                  /\ UNCHANGED <<clock, nextTurn, latestTurn, lastSavedTurn, falseExhausted>>

BindStart(o, s) ==
    /\ o \in Owners
    /\ s \in starts
    /\ nextTick <= MaxSteps
    /\ IF o = 0 THEN
           /\ starts' = (starts \ {s}) \cup {[s EXCEPT !.tick = nextTick]}
           /\ nextTick' = nextTick + 1
           /\ UNCHANGED <<clock, nextTurn, latestTurn, lastSavedTurn, openTurn, brokeTierOrder, falseExhausted>>
       ELSE IF Bug = "admit_strips" THEN
           /\ nextTurn <= 2 * MaxSteps
           /\ LET t == nextTurn
                  lt == [latestTurn EXCEPT ![o] = t]
                  updated == IF s.owner = o /\ s.phase \in LeasePhases
                             THEN [s EXCEPT !.turn = t, !.used_at = clock, !.tick = nextTick]
                             ELSE [s EXCEPT !.tick = nextTick]
              IN /\ starts' = (starts \ {s}) \cup {updated}
                 /\ nextTick' = nextTick + 1
                 /\ nextTurn' = nextTurn + 1
                 /\ latestTurn' = lt
                 /\ openTurn' = [openTurn EXCEPT ![o] = 0]
                 /\ UNCHANGED <<clock, lastSavedTurn, brokeTierOrder, falseExhausted>>
       ELSE
           LET refresh == /\ s.owner = o
                          /\ s.phase \in LeasePhases
                          /\ s.turn # 0
                          /\ s.turn = latestTurn[o]
               updated == IF refresh
                          THEN [s EXCEPT !.used_at = clock, !.tick = nextTick]
                          ELSE [s EXCEPT !.tick = nextTick]
           IN /\ starts' = (starts \ {s}) \cup {updated}
              /\ nextTick' = nextTick + 1
              /\ openTurn' = [openTurn EXCEPT ![o] = 0]
              /\ UNCHANGED <<clock, nextTurn, latestTurn, lastSavedTurn, brokeTierOrder, falseExhausted>>

DemandScratchSlot ==
    /\ starts # {}
    /\ IF EffectiveReclaimable(starts, latestTurn, clock) = 0 THEN
           /\ falseExhausted' = (FreeSlots(starts) + Cardinality(starts) >= 1)
           /\ UNCHANGED <<starts, clock, nextTick, nextTurn, latestTurn, lastSavedTurn, openTurn, brokeTierOrder>>
       ELSE IF FreeSlots(starts) >= 1 THEN
           UNCHANGED vars
       ELSE
           \E v \in starts :
               /\ IsBestVictim(v, starts, latestTurn, clock)
               /\ brokeTierOrder' = (brokeTierOrder \/
                     (IsLeasedAt(v, latestTurn, clock) /\ UnleasedSet(starts, latestTurn, clock) # {}))
               /\ starts' = starts \ {v}
               /\ UNCHANGED <<clock, nextTick, nextTurn, latestTurn, lastSavedTurn, openTurn, falseExhausted>>

AdvanceClock ==
    /\ clock < MaxClock
    /\ clock' = clock + 1
    /\ UNCHANGED <<starts, nextTick, nextTurn, latestTurn, lastSavedTurn, openTurn, brokeTierOrder, falseExhausted>>

Next ==
    \/ SaveAnonStart
    \/ \E o \in Owners : SaveEveryOnly(o)
    \/ \E o \in Owners \ {0} : AdmitNoSave(o)
    \/ \E o \in Owners \ {0} : SaveCardPromptStart(o)
    \/ \E o \in Owners \ {0} : SaveCardTurnEndStart(o)
    \/ \E o \in Owners, s \in starts : BindStart(o, s)
    \/ DemandScratchSlot
    \/ AdvanceClock

Spec == Init /\ [][Next]_vars

NoFalseExhaustion == ~falseExhausted

LeasedProtectedWhenUnleasedSuffices == ~brokeTierOrder

EveryOnlyNeverLeased ==
    \A s \in starts : s.phase = "every" => ~IsLeased(s)

NoSavePreservesPriorTurnLease ==
    \A s \in starts :
        (/\ s.owner # 0
         /\ s.phase \in {"prompt", "turn_end"}
         /\ s.turn # 0
         /\ s.turn = lastSavedTurn[s.owner]
         /\ clock < s.used_at + LeaseTicks)
        => IsLeased(s)

PriorTurnImmediatelyUnleased ==
    \A s \in starts :
        (s.owner # 0 /\ s.turn # 0 /\ s.turn < lastSavedTurn[s.owner]) => ~IsLeased(s)

LatestTurnStartsCoLeased ==
    \A s \in starts :
        (s.owner # 0 /\ s.phase \in {"prompt", "turn_end"} /\ s.turn # 0
         /\ s.turn = latestTurn[s.owner] /\ clock < s.used_at + LeaseTicks)
            => IsLeased(s)

ExpiredOrAnonNeverLeased ==
    \A s \in starts :
        (s.owner = 0 \/ clock >= s.used_at + LeaseTicks) => ~IsLeased(s)
=============================================================================
