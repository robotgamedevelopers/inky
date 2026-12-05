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
\* - In flight (`held_starts`, `LaneBlockState::lease_holds`): the start an owner's lane saved or bound
\*   (`inflight[o]`) stays leased past its window while it is the owner's latest turn
\*   (`HeldLatestStartLeased`); it still yields under pressure like any leased start.
\* - Release (`settle_lease_at_release`): the held start's `last_used_ms` restarts at release, so the
\*   lease runs one window from the end of the turn (`ReleasedStartLeasedForWindow`), and no longer
\*   (`ExpiredOrAnonNeverLeased`). A cancelled release drops the owner's `latest_owner_turn`, so all
\*   its starts fall to Tier-0 at once (`CancelledCardNeverLeased`).
\*   The model treats one in-flight lane per owner and one held start per lane (the bound start or,
\*   once saved, the prompt start); the Rust lane can hold both, which only adds leased starts.
\*
\* Reversed witnesses (`Bug`):
\* - `"hard_pin"` (`CardStartLeaseHardPin.cfg`) -> violates `NoFalseExhaustion`
\* - `"ignore_lease"` (`CardStartLeaseIgnoreLease.cfg`) -> violates `LeasedProtectedWhenUnleasedSuffices`
\* - `"keep_old_turns"` (`CardStartLeaseKeepOldTurns.cfg`) -> violates `PriorTurnImmediatelyUnleased`
\* - `"admit_strips"` (`CardStartLeaseAdmitStrips.cfg`) -> violates `NoSavePreservesPriorTurnLease`
\* - `"lease_every"` (`CardStartLeaseLeaseEvery.cfg`) -> violates `EveryOnlyNeverLeased`
\* - `"no_hold"` (`CardStartLeaseNoHold.cfg`) -> violates `HeldLatestStartLeased`
\* - `"no_refresh"` (`CardStartLeaseNoRefresh.cfg`) -> violates `ReleasedStartLeasedForWindow`
\* - `"cancel_keeps"` (`CardStartLeaseCancelKeeps.cfg`) -> violates `CancelledCardNeverLeased`
\* - `"credit_over_lease"` (`CardStartLeaseCreditOverLease.cfg`) -> violates `LeasedProtectedWhenUnleasedSuffices`
\* - `"ignore_credit"` (`CardStartLeaseIgnoreCredit.cfg`) -> violates `RecentKeptOverStaleWhenUnleased`
\* - `"supersede_latest"` (`CardStartLeaseSupersedeLatest.cfg`) -> violates `SupersededNeverLeased`
\*
\* Reuse ranking under the lease (`EvictionRank`, `INK_RETAIN_LRU=0`, the default):
\* - `SavedCap = 0` with `Supersede = FALSE` (`CardStartLease.cfg` and the lease witnesses) is the lease model
\*   alone, the same state graph as before ranking: no credit, grace never ends, so the rank is LRU. The ranking runs
\*   on the smaller `CardStartLeaseRetention.cfg` instance and its witnesses.
\* - Each start carries reuse credit `saved` (successful binds, capped at `SavedCap`; every start here is one slot,
\*   so credit per byte is credit) and creation `grace` (a start a lane saved, until the next epoch). `AgeCredit` is
\*   an epoch boundary: credit halves and grace ends (the Rust buckets rotate lazily to the same values).
\* - The lease stays the outermost key: inside each lease tier a stale start (no credit, no grace) goes before a
\*   recent one, then less credit, then LRU. So `LeasedProtectedWhenUnleasedSuffices` holds unchanged, and among
\*   unleased starts a recent one is never evicted while a stale one is resident
\*   (`RecentKeptOverStaleWhenUnleased`).
\* - Superseded-start release (`release_superseded_turn_starts`, `ReleaseSuperseded`) drops an owner's prior-turn
\*   starts whatever their credit; it never drops a leased start (`SupersededNeverLeased`), because a prior turn is
\*   unleased the moment a newer one saves (`PriorTurnImmediatelyUnleased`).

EXTENDS Integers, FiniteSets

CONSTANTS Owners, PoolCap, LeaseTicks, MaxSteps, MaxClock, SavedCap, Supersede, Bug

ASSUME /\ Owners \subseteq Nat /\ 0 \in Owners /\ Owners \ {0} # {}
       /\ PoolCap \in Nat \ {0}
       /\ LeaseTicks \in Nat \ {0}
       /\ MaxSteps \in Nat \ {0}
       /\ MaxClock \in Nat \ {0}
       /\ SavedCap \in Nat
       /\ Supersede \in BOOLEAN
       /\ Bug \in {"none", "hard_pin", "ignore_lease", "keep_old_turns", "admit_strips", "lease_every",
                  "no_hold", "no_refresh", "cancel_keeps", "credit_over_lease", "ignore_credit", "supersede_latest"}

Phases == {"anon", "every", "prompt", "turn_end"}
LeasePhases == IF Bug = "lease_every" THEN {"every", "prompt", "turn_end"} ELSE {"prompt", "turn_end"}

StartRecords ==
    [id: 1..MaxSteps,
     owner: Owners,
     turn: 0..(2 * MaxSteps),
     used_at: 0..MaxClock,
     tick: 1..MaxSteps,
     phase: Phases,
     saved: 0..SavedCap,
     grace: BOOLEAN]

VARIABLES
    starts,
    clock,
    nextTick,
    nextTurn,
    latestTurn,
    lastSavedTurn,
    openTurn,
    brokeTierOrder,
    falseExhausted,
    inflight,       \* id of the start each owner's in-flight lane holds (0: no lane in flight)
    relId,          \* ghost: the start the owner's last uncancelled release held
    relAt,          \* ghost: the clock at that release
    cancelled,      \* ghost: the owner's last release was a cancel and it has not been back since
    brokeRankOrder, \* ghost: an unleased recent start was evicted while an unleased stale one stayed
    releasedLeased  \* ghost: superseded-start release dropped a leased start

vars == <<starts, clock, nextTick, nextTurn, latestTurn, lastSavedTurn, openTurn, brokeTierOrder, falseExhausted,
          inflight, relId, relAt, cancelled, brokeRankOrder, releasedLeased>>
holdVars == <<inflight, relId, relAt, cancelled>>
rankVars == <<brokeRankOrder, releasedLeased>>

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
    /\ inflight \in [Owners -> 0..MaxSteps]
    /\ relId \in [Owners -> 0..MaxSteps]
    /\ relAt \in [Owners -> 0..MaxClock]
    /\ cancelled \in [Owners -> BOOLEAN]
    /\ brokeRankOrder \in BOOLEAN
    /\ releasedLeased \in BOOLEAN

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
    /\ inflight = [o \in Owners |-> 0]
    /\ relId = [o \in Owners |-> 0]
    /\ relAt = [o \in Owners |-> 0]
    /\ cancelled = [o \in Owners |-> FALSE]
    /\ brokeRankOrder = FALSE
    /\ releasedLeased = FALSE

Held(st) == st.owner # 0 /\ st.id = inflight[st.owner] /\ Bug # "no_hold"

IsLeasedAt(st, lt, now) ==
    /\ st.phase \in LeasePhases
    /\ st.owner # 0
    /\ st.turn # 0
    /\ \/ st.turn = lt[st.owner]
       \/ Bug = "keep_old_turns"
    /\ now < st.used_at + LeaseTicks \/ Held(st)

IsLeased(st) == IsLeasedAt(st, latestTurn, clock)

\* A successful bind credits the start it binds (`record_prefix_reuse`).
Credit(c) == IF c < SavedCap THEN c + 1 ELSE c

UnleasedSet(ss, lt, now) == { s \in ss : ~IsLeasedAt(s, lt, now) }

FreeSlots(ss) == PoolCap - Cardinality(ss)

EffectiveReclaimable(ss, lt, now) ==
    IF Bug = "hard_pin" THEN
        FreeSlots(ss) + Cardinality(UnleasedSet(ss, lt, now))
    ELSE
        FreeSlots(ss) + Cardinality(ss)

Recent(st) == st.saved > 0 \/ st.grace

\* Inside one lease tier (`EvictionRank::compare`): stale before recent, less credit first, then LRU. Ticks are
\* unique, so this is a strict total order. `"ignore_credit"` is plain LRU (`INK_RETAIN_LRU=1`).
RankBefore(a, b) ==
    IF Bug = "ignore_credit" THEN a.tick < b.tick
    ELSE \/ (~Recent(a) /\ Recent(b))
         \/ (Recent(a) = Recent(b) /\ a.saved < b.saved)
         \/ (Recent(a) = Recent(b) /\ a.saved = b.saved /\ a.tick < b.tick)

VictimBefore(a, b, lt, now) ==
    IF Bug = "ignore_lease" THEN
        a.tick < b.tick
    ELSE IF Bug = "credit_over_lease" THEN
        RankBefore(a, b)
    ELSE
        LET la == IsLeasedAt(a, lt, now)
            lb == IsLeasedAt(b, lt, now)
        IN \/ (~la /\ lb)
           \/ (la = lb /\ RankBefore(a, b))

\* Whether evicting `v` from `ss` breaks the ranked order among unleased starts.
BreaksRank(v, ss, lt, now) ==
    /\ ~IsLeasedAt(v, lt, now) /\ Recent(v)
    /\ \E o \in ss : o # v /\ ~IsLeasedAt(o, lt, now) /\ ~Recent(o)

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
                         used_at |-> 0, tick |-> nextTick, phase |-> "anon",
                         saved |-> 0, grace |-> TRUE]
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
                     phase |-> "every",
                     saved |-> 0,
                     grace |-> TRUE]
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
                     used_at |-> clock, tick |-> nextTick, phase |-> "prompt",
                     saved |-> 0, grace |-> TRUE]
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
                     used_at |-> clock, tick |-> nextTick, phase |-> "turn_end",
                     saved |-> 0, grace |-> TRUE]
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
           /\ starts' = (starts \ {s}) \cup {[s EXCEPT !.tick = nextTick, !.saved = Credit(@)]}
           /\ nextTick' = nextTick + 1
           /\ UNCHANGED <<clock, nextTurn, latestTurn, lastSavedTurn, openTurn, brokeTierOrder, falseExhausted>>
       ELSE IF Bug = "admit_strips" THEN
           /\ nextTurn <= 2 * MaxSteps
           /\ LET t == nextTurn
                  lt == [latestTurn EXCEPT ![o] = t]
                  updated == IF s.owner = o /\ s.phase \in LeasePhases
                             THEN [s EXCEPT !.turn = t, !.used_at = clock, !.tick = nextTick, !.saved = Credit(@)]
                             ELSE [s EXCEPT !.tick = nextTick, !.saved = Credit(@)]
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
                          THEN [s EXCEPT !.used_at = clock, !.tick = nextTick, !.saved = Credit(@)]
                          ELSE [s EXCEPT !.tick = nextTick, !.saved = Credit(@)]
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

\* The owner's lane leaves (`release_lane_with_toks`). Uncancelled: the start it held restarts its lease at
\* release if it is still the owner's latest turn. Cancelled: the owner's lease is dropped at once.
ReleaseCard(o, isCancel) ==
    /\ o \in Owners \ {0}
    /\ inflight[o] # 0
    /\ inflight' = [inflight EXCEPT ![o] = 0]
    /\ IF isCancel THEN
           /\ latestTurn' = IF Bug = "cancel_keeps" THEN latestTurn ELSE [latestTurn EXCEPT ![o] = 0]
           /\ lastSavedTurn' = IF Bug = "cancel_keeps" THEN lastSavedTurn ELSE [lastSavedTurn EXCEPT ![o] = 0]
           /\ openTurn' = [openTurn EXCEPT ![o] = 0]
           /\ cancelled' = [cancelled EXCEPT ![o] = TRUE]
           /\ relId' = [relId EXCEPT ![o] = 0]
           /\ UNCHANGED <<starts, clock, nextTick, nextTurn, brokeTierOrder, falseExhausted, relAt>>
       ELSE
           /\ starts' = { IF /\ s.id = inflight[o] /\ s.owner = o /\ s.turn # 0
                             /\ s.turn = latestTurn[o] /\ Bug # "no_refresh"
                          THEN [s EXCEPT !.used_at = clock]
                          ELSE s : s \in starts }
           /\ relId' = [relId EXCEPT ![o] = inflight[o]]
           /\ relAt' = [relAt EXCEPT ![o] = clock]
           /\ UNCHANGED <<clock, nextTick, nextTurn, latestTurn, lastSavedTurn, openTurn, brokeTierOrder,
                          falseExhausted, cancelled>>

\* Saving or binding puts the owner's lane in flight, holding that start.
SaveCardPromptStartHeld(o) ==
    /\ SaveCardPromptStart(o)
    /\ inflight' = [inflight EXCEPT ![o] = nextTick]
    /\ cancelled' = [cancelled EXCEPT ![o] = FALSE]
    /\ UNCHANGED <<relId, relAt>>

BindStartHeld(o, s) ==
    /\ BindStart(o, s)
    /\ inflight' = IF o = 0 THEN inflight ELSE [inflight EXCEPT ![o] = s.id]
    /\ cancelled' = IF o = 0 THEN cancelled ELSE [cancelled EXCEPT ![o] = FALSE]
    /\ UNCHANGED <<relId, relAt>>

AdvanceClock ==
    /\ clock < MaxClock
    /\ clock' = clock + 1
    /\ UNCHANGED <<starts, nextTick, nextTurn, latestTurn, lastSavedTurn, openTurn, brokeTierOrder, falseExhausted>>

\* An epoch boundary (`REUSE_EPOCH_TICKS`): credit halves and creation grace ends.
AgeCredit ==
    /\ SavedCap > 0
    /\ \E s \in starts : s.saved > 0 \/ s.grace
    /\ starts' = { [s EXCEPT !.saved = @ \div 2, !.grace = FALSE] : s \in starts }
    /\ UNCHANGED <<clock, nextTick, nextTurn, latestTurn, lastSavedTurn, openTurn, brokeTierOrder, falseExhausted>>

\* `release_superseded_turn_starts`: when the owner's turn completes, its earlier turns' starts go, whatever their
\* credit. `"supersede_latest"` also takes the latest turn's.
ReleaseSuperseded(o) ==
    /\ Supersede
    /\ o \in Owners \ {0}
    /\ LET gone == {s \in starts : /\ s.owner = o /\ s.turn # 0
                                   /\ \/ s.turn < latestTurn[o]
                                      \/ (Bug = "supersede_latest" /\ s.turn = latestTurn[o])}
       IN /\ gone # {}
          /\ starts' = starts \ gone
          /\ releasedLeased' = (releasedLeased \/ \E s \in gone : IsLeased(s))
    /\ UNCHANGED <<clock, nextTick, nextTurn, latestTurn, lastSavedTurn, openTurn, brokeTierOrder, falseExhausted,
                   brokeRankOrder>>

\* Starts an eviction step removed, and whether one of them broke the ranked order (checked against the lease state
\* the step's victim choice used: `latestTurn'`, at the unchanged `clock`).
Gone == {s \in starts : s.id \notin {t.id : t \in starts'}}
Ranked(A) ==
    /\ A
    /\ brokeRankOrder' = (brokeRankOrder \/ \E v \in Gone : BreaksRank(v, starts, latestTurn', clock))
    /\ UNCHANGED releasedLeased

Next ==
    \/ Ranked(SaveAnonStart /\ UNCHANGED holdVars)
    \/ Ranked(\E o \in Owners : SaveEveryOnly(o) /\ UNCHANGED holdVars)
    \/ Ranked(\E o \in Owners \ {0} : AdmitNoSave(o) /\ UNCHANGED holdVars)
    \/ Ranked(\E o \in Owners \ {0} : SaveCardPromptStartHeld(o))
    \/ Ranked(\E o \in Owners \ {0} : SaveCardTurnEndStart(o) /\ UNCHANGED holdVars)
    \/ Ranked(\E o \in Owners, s \in starts : BindStartHeld(o, s))
    \/ Ranked(\E o \in Owners \ {0}, c \in BOOLEAN : ReleaseCard(o, c))
    \/ Ranked(DemandScratchSlot /\ UNCHANGED holdVars)
    \/ Ranked(AdvanceClock /\ UNCHANGED holdVars)
    \/ Ranked(AgeCredit /\ UNCHANGED holdVars)
    \/ \E o \in Owners \ {0} : ReleaseSuperseded(o) /\ UNCHANGED holdVars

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
        (s.owner = 0 \/ (clock >= s.used_at + LeaseTicks /\ s.id # inflight[s.owner])) => ~IsLeased(s)

HeldLatestStartLeased ==
    \A s \in starts :
        (/\ s.owner # 0
         /\ s.phase \in {"prompt", "turn_end"}
         /\ s.id = inflight[s.owner]
         /\ s.turn # 0
         /\ s.turn = latestTurn[s.owner])
        => IsLeased(s)

ReleasedStartLeasedForWindow ==
    \A s \in starts :
        (/\ s.owner # 0
         /\ s.phase \in {"prompt", "turn_end"}
         /\ s.id = relId[s.owner]
         /\ s.turn # 0
         /\ s.turn = latestTurn[s.owner]
         /\ clock < relAt[s.owner] + LeaseTicks)
        => IsLeased(s)

CancelledCardNeverLeased ==
    \A s \in starts : (s.owner # 0 /\ cancelled[s.owner]) => ~IsLeased(s)

RecentKeptOverStaleWhenUnleased == ~brokeRankOrder

SupersededNeverLeased == ~releasedLeased
=============================================================================
