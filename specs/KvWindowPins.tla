---------------------------- MODULE KvWindowPins ----------------------------
\* The two K/V slot classes at the carve the code computes, and what holds the window class.
\*
\* Layout, not contract: the pool sizes come from the same arithmetic as
\* `Engine::checked_capped_serve_block_pool_counts_for` (src/engine.rs: the percentage carve, the
\* `lanes * 18 + span + 256` floor, the 45% cap, `win_upper`, the sub-rollover pairing), in KiB so TLC's
\* 32-bit integers hold a 64 GiB pool. The ASSUMEs below pin that arithmetic to four pools the Rust tests
\* assert, the 2026-12-02 one among them (`--kv8`, 64 GiB, 24 lanes: 1,966 window + 54,796 full slots).
\*
\* The dynamics are `ServeBlockCache` (src/serve/block_cache.rs) at the grain that decides which class runs
\* out. A lane in flight holds `WinBlocks + 1` window slots (`first_live_window_block_at`). A retained start
\* pins `WinBlocks` window slots (`finish_prefill_span`, `retain_turn_end_start`) and shares its chain's full
\* slots with every other start of its conversation, so window demand counts starts and full demand counts
\* tokens. Binding a start refreshes every older start of the same chain (`bind_deeper_approx_start`), and
\* eviction takes the least recently used start (`select_eviction_victims`). A turn here saves one start;
\* the code saves two (prompt end and turn end) whose windows overlap in all but about two blocks.
\*
\* `Bug = "none"` is `INK_RELEASE_SUPERSEDED_STARTS=1` (`release_superseded_turn_starts`): a completed
\* turn releases the starts its own chain passed through and keeps its own.
\*
\* Reversed witnesses (`Bug`):
\* - `"keep_superseded"` (the default, and 2026-12-02): every turn's start stays until the LRU takes it.
\*   `KvWindowPinsKeepSuperseded.cfg` -> violates `WaitingCardKeepsNewestStart`: the window class is full, the
\*   full class is nearly empty, and the start evicted for a window slot is the only one a waiting card can
\*   resume from, because the working card's old starts were all refreshed when it bound.
\*   `KvWindowPinsUnbounded.cfg` -> violates `ChainPinsBounded`.
\* - `"release_all"` (`KvWindowPinsReleaseAll.cfg`) -> violates `CompletedTurnKeepsItsStart`.
\* - `"cancel_releases"` (`KvWindowPinsCancelReleases.cfg`) -> violates `CancelledTurnKeepsItsStart`.

EXTENDS Integers, Sequences, FiniteSets, TLC

CONSTANTS
    PoolKiB,        \* INK_KV_POOL_BYTES / 1024
    WinKiB,         \* window slot bytes / 1024: 5120 (--kv8), 2640 (--kv4), 10240 (fp16)
    FullKiB,        \* full slot bytes / 1024 with the sparse sketch: 1041 (--kv8), 545 (--kv4), 2065 (fp16)
    WinPct,         \* kv_window_pct (15)
    WinBlocks,      \* WINDOW / BLOCK (16): window slots a start pins
    SpanWin,        \* span_bound(chunk) (81 at chunk 4096)
    RetainedFloor,  \* the carve floor's allowance for retained starts (256)
    Cards,          \* conversations; each has its own lane
    FirstBlocks,    \* full blocks of a card's first prompt
    TurnBlocks,     \* full blocks a turn adds to its chain
    MaxTurns,       \* turns begun, all cards together
    MaxCancels,     \* turns cancelled, all cards together
    ExpectWin,      \* the carve this configuration is checked at, stated so the cfg shows it
    ExpectFull,
    Bug

Min(a, b) == IF a <= b THEN a ELSE b
Max(a, b) == IF a >= b THEN a ELSE b
Clamp(x, lo, hi) == Max(lo, Min(x, hi))
\* floor(b * p / 100) without the product b * p (a 64 GiB pool in KiB times 45 passes 2^31).
PctOf(b, p) == (b \div 100) * p + ((b % 100) * p) \div 100

\* (window slots, full slots) of a capped pool: `checked_capped_serve_block_pool_counts_for`.
Carve(b, wk, fk, pct, lanes, span, wb, rf) ==
    LET roll == wb + 2              \* MIN_ROLLOVER_WINDOW_SLOTS
        pair == wk + fk
    IN IF b < roll * pair
       THEN LET pairs == Max(1, b \div pair) IN <<pairs, pairs>>
       ELSE LET target == PctOf(b, Clamp(pct, 1, 45)) \div wk
                desired == lanes * roll + span + rf
                cap == PctOf(b, 45) \div wk
                floorWin == Min(desired, Max(cap, roll))
                upper == (b - roll * fk) \div wk
                w == Clamp(Max(target, floorWin), roll, upper)
            IN <<w, Max(1, (b - w * wk) \div fk)>>

GiB == 1048576  \* KiB
MiB == 1024     \* KiB

\* The carve is the code's: four pools the Rust tests assert (src/serve.rs `kv_pool_cap_*`,
\* src/serve/block_cache.rs `kv8_64_gib_window_slots_...`).
ASSUME Carve(64 * GiB, 5120, 1041, 15, 24, 81, 16, 256) = <<1966, 54796>>    \* --kv8, 2026-12-02
ASSUME Carve(56 * GiB, 2640, 545, 15, 32, 81, 16, 256) = <<3336, 91583>>     \* --kv4
ASSUME Carve(240 * MiB, 2640, 545, 15, 2, 21, 16, 256) = <<41, 252>>         \* --kv4, the 45% cap binds
ASSUME Carve(216 * MiB, 10240, 2048, 15, 2, 25, 16, 256) = <<18, 18>>        \* fp16, rollover just unlocked
ASSUME Carve(215 * MiB, 10240, 2048, 15, 2, 25, 16, 256) = <<17, 17>>        \* fp16, sub-rollover pairs
\* The stride ratio is 5 to 1 at every precision, so the 15% share buys the same slot ratio at each
\* (about 1 window slot to 28 full) and half the slots at --kv8 that it buys at --kv4.
ASSUME Carve(64 * GiB, 2640, 545, 15, 24, 81, 16, 256)[1] = 3813

Lanes == Cardinality(Cards)
LaneWin == WinBlocks + 1
Pool == Carve(PoolKiB, WinKiB, FullKiB, WinPct, Lanes, SpanWin, WinBlocks, RetainedFloor)
WinSlots == Pool[1]
FullSlots == Pool[2]

ASSUME
    /\ PoolKiB >= WinKiB + FullKiB
    /\ WinBlocks >= 1 /\ SpanWin >= 0 /\ RetainedFloor >= 0
    /\ Cards # {} /\ IsFiniteSet(Cards)
    /\ FirstBlocks >= 1 /\ TurnBlocks >= 1 /\ MaxTurns >= 1 /\ MaxCancels >= 0
    /\ Bug \in {"none", "keep_superseded", "release_all", "cancel_releases"}
    /\ Pool = <<ExpectWin, ExpectFull>>
    \* The pool covers what each card needs kept: the start it resumes from, and its lane.
    /\ Lanes * (WinBlocks + LaneWin) <= WinSlots
    /\ Lanes * (FirstBlocks + MaxTurns * TurnBlocks) <= FullSlots

VARIABLES
    depth,      \* full blocks of the card's conversation so far
    resident,   \* its chain's full blocks are in the pool (a start or its lane holds them)
    older,      \* retained starts of the card's earlier turns, refreshed together at its last bind
    newest,     \* the start its last completed turn saved is retained
    flying,     \* a turn is in flight
    bound,      \* the turn in flight resumed from a retained start
    lru,        \* start classes, least recently used first: [card, newest]
    begun, cancels,
    evicted,        \* starts evicted for pool pressure
    lost,           \* a waiting card's newest start was evicted for a window slot while full slots were free
    turnLostStart,  \* a completed turn left its card with no start
    cancelLostStart \* a cancelled turn's release took the start the turn had resumed from

vars == <<depth, resident, older, newest, flying, bound, lru, begun, cancels, evicted, lost,
          turnLostStart, cancelLostStart>>

RECURSIVE SumOver(_, _)
SumOver(f, S) == IF S = {} THEN 0 ELSE LET c == CHOOSE x \in S : TRUE IN f[c] + SumOver(f, S \ {c})

\* Slots in use, given the starts (`o`, `n`), the lanes (`fl`) and which chains are resident (`r`).
WinUsedOf(o, n, fl) ==
    SumOver([c \in Cards |-> (o[c] + (IF n[c] THEN 1 ELSE 0)) * WinBlocks + (IF fl[c] THEN LaneWin ELSE 0)], Cards)
FullUsedOf(r) == SumOver([c \in Cards |-> IF r[c] THEN depth[c] ELSE 0], Cards)
WinUsed == WinUsedOf(older, newest, flying)
FullUsed == FullUsedOf(resident)

Without(s, c) == SelectSeq(s, LAMBDA e : e.card # c)

\* Which chains stay resident with starts `s` while card `me` binds: its lane holds its own chain as it was.
ResidentWith(s, me) ==
    [c \in Cards |-> IF c = me THEN resident[c] ELSE flying[c] \/ s.older[c] > 0 \/ s.newest[c]]
WinFreeWith(s) == WinSlots - WinUsedOf(s.older, s.newest, flying)
FullFreeWith(s, me) == FullSlots - FullUsedOf(ResidentWith(s, me))

\* Evict least recently used starts until `needWin` window and `needFull` full slots are free, for the
\* lane of card `me` (bound already, so its chain stays). A waiting card whose last start goes loses its chain.
RECURSIVE Reclaim(_, _, _, _)
Reclaim(s, me, needWin, needFull) ==
    LET winFree == WinFreeWith(s)
        fullFree == FullFreeWith(s, me)
    IN IF (winFree >= needWin /\ fullFree >= needFull) \/ s.lru = << >>
       THEN s
       ELSE LET v == Head(s.lru)
                c == v.card
                o == IF v.newest THEN s.older ELSE [s.older EXCEPT ![c] = @ - 1]
                n == IF v.newest THEN [s.newest EXCEPT ![c] = FALSE] ELSE s.newest
                rest == IF v.newest \/ o[c] = 0 THEN Tail(s.lru) ELSE s.lru
            IN Reclaim([older |-> o, newest |-> n, lru |-> rest, evicted |-> s.evicted + 1,
                        lost |-> s.lost \/ (v.newest /\ ~flying[c] /\ c # me /\ fullFree >= needFull)],
                       me, needWin, needFull)

Init ==
    /\ depth = [c \in Cards |-> 0]
    /\ resident = [c \in Cards |-> FALSE]
    /\ older = [c \in Cards |-> 0]
    /\ newest = [c \in Cards |-> FALSE]
    /\ flying = [c \in Cards |-> FALSE]
    /\ bound = [c \in Cards |-> FALSE]
    /\ lru = << >>
    /\ begun = 0 /\ cancels = 0 /\ evicted = 0
    /\ lost = FALSE /\ turnLostStart = FALSE /\ cancelLostStart = FALSE

\* A card's next request arrives: bind its deepest retained start (refreshing every start of the chain),
\* then take the lane's window slots and the turn's full slots, evicting for them if the pool is short.
\* A card with nothing resident prefills its whole conversation again.
BeginTurn(c) ==
    /\ ~flying[c]
    /\ begun < MaxTurns
    /\ LET had == older[c] + (IF newest[c] THEN 1 ELSE 0)
           grown == (IF depth[c] = 0 THEN FirstBlocks ELSE depth[c]) + TurnBlocks
           needFull == IF resident[c] THEN TurnBlocks ELSE grown
           s == Reclaim([older |-> [older EXCEPT ![c] = had],
                         newest |-> [newest EXCEPT ![c] = FALSE],
                         lru |-> Without(lru, c) \o (IF had > 0 THEN <<[card |-> c, newest |-> FALSE]>> ELSE << >>),
                         evicted |-> evicted, lost |-> lost],
                        c, LaneWin, needFull)
       IN /\ WinFreeWith(s) >= LaneWin /\ FullFreeWith(s, c) >= needFull     \* else the request is deferred
          /\ depth' = [depth EXCEPT ![c] = grown]
          /\ resident' = [ResidentWith(s, c) EXCEPT ![c] = TRUE]
          /\ older' = s.older /\ newest' = s.newest /\ lru' = s.lru
          /\ evicted' = s.evicted /\ lost' = s.lost
          /\ flying' = [flying EXCEPT ![c] = TRUE]
          /\ bound' = [bound EXCEPT ![c] = had > 0]
          /\ begun' = begun + 1
    /\ UNCHANGED <<cancels, turnLostStart, cancelLostStart>>

\* The turn completes: its start is saved from the lane's own window slots, and the lane lets go of the rest.
EndTurn(c) ==
    /\ flying[c]
    /\ LET keepOlder == Bug = "keep_superseded"
           keepNew == Bug # "release_all"
       IN /\ older' = [older EXCEPT ![c] = IF keepOlder THEN @ ELSE 0]
          /\ newest' = [newest EXCEPT ![c] = keepNew]
          /\ lru' = (IF keepOlder THEN lru ELSE Without(lru, c))
                        \o (IF keepNew THEN <<[card |-> c, newest |-> TRUE]>> ELSE << >>)
          /\ resident' = [resident EXCEPT ![c] = older'[c] > 0 \/ keepNew]
          /\ turnLostStart' = (turnLostStart \/ ~(older'[c] > 0 \/ keepNew))
    /\ flying' = [flying EXCEPT ![c] = FALSE]
    /\ bound' = [bound EXCEPT ![c] = FALSE]
    /\ UNCHANGED <<depth, begun, cancels, evicted, lost, cancelLostStart>>

\* The client goes away mid-turn: nothing is saved and nothing is released, so the retry (or an edited
\* last message) resumes where this turn did.
CancelTurn(c) ==
    /\ flying[c]
    /\ cancels < MaxCancels
    /\ older' = [older EXCEPT ![c] = IF Bug = "cancel_releases" THEN 0 ELSE @]
    /\ lru' = IF Bug = "cancel_releases" THEN Without(lru, c) ELSE lru
    /\ resident' = [resident EXCEPT ![c] = older'[c] > 0]
    /\ cancelLostStart' = (cancelLostStart \/ (bound[c] /\ older[c] > 0 /\ older'[c] = 0))
    /\ flying' = [flying EXCEPT ![c] = FALSE]
    /\ bound' = [bound EXCEPT ![c] = FALSE]
    /\ cancels' = cancels + 1
    /\ UNCHANGED <<depth, newest, begun, evicted, lost, turnLostStart>>

Next == \E c \in Cards : BeginTurn(c) \/ EndTurn(c) \/ CancelTurn(c)

Spec == Init /\ [][Next]_vars

\* ---- Invariants ----

TypeOK ==
    /\ depth \in [Cards -> 0..(FirstBlocks + MaxTurns * TurnBlocks)]
    /\ resident \in [Cards -> BOOLEAN]
    /\ older \in [Cards -> 0..MaxTurns]
    /\ newest \in [Cards -> BOOLEAN]
    /\ flying \in [Cards -> BOOLEAN]
    /\ bound \in [Cards -> BOOLEAN]
    /\ lru \in Seq([card : Cards, newest : BOOLEAN])
    /\ begun \in 0..MaxTurns /\ cancels \in 0..MaxCancels /\ evicted \in 0..(2 * MaxTurns)
    /\ lost \in BOOLEAN /\ turnLostStart \in BOOLEAN /\ cancelLostStart \in BOOLEAN

\* Neither class is ever over its carve, and the LRU names exactly the retained starts.
PoolsRespected ==
    /\ WinUsed <= WinSlots
    /\ FullUsed <= FullSlots
    /\ \A c \in Cards :
        /\ (older[c] > 0) = (\E i \in 1..Len(lru) : lru[i] = [card |-> c, newest |-> FALSE])
        /\ newest[c] = (\E i \in 1..Len(lru) : lru[i] = [card |-> c, newest |-> TRUE])
        /\ (flying[c] \/ older[c] > 0 \/ newest[c]) = resident[c]

\* A waiting card pins one start's window slots however many turns it has taken; in flight, the one it
\* resumed from as well.
ChainPinsBounded ==
    \A c \in Cards : older[c] + (IF newest[c] THEN 1 ELSE 0) <= 1

\* While the pool covers every card's kept start and lane, no start is evicted at all.
KeptStartsNeverEvicted == evicted = 0

\* 2026-12-02: no waiting card loses the start it resumes from to a window slot while full slots are free.
WaitingCardKeepsNewestStart == ~lost

\* Releasing earlier starts loses no K/V: a completed turn's card still has its start (and so its chain).
CompletedTurnKeepsItsStart == ~turnLostStart

\* A cancelled turn releases nothing.
CancelledTurnKeepsItsStart == ~cancelLostStart

=============================================================================
