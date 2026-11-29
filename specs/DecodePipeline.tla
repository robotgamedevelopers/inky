---------------------------- MODULE DecodePipeline ----------------------------
\* Two decode steps in flight (src/serve/pipeline.rs DecodePipeline, driven by the
\* decode step in src/serve.rs; opt-in `inky serve --pipeline-depth 2`).
\*
\* The host encodes and commits step t+1 while step t runs on the GPU. A lane may be
\* in t+1 only if it was in t and its next input token is written by the GPU: step t
\* samples on the GPU (Gumbel-max, greedy) into the lane's token buffer, and t+1's
\* first kernel reads it there. The host never needs t's results to encode t+1. A
\* lane drawn on the host (CPU or GPU top-k sampling, a tool-call grammar, a thinking
\* budget about to force a token) reads the shared logits scratch after its step, so
\* nothing may be committed behind that step; prefill (admission) reads it too. Those
\* end the lookahead: the pipeline drains back to one step in flight, then to none.
\*
\* Each step's host-written descriptors live in one of `Regions` decode regions; the
\* lookahead takes the next one. When the host learns that a lane stopped at step t
\* (stop token, max tokens, client gone), the lane's slot in t+1 is discarded: its
\* token is never emitted, and the lane is released only after every step that
\* writes its K/V and state has run (release zeroes the state and frees its blocks,
\* which are zeroed before reuse), so no write of a discarded step survives into the
\* slot's next occupant.
\*
\* Tokens are abstract: a lane's k-th token is right when its step's input was right
\* (fed by the previous GPU sample, or written by the host) and its slot held only its
\* own writes, and, for a host-drawn token, the scratch still held that step's output.
\* `len[j]` is the number of tokens job j emits when run alone, the last one its stop.
\*
\* Reversed witnesses (each fails the named invariant):
\*   Bug = "nodiscard":     a lookahead slot of a stopped lane is emitted   -> NoEmitPastStop
\*   Bug = "earlyrelease":  release a stopped lane while a step that
\*                          writes its slot is still queued                 -> NoStaleWrite
\*   Bug = "cpulook":       look ahead behind a step whose tokens the host
\*                          draws (and with host-drawn lanes)              -> EmitExact
\*   Bug = "admitnodrain":  admit and prefill while steps are in flight (and
\*                          take the lookahead's lanes from every running
\*                          lane): a step behind a prefill overwrites the
\*                          scratch its first token is drawn from         -> EmitExact
\*   Bug = "oneregion":     the lookahead reuses its predecessor's region   -> NoWriteRace
\*   Depth = 3, Regions = 2: a third step reuses an in-flight region        -> NoWriteRace
EXTENDS Naturals, Sequences, FiniteSets

CONSTANTS Jobs, Slots, MaxLen, Depth, Regions, Bug
ASSUME /\ Jobs # {} /\ Slots # {} /\ MaxLen \in 1..4 /\ Depth \in 1..3 /\ Regions \in 1..3
       /\ Bug \in {"none", "nodiscard", "earlyrelease", "cpulook", "admitnodrain", "oneregion"}

Phases == {"wait", "pre", "run", "ret", "rel"}
NoSlot == 0
PreRegion == Regions   \* prefill uses the batch arena, never a decode region

VARIABLES len,      \* [Jobs -> 1..MaxLen], fixed: tokens the job emits alone
          cpu,      \* SUBSET Jobs, fixed: jobs whose tokens the host draws
          slotOf,   \* [Jobs -> Slots \cup {NoSlot}]: the slot a job was admitted into
          ph,       \* [Jobs -> Phases]
          emitted,  \* [Jobs -> Nat]
          bad,      \* SUBSET Jobs: jobs that emitted a token unlike their solo run
          dirty,    \* [Slots -> SUBSET Jobs]: whose writes the slot's K/V and state hold
          q,        \* Seq of steps, in commit order (the GPU queue, then host processing)
          lg,       \* id of the last step the GPU ran (owner of the logits scratch)
          race,     \* the host wrote a region a queued, unfinished step reads
          nextId
vars == <<len, cpu, slotOf, ph, emitted, bad, dirty, q, lg, race, nextId>>

Step(id, kind, lanes, ok, region, reads) ==
    [id |-> id, kind |-> kind, lanes |-> lanes, ok |-> ok, res |-> {}, drop |-> {},
     region |-> region, reads |-> reads, done |-> FALSE]

InQueue(j) == {k \in 1..Len(q) : j \in q[k].lanes}
Running == {j \in Jobs : ph[j] = "run"}
Idle(j) == InQueue(j) = {}
Free(s) == \A j \in Jobs : slotOf[j] = s => ph[j] \in {"wait", "rel"}

Init == /\ len \in [Jobs -> 1..MaxLen]
        /\ cpu \in SUBSET Jobs
        /\ slotOf = [j \in Jobs |-> NoSlot]
        /\ ph = [j \in Jobs |-> "wait"]
        /\ emitted = [j \in Jobs |-> 0]
        /\ bad = {}
        /\ dirty = [s \in Slots |-> {}]
        /\ q = <<>>
        /\ lg = 0
        /\ race = FALSE
        /\ nextId = 1

\* The scheduler admits a queued job into a free slot: only when nothing is in flight.
Admit(j, s) == /\ ph[j] = "wait" /\ Free(s)
               /\ (q = <<>> \/ Bug = "admitnodrain")
               /\ slotOf' = [slotOf EXCEPT ![j] = s]
               /\ ph' = [ph EXCEPT ![j] = "pre"]
               /\ UNCHANGED <<len, cpu, emitted, bad, dirty, q, lg, race, nextId>>

\* Prefill; its first token is drawn by the host from the logits scratch.
EncPrefill(j) == /\ ph[j] = "pre" /\ Idle(j)
                 /\ (q = <<>> \/ (Bug = "admitnodrain" /\ Len(q) < Depth))
                 /\ q' = Append(q, Step(nextId, "pre", {j}, {j}, PreRegion, TRUE))
                 /\ nextId' = nextId + 1
                 /\ UNCHANGED <<len, cpu, slotOf, ph, emitted, bad, dirty, lg, race>>

\* An ordinary decode step: nothing in flight, the host writes every input token.
EncDecode(L) == /\ q = <<>> /\ L # {} /\ L \subseteq Running
                /\ q' = Append(q, Step(nextId, "dec", L, L, 0, L \cap cpu # {}))
                /\ nextId' = nextId + 1
                /\ UNCHANGED <<len, cpu, slotOf, ph, emitted, bad, dirty, lg, race>>

LastDec == LET ks == {k \in 1..Len(q) : q[k].kind = "dec"}
           IN IF ks = {} THEN 0 ELSE CHOOSE k \in ks : \A k2 \in ks : k2 <= k

\* The lookahead: commit step t+1 while step t (the newest queued step) is unfinished.
\* Its lanes came from t, were not stopped there, and are GPU-sampled, so their
\* inputs are the tokens t writes to their token buffers on the GPU.
EncAhead(L) ==
    /\ Depth > 1 /\ Len(q) \in 1..(Depth - 1)
    /\ LET P == IF Bug = "admitnodrain" THEN q[IF LastDec = 0 THEN Len(q) ELSE LastDec] ELSE q[Len(q)]
           pool == IF Bug = "admitnodrain" THEN Running ELSE (P.lanes \ P.drop) \cap Running
           r == IF Bug = "oneregion" THEN P.region ELSE (P.region + 1) % Regions
       IN /\ P.kind = "dec"
          /\ (~P.reads \/ Bug = "cpulook")
          /\ L # {} /\ L \subseteq pool
          /\ (L \cap cpu = {} \/ Bug = "cpulook")
          /\ q' = Append(q, Step(nextId, "dec", L, {j \in L : j \in P.lanes /\ j \notin cpu}, r, L \cap cpu # {}))
          /\ race' = (race \/ \E k \in 1..Len(q) : q[k].region = r /\ ~q[k].done)
    /\ nextId' = nextId + 1
    /\ UNCHANGED <<len, cpu, slotOf, ph, emitted, bad, dirty, lg>>

\* The GPU runs the oldest unfinished step: each lane's K/V and state go to its slot.
FirstUndone == CHOOSE k \in 1..Len(q) : ~q[k].done /\ \A k2 \in 1..(k - 1) : q[k2].done
Gpu == /\ \E k \in 1..Len(q) : ~q[k].done
       /\ LET k == FirstUndone
              S == q[k]
              right == {j \in S.ok : dirty[slotOf[j]] \subseteq {j}}
          IN /\ q' = [q EXCEPT ![k].done = TRUE, ![k].res = right]
             /\ dirty' = [s \in Slots |-> dirty[s] \cup {j \in S.lanes : slotOf[j] = s}]
             /\ lg' = S.id
       /\ UNCHANGED <<len, cpu, slotOf, ph, emitted, bad, race, nextId>>

\* The host waits for the oldest step and handles its tokens: emit, and on a stop retire
\* the lane and discard its slots in the later queued steps.
Complete == /\ q # <<>> /\ q[1].done
            /\ LET S == q[1]
                   live == S.lanes \ S.drop
                   host(j) == S.kind = "pre" \/ j \in cpu
                   right(j) == j \in S.res /\ (host(j) => lg = S.id)
                   stopped == {j \in live : emitted[j] + 1 >= len[j]}
                   gone == IF Bug = "nodiscard" THEN {} ELSE stopped
               IN /\ emitted' = [j \in Jobs |-> IF j \in live THEN emitted[j] + 1 ELSE emitted[j]]
                  /\ bad' = bad \cup {j \in live : ~right(j)}
                  /\ ph' = [j \in Jobs |-> IF j \in stopped THEN "ret"
                                           ELSE IF j \in live /\ ph[j] = "pre" THEN "run" ELSE ph[j]]
                  /\ q' = [k \in 1..(Len(q) - 1) |-> [q[k + 1] EXCEPT !.drop = @ \cup (gone \cap q[k + 1].lanes)]]
            /\ UNCHANGED <<len, cpu, slotOf, dirty, lg, race, nextId>>

\* Release a retired lane: zero its state and free its blocks (zeroed before reuse).
Release(j) == /\ ph[j] = "ret"
              /\ (\A k \in InQueue(j) : q[k].done) \/ Bug = "earlyrelease"
              /\ ph' = [ph EXCEPT ![j] = "rel"]
              /\ dirty' = [dirty EXCEPT ![slotOf[j]] = {}]
              /\ UNCHANGED <<len, cpu, slotOf, emitted, bad, q, lg, race, nextId>>

Terminal == /\ \A j \in Jobs : ph[j] = "rel"
            /\ UNCHANGED vars

Next == \/ \E j \in Jobs, s \in Slots : Admit(j, s)
        \/ \E j \in Jobs : EncPrefill(j)
        \/ \E L \in SUBSET Jobs : EncDecode(L) \/ EncAhead(L)
        \/ Gpu
        \/ Complete
        \/ \E j \in Jobs : Release(j)
        \/ Terminal
Spec == Init /\ [][Next]_vars

TypeOK == /\ len \in [Jobs -> 1..MaxLen] /\ cpu \subseteq Jobs
          /\ slotOf \in [Jobs -> Slots \cup {NoSlot}] /\ ph \in [Jobs -> Phases]
          /\ emitted \in [Jobs -> Nat] /\ bad \subseteq Jobs
          /\ dirty \in [Slots -> SUBSET Jobs] /\ race \in BOOLEAN
\* every emitted token is the token the job emits alone
EmitExact == bad = {}
\* no lane emits past its stop (the discarded lookahead token is never sent)
NoEmitPastStop == \A j \in Jobs : emitted[j] <= len[j]
\* a released job emitted exactly its solo stream
ReleasedComplete == \A j \in Jobs : ph[j] = "rel" => emitted[j] = len[j]
\* no K/V or state write of another (discarded, released) job survives in a live slot
NoStaleWrite == \A j \in Jobs : ph[j] \in {"pre", "run", "ret"} => dirty[slotOf[j]] \subseteq {j}
\* the host never writes descriptors a queued, unfinished step may still read
NoWriteRace == ~race
DepthBound == Len(q) <= Depth
\* Vacuity probes, expected to FAIL (DecodePipelineReach*.cfg): the lookahead and the discard happen.
NeverAhead == Len(q) <= 1
NeverDiscards == \A k \in 1..Len(q) : q[k].drop = {}
=============================================================================
