---------------------------- MODULE ApproxStarts ----------------------------
\* TLA+ model of the start index with approximate saved work (src/serve/block_cache.rs: `approx_namespace`,
\* `enter_approx_path`, `bind_deeper_approx_start`, `seal_decode_block`, `retain_turn_end_start`).
\*
\* Starts live in the exact namespace of their auth scope, or (approximate work: a stitched lane, or a
\* reply's decode-written blocks) in the twin of (auth scope, conversation owner). A request binds a start
\* whose prefix matches: exact starts in its own scope and, only with approximate reuse (fast mode) and an
\* owner, approximate starts in its own twin. A lane that bound or made approximate state is approximate: it
\* saves only into its twin and never stitches again.
\*
\* It supersedes KvStitch.tla's "a stitched lane never publishes a start": an approximate lane now publishes,
\* but only into its twin; KvStitch's ExactCacheUncontaminated still holds for the exact index (ExactOnlyExact).
\*
\* Invariants: ExactOnlyExact, ApproxOwned, NoChainedStitch. Reversed witnesses (Bug): "ignore_owner" (the
\* twin forgets the owner), "approx_into_exact" (approximate state saved into the exact index),
\* "exact_mode_approx" (twins consulted in exact mode), "anonymous_approx" (a request with no owner reads a
\* twin), "restitch" (a resumed approximate lane stitches again).

EXTENDS Integers, FiniteSets

CONSTANTS Scopes, Owners, MaxTurns, Bug

ASSUME /\ Scopes \subseteq Nat /\ Scopes # {}
       /\ Owners \subseteq Nat /\ 0 \in Owners
       /\ MaxTurns \in Nat \ {0}
       /\ Bug \in {"none", "ignore_owner", "approx_into_exact", "exact_mode_approx", "anonymous_approx", "restitch"}

Modes == {"fast", "exact"}
Kinds == {"exact", "approx", "none"}

\* An index key: kind "exact" keyed by scope; kind "approx" keyed by (scope, owner).
Key(kind, scope, owner) ==
    IF kind = "exact" THEN [kind |-> "exact", scope |-> scope, owner |-> 0]
    ELSE IF Bug = "ignore_owner" THEN [kind |-> "approx", scope |-> scope, owner |-> 0]
    ELSE [kind |-> "approx", scope |-> scope, owner |-> owner]

Keys == [kind: Kinds, scope: Scopes, owner: Owners]
Starts == [key: Keys, approx: BOOLEAN, scope: Scopes, owner: Owners]   \* scope/owner: who made it
NoStart == [key |-> [kind |-> "none", scope |-> CHOOSE s \in Scopes : TRUE, owner |-> 0], approx |-> FALSE,
            scope |-> CHOOSE s \in Scopes : TRUE, owner |-> 0]

VARIABLES saved, busy, lane, turns

vars == <<saved, busy, lane, turns>>

Lanes == [scope: Scopes, owner: Owners, mode: Modes, start: Starts, stitched: BOOLEAN, approx: BOOLEAN]

TypeOK == saved \subseteq Starts /\ busy \in BOOLEAN /\ lane \in Lanes /\ turns \in 0..MaxTurns

Init ==
    /\ saved = {} /\ busy = FALSE /\ turns = 0
    /\ lane = [scope |-> CHOOSE s \in Scopes : TRUE, owner |-> 0, mode |-> "fast", start |-> NoStart,
               stitched |-> FALSE, approx |-> FALSE]

\* The starts request (scope, owner, mode) may bind.
Visible(scope, owner, mode) ==
    { s \in saved :
        \/ s.key = Key("exact", scope, 0) /\ ~s.approx
        \/ /\ s.key.kind = "approx"
           /\ (mode = "fast" \/ Bug = "exact_mode_approx")
           /\ \/ owner # 0 /\ s.key = Key("approx", scope, owner)
              \/ Bug = "anonymous_approx" /\ owner = 0 /\ s.key.scope = scope }

Admit(scope, owner, mode) ==
    /\ ~busy /\ turns < MaxTurns
    /\ \E s \in Visible(scope, owner, mode) \cup {NoStart} :
         lane' = [scope |-> scope, owner |-> owner, mode |-> mode, start |-> s, stitched |-> FALSE,
                  approx |-> s.approx]
    /\ busy' = TRUE /\ turns' = turns + 1
    /\ UNCHANGED saved

\* The lane stitches: fast mode only, and never once it is approximate.
Stitch ==
    /\ busy /\ lane.mode = "fast"
    /\ (~lane.approx \/ Bug = "restitch")
    /\ lane' = [lane EXCEPT !.stitched = TRUE, !.approx = TRUE]
    /\ UNCHANGED <<saved, busy, turns>>

\* The lane completes a full block of its reply: approximate from here (fast mode with an owner).
DecodeBlock ==
    /\ busy /\ lane.mode = "fast" /\ lane.owner # 0
    /\ lane' = [lane EXCEPT !.approx = TRUE]
    /\ UNCHANGED <<saved, busy, turns>>

\* Exact state saves into the exact index; approximate state only into its twin, and only in fast mode
\* with an owner (otherwise nothing).
Save ==
    /\ busy
    /\ saved' = saved \cup
         IF ~lane.approx
         THEN {[key |-> Key("exact", lane.scope, 0), approx |-> FALSE, scope |-> lane.scope, owner |-> lane.owner]}
         ELSE IF Bug = "approx_into_exact"
         THEN {[key |-> Key("exact", lane.scope, 0), approx |-> TRUE, scope |-> lane.scope, owner |-> lane.owner]}
         ELSE IF lane.mode = "fast" /\ lane.owner # 0
         THEN {[key |-> Key("approx", lane.scope, lane.owner), approx |-> TRUE, scope |-> lane.scope,
                owner |-> lane.owner]}
         ELSE {}
    /\ UNCHANGED <<busy, lane, turns>>

Release == busy /\ busy' = FALSE /\ UNCHANGED <<saved, lane, turns>>

Next ==
    \/ \E sc \in Scopes, ow \in Owners, m \in Modes : Admit(sc, ow, m)
    \/ Stitch \/ DecodeBlock \/ Save \/ Release

Spec == Init /\ [][Next]_vars

\* An exact-index start always holds exact state.
ExactOnlyExact == \A s \in saved : s.key.kind = "exact" => ~s.approx

\* A bound approximate start was made by this conversation in this auth scope, and is bound in fast mode by
\* a request that named its conversation.
ApproxOwned ==
    busy /\ lane.start.approx =>
        /\ lane.start.scope = lane.scope /\ lane.start.owner = lane.owner
        /\ lane.mode = "fast"
        /\ lane.owner # 0

\* A lane that resumed approximate state never stitches again.
NoChainedStitch == busy /\ lane.start.approx => ~lane.stitched

=============================================================================
