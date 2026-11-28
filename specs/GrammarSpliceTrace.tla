------------------------- MODULE GrammarSpliceTrace -------------------------
\* Replays the walks `json_grammar::forced_tests::grammar_splice_trace` records from
\* `json_grammar::accept_run` (GrammarSpliceTraceData.tla, kept current by the unit test
\* `committed_grammar_splice_trace_is_what_accept_run_does`) against GrammarSplice.tla:
\* every recorded span must be a `Round` of the model, and every state must keep `Matches`
\* and `DrawsAligned`.
EXTENDS GrammarSplice, GrammarSpliceTraceData

VARIABLES trace, at

Rounds == Traces[trace].rounds

ReplayInit ==
    /\ trace \in 1..Len(Traces)
    /\ at = 1
    /\ pick = Traces[trace].pick
    /\ out = <<>>
    /\ draws = 0

ReplayNext ==
    /\ at <= Len(Rounds)
    /\ out' = Rounds[at].out
    /\ draws' = Rounds[at].draws
    /\ at' = at + 1
    /\ UNCHANGED <<trace, pick>>

Replay == ReplayInit /\ [][ReplayNext]_<<vars, trace, at>>

InitConforms == (at = 1) => Init

StepConforms == (at' = at + 1) => Round(Rounds[at].draft)

ActionConforms == [][StepConforms]_<<vars, trace, at>>

\* Every walk reaches the budget, so no recorded span was dropped.
Complete == (at > Len(Rounds)) => Len(out) = N
=============================================================================
