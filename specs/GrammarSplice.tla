---------------------------- MODULE GrammarSplice ----------------------------
\* Grammar-forced tool-call runs decoded in one span (`json_grammar::accept_run`,
\* `serve::Active::accept_forced_rows`, t-later-grammar-fastforward).
\*
\* A lane drafts the tokens the tool-call grammar forces (`ToolCallGrammar::forced_draft`)
\* and runs one span over `pending, draft..`. Row r of the span is the model after
\* `out ++ draft[1..r]`. Each row is sampled as one-token decoding samples it, with one
\* sampler draw per sampled row, and the run ends at the first committed token that differs
\* from its draft token (or the budget). The claim: whatever the draft, the committed
\* tokens are the ones one-token decoding commits, and the sampler is at the same draw.
\*
\* The model is an oracle `pick[<<len, last, parity>>]`: the token one-token decoding
\* samples after a prefix of length `len` ending in `last` (0 for the empty prefix) when the
\* sampler has made an even or odd number of draws. Tokens 1, 2, 3 spell "a", "b", "ab", so
\* draft <<1, 2>> spells what a model choosing 3 spells, with different tokens.
\*
\* Reversed witnesses (`Bug`), each violating `Matches`:
\*   "blind"  commit the draft without sampling: the grammar forces the bytes, not the tokens.
\*   "norng"  a row that confirms its draft token consumes no draw (skipping "forced" draws).
\*   "stale"  keep reading rows after a mismatch: rows computed from the draft's prefix.
\*
\* Coverage: the exhaustive configs (GrammarSplice*.cfg) are N = 2, K = 1. The model has no
\* early end (stop token, GPU-sampled next row) and no row whose sampling fails (`Err`); those
\* are covered by src/serve/tests/forced_run.rs, and the N = 3, K = 2 trace
\* (GrammarSpliceTrace.cfg) replays longer drafts recorded from the code. The model also
\* assumes a span's rows equal one-token decode rows; see `Active::accept_forced_rows`.

EXTENDS Integers, Sequences, TLC

CONSTANTS
    N,      \* Tokens one reply decodes (the budget)
    K,      \* Most draft tokens in one span
    Bug     \* "none" | "blind" | "norng" | "stale"

ASSUME N >= 1 /\ K >= 1 /\ Bug \in {"none", "blind", "norng", "stale"}

Toks == {1, 2, 3}
Last(s) == IF s = <<>> THEN 0 ELSE s[Len(s)]
Ctx == {<<0, 0, p>> : p \in 0..1} \cup {<<l, t, p>> : l \in 1..(N - 1), t \in Toks, p \in 0..1}
Drafts(m) == UNION {[1..n -> Toks] : n \in 0..m}

VARIABLES pick, out, draws
vars == <<pick, out, draws>>

Sample(prefix, d) == pick[<<Len(prefix), Last(prefix), d % 2>>]

\* One-token decoding: one row and one draw per token.
RECURSIVE StepFrom(_, _)
StepFrom(s, d) == IF Len(s) = N THEN s ELSE StepFrom(Append(s, Sample(s, d)), d + 1)
Stepwise == StepFrom(<<>>, 0)

\* The span's rows from row r: returns <<committed tokens, draws after them>>.
RECURSIVE Span(_, _, _, _, _)
Span(base, em, d, draft, r) ==
    LET input == IF Bug = "stale" THEN base \o SubSeq(draft, 1, r) ELSE base \o em
        tok   == IF Bug = "blind" /\ r < Len(draft) THEN draft[r + 1] ELSE Sample(input, d)
        hit   == r < Len(draft) /\ tok = draft[r + 1]
        d2    == IF Bug = "blind" \/ (Bug = "norng" /\ hit) THEN d ELSE d + 1
        em2   == Append(em, tok)
    IN IF r = Len(draft) \/ (~hit /\ Bug # "stale")
       THEN <<em2, d2>>
       ELSE Span(base, em2, d2, draft, r + 1)

Init ==
    /\ pick \in [Ctx -> Toks]
    /\ out = <<>>
    /\ draws = 0

\* One span: at most K draft tokens, and at most the budget's rows.
Round(draft) ==
    /\ Len(out) < N
    /\ Len(draft) <= K
    /\ Len(out) + Len(draft) < N
    /\ LET res == Span(out, <<>>, draws, draft, 0)
       IN /\ out' = out \o res[1]
          /\ draws' = res[2]
    /\ UNCHANGED pick

Done == Len(out) = N /\ UNCHANGED vars

Next == (\E draft \in Drafts(K) : Round(draft)) \/ Done

Spec == Init /\ [][Next]_vars

TypeOK ==
    /\ out \in Seq(Toks)
    /\ Len(out) <= N
    /\ draws \in Nat

\* What the span committed is what one-token decoding commits, token for token.
Matches == out = SubSeq(Stepwise, 1, Len(out))

\* The sampler made one draw per committed token, as one-token decoding does.
DrawsAligned == draws = Len(out)
=============================================================================
