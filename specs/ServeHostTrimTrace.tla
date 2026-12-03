--------------------------- MODULE ServeHostTrimTrace ---------------------------
EXTENDS Integers, FiniteSets, ServeHostTrimTraceData

VARIABLE trimmed
Init == trimmed = FALSE
Next == ~trimmed /\ trimmed' = TRUE

\* Each pair is <<actual slot refs, references counted from all retained starts>>.
\* Every entry is live in this fixture. An unpinned start needs at least one
\* slot with no external owner to qualify for host trimming.
Eligible == {r \in Before : r.pins = 0 /\ (\E p \in r.refs : p[1] = p[2])}
External == {r \in Before : r.pins = 0 /\ (\A p \in r.refs : p[1] > p[2])}
Pinned == {r \in Before : r.pins > 0}
AllIds == {r.id : r \in Before}
\* The host-byte cross-products fit TLC's integers in this fixture; the pool
\* cross-products do not. Euclidean division compares those fractions exactly.
RECURSIVE Less(_,_,_,_)
Less(a,b,c,d) ==
    IF a \div b # c \div d THEN a \div b < c \div d
    ELSE IF a % b = 0 \/ c % d = 0 THEN a % b = 0 /\ c % d # 0
    ELSE Less(d,c % d,b,a % b)

HostTrimSelection ==
    ~trimmed \/
    /\ Cardinality(Before) = 4 /\ Cardinality(Eligible) = 2
    /\ Cardinality(External) = 1 /\ Cardinality(Pinned) = 1
    /\ \A r \in Before : r.bytes = r.host /\ r.live = (r.pins > 0) /\ r.recent
    /\ \A r \in External \cup Pinned : r.saved = 0
    /\ AllIds \ Survivors = {Selected} /\ BytesAfter <= Cap
    /\ \E lost, kept \in Eligible :
         /\ lost.id = Selected /\ kept.id \in Survivors /\ lost.saved > 0
         /\ Less(lost.saved,lost.host,kept.saved,kept.host)
         /\ Less(kept.saved,kept.host + kept.slots,lost.saved,lost.host + lost.slots)
=============================================================================
