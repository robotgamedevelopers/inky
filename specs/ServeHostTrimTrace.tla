--------------------------- MODULE ServeHostTrimTrace ---------------------------
EXTENDS Integers, FiniteSets, ServeHostTrimTraceData

VARIABLE trimmed
Init == trimmed = FALSE
Next == ~trimmed /\ trimmed' = TRUE

\* Each pair in `refs` is <<actual slot refs, references counted from all retained starts>>.
\* Every start can be trimmed (the trim bounds host bytes strictly); a start a live lane
\* pins ranks last, so with an idle start resident the trim takes an idle one.
Idle == {r \in Before : r.pins = 0}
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
    /\ Cardinality(Before) = 3 /\ Cardinality(Idle) = 2 /\ Cardinality(Pinned) = 1
    /\ \A r \in Before : r.bytes = r.host /\ r.live = (r.pins > 0) /\ r.recent
    /\ \A r \in Pinned : r.saved = 0
    /\ AllIds \ Survivors = {Selected} /\ BytesAfter <= Cap
    /\ \E lost, kept \in Idle :
         /\ lost.id = Selected /\ kept.id \in Survivors /\ lost.saved > 0
         /\ Less(lost.saved,lost.host,kept.saved,kept.host)
         /\ Less(kept.saved,kept.host + kept.slots,lost.saved,lost.host + lost.slots)
=============================================================================
