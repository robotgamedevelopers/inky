---- MODULE ServeCheckpointSpan_TTrace_1796396239 ----
EXTENDS Sequences, TLCExt, Toolbox, Naturals, TLC, ServeCheckpointSpan

_expression ==
    LET ServeCheckpointSpan_TEExpression == INSTANCE ServeCheckpointSpan_TEExpression
    IN ServeCheckpointSpan_TEExpression!expression
----

_trace ==
    LET ServeCheckpointSpan_TETrace == INSTANCE ServeCheckpointSpan_TETrace
    IN ServeCheckpointSpan_TETrace!trace
----

_inv ==
    ~(
        TLCGet("level") = Len(_TETrace)
        /\
        waste = (TRUE)
        /\
        rest = (<<0, 0>>)
        /\
        pos = (<<3, 0>>)
        /\
        endp = (<<3, 3>>)
        /\
        crossed = (0)
        /\
        starts = ({[lane |-> 1, at |-> 2, st |-> 2]})
        /\
        spare = (<<0, -1>>)
    )
----

_init ==
    /\ pos = _TETrace[1].pos
    /\ crossed = _TETrace[1].crossed
    /\ starts = _TETrace[1].starts
    /\ rest = _TETrace[1].rest
    /\ endp = _TETrace[1].endp
    /\ spare = _TETrace[1].spare
    /\ waste = _TETrace[1].waste
----

_next ==
    /\ \E i,j \in DOMAIN _TETrace:
        /\ \/ /\ j = i + 1
              /\ i = TLCGet("level")
        /\ pos  = _TETrace[i].pos
        /\ pos' = _TETrace[j].pos
        /\ crossed  = _TETrace[i].crossed
        /\ crossed' = _TETrace[j].crossed
        /\ starts  = _TETrace[i].starts
        /\ starts' = _TETrace[j].starts
        /\ rest  = _TETrace[i].rest
        /\ rest' = _TETrace[j].rest
        /\ endp  = _TETrace[i].endp
        /\ endp' = _TETrace[j].endp
        /\ spare  = _TETrace[i].spare
        /\ spare' = _TETrace[j].spare
        /\ waste  = _TETrace[i].waste
        /\ waste' = _TETrace[j].waste

\* Uncomment the ASSUME below to write the states of the error trace
\* to the given file in Json format. Note that you can pass any tuple
\* to `JsonSerialize`. For example, a sub-sequence of _TETrace.
    \* ASSUME
    \*     LET J == INSTANCE Json
    \*         IN J!JsonSerialize("ServeCheckpointSpan_TTrace_1796396239.json", _TETrace)

=============================================================================

 Note that you can extract this module `ServeCheckpointSpan_TEExpression`
  to a dedicated file to reuse `expression` (the module in the 
  dedicated `ServeCheckpointSpan_TEExpression.tla` file takes precedence 
  over the module `ServeCheckpointSpan_TEExpression` below).

---- MODULE ServeCheckpointSpan_TEExpression ----
EXTENDS Sequences, TLCExt, Toolbox, Naturals, TLC, ServeCheckpointSpan

expression == 
    [
        \* To hide variables of the `ServeCheckpointSpan` spec from the error trace,
        \* remove the variables below.  The trace will be written in the order
        \* of the fields of this record.
        pos |-> pos
        ,crossed |-> crossed
        ,starts |-> starts
        ,rest |-> rest
        ,endp |-> endp
        ,spare |-> spare
        ,waste |-> waste
        
        \* Put additional constant-, state-, and action-level expressions here:
        \* ,_stateNumber |-> _TEPosition
        \* ,_posUnchanged |-> pos = pos'
        
        \* Format the `pos` variable as Json value.
        \* ,_posJson |->
        \*     LET J == INSTANCE Json
        \*     IN J!ToJson(pos)
        
        \* Lastly, you may build expressions over arbitrary sets of states by
        \* leveraging the _TETrace operator.  For example, this is how to
        \* count the number of times a spec variable changed up to the current
        \* state in the trace.
        \* ,_posModCount |->
        \*     LET F[s \in DOMAIN _TETrace] ==
        \*         IF s = 1 THEN 0
        \*         ELSE IF _TETrace[s].pos # _TETrace[s-1].pos
        \*             THEN 1 + F[s-1] ELSE F[s-1]
        \*     IN F[_TEPosition - 1]
    ]

=============================================================================



Parsing and semantic processing can take forever if the trace below is long.
 In this case, it is advised to uncomment the module below to deserialize the
 trace from a generated binary file.

\*
\*---- MODULE ServeCheckpointSpan_TETrace ----
\*EXTENDS IOUtils, TLC, ServeCheckpointSpan
\*
\*trace == IODeserialize("ServeCheckpointSpan_TTrace_1796396239.bin", TRUE)
\*
\*=============================================================================
\*

---- MODULE ServeCheckpointSpan_TETrace ----
EXTENDS TLC, ServeCheckpointSpan

trace == 
    <<
    ([waste |-> FALSE,rest |-> <<0, 0>>,pos |-> <<0, 0>>,endp |-> <<3, 3>>,crossed |-> 0,starts |-> {},spare |-> <<-1, -1>>]),
    ([waste |-> FALSE,rest |-> <<0, 0>>,pos |-> <<2, 0>>,endp |-> <<3, 3>>,crossed |-> 0,starts |-> {[lane |-> 1, at |-> 2, st |-> 2]},spare |-> <<1, -1>>]),
    ([waste |-> TRUE,rest |-> <<0, 0>>,pos |-> <<3, 0>>,endp |-> <<3, 3>>,crossed |-> 0,starts |-> {[lane |-> 1, at |-> 2, st |-> 2]},spare |-> <<0, -1>>])
    >>
----


=============================================================================

---- CONFIG ServeCheckpointSpan_TTrace_1796396239 ----
CONSTANTS
    Lanes = { 1 , 2 }
    Block = 2
    Every = 4
    Ends = { 3 , 5 , 9 }
    Restores = { 0 , 2 }
    Budget = 5
    Through = FALSE
    Bug = "none"

INVARIANT
    _inv

CHECK_DEADLOCK
    \* CHECK_DEADLOCK off because of PROPERTY or INVARIANT above.
    FALSE

INIT
    _init

NEXT
    _next

CONSTANT
    _TETrace <- _trace

ALIAS
    _expression
=============================================================================
\* Generated on Fri Dec 04 09:57:20 EST 2026