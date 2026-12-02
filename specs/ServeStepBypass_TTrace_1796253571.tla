---- MODULE ServeStepBypass_TTrace_1796253571 ----
EXTENDS Sequences, TLCExt, Toolbox, Naturals, TLC, ServeStepBypass

_expression ==
    LET ServeStepBypass_TEExpression == INSTANCE ServeStepBypass_TEExpression
    IN ServeStepBypass_TEExpression!expression
----

_trace ==
    LET ServeStepBypass_TETrace == INSTANCE ServeStepBypass_TETrace
    IN ServeStepBypass_TETrace!trace
----

_inv ==
    ~(
        TLCGet("level") = Len(_TETrace)
        /\
        phase = ("env")
        /\
        wait = (<<0, 0, 0, 2>>)
        /\
        ghost = (<<0, 0, 0, 3>>)
        /\
        served = (<<TRUE, FALSE, FALSE, FALSE>>)
        /\
        run = (<<TRUE, FALSE, FALSE, TRUE>>)
        /\
        cls = (<<"decode", "idle", "idle", "prefill">>)
    )
----

_init ==
    /\ run = _TETrace[1].run
    /\ cls = _TETrace[1].cls
    /\ ghost = _TETrace[1].ghost
    /\ wait = _TETrace[1].wait
    /\ phase = _TETrace[1].phase
    /\ served = _TETrace[1].served
----

_next ==
    /\ \E i,j \in DOMAIN _TETrace:
        /\ \/ /\ j = i + 1
              /\ i = TLCGet("level")
        /\ run  = _TETrace[i].run
        /\ run' = _TETrace[j].run
        /\ cls  = _TETrace[i].cls
        /\ cls' = _TETrace[j].cls
        /\ ghost  = _TETrace[i].ghost
        /\ ghost' = _TETrace[j].ghost
        /\ wait  = _TETrace[i].wait
        /\ wait' = _TETrace[j].wait
        /\ phase  = _TETrace[i].phase
        /\ phase' = _TETrace[j].phase
        /\ served  = _TETrace[i].served
        /\ served' = _TETrace[j].served

\* Uncomment the ASSUME below to write the states of the error trace
\* to the given file in Json format. Note that you can pass any tuple
\* to `JsonSerialize`. For example, a sub-sequence of _TETrace.
    \* ASSUME
    \*     LET J == INSTANCE Json
    \*         IN J!JsonSerialize("ServeStepBypass_TTrace_1796253571.json", _TETrace)

=============================================================================

 Note that you can extract this module `ServeStepBypass_TEExpression`
  to a dedicated file to reuse `expression` (the module in the 
  dedicated `ServeStepBypass_TEExpression.tla` file takes precedence 
  over the module `ServeStepBypass_TEExpression` below).

---- MODULE ServeStepBypass_TEExpression ----
EXTENDS Sequences, TLCExt, Toolbox, Naturals, TLC, ServeStepBypass

expression == 
    [
        \* To hide variables of the `ServeStepBypass` spec from the error trace,
        \* remove the variables below.  The trace will be written in the order
        \* of the fields of this record.
        run |-> run
        ,cls |-> cls
        ,ghost |-> ghost
        ,wait |-> wait
        ,phase |-> phase
        ,served |-> served
        
        \* Put additional constant-, state-, and action-level expressions here:
        \* ,_stateNumber |-> _TEPosition
        \* ,_runUnchanged |-> run = run'
        
        \* Format the `run` variable as Json value.
        \* ,_runJson |->
        \*     LET J == INSTANCE Json
        \*     IN J!ToJson(run)
        
        \* Lastly, you may build expressions over arbitrary sets of states by
        \* leveraging the _TETrace operator.  For example, this is how to
        \* count the number of times a spec variable changed up to the current
        \* state in the trace.
        \* ,_runModCount |->
        \*     LET F[s \in DOMAIN _TETrace] ==
        \*         IF s = 1 THEN 0
        \*         ELSE IF _TETrace[s].run # _TETrace[s-1].run
        \*             THEN 1 + F[s-1] ELSE F[s-1]
        \*     IN F[_TEPosition - 1]
    ]

=============================================================================



Parsing and semantic processing can take forever if the trace below is long.
 In this case, it is advised to uncomment the module below to deserialize the
 trace from a generated binary file.

\*
\*---- MODULE ServeStepBypass_TETrace ----
\*EXTENDS IOUtils, TLC, ServeStepBypass
\*
\*trace == IODeserialize("ServeStepBypass_TTrace_1796253571.bin", TRUE)
\*
\*=============================================================================
\*

---- MODULE ServeStepBypass_TETrace ----
EXTENDS TLC, ServeStepBypass

trace == 
    <<
    ([phase |-> "env",wait |-> <<0, 0, 0, 0>>,ghost |-> <<0, 0, 0, 0>>,served |-> <<FALSE, FALSE, FALSE, FALSE>>,run |-> <<FALSE, FALSE, FALSE, FALSE>>,cls |-> <<"idle", "idle", "idle", "idle">>]),
    ([phase |-> "plan",wait |-> <<0, 0, 0, 0>>,ghost |-> <<0, 0, 0, 0>>,served |-> <<FALSE, FALSE, FALSE, FALSE>>,run |-> <<TRUE, TRUE, TRUE, TRUE>>,cls |-> <<"decode", "prefill", "prefill", "prefill">>]),
    ([phase |-> "env",wait |-> <<1, 0, 1, 1>>,ghost |-> <<1, 0, 1, 1>>,served |-> <<FALSE, TRUE, FALSE, FALSE>>,run |-> <<TRUE, TRUE, TRUE, TRUE>>,cls |-> <<"decode", "prefill", "prefill", "prefill">>]),
    ([phase |-> "plan",wait |-> <<1, 0, 1, 1>>,ghost |-> <<1, 0, 1, 1>>,served |-> <<FALSE, FALSE, FALSE, FALSE>>,run |-> <<TRUE, FALSE, TRUE, TRUE>>,cls |-> <<"decode", "idle", "prefill", "prefill">>]),
    ([phase |-> "env",wait |-> <<2, 0, 0, 2>>,ghost |-> <<2, 0, 0, 2>>,served |-> <<FALSE, FALSE, TRUE, FALSE>>,run |-> <<TRUE, FALSE, TRUE, TRUE>>,cls |-> <<"decode", "idle", "prefill", "prefill">>]),
    ([phase |-> "plan",wait |-> <<2, 0, 0, 2>>,ghost |-> <<2, 0, 0, 2>>,served |-> <<FALSE, FALSE, FALSE, FALSE>>,run |-> <<TRUE, FALSE, FALSE, TRUE>>,cls |-> <<"decode", "idle", "idle", "prefill">>]),
    ([phase |-> "env",wait |-> <<0, 0, 0, 2>>,ghost |-> <<0, 0, 0, 3>>,served |-> <<TRUE, FALSE, FALSE, FALSE>>,run |-> <<TRUE, FALSE, FALSE, TRUE>>,cls |-> <<"decode", "idle", "idle", "prefill">>])
    >>
----


=============================================================================

---- CONFIG ServeStepBypass_TTrace_1796253571 ----
CONSTANTS
    N = 4
    W = 2
    Budget = 4
    Share = TRUE
    Backpressure = FALSE
    Bug = "old_rule"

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
\* Generated on Wed Dec 02 18:20:11 EST 2026