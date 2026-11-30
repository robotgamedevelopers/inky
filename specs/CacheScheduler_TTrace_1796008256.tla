---- MODULE CacheScheduler_TTrace_1796008256 ----
EXTENDS Sequences, TLCExt, CacheScheduler_TEConstants, Toolbox, Naturals, TLC, CacheScheduler

_expression ==
    LET CacheScheduler_TEExpression == INSTANCE CacheScheduler_TEExpression
    IN CacheScheduler_TEExpression!expression
----

_trace ==
    LET CacheScheduler_TETrace == INSTANCE CacheScheduler_TETrace
    IN CacheScheduler_TETrace!trace
----

_inv ==
    ~(
        TLCGet("level") = Len(_TETrace)
        /\
        lanePrefix = ((a :> p1 @@ b :> p1))
        /\
        blocks = ((<<"tree", p1, "full", 0>> :> [tier |-> "memory", sealed |-> TRUE, idx |-> 0, length |-> 2, data |-> (0 :> 1 @@ 1 :> 1), refCount |-> 2] @@ <<"tree", p1, "full", 1>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"tree", p1, "window", 0>> :> [tier |-> "memory", sealed |-> TRUE, idx |-> 0, length |-> 2, data |-> (0 :> 1 @@ 1 :> 1), refCount |-> 2] @@ <<"tree", p1, "window", 1>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"priv", a, "full", 0>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"priv", a, "full", 1>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"priv", a, "window", 0>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"priv", a, "window", 1>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"priv", b, "full", 0>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"priv", b, "full", 1>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"priv", b, "window", 0>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"priv", b, "window", 1>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0]))
        /\
        stepPins = ({})
        /\
        ghostBypass = ((a :> 0 @@ b :> 0))
        /\
        lanePos = ((a :> 2 @@ b :> 0))
        /\
        stepLanes = ({})
        /\
        waitTicks = ((a :> 0 @@ b :> 0))
        /\
        stepSpan = ((a :> 0 @@ b :> 0))
        /\
        admitBudget = ((a :> 2 @@ b :> 0))
        /\
        restoreIO = ((a :> <<"none">> @@ b :> <<"none">>))
        /\
        laneWin = ((a :> (0 :> <<"tree", p1, "window", 0>> @@ 1 :> <<"none">>) @@ b :> (0 :> <<"none">> @@ 1 :> <<"none">>)))
        /\
        stepActive = (FALSE)
        /\
        reservation = ((a :> 2 @@ b :> 0))
        /\
        shareAcct = ([credit |-> 0, pfLag |-> 0, decLag |-> 0, cls |-> "none"])
        /\
        queueSeq = (<<>>)
        /\
        laneState = ((a :> "Ready" @@ b :> "Idle"))
        /\
        laneFull = ((a :> (0 :> <<"tree", p1, "full", 0>> @@ 1 :> <<"none">>) @@ b :> (0 :> <<"none">> @@ 1 :> <<"none">>)))
        /\
        stepIO = ({})
        /\
        startPoints = ((<<p1, 2>> :> [kept |-> TRUE, stateTier |-> "memory", full |-> {<<"tree", p1, "full", 0>>}, win |-> {<<"tree", p1, "window", 0>>}] @@ <<p1, 4>> :> [kept |-> FALSE, stateTier |-> "none", full |-> {}, win |-> {}]))
        /\
        laneTarget = ((a :> 2 @@ b :> 2))
        /\
        gpuDone = (FALSE)
    )
----

_init ==
    /\ reservation = _TETrace[1].reservation
    /\ restoreIO = _TETrace[1].restoreIO
    /\ startPoints = _TETrace[1].startPoints
    /\ shareAcct = _TETrace[1].shareAcct
    /\ lanePrefix = _TETrace[1].lanePrefix
    /\ gpuDone = _TETrace[1].gpuDone
    /\ laneState = _TETrace[1].laneState
    /\ lanePos = _TETrace[1].lanePos
    /\ stepIO = _TETrace[1].stepIO
    /\ laneFull = _TETrace[1].laneFull
    /\ stepSpan = _TETrace[1].stepSpan
    /\ stepLanes = _TETrace[1].stepLanes
    /\ laneTarget = _TETrace[1].laneTarget
    /\ queueSeq = _TETrace[1].queueSeq
    /\ stepPins = _TETrace[1].stepPins
    /\ ghostBypass = _TETrace[1].ghostBypass
    /\ admitBudget = _TETrace[1].admitBudget
    /\ waitTicks = _TETrace[1].waitTicks
    /\ laneWin = _TETrace[1].laneWin
    /\ stepActive = _TETrace[1].stepActive
    /\ blocks = _TETrace[1].blocks
----

_next ==
    /\ \E i,j \in DOMAIN _TETrace:
        /\ \/ /\ j = i + 1
              /\ i = TLCGet("level")
        /\ reservation  = _TETrace[i].reservation
        /\ reservation' = _TETrace[j].reservation
        /\ restoreIO  = _TETrace[i].restoreIO
        /\ restoreIO' = _TETrace[j].restoreIO
        /\ startPoints  = _TETrace[i].startPoints
        /\ startPoints' = _TETrace[j].startPoints
        /\ shareAcct  = _TETrace[i].shareAcct
        /\ shareAcct' = _TETrace[j].shareAcct
        /\ lanePrefix  = _TETrace[i].lanePrefix
        /\ lanePrefix' = _TETrace[j].lanePrefix
        /\ gpuDone  = _TETrace[i].gpuDone
        /\ gpuDone' = _TETrace[j].gpuDone
        /\ laneState  = _TETrace[i].laneState
        /\ laneState' = _TETrace[j].laneState
        /\ lanePos  = _TETrace[i].lanePos
        /\ lanePos' = _TETrace[j].lanePos
        /\ stepIO  = _TETrace[i].stepIO
        /\ stepIO' = _TETrace[j].stepIO
        /\ laneFull  = _TETrace[i].laneFull
        /\ laneFull' = _TETrace[j].laneFull
        /\ stepSpan  = _TETrace[i].stepSpan
        /\ stepSpan' = _TETrace[j].stepSpan
        /\ stepLanes  = _TETrace[i].stepLanes
        /\ stepLanes' = _TETrace[j].stepLanes
        /\ laneTarget  = _TETrace[i].laneTarget
        /\ laneTarget' = _TETrace[j].laneTarget
        /\ queueSeq  = _TETrace[i].queueSeq
        /\ queueSeq' = _TETrace[j].queueSeq
        /\ stepPins  = _TETrace[i].stepPins
        /\ stepPins' = _TETrace[j].stepPins
        /\ ghostBypass  = _TETrace[i].ghostBypass
        /\ ghostBypass' = _TETrace[j].ghostBypass
        /\ admitBudget  = _TETrace[i].admitBudget
        /\ admitBudget' = _TETrace[j].admitBudget
        /\ waitTicks  = _TETrace[i].waitTicks
        /\ waitTicks' = _TETrace[j].waitTicks
        /\ laneWin  = _TETrace[i].laneWin
        /\ laneWin' = _TETrace[j].laneWin
        /\ stepActive  = _TETrace[i].stepActive
        /\ stepActive' = _TETrace[j].stepActive
        /\ blocks  = _TETrace[i].blocks
        /\ blocks' = _TETrace[j].blocks

\* Uncomment the ASSUME below to write the states of the error trace
\* to the given file in Json format. Note that you can pass any tuple
\* to `JsonSerialize`. For example, a sub-sequence of _TETrace.
    \* ASSUME
    \*     LET J == INSTANCE Json
    \*         IN J!JsonSerialize("CacheScheduler_TTrace_1796008256.json", _TETrace)

=============================================================================

 Note that you can extract this module `CacheScheduler_TEExpression`
  to a dedicated file to reuse `expression` (the module in the 
  dedicated `CacheScheduler_TEExpression.tla` file takes precedence 
  over the module `CacheScheduler_TEExpression` below).

---- MODULE CacheScheduler_TEExpression ----
EXTENDS Sequences, TLCExt, CacheScheduler_TEConstants, Toolbox, Naturals, TLC, CacheScheduler

expression == 
    [
        \* To hide variables of the `CacheScheduler` spec from the error trace,
        \* remove the variables below.  The trace will be written in the order
        \* of the fields of this record.
        reservation |-> reservation
        ,restoreIO |-> restoreIO
        ,startPoints |-> startPoints
        ,shareAcct |-> shareAcct
        ,lanePrefix |-> lanePrefix
        ,gpuDone |-> gpuDone
        ,laneState |-> laneState
        ,lanePos |-> lanePos
        ,stepIO |-> stepIO
        ,laneFull |-> laneFull
        ,stepSpan |-> stepSpan
        ,stepLanes |-> stepLanes
        ,laneTarget |-> laneTarget
        ,queueSeq |-> queueSeq
        ,stepPins |-> stepPins
        ,ghostBypass |-> ghostBypass
        ,admitBudget |-> admitBudget
        ,waitTicks |-> waitTicks
        ,laneWin |-> laneWin
        ,stepActive |-> stepActive
        ,blocks |-> blocks
        
        \* Put additional constant-, state-, and action-level expressions here:
        \* ,_stateNumber |-> _TEPosition
        \* ,_reservationUnchanged |-> reservation = reservation'
        
        \* Format the `reservation` variable as Json value.
        \* ,_reservationJson |->
        \*     LET J == INSTANCE Json
        \*     IN J!ToJson(reservation)
        
        \* Lastly, you may build expressions over arbitrary sets of states by
        \* leveraging the _TETrace operator.  For example, this is how to
        \* count the number of times a spec variable changed up to the current
        \* state in the trace.
        \* ,_reservationModCount |->
        \*     LET F[s \in DOMAIN _TETrace] ==
        \*         IF s = 1 THEN 0
        \*         ELSE IF _TETrace[s].reservation # _TETrace[s-1].reservation
        \*             THEN 1 + F[s-1] ELSE F[s-1]
        \*     IN F[_TEPosition - 1]
    ]

=============================================================================



Parsing and semantic processing can take forever if the trace below is long.
 In this case, it is advised to uncomment the module below to deserialize the
 trace from a generated binary file.

\*
\*---- MODULE CacheScheduler_TETrace ----
\*EXTENDS IOUtils, CacheScheduler_TEConstants, TLC, CacheScheduler
\*
\*trace == IODeserialize("CacheScheduler_TTrace_1796008256.bin", TRUE)
\*
\*=============================================================================
\*

---- MODULE CacheScheduler_TETrace ----
EXTENDS CacheScheduler_TEConstants, TLC, CacheScheduler

trace == 
    <<
    ([lanePrefix |-> (a :> p1 @@ b :> p1),blocks |-> (<<"tree", p1, "full", 0>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"tree", p1, "full", 1>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"tree", p1, "window", 0>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"tree", p1, "window", 1>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"priv", a, "full", 0>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"priv", a, "full", 1>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"priv", a, "window", 0>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"priv", a, "window", 1>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"priv", b, "full", 0>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"priv", b, "full", 1>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"priv", b, "window", 0>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"priv", b, "window", 1>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0]),stepPins |-> {},ghostBypass |-> (a :> 0 @@ b :> 0),lanePos |-> (a :> 0 @@ b :> 0),stepLanes |-> {},waitTicks |-> (a :> 0 @@ b :> 0),stepSpan |-> (a :> 0 @@ b :> 0),admitBudget |-> (a :> 0 @@ b :> 0),restoreIO |-> (a :> <<"none">> @@ b :> <<"none">>),laneWin |-> (a :> (0 :> <<"none">> @@ 1 :> <<"none">>) @@ b :> (0 :> <<"none">> @@ 1 :> <<"none">>)),stepActive |-> FALSE,reservation |-> (a :> 0 @@ b :> 0),shareAcct |-> [credit |-> 0, pfLag |-> 0, decLag |-> 0, cls |-> "none"],queueSeq |-> <<>>,laneState |-> (a :> "Idle" @@ b :> "Idle"),laneFull |-> (a :> (0 :> <<"none">> @@ 1 :> <<"none">>) @@ b :> (0 :> <<"none">> @@ 1 :> <<"none">>)),stepIO |-> {},startPoints |-> (<<p1, 2>> :> [kept |-> FALSE, stateTier |-> "none", full |-> {}, win |-> {}] @@ <<p1, 4>> :> [kept |-> FALSE, stateTier |-> "none", full |-> {}, win |-> {}]),laneTarget |-> (a :> 2 @@ b :> 2),gpuDone |-> FALSE]),
    ([lanePrefix |-> (a :> p1 @@ b :> p1),blocks |-> (<<"tree", p1, "full", 0>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"tree", p1, "full", 1>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"tree", p1, "window", 0>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"tree", p1, "window", 1>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"priv", a, "full", 0>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"priv", a, "full", 1>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"priv", a, "window", 0>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"priv", a, "window", 1>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"priv", b, "full", 0>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"priv", b, "full", 1>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"priv", b, "window", 0>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"priv", b, "window", 1>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0]),stepPins |-> {},ghostBypass |-> (a :> 0 @@ b :> 0),lanePos |-> (a :> 0 @@ b :> 0),stepLanes |-> {},waitTicks |-> (a :> 0 @@ b :> 0),stepSpan |-> (a :> 0 @@ b :> 0),admitBudget |-> (a :> 2 @@ b :> 0),restoreIO |-> (a :> <<"none">> @@ b :> <<"none">>),laneWin |-> (a :> (0 :> <<"none">> @@ 1 :> <<"none">>) @@ b :> (0 :> <<"none">> @@ 1 :> <<"none">>)),stepActive |-> FALSE,reservation |-> (a :> 0 @@ b :> 0),shareAcct |-> [credit |-> 0, pfLag |-> 0, decLag |-> 0, cls |-> "none"],queueSeq |-> <<>>,laneState |-> (a :> "Admitted" @@ b :> "Idle"),laneFull |-> (a :> (0 :> <<"none">> @@ 1 :> <<"none">>) @@ b :> (0 :> <<"none">> @@ 1 :> <<"none">>)),stepIO |-> {},startPoints |-> (<<p1, 2>> :> [kept |-> FALSE, stateTier |-> "none", full |-> {}, win |-> {}] @@ <<p1, 4>> :> [kept |-> FALSE, stateTier |-> "none", full |-> {}, win |-> {}]),laneTarget |-> (a :> 2 @@ b :> 2),gpuDone |-> FALSE]),
    ([lanePrefix |-> (a :> p1 @@ b :> p1),blocks |-> (<<"tree", p1, "full", 0>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"tree", p1, "full", 1>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"tree", p1, "window", 0>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"tree", p1, "window", 1>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"priv", a, "full", 0>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"priv", a, "full", 1>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"priv", a, "window", 0>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"priv", a, "window", 1>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"priv", b, "full", 0>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"priv", b, "full", 1>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"priv", b, "window", 0>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"priv", b, "window", 1>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0]),stepPins |-> {},ghostBypass |-> (a :> 0 @@ b :> 0),lanePos |-> (a :> 0 @@ b :> 0),stepLanes |-> {},waitTicks |-> (a :> 0 @@ b :> 0),stepSpan |-> (a :> 0 @@ b :> 0),admitBudget |-> (a :> 2 @@ b :> 0),restoreIO |-> (a :> <<"none">> @@ b :> <<"none">>),laneWin |-> (a :> (0 :> <<"none">> @@ 1 :> <<"none">>) @@ b :> (0 :> <<"none">> @@ 1 :> <<"none">>)),stepActive |-> FALSE,reservation |-> (a :> 2 @@ b :> 0),shareAcct |-> [credit |-> 0, pfLag |-> 0, decLag |-> 0, cls |-> "none"],queueSeq |-> <<>>,laneState |-> (a :> "Restoring" @@ b :> "Idle"),laneFull |-> (a :> (0 :> <<"none">> @@ 1 :> <<"none">>) @@ b :> (0 :> <<"none">> @@ 1 :> <<"none">>)),stepIO |-> {},startPoints |-> (<<p1, 2>> :> [kept |-> FALSE, stateTier |-> "none", full |-> {}, win |-> {}] @@ <<p1, 4>> :> [kept |-> FALSE, stateTier |-> "none", full |-> {}, win |-> {}]),laneTarget |-> (a :> 2 @@ b :> 2),gpuDone |-> FALSE]),
    ([lanePrefix |-> (a :> p1 @@ b :> p1),blocks |-> (<<"tree", p1, "full", 0>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"tree", p1, "full", 1>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"tree", p1, "window", 0>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"tree", p1, "window", 1>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"priv", a, "full", 0>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"priv", a, "full", 1>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"priv", a, "window", 0>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"priv", a, "window", 1>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"priv", b, "full", 0>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"priv", b, "full", 1>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"priv", b, "window", 0>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"priv", b, "window", 1>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0]),stepPins |-> {},ghostBypass |-> (a :> 0 @@ b :> 0),lanePos |-> (a :> 0 @@ b :> 0),stepLanes |-> {},waitTicks |-> (a :> 0 @@ b :> 0),stepSpan |-> (a :> 0 @@ b :> 0),admitBudget |-> (a :> 2 @@ b :> 0),restoreIO |-> (a :> <<"none">> @@ b :> <<"none">>),laneWin |-> (a :> (0 :> <<"none">> @@ 1 :> <<"none">>) @@ b :> (0 :> <<"none">> @@ 1 :> <<"none">>)),stepActive |-> FALSE,reservation |-> (a :> 2 @@ b :> 0),shareAcct |-> [credit |-> 0, pfLag |-> 0, decLag |-> 0, cls |-> "none"],queueSeq |-> <<>>,laneState |-> (a :> "Ready" @@ b :> "Idle"),laneFull |-> (a :> (0 :> <<"none">> @@ 1 :> <<"none">>) @@ b :> (0 :> <<"none">> @@ 1 :> <<"none">>)),stepIO |-> {},startPoints |-> (<<p1, 2>> :> [kept |-> FALSE, stateTier |-> "none", full |-> {}, win |-> {}] @@ <<p1, 4>> :> [kept |-> FALSE, stateTier |-> "none", full |-> {}, win |-> {}]),laneTarget |-> (a :> 2 @@ b :> 2),gpuDone |-> FALSE]),
    ([lanePrefix |-> (a :> p1 @@ b :> p1),blocks |-> (<<"tree", p1, "full", 0>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"tree", p1, "full", 1>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"tree", p1, "window", 0>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"tree", p1, "window", 1>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"priv", a, "full", 0>> :> [tier |-> "memory", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 1] @@ <<"priv", a, "full", 1>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"priv", a, "window", 0>> :> [tier |-> "memory", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 1] @@ <<"priv", a, "window", 1>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"priv", b, "full", 0>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"priv", b, "full", 1>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"priv", b, "window", 0>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"priv", b, "window", 1>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0]),stepPins |-> {<<"priv", a, "full", 0>>, <<"priv", a, "window", 0>>},ghostBypass |-> (a :> 0 @@ b :> 0),lanePos |-> (a :> 0 @@ b :> 0),stepLanes |-> {a},waitTicks |-> (a :> 0 @@ b :> 0),stepSpan |-> (a :> 1 @@ b :> 0),admitBudget |-> (a :> 2 @@ b :> 0),restoreIO |-> (a :> <<"none">> @@ b :> <<"none">>),laneWin |-> (a :> (0 :> <<"priv", a, "window", 0>> @@ 1 :> <<"none">>) @@ b :> (0 :> <<"none">> @@ 1 :> <<"none">>)),stepActive |-> TRUE,reservation |-> (a :> 2 @@ b :> 0),shareAcct |-> [credit |-> 0, pfLag |-> 0, decLag |-> 0, cls |-> "none"],queueSeq |-> <<>>,laneState |-> (a :> "InStep" @@ b :> "Idle"),laneFull |-> (a :> (0 :> <<"priv", a, "full", 0>> @@ 1 :> <<"none">>) @@ b :> (0 :> <<"none">> @@ 1 :> <<"none">>)),stepIO |-> {},startPoints |-> (<<p1, 2>> :> [kept |-> FALSE, stateTier |-> "none", full |-> {}, win |-> {}] @@ <<p1, 4>> :> [kept |-> FALSE, stateTier |-> "none", full |-> {}, win |-> {}]),laneTarget |-> (a :> 2 @@ b :> 2),gpuDone |-> FALSE]),
    ([lanePrefix |-> (a :> p1 @@ b :> p1),blocks |-> (<<"tree", p1, "full", 0>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"tree", p1, "full", 1>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"tree", p1, "window", 0>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"tree", p1, "window", 1>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"priv", a, "full", 0>> :> [tier |-> "memory", sealed |-> FALSE, idx |-> 0, length |-> 1, data |-> (0 :> 1 @@ 1 :> 0), refCount |-> 1] @@ <<"priv", a, "full", 1>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"priv", a, "window", 0>> :> [tier |-> "memory", sealed |-> FALSE, idx |-> 0, length |-> 1, data |-> (0 :> 1 @@ 1 :> 0), refCount |-> 1] @@ <<"priv", a, "window", 1>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"priv", b, "full", 0>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"priv", b, "full", 1>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"priv", b, "window", 0>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"priv", b, "window", 1>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0]),stepPins |-> {<<"priv", a, "full", 0>>, <<"priv", a, "window", 0>>},ghostBypass |-> (a :> 0 @@ b :> 0),lanePos |-> (a :> 0 @@ b :> 0),stepLanes |-> {a},waitTicks |-> (a :> 0 @@ b :> 0),stepSpan |-> (a :> 1 @@ b :> 0),admitBudget |-> (a :> 2 @@ b :> 0),restoreIO |-> (a :> <<"none">> @@ b :> <<"none">>),laneWin |-> (a :> (0 :> <<"priv", a, "window", 0>> @@ 1 :> <<"none">>) @@ b :> (0 :> <<"none">> @@ 1 :> <<"none">>)),stepActive |-> TRUE,reservation |-> (a :> 2 @@ b :> 0),shareAcct |-> [credit |-> 0, pfLag |-> 0, decLag |-> 0, cls |-> "none"],queueSeq |-> <<>>,laneState |-> (a :> "InStep" @@ b :> "Idle"),laneFull |-> (a :> (0 :> <<"priv", a, "full", 0>> @@ 1 :> <<"none">>) @@ b :> (0 :> <<"none">> @@ 1 :> <<"none">>)),stepIO |-> {},startPoints |-> (<<p1, 2>> :> [kept |-> FALSE, stateTier |-> "none", full |-> {}, win |-> {}] @@ <<p1, 4>> :> [kept |-> FALSE, stateTier |-> "none", full |-> {}, win |-> {}]),laneTarget |-> (a :> 2 @@ b :> 2),gpuDone |-> TRUE]),
    ([lanePrefix |-> (a :> p1 @@ b :> p1),blocks |-> (<<"tree", p1, "full", 0>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"tree", p1, "full", 1>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"tree", p1, "window", 0>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"tree", p1, "window", 1>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"priv", a, "full", 0>> :> [tier |-> "memory", sealed |-> FALSE, idx |-> 0, length |-> 1, data |-> (0 :> 1 @@ 1 :> 0), refCount |-> 1] @@ <<"priv", a, "full", 1>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"priv", a, "window", 0>> :> [tier |-> "memory", sealed |-> FALSE, idx |-> 0, length |-> 1, data |-> (0 :> 1 @@ 1 :> 0), refCount |-> 1] @@ <<"priv", a, "window", 1>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"priv", b, "full", 0>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"priv", b, "full", 1>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"priv", b, "window", 0>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"priv", b, "window", 1>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0]),stepPins |-> {},ghostBypass |-> (a :> 0 @@ b :> 0),lanePos |-> (a :> 1 @@ b :> 0),stepLanes |-> {},waitTicks |-> (a :> 0 @@ b :> 0),stepSpan |-> (a :> 0 @@ b :> 0),admitBudget |-> (a :> 2 @@ b :> 0),restoreIO |-> (a :> <<"none">> @@ b :> <<"none">>),laneWin |-> (a :> (0 :> <<"priv", a, "window", 0>> @@ 1 :> <<"none">>) @@ b :> (0 :> <<"none">> @@ 1 :> <<"none">>)),stepActive |-> FALSE,reservation |-> (a :> 2 @@ b :> 0),shareAcct |-> [credit |-> 0, pfLag |-> 0, decLag |-> 0, cls |-> "none"],queueSeq |-> <<>>,laneState |-> (a :> "Ready" @@ b :> "Idle"),laneFull |-> (a :> (0 :> <<"priv", a, "full", 0>> @@ 1 :> <<"none">>) @@ b :> (0 :> <<"none">> @@ 1 :> <<"none">>)),stepIO |-> {},startPoints |-> (<<p1, 2>> :> [kept |-> FALSE, stateTier |-> "none", full |-> {}, win |-> {}] @@ <<p1, 4>> :> [kept |-> FALSE, stateTier |-> "none", full |-> {}, win |-> {}]),laneTarget |-> (a :> 2 @@ b :> 2),gpuDone |-> FALSE]),
    ([lanePrefix |-> (a :> p1 @@ b :> p1),blocks |-> (<<"tree", p1, "full", 0>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"tree", p1, "full", 1>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"tree", p1, "window", 0>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"tree", p1, "window", 1>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"priv", a, "full", 0>> :> [tier |-> "memory", sealed |-> FALSE, idx |-> 0, length |-> 1, data |-> (0 :> 1 @@ 1 :> 0), refCount |-> 1] @@ <<"priv", a, "full", 1>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"priv", a, "window", 0>> :> [tier |-> "memory", sealed |-> FALSE, idx |-> 0, length |-> 1, data |-> (0 :> 1 @@ 1 :> 0), refCount |-> 1] @@ <<"priv", a, "window", 1>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"priv", b, "full", 0>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"priv", b, "full", 1>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"priv", b, "window", 0>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"priv", b, "window", 1>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0]),stepPins |-> {<<"priv", a, "full", 0>>, <<"priv", a, "window", 0>>},ghostBypass |-> (a :> 0 @@ b :> 0),lanePos |-> (a :> 1 @@ b :> 0),stepLanes |-> {a},waitTicks |-> (a :> 0 @@ b :> 0),stepSpan |-> (a :> 1 @@ b :> 0),admitBudget |-> (a :> 2 @@ b :> 0),restoreIO |-> (a :> <<"none">> @@ b :> <<"none">>),laneWin |-> (a :> (0 :> <<"priv", a, "window", 0>> @@ 1 :> <<"none">>) @@ b :> (0 :> <<"none">> @@ 1 :> <<"none">>)),stepActive |-> TRUE,reservation |-> (a :> 2 @@ b :> 0),shareAcct |-> [credit |-> 0, pfLag |-> 0, decLag |-> 0, cls |-> "none"],queueSeq |-> <<>>,laneState |-> (a :> "InStep" @@ b :> "Idle"),laneFull |-> (a :> (0 :> <<"priv", a, "full", 0>> @@ 1 :> <<"none">>) @@ b :> (0 :> <<"none">> @@ 1 :> <<"none">>)),stepIO |-> {},startPoints |-> (<<p1, 2>> :> [kept |-> FALSE, stateTier |-> "none", full |-> {}, win |-> {}] @@ <<p1, 4>> :> [kept |-> FALSE, stateTier |-> "none", full |-> {}, win |-> {}]),laneTarget |-> (a :> 2 @@ b :> 2),gpuDone |-> FALSE]),
    ([lanePrefix |-> (a :> p1 @@ b :> p1),blocks |-> (<<"tree", p1, "full", 0>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"tree", p1, "full", 1>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"tree", p1, "window", 0>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"tree", p1, "window", 1>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"priv", a, "full", 0>> :> [tier |-> "memory", sealed |-> FALSE, idx |-> 0, length |-> 2, data |-> (0 :> 1 @@ 1 :> 1), refCount |-> 1] @@ <<"priv", a, "full", 1>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"priv", a, "window", 0>> :> [tier |-> "memory", sealed |-> FALSE, idx |-> 0, length |-> 2, data |-> (0 :> 1 @@ 1 :> 1), refCount |-> 1] @@ <<"priv", a, "window", 1>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"priv", b, "full", 0>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"priv", b, "full", 1>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"priv", b, "window", 0>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"priv", b, "window", 1>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0]),stepPins |-> {<<"priv", a, "full", 0>>, <<"priv", a, "window", 0>>},ghostBypass |-> (a :> 0 @@ b :> 0),lanePos |-> (a :> 1 @@ b :> 0),stepLanes |-> {a},waitTicks |-> (a :> 0 @@ b :> 0),stepSpan |-> (a :> 1 @@ b :> 0),admitBudget |-> (a :> 2 @@ b :> 0),restoreIO |-> (a :> <<"none">> @@ b :> <<"none">>),laneWin |-> (a :> (0 :> <<"priv", a, "window", 0>> @@ 1 :> <<"none">>) @@ b :> (0 :> <<"none">> @@ 1 :> <<"none">>)),stepActive |-> TRUE,reservation |-> (a :> 2 @@ b :> 0),shareAcct |-> [credit |-> 0, pfLag |-> 0, decLag |-> 0, cls |-> "none"],queueSeq |-> <<>>,laneState |-> (a :> "InStep" @@ b :> "Idle"),laneFull |-> (a :> (0 :> <<"priv", a, "full", 0>> @@ 1 :> <<"none">>) @@ b :> (0 :> <<"none">> @@ 1 :> <<"none">>)),stepIO |-> {},startPoints |-> (<<p1, 2>> :> [kept |-> FALSE, stateTier |-> "none", full |-> {}, win |-> {}] @@ <<p1, 4>> :> [kept |-> FALSE, stateTier |-> "none", full |-> {}, win |-> {}]),laneTarget |-> (a :> 2 @@ b :> 2),gpuDone |-> TRUE]),
    ([lanePrefix |-> (a :> p1 @@ b :> p1),blocks |-> (<<"tree", p1, "full", 0>> :> [tier |-> "memory", sealed |-> TRUE, idx |-> 0, length |-> 2, data |-> (0 :> 1 @@ 1 :> 1), refCount |-> 2] @@ <<"tree", p1, "full", 1>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"tree", p1, "window", 0>> :> [tier |-> "memory", sealed |-> TRUE, idx |-> 0, length |-> 2, data |-> (0 :> 1 @@ 1 :> 1), refCount |-> 2] @@ <<"tree", p1, "window", 1>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"priv", a, "full", 0>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"priv", a, "full", 1>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"priv", a, "window", 0>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"priv", a, "window", 1>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"priv", b, "full", 0>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"priv", b, "full", 1>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"priv", b, "window", 0>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0] @@ <<"priv", b, "window", 1>> :> [tier |-> "none", sealed |-> FALSE, idx |-> 0, length |-> 0, data |-> (0 :> 0 @@ 1 :> 0), refCount |-> 0]),stepPins |-> {},ghostBypass |-> (a :> 0 @@ b :> 0),lanePos |-> (a :> 2 @@ b :> 0),stepLanes |-> {},waitTicks |-> (a :> 0 @@ b :> 0),stepSpan |-> (a :> 0 @@ b :> 0),admitBudget |-> (a :> 2 @@ b :> 0),restoreIO |-> (a :> <<"none">> @@ b :> <<"none">>),laneWin |-> (a :> (0 :> <<"tree", p1, "window", 0>> @@ 1 :> <<"none">>) @@ b :> (0 :> <<"none">> @@ 1 :> <<"none">>)),stepActive |-> FALSE,reservation |-> (a :> 2 @@ b :> 0),shareAcct |-> [credit |-> 0, pfLag |-> 0, decLag |-> 0, cls |-> "none"],queueSeq |-> <<>>,laneState |-> (a :> "Ready" @@ b :> "Idle"),laneFull |-> (a :> (0 :> <<"tree", p1, "full", 0>> @@ 1 :> <<"none">>) @@ b :> (0 :> <<"none">> @@ 1 :> <<"none">>)),stepIO |-> {},startPoints |-> (<<p1, 2>> :> [kept |-> TRUE, stateTier |-> "memory", full |-> {<<"tree", p1, "full", 0>>}, win |-> {<<"tree", p1, "window", 0>>}] @@ <<p1, 4>> :> [kept |-> FALSE, stateTier |-> "none", full |-> {}, win |-> {}]),laneTarget |-> (a :> 2 @@ b :> 2),gpuDone |-> FALSE])
    >>
----


=============================================================================

---- MODULE CacheScheduler_TEConstants ----
EXTENDS CacheScheduler

CONSTANTS a, b, p1

=============================================================================

---- CONFIG CacheScheduler_TTrace_1796008256 ----
CONSTANTS
    Lanes = { a , b }
    Prefixes = { p1 }
    RequestLengths = { 2 , 4 }
    BlockSize = 2
    WindowSize = 2
    MaxPos = 4
    MaxSpan = 2
    StepTokenBudget = 2
    MemBudget = 4
    DiskBudget = 3
    MaxQueue = 0
    MaxBypass = 1
    Bug = "seal_decode"
    Exact = TRUE
    b = b
    a = a
    p1 = p1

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
\* Generated on Sun Nov 29 22:10:57 EST 2026