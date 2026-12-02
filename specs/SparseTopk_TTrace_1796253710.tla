---- MODULE SparseTopk_TTrace_1796253710 ----
EXTENDS Sequences, TLCExt, Toolbox, Naturals, TLC, SparseTopk

_expression ==
    LET SparseTopk_TEExpression == INSTANCE SparseTopk_TEExpression
    IN SparseTopk_TEExpression!expression
----

_trace ==
    LET SparseTopk_TETrace == INSTANCE SparseTopk_TETrace
    IN SparseTopk_TETrace!trace
----

_inv ==
    ~(
        TLCGet("level") = Len(_TETrace)
        /\
        kvVer = (<<1, 1, 1>>)
        /\
        btGen = ((0 :> 1 @@ 1 :> 1 @@ 2 :> 1))
        /\
        skBase = (<<0, 17408, 34816>>)
        /\
        validSub = (<<3, 3, 3>>)
        /\
        skVer = (<<1, 0, 1>>)
        /\
        mode = ("sparse")
        /\
        gen = (<<1, 1, 1>>)
        /\
        bt = ((0 :> 1 @@ 1 :> 2 @@ 2 :> 3))
        /\
        refs = (<<1, 1, 1>>)
        /\
        builtMask = (<<{1, 2, 3}, {1, 3}, {1, 2, 3}>>)
        /\
        skScore = (<<1, 1, 1>>)
        /\
        nblks = (3)
        /\
        selected = (<<0, 2>>)
        /\
        trueScore = (<<1, 1, 1>>)
    )
----

_init ==
    /\ btGen = _TETrace[1].btGen
    /\ skBase = _TETrace[1].skBase
    /\ bt = _TETrace[1].bt
    /\ mode = _TETrace[1].mode
    /\ refs = _TETrace[1].refs
    /\ selected = _TETrace[1].selected
    /\ builtMask = _TETrace[1].builtMask
    /\ trueScore = _TETrace[1].trueScore
    /\ skVer = _TETrace[1].skVer
    /\ nblks = _TETrace[1].nblks
    /\ validSub = _TETrace[1].validSub
    /\ kvVer = _TETrace[1].kvVer
    /\ gen = _TETrace[1].gen
    /\ skScore = _TETrace[1].skScore
----

_next ==
    /\ \E i,j \in DOMAIN _TETrace:
        /\ \/ /\ j = i + 1
              /\ i = TLCGet("level")
        /\ btGen  = _TETrace[i].btGen
        /\ btGen' = _TETrace[j].btGen
        /\ skBase  = _TETrace[i].skBase
        /\ skBase' = _TETrace[j].skBase
        /\ bt  = _TETrace[i].bt
        /\ bt' = _TETrace[j].bt
        /\ mode  = _TETrace[i].mode
        /\ mode' = _TETrace[j].mode
        /\ refs  = _TETrace[i].refs
        /\ refs' = _TETrace[j].refs
        /\ selected  = _TETrace[i].selected
        /\ selected' = _TETrace[j].selected
        /\ builtMask  = _TETrace[i].builtMask
        /\ builtMask' = _TETrace[j].builtMask
        /\ trueScore  = _TETrace[i].trueScore
        /\ trueScore' = _TETrace[j].trueScore
        /\ skVer  = _TETrace[i].skVer
        /\ skVer' = _TETrace[j].skVer
        /\ nblks  = _TETrace[i].nblks
        /\ nblks' = _TETrace[j].nblks
        /\ validSub  = _TETrace[i].validSub
        /\ validSub' = _TETrace[j].validSub
        /\ kvVer  = _TETrace[i].kvVer
        /\ kvVer' = _TETrace[j].kvVer
        /\ gen  = _TETrace[i].gen
        /\ gen' = _TETrace[j].gen
        /\ skScore  = _TETrace[i].skScore
        /\ skScore' = _TETrace[j].skScore

\* Uncomment the ASSUME below to write the states of the error trace
\* to the given file in Json format. Note that you can pass any tuple
\* to `JsonSerialize`. For example, a sub-sequence of _TETrace.
    \* ASSUME
    \*     LET J == INSTANCE Json
    \*         IN J!JsonSerialize("SparseTopk_TTrace_1796253710.json", _TETrace)

=============================================================================

 Note that you can extract this module `SparseTopk_TEExpression`
  to a dedicated file to reuse `expression` (the module in the 
  dedicated `SparseTopk_TEExpression.tla` file takes precedence 
  over the module `SparseTopk_TEExpression` below).

---- MODULE SparseTopk_TEExpression ----
EXTENDS Sequences, TLCExt, Toolbox, Naturals, TLC, SparseTopk

expression == 
    [
        \* To hide variables of the `SparseTopk` spec from the error trace,
        \* remove the variables below.  The trace will be written in the order
        \* of the fields of this record.
        btGen |-> btGen
        ,skBase |-> skBase
        ,bt |-> bt
        ,mode |-> mode
        ,refs |-> refs
        ,selected |-> selected
        ,builtMask |-> builtMask
        ,trueScore |-> trueScore
        ,skVer |-> skVer
        ,nblks |-> nblks
        ,validSub |-> validSub
        ,kvVer |-> kvVer
        ,gen |-> gen
        ,skScore |-> skScore
        
        \* Put additional constant-, state-, and action-level expressions here:
        \* ,_stateNumber |-> _TEPosition
        \* ,_btGenUnchanged |-> btGen = btGen'
        
        \* Format the `btGen` variable as Json value.
        \* ,_btGenJson |->
        \*     LET J == INSTANCE Json
        \*     IN J!ToJson(btGen)
        
        \* Lastly, you may build expressions over arbitrary sets of states by
        \* leveraging the _TETrace operator.  For example, this is how to
        \* count the number of times a spec variable changed up to the current
        \* state in the trace.
        \* ,_btGenModCount |->
        \*     LET F[s \in DOMAIN _TETrace] ==
        \*         IF s = 1 THEN 0
        \*         ELSE IF _TETrace[s].btGen # _TETrace[s-1].btGen
        \*             THEN 1 + F[s-1] ELSE F[s-1]
        \*     IN F[_TEPosition - 1]
    ]

=============================================================================



Parsing and semantic processing can take forever if the trace below is long.
 In this case, it is advised to uncomment the module below to deserialize the
 trace from a generated binary file.

\*
\*---- MODULE SparseTopk_TETrace ----
\*EXTENDS IOUtils, TLC, SparseTopk
\*
\*trace == IODeserialize("SparseTopk_TTrace_1796253710.bin", TRUE)
\*
\*=============================================================================
\*

---- MODULE SparseTopk_TETrace ----
EXTENDS TLC, SparseTopk

trace == 
    <<
    ([kvVer |-> <<0, 0, 0>>,btGen |-> (0 :> 0 @@ 1 :> 0 @@ 2 :> 0),skBase |-> <<0, 0, 0>>,validSub |-> <<0, 0, 0>>,skVer |-> <<0, 0, 0>>,mode |-> "idle",gen |-> <<0, 0, 0>>,bt |-> (0 :> 0 @@ 1 :> 0 @@ 2 :> 0),refs |-> <<0, 0, 0>>,builtMask |-> <<{}, {}, {}>>,skScore |-> <<0, 0, 0>>,nblks |-> 0,selected |-> <<>>,trueScore |-> <<0, 0, 0>>]),
    ([kvVer |-> <<1, 0, 0>>,btGen |-> (0 :> 1 @@ 1 :> 0 @@ 2 :> 0),skBase |-> <<0, 0, 0>>,validSub |-> <<3, 0, 0>>,skVer |-> <<1, 0, 0>>,mode |-> "idle",gen |-> <<1, 0, 0>>,bt |-> (0 :> 1 @@ 1 :> 0 @@ 2 :> 0),refs |-> <<1, 0, 0>>,builtMask |-> <<{1, 2, 3}, {}, {}>>,skScore |-> <<1, 0, 0>>,nblks |-> 1,selected |-> <<>>,trueScore |-> <<1, 0, 0>>]),
    ([kvVer |-> <<1, 1, 0>>,btGen |-> (0 :> 1 @@ 1 :> 1 @@ 2 :> 0),skBase |-> <<0, 17408, 0>>,validSub |-> <<3, 1, 0>>,skVer |-> <<1, 0, 0>>,mode |-> "idle",gen |-> <<1, 1, 0>>,bt |-> (0 :> 1 @@ 1 :> 2 @@ 2 :> 0),refs |-> <<1, 1, 0>>,builtMask |-> <<{1, 2, 3}, {1}, {}>>,skScore |-> <<1, 1, 0>>,nblks |-> 2,selected |-> <<>>,trueScore |-> <<1, 1, 0>>]),
    ([kvVer |-> <<1, 1, 0>>,btGen |-> (0 :> 1 @@ 1 :> 1 @@ 2 :> 0),skBase |-> <<0, 17408, 0>>,validSub |-> <<3, 3, 0>>,skVer |-> <<1, 0, 0>>,mode |-> "idle",gen |-> <<1, 1, 0>>,bt |-> (0 :> 1 @@ 1 :> 2 @@ 2 :> 0),refs |-> <<1, 1, 0>>,builtMask |-> <<{1, 2, 3}, {1, 3}, {}>>,skScore |-> <<1, 1, 0>>,nblks |-> 2,selected |-> <<>>,trueScore |-> <<1, 1, 0>>]),
    ([kvVer |-> <<1, 1, 1>>,btGen |-> (0 :> 1 @@ 1 :> 1 @@ 2 :> 1),skBase |-> <<0, 17408, 34816>>,validSub |-> <<3, 3, 3>>,skVer |-> <<1, 0, 1>>,mode |-> "idle",gen |-> <<1, 1, 1>>,bt |-> (0 :> 1 @@ 1 :> 2 @@ 2 :> 3),refs |-> <<1, 1, 1>>,builtMask |-> <<{1, 2, 3}, {1, 3}, {1, 2, 3}>>,skScore |-> <<1, 1, 1>>,nblks |-> 3,selected |-> <<>>,trueScore |-> <<1, 1, 1>>]),
    ([kvVer |-> <<1, 1, 1>>,btGen |-> (0 :> 1 @@ 1 :> 1 @@ 2 :> 1),skBase |-> <<0, 17408, 34816>>,validSub |-> <<3, 3, 3>>,skVer |-> <<1, 0, 1>>,mode |-> "sparse",gen |-> <<1, 1, 1>>,bt |-> (0 :> 1 @@ 1 :> 2 @@ 2 :> 3),refs |-> <<1, 1, 1>>,builtMask |-> <<{1, 2, 3}, {1, 3}, {1, 2, 3}>>,skScore |-> <<1, 1, 1>>,nblks |-> 3,selected |-> <<0, 2>>,trueScore |-> <<1, 1, 1>>])
    >>
----


=============================================================================

---- CONFIG SparseTopk_TTrace_1796253710 ----
CONSTANTS
    Capacity = 3
    MaxGen = 2
    Anchors = 0
    Recent = 1
    TopK = 1
    MaxBlocks = 3
    Bug = "mixedjump"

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
\* Generated on Wed Dec 02 18:22:06 EST 2026