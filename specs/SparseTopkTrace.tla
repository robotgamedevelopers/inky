-------------------------- MODULE SparseTopkTrace --------------------------
\* Replays deterministic walks recorded from `src/blocks.rs` (`BlockPool`,
\* `BlockTable`, `take_free`, `take_unzeroed`, `on_slot_restored_from_spill`,
\* `compute_full_slot_wht2_sketch_cpu`, `score_wht2_head_sketch_cpu`) by
\* `scripts/sparsetopk-traces.rs` against `specs/SparseTopk.tla`.
EXTENDS SparseTopk, SparseTopkTraceData, Sequences

VARIABLES trace, at

TS == Traces[trace][at]

Hydrate(s) ==
  /\ gen       = [x \in Slots |-> s.gen[x]]
  /\ refs      = [x \in Slots |-> s.refs[x]]
  /\ kvVer     = [x \in Slots |-> s.kvVer[x]]
  /\ trueScore = [x \in Slots |-> s.trueScore[x]]
  /\ skVer     = [x \in Slots |-> s.skVer[x]]
  /\ skScore   = [x \in Slots |-> s.skScore[x]]
  /\ nblks     = s.nblks
  /\ bt        = [b \in Blocks |-> s.bt[b + 1]]
  /\ btGen     = [b \in Blocks |-> s.btGen[b + 1]]
  /\ mode      = s.mode
  /\ selected  = s.selected

HydrateNext(s) ==
  /\ gen'       = [x \in Slots |-> s.gen[x]]
  /\ refs'      = [x \in Slots |-> s.refs[x]]
  /\ kvVer'     = [x \in Slots |-> s.kvVer[x]]
  /\ trueScore' = [x \in Slots |-> s.trueScore[x]]
  /\ skVer'     = [x \in Slots |-> s.skVer[x]]
  /\ skScore'   = [x \in Slots |-> s.skScore[x]]
  /\ nblks'     = s.nblks
  /\ bt'        = [b \in Blocks |-> s.bt[b + 1]]
  /\ btGen'     = [b \in Blocks |-> s.btGen[b + 1]]
  /\ mode'      = s.mode
  /\ selected'  = s.selected

ReplayInit ==
  /\ trace \in 1..Len(Traces)
  /\ at = 1
  /\ Hydrate(TS)

ReplayNext ==
  /\ at < Len(Traces[trace])
  /\ UNCHANGED trace
  /\ at' = at + 1
  /\ HydrateNext(Traces[trace][at + 1])

Replay == ReplayInit /\ [][ReplayNext]_<<vars, trace, at>>

InitConforms == (at = 1) => Init

DispatchAction(act) ==
  IF act.action = "AppendBlock"            THEN AppendBlock(act.argSlot, act.argScore)
  ELSE IF act.action = "SpillRestoreBlock" THEN SpillRestoreBlock(act.argBlk, act.argSlot)
  ELSE IF act.action = "ResetLane"         THEN ResetLane
  ELSE IF act.action = "DecodeStep"        THEN DecodeStep
  ELSE FALSE

StepActionCheck ==
  (at' = at + 1) =>
    \E act \in {Traces[trace][at + 1]} : DispatchAction(act)

ActionConforms == [][StepActionCheck]_<<vars, trace, at>>
=============================================================================
