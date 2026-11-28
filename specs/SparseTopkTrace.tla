-------------------------- MODULE SparseTopkTrace --------------------------
\* Replays deterministic walks recorded from production `src/blocks.rs` helpers
\* (`BlockPool`, `BlockTable`, `sparse_block_window_plan`, `select_sparse_topk_cpu`,
\* `advance_contiguous_sketch_valid_len`, `sparse_sketch_byte_offset`,
\* `on_slot_restored_from_spill`, `compute_full_slot_wht2_sketch_cpu`,
\* `score_wht2_head_sketch_cpu`) by `scripts/sparsetopk-traces.rs` against `specs/SparseTopk.tla`.
EXTENDS SparseTopk, SparseTopkTraceData, Sequences

VARIABLES trace, at

TS == Traces[trace][at]

MaskSet(seq) == {seq[i] : i \in 1..Len(seq)}

Hydrate(s) ==
  /\ gen       = [x \in Slots |-> s.gen[x]]
  /\ refs      = [x \in Slots |-> s.refs[x]]
  /\ skBase    = [x \in Slots |-> s.skBase[x]]
  /\ kvVer     = [x \in Slots |-> s.kvVer[x]]
  /\ trueScore = [x \in Slots |-> s.trueScore[x]]
  /\ skVer     = [x \in Slots |-> s.skVer[x]]
  /\ skScore   = [x \in Slots |-> s.skScore[x]]
  /\ validSub  = [x \in Slots |-> s.validSub[x]]
  /\ builtMask = [x \in Slots |-> MaskSet(s.builtMask[x])]
  /\ nblks     = s.nblks
  /\ bt        = [b \in Blocks |-> s.bt[b + 1]]
  /\ btGen     = [b \in Blocks |-> s.btGen[b + 1]]
  /\ mode      = s.mode
  /\ selected  = s.selected

HydrateNext(s) ==
  /\ gen'       = [x \in Slots |-> s.gen[x]]
  /\ refs'      = [x \in Slots |-> s.refs[x]]
  /\ skBase'    = [x \in Slots |-> s.skBase[x]]
  /\ kvVer'     = [x \in Slots |-> s.kvVer[x]]
  /\ trueScore' = [x \in Slots |-> s.trueScore[x]]
  /\ skVer'     = [x \in Slots |-> s.skVer[x]]
  /\ skScore'   = [x \in Slots |-> s.skScore[x]]
  /\ validSub'  = [x \in Slots |-> s.validSub[x]]
  /\ builtMask' = [x \in Slots |-> MaskSet(s.builtMask[x])]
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
  IF act.action = "AppendBlock"                     THEN AppendBlock(act.argSlot, act.argScore)
  ELSE IF act.action = "AppendLazyPassthroughBlock" THEN AppendLazyPassthroughBlock(act.argSlot, act.argScore)
  ELSE IF act.action = "MixedBatchStepSub3"         THEN MixedBatchStepSub3(act.argBlk)
  ELSE IF act.action = "SpillRestoreBlock"          THEN SpillRestoreBlock(act.argBlk, act.argSlot)
  ELSE IF act.action = "HostSpillRestoreBlock"      THEN HostSpillRestoreBlock(act.argBlk, act.argSlot)
  ELSE IF act.action = "ResetLane"                  THEN ResetLane
  ELSE IF act.action = "DecodeStep"                 THEN DecodeStep
  ELSE FALSE

StepActionCheck ==
  (at' = at + 1) =>
    \E act \in {Traces[trace][at + 1]} : DispatchAction(act)

ActionConforms == [][StepActionCheck]_<<vars, trace, at>>
=============================================================================
