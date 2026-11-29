------------------------- MODULE DecodePipelineTrace -------------------------
\* Replays random walks of src/serve/pipeline.rs (scripts/pipeline-traces.rs, run by
\* scripts/check-pipeline-traces.sh) against DecodePipeline: every recorded state must
\* satisfy the model's invariants, and every recorded step must be one of its actions.
EXTENDS DecodePipeline, DecodePipelineTraceData
VARIABLES trace, pos
At(p) == Traces[trace][p]
Set(s) == /\ len' = s.len /\ cpu' = s.cpu /\ slotOf' = s.slotOf /\ ph' = s.ph
          /\ emitted' = s.emitted /\ bad' = s.bad /\ dirty' = s.dirty /\ q' = s.q
          /\ lg' = s.lg /\ race' = s.race /\ nextId' = s.nextId
ReplayInit == /\ trace \in 1..Len(Traces) /\ pos = 1
              /\ LET s == At(1) IN
                 /\ len = s.len /\ cpu = s.cpu /\ slotOf = s.slotOf /\ ph = s.ph
                 /\ emitted = s.emitted /\ bad = s.bad /\ dirty = s.dirty /\ q = s.q
                 /\ lg = s.lg /\ race = s.race /\ nextId = s.nextId
ReplayNext == /\ UNCHANGED trace
              /\ pos' = IF pos < Len(Traces[trace]) THEN pos + 1 ELSE pos
              /\ Set(Traces[trace][pos'])
Replay == ReplayInit /\ [][ReplayNext]_<<vars, trace, pos>>
InitConforms == (pos = 1) => Init
StepConforms == [][[Next]_vars]_<<vars, trace, pos>>
=============================================================================
