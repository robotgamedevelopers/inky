---------------------------- MODULE GpuStepTimeout ----------------------------
\* TLA+ model of the bounded Metal GPU step ceiling, nonterminal command-buffer pin-hold,
\* and scheduler queue preservation (`src/serve.rs`: `wait_committed_step_bounded`,
\* `await_terminal_or_worker_shutdown`, `fail_queued_jobs`, `shutdown_with_nonterminal_gpu`).
\*
\* Safety invariants:
\* - `PinSafety`: While a committed `MTLCommandBuffer` is nonterminal (`cb_status = "scheduled"`,
\*   including across `phase = "in_step"`, `phase = "pin_hold"`, and `phase = "stopped"`), every
\*   participating lane's KV/draft slots and permit remain strictly pinned (`step_lanes \subseteq pinned`)
\*   and disjoint from `queue` and `done`.
\* - `SlowStepUnderCeilingSucceeds`: Any slow GPU step completing at `elapsed <= StepCeiling`
\*   (e.g. 49-97 s under an explicit INK_GPU_STEP_TIMEOUT_SECS=300 override; default 30 s) finishes normally with zero failed step lanes.
\* - `QueuedPreservedAcrossCompletedPinHold`: Neither pre-existing queued requests nor requests
\*   arriving during `phase = "pin_hold"` are fast-failed while `cb_status = "scheduled"` or when
\*   the command buffer reaches `MTLCommandBufferStatus::Completed`; they remain in `queue` and
\*   are eligible for admission on the next scheduler step.
\* - `QueuedFailedOnGpuErrorOrShutdown`: When a timed-out command buffer terminates in
\*   `MTLCommandBufferStatus::Error` or the worker channel disconnects (`phase = "stopped"`),
\*   all uncancelled queued requests are drained and failed cleanly (`queue = {}`).
\* - `MetricsQueuedExact`: `metrics_queued` matches `Cardinality(queue)` across arrivals,
\*   client cancellations during `in_step` / `pin_hold`, admissions, and error/shutdown drains.
\*
\* Reversed witnesses (`Bug`):
\* - `"early_reclaim"` (`GpuStepTimeoutEarlyReclaim.cfg`) -> violates `PinSafety`
\* - `"fast_fail_queue"` (`GpuStepTimeoutFastFailQueue.cfg`) -> violates `QueuedPreservedAcrossCompletedPinHold`
\* - `"leak_queue_on_error"` (`GpuStepTimeoutLeakQueueOnError.cfg`) -> violates `QueuedFailedOnGpuErrorOrShutdown`
\* - `"bad_queued_count"` (`GpuStepTimeoutBadQueuedCount.cfg`) -> violates `MetricsQueuedExact`

EXTENDS Integers, FiniteSets

CONSTANTS MaxJobs, MaxLanes, StepCeiling, MaxTicks, Bug

ASSUME /\ MaxJobs \in Nat \ {0}
       /\ MaxLanes \in Nat \ {0}
       /\ StepCeiling \in Nat \ {0}
       /\ MaxTicks \in Nat /\ MaxTicks > StepCeiling
       /\ Bug \in {"none", "early_reclaim", "fast_fail_queue", "leak_queue_on_error", "bad_queued_count"}

Jobs == 1..MaxJobs
Phases == {"idle", "in_step", "pin_hold", "stopped"}
CbStates == {"none", "scheduled", "completed", "error"}

VARIABLES
    phase,
    cb_status,
    elapsed,
    next_job,
    step_lanes,
    pinned,
    queue,
    metrics_queued,
    done,
    failed,
    cancelled,
    completed_fast_failed,
    error_left_queued,
    under_ceiling_failed

vars == <<phase, cb_status, elapsed, next_job, step_lanes, pinned, queue, metrics_queued,
          done, failed, cancelled, completed_fast_failed, error_left_queued, under_ceiling_failed>>

TypeOK ==
    /\ phase \in Phases
    /\ cb_status \in CbStates
    /\ elapsed \in 0..MaxTicks
    /\ next_job \in 1..(MaxJobs + 1)
    /\ step_lanes \subseteq Jobs
    /\ Cardinality(step_lanes) <= MaxLanes
    /\ pinned \subseteq Jobs
    /\ queue \subseteq Jobs
    /\ metrics_queued \in 0..MaxJobs
    /\ done \subseteq Jobs
    /\ failed \subseteq Jobs
    /\ cancelled \subseteq Jobs
    /\ completed_fast_failed \in BOOLEAN
    /\ error_left_queued \in BOOLEAN
    /\ under_ceiling_failed \in BOOLEAN

PinSafety ==
    (cb_status = "scheduled") =>
        /\ step_lanes \subseteq pinned
        /\ pinned \cap queue = {}
        /\ pinned \cap done = {}

SlowStepUnderCeilingSucceeds == ~under_ceiling_failed
QueuedPreservedAcrossCompletedPinHold == ~completed_fast_failed
QueuedFailedOnGpuErrorOrShutdown == ~error_left_queued
MetricsQueuedExact == metrics_queued = Cardinality(queue)

Init ==
    /\ phase = "idle"
    /\ cb_status = "none"
    /\ elapsed = 0
    /\ next_job = 1
    /\ step_lanes = {}
    /\ pinned = {}
    /\ queue = {}
    /\ metrics_queued = 0
    /\ done = {}
    /\ failed = {}
    /\ cancelled = {}
    /\ completed_fast_failed = FALSE
    /\ error_left_queued = FALSE
    /\ under_ceiling_failed = FALSE

\* A new client request arrives into `rx`/`queue` while the worker is alive.
Arrive ==
    /\ phase \in {"idle", "in_step", "pin_hold"}
    /\ next_job <= MaxJobs
    /\ LET j == next_job IN
       /\ next_job' = next_job + 1
       /\ IF phase = "pin_hold" /\ Bug = "fast_fail_queue"
          THEN /\ queue' = queue
               /\ metrics_queued' = metrics_queued
               /\ failed' = failed \cup {j}
               /\ completed_fast_failed' = TRUE
          ELSE /\ queue' = queue \cup {j}
               /\ metrics_queued' = metrics_queued + 1
               /\ UNCHANGED <<failed, completed_fast_failed>>
    /\ UNCHANGED <<phase, cb_status, elapsed, step_lanes, pinned, done, cancelled,
                   error_left_queued, under_ceiling_failed>>

\* A queued client disconnects before admission (`discard_cancelled_jobs`).
CancelQueued ==
    /\ phase \in {"idle", "in_step", "pin_hold"}
    /\ queue # {}
    /\ \E j \in queue :
        /\ queue' = queue \ {j}
        /\ cancelled' = cancelled \cup {j}
        /\ metrics_queued' =
            IF phase = "pin_hold" /\ Bug = "bad_queued_count"
            THEN metrics_queued
            ELSE metrics_queued - 1
    /\ UNCHANGED <<phase, cb_status, elapsed, next_job, step_lanes, pinned, done, failed,
                   completed_fast_failed, error_left_queued, under_ceiling_failed>>

\* Admit up to `MaxLanes` queued jobs and commit a Metal GPU step.
BeginStep ==
    /\ phase = "idle"
    /\ queue # {}
    /\ \E batch \in SUBSET queue :
        /\ batch # {}
        /\ Cardinality(batch) <= MaxLanes
        /\ phase' = "in_step"
        /\ cb_status' = "scheduled"
        /\ elapsed' = 0
        /\ step_lanes' = batch
        /\ pinned' = batch
        /\ queue' = queue \ batch
        /\ metrics_queued' = metrics_queued - Cardinality(batch)
    /\ UNCHANGED <<next_job, done, failed, cancelled,
                   completed_fast_failed, error_left_queued, under_ceiling_failed>>

\* GPU step still executing within `StepCeiling`: advance step clock or cross ceiling into `pin_hold`.
StepTick ==
    /\ phase = "in_step"
    /\ cb_status = "scheduled"
    /\ elapsed < MaxTicks
    /\ LET next_e == elapsed + 1 IN
       /\ elapsed' = next_e
       /\ IF next_e <= StepCeiling
          THEN /\ UNCHANGED <<phase, pinned, queue, metrics_queued, failed, completed_fast_failed>>
          ELSE \* Exceeded `StepCeiling`: notify step lanes and enter `await_terminal_or_worker_shutdown`.
               /\ phase' = "pin_hold"
               /\ pinned' = IF Bug = "early_reclaim" THEN {} ELSE pinned
               /\ IF Bug = "fast_fail_queue" /\ queue # {}
                  THEN /\ failed' = failed \cup step_lanes \cup queue
                       /\ queue' = {}
                       /\ metrics_queued' = 0
                       /\ completed_fast_failed' = TRUE
                  ELSE /\ failed' = failed \cup step_lanes
                       /\ UNCHANGED <<queue, metrics_queued, completed_fast_failed>>
    /\ UNCHANGED <<cb_status, next_job, step_lanes, done, cancelled,
                   error_left_queued, under_ceiling_failed>>

\* Committed GPU step completes within `StepCeiling` (`wait_committed_step_bounded` -> `Ok(())`).
CompleteInStep ==
    /\ phase = "in_step"
    /\ cb_status = "scheduled"
    /\ elapsed <= StepCeiling
    /\ phase' = "idle"
    /\ cb_status' = "completed"
    /\ done' = done \cup step_lanes
    /\ under_ceiling_failed' = (under_ceiling_failed \/ (step_lanes \cap failed # {}))
    /\ step_lanes' = {}
    /\ pinned' = {}
    /\ UNCHANGED <<elapsed, next_job, queue, metrics_queued, failed, cancelled,
                   completed_fast_failed, error_left_queued>>

\* Committed GPU step faults directly within `StepCeiling` (`GpuWaitError::Terminal`):
\* step lanes fail and reclaim, while unrelated queued requests stay queued for next step.
ErrorInStep ==
    /\ phase = "in_step"
    /\ cb_status = "scheduled"
    /\ phase' = "idle"
    /\ cb_status' = "error"
    /\ failed' = failed \cup step_lanes
    /\ step_lanes' = {}
    /\ pinned' = {}
    /\ UNCHANGED <<elapsed, next_job, queue, metrics_queued, done, cancelled,
                   completed_fast_failed, error_left_queued, under_ceiling_failed>>

\* Timed-out nonterminal command buffer reaches `MTLCommandBufferStatus::Completed`:
\* pinned step lanes reclaim safely and `queue` is preserved intact!
PinHoldReachCompleted ==
    /\ phase = "pin_hold"
    /\ cb_status = "scheduled"
    /\ phase' = "idle"
    /\ cb_status' = "completed"
    /\ step_lanes' = {}
    /\ pinned' = {}
    /\ UNCHANGED <<elapsed, next_job, queue, metrics_queued, done, failed, cancelled,
                   completed_fast_failed, error_left_queued, under_ceiling_failed>>

\* Timed-out nonterminal command buffer reaches `MTLCommandBufferStatus::Error`:
\* pinned step lanes reclaim AND queued requests fail cleanly (`fail_queued_jobs`).
PinHoldReachError ==
    /\ phase = "pin_hold"
    /\ cb_status = "scheduled"
    /\ phase' = "idle"
    /\ cb_status' = "error"
    /\ step_lanes' = {}
    /\ pinned' = {}
    /\ IF Bug = "leak_queue_on_error"
       THEN /\ UNCHANGED <<queue, metrics_queued, failed>>
            /\ error_left_queued' = (error_left_queued \/ (queue # {}))
       ELSE /\ failed' = failed \cup queue
            /\ queue' = {}
            /\ metrics_queued' = 0
            /\ error_left_queued' = error_left_queued
    /\ UNCHANGED <<elapsed, next_job, done, cancelled,
                   completed_fast_failed, under_ceiling_failed>>

\* Worker channel disconnects during `pin_hold` while `cb` is still `scheduled`:
\* queued jobs fail cleanly, while `step_lanes` stay pinned in `Engine` until teardown completes `cb`.
PinHoldWorkerShutdown ==
    /\ phase = "pin_hold"
    /\ cb_status = "scheduled"
    /\ phase' = "stopped"
    /\ failed' = failed \cup queue
    /\ queue' = {}
    /\ metrics_queued' = 0
    /\ error_left_queued' = FALSE
    /\ UNCHANGED <<cb_status, elapsed, next_job, step_lanes, pinned, done, cancelled,
                   completed_fast_failed, under_ceiling_failed>>

\* `<Engine as Drop>::drop` waits for pinned nonterminal command buffer to finish before freeing buffers.
EngineTeardownComplete ==
    /\ phase = "stopped"
    /\ cb_status = "scheduled"
    /\ cb_status' = "completed"
    /\ step_lanes' = {}
    /\ pinned' = {}
    /\ UNCHANGED <<phase, elapsed, next_job, queue, metrics_queued, done, failed, cancelled,
                   completed_fast_failed, error_left_queued, under_ceiling_failed>>

Next ==
    \/ Arrive
    \/ CancelQueued
    \/ BeginStep
    \/ StepTick
    \/ CompleteInStep
    \/ ErrorInStep
    \/ PinHoldReachCompleted
    \/ PinHoldReachError
    \/ PinHoldWorkerShutdown
    \/ EngineTeardownComplete

Spec == Init /\ [][Next]_vars
=============================================================================
