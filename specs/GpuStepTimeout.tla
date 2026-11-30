---------------------------- MODULE GpuStepTimeout ----------------------------
\* The life of a committed GPU step and the memory it touches (src/serve.rs:
\* wait_committed_step_bounded, wait_step_or_exit, wait_for_gpu_completion,
\* the prefill, verify and decode steps' failure cleanup: fail_step,
\* rollback_verify, LaneS::release_job, release_cancelled_waiting).
\*
\* Jobs hold KV slots (a lane's blocks and buffers). The scheduler commits a
\* step over some jobs (submitted). The GPU writes those jobs' slots and the
\* shared batch scratch until it completes or faults, which it may do at any
\* time, including long after the deadline, or never (a wedged GPU). The
\* scheduler waits (waiting), polling before reading the clock, so a terminal
\* status seen at the deadline wins. A step that ended settles (completed): on
\* a fault its jobs fail and their slots are freed (released), and a later
\* admission may take them (reused); the next step reuses the scratch. A step
\* still running at the deadline (timed out) makes the process exit at once,
\* freeing nothing, for the supervisor to restart (exited). Jobs outside the
\* step may finish or be cancelled and free their slots at any time. The clock
\* is abstract: 0 at commit, Deadline = the step timeout.
\*
\* Reversed witnesses (Bug = "release" is the code before this fix: at the
\* deadline it failed the step's jobs, freed their slots and went on to the
\* next step while the GPU still ran the old one):
\*   GpuTimeoutRelease:  a slot is freed while its step is in flight -> NoReleaseInFlight
\*   GpuTimeoutReuse:    another job reuses a slot the step is still
\*                       writing (wrong replies)                     -> NoReuseInFlight
\*   GpuTimeoutScratch:  the next step reuses the batch scratch the
\*                       old step is still writing                   -> NoScratchReuseInFlight
\*   GpuWaitForever (Bug = "waitforever"): the trivially safe fix with no
\*                       deadline hangs forever on a wedged GPU      -> Settles (temporal)
EXTENDS Naturals, FiniteSets

CONSTANTS Slots, MaxJobs, Deadline, Bug
ASSUME /\ IsFiniteSet(Slots) /\ MaxJobs \in 1..5 /\ Deadline \in 1..3
       /\ Bug \in {"none", "release", "waitforever"}

Jobs == 1..MaxJobs
Free == 0

VARIABLES owner,     \* slot -> the job holding it, or Free
          nextJob,   \* the next job to admit
          pc,        \* scheduler: "idle", "waiting", "exited"
          clock,     \* time since the step's commit
          stepJobs,  \* the scheduler's view: jobs in the step it waits for
          gpu,       \* "idle", "running", "done", "fault"
          writes,    \* <<slot, job>> pairs the running step writes
          scratchRace \* a step was committed while an earlier one still ran (shared scratch)
vars == <<owner, nextJob, pc, clock, stepJobs, gpu, writes, scratchRace>>

Init == /\ owner = [s \in Slots |-> Free] /\ nextJob = 1 /\ pc = "idle" /\ clock = 0
        /\ stepJobs = {} /\ gpu = "idle" /\ writes = {} /\ scratchRace = FALSE

Live == {owner[s] : s \in Slots} \ {Free}
InFlight == gpu = "running"

\* admit a new job onto a free slot (a freed slot is reused here)
Admit == /\ pc = "idle" /\ nextJob <= MaxJobs
         /\ \E s \in Slots : owner[s] = Free /\ owner' = [owner EXCEPT ![s] = nextJob]
         /\ nextJob' = nextJob + 1
         /\ UNCHANGED <<pc, clock, stepJobs, gpu, writes, scratchRace>>

\* encode and commit a step over some live jobs, then wait for it; the GPU
\* runs one step after another, so a step committed while an earlier one runs
\* joins its writes and overwrites the scratch the earlier one is using
Submit == /\ pc = "idle"
          /\ \E js \in SUBSET Live :
                /\ js /= {}
                /\ stepJobs' = js
                /\ writes' = (IF InFlight THEN writes ELSE {})
                             \cup {<<s, owner[s]>> : s \in {t \in Slots : owner[t] \in js}}
          /\ scratchRace' = (scratchRace \/ InFlight)
          /\ gpu' = "running" /\ pc' = "waiting" /\ clock' = 0
          /\ UNCHANGED <<owner, nextJob>>

\* the GPU ends its work, at any time or never
GpuEnd == /\ InFlight
          /\ \E r \in {"done", "fault"} : gpu' = r
          /\ UNCHANGED <<owner, nextJob, pc, clock, stepJobs, writes, scratchRace>>

\* time passes during the wait
Tick == /\ pc = "waiting" /\ InFlight /\ clock < Deadline
        /\ clock' = clock + 1
        /\ UNCHANGED <<owner, nextJob, pc, stepJobs, gpu, writes, scratchRace>>

FreeJobs(js) == [s \in Slots |-> IF owner[s] \in js THEN Free ELSE owner[s]]

\* the wait returns: a completed step goes on, a faulted one fails its jobs (fail_step, rollback_verify)
Settle == /\ pc = "waiting" /\ gpu \in {"done", "fault"}
          /\ owner' = IF gpu = "fault" THEN FreeJobs(stepJobs) ELSE owner
          /\ pc' = "idle" /\ clock' = 0 /\ stepJobs' = {} /\ gpu' = "idle" /\ writes' = {}
          /\ UNCHANGED <<nextJob, scratchRace>>

\* still running at the deadline: exit at once, freeing nothing (wait_step_or_exit)
Exit == /\ Bug = "none"
        /\ pc = "waiting" /\ InFlight /\ clock = Deadline
        /\ pc' = "exited"
        /\ UNCHANGED <<owner, nextJob, clock, stepJobs, gpu, writes, scratchRace>>

\* Bug "release": the old wait returned a timeout; the step's jobs failed and the scheduler went on
TimeoutRelease == /\ Bug = "release"
                  /\ pc = "waiting" /\ InFlight /\ clock = Deadline
                  /\ owner' = FreeJobs(stepJobs)
                  /\ pc' = "idle" /\ clock' = 0 /\ stepJobs' = {}
                  /\ UNCHANGED <<nextJob, gpu, writes, scratchRace>>

\* the GPU's late end after the scheduler stopped tracking the step (Bug "release" only)
Forget == /\ pc = "idle" /\ gpu \in {"done", "fault"}
          /\ gpu' = "idle" /\ writes' = {}
          /\ UNCHANGED <<owner, nextJob, pc, clock, stepJobs, scratchRace>>

\* a job outside the step finishes or is cancelled (release_cancelled_waiting, LaneS::release_job)
Finish == /\ pc /= "exited"
          /\ \E j \in Live \ stepJobs : owner' = FreeJobs({j})
          /\ UNCHANGED <<nextJob, pc, clock, stepJobs, gpu, writes, scratchRace>>

Next == Admit \/ Submit \/ GpuEnd \/ Tick \/ Settle \/ Exit \/ TimeoutRelease \/ Forget \/ Finish
Spec == Init /\ [][Next]_vars /\ WF_vars(Tick) /\ WF_vars(Settle) /\ WF_vars(Exit)

TypeOK == /\ owner \in [Slots -> Jobs \cup {Free}] /\ nextJob \in 1..(MaxJobs + 1)
          /\ pc \in {"idle", "waiting", "exited"} /\ clock \in 0..Deadline
          /\ stepJobs \subseteq Jobs /\ gpu \in {"idle", "running", "done", "fault"}
          /\ writes \subseteq Slots \X Jobs /\ scratchRace \in BOOLEAN

\* no slot is reused while a step that wrote it is in flight
NoReuseInFlight == InFlight => \A w \in writes : owner[w[1]] \in {w[2], Free}
\* no slot is even released while a step that wrote it is in flight
NoReleaseInFlight == InFlight => \A w \in writes : owner[w[1]] = w[2]
\* no step reuses the batch scratch while an earlier step may still write it
NoScratchReuseInFlight == ~scratchRace
\* every wait ends: the step settles or the server exits for a restart
Settles == pc = "waiting" ~> pc \in {"idle", "exited"}
=============================================================================
