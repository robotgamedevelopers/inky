--------------------------- MODULE GroupAdmission ---------------------------
\* Admission and cancellation of `n`-choice chat requests (src/serve.rs:
\* AdmissionGate::acquire_group_with_cancel, LanePermit, job_group_events and
\* JobEvents::drop, push_queued, group_waits_for_lanes, and the scheduler's
\* cancelled-job discard and lane release).
\*
\* A request asks for Size[r] lanes (its `n`). It waits in one FIFO line of
\* tickets and the gate admits the head of the line only when all Size[r]
\* lanes fit: it then holds Size[r] permits, one per choice, each travelling
\* with its choice's job to the scheduler and released when that job is
\* dropped. All the choices reach the scheduler in one message and queue
\* contiguously; the scheduler starts the group's first choice only when there
\* is a free lane for each of its queued choices. The handler owns one
\* receiving end for all the choices; dropping it (client gone, write error,
\* any choice failing) marks every choice cancelled, and the scheduler then
\* discards cancelled queued jobs and releases cancelled lanes. A finished
\* request may arrive again, so a stream of single requests can keep coming.
\* Pool-pressure deferral and prefill sharing are outside this model.
\*
\* Bug selects a reversed witness, each a guard the code has:
\*   "partial"   the gate hands the head whatever lanes are free now, the
\*               rest later: AllOrNothing fails.
\*   "barge"     a later request whose lanes fit is admitted ahead of a
\*               waiting group: GroupEventuallyAdmitted fails (a stream of
\*               single requests starves the group; SpecFair).
\*   "cancelone" each choice has its own receiving end and only choice 1's
\*               is dropped: NoOrphanLane fails.
\*   "noreap"    the scheduler drops cancelled queued jobs but never releases
\*               a cancelled lane: CancelFreesAll fails (SpecFair).
\*
\* QueuedJobsFit shows why the scheduler's own group check never binds: every
\* queued or running job holds a permit and the gate never grants more permits
\* than lanes, so the free lanes always cover the queued jobs. The check stays
\* in the code as a second line (pool-pressure deferral, not modelled, can hold
\* a job back); dropping it here leaves every property green.
EXTENDS Integers, FiniteSets, Sequences, TLC

\* Groups are the requests with `n` = GroupSize; the others have `n` = 1.
CONSTANTS Req, Groups, GroupSize, Lanes, Bug
Size == [r \in Req |-> IF r \in Groups THEN GroupSize ELSE 1]
ASSUME /\ Groups \subseteq Req
       /\ Lanes \in Nat \ {0}
       /\ GroupSize \in 2..Lanes
       /\ Bug \in {"none", "partial", "barge", "cancelone", "noreap"}

MaxN == CHOOSE m \in {Size[r] : r \in Req} : \A r \in Req : Size[r] <= m
Choices(r) == 1..Size[r]

\* status: idle (not sent), waiting (ticket in line), admitted (holds permits),
\* gone (the handler has returned after admission), refused (left the line).
\* job[r][i]: none, queued (scheduler queue), running (on a lane), freed.
\* sq: the scheduler's FIFO queue of <<request, choice>> jobs.
VARIABLES status, line, held, job, cancel, sq
vars == <<status, line, held, job, cancel, sq>>

Min2(a, b) == IF a < b THEN a ELSE b

Held == LET F[S \in SUBSET Req] ==
              IF S = {} THEN 0
              ELSE LET r == CHOOSE x \in S : TRUE IN held[r] + F[S \ {r}]
        IN F[Req]
Running(r) == {i \in Choices(r) : job[r][i] = "running"}
Queued(r) == {i \in Choices(r) : job[r][i] = "queued"}
Live(r) == Running(r) \cup Queued(r)
BusyLanes == LET F[S \in SUBSET Req] ==
                   IF S = {} THEN 0
                   ELSE LET r == CHOOSE x \in S : TRUE IN Cardinality(Running(r)) + F[S \ {r}]
             IN F[Req]
Drop(s, r) == SelectSeq(s, LAMBDA x : x # r)
Enqueue(r) == [k \in 1..Size[r] |-> <<r, k>>]
\* the free lanes are those no running job holds
Free == Lanes - BusyLanes

TypeOK ==
  /\ status \in [Req -> {"idle", "waiting", "admitted", "gone", "refused"}]
  /\ line \in Seq(Req)
  /\ held \in [Req -> 0..MaxN]
  /\ job \in [Req -> [1..MaxN -> {"none", "queued", "running", "freed"}]]
  /\ cancel \in [Req -> [1..MaxN -> BOOLEAN]]
  /\ sq \in Seq(Req \X (1..MaxN))

Init ==
  /\ status = [r \in Req |-> "idle"]
  /\ line = <<>>
  /\ held = [r \in Req |-> 0]
  /\ job = [r \in Req |-> [i \in 1..MaxN |-> "none"]]
  /\ cancel = [r \in Req |-> [i \in 1..MaxN |-> FALSE]]
  /\ sq = <<>>

\* a request takes a ticket at the back of the line
Arrive(r) ==
  /\ status[r] = "idle"
  /\ status' = [status EXCEPT ![r] = "waiting"]
  /\ line' = Append(line, r)
  /\ UNCHANGED <<held, job, cancel, sq>>

\* the head of the line takes all its lanes and sends every choice's job in
\* one message (push_queued)
Admit(r) ==
  /\ status[r] = "waiting"
  /\ \/ /\ line # <<>> /\ Head(line) = r
        /\ IF Bug = "partial"
             THEN Held < Lanes
             ELSE Held + Size[r] <= Lanes
     \/ /\ Bug = "barge"
        /\ Held + Size[r] <= Lanes
  /\ LET take == IF Bug = "partial" THEN Min2(Lanes - Held, Size[r]) ELSE Size[r] IN
       /\ held' = [held EXCEPT ![r] = take]
       /\ IF take = Size[r]
            THEN /\ status' = [status EXCEPT ![r] = "admitted"]
                 /\ line' = Drop(line, r)
                 /\ job' = [job EXCEPT ![r] = [i \in 1..MaxN |-> IF i <= Size[r] THEN "queued" ELSE "none"]]
                 /\ sq' = sq \o Enqueue(r)
            ELSE UNCHANGED <<status, line, job, sq>>
  /\ UNCHANGED cancel

\* "partial": the remaining lanes come later
AdmitRest(r) ==
  /\ Bug = "partial"
  /\ status[r] = "waiting" /\ held[r] > 0
  /\ Held < Lanes
  /\ LET take == Min2(Lanes - Held, Size[r] - held[r]) IN
       /\ held' = [held EXCEPT ![r] = @ + take]
       /\ IF held[r] + take = Size[r]
            THEN /\ status' = [status EXCEPT ![r] = "admitted"]
                 /\ line' = Drop(line, r)
                 /\ job' = [job EXCEPT ![r] = [i \in 1..MaxN |-> IF i <= Size[r] THEN "queued" ELSE "none"]]
                 /\ sq' = sq \o Enqueue(r)
            ELSE UNCHANGED <<status, line, job, sq>>
  /\ UNCHANGED cancel

\* a waiting client leaves or times out: its ticket goes (WaiterGuard), it
\* holds nothing ("partial" returns what it had taken)
Refuse(r) ==
  /\ status[r] = "waiting"
  /\ status' = [status EXCEPT ![r] = "refused"]
  /\ line' = Drop(line, r)
  /\ held' = [held EXCEPT ![r] = 0]
  /\ UNCHANGED <<job, cancel, sq>>

\* the handler returns after admission (client gone, write failed, a choice
\* failed, or every choice answered): dropping JobEvents cancels every choice
Leave(r) ==
  /\ status[r] = "admitted"
  /\ status' = [status EXCEPT ![r] = "gone"]
  /\ cancel' = [cancel EXCEPT ![r] =
                  [i \in 1..MaxN |-> IF Bug = "cancelone" THEN @[i] \/ i = 1 ELSE TRUE]]
  /\ UNCHANGED <<line, held, job, sq>>

\* the scheduler starts the job at the head of its queue, and with it the
\* rest of that request's queued choices (they queue contiguously), only when
\* there is a free lane for each of them (group_waits_for_lanes); a request
\* behind waits its turn.
StartGroup(r) ==
  /\ sq # <<>> /\ Head(sq)[1] = r /\ ~cancel[r][Head(sq)[2]]
  /\ Free > 0
  /\ LET run == Cardinality(Queued(r))
          take == run
          started == {sq[k][2] : k \in 1..take}
      IN /\ take <= Free /\ take <= Len(sq) /\ \A k \in 1..take : sq[k][1] = r
         /\ job' = [job EXCEPT ![r] = [i \in 1..MaxN |-> IF i \in started THEN "running" ELSE @[i]]]
         /\ sq' = SubSeq(sq, take + 1, Len(sq))
  /\ UNCHANGED <<status, line, held, cancel>>

\* a running choice finishes on its own; its job and permit are dropped
Finish(r, i) ==
  /\ job[r][i] = "running" /\ ~cancel[r][i]
  /\ job' = [job EXCEPT ![r][i] = "freed"]
  /\ held' = [held EXCEPT ![r] = @ - 1]
  /\ UNCHANGED <<status, line, cancel, sq>>

\* the scheduler drops a cancelled queued job (discard_cancelled_jobs) or
\* releases a cancelled lane (release_job)
Reap(r, i) ==
  /\ job[r][i] \in IF Bug = "noreap" THEN {"queued"} ELSE {"queued", "running"}
  /\ cancel[r][i]
  /\ job' = [job EXCEPT ![r][i] = "freed"]
  /\ held' = [held EXCEPT ![r] = @ - 1]
  /\ sq' = SelectSeq(sq, LAMBDA x : x # <<r, i>>)
  /\ UNCHANGED <<status, line, cancel>>

\* once every choice is freed the client may send another request
Again(r) ==
  /\ \/ status[r] = "refused"
     \/ status[r] = "gone" /\ Live(r) = {}
  /\ status' = [status EXCEPT ![r] = "idle"]
  /\ job' = [job EXCEPT ![r] = [i \in 1..MaxN |-> "none"]]
  /\ cancel' = [cancel EXCEPT ![r] = [i \in 1..MaxN |-> FALSE]]
  /\ UNCHANGED <<line, held, sq>>

\* the handler of a request whose choices have all finished returns
Answered(r) ==
  /\ status[r] = "admitted"
  /\ \A i \in Choices(r) : job[r][i] = "freed"
  /\ Leave(r)

Next ==
  \E r \in Req :
    \/ Arrive(r) \/ Admit(r) \/ AdmitRest(r) \/ Refuse(r) \/ Leave(r) \/ Again(r)
    \/ StartGroup(r)
    \/ \E i \in Choices(r) : Finish(r, i) \/ Reap(r, i)

Spec == Init /\ [][Next]_vars

\* Clients may arrive, leave and come back as they like; the server admits the
\* head of the line, runs and finishes jobs and reaps cancelled ones.
SpecFair ==
  /\ Spec
  /\ \A r \in Req :
       /\ WF_vars(Admit(r))
       /\ WF_vars(Answered(r))
       /\ WF_vars(Again(r))
       /\ WF_vars(StartGroup(r))
       /\ \A i \in Choices(r) : WF_vars(Finish(r, i)) /\ WF_vars(Reap(r, i))

\* ---- properties ----

\* a request not yet admitted holds no lane
AllOrNothing == \A r \in Req : status[r] \in {"idle", "waiting", "refused"} => held[r] = 0

\* a request's lanes come all at once: none, then all Size[r] of them
AdmitAllAtOnce == [][\A r \in Req : held'[r] > held[r] => held[r] = 0 /\ held'[r] = Size[r]]_vars

\* admitted lanes never exceed the server's lanes
WithinLanes == Held <= Lanes /\ BusyLanes <= Lanes

\* a permit travels with its choice's job: exactly the live jobs hold permits
PermitsFollowJobs ==
  \A r \in Req : status[r] \in {"admitted", "gone"} => held[r] = Cardinality(Live(r))

\* no orphaned lane: once the handler is gone, every choice still queued or
\* on a lane is marked cancelled, so the scheduler frees it
NoOrphanLane ==
  \A r \in Req : status[r] = "gone" => \A i \in Live(r) : cancel[r][i]

\* the free lanes always cover the queued jobs
QueuedJobsFit ==
  LET F[S \in SUBSET Req] ==
        IF S = {} THEN 0
        ELSE LET r == CHOOSE x \in S : TRUE IN Cardinality(Queued(r)) + F[S \ {r}]
  IN F[Req] <= Free

\* a group's choices are not split between lanes and the queue
GroupStartsTogether == \A r \in Req : Running(r) # {} => Queued(r) = {}

\* every lane of a cancelled request is eventually freed
CancelFreesAll == \A r \in Req : (status[r] = "gone") ~> (Live(r) = {})

\* a waiting group is admitted unless its client leaves first
GroupEventuallyAdmitted ==
  \A r \in Req : Size[r] > 1 => ((status[r] = "waiting") ~> (status[r] # "waiting"))
=============================================================================
