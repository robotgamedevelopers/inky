------------------------ MODULE VerifyWindowRingTrace ------------------------
\* Runtime trace conformance spec binding `ServeBlockCache::finish_verify_span_and_sync`
\* (`src/serve/block_cache.rs`), `verify::finish_verify_rollback_and_sync` (`src/verify.rs`),
\* and `engine::{sync_span_table_slices, sync_committed_table_slices}` (`src/engine.rs`)
\* to `VerifyWindowRing.tla` at production `BlockSize = 64`, `Window = 1024`, `MaxK = 3`,
\* `MaxPos = 1280`, `WinPoolCap = 18`.

EXTENDS VerifyWindowRing, VerifyWindowRingTraceData

VARIABLES traceIdx, step
tvars == <<vars, traceIdx, step>>

CurTrace == VerifyWindowTraces[traceIdx]

SeqToBlockFn(sq) == [b \in Blocks |-> sq[b + 1]]
SeqToSlotFn(sq)  == [s \in WinSlots |-> sq[s]]

MatchesRow(ph, p, vk, wt, wg, pu, row) ==
    /\ ph = row.phase
    /\ p  = row.pos
    /\ vk = row.verifyK
    /\ wt = SeqToBlockFn(row.winTbl)
    /\ wg = SeqToBlockFn(row.winGpu)
    /\ pu = SeqToSlotFn(row.poolUsed)

StepOp(row) ==
    CASE row.op = "span"         -> AdvanceSpan(row.spanT)
      [] row.op = "verify-start" -> StartVerify(row.verifyK)
      [] row.op = "verify-prune" -> PruneAfterVerify(row.nKeep)
      [] row.op = "verify-sync"  -> SyncAfterVerify

TInit ==
    /\ traceIdx \in 1..Len(VerifyWindowTraces)
    /\ Init
    /\ MatchesRow(phase, pos, verifyK, winTbl, winGpu, poolUsed, CurTrace[1])
    /\ step = 1

TNext ==
    \/ /\ step < Len(CurTrace)
       /\ LET row == CurTrace[step + 1]
          IN /\ StepOp(row)
             /\ MatchesRow(phase', pos', verifyK', winTbl', winGpu', poolUsed', row)
       /\ step' = step + 1
       /\ UNCHANGED traceIdx
    \/ /\ step = Len(CurTrace)
       /\ UNCHANGED tvars

TSpec == TInit /\ [][TNext]_tvars
=============================================================================
