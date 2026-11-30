------------------------ MODULE VerifyWindowRingTrace ------------------------
\* Runtime trace conformance spec binding `src/blocks.rs` (`BlockPools`,
\* `BlockTable`, `first_live_window_block_at`, `validate_span_blocks_at`,
\* `validate_committed_blocks_at`, and `sync_dirty_to_slice`) to
\* `VerifyWindowRing.tla` (`Bug = "none"`, `BlockSize = 2`, `Window = 4`,
\* `MaxK = 2`, `MaxPos = 10`, `WinPoolCap = 3`).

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
