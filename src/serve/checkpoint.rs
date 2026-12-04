//! Start-point checkpoints of a prefill, and the prefill target of one serving step. Pure arithmetic: the block cache
//! retains start points at these positions (`ServeBlockCache::finish_prefill_span`), serve slices its steps by them
//! (`step_pf_target`), and the standalone trace gate (`scripts/check-checkpoint-span-traces.sh`, specs
//! `ServeCheckpointSpan.tla` and `ServeCheckpointSpanTrace.tla`) compiles this file with the step planner alone.

/// Tokens per cache block (`crate::blocks::BLOCK`, asserted equal below).
pub const BLOCK: usize = 64;
#[cfg(not(standalone_checkpoint))]
const _: () = assert!(BLOCK == crate::blocks::BLOCK);

/// Periodic checkpoint stride for the first `EARLY_EVERY_LIMIT` tokens so shared system+tools
/// prompts (e.g. OpenCode ~8,500 tokens) are cached in large 2048-token tensor chunks.
pub const EARLY_EVERY_TOKENS: usize = 2048;
/// Above `EARLY_EVERY_LIMIT`, periodic checkpoints widen to 4096 tokens for full-chunk prefill.
pub const LATE_EVERY_TOKENS: usize = 4096;
pub const EARLY_EVERY_LIMIT: usize = 16384;

/// Start-point reasons (`crate::blockbook::{PROMPT, EVERY}`).
pub const PROMPT: u8 = 1;
pub const EVERY: u8 = 2;
#[cfg(not(standalone_checkpoint))]
const _: () = assert!(PROMPT == crate::blockbook::PROMPT && EVERY == crate::blockbook::EVERY);

/// True when `end` (a multiple of `BLOCK`) is a periodic `EVERY` checkpoint boundary.
pub fn is_every_checkpoint(end: usize) -> bool {
    if end == 0 || !end.is_multiple_of(BLOCK) {
        return false;
    }
    if end <= EARLY_EVERY_LIMIT {
        end.is_multiple_of(EARLY_EVERY_TOKENS)
    } else {
        end.is_multiple_of(LATE_EVERY_TOKENS)
    }
}

/// Compute the capped prefill target for the current step so `finish_prefill_span` lands
/// cleanly on checkpoint boundaries (`2048`-token / `4096`-token `EVERY` boundaries and the
/// prompt's final `((pf_end - 1) / 64) * 64` `PROMPT` boundary) where `get_cs()` matches `end`.
pub fn effective_pf_target(n_past: usize, pf_end: usize) -> usize {
    if n_past >= pf_end || pf_end == 0 {
        return pf_end;
    }
    let prompt_ckpt = ((pf_end - 1) / BLOCK) * BLOCK;
    if n_past >= prompt_ckpt {
        return pf_end;
    }
    let stride = if n_past < EARLY_EVERY_LIMIT { EARLY_EVERY_TOKENS } else { LATE_EVERY_TOKENS };
    let next_every = ((n_past / stride) + 1) * stride;
    next_every.min(prompt_ckpt)
}

/// The prefill target of one step when a span may run through a start-point checkpoint: the checkpoint after the next
/// one (or `pf_end`), so a span crosses at most one checkpoint. The engine keeps the conv state at the checkpoint it
/// crosses inside the step ([`span_checkpoint`]), and `ServeBlockCache::finish_prefill_span_through` retains the start
/// there as if the span had stopped. Without `through` it is [`effective_pf_target`]: every span stops at the checkpoint,
/// and a prompt's last partial block becomes a step of its own (most often a step alone, while every decoder waits).
pub fn step_pf_target(n_past: usize, pf_end: usize, through: bool) -> usize {
    let first = effective_pf_target(n_past, pf_end);
    if through && first > n_past && first < pf_end {
        effective_pf_target(first, pf_end)
    } else {
        first
    }
}

/// The start-point checkpoint a prefill span `[p0, p0 + t)` of a prompt ending at `pf_end` runs through: the one
/// [`effective_pf_target`] would have stopped it at, when that lies strictly inside the span.
pub fn span_checkpoint(p0: usize, t: usize, pf_end: usize) -> Option<usize> {
    let c = effective_pf_target(p0, pf_end);
    (c > p0 && c < p0 + t).then_some(c)
}

/// Why a start point is retained where a sealing prefill span ends (`0`: none). Only on a block boundary: `PROMPT` at
/// the prompt's last block boundary or its end, `EVERY` on the periodic stride for a lane off the approximate path.
pub fn start_reasons(end: usize, prompt_len: usize, approx_path: bool) -> u8 {
    if end == 0 || !end.is_multiple_of(BLOCK) {
        return 0;
    }
    let prompt_ckpt = (prompt_len.saturating_sub(1) / BLOCK) * BLOCK;
    let mut reasons = 0u8;
    if (prompt_ckpt > 0 && end == prompt_ckpt) || end == prompt_len {
        reasons |= PROMPT;
    }
    // An approximate lane keeps only its PROMPT start (and the turn-end start `seal_decode_block` saves):
    // intermediate EVERY starts would pin 16 Window blocks each across the card's tool gap, and Window
    // slots, not Full, run out first on the MacBook.
    if !approx_path && is_every_checkpoint(end) {
        reasons |= EVERY;
    }
    reasons
}

/// Whose conv state a finished part of a span leaves at its end.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StateAt {
    /// The state the engine kept inside the step after this many rows of the span (`Engine::kept_span_state`).
    Kept(usize),
    /// The lane's state at the end of the step (`get_cs`).
    End,
}

/// The parts a prefill span `[p0, p0 + t)` that ran through `ckpt` is finished as: the two spans the checkpoint used to
/// split it into, `[p0, ckpt)` with the state kept there and `[ckpt, p0 + t)` with the state at the end. Without a
/// checkpoint, the span itself. Each part is `(start, end, state)`.
pub fn finish_parts(p0: usize, t: usize, ckpt: Option<usize>) -> Vec<(usize, usize, StateAt)> {
    match ckpt {
        Some(c) => {
            assert!(c > p0 && c < p0 + t, "checkpoint {c} is not inside the span [{p0}, {})", p0 + t);
            vec![(p0, c, StateAt::Kept(c - p0)), (c, p0 + t, StateAt::End)]
        }
        None => vec![(p0, p0 + t, StateAt::End)],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_span_runs_through_one_checkpoint_and_finishes_as_the_split_spans() {
        // A tool result after an aligned restore: the body stops at the prompt checkpoint without `through`.
        assert_eq!(effective_pf_target(8448, 9860), 9856);
        assert_eq!(step_pf_target(8448, 9860, false), 9856);
        assert_eq!(step_pf_target(8448, 9860, true), 9860);
        assert_eq!(span_checkpoint(8448, 9860 - 8448, 9860), Some(9856));
        assert_eq!(
            finish_parts(8448, 9860 - 8448, Some(9856)),
            vec![(8448, 9856, StateAt::Kept(1408)), (9856, 9860, StateAt::End)]
        );
        // Two checkpoints ahead (EVERY at 10240, PROMPT at 12224): one crossing per span.
        assert_eq!(step_pf_target(8448, 12230, true), 12224);
        assert_eq!(span_checkpoint(8448, 12224 - 8448, 12230), Some(10240));
        // A span that stops short of, or at, the checkpoint crosses nothing.
        assert_eq!(span_checkpoint(8448, 9856 - 8448, 9860), None);
        assert_eq!(span_checkpoint(8448, 512, 9860), None);
        assert_eq!(finish_parts(8448, 512, None), vec![(8448, 8960, StateAt::End)]);
        // Already past the prompt checkpoint: the target is the end either way.
        assert_eq!(step_pf_target(9856, 9860, true), 9860);
        assert_eq!(step_pf_target(9856, 9860, false), 9860);
        // Start reasons: PROMPT at the last block boundary, EVERY off the approximate path only.
        assert_eq!(start_reasons(9856, 9860, true), PROMPT);
        assert_eq!(start_reasons(10240, 12230, false), EVERY);
        assert_eq!(start_reasons(10240, 12230, true), 0);
        assert_eq!(start_reasons(9860, 9860, false), 0);
        assert_eq!(start_reasons(2048, 2048, false), PROMPT | EVERY);
    }

    /// Exhaustive over small prompts: with `through`, the starts retained over a whole prefill are the split's, each
    /// span crosses at most one checkpoint, and no step is left with only the last partial block that the span before
    /// it had room for.
    #[test]
    fn through_keeps_every_start_and_crosses_one_checkpoint_per_span() {
        for budget in [64usize, 128, 2048, 4096] {
            for pf_end in (1..=9000).step_by(61) {
                for restore in [0usize, 64, 1024, 2048] {
                    if restore >= pf_end {
                        continue;
                    }
                    let walk = |through: bool| {
                        let (mut p, mut starts, mut steps) = (restore, Vec::new(), 0usize);
                        while p < pf_end {
                            let target = step_pf_target(p, pf_end, through);
                            let room = budget.min(target - p);
                            let t = if room < target - p { room / BLOCK * BLOCK } else { room };
                            assert!(t > 0);
                            let c = span_checkpoint(p, t, pf_end);
                            assert!(through || c.is_none(), "the split never crosses a checkpoint");
                            for (lo, hi, state) in finish_parts(p, t, c) {
                                assert!(lo < hi);
                                if start_reasons(hi, pf_end, false) != 0 {
                                    let at = match state {
                                        StateAt::Kept(m) => p + m,
                                        StateAt::End => p + t,
                                    };
                                    starts.push((hi, at));
                                }
                            }
                            p += t;
                            steps += 1;
                        }
                        (starts, steps)
                    };
                    let (split, split_steps) = walk(false);
                    let (thr, thr_steps) = walk(true);
                    assert_eq!(split, thr, "budget {budget} end {pf_end} restore {restore}");
                    assert!(thr.iter().all(|&(at, state)| at == state));
                    assert!(thr_steps <= split_steps);
                }
            }
        }
    }
}
