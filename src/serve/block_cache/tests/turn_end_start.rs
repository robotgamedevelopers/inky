//! The turn-end start. A lane keeps the `cs` of its last decode block boundary, and `release_lane` saves a
//! start there, so the card's next turn binds past this turn's reply and prefills only what is new.
//!
//! The start at `end = 64k` binds Window blocks `k-16 .. k-1`. The lane's own table needs block `k-16` only
//! until it has written position `end + 62`: `first_live_window_block_at(end + 63) = k - 15`. So the table
//! drops that block one token before the next boundary, and a reply whose last written position is
//! `end + 62` used to lose its turn-end start (one turn in 64 with single-token steps, and most turns once a
//! step can cross a boundary without landing on it).
//!
//! Every test here drives a lane the way `serve.rs` does, ends the reply at each of the 64 offsets past a block
//! boundary, and then runs the card's next turn: it must bind the start at the reply's last boundary and
//! prefill from there with every Window block its first step reads in place.
use super::*;
use crate::blocks::{validate_span_blocks_at, CLEARED_GPU_TABLE_ENTRY};

const TABLE_BLOCKS: u32 = 96;

fn card() -> u64 {
    approx_twin("test-salt", 0, Some("card-turn-end"))
}

/// The conversation is one fixed token stream: a turn's prompt is a prefix of it, and so is its reply.
fn conv(len: usize) -> Vec<u32> {
    (0..len as u32).map(|i| 1_000 + i).collect()
}

/// A `cs` that names the position it was read at.
fn cs_at(pos: usize) -> Vec<u8> {
    (pos as u64).to_le_bytes().to_vec()
}

fn fresh() -> (ServeBlockCache, BlockPools) {
    let mut cache = ServeBlockCache::new();
    cache.set_approx_retain(true);
    (cache, BlockPools::records_only_with_capacities(256, 256, 2).unwrap())
}

/// One lane in one turn.
struct Turn {
    tbl: BlockTable,
    st: LaneBlockState,
    /// The prompt, then every token sampled so far: `history[p]` is the token whose K/V position `p` holds.
    history: Vec<u32>,
    full_gpu: Vec<u64>,
    win_gpu: Vec<u64>,
    /// Where the turn bound, and the `cs` the start carried.
    bound: Option<(usize, Vec<u8>)>,
    /// The last block boundary a step ended on exactly (the prompt start until a decode step lands on one).
    landed: usize,
}

impl Turn {
    /// Admit the card's turn with a prompt of `prompt_len` tokens: bind, then prefill to the end of the prompt
    /// in the spans `serve.rs` uses. Every span must find the Window blocks it reads.
    fn begin(cache: &mut ServeBlockCache, pools: &mut BlockPools, prompt_len: usize) -> Turn {
        Turn::begin_in(cache, pools, prompt_len, TABLE_BLOCKS)
    }

    /// As `begin`, on a lane whose context is `table_blocks` blocks.
    fn begin_in(cache: &mut ServeBlockCache, pools: &mut BlockPools, prompt_len: usize, table_blocks: u32) -> Turn {
        let prompt = conv(prompt_len);
        let mut tbl = BlockTable::new(table_blocks).unwrap();
        let mut st = LaneBlockState { owner: card(), ..Default::default() };
        let bound = cache.match_and_bind(pools, &mut tbl, &mut st, &prompt);
        let mut p = bound.as_ref().map_or(0, |b| b.0);
        while p < prompt_len {
            let next = effective_pf_target(p, prompt_len);
            cache.ensure_span_blocks(pools, &mut tbl, p, next - p).unwrap();
            validate_span_blocks_at(&tbl, pools, p, next - p, WINDOW, BLOCK).expect("a prefill span reads live blocks");
            cache.finish_prefill_span(pools, &mut tbl, &mut st, &prompt, p, next - p, || cs_at(next));
            p = next;
        }
        let landed = if prompt_len.is_multiple_of(BLOCK) { prompt_len } else { (prompt_len - 1) / BLOCK * BLOCK };
        let mut history = prompt;
        history.push(1_000 + prompt_len as u32); // sampled at the end of prefill
        Turn {
            tbl,
            st,
            history,
            full_gpu: vec![CLEARED_GPU_TABLE_ENTRY; table_blocks as usize],
            win_gpu: vec![CLEARED_GPU_TABLE_ENTRY; table_blocks as usize],
            bound,
            landed,
        }
    }

    fn written(&self) -> usize {
        self.st.written
    }

    fn sample(&mut self) {
        self.history.push(1_000 + self.history.len() as u32);
    }

    /// One single-token decode step, as the scheduler's decode branch books it.
    fn decode(&mut self, cache: &mut ServeBlockCache, pools: &mut BlockPools) {
        let pos = self.st.written;
        cache.ensure_span_blocks(pools, &mut self.tbl, pos, 1).unwrap();
        validate_span_blocks_at(&self.tbl, pools, pos, 1, WINDOW, BLOCK).expect("a decode step reads live blocks");
        cache.finish_decode_span(pools, &mut self.tbl, &mut self.st, pos);
        cache.seal_decode_block(pools, &self.tbl, &mut self.st, &self.history, pos, || cs_at(pos + 1));
        if (pos + 1).is_multiple_of(BLOCK) {
            self.landed = pos + 1;
        }
        self.sample();
    }

    /// One DSpark verify step of `1 + k` positions that keeps `n_keep` of them (`0` is a cancelled step), as the
    /// scheduler's verify branch books it.
    fn verify(&mut self, cache: &mut ServeBlockCache, pools: &mut BlockPools, k: usize, n_keep: usize) {
        assert!(n_keep <= 1 + k);
        let p0 = self.st.written;
        let alloc = cache.ensure_span_blocks_tracking(pools, &mut self.tbl, p0, 1 + k).unwrap();
        validate_span_blocks_at(&self.tbl, pools, p0, 1 + k, WINDOW, BLOCK).expect("a verify step reads live blocks");
        cache
            .finish_verify_span_to_slices(
                pools,
                &mut self.tbl,
                &mut self.st,
                &alloc,
                p0,
                n_keep,
                &mut self.full_gpu,
                &mut self.win_gpu,
            )
            .expect("finalize the verify step");
        if n_keep == 0 {
            return;
        }
        while self.history.len() < p0 + n_keep {
            self.sample();
        }
        cache.seal_decode_block(pools, &self.tbl, &mut self.st, &self.history, p0 + n_keep - 1, || cs_at(p0 + n_keep));
        if (p0 + n_keep).is_multiple_of(BLOCK) {
            self.landed = p0 + n_keep;
        }
        self.sample();
    }

    /// End the turn: release the lane with its committed tokens. Returns how many tokens the lane had written.
    fn end(mut self, cache: &mut ServeBlockCache, pools: &mut BlockPools, cancelled: bool) -> usize {
        let written = self.st.written;
        let committed = self.history[..written].to_vec();
        cache.release_lane_with_toks(pools, &mut self.tbl, &mut self.st, Some(&committed), cancelled);
        written
    }
}

/// The card's next turn, whose prompt is the first `prompt_len` tokens of the conversation: where it binds and
/// the `cs` it resumes with. Its prefill runs to the end of the prompt, so the bound Window blocks are read.
fn next_turn_binds(cache: &mut ServeBlockCache, pools: &mut BlockPools, prompt_len: usize) -> (usize, Vec<u8>) {
    let turn = Turn::begin(cache, pools, prompt_len);
    let bound = turn.bound.clone().unwrap_or((0, Vec::new()));
    turn.end(cache, pools, false);
    bound
}

fn drain(mut cache: ServeBlockCache, mut pools: BlockPools) {
    cache.shutdown(&mut pools);
    assert_zero_pool_leaks(&pools);
}

/// Prompts that end before, on and after a block boundary. All are past 1,087 tokens, so the lane's Window
/// has slid and its table is pruning as it decodes.
const PROMPTS: [usize; 4] = [1_500, 1_536, 1_599, 2_113];

#[test]
fn single_token_reply_ending_at_every_offset_leaves_a_start_at_its_last_block_boundary() {
    // Red before the fix at offset 63 for every prompt: the next turn binds the prompt start instead.
    let mut dropped = Vec::new();
    for prompt_len in PROMPTS {
        for offset in 0..BLOCK {
            let (mut cache, mut pools) = fresh();
            let mut turn = Turn::begin(&mut cache, &mut pools, prompt_len);
            // Decode past two block boundaries and stop `offset` tokens after the third.
            let end = (prompt_len / BLOCK + 3) * BLOCK + offset;
            while turn.written() < end {
                turn.decode(&mut cache, &mut pools);
            }
            let written = turn.end(&mut cache, &mut pools, false);
            assert_eq!(written, end);
            let last_boundary = end / BLOCK * BLOCK;
            let (at, cs) = next_turn_binds(&mut cache, &mut pools, end + 100);
            if (at, &cs) != (last_boundary, &cs_at(last_boundary)) {
                dropped.push((prompt_len, offset, at));
            }
            drain(cache, pools);
        }
    }
    assert!(dropped.is_empty(), "turn-end start not saved: (prompt, offset past the boundary, next turn bound at) {dropped:?}");
}

#[test]
fn a_reply_shorter_than_a_block_resumes_from_the_prompt_start() {
    // No decode boundary, so no turn-end start is due: the prompt start is the reply's last block boundary.
    for prompt_len in PROMPTS {
        let (mut cache, mut pools) = fresh();
        let mut turn = Turn::begin(&mut cache, &mut pools, prompt_len);
        let prompt_start = turn.landed;
        let end = prompt_start + BLOCK - 1;
        while turn.written() < end {
            turn.decode(&mut cache, &mut pools);
        }
        turn.end(&mut cache, &mut pools, false);
        let (at, cs) = next_turn_binds(&mut cache, &mut pools, end + 100);
        assert_eq!((at, cs), (prompt_start, cs_at(prompt_start)), "prompt {prompt_len}");
        drain(cache, pools);
    }
}

#[test]
fn second_turn_reply_ending_at_every_offset_leaves_a_start_at_its_last_block_boundary() {
    // The lane of a card's later turn starts on its approximate path, bound to the turn before's start.
    // Red before the fix at offset 63.
    let mut dropped = Vec::new();
    for offset in 0..BLOCK {
        let (mut cache, mut pools) = fresh();
        let mut one = Turn::begin(&mut cache, &mut pools, 1_500);
        while one.written() < 1_700 {
            one.decode(&mut cache, &mut pools);
        }
        one.end(&mut cache, &mut pools, false);
        // Turn 2: turn 1's 1,700 tokens and a 300-token tool result.
        let mut two = Turn::begin(&mut cache, &mut pools, 2_000);
        assert_eq!(two.bound.as_ref().map(|b| b.0), Some(1_664), "turn 2 resumes past turn 1's reply");
        assert!(two.st.approx_path);
        let end = 2_176 + offset;
        while two.written() < end {
            two.decode(&mut cache, &mut pools);
        }
        two.end(&mut cache, &mut pools, false);
        let last_boundary = end / BLOCK * BLOCK;
        let (at, cs) = next_turn_binds(&mut cache, &mut pools, end + 100);
        if (at, &cs) != (last_boundary, &cs_at(last_boundary)) {
            dropped.push((offset, at));
        }
        drain(cache, pools);
    }
    assert!(dropped.is_empty(), "turn-end start not saved: (offset past the boundary, next turn bound at) {dropped:?}");
}

/// The kept lengths of successive verify steps of `1 + K` positions.
const K: usize = 4;
const SHAPES: [(&str, &[usize]); 5] = [
    ("every step keeps 2", &[2]),
    ("every step keeps 3", &[3]),
    ("every step keeps 5", &[5]),
    ("mixed 1,3,5,2,4", &[1, 3, 5, 2, 4]),
    ("mixed 5,5,1", &[5, 5, 1]),
];

#[test]
fn verify_step_reply_keeps_the_start_of_the_last_boundary_a_step_landed_on() {
    // A verify step reads `cs` only where it ends, so a checkpoint exists only where a step lands exactly on a
    // block boundary, and it then waits for the release however far the lane decodes past it. Red before the fix
    // whenever the reply ends 63 or more tokens past that boundary: the lane has pruned a Window block the start
    // binds, and the next turn falls back to the prompt start.
    let mut dropped = Vec::new();
    let mut ran = 0usize;
    for (name, shape) in SHAPES {
        for prompt_len in PROMPTS {
            for offset in 0..BLOCK {
                let (mut cache, mut pools) = fresh();
                let mut turn = Turn::begin(&mut cache, &mut pools, prompt_len);
                let end = (prompt_len / BLOCK + 3) * BLOCK + offset;
                let mut step = 0usize;
                while turn.written() < end {
                    let n_keep = shape[step % shape.len()].min(end - turn.written());
                    turn.verify(&mut cache, &mut pools, K, n_keep);
                    step += 1;
                }
                let landed = turn.landed;
                turn.end(&mut cache, &mut pools, false);
                let (at, cs) = next_turn_binds(&mut cache, &mut pools, end + 100);
                if (at, &cs) != (landed, &cs_at(landed)) {
                    dropped.push((name, prompt_len, offset, landed, at));
                }
                ran += 1;
                drain(cache, pools);
            }
        }
    }
    assert!(
        dropped.is_empty(),
        "{} of {ran} replies lost their checkpoint: (shape, prompt, offset, last landed boundary, next turn bound at) {:?}",
        dropped.len(),
        &dropped[..dropped.len().min(24)]
    );
}

#[test]
fn forced_close_between_verify_steps_ending_at_every_offset_keeps_its_last_checkpoint() {
    // A thinking-cap forced close decides its tokens, so DSpark does not draft them: the reply is verify steps,
    // then single-token steps for the close, then verify steps again. Single-token steps land on every boundary.
    let mut dropped = Vec::new();
    for offset in 0..BLOCK {
        let (mut cache, mut pools) = fresh();
        let mut turn = Turn::begin(&mut cache, &mut pools, 1_500);
        let end = 1_728 + offset;
        let close_at = 1_590;
        while turn.written() < close_at {
            let n_keep = 3.min(close_at - turn.written());
            turn.verify(&mut cache, &mut pools, K, n_keep);
        }
        for _ in 0..12 {
            turn.decode(&mut cache, &mut pools); // the close crosses 1,600 one token at a time
        }
        while turn.written() < end {
            let n_keep = 5.min(end - turn.written());
            turn.verify(&mut cache, &mut pools, K, n_keep);
        }
        let landed = turn.landed;
        assert!(landed >= 1_600);
        turn.end(&mut cache, &mut pools, false);
        let (at, cs) = next_turn_binds(&mut cache, &mut pools, end + 100);
        if (at, &cs) != (landed, &cs_at(landed)) {
            dropped.push((offset, landed, at));
        }
        drain(cache, pools);
    }
    assert!(dropped.is_empty(), "checkpoint lost: (offset, last landed boundary, next turn bound at) {dropped:?}");
}

#[test]
fn cancelled_turn_at_every_offset_keeps_its_last_checkpoint_and_its_prompt_start() {
    // A client that goes away mid-reply: the lane is released as cancelled. What it decoded is still the
    // conversation's, so a continuation binds the last boundary; a retry of the same prompt binds the prompt start.
    let mut dropped = Vec::new();
    for offset in 0..BLOCK {
        for cancelled_in_verify in [false, true] {
            let (mut cache, mut pools) = fresh();
            let mut turn = Turn::begin(&mut cache, &mut pools, 1_500);
            let prompt_start = turn.landed;
            let end = 1_664 + offset;
            while turn.written() < end {
                turn.decode(&mut cache, &mut pools);
            }
            if cancelled_in_verify {
                turn.verify(&mut cache, &mut pools, K, 0); // the step is rolled back whole
            }
            assert_eq!(turn.written(), end);
            turn.end(&mut cache, &mut pools, true);
            let retry = next_turn_binds(&mut cache, &mut pools, 1_500);
            assert_eq!(retry, (prompt_start, cs_at(prompt_start)), "a retry resumes from the prompt start");
            let last_boundary = end / BLOCK * BLOCK;
            let (at, cs) = next_turn_binds(&mut cache, &mut pools, end + 100);
            if (at, &cs) != (last_boundary, &cs_at(last_boundary)) {
                dropped.push((offset, cancelled_in_verify, at));
            }
            drain(cache, pools);
        }
    }
    assert!(dropped.is_empty(), "turn-end start not saved: (offset, cancelled in a verify step, bound at) {dropped:?}");
}

#[test]
fn reply_at_the_length_limit_at_every_offset_leaves_a_start_at_its_last_block_boundary() {
    // The lane's last position is two short of its context (`n_past + 2 >= max_ctx` ends the turn as "length"):
    // nothing is left to allocate, and the start must still be saved. Red before the fix at offset 63.
    let mut dropped = Vec::new();
    for offset in 0..BLOCK {
        let (mut cache, mut pools) = fresh();
        let max_ctx = 2_240 + offset + 2;
        let blocks = u32::try_from(max_ctx.div_ceil(BLOCK)).unwrap();
        let mut turn = Turn::begin_in(&mut cache, &mut pools, 2_113, blocks);
        while turn.written() + 2 < max_ctx {
            turn.decode(&mut cache, &mut pools);
        }
        let end = turn.end(&mut cache, &mut pools, false);
        assert_eq!(end, 2_240 + offset);
        let last_boundary = end / BLOCK * BLOCK;
        let (at, cs) = next_turn_binds(&mut cache, &mut pools, end + 1);
        if (at, &cs) != (last_boundary, &cs_at(last_boundary)) {
            dropped.push((offset, at));
        }
        drain(cache, pools);
    }
    assert!(dropped.is_empty(), "turn-end start not saved: (offset past the boundary, next turn bound at) {dropped:?}");
}
