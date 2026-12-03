//! CPU DSpark Markov/RNN head, the last stage of the loaded drafter GGUF (llama.cpp `build_dspark_markov_head`).
//!
//! The suffix proposer stays the first try. This head runs only when that suffix misses and the
//! caller supplies `f_rnn` (the fused target hidden of the last committed token) plus one hidden
//! row and one base-logit row per block slot. A missing `f_rnn` drafts nothing.
//!
//! Inkling does not sample the anchor slot (`dflash.sample_from_anchor = false`). Slot 0 is the
//! committed token. Draft tokens are the greedy argmax of `base + bias` at slots `1..`.
//!
//! Weight layout matches ggml `mul_mat` / `get_rows` (ne[0] contiguous):
//! - `w1`: `[n_vocab, rank]` token-major, `w1[tok * rank + d]`
//! - `joint_w`: `[3 * rank, n_joint]` output-major, `joint_w[k + out * n_joint]`
//! - `w2`: `[n_vocab, rank]` vocab-major, `w2[v * rank + d]`
//!
//! Joint order is `[state, w1[prev], hidden_i, f_rnn]`, width `2 * rank + 2 * n_embd`.
//! `state` starts at 0. `gate = sigmoid(chunk0)`, `cand = tanh(chunk1)`,
//! `state = cand + gate * (state - cand)`, `markov = tanh(chunk2)`,
//! `bias = w2 @ markov + w2_b`.

/// Loaded F32 Markov/RNN head. Quantized checkpoints are not expanded here.
#[derive(Clone, Debug)]
pub struct MarkovHead {
    pub n_embd: usize,
    pub rank: usize,
    pub n_vocab: usize,
    pub w1: Vec<f32>,
    pub joint_w: Vec<f32>,
    pub joint_b: Vec<f32>,
    pub w2: Vec<f32>,
    pub w2_b: Vec<f32>,
}

/// One block to draft. `hidden` and `base` are row-major over `block` slots, slot 0 the anchor.
pub struct MarkovDraftIn<'a> {
    pub anchor: u32,
    pub hidden: &'a [f32],
    pub base: &'a [f32],
    /// Fused target features of the last committed token. Empty means do not draft.
    pub f_rnn: &'a [f32],
    pub k: usize,
    /// `softcap > 0` applies `softcap * tanh(x / softcap)` after the bias is added.
    pub softcap: f32,
}

impl MarkovHead {
    pub fn n_joint(&self) -> usize {
        2 * self.rank + 2 * self.n_embd
    }

    pub fn check(&self) -> Result<(), String> {
        let n_joint = self.n_joint();
        let three = 3 * self.rank;
        if self.n_embd == 0 || self.rank == 0 || self.n_vocab == 0 {
            return Err("markov head dimensions must be non-zero".into());
        }
        if self.w1.len() != self.n_vocab * self.rank {
            return Err(format!("w1 len {} != vocab*rank", self.w1.len()));
        }
        if self.joint_w.len() != n_joint * three {
            return Err(format!("joint_w len {} != n_joint*3*rank", self.joint_w.len()));
        }
        if self.joint_b.len() != three {
            return Err(format!("joint_b len {} != 3*rank", self.joint_b.len()));
        }
        if self.w2.len() != self.n_vocab * self.rank {
            return Err(format!("w2 len {} != vocab*rank", self.w2.len()));
        }
        if self.w2_b.len() != self.n_vocab {
            return Err(format!("w2_b len {} != vocab", self.w2_b.len()));
        }
        Ok(())
    }

    /// Greedy draft tokens, length at most `k`, and never the anchor slot.
    /// Returns an empty vec when `f_rnn` is absent or the block has no draft slot.
    pub fn draft_greedy(&self, inp: MarkovDraftIn<'_>) -> Result<Vec<u32>, String> {
        self.check()?;
        if inp.f_rnn.len() != self.n_embd {
            return Ok(Vec::new());
        }
        if inp.hidden.len() % self.n_embd != 0 {
            return Err("hidden length is not a whole number of rows".into());
        }
        if inp.k == 0 {
            return Ok(Vec::new());
        }
        let block = inp.hidden.len() / self.n_embd;
        if inp.base.len() != block * self.n_vocab {
            return Err(format!("base len {} != block*vocab", inp.base.len()));
        }
        if block < 2 || (inp.anchor as usize) >= self.n_vocab {
            return Ok(Vec::new());
        }
        let n_draft = inp.k.min(block - 1);
        let mut state = vec![0.0f32; self.rank];
        let mut prev = inp.anchor;
        let mut tokens = Vec::with_capacity(n_draft);
        let mut joint = vec![0.0f32; self.n_joint()];
        let mut proj = vec![0.0f32; 3 * self.rank];
        for i in 1..=n_draft {
            self.step(prev, &inp.hidden[i * self.n_embd..(i + 1) * self.n_embd], inp.f_rnn, &mut state, &mut joint, &mut proj);
            let row = &inp.base[i * self.n_vocab..(i + 1) * self.n_vocab];
            let markov = &proj[2 * self.rank..3 * self.rank];
            let next = argmax_biased(row, markov, &self.w2, &self.w2_b, self.rank, inp.softcap);
            tokens.push(next);
            prev = next;
        }
        Ok(tokens)
    }

    fn step(&self, prev: u32, hidden: &[f32], f_rnn: &[f32], state: &mut [f32], joint: &mut [f32], proj: &mut [f32]) {
        let r = self.rank;
        let e = self.n_embd;
        let p = prev as usize;
        joint[..r].copy_from_slice(state);
        joint[r..2 * r].copy_from_slice(&self.w1[p * r..(p + 1) * r]);
        joint[2 * r..2 * r + e].copy_from_slice(hidden);
        joint[2 * r + e..].copy_from_slice(f_rnn);
        let n_joint = joint.len();
        for out in 0..3 * r {
            let w = &self.joint_w[out * n_joint..(out + 1) * n_joint];
            let mut acc = self.joint_b[out];
            for (k, &x) in joint.iter().enumerate() {
                acc += w[k] * x;
            }
            proj[out] = acc;
        }
        for d in 0..r {
            let gate = sigmoid(proj[d]);
            let cand = proj[r + d].tanh();
            let s = state[d];
            state[d] = cand + gate * (s - cand);
            // markov lives in proj[2r..] and is tanh'd below, after state uses the raw chunks
        }
        for d in 0..r {
            proj[2 * r + d] = proj[2 * r + d].tanh();
        }
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn argmax_biased(base: &[f32], markov: &[f32], w2: &[f32], w2_b: &[f32], rank: usize, softcap: f32) -> u32 {
    let mut best_i = 0usize;
    let mut best = f32::NEG_INFINITY;
    for (v, &b) in base.iter().enumerate() {
        let w = &w2[v * rank..(v + 1) * rank];
        let mut bias = w2_b[v];
        for d in 0..rank {
            bias += w[d] * markov[d];
        }
        let mut logit = b + bias;
        if softcap > 0.0 {
            logit = softcap * (logit / softcap).tanh();
        }
        if logit > best {
            best = logit;
            best_i = v;
        }
    }
    best_i as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn head_one() -> MarkovHead {
        // n_embd = 1, rank = 1, vocab = 4. Only joint input k=1 (w1[prev]) feeds output 2.
        let mut joint_w = vec![0.0f32; 4 * 3];
        joint_w[1 + 2 * 4] = 2.0;
        MarkovHead {
            n_embd: 1,
            rank: 1,
            n_vocab: 4,
            w1: vec![0.0, 1.0, 0.0, 0.0],
            joint_w,
            joint_b: vec![0.0; 3],
            w2: vec![0.0, 0.0, 10.0, 0.0],
            w2_b: vec![0.0; 4],
        }
    }

    #[test]
    fn neural_head_drafts_token_2_and_not_the_suffix_continuation() {
        // History [1, 0, 1] has an order-1 suffix hit whose continuation is 0.
        // The head, given f_rnn, drafts 2.
        let history = [1u32, 0, 1];
        let suffix = history[1];
        assert_eq!(suffix, 0);
        let head = head_one();
        let hidden = [0.0f32, 0.0];
        let base = [0.0f32; 8];
        let drafted = head
            .draft_greedy(MarkovDraftIn {
                anchor: history[2],
                hidden: &hidden,
                base: &base,
                f_rnn: &[0.0],
                k: 1,
                softcap: 0.0,
            })
            .unwrap();
        assert_eq!(drafted, vec![2]);
        assert_ne!(drafted[0], suffix);
    }

    #[test]
    fn missing_f_rnn_drafts_nothing() {
        let head = head_one();
        let hidden = [0.0f32, 0.0];
        let base = [0.0f32; 8];
        let drafted = head
            .draft_greedy(MarkovDraftIn {
                anchor: 1,
                hidden: &hidden,
                base: &base,
                f_rnn: &[],
                k: 1,
                softcap: 0.0,
            })
            .unwrap();
        assert!(drafted.is_empty());
    }

    #[test]
    fn rnn_state_chains_across_draft_slots() {
        // out0 = hidden, out1 = w1[prev], out2 = hidden. w2 = [1, 0, -1].
        // Slot 1 hidden +1 drafts 0. Slot 2 hidden -1 drafts 2. State moves off zero.
        let mut joint_w = vec![0.0f32; 12];
        joint_w[2] = 1.0;
        joint_w[1 + 4] = 1.0;
        joint_w[2 + 8] = 1.0;
        let head = MarkovHead {
            n_embd: 1,
            rank: 1,
            n_vocab: 3,
            w1: vec![0.5, -1.0, 0.25],
            joint_w,
            joint_b: vec![0.0; 3],
            w2: vec![1.0, 0.0, -1.0],
            w2_b: vec![0.0; 3],
        };
        let hidden = [0.0f32, 1.0, -1.0];
        let base = [0.0f32; 9];
        let drafted = head
            .draft_greedy(MarkovDraftIn {
                anchor: 0,
                hidden: &hidden,
                base: &base,
                f_rnn: &[0.0],
                k: 2,
                softcap: 0.0,
            })
            .unwrap();
        assert_eq!(drafted, vec![0, 2]);
    }
}
