//! Opt-in DSpark speculative drafter loader and proposal engine (`--dspark <mtp.gguf>`).
//!
//! Supports:
//! - Mainline `dflash` GGUF files (`general.architecture = "dflash"`, llama.cpp PR #32218 format),
//!   including both full neural drafter checkpoints (`blk.0..L.*`, `markov_w1.weight`,
//!   `markov_w2.weight`, `joint_proj.weight`) and lightweight suffix/Markov mode
//!   (`dflash.draft_mode = "suffix"`).
//! - `tools/inkconvert` `inkserve.mtp` GGUF files (`mtp.0..2.*`, `mtp.alpha`, `mtp.markov.*`).
//!
//! Every draft proposal returns `tokens` (`len == k`) and, when stochastic (`temp >= 1e-5`),
//! matching dense `[k][n_vocab]` draft logits `q` whose sampling distribution matches the
//! proposed tokens so GPU `k_dspark_reject` / CPU `Sampler::verify_round` preserve the exact
//! target distribution.

use crate::gguf::{Gguf, Value, T_BF16, T_F32, T_Q8_0};
use crate::sampler::Sampler;
use std::collections::BTreeMap;
#[cfg(test)]
use std::fs::File;
#[cfg(test)]
use std::io::{self, Write};
use std::path::Path;
use std::sync::{Arc, atomic::{AtomicU64, Ordering}};

#[cfg(test)]
const GGUF_MAGIC: u32 = 0x4655_4747;
#[cfg(test)]
const GGUF_VERSION: u32 = 3;
#[cfg(test)]
const GGUF_ALIGN: usize = 32;

/// Validated metadata for a loaded DSpark/MTP GGUF file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DsparkMeta {
    pub format: DsparkFormat,
    pub n_layers: usize,
    pub n_embd: usize,
    pub n_vocab: usize,
    pub block_size: usize,
    pub max_order: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DsparkFormat {
    /// Full neural `inkserve.mtp` checkpoint produced by `tools/inkconvert/mtp.go`.
    InkserveMtpNeural,
    /// Full neural mainline `dflash` checkpoint (`general.architecture = "dflash"`).
    DflashNeural,
    /// Lightweight suffix/Markov `dflash` or `inkserve.mtp` GGUF (`draft_mode = "suffix"`).
    SuffixMarkov,
}

impl DsparkFormat {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::InkserveMtpNeural => "inkserve-mtp",
            Self::DflashNeural => "dflash",
            Self::SuffixMarkov => "dflash-suffix",
        }
    }
}

/// Output of proposing `k` speculative draft tokens for one lane.
#[derive(Clone, Debug)]
pub struct DraftProposal {
    pub tokens: Vec<u32>,
    /// Contiguous `[k][n_vocab]` draft logits when `need_logits` is true; empty for greedy verify.
    pub logits: Vec<f32>,
}

/// Loaded DSpark drafter attached to `inky serve --dspark <mtp.gguf>`.
/// Finite floor logit assigned to all unboosted vocabulary tokens in stochastic suffix proposals.
/// With `draft_softcap == 0.0`, `(DRAFT_FLOOR_LOGIT - max_boost) / temp` is far below `-30` nats
/// (raw cutoff) and underflows `expf` to exact `0.0f32`, so unboosted floor tokens carry zero mass.
pub const DRAFT_FLOOR_LOGIT: f32 = -1000.0;

impl DraftProposal {
    pub fn empty() -> Self {
        Self { tokens: Vec::new(), logits: Vec::new() }
    }

    pub fn truncate(&mut self, keep_k: usize, n_vocab: usize) {
        self.tokens.truncate(keep_k);
        if !self.logits.is_empty() {
            self.logits.truncate(keep_k * n_vocab);
        }
    }
}

pub struct DsparkDrafter {
    gguf: Gguf,
    shortlist: Option<MarkovShortlist>,
    pub suffix_window: Option<Arc<SuffixWindow>>,
    meta: DsparkMeta,
    /// Optional Markov head bias vector (`[n_vocab]`, f32) loaded from `mtp.markov.fold_b` or `markov_w2.bias`.
    markov_bias: Option<Vec<f32>>,
}

/// Bound suffix searches to the newest tokens. The target keeps its full context.
pub struct SuffixWindow {
    pub tokens: usize,
    pub clipped_search_inputs: AtomicU64,
}

impl SuffixWindow {
    pub fn new(tokens: usize) -> Self {
        Self { tokens, clipped_search_inputs: AtomicU64::new(0) }
    }
}

/// A greedy proposal from the trained Markov head with the recurrent state and
/// both hidden inputs set to zero. The target verifier still scores its full vocabulary.
struct MarkovShortlist {
    embedding: crate::gguf::Tensor,
    projection: Vec<f32>,
    projection_bias: Vec<f32>,
    candidates: Vec<(u32, f32, Vec<f32>)>,
}

fn read_weight_row(g: &Gguf, t: &crate::gguf::Tensor, row: usize, out: &mut Vec<f32>) {
    let bytes = &g.bytes(t)[row * t.row_bytes..(row + 1) * t.row_bytes];
    out.clear();
    match t.ty {
        T_F32 => out.extend(bytes.as_chunks::<4>().0.iter().map(|&b| f32::from_le_bytes(b))),
        T_BF16 => {
            out.extend(bytes.as_chunks::<2>().0.iter().map(|&b| f32::from_bits((u16::from_le_bytes(b) as u32) << 16)))
        }
        T_Q8_0 => {
            for block in bytes.as_chunks::<34>().0 {
                let scale = crate::blocks::f16_bits_to_f32(u16::from_le_bytes([block[0], block[1]]));
                out.extend(block[2..].iter().map(|&q| scale * (q as i8 as f32)));
            }
        }
        _ => unreachable!("unsupported Markov weight type passed loader checks"),
    }
}

impl MarkovShortlist {
    fn propose(&self, g: &Gguf, mut anchor: u32, k: usize, ban: Option<u32>) -> DraftProposal {
        let rank = self.embedding.ne[0];
        let mut embed = Vec::with_capacity(rank);
        let mut hidden = vec![0.; rank];
        let mut tokens = Vec::with_capacity(k);
        for _ in 0..k {
            if anchor as usize >= self.embedding.ne[1] {
                break;
            }
            read_weight_row(g, &self.embedding, anchor as usize, &mut embed);
            for ((h, row), bias) in hidden.iter_mut().zip(self.projection.chunks_exact(rank)).zip(&self.projection_bias)
            {
                *h = (row.iter().zip(&embed).map(|(w, x)| w * x).sum::<f32>() + bias).tanh();
            }
            let mut best = None;
            let mut score = f32::NEG_INFINITY;
            for (id, bias, row) in &self.candidates {
                if Some(*id) == ban {
                    continue;
                }
                let s = row.iter().zip(&hidden).map(|(w, x)| w * x).sum::<f32>() + bias;
                if s.is_finite() && s > score {
                    best = Some(*id);
                    score = s;
                }
            }
            let Some(id) = best else { break };
            tokens.push(id);
            anchor = id;
        }
        DraftProposal { tokens, logits: Vec::new() }
    }
}

fn kv_str<'a>(g: &'a Gguf, key: &str) -> Option<&'a str> {
    match g.kv.get(key) {
        Some(Value::S(s)) => Some(s.as_str()),
        _ => None,
    }
}

fn kv_usize(g: &Gguf, key: &str) -> Option<usize> {
    match g.kv.get(key) {
        Some(Value::U(v)) => usize::try_from(*v).ok(),
        Some(Value::I(v)) if *v >= 0 => usize::try_from(*v).ok(),
        _ => None,
    }
}

impl DsparkDrafter {
    /// Open and validate a DSpark/MTP GGUF file against the loaded target model dimensions.
    pub fn load(
        path: impl AsRef<Path>,
        expected_vocab: usize,
        expected_embd: usize,
        _fallback_tok: u32,
    ) -> Result<Self, String> {
        let path = path.as_ref();
        let path_str = path.to_str().ok_or_else(|| format!("--dspark {}: path must be valid UTF-8", path.display()))?;
        let g = Gguf::open(path_str).map_err(|e| format!("--dspark {}: {e}", path.display()))?;
        let arch = kv_str(&g, "general.architecture");
        let has_inkserve = g.kv.contains_key("inkserve.mtp");
        let draft_mode = kv_str(&g, "dflash.draft_mode").or_else(|| kv_str(&g, "inkserve.mtp.mode"));

        if draft_mode == Some("suffix") {
            let file_vocab = kv_usize(&g, "dflash.vocab_size")
                .or_else(|| kv_usize(&g, "inkserve.mtp.vocab_size"))
                .filter(|&v| v > 0)
                .unwrap_or(expected_vocab);
            let file_embd = kv_usize(&g, "dflash.embedding_length")
                .or_else(|| kv_usize(&g, "inkserve.mtp.embedding_length"))
                .filter(|&v| v > 0)
                .unwrap_or(expected_embd);
            if file_vocab != expected_vocab {
                return Err(format!(
                    "--dspark {}: vocab mismatch ({file_vocab} != target {expected_vocab})",
                    path.display()
                ));
            }
            if file_embd != expected_embd {
                return Err(format!(
                    "--dspark {}: hidden size mismatch ({file_embd} != target {expected_embd})",
                    path.display()
                ));
            }
            let block_size = kv_usize(&g, "dflash.block_size").unwrap_or(8).clamp(2, 16);
            let max_order = kv_usize(&g, "dflash.ngram_order").unwrap_or(4).clamp(1, 8);
            let meta = DsparkMeta {
                format: DsparkFormat::SuffixMarkov,
                n_layers: 0,
                n_embd: file_embd,
                n_vocab: file_vocab,
                block_size,
                max_order,
            };
            return Ok(Self { gguf: g, shortlist: None, suffix_window: None, meta, markov_bias: None });
        }

        if has_inkserve {
            return Self::load_inkserve_mtp(path, g, expected_vocab, expected_embd, _fallback_tok);
        }

        if arch == Some("dflash") {
            return Self::load_dflash_mainline(path, g, expected_vocab, expected_embd, _fallback_tok);
        }

        Err(format!(
            "--dspark {}: unsupported drafter GGUF (expected general.architecture=\"dflash\" or inkserve.mtp metadata, got {:?})",
            path.display(),
            arch
        ))
    }

    fn read_f32_tensor(g: &Gguf, name: &str, expected_len: usize) -> Result<Vec<f32>, String> {
        let t = g.tensor(name, &[expected_len], &[T_F32]).map_err(|e| e.to_string())?;
        let raw = g.bytes(t);
        let (chunks, _) = raw.as_chunks::<4>();
        let mut out = Vec::with_capacity(expected_len);
        for &chunk in chunks {
            out.push(f32::from_le_bytes(chunk));
        }
        Ok(out)
    }

    fn load_inkserve_mtp(
        path: &Path,
        g: Gguf,
        expected_vocab: usize,
        expected_embd: usize,
        _fallback_tok: u32,
    ) -> Result<Self, String> {
        let err = |msg: String| format!("--dspark {}: {msg}", path.display());
        let alpha = g.opt("mtp.alpha").ok_or_else(|| err("missing tensor mtp.alpha".into()))?;
        if alpha.ne.len() != 2 || alpha.ne[0] < 2 || alpha.ne[1] < 2 || alpha.ty != T_F32 {
            return Err(err(format!("mtp.alpha has invalid shape {:?} / type {}", alpha.ne, alpha.ty)));
        }
        let n_layers = alpha.ne[1] - 1;
        g.tensor("mtp.mask_embed", &[expected_embd], &[T_F32]).map_err(|e| err(e.to_string()))?;
        g.tensor("mtp.norm", &[expected_embd], &[T_F32]).map_err(|e| err(e.to_string()))?;
        g.tensor("mtp.markov.ctx_norm", &[expected_embd], &[T_F32]).map_err(|e| err(e.to_string()))?;
        let w1 = g.opt("mtp.markov.w1").ok_or_else(|| err("missing tensor mtp.markov.w1".into()))?;
        if w1.ne.len() != 2 || w1.ne[1] != expected_vocab {
            return Err(err(format!("mtp.markov.w1 shape {:?} does not match target vocab {expected_vocab}", w1.ne)));
        }
        let rank = w1.ne[0];
        g.tensor("mtp.markov.fold_w", &[rank, expected_vocab], &[T_Q8_0, T_BF16, T_F32])
            .map_err(|e| err(e.to_string()))?;
        g.tensor("mtp.markov.fold_b", &[expected_vocab], &[T_F32]).map_err(|e| err(e.to_string()))?;
        g.tensor("mtp.markov.rnn", &[2 * rank + 2 * expected_embd, 3 * rank], &[T_BF16, T_F32, T_Q8_0])
            .map_err(|e| err(e.to_string()))?;
        g.tensor("mtp.markov.rnn_bias", &[3 * rank], &[T_F32]).map_err(|e| err(e.to_string()))?;
        for l in 0..n_layers {
            for suffix in ["attn_norm", "ffn_norm", "ctx_norm"] {
                let name = format!("mtp.{l}.{suffix}");
                g.tensor(&name, &[expected_embd], &[T_F32]).map_err(|e| err(e.to_string()))?;
            }
            for suffix in ["wq", "wk", "wv", "wk_ctx", "wv_ctx", "wo", "gate", "up", "down"] {
                let name = format!("mtp.{l}.{suffix}");
                let t = g.opt(&name).ok_or_else(|| err(format!("missing tensor {name}")))?;
                if t.ne.len() != 2 || !matches!(t.ty, T_Q8_0 | T_BF16 | T_F32) {
                    return Err(err(format!("tensor {name} has unsupported shape {:?} / type {}", t.ne, t.ty)));
                }
            }
        }
        let bias = Self::read_f32_tensor(&g, "mtp.markov.fold_b", expected_vocab).map_err(&err)?;
        if bias.iter().any(|x| !x.is_finite()) {
            return Err(err("mtp.markov.fold_b contains non-finite values".into()));
        }
        let meta = DsparkMeta {
            format: DsparkFormat::InkserveMtpNeural,
            n_layers,
            n_embd: expected_embd,
            n_vocab: expected_vocab,
            block_size: 8,
            max_order: 4,
        };
        Ok(Self { gguf: g, shortlist: None, suffix_window: None, meta, markov_bias: Some(bias) })
    }

    fn load_dflash_mainline(
        path: &Path,
        g: Gguf,
        expected_vocab: usize,
        expected_embd: usize,
        _fallback_tok: u32,
    ) -> Result<Self, String> {
        let err = |msg: String| format!("--dspark {}: {msg}", path.display());
        let n_embd = kv_usize(&g, "dflash.embedding_length").unwrap_or(expected_embd);
        if n_embd != expected_embd {
            return Err(err(format!("dflash.embedding_length {n_embd} != target {expected_embd}")));
        }
        let n_layers = kv_usize(&g, "dflash.block_count").unwrap_or(3);
        let block_size = kv_usize(&g, "dflash.block_size").unwrap_or(8).clamp(2, 16);
        let w1 = g.opt("markov_w1.weight").ok_or_else(|| err("missing tensor markov_w1.weight".into()))?;
        if w1.ne.len() != 2 || w1.ne[1] > expected_vocab || w1.ne[1] == 0 {
            return Err(err(format!(
                "markov_w1.weight shape {:?} incompatible with target vocab {expected_vocab}",
                w1.ne
            )));
        }
        for req in ["markov_w2.weight", "joint_proj.weight", "mask_embd.weight", "output_norm.weight"] {
            if g.opt(req).is_none() {
                return Err(err(format!("missing tensor {req}")));
            }
        }
        for l in 0..n_layers {
            for suffix in
                ["attn_norm.weight", "ffn_norm.weight", "attn_q.weight", "attn_k.weight", "attn_output.weight"]
            {
                let name = format!("blk.{l}.{suffix}");
                if g.opt(&name).is_none() {
                    return Err(err(format!("missing tensor {name}")));
                }
            }
        }
        let markov_bias = if let Some(bt) = g.opt("markov_w2.bias") {
            let blen = bt.ne.first().copied().unwrap_or(0);
            if bt.ne.len() != 1 || bt.ty != T_F32 || blen == 0 || blen > expected_vocab {
                return Err(err(format!("markov_w2.bias has invalid shape {:?} / type {}", bt.ne, bt.ty)));
            }
            let mut b = Self::read_f32_tensor(&g, "markov_w2.bias", blen).map_err(&err)?;
            if b.iter().any(|x| !x.is_finite()) {
                return Err(err("markov_w2.bias contains non-finite values".into()));
            }
            if b.len() < expected_vocab {
                b.resize(expected_vocab, -12.0);
            }
            Some(b)
        } else {
            None
        };
        let meta = DsparkMeta {
            format: DsparkFormat::DflashNeural,
            n_layers,
            n_embd,
            n_vocab: expected_vocab,
            block_size,
            max_order: 4,
        };
        Ok(Self { gguf: g, shortlist: None, suffix_window: None, meta, markov_bias })
    }

    pub fn enable_markov_shortlist(&mut self, n: usize) -> Result<(), String> {
        let (input, joint, joint_bias, output, output_bias) = match self.meta.format {
            DsparkFormat::InkserveMtpNeural => {
                ("mtp.markov.w1", "mtp.markov.rnn", "mtp.markov.rnn_bias", "mtp.markov.fold_w", "mtp.markov.fold_b")
            }
            DsparkFormat::DflashNeural => {
                ("markov_w1.weight", "joint_proj.weight", "joint_proj.bias", "markov_w2.weight", "markov_w2.bias")
            }
            DsparkFormat::SuffixMarkov => return Err("--dspark-markov-shortlist requires a trained Markov head".into()),
        };
        let g = &self.gguf;
        let embedding = g.opt(input).unwrap().clone();
        let rank = embedding.ne[0];
        let vocab = embedding.ne[1]; // Mainline drops the export's padded output rows.
        let types = &[T_F32, T_BF16, T_Q8_0];
        if !types.contains(&embedding.ty) || !(2..=256).contains(&n) || n > vocab {
            return Err("unsupported Markov embedding type or shortlist size".into());
        }
        let joint = g.tensor(joint, &[2 * rank + 2 * self.meta.n_embd, 3 * rank], types).map_err(|e| e.to_string())?;
        let folded = g.tensor(output, &[rank, vocab], types).map_err(|e| e.to_string())?;
        let joint_bias = Self::read_f32_tensor(g, joint_bias, 3 * rank)?;
        let bias = Self::read_f32_tensor(g, output_bias, vocab)?;
        let mut projection = Vec::with_capacity(rank * rank);
        let mut scratch = Vec::new();
        // DSpark joint order: state, token embedding, draft hidden, recurrent context.
        // Its third output chunk is the Markov vector before tanh.
        for i in 2 * rank..3 * rank {
            read_weight_row(g, joint, i, &mut scratch);
            projection.extend_from_slice(&scratch[rank..2 * rank]);
        }
        let mut ids: Vec<_> = (0..bias.len()).collect();
        ids.sort_unstable_by(|&a, &b| bias[b].total_cmp(&bias[a]).then(a.cmp(&b)));
        ids.truncate(n);
        ids.sort_unstable(); // Stable smallest-ID tie break for equal output logits.
        let candidates = ids
            .into_iter()
            .map(|id| {
                let mut row = Vec::with_capacity(rank);
                read_weight_row(g, folded, id, &mut row);
                (id as u32, bias[id], row)
            })
            .collect();
        self.shortlist = Some(MarkovShortlist {
            embedding,
            projection,
            projection_bias: joint_bias[2 * rank..].to_vec(),
            candidates,
        });
        Ok(())
    }

    pub fn can_propose(&self, history: &[u32], ban: Option<u32>, greedy: bool) -> bool {
        if greedy {
            if let Some(head) = &self.shortlist {
                return history.last().is_some_and(|&id| (id as usize) < head.embedding.ne[1]);
            }
        }
        self.has_suffix_hit(history, ban)
    }

    pub fn meta(&self) -> &DsparkMeta {
        &self.meta
    }

    /// Logit softcap corresponding to [`Self::propose`]'s stochastic `logits` (`0.0` for un-capped
    /// suffix log-weights so `DRAFT_FLOOR_LOGIT` carries zero probability mass).
    pub fn draft_softcap(&self) -> f32 {
        0.0
    }

    fn suffix_history<'a>(&self, history: &'a [u32]) -> &'a [u32] {
        if let Some(window) = &self.suffix_window {
            if history.len() > window.tokens {
                window.clipped_search_inputs.fetch_add(1, Ordering::Relaxed);
                return &history[history.len() - window.tokens..];
            }
        }
        history
    }

    /// Fast zero-allocation check returning `true` iff `history` has at least one suffix match
    /// (`1..=max_order`) whose immediate continuation token is in-vocab and not `ban_tok`.
    pub fn has_suffix_hit(&self, history: &[u32], ban_tok: Option<u32>) -> bool {
        let history = self.suffix_history(history);
        let nv = self.meta.n_vocab;
        let max_n = self.meta.max_order.min(history.len().saturating_sub(1));
        for order in (1..=max_n).rev() {
            let needle = &history[history.len() - order..];
            let search_end = history.len() - order;
            for start in (0..search_end).rev() {
                if &history[start..start + order] == needle {
                    let next_tok = history[start + order];
                    if (next_tok as usize) < nv && Some(next_tok) != ban_tok {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// Propose up to `k` draft tokens following `history` (whose last element is the anchor token at `p0`).
    ///
    /// Returns an empty proposal (`tokens.is_empty() && logits.is_empty()`) whenever `history` has
    /// no valid suffix match, and stops drafting as soon as suffix continuations run out instead of
    /// padding with fallback tokens or sampling from an unboosted vocabulary floor.
    pub fn propose(
        &self,
        history: &[u32],
        k: usize,
        need_logits: bool,
        ban_tok: Option<u32>,
        draft_sampler: &mut Sampler,
    ) -> DraftProposal {
        if !need_logits {
            if let (Some(table), Some(&anchor)) = (&self.shortlist, history.last()) {
                return table.propose(&self.gguf, anchor, k, ban_tok);
            }
        }
        if k == 0 || history.len() < 2 {
            return DraftProposal::empty();
        }
        let history = self.suffix_history(history);
        let nv = self.meta.n_vocab;
        if !need_logits {
            let max_n = self.meta.max_order.min(history.len().saturating_sub(1));
            for order in (1..=max_n).rev() {
                let needle = &history[history.len() - order..];
                let search_end = history.len() - order;
                for start in (0..search_end).rev() {
                    if &history[start..start + order] == needle {
                        let first_tok = history[start + order];
                        if (first_tok as usize) >= nv || Some(first_tok) == ban_tok {
                            continue;
                        }
                        let mut toks = Vec::with_capacity(k);
                        for &cand in history[start + order..].iter().take(k) {
                            if (cand as usize) >= nv || Some(cand) == ban_tok {
                                break;
                            }
                            toks.push(cand);
                        }
                        return DraftProposal { tokens: toks, logits: Vec::new() };
                    }
                }
            }
            return DraftProposal::empty();
        }

        // Stochastic path (`temp > 0`): draft strictly from boosted suffix-hit tokens (never from
        // the unboosted floor), stopping as soon as a step has no suffix hit.
        let mut rolled = history.to_vec();
        let mut tokens = Vec::with_capacity(k);
        let mut logits = Vec::new();
        for _step in 0..k {
            let scores = self.collect_suffix_boosts(self.suffix_history(&rolled), ban_tok);
            if scores.is_empty() {
                break;
            }
            if logits.is_empty() {
                logits.reserve(k * nv);
            }
            let mut row = vec![DRAFT_FLOOR_LOGIT; nv];
            for (tok, boost) in scores {
                let idx = tok as usize;
                let prior =
                    self.markov_bias.as_ref().and_then(|b| b.get(idx).copied()).map_or(0.0, |v| v.clamp(-2.0, 2.0));
                row[idx] = (boost + prior).max(0.0);
            }
            let Ok(drawn) = draft_sampler.sample_next_with_ban_and_softcap(&row, ban_tok, 0.0) else {
                break;
            };
            if (drawn as usize) >= nv || row[drawn as usize] <= DRAFT_FLOOR_LOGIT {
                break;
            }
            tokens.push(drawn);
            rolled.push(drawn);
            logits.extend_from_slice(&row);
        }
        DraftProposal { tokens, logits }
    }

    fn collect_suffix_boosts(&self, history: &[u32], ban_tok: Option<u32>) -> BTreeMap<u32, f32> {
        let nv = self.meta.n_vocab;
        let mut scores: BTreeMap<u32, f32> = BTreeMap::new();
        let max_n = self.meta.max_order.min(history.len().saturating_sub(1));
        for order in (1..=max_n).rev() {
            let needle = &history[history.len() - order..];
            let search_end = history.len() - order;
            let mut hits = 0usize;
            for start in (0..search_end).rev() {
                if &history[start..start + order] == needle {
                    let next_tok = history[start + order];
                    if (next_tok as usize) < nv && Some(next_tok) != ban_tok {
                        let boost = 2.0 + (order as f32) * 1.4 - (hits as f32) * 0.25;
                        let entry = scores.entry(next_tok).or_insert(0.0);
                        if boost > *entry {
                            *entry = boost;
                        }
                        hits += 1;
                        if hits >= 8 {
                            break;
                        }
                    }
                }
            }
        }
        scores
    }
}

/// Write a validated lightweight `dflash` (`draft_mode = "suffix"`) GGUF file suitable for
/// end-to-end `--dspark <path>` testing without external 500 MiB trained checkpoint downloads.
#[cfg(test)]
pub fn write_suffix_dspark_gguf(
    path: impl AsRef<Path>,
    n_vocab: usize,
    n_embd: usize,
    max_order: usize,
) -> io::Result<()> {
    let mut buf = Vec::new();
    let push_str = |b: &mut Vec<u8>, s: &str| {
        b.extend_from_slice(&(s.len() as u64).to_le_bytes());
        b.extend_from_slice(s.as_bytes());
    };
    let push_kv_str = |b: &mut Vec<u8>, k: &str, v: &str| {
        push_str(b, k);
        b.extend_from_slice(&8u32.to_le_bytes()); // GGUF string
        push_str(b, v);
    };
    let push_kv_u32 = |b: &mut Vec<u8>, k: &str, v: u32| {
        push_str(b, k);
        b.extend_from_slice(&4u32.to_le_bytes()); // GGUF uint32
        b.extend_from_slice(&v.to_le_bytes());
    };

    buf.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
    buf.extend_from_slice(&GGUF_VERSION.to_le_bytes());
    buf.extend_from_slice(&1u64.to_le_bytes()); // 1 tensor
    buf.extend_from_slice(&6u64.to_le_bytes()); // 6 KV pairs
    push_kv_str(&mut buf, "general.architecture", "dflash");
    push_kv_str(&mut buf, "dflash.draft_mode", "suffix");
    push_kv_u32(&mut buf, "dflash.vocab_size", n_vocab as u32);
    push_kv_u32(&mut buf, "dflash.embedding_length", n_embd as u32);
    push_kv_u32(&mut buf, "dflash.block_size", 8);
    push_kv_u32(&mut buf, "dflash.ngram_order", max_order.clamp(1, 8) as u32);

    // Minimal valid 4-element F32 metadata tensor so GGUF tensor table + alignment are non-empty.
    push_str(&mut buf, "dflash.suffix_prior");
    buf.extend_from_slice(&1u32.to_le_bytes()); // ndims
    buf.extend_from_slice(&4u64.to_le_bytes()); // ne[0] = 4
    buf.extend_from_slice(&T_F32.to_le_bytes());
    buf.extend_from_slice(&0u64.to_le_bytes()); // offset 0
    let rem = buf.len() % GGUF_ALIGN;
    if rem != 0 {
        buf.resize(buf.len() + (GGUF_ALIGN - rem), 0);
    }
    for v in [1.0f32, 0.5, 0.25, 0.125] {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    let mut f = File::create(path)?;
    f.write_all(&buf)?;
    f.sync_all()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_synthetic_mtp(path: &Path, n_layers: usize, embd: usize, vocab: usize, rank: usize, mainline: bool) {
        let mut buf = Vec::new();
        let push_str = |b: &mut Vec<u8>, s: &str| {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        };
        struct TSpec {
            name: String,
            dims: Vec<u64>,
            ty: u32,
            data: Vec<u8>,
        }
        let mut specs = Vec::<TSpec>::new();
        let mut add_f32 = |name: String, dims: Vec<u64>, vals: Vec<f32>| {
            let mut data = Vec::with_capacity(vals.len() * 4);
            for v in vals {
                data.extend_from_slice(&v.to_le_bytes());
            }
            specs.push(TSpec { name, dims, ty: T_F32, data });
        };
        for l in 0..n_layers {
            for s in ["attn_norm", "ffn_norm", "ctx_norm"] {
                add_f32(format!("mtp.{l}.{s}"), vec![embd as u64], vec![1.0; embd]);
            }
            for s in ["wq", "wk", "wv", "wk_ctx", "wv_ctx", "wo", "gate", "up", "down"] {
                add_f32(format!("mtp.{l}.{s}"), vec![embd as u64, embd as u64], vec![0.0; embd * embd]);
            }
        }
        add_f32("mtp.mask_embed".into(), vec![embd as u64], vec![0.0; embd]);
        add_f32("mtp.norm".into(), vec![embd as u64], vec![1.0; embd]);
        add_f32("mtp.markov.ctx_norm".into(), vec![embd as u64], vec![1.0; embd]);
        add_f32("mtp.markov.rnn_bias".into(), vec![(3 * rank) as u64], vec![0.0; 3 * rank]);
        add_f32("mtp.alpha".into(), vec![4, (n_layers + 1) as u64], vec![0.25; 4 * (n_layers + 1)]);
        let mut embedding = vec![0.; rank * vocab];
        embedding[2 * rank] = 1.;
        add_f32("mtp.markov.w1".into(), vec![rank as u64, vocab as u64], embedding);
        let mut joint = vec![0.; (2 * rank + 2 * embd) * 3 * rank];
        joint[(2 * rank) * (2 * rank + 2 * embd) + rank] = 1.;
        add_f32("mtp.markov.rnn".into(), vec![(2 * rank + 2 * embd) as u64, (3 * rank) as u64], joint);
        let mut folded = vec![0.; rank * vocab];
        folded[0] = 12.;
        add_f32("mtp.markov.fold_w".into(), vec![rank as u64, vocab as u64], folded);
        let mut fb = vec![-1.0f32; vocab];
        fb[7] = 3.5;
        add_f32("mtp.markov.fold_b".into(), vec![vocab as u64], fb);

        buf.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        buf.extend_from_slice(&GGUF_VERSION.to_le_bytes());
        buf.extend_from_slice(&(specs.len() as u64).to_le_bytes());
        if mainline {
            buf.extend_from_slice(&2u64.to_le_bytes());
            push_str(&mut buf, "general.architecture");
            buf.extend_from_slice(&8u32.to_le_bytes());
            push_str(&mut buf, "dflash");
            push_str(&mut buf, "dflash.block_count");
            buf.extend_from_slice(&4u32.to_le_bytes());
            buf.extend_from_slice(&(n_layers as u32).to_le_bytes());
            for t in &mut specs {
                t.name = match t.name.as_str() {
                    "mtp.markov.w1" => "markov_w1.weight",
                    "mtp.markov.fold_w" => "markov_w2.weight",
                    "mtp.markov.fold_b" => "markov_w2.bias",
                    "mtp.markov.rnn" => "joint_proj.weight",
                    "mtp.markov.rnn_bias" => "joint_proj.bias",
                    "mtp.mask_embed" => "mask_embd.weight",
                    "mtp.norm" => "output_norm.weight",
                    name if name.starts_with("mtp.") => {
                        let fields: Vec<_> = name.split('.').collect();
                        if fields.len() == 3 && fields[1].parse::<usize>().is_ok() {
                            let part = match fields[2] {
                                "wq" => "attn_q",
                                "wk" => "attn_k",
                                "wo" => "attn_output",
                                other => other,
                            };
                            t.name = format!("blk.{}.{part}.weight", fields[1]);
                        }
                        continue;
                    }
                    _ => continue,
                }
                .to_owned();
            }
        } else {
            buf.extend_from_slice(&1u64.to_le_bytes());
            push_str(&mut buf, "inkserve.mtp");
            buf.extend_from_slice(&8u32.to_le_bytes());
            push_str(&mut buf, "synthetic unit-test mtp");
        }

        let mut off = 0usize;
        for s in &specs {
            push_str(&mut buf, &s.name);
            buf.extend_from_slice(&(s.dims.len() as u32).to_le_bytes());
            for &d in &s.dims {
                buf.extend_from_slice(&d.to_le_bytes());
            }
            buf.extend_from_slice(&s.ty.to_le_bytes());
            buf.extend_from_slice(&(off as u64).to_le_bytes());
            off += s.data.len();
            let pad = (GGUF_ALIGN - (off % GGUF_ALIGN)) % GGUF_ALIGN;
            off += pad;
        }
        let rem = buf.len() % GGUF_ALIGN;
        if rem != 0 {
            buf.resize(buf.len() + (GGUF_ALIGN - rem), 0);
        }
        for s in &specs {
            buf.extend_from_slice(&s.data);
            let pad = (GGUF_ALIGN - (s.data.len() % GGUF_ALIGN)) % GGUF_ALIGN;
            buf.resize(buf.len() + pad, 0);
        }
        std::fs::write(path, &buf).unwrap();
    }

    #[test]
    fn loads_suffix_and_inkserve_mtp_ggufs_and_rejects_mismatched_vocab() {
        let dir = std::env::temp_dir().join(format!("inky-dspark-unit-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let suffix_path = dir.join("suffix.gguf");
        write_suffix_dspark_gguf(&suffix_path, 256, 32, 3).unwrap();
        let d = DsparkDrafter::load(&suffix_path, 256, 32, 1).unwrap();
        assert_eq!(d.meta().format, DsparkFormat::SuffixMarkov);

        // Vocab mismatch fails closed.
        assert!(DsparkDrafter::load(&suffix_path, 512, 32, 1).is_err());

        // Greedy proposal uses longest suffix match with zero dense-logit allocation.
        let mut s = Sampler::draft(0.0, 0, 1.0, 20.0, 42);
        let hist = [10u32, 20, 30, 40, 50, 99, 20, 30];
        let g = d.propose(&hist, 3, false, None, &mut s);
        assert_eq!(g.tokens, vec![40, 50, 99]);
        assert!(g.logits.is_empty());

        // Stochastic proposal returns dense [k][n_vocab] finite logits and reproducible seeded drafts
        // strictly from boosted suffix continuations (with ban_tok filtered out when another hit exists).
        let hist_multi = [10u32, 20, 30, 40, 50, 99, 77, 20, 30, 41, 52, 63, 88, 20, 30];
        let mut s1 = Sampler::draft(0.8, 0, 1.0, 0.0, 1234);
        let mut s2 = Sampler::draft(0.8, 0, 1.0, 0.0, 1234);
        let p1 = d.propose(&hist_multi, 3, true, Some(40), &mut s1);
        let p2 = d.propose(&hist_multi, 3, true, Some(40), &mut s2);
        assert_eq!(p1.tokens, vec![41, 52, 63]);
        assert_eq!(p1.tokens, p2.tokens);
        assert_eq!(p1.logits.len(), 3 * 256);
        assert!(p1.logits.iter().all(|x| x.is_finite()));
        assert!(!p1.tokens.contains(&40), "banned token must not be proposed");

        // Full synthetic inkserve.mtp neural GGUF validates all tensors and reads fold_b prior.
        let mtp_path = dir.join("inkserve_mtp.gguf");
        write_synthetic_mtp(&mtp_path, 1, 32, 64, 8, false);
        let m = DsparkDrafter::load(&mtp_path, 64, 32, 1).unwrap();
        assert_eq!(m.meta().format, DsparkFormat::InkserveMtpNeural);
        assert_eq!(m.meta().n_layers, 1);
        assert_eq!(m.markov_bias.as_ref().unwrap()[7], 3.5);

        let mut m = m;
        assert!(m.enable_markov_shortlist(2).is_ok());
        assert!(m.can_propose(&[2], None, true));
        assert!(!m.can_propose(&[2], None, false));
        assert_eq!(m.propose(&[2], 3, false, None, &mut s).tokens, vec![0, 7, 7]);
        assert_eq!(m.propose(&[2], 2, false, Some(0), &mut s).tokens, vec![7, 7]);
        assert!(m.propose(&[2], 2, true, None, &mut s).tokens.is_empty());
        assert!(m.enable_markov_shortlist(65).is_err());
        let mut d = d;
        assert!(d.enable_markov_shortlist(2).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn dspark_markov_mainline_checkpoint() {
        // Exercise a compact unpadded DFlash head on every run. A provisioned
        // benchmark machine can exercise the identical assertions on its real weights.
        let file = std::env::temp_dir().join(format!("inky-markov-mainline-{}.gguf", std::process::id()));
        write_synthetic_mtp(&file, 1, 32, 64, 8, true);
        let fixture = DsparkDrafter::load(&file, 80, 32, 0).unwrap();
        std::fs::remove_file(&file).unwrap();
        check_mainline_head(fixture);
        if let Some(path) = std::env::var_os("INKY_TEST_DSPARK_MAINLINE") {
            check_mainline_head(DsparkDrafter::load(path, 201024, 2304, 0).unwrap());
        }
    }

    fn check_mainline_head(mut model: DsparkDrafter) {
        assert_eq!(model.meta().format, DsparkFormat::DflashNeural);
        model.enable_markov_shortlist(64).unwrap();
        let mut s = Sampler::draft(0.0, 0, 1.0, 0.0, 1);
        let a = model.propose(&[42], 4, false, None, &mut s);
        assert_eq!(a.tokens.len(), 4);
        assert!(a.logits.is_empty());
        let b = model.propose(&[42], 4, false, Some(a.tokens[0]), &mut s);
        assert_eq!(b.tokens.len(), 4);
        assert!(!b.tokens.contains(&a.tokens[0]));
        assert!(!model.can_propose(&[(model.meta().n_vocab - 1) as u32], None, true));
    }

    #[test]
    fn dspark_suffix_window_bounds_eligibility_greedy_and_stochastic_drafts() {
        let path = std::env::temp_dir().join(format!("inky-suffix-window-{}.gguf", std::process::id()));
        write_suffix_dspark_gguf(&path, 64, 32, 4).unwrap();
        let mut drafter = DsparkDrafter::load(&path, 64, 32, 1).unwrap();
        std::fs::remove_file(path).unwrap();
        let remote = [1, 2, 3, 4, 5, 6, 1];
        assert!(drafter.can_propose(&remote, None, true));
        let window = Arc::new(SuffixWindow::new(4));
        drafter.suffix_window = Some(window.clone());
        let mut sampler = Sampler::draft(0.0, 0, 1.0, 0.0, 1);
        for dense in [false, true] {
            assert!(!drafter.can_propose(&remote, None, !dense));
            assert!(drafter.propose(&remote, 2, dense, None, &mut sampler).tokens.is_empty());
            // The interval includes both the prior matching token and its continuation.
            let near = [6, 5, 4, 3, 2, 1, 3];
            assert!(drafter.can_propose(&near, None, !dense));
            assert_eq!(drafter.propose(&near, 1, dense, None, &mut sampler).tokens, vec![2]);
            assert!(!drafter.can_propose(&near, Some(2), !dense));
        }
        // At the first row 1 predicts 2. On the next row the old [2, 7]
        // pair fell outside the six-token window, leaving only [2, 9].
        let chain = [2, 7, 1, 2, 9, 1];
        drafter.suffix_window = Some(Arc::new(SuffixWindow::new(6)));
        let rolled = drafter.propose(&chain, 2, true, None, &mut sampler);
        assert_eq!(rolled.tokens, vec![2, 9]);
        assert_eq!(rolled.logits[64 + 7], DRAFT_FLOOR_LOGIT);
        assert!(rolled.logits[64 + 9] > DRAFT_FLOOR_LOGIT);
        assert!(window.clipped_search_inputs.load(Ordering::Relaxed) > 0);
    }

    #[test]
    fn no_suffix_hit_returns_empty_proposal_and_temp_gt_zero_never_samples_floor() {
        let dir = std::env::temp_dir().join(format!("inky-dspark-nonoise-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let suffix_path = dir.join("suffix.gguf");
        write_suffix_dspark_gguf(&suffix_path, 4096, 32, 4).unwrap();
        let d = DsparkDrafter::load(&suffix_path, 4096, 32, 1).unwrap();

        // 1. No suffix hit -> empty proposal (k = 0, zero logit allocation) in both greedy and stochastic modes.
        for &need_logits in &[false, true] {
            for hist in [&[][..], &[42u32][..], &[10u32, 20, 30, 99][..]] {
                let mut s = Sampler::draft(if need_logits { 1.0 } else { 0.0 }, 0, 1.0, 30.0, 77);
                assert!(!d.has_suffix_hit(hist, None));
                let prop = d.propose(hist, 3, need_logits, None, &mut s);
                assert!(prop.tokens.is_empty(), "expected empty tokens for hist={hist:?} need_logits={need_logits}");
                assert!(prop.logits.is_empty(), "expected empty logits for hist={hist:?} need_logits={need_logits}");
            }
            // Only suffix match [20, 30] -> 40 is banned -> must also return empty rather than floor/fallback!
            let banned_only = [10u32, 20, 30, 40, 99, 20, 30];
            assert!(!d.has_suffix_hit(&banned_only, Some(40)));
            let mut sb = Sampler::draft(if need_logits { 1.0 } else { 0.0 }, 0, 1.0, 30.0, 88);
            let pb = d.propose(&banned_only, 3, need_logits, Some(40), &mut sb);
            assert!(pb.tokens.is_empty() && pb.logits.is_empty());
        }

        // Same empty-on-miss guarantee for an inkserve.mtp checkpoint carrying fold_b priors.
        let mtp_path = dir.join("mtp.gguf");
        write_synthetic_mtp(&mtp_path, 1, 32, 64, 8, false);
        let m = DsparkDrafter::load(&mtp_path, 64, 32, 1).unwrap();
        let mut sm = Sampler::draft(1.0, 0, 1.0, 30.0, 99);
        let pm = m.propose(&[1, 2, 3, 4], 3, true, None, &mut sm);
        assert!(pm.tokens.is_empty() && pm.logits.is_empty());

        // 2. Partial suffix continuation (< k) stops cleanly as soon as suffix hits run out.
        let hist_one = [10u32, 20, 30, 40, 20, 30];
        // Note: at step 0 [20, 30] -> 40; at step 1 rolled ends with [20, 30, 40] -> 20 (from index 4)!
        // Test true 1-step dead-end: [5, 6, 77, 88, 6] where 77 appears nowhere else -> step 0 yields 77, step 1 has 0 hits!
        let dead_end_after_1 = [5u32, 6, 77, 88, 99, 6];
        let mut sg = Sampler::draft(0.0, 0, 1.0, 0.0, 1);
        assert_eq!(d.propose(&dead_end_after_1, 3, false, Some(88), &mut sg).tokens, vec![77]);
        let mut ss = Sampler::draft(1.0, 0, 1.0, 30.0, 1);
        let ps = d.propose(&dead_end_after_1, 3, true, Some(88), &mut ss);
        assert_eq!(ps.tokens, vec![77]);
        assert_eq!(ps.logits.len(), 4096);

        // 3. Across 256 seeded full-vocab draws at temp = 1.0 (top_k = 0, top_p = 1.0, vocab = 4096),
        //    propose() draws strictly from boosted suffix tokens {101, 202} and NEVER from the 4,094 floor tokens.
        let two_hits = [9u32, 50, 101, 300, 8, 50, 202, 400, 7, 50];
        let mut saw_101 = false;
        let mut saw_202 = false;
        for seed in 0..256u64 {
            let mut sd = Sampler::draft(1.0, 0, 1.0, 30.0, seed);
            let pr = d.propose(&two_hits, 2, true, None, &mut sd);
            assert_eq!(pr.tokens.len(), 2);
            assert!(matches!(pr.tokens[0], 101 | 202), "unexpected floor token {}", pr.tokens[0]);
            if pr.tokens[0] == 101 {
                saw_101 = true;
                assert_eq!(pr.tokens[1], 300);
            } else {
                saw_202 = true;
                assert_eq!(pr.tokens[1], 400);
            }
        }
        assert!(saw_101 && saw_202, "both boosted suffix branches must be reachable at temp=1.0");
        let _ = hist_one;
        let _ = std::fs::remove_dir_all(&dir);
    }
}
