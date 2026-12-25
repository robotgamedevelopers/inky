//! Inkling 2 Mini decode engine: weight binding, GPU memory layout and the per-token dispatch schedule.

use crate::gguf::*;
use crate::metal::*;
use objc2_metal::{MTLBuffer, MTLCommandBuffer, MTLDevice};
use std::cell::{Cell, RefCell};
use std::io;
use std::os::unix::fs::FileExt;
use std::rc::Rc;

mod model;
mod packed;
pub mod fast_paths;
pub mod switches;
mod sparse_prefill;
pub use sparse_prefill::{sparse_prefill_cfg_from, sparse_prefill_task_cpu, SparsePrefillCfg, SparsePrefillStats};
#[cfg(test)]
pub use sparse_prefill::{sparse_prefill_plan, SparsePrefillPlan};
pub use model::{Layer, LoopW, PreparedModel, QW};

pub const E: usize = 2304;
pub const NH: usize = 24;
pub const NKV: usize = 8;
pub const HD: usize = 128;
pub const NREL: usize = 16;
pub const EXT: usize = 1024;
pub const NEXP: usize = 128;
pub const TOPK: usize = 8;
pub const FF: usize = 1152;
const N_VOCAB_PAD: usize = 201_024;
const CONV_TAPS: usize = 4;
const CTRL_RANK: usize = 64;
pub const NCH: usize = 2 * NKV * HD + 2 * E; // conv-state channels per slot
pub const N_PHYS: usize = 24;
pub const LOOP_START: usize = 6;
pub const LOOP_END: usize = 18;
pub const N_PASS: usize = 3;
pub const N_SLOT: usize = N_PHYS + (N_PASS - 1) * (LOOP_END - LOOP_START);
const CS_STRIDE_F32: usize = N_SLOT * NCH * 3;
const CS_STRIDE_BYTES: usize = CS_STRIDE_F32 * 4;
/// Align each blocked lane's `full` and `win` GPU block tables to 32 `u64`s (256 bytes)
/// so `setBuffer_offset_atIndex` is always 256-byte aligned on Apple Silicon.
const BT_STRIDE_ALIGN_U64: usize = 32;
const _: () = assert!(CS_STRIDE_BYTES.is_multiple_of(256));
const _: () = assert!((BT_STRIDE_ALIGN_U64 * 8).is_multiple_of(256));
const _: () = assert!(crate::blocks::NKV == NKV && crate::blocks::HD == HD);
const _: () = assert!(HD == 128, "WHT-KV4 66-byte row layout requires HD == 128");
const _: () = assert!(crate::blocks::WINDOW_PASSES + crate::blocks::FULL_PASSES == N_SLOT);
pub const BLOCK: usize = 6;
pub const KPS_CHUNK: usize = 32;
/// keys in front of the prefill K/V scratch that the 64-key attention chunks may read (always masked)
const KGUARD: usize = 64;
/// k_attn_h's key tile (AK in prefill.metal): a prefill span's attention reads keys up to the next multiple of this
const ATT_AK: usize = 64;
/// most spans one step can carry (each has a logits row in the batch arena)
///
/// Stays 128 (roadmap t-later-moe-bus-256 wants 256). Blocked by: KV4 (half the per-lane cache) is only on
/// emma/kv4-wht, not main, so 256 lanes do not fit beside the weights; `guided_rows` packs spans into a u128; and
/// the batch-arena bounds tested against it (`DecodeSpanDesc[MAX_SPANS]` before `ar.part`, `MAX_SPANS * 512` split
/// scratch, `lg_rows`) and `MAX_SPANS_DB` in main.rs need re-modelling at 256.
pub const MAX_SPANS: usize = 128;
/// process-wide default for `Engine::load`: keep only part of the (exact, fp16) K/V cache in memory while generating and
/// stream the older part from a temporary file on every token (`--kv-disk`)
pub static KV_DISK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// one position of one slot in the K/V file: K then V, 8 groups of 128 fp16 each
const REC: usize = 2 * NKV * HD * 2;

/// The disk tier of the K/V cache (`--kv-disk`). While generating, the two cache buffers are rings holding only the newest
/// positions ("hot"); every older position a layer still attends to is in `file` and is read into `stg` for each token.
struct Tier {
    file: std::fs::File,
    on: Cell<bool>,
    /// per kind [sliding-window, full]: oldest position the hot ring holds / positions below this are in the file
    lo: [Cell<usize>; 2],
    cold: [Cell<usize>; 2],
    /// positions below this were written to the file earlier in this session (cached K/V never change, so a later tiering
    /// after a prefill only writes what is new)
    filed: [Cell<usize>; 2],
    /// position at which the sizes are reviewed again (needs an idle GPU)
    next: Cell<usize>,
    /// smallest context that is tiered
    min_n: usize,
    /// staging for the file reads, in two halves: the GPU works on one while the next reads land in the other
    stg: RefCell<Buf>,
    half: Cell<usize>,
    pending: RefCell<[Option<CmdBuf>; 2]>,
    /// this step's file reads in execution order, and the round (staging half fill) that is loaded
    plan: RefCell<Vec<Chunk>>,
    execs: RefCell<Vec<ExecPlan>>,
    loaded: Cell<usize>,
    pub read_bytes: Cell<u64>,
    pub read_time: Cell<std::time::Duration>,
    unaligned: Cell<bool>,
}
#[derive(Clone, Copy)]
struct Chunk {
    exec: usize,
    kind: usize,
    i: usize,
    c0: usize,
    c1: usize,
    round: usize,
    off: usize,
    sp0: usize,
    ns: usize,
    kps: usize,
    rel_split: bool,
}
/// how one layer execution's keys are divided: file chunks cover the splits before `b`, the hot ring the `ns` splits from `sp0`
#[derive(Clone, Copy)]
struct ExecPlan {
    b: usize,
    kps: usize,
    nsplit: usize,
    sp0: usize,
    ns: usize,
    rel_split: bool,
}

/// the encoder a decode step is being written to; with the disk tier a step spans several command buffers
pub struct Cx {
    e: Enc,
    cb: Option<CmdBuf>,
    prior: Vec<CmdBuf>,
}

/// All submitted command buffers for a single decode step.
pub struct DecodeStep<'a> {
    eng: &'a Engine,
    prior: Vec<CmdBuf>,
    last: CmdBuf,
}

impl DecodeStep<'_> {
    pub fn wait(&self, pos: usize) -> Result<(), String> {
        let res = wait_all(self.prior.iter().chain([&self.last]), |cb| wait_completed(cb, "decode", pos));
        match &res {
            Ok(()) => self.eng.commit_sketch_updates_for(&self.last),
            Err(_) => self.eng.discard_sketch_updates_for(&self.last),
        }
        res
    }
}

/// process-wide default for `Engine::load`: the opt-in 8-bit K/V cache (`--kv8`)
pub static KV8: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// process-wide default for `Engine::load`: the 4-bit WHT + Lloyd-Max K/V cache (`--kv4`), the default since v2.0.0
/// (`--exact`, `--fp16` and `--kv8` override it)
pub static KV4: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// process-wide default for `Engine::load`: lossless and fully deterministic mode (`--exact`),
/// using the pre-v2.0.2 deterministic prefill path instead of tensor-core prefill attention.
pub static EXACT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Test helper: sets [`EXACT`] for the engines loaded while it lives and puts the previous value back on drop.
#[cfg(test)]
pub struct ExactScope(bool);

#[cfg(test)]
impl ExactScope {
    pub fn set(exact: bool) -> Self {
        Self(EXACT.swap(exact, std::sync::atomic::Ordering::Relaxed))
    }
}

#[cfg(test)]
impl Drop for ExactScope {
    fn drop(&mut self) {
        EXACT.store(self.0, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Test helper: sets `INK_NO_TC_ATTN` (prefill attention on the simdgroup kernels) while it lives and puts the
/// previous value back on drop. `--kv8` has no `--exact`, so this is how a test holds the KV8 prefill path that
/// hashes recorded before KV8's tensor-core prefill attention were taken on.
#[cfg(test)]
pub struct NoTcAttnScope(Option<std::ffi::OsString>);

#[cfg(test)]
impl NoTcAttnScope {
    pub fn set() -> Self {
        let previous = std::env::var_os("INK_NO_TC_ATTN");
        std::env::set_var("INK_NO_TC_ATTN", "1");
        Self(previous)
    }
}

#[cfg(test)]
impl Drop for NoTcAttnScope {
    fn drop(&mut self) {
        match self.0.take() {
            Some(value) => std::env::set_var("INK_NO_TC_ATTN", value),
            None => std::env::remove_var("INK_NO_TC_ATTN"),
        }
    }
}
/// process-wide override for `Engine::load`: force non-MPP Metal 3 simdgroup kernels (`--no-mpp` / `INKY_DISABLE_MPP=1`)
pub static DISABLE_MPP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Number of initial sink tokens always retained when `--full-attn-budget` pruning is active.
pub const FULL_ATTN_SINK: usize = 64;
/// Minimum allowed `--full-attn-budget` (64 sink + at least 64 recent keys).
pub const FULL_ATTN_MIN_BUDGET: usize = 128;
/// Process-wide default for `Engine::load`: opt-in far-key pruning budget on full-attention passes
/// (`0` = disabled / exact unpruned default).
pub static FULL_ATTN_BUDGET: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// Maximum sequence length supported by contiguous unpooled Layer 2 `Lane::new` buffers (`262,080` tokens).
/// Above `262,080`, `16,384 * cap` exceeds `u32::MAX` element offsets in `KvPrepArgs` / `AttnArgs`;
/// callers above `262,080` (`up to 2,097,152`) run on 64-bit block-addressed Layer 3 `Lane::new_blocked`.
pub const MAX_CONTIGUOUS_CONTEXT: usize =
    ((u32::MAX as usize - 1) / 16_384 / crate::blocks::BLOCK) * crate::blocks::BLOCK;
const _: () = assert!(MAX_CONTIGUOUS_CONTEXT == 262_080);
/// Maximum sequence length of a block-pooled Layer 3 lane (`Lane::new_blocked`): `32,768` 64-token blocks,
/// the widest per-lane block table the sparse scorer and `BlockedSlab` address.
pub const MAX_POOLED_CONTEXT: usize = crate::blocks::SPARSE_MAX_BLKS * crate::blocks::BLOCK;
const _: () = assert!(MAX_POOLED_CONTEXT == 2_097_152);

/// Where an engine's lanes keep K/V at the engine's full context length.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LaneStore {
    /// `Lane::new`: one contiguous Layer 2 buffer per attention kind (and the `--kv-disk` ring), whose kernels
    /// index `k_base + (g * cap + idx) * HD + d` in 32-bit element offsets.
    Contiguous,
    /// `Lane::new_blocked`: 64-token blocks in `Engine::block_pool`, addressed by 64-bit block-table entries and
    /// 64-bit in-block byte offsets.
    Pooled,
}

/// Check that lanes stored as `store` can hold `max_ctx` positions of a model with `n_full` full-attention slots.
///
/// A contiguous lane's largest K/V element index is `n_full * 2 * NKV * max_ctx * HD - 1`, computed in `uint` by
/// `k_kvprep`, `k_attn`, `k_kvprep_b`, `k_attn_b`, `k_attn_bt` and `k_attn_h`, so that product must stay below
/// `u32::MAX`. A pooled lane has no such product: it is bounded by its block table (`MAX_POOLED_CONTEXT`).
pub fn check_context_fits(max_ctx: usize, n_full: usize, store: LaneStore) -> Result<(), String> {
    match store {
        LaneStore::Contiguous => {
            let elems = n_full.saturating_mul(2).saturating_mul(NKV).saturating_mul(max_ctx).saturating_mul(HD);
            if elems >= u32::MAX as usize {
                return Err(format!(
                    "context {max_ctx} exceeds the {MAX_CONTIGUOUS_CONTEXT}-token limit of contiguous K/V lanes \
                     (32-bit K/V offsets); only block-pooled lanes reach {MAX_POOLED_CONTEXT}"
                ));
            }
        }
        LaneStore::Pooled => {
            if max_ctx > MAX_POOLED_CONTEXT {
                return Err(format!(
                    "context {max_ctx} exceeds the {MAX_POOLED_CONTEXT}-token limit of block-pooled K/V lanes"
                ));
            }
        }
    }
    Ok(())
}
/// Minimum allowed `--sparse-topk` value (64-token `Full` blocks dynamically retrieved per step).
pub const SPARSE_MIN_TOPK: usize = 2;
/// Maximum allowed `--sparse-topk` value (`SPARSE_4K_MAX_BLKS - 1 = 4,095` blocks = `262,080` retrieved tokens,
/// ensuring `SPARSE_WIDE_CAND_CAP - SPARSE_MAX_TOPK >= 257` per tournament chunk in `k_score_full_sketch_dec_wide`).
pub const SPARSE_MAX_TOPK: usize = 4095;
/// Default `--sparse-anchors` value (`4` blocks = `256` pinned prefix tokens).
pub const SPARSE_DEFAULT_ANCHORS: usize = 4;
/// Maximum allowed `--sparse-anchors` value.
pub const SPARSE_MAX_ANCHORS: usize = 4095;
/// Recent 64-token `Full` block slots always pinned on active `--sparse-topk` steps (`16` block slots:
/// `15` full blocks + `1..=64` active tail block = `961..=1,024` trailing tokens).
pub const SPARSE_RECENT_BLOCKS: usize = 16;
/// Minimum trailing tokens covered by `SPARSE_RECENT_BLOCKS` (`15 * 64 + 1 = 961` when `pos % 64 == 0`).
pub const SPARSE_RECENT_MIN_TOKENS: usize = (SPARSE_RECENT_BLOCKS - 1) * crate::blocks::BLOCK + 1;
/// Maximum trailing tokens covered by `SPARSE_RECENT_BLOCKS` (`16 * 64 = 1,024` when `pos % 64 == 63`).
pub const SPARSE_RECENT_MAX_TOKENS: usize = SPARSE_RECENT_BLOCKS * crate::blocks::BLOCK;
/// Default context floor (`65,536` tokens) when sparse Top-K is enabled as a long-context fleet preset.
pub const SPARSE_DEFAULT_MIN_CTX: usize = 65_536;
/// Process-wide default for `Engine::load`: opt-in `WHT-2bit-sketch` Top-K `Full` block count (`0` = disabled).
pub static SPARSE_TOPK: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// Process-wide default for `Engine::load`: pinned prefix `Full` block count when `--sparse-topk` is active.
pub static SPARSE_ANCHORS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(SPARSE_DEFAULT_ANCHORS);
/// Process-wide default for `Engine::load`: minimum context position (`pos + 1 > min_ctx`) before `--sparse-topk` activates (`0` = immediate).
pub static SPARSE_MIN_CTX: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// initial capacity (positions) of the K/V buffers; they grow with the context
const KV_CAP0: usize = 64;
/// MoE tile classes of the fp16 prefill path: (kernel, max tokens per tile, threads per threadgroup)
pub const NTC: usize = 2;
const MOE_CLS: [(&str, usize, usize); NTC] = [("k_moe_sg8", 128, 256), ("k_moe_sg4", 64, 128)];
/// Software-pipelined single-read SLC-localized MoE decode classes: `(kernel, max_tokens, threads_per_tg)`.
pub const NTC_DEC: usize = 2;
const MOE_DEC_CLS: [(&str, usize, usize); NTC_DEC] = [
    ("k_moe_dec_sg8", 128, 256),
    ("k_moe_dec_sg4", 64, 128),
];

/// The fp16 prefill MoE kernel of class `cls` (index into `MOE_CLS`) compiled for experts of type `wtype`, gate/up
/// (`situ`) or down; the generic `k_moe_sg8` / `k_moe_sg4`, which reads any type, for other types or with
/// `INK_GENERIC_MOE=1`. Same arithmetic, without the run-time format branches. The formats are those of the expert
/// tensors of the files inky serves: Q4_K gate/up with Q8_0 and Q5_0 down (Q4_K_M and its Q8_0-attention mix), and the
/// native NV4 and MX8.
/// Ported from chadlyb/erisinky 36c497fb by Chad ("My changes are Copyright (C) 2026 Rewt", GPL-3.0-or-later).
pub(crate) fn moe_sg_kernel(cls: usize, wtype: u32, situ: bool) -> &'static str {
    moe_sg_kernel_for(cls, wtype, situ, generic_moe_forced())
}

pub(crate) fn moe_sg_kernel_for(cls: usize, wtype: u32, situ: bool, generic: bool) -> &'static str {
    const NAMES: [[[&str; 5]; 2]; NTC] = [
        [
            ["k_moe_sg8_dn_q4k", "k_moe_sg8_dn_q8_0", "k_moe_sg8_dn_q5_0", "k_moe_sg8_dn_nv4", "k_moe_sg8_dn_mx8"],
            ["k_moe_sg8_gu_q4k", "k_moe_sg8_gu_q8_0", "k_moe_sg8_gu_q5_0", "k_moe_sg8_gu_nv4", "k_moe_sg8_gu_mx8"],
        ],
        [
            ["k_moe_sg4_dn_q4k", "k_moe_sg4_dn_q8_0", "k_moe_sg4_dn_q5_0", "k_moe_sg4_dn_nv4", "k_moe_sg4_dn_mx8"],
            ["k_moe_sg4_gu_q4k", "k_moe_sg4_gu_q8_0", "k_moe_sg4_gu_q5_0", "k_moe_sg4_gu_nv4", "k_moe_sg4_gu_mx8"],
        ],
    ];
    let ty = match wtype {
        T_Q4_K => 0,
        T_Q8_0 => 1,
        T_Q5_0 => 2,
        T_NV4 => 3,
        T_MX8 => 4,
        _ => return MOE_CLS[cls].0,
    };
    if generic {
        return MOE_CLS[cls].0;
    }
    NAMES[cls][situ as usize][ty]
}

/// The grouped decode's class 1 takes the register-fed kernels (`k_moe_dec_rg*`) unless `INK_OLD_MOE_RG=1` (developer A/B
/// of the bit-identical sg4 kernels); the fast-path report reads the same switch.
fn moe_rg_on() -> bool {
    static OLD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    !*OLD.get_or_init(|| switches::env("INK_OLD_MOE_RG"))
}

/// `INK_GENERIC_MOE=1`: the prefill MoE takes the generic kernel (developer A/B of [`moe_sg_kernel`]).
fn generic_moe_forced() -> bool {
    static FORCED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FORCED.get_or_init(|| switches::env("INK_GENERIC_MOE"))
}

/// `INK_DEC_FIXED_COST` (on by default; `0` opts out): decode's fixed-cost cuts (#297). Several jobs of one mixer share
/// one `k_mix_wave` dispatch; the sg4 dense decode GEMM runs the `k_gemm_dec_sg4*_4k` kernels (one 4 KiB weight tile,
/// eight threadgroups per core) and a uniform multi-segment GEMM (fused QKV) takes the format-specialised kernel.
/// Bit-identical to the opt-out (M5 logits hash at 1 and 24 lanes).
pub(crate) fn dec_fixed_cost_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| switches::env("INK_DEC_FIXED_COST"))
}

/// The sg4 dense decode GEMM for a dispatch whose segments are `wtype` when `uniform`: the 4 KiB-ring kernels of
/// [`dec_fixed_cost_on`] (every segment sharing `wtype` takes the specialised one; the kernel selects its segment),
/// else the 8 KiB-ring kernels of [`gemm_dec_sg4_kernel`] (one segment only).
pub(crate) fn gemm_dec_sg4_kernel_for(wtype: u32, nseg: usize, uniform: bool, fixed_cost: bool) -> &'static str {
    if !fixed_cost {
        return gemm_dec_sg4_kernel(wtype, nseg == 1);
    }
    if !uniform {
        return "k_gemm_dec_sg4_4k";
    }
    match wtype {
        T_Q4_K => "k_gemm_dec_sg4_q4k_4k",
        T_Q6_K => "k_gemm_dec_sg4_q6k_4k",
        T_Q8_0 => "k_gemm_dec_sg4_q8_0_4k",
        T_BF16 => "k_gemm_dec_sg4_bf16_4k",
        _ => "k_gemm_dec_sg4_4k",
    }
}

#[inline]
pub(crate) fn gemm_dec_sg4_kernel(wtype: u32, single_seg: bool) -> &'static str {
    if !single_seg {
        return "k_gemm_dec_sg4";
    }
    match wtype {
        T_Q4_K => "k_gemm_dec_sg4_q4k",
        T_Q6_K => "k_gemm_dec_sg4_q6k",
        T_Q8_0 => "k_gemm_dec_sg4_q8_0",
        T_BF16 => "k_gemm_dec_sg4_bf16",
        _ => "k_gemm_dec_sg4",
    }
}

#[inline]
pub(crate) fn moe_dec_sg4_kernel(wtype: u32, situ: bool) -> &'static str {
    match (situ, wtype) {
        (true, T_Q4_K) => "k_moe_dec_sg4_4k_gu_q4k",
        (true, T_Q5_0) => "k_moe_dec_sg4_4k_gu_q5_0",
        (true, T_Q8_0) => "k_moe_dec_sg4_4k_gu_q8_0",
        (true, T_Q6_K) => "k_moe_dec_sg4_4k_gu_q6k",
        (false, T_Q4_K) => "k_moe_dec_sg4_4k_dn_q4k",
        (false, T_Q5_0) => "k_moe_dec_sg4_4k_dn_q5_0",
        (false, T_Q8_0) => "k_moe_dec_sg4_4k_dn_q8_0",
        (false, T_Q6_K) => "k_moe_dec_sg4_4k_dn_q6k",
        _ => "k_moe_dec_sg4_4k",
    }
}
/// Simdgroups per threadgroup of the compiled `k_moe_dec_rg<NSG>_*` kernels (each simdgroup one 16-row block).
pub const MOE_RG_NSGS: [usize; 3] = [1, 2, 4];
/// The ones the grouped decode dispatches.
pub const MOE_RG_NSG: usize = 1;

/// The register-fed kernels one layer's grouped decode takes for class 1, gate/up and down apart (`None`: the sg4 kernel).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct MoeRgDec {
    pub gu: Option<&'static str>,
    pub dn: Option<&'static str>,
}
impl MoeRgDec {
    pub fn pick(on: bool, gu_ty: u32, dn_ty: u32) -> Self {
        if !on {
            return Self::default();
        }
        Self { gu: moe_dec_rg_kernel(MOE_RG_NSG, gu_ty, true), dn: moe_dec_rg_kernel(MOE_RG_NSG, dn_ty, false) }
    }
}

/// The register-fed MoE decode kernel (`k_moe_dec_rg`, prefill.metal) for `nsg` blocks per threadgroup, experts of type
/// `wtype`, gate/up (`situ`) or down; `None` for the formats it is not compiled for (those keep `moe_dec_sg4_kernel`).
pub(crate) fn moe_dec_rg_kernel(nsg: usize, wtype: u32, situ: bool) -> Option<&'static str> {
    const NAMES: [[[&str; 3]; 2]; 3] = [
        [["k_moe_dec_rg1_dn_q4k", "k_moe_dec_rg1_dn_q8_0", "k_moe_dec_rg1_dn_q5_0"], ["k_moe_dec_rg1_gu_q4k", "k_moe_dec_rg1_gu_q8_0", "k_moe_dec_rg1_gu_q5_0"]],
        [["k_moe_dec_rg2_dn_q4k", "k_moe_dec_rg2_dn_q8_0", "k_moe_dec_rg2_dn_q5_0"], ["k_moe_dec_rg2_gu_q4k", "k_moe_dec_rg2_gu_q8_0", "k_moe_dec_rg2_gu_q5_0"]],
        [["k_moe_dec_rg4_dn_q4k", "k_moe_dec_rg4_dn_q8_0", "k_moe_dec_rg4_dn_q5_0"], ["k_moe_dec_rg4_gu_q4k", "k_moe_dec_rg4_gu_q8_0", "k_moe_dec_rg4_gu_q5_0"]],
    ];
    let n = MOE_RG_NSGS.iter().position(|&x| x == nsg)?;
    let ty = match wtype {
        T_Q4_K => 0,
        T_Q8_0 => 1,
        T_Q5_0 => 2,
        _ => return None,
    };
    Some(NAMES[n][situ as usize][ty])
}
pub const MAX_SPLIT: usize = 256;
/// Maximum decode lanes grouped onto one shared-KV tile read in `k_attn_grp_dec`.
pub const DEC_GRP_MAX: usize = 8;
/// Maximum fixed 64-token splits in a sliding-window (`EXT = 1024`) decode step (`1024 / 64 + 1 = 17`).
pub const MAX_SWA_SPLIT: usize = EXT / crate::blocks::BLOCK + 1;

/// kernel classes, for skip-mask profiling
pub const CLS_NAMES: &[&str] = &[
    "embed",
    "mix_attn",
    "qkv",
    "attn",
    "combine",
    "wo",
    "mix_ffn",
    "router",
    "moe_gu",
    "moe_down",
    "ctrl_down",
    "ctrl_apply",
    "out_mix",
    "lm_head",
    "argmax",
    "kvprep",
    "wo_post",
    "gather",
    "moe_comb",
    "ffn_post",
    "ctrl_norm",
    "topk_route",
];
const C_KVPREP: u32 = 15;
const C_WOPOST: u32 = 16;
const C_GATHER: u32 = 17;
const C_COMB2: u32 = 18;
const C_FFNPOST: u32 = 19;
const C_CTRLN: u32 = 20;
const C_TOPK: u32 = 21;
const C_EMBED: u32 = 0;
const C_MIXA: u32 = 1;
const C_QKV: u32 = 2;
const C_ATTN: u32 = 3;
const C_COMB: u32 = 4;
const C_WO: u32 = 5;
const C_MIXF: u32 = 6;
const C_ROUTER: u32 = 7;
const C_GU: u32 = 8;
const C_DOWN: u32 = 9;
const C_CTRLD: u32 = 10;
const C_CTRLA: u32 = 11;
const C_OMIX: u32 = 12;
const C_LMHEAD: u32 = 13;
const C_ARGMAX: u32 = 14;

pub const KERNELS_NON_MPP: &[&str] = &[
    "k_embed", "k_embed_dec", "k_mix", "k_mv", "k_mvb", "k_epi", "k_ctrl_apply",
    "k_attn", "k_kvprep_dec", "k_attn_dec_solo", "k_attn_grp_dec", "k_attn_combine", "k_attn_combine_dec",
    "k_attn_fixed_b", "k_attn_fixed_b_blk", "k_attn_fixed_combine",
    "k_moe_gu", "k_moe_down", "k_argmax1", "k_argmax2", "k_gumbel", "k_topk_cand1", "k_topk_cand2", "k_loopcd_hidden", "k_loopcd_blend", "k_dspark_reject", "k_topk",
    "k_gemm", "k_moe_gemm", "k_gemm_dec", "k_moe_gemm_dec", "k_topk_b", "k_moe_route", "k_moe_comb_b", "k_postconv_b",
    "k_postconv_state_dec", "k_state_upd", "k_state_keep", "k_kvprep_b", "k_kvprep_b_blk",
    "k_attn_b", "k_attn_b_blk", "k_ctrl_apply_b", "k_tohalf", "k_kvcopy", "k_devcopy", "k_rowcopy", "k_zero",
    "k_mix_b_1_1", "k_mix_b_2_1", "k_mix_b_3_1", "k_mix_b_4_1", "k_mix_b_5_1", "k_mix_b_6_1",
    "k_mix_b_1_3", "k_mix_b_2_3", "k_mix_b_3_3", "k_mix_b_4_3", "k_mix_b_5_3", "k_mix_b_6_3",
    "k_mix_b_1_4", "k_mix_b_2_4", "k_mix_b_3_4", "k_mix_b_4_4", "k_mix_b_5_4", "k_mix_b_6_4",
    "k_mix_b_id", "k_mix_wave", "k_touch",
    "k_build_full_sketch_blk", "k_build_full_sketch_slots", "k_update_full_sketch_dec",
    "k_build_full_sketch_l2", "k_kvprep_l2_dec",
    "k_score_full_sketch_dec", "k_score_full_sketch_dec_1k", "k_score_full_sketch_dec_wide", "k_attn_sparse_dec",
    "k_sparse_pf_prep", "k_sparse_pf_mask",
    "k_attn_combine_sparse_rows",
];

pub const KERNELS: &[&str] = &[
    "k_embed",
    "k_embed_dec",
    "k_mix",
    "k_mv",
    "k_mvb",
    "k_epi",
    "k_ctrl_apply",
    "k_attn",
    "k_kvprep_dec",
    "k_attn_dec_solo",
    "k_attn_grp_dec",
    "k_attn_combine",
    "k_attn_combine_dec",
    "k_attn_fixed_b",
    "k_attn_fixed_b_blk",
    "k_attn_fixed_combine",
    "k_moe_gu",
    "k_moe_down",
    "k_argmax1",
    "k_argmax2",
    "k_gumbel",
    "k_topk_cand1",
    "k_topk_cand2",
    "k_loopcd_hidden", "k_loopcd_blend",
    "k_dspark_reject",
    "k_topk",
    "k_gemm",
    "k_moe_gemm",
    "k_gemm_dec",
    "k_moe_gemm_dec",
    "k_gemm_t",
    "k_moe_gemm_t",
    "k_topk_b",
    "k_moe_route",
    "k_moe_comb_b",
    "k_postconv_b",
    "k_postconv_state_dec",
    "k_state_upd",
    "k_state_keep",
    "k_kvprep_b",
    "k_kvprep_b_blk",
    "k_attn_b",
    "k_attn_b_blk",
    "k_attn_bt",
    "k_attn_bt_blk",
    "k_ctrl_apply_b",
    "k_tohalf",
    "k_gemm_sg8",
    "k_gemm_sg4",
    "k_gemm_dec_sg8",
    "k_gemm_dec_sg4",
    "k_gemm_dec_sg4_q4k",
    "k_gemm_dec_sg4_q6k",
    "k_gemm_dec_sg4_q8_0",
    "k_gemm_q8_four_outputs",
    "k_gemm_dec_sg4_bf16",
    "k_gemm_dec_sg4_4k",
    "k_gemm_dec_sg4_q4k_4k",
    "k_gemm_dec_sg4_q6k_4k",
    "k_gemm_dec_sg4_q8_0_4k",
    "k_gemm_dec_sg4_bf16_4k",
    "k_gemm_bf16_dec",
    "k_moe_sg8",
    "k_moe_sg4",
    "k_moe_dec_sg8",
    "k_moe_dec_sg4",
    "k_moe_dec_sg4_4k",
    "k_moe_dec_sg4_4k_gu_q4k",
    "k_moe_dec_sg4_4k_gu_q5_0",
    "k_moe_dec_sg4_4k_gu_q8_0",
    "k_moe_dec_sg4_4k_gu_q6k",
    "k_moe_dec_sg4_4k_dn_q4k",
    "k_moe_dec_sg4_4k_dn_q5_0",
    "k_moe_dec_sg4_4k_dn_q8_0",
    "k_moe_dec_sg4_4k_dn_q6k",
    "k_moe_dec_rg1_gu_q4k",
    "k_moe_dec_rg1_gu_q8_0",
    "k_moe_dec_rg1_gu_q5_0",
    "k_moe_dec_rg1_dn_q4k",
    "k_moe_dec_rg1_dn_q8_0",
    "k_moe_dec_rg1_dn_q5_0",
    "k_ctrl_gf",
    "k_moe_route3",
    "k_moe_topk_route3",
    "k_moe_topk_route_dec",
    "k_moe_comb_h",
    "k_attn_h",
    "k_attn_h_blk",
    "k_attn_tc_fixed_blk",
    "k_attn_tc_fixed_b",
    "k_attn_tc_dec",
    "k_attn_tc_dec_solo",
    "k_attn_tc_grp_dec",
    "k_attn_tc_sparse_dec",
    "k_kvcopy",
    "k_devcopy",
    "k_rowcopy",
    "k_zero",
    "k_mix_b_1_1",
    "k_mix_b_2_1",
    "k_mix_b_3_1",
    "k_mix_b_4_1",
    "k_mix_b_5_1",
    "k_mix_b_6_1",
    "k_mix_b_1_3",
    "k_mix_b_2_3",
    "k_mix_b_3_3",
    "k_mix_b_4_3",
    "k_mix_b_5_3",
    "k_mix_b_6_3",
    "k_mix_b_1_4",
    "k_mix_b_2_4",
    "k_mix_b_3_4",
    "k_mix_b_4_4",
    "k_mix_b_5_4",
    "k_mix_b_6_4",
    "k_mix_b_id",
    "k_mix_wave",
    "k_touch",
    "k_build_full_sketch_blk",
    "k_build_full_sketch_slots",
    "k_update_full_sketch_dec",
    "k_build_full_sketch_l2",
    "k_kvprep_l2_dec",
    "k_score_full_sketch_dec",
    "k_score_full_sketch_dec_1k",
    "k_score_full_sketch_dec_wide",
    "k_attn_sparse_dec",
    "k_sparse_pf_prep",
    "k_sparse_pf_mask",
    "k_attn_combine_sparse_rows",
];

// ----------------------------------------------------------------------------- kernel arg structs (mirror kernels.metal)
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct BuildSketchBlkArgs {
    pass_idx: u32,
    slots_per_slab: u32,
    lo_blk: u32,
    n_blks: u32,
    end_pos: u32,
    pad: [u32; 3],
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct BuildSketchSlotsArgs {
    n_slots: u32,
    slots_per_slab: u32,
    pad: [u32; 2],
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct UpdateSketchDecArgs {
    desc_off: u32,
    pass_idx: u32,
    slots_per_slab: u32,
    nspans: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct BuildSketchL2Args {
    pass_idx: u32,
    cap: u32,
    lo_blk: u32,
    n_blks: u32,
    end_pos: u32,
    single_sb_pos: u32,
    use_single_sb: u32,
    pad0: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct KvPrepL2DecArgs {
    pos: u32,
    cap: u32,
    k_base: u32,
    v_base: u32,
    cs_off: u32,
    q_off: u32,
    k_off: u32,
    v_off: u32,
    r_off: u32,
    qp_off: u32,
    rp_off: u32,
    kv_cur_off: u32,
    kdyn_off: i32,
    vdyn_off: i32,
    kconv_w: u32,
    vconv_w: u32,
    qclip_w: u32,
    relclip_w: u32,
    pass_idx: u32,
    flags: u32,
    tau: f32,
    log_alpha: f32,
    log_floor: f32,
    sink_off: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct SparseDecTask {
    span_idx: u32,
    pos: u32,
    bt_full_base: u32,
    anchor_blks: u32,
    far_start_blk: u32,
    n_far_blks: u32,
    recent_start_blk: u32,
    total_blks: u32,
    top_k: u32,
    total_sel_blks: u32,
    blks_per_split: u32,
    nsplit: u32,
    sel_out_base: u32,
    qp_off: u32,
    rp_off: u32,
    sink_off: u32,
    kv_cur_off: u32,
    part_off: u32,
    kv_cap: u32,
    flags: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct ScoreFullSketchArgs {
    pass_idx: u32,
    slots_per_slab: u32,
    n_tasks: u32,
    is_paged: u32,
    tasks_u32_off: u32,
    sel_u32_base: u32,
    pass_sel_stride: u32,
    pad0: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct AttnSparseDecArgs {
    pass_idx: u32,
    n_tasks: u32,
    is_paged: u32,
    relbias_w: u32,
    tasks_u32_off: u32,
    sel_u32_base: u32,
    pass_sel_stride: u32,
    pad0: u32,
}
/// `k_attn_combine_sparse_rows`: the split combine of verify rows that ran `k_attn_sparse_dec` (one task per row).
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct CombineSparseRowsArgs {
    tasks_u32_off: u32,
    n_tasks: u32,
    pos0: u32,
    gate_off: u32,
    out_off: u32,
    hout: u32,
    pad0: u32,
    pad1: u32,
}
const _: () = assert!(std::mem::size_of::<KvPrepL2DecArgs>() == 96);
const _: () = assert!(std::mem::size_of::<SparseDecTask>() == 80);
/// Task slots of Layer 2 sparse decode steps at the start of `sparse_buf`. The CPU writes a step's `SparseDecTask`
/// when it encodes the step; the GPU reads it when the step runs. `Session::generate` encodes a step while the one
/// before it is in flight, so each step takes the next slot of a ring, and a slot is rewritten only after the
/// command buffer that read it has finished ([`Engine::take_l2_sparse_task_slot`]).
const L2_SPARSE_TASK_SLOTS: usize = 4;
/// u32 words of one Layer 2 task slot.
const L2_SPARSE_TASK_U32: usize = 32;
/// u32 offset of a Layer 2 step's selected-block lists in `sparse_buf`: after the task slots. The GPU writes and
/// reads them inside one step, and steps run in commit order, so steps in flight can share them.
const L2_SPARSE_SEL_BASE: usize = L2_SPARSE_TASK_SLOTS * L2_SPARSE_TASK_U32;
const _: () = assert!(std::mem::size_of::<SparseDecTask>() <= L2_SPARSE_TASK_U32 * 4);
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct EmbedArgs {
    emb_lo: u32,
    emb_hi: u32,
    row_bytes: u32,
    norm_off: u32,
    out0: u32,
    out1: u32,
    tok_index: u32,
    eps: f32,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct DecodeSpanDesc {
    tok_id: i32,
    pos: u32,
    cs_base: u32,
    bt_full_base: u32,
    bt_win_base: u32,
    part_off: u32,
    swa_nkeys: u32,
    swa_first_pos: u32,
    swa_kps: u32,
    swa_nsplit: u32,
    full_nkeys: u32,
    full_kps: u32,
    full_nsplit: u32,
    full_tau: f32,
    swa_tau: f32,
    full_recent_start: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct EmbedDecArgs {
    emb_lo: u32,
    emb_hi: u32,
    row_bytes: u32,
    norm_off: u32,
    out_off: u32,
    desc_off: u32,
    eps: f32,
    pad: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct CombineDecArgs {
    desc_off: u32,
    gate_off: u32,
    out_off: u32,
    swa: u32,
    hout: u32,
    pad: [u32; 3],
}
#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct DecAttnGroup {
    pub abs_sp: u32,
    pub count: u32,
    pub span_idx: [u16; DEC_GRP_MAX],
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct KvPrepDecArgs {
    desc_off: u32,
    pass_idx: u32,
    cs_slot: u32,
    swa: u32,
    q_off: u32,
    k_off: u32,
    v_off: u32,
    r_off: u32,
    qp_off: u32,
    rp_off: u32,
    kv_cur_off: u32,
    kdyn_off: i32,
    vdyn_off: i32,
    kconv_w: u32,
    vconv_w: u32,
    qclip_w: u32,
    relclip_w: u32,
    log_alpha: f32,
    log_floor: f32,
    sink_off: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct AttnGrpDecArgs {
    desc_off: u32,
    grp_off: u32,
    qp_off: u32,
    rp_off: u32,
    kv_cur_off: u32,
    sink_off: u32,
    relbias_w: u32,
    pass_idx: u32,
    kps: u32,
    swa: u32,
    pad0: u32,
    pad1: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct PostConvDecArgs {
    desc_off: u32,
    y_off: u32,
    res_off: u32,
    out_off: u32,
    cs_slot_off: u32,
    convw_off: u32,
    has_res: u32,
    no_state_write: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct MixJob {
    n_s: u32,
    n_q: u32,
    s_off: [u32; 6],
    q_off: i32,
    out_off: [u32; 4],
    norm_off: [i32; 4],
    eps: f32,
    tstride: u32,
    ncopy: [[i32; 3]; 4],
    ntok: u32,
    hcopy: [[i32; 3]; 4],
    hout: [i32; 4],
    hstride: u32,
    nof32: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Seg {
    w_lo: u32,
    w_hi: u32,
    row_bytes: u32,
    wtype: u32,
    nrows: u32,
    k: u32,
    tg_start: u32,
    in_off: u32,
    in2_off: i32,
    norm_off: i32,
    ss_off: i32,
    ss_n: i32,
    out_off: u32,
    epi: u32,
    res_off: i32,
    cs_off: u32,
    convw_off: u32,
    pad: [u32; 3],
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct MvArgs {
    nseg: u32,
    eps: f32,
    post: u32,
    ctr: u32,
    bias_off: u32,
    sel_off: u32,
    wscale: f32,
    pad: u32,
    seg: [Seg; 12],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct CtrlJob {
    u_off: u32,
    m_off: u32,
    d_off: u32,
    out_off: u32,
    gain_off: u32,
    forget_off: u32,
    res_out: u32,
    ss_off: u32,
    norm_w: i32,
    ctr: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct CtrlArgs {
    n_c: u32,
    tstride: u32,
    pad: [u32; 2],
    job: [CtrlJob; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct AttnArgs {
    pos: u32,
    nkeys: u32,
    first_pos: u32,
    ring: u32,
    cap: u32,
    k_base: u32,
    v_base: u32,
    cs_off: u32,
    q_off: u32,
    k_off: u32,
    v_off: u32,
    r_off: u32,
    sink_off: u32,
    kdyn_off: i32,
    vdyn_off: i32,
    part_off: u32,
    kconv_w: u32,
    vconv_w: u32,
    qclip_w: u32,
    relclip_w: u32,
    relbias_w: u32,
    tau: f32,
    kps: u32,
    nsplit: u32,
    ctr: u32,
    gate_off: u32,
    out_off: u32,
    pad: u32,
    sp0: u32,
    noown: u32,
    gstr: u32,
    istr: u32,
    idx0: u32,
    lastbias: f32,
    log_alpha: f32,
    log_floor: f32,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct PreparedAttnArgs {
    pos0: u32,
    window: u32,
    cap: u32,
    idx0: i32,
    k_base: u32,
    v_base: u32,
    q_off: u32,
    r_off: u32,
    sink_off: u32,
    gate_off: u32,
    out_off: u32,
    relbias_w: u32,
    part_off: u32,
    kps: u32,
    nsplit: u32,
    half_io: u32,
    ring: u32,
    full_budget: u32,
    /// KV4: the pass slot whose Rademacher signs `k_attn_fixed_combine` undoes (0 otherwise)
    kv4_slot: u32,
    /// `k_attn_fixed_b_blk`: query rows per threadgroup (1..=ATT_TG_ROWS) and rows in the batch
    tg_rows: u32,
    nrows: u32,
    pad: [u32; 3],
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct DevCopyArgs {
    src: u32,
    dst: u32,
    n: u32,
    pad: u32,
}
/// One span's rows for `k_rowcopy` (prefill.metal).
#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
struct RowCopySpan {
    src_row: u32,
    dst_row: u32,
    rows: u32,
    pad: u32,
}
/// `k_rowcopy` arguments: one table entry per span, at most `MAX_SPANS` of them (2,080 bytes of inline constants).
#[repr(C)]
#[derive(Clone, Copy)]
struct RowCopyArgs {
    src_off: u32,
    dst_off: u32,
    words: u32,
    src_stride: u32,
    dst_stride: u32,
    nspan: u32,
    pad: [u32; 2],
    sp: [RowCopySpan; MAX_SPANS],
}

/// One span of a multi-span tail trim: its query side covers its local rows `[ts, ts + rows)`, which sit at compact
/// rows `[c0, c0 + rows)` of the trimmed layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TailSpan {
    pub ts: usize,
    pub rows: usize,
    pub c0: usize,
}

/// The last-layer tail trim of a step with more than one span (a prefill step, or a mixed step's prefill spans). Keys,
/// values, the K/V caches and their convolution states cover every row; queries, attention, the output projection,
/// both post-convs and the FFN run only on each span's tail ([`fast_paths::tail_trim_start`]: the last `TAIL_ROWS`
/// rows of a span longer than `TAIL_MIN_T`, every row of a shorter one), gathered into `n` compact rows. A mixed
/// step's leading one-row decode rows each keep their row, and land at compact row `si`, their batch row
/// ([`TailPlan::for_step`]): the fused decode kernels (`k_postconv_state_dec`, the decode attention) address row
/// `si` of whichever layout they are given, so they read and write the compact layout unchanged.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct TailPlan {
    pub spans: Vec<TailSpan>,
    pub n: usize,
}

impl TailPlan {
    /// The plan for spans of these lengths, or `None` when there are fewer than two spans, too many for one
    /// `k_rowcopy` table, or no span long enough to trim.
    #[cfg(test)]
    pub(crate) fn new(lens: &[usize]) -> Option<TailPlan> {
        let starts: Vec<usize> = lens.iter().map(|&t| fast_paths::tail_trim_start(t)).collect();
        Self::with_starts(lens, &starts)
    }

    /// The plan for spans of these lengths trimmed from these starts (`ts <= tail_trim_start(t)`; 0 keeps every row),
    /// or `None` when there are fewer than two spans, too many for one `k_rowcopy` table, or nothing to trim.
    pub(crate) fn with_starts(lens: &[usize], starts: &[usize]) -> Option<TailPlan> {
        assert_eq!(lens.len(), starts.len());
        if lens.len() < 2 || lens.len() > MAX_SPANS || starts.iter().all(|&ts| ts == 0) {
            return None;
        }
        let mut c0 = 0;
        let spans = lens
            .iter()
            .zip(starts)
            .map(|(&t, &ts)| {
                assert!(t > 0, "a prefill span has at least one row");
                assert!(ts <= fast_paths::tail_trim_start(t), "a trim keeps at least the tail trim's rows");
                let s = TailSpan { ts, rows: t - ts, c0 };
                c0 += s.rows;
                s
            })
            .collect();
        Some(TailPlan { spans, n: c0 })
    }

    /// The plan for a step's last layer: spans of these lengths (batch rows `row0`) trimmed from these starts, the
    /// first `n_dec` of them one-row decode rows (a mixed step; 0 for a prefill step). Each decode row keeps its row
    /// (`ts` 0) at compact row `si`, which is its batch row `row0[si]`, so the compact layout and the mixed step's
    /// decode rows agree; the prefill spans follow from compact row `n_dec`. `None` as [`TailPlan::with_starts`].
    pub(crate) fn for_step(lens: &[usize], starts: &[usize], n_dec: usize, row0: &[usize]) -> Option<TailPlan> {
        assert!(n_dec <= lens.len() && row0.len() == lens.len(), "one batch row per span, n_dec <= spans");
        for si in 0..n_dec {
            assert_eq!((lens[si], starts[si]), (1, 0), "decode row {si} is one row, kept whole");
            assert_eq!(row0[si], si, "decode row {si} is batch row {si}");
        }
        let plan = Self::with_starts(lens, starts)?;
        debug_assert!(plan.spans[..n_dec].iter().enumerate().all(|(si, s)| *s == TailSpan { ts: 0, rows: 1, c0: si }));
        Some(plan)
    }

    /// `k_rowcopy` table from each span's tail in the batch layout (`row0[si] + ts`) to its compact rows (`gather`),
    /// or back (`!gather`).
    fn copy_table(&self, row0: &[usize], gather: bool) -> Vec<RowCopySpan> {
        self.spans
            .iter()
            .zip(row0)
            .map(|(s, &r0)| {
                let (batch, compact) = ((r0 + s.ts) as u32, s.c0 as u32);
                let (src_row, dst_row) = if gather { (batch, compact) } else { (compact, batch) };
                RowCopySpan { src_row, dst_row, rows: s.rows as u32, pad: 0 }
            })
            .collect()
    }
}
/// One LM-head GEMM of a batched multi-span prefill head ([`span_logits_gemms`]): logits rows `[k0, k0 + rows)` of
/// the wanted spans, read from those half rows of `xh[0]`. `direct`: the GEMM writes `b.lg` rows `k0..` itself (the
/// wanted spans are `0..m`); otherwise it writes scratch rows `0..rows` and `copies` scatter them to each span's row.
#[derive(Clone, Debug, PartialEq, Eq)]
struct LogitsGemm {
    k0: usize,
    rows: usize,
    direct: bool,
    copies: Vec<RowCopySpan>,
}

/// The LM-head GEMMs for the logits rows of spans `want` (increasing span indices; row `k` is span `want[k]`) with
/// `scratch_rows` vocabulary rows of scratch: one GEMM when the spans are `0..m`, else one per `scratch_rows` rows
/// (at most `MAX_SPANS`, one `k_rowcopy` table), runs of consecutive spans merged into one copy. `None` when there
/// is no scratch row: the caller then runs one GEMM per span.
fn span_logits_gemms(want: &[usize], scratch_rows: usize) -> Option<Vec<LogitsGemm>> {
    assert!(want.windows(2).all(|w| w[0] < w[1]), "wanted spans in increasing order");
    if want.iter().enumerate().all(|(k, &si)| k == si) {
        return Some(vec![LogitsGemm { k0: 0, rows: want.len(), direct: true, copies: Vec::new() }]);
    }
    let per = scratch_rows.min(MAX_SPANS);
    if per == 0 {
        return None;
    }
    let gemms = want
        .chunks(per)
        .enumerate()
        .map(|(g, chunk)| {
            let mut copies: Vec<RowCopySpan> = Vec::new();
            for (j, &si) in chunk.iter().enumerate() {
                let (j, si) = (j as u32, si as u32);
                match copies.last_mut() {
                    Some(c) if c.src_row + c.rows == j && c.dst_row + c.rows == si => c.rows += 1,
                    _ => copies.push(RowCopySpan { src_row: j, dst_row: si, rows: 1, pad: 0 }),
                }
            }
            LogitsGemm { k0: g * per, rows: chunk.len(), direct: false, copies }
        })
        .collect();
    Some(gemms)
}

/// Vocabulary rows of scratch the batched multi-span LM head may use: the MoE output scratch `b.yd`, idle after the last
/// layer, up to the split partials `b.part` that follow it.
fn span_logits_scratch_rows(b: &BArena, vocab_pad: usize) -> usize {
    (b.part - b.yd) as usize / vocab_pad
}

/// dev (key eviction experiments): the far keys of the full-attention slots replaced by a selection (`rows` per group,
/// the last one a summary of the evicted keys with score bias `lastbias`); keys from position `r0` on are untouched
pub struct Prune {
    bag: Buf,
    rows: usize,
    r0: usize,
    lastbias: f32,
    use_sum: bool,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct CombineArgs {
    part_off: u32,
    nsplit: u32,
    gate_off: u32,
    out_off: u32,
    hout: u32,
    pad: [u32; 3],
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct EpiArgs {
    out_off: u32,
    res_off: i32,
    cs_off: u32,
    convw_off: u32,
    n: u32,
    pad: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct MoeArgs {
    logits_off: u32,
    bias_off: u32,
    sel_off: u32,
    x_off: u32,
    norm_off: i32,
    ss_off: i32,
    ss_n: i32,
    eps: f32,
    gu_lo: u32,
    gu_hi: u32,
    gu_expert_bytes: u32,
    gu_row_bytes: u32,
    act_off: u32,
    wscale: f32,
    beta: f32,
    lbeta: f32,
    dn_lo: u32,
    dn_hi: u32,
    dn_expert_bytes: u32,
    dn_row_bytes: u32,
    dn_type: u32,
    out_off: u32,
    res_off: i32,
    cs_off: u32,
    convw_off: u32,
    gu_type: u32,
    gu_gs_lo: u32,
    gu_gs_hi: u32,
    dn_gs_lo: u32,
    dn_gs_hi: u32,
    no_state_write: u32,
    pad1: u32,
}

// ---- prefill arg structs (mirror prefill.metal)
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct GSeg {
    w_lo: u32,
    w_hi: u32,
    row_bytes: u32,
    wtype: u32,
    nrows: u32,
    k: u32,
    tile_start: u32,
    in_off: u32,
    out_off: u32,
    ldo: u32,
    wsrc: u32,
    in2: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct ToHalfArgs {
    src_off: u32,
    dst_off: u32,
    k: u32,
    rows: u32,
    perm_off: u32,
    gather: u32,
    src_stride: u32,
    dst_stride: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct HSeg {
    w_lo: u32,
    w_hi: u32,
    row_bytes: u32,
    wtype: u32,
    nrows: u32,
    k: u32,
    tile_start: u32,
    xh_off: u32,
    out_off: u32,
    ldo: u32,
    wsrc: u32,
    hout: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct LoraAJob {
    at_off: u32,
    x_off: u32,
    x_stride: u32,
    x_half: u32,
    k: u32,
    rows: u32,
    rows_pad: u32,
    u_off: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct LoraAArgs {
    njobs: u32,
    ksplit: u32,
    pad: [u32; 2],
    job: [LoraAJob; 4],
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct LoraBJob {
    b_off: u32,
    u_off: u32,
    y_off: u32,
    y_stride: u32,
    y_half: u32,
    nout: u32,
    rows: u32,
    rows_pad: u32,
    tile0: u32,
    pad: [u32; 3],
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct LoraBArgs {
    njobs: u32,
    ksplit: u32,
    scale: f32,
    pad: u32,
    job: [LoraBJob; 4],
}
/// One runtime-LoRA update (`Engine::lora_apply`): projection `proj` of the layer reads `rows` rows of `x` (row stride
/// `x_stride` elements, half when `x_half`) and adds into `y` (row stride `y_stride` elements, half when `y_half`).
/// Offsets are in floats of the activation arena.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LoraJob {
    pub proj: crate::lora::Proj,
    pub x_off: u32,
    pub x_stride: u32,
    pub x_half: bool,
    pub y_off: u32,
    pub y_stride: u32,
    pub y_half: bool,
    pub rows: usize,
}
/// The two dispatches of one runtime-LoRA update (`Engine::lora_apply`).
pub(crate) struct LoraPlan {
    a: LoraAArgs,
    b: LoraBArgs,
    row_tiles: usize,
    out_tiles: usize,
    njobs: usize,
    /// rank-space scratch floats the jobs' partials take
    u_floats: usize,
}

impl LoraPlan {
    fn new(slots: &[crate::lora::LoraSlot; 4], scale: f32, jobs: &[LoraJob]) -> LoraPlan {
        use crate::lora::{KSPLIT, MAX_RANK, ROWS_PER_TG};
        assert!(!jobs.is_empty() && jobs.len() <= 4);
        let mut a = LoraAArgs { njobs: jobs.len() as u32, ksplit: KSPLIT as u32, ..Default::default() };
        let mut b = LoraBArgs { njobs: jobs.len() as u32, ksplit: KSPLIT as u32, scale, ..Default::default() };
        let (mut u, mut tiles, mut row_tiles) = (0usize, 0u32, 0usize);
        for (i, j) in jobs.iter().enumerate() {
            let s = slots[j.proj.index()];
            assert!((s.k as usize).is_multiple_of(8 * KSPLIT), "LoRA: k = {} does not split into {} slices", s.k, 8 * KSPLIT);
            let rows_pad = j.rows.div_ceil(ROWS_PER_TG) * ROWS_PER_TG;
            a.job[i] = LoraAJob {
                at_off: s.at_off,
                x_off: j.x_off,
                x_stride: j.x_stride,
                x_half: j.x_half as u32,
                k: s.k,
                rows: j.rows as u32,
                rows_pad: rows_pad as u32,
                u_off: u as u32,
            };
            b.job[i] = LoraBJob {
                b_off: s.b_off,
                u_off: u as u32,
                y_off: j.y_off,
                y_stride: j.y_stride,
                y_half: j.y_half as u32,
                nout: s.nout,
                rows: j.rows as u32,
                rows_pad: rows_pad as u32,
                tile0: tiles,
                pad: [0; 3],
            };
            u += KSPLIT * rows_pad * MAX_RANK;
            tiles += s.nout.div_ceil(256);
            row_tiles = row_tiles.max(rows_pad / ROWS_PER_TG);
        }
        LoraPlan { a, b, row_tiles, out_tiles: tiles as usize, njobs: jobs.len(), u_floats: u }
    }
    fn grid_a(&self) -> (usize, usize, usize) {
        (self.row_tiles, self.njobs, crate::lora::KSPLIT)
    }
    fn grid_b(&self) -> (usize, usize, usize) {
        (self.out_tiles, self.row_tiles, 1)
    }
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct GemmHArgs {
    nseg: u32,
    t: u32,
    pad: [u32; 2],
    seg: [HSeg; 10],
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct MoeGemmHArgs {
    w_lo: u32,
    w_hi: u32,
    expert_bytes: u32,
    row_bytes: u32,
    wtype: u32,
    nrows: u32,
    k: u32,
    xh_off: u32,
    tiles_off: u32,
    ntiles_off: u32,
    out_off: u32,
    ldo: u32,
    situ: u32,
    aw_off: u32,
    beta: f32,
    lbeta: f32,
    gs_lo: u32,
    gs_hi: u32,
    pad0: u32,
    pad1: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct CtrlBJob {
    u_off: u32,
    m_off: u32,
    g_off: u32,
    f_off: u32,
    out_off: u32,
    norm_w: u32,
    h_off: i32,
    nof32: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct CtrlGfJob {
    gain_w: u32,
    forget_w: u32,
    gh_off: u32,
    u_off: u32,
    m_off: u32,
    raw_off: u32,
    pad: [u32; 2],
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct CtrlGfArgs {
    t: u32,
    njobs: u32,
    pad: [u32; 2],
    job: [CtrlGfJob; 4],
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct CtrlBArgs {
    n: u32,
    pad: [u32; 3],
    job: [CtrlBJob; 4],
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct GemmArgs {
    nseg: u32,
    t: u32,
    pad: [u32; 2],
    seg: [GSeg; 10],
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct MoeGemmArgs {
    w_lo: u32,
    w_hi: u32,
    expert_bytes: u32,
    row_bytes: u32,
    wtype: u32,
    nrows: u32,
    k: u32,
    x_off: u32,
    gather: u32,
    perm_off: u32,
    tiles_off: u32,
    ntiles_off: u32,
    out_off: u32,
    ldo: u32,
    situ: u32,
    pad: u32,
    beta: f32,
    lbeta: f32,
    gs_lo: u32,
    gs_hi: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct TopkBArgs {
    logits_off: u32,
    bias_off: u32,
    sel_off: u32,
    t: u32,
    wscale: f32,
    pad: [u32; 3],
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct RouteArgs {
    sel_off: u32,
    t: u32,
    perm_off: u32,
    inv_off: u32,
    tiles_off: u32,
    ntiles_off: u32,
    tile: u32,
    pad: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Route3Args {
    sel_off: u32,
    t: u32,
    perm_off: u32,
    inv_off: u32,
    aw_off: u32,
    ind_off: u32,
    gu_y: u32,
    dn_y: u32,
    tiles_off: [u32; NTC],
    pad: [u32; 2],
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct TopkRoute3Args {
    logits_off: u32,
    bias_off: u32,
    sel_off: u32,
    t: u32,
    wscale: f32,
    perm_off: u32,
    inv_off: u32,
    aw_off: u32,
    ind_off: u32,
    gu_y: u32,
    dn_y: u32,
    tiles_off: [u32; NTC],
    pad: [u32; 3],
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct TopkRouteDecArgs {
    logits_off: u32,
    bias_off: u32,
    sel_off: u32,
    t: u32,
    wscale: f32,
    perm_off: u32,
    inv_off: u32,
    aw_off: u32,
    ind_off: u32,
    gu_y: u32,
    dn_y: u32,
    no_grp: u32,
    tiles_off: [u32; NTC_DEC],
    /// class 1's column threadgroups: `gu_y` / `dn_y` over the register-fed kernel's blocks per threadgroup
    gu_y1: u32,
    dn_y1: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct MoeCombArgs {
    yd_off: u32,
    inv_off: u32,
    sel_off: u32,
    out_off: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct ConvBArgs {
    y_off: u32,
    ldy: u32,
    res_off: u32,
    out_off: u32,
    cs_off: u32,
    convw_off: u32,
    has_res: u32,
    pad: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct StateArgs {
    x_off: u32,
    ldx: u32,
    cs_off: u32,
    nch: u32,
    t: u32,
    pad: [u32; 3],
}
#[repr(C)]
#[derive(Clone, Copy)]
struct StateKeepArgs {
    x_off: u32,
    ldx: u32,
    cs_off: u32,
    nch: u32,
    t: u32,
    snap_off: u32,
    stride: u32,
    /// First prefix length kept (`0` or `1`: every prefix, a verify span; `t`: only the span's own `t`).
    m_lo: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct KvPrepArgs {
    t: u32,
    p0: u32,
    ring: u32,
    cap: u32,
    k_base: u32,
    v_base: u32,
    cs_off: u32,
    q_off: u32,
    k_off: u32,
    v_off: u32,
    r_off: u32,
    kdyn_off: i32,
    vdyn_off: i32,
    qp_off: u32,
    rp_off: u32,
    qhalf: u32,
    kconv_w: u32,
    vconv_w: u32,
    qclip_w: u32,
    relclip_w: u32,
    log_alpha: f32,
    log_floor: f32,
    is_full: u32,
    kpos0: i32,
    sink_off: u32,
    slot_idx: u32,
    pad0: u32,
    pad1: u32,
}
#[cfg_attr(not(test), allow(dead_code))]
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct AttnBArgs {
    t: u32,
    p0: u32,
    ring: u32,
    cap: u32,
    k_base: u32,
    v_base: u32,
    window: u32,
    qp_off: u32,
    rp_off: u32,
    sink_off: u32,
    gate_off: u32,
    out_off: u32,
    relbias_w: u32,
    ghalf: u32,
    kpos0: i32,
    pad: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct KvCopyArgs {
    n: u32,
    pos0: u32,
    ring_k: u32,
    ring_v: u32,
    cap: u32,
    sk_off: u32,
    sv_off: u32,
    scap: u32,
    kpos0: i32,
    to_ring: u32,
    pad: [u32; 2],
}

/// batch (prefill) arena: per-token activation arrays [T][dim], f32 offsets into the same arena buffer
#[derive(Clone, Copy, Default, Debug)]
pub struct BArena {
    /// logits in `b.lg`: one vocabulary row per span for a prefill (`lg_rows` of them, at most `MAX_SPANS`).
    /// A verify span uses `1 + k` of those rows, one per position. This is not one row per token.
    lg: u32,
    lg_rows: u32,
    /// `Engine::encode_topk_spans` scratch: per logits row, `topk_row_words` u32s (chunk partials, then the result).
    tk: u32,
    vec0: u32,
    q: u32,
    gate: u32,
    k: u32,
    v: u32,
    rel: u32,
    sink: u32,
    kdyn: u32,
    vdyn: u32,
    qp: u32,
    rp: u32,
    attn_g: u32,
    inp: [u32; 3],
    msg: [u32; 4],
    cin: [u32; 3],
    fin: u32,
    finc: u32,
    ctrlg: [u32; 4],
    cat_u: [u32; 4],
    cat_m: [u32; 4],
    gain_o: [u32; 4],
    forget_o: [u32; 4],
    xh: [u32; 3],
    agh: u32,
    xgh: u32,
    acth: u32,
    cath: [u32; 4],
    gh: [u32; 4],
    tl: [u32; NTC],
    ind: u32,
    aw: u32,
    fh: u32,
    /// packed models only (zero otherwise): rotated inputs, half rows of up to `NH * HD`, `E` and `E`; low-rank inner rows
    pk_x: [u32; 3],
    pk_g: u32,
    sk: u32,
    sv: u32,
    wo_y: u32,
    ffn_y: u32,
    rlog: u32,
    sel: u32,
    perm: u32,
    inv: u32,
    tiles: u32,
    ntiles: u32,
    act: u32,
    yd: u32,
    /// prefill split partials (`k_attn_fixed_b*` / `k_attn_fixed_combine`): `NH * part_slots * (HD + 2)` floats, the
    /// last region, so decode partials (`ar.part`) and the `k_zero` range never meet it (`specs/SplitArena.tla` `PBase`)
    part: u32,
    part_slots: u32,
    end: u32,
    /// tokens this layout was sized for (0: no batch arena allocated)
    cap: usize,
}
impl BArena {
    /// offsets for a batch of up to `t` tokens. `lean`: the fp16 path, which never touches the f32 intermediates of the
    /// fallback kernels and keeps q / gate / the per-assignment outputs as half.
    fn new(start: u32, t: usize, lean: bool, kvb: usize, vocab_pad: usize, max_ctx: usize) -> BArena {
        let kv_row_bytes = if kvb == crate::blocks::KVB_KV4 as usize {
            crate::blocks::KV4_ROW_BYTES as usize
        } else {
            HD * kvb
        };
        let mut o = start;
        let mut take_aligned = |n: usize, align: u32| {
            o = o.div_ceil(align) * align;
            let r = o;
            o += (n.div_ceil(64) * 64) as u32;
            r
        };
        let fb = |n: usize| if lean { 0 } else { n }; // only the fallback paths use it
        let hf = |n: usize| if lean { n / 2 } else { n }; // half in the fp16 path
        let mut b = BArena { cap: t, ..Default::default() };
        b.vec0 = take_aligned((B_NVEC + hidden_reference_slots()) * t * E, 64);
        b.q = take_aligned(hf(t * NH * HD), 64);
        b.gate = take_aligned(hf(t * NH * HD), 64);
        b.k = take_aligned(t * NKV * HD, 64);
        b.v = take_aligned(t * NKV * HD, 64);
        b.rel = take_aligned(t * NH * NREL, 64);
        b.sink = take_aligned(t * NH, 64);
        b.kdyn = take_aligned(t * 32, 64);
        b.vdyn = take_aligned(t * 32, 64);
        b.qp = take_aligned(hf(t * NH * HD), 64);
        b.rp = take_aligned(t * NH * NREL, 64);
        b.attn_g = take_aligned(fb(t * NH * HD), 64);
        for i in 0..3 {
            b.inp[i] = take_aligned(t * E, 64);
        }
        for i in 0..4 {
            b.msg[i] = take_aligned(t * E, 64);
        }
        for i in 0..3 {
            b.cin[i] = take_aligned(fb(t * E), 64);
        }
        b.fin = take_aligned(t * E, 64);
        b.finc = take_aligned(fb(t * E), 64);
        for i in 0..4 {
            b.cat_u[i] = take_aligned(fb(t * E), 64);
            b.cat_m[i] = take_aligned(fb(t * E), 64);
            b.gain_o[i] = take_aligned(t * E, 64);
            b.forget_o[i] = take_aligned(fb(t * E), 64);
        }
        for i in 0..3 {
            b.xh[i] = take_aligned(t * E / 2, 64);
        }
        b.agh = take_aligned(t * NH * HD / 2, 64);
        b.xgh = take_aligned(t * TOPK * E / 2, 64);
        b.acth = take_aligned(t * TOPK * FF / 2, 64);
        for i in 0..4 {
            b.cath[i] = take_aligned(t * 2 * E / 2, 64);
            b.gh[i] = take_aligned(t * 64 / 2, 64);
        }
        for i in 0..4 {
            b.ctrlg[i] = take_aligned(t * 64, 64);
        }
        b.wo_y = take_aligned(t * E, 64);
        b.ffn_y = take_aligned(t * E, 64);
        b.rlog = take_aligned(t * NEXP, 64);
        b.sel = take_aligned(t * 16, 64);
        b.tl = [take_aligned((t * TOPK / 128 + NEXP + 1) * 4, 64), take_aligned((NEXP + 1) * 4, 64)];
        b.ind = take_aligned(64, 64);
        b.aw = take_aligned(t * TOPK, 64);
        b.fh = take_aligned(t * E / 2, 64);
        // sliding-window K/V scratch of the batch: [guard | window history | batch keys | guard] per group
        if kv_row_bytes == crate::blocks::KV4_ROW_BYTES as usize {
            b.sk = take_aligned((NKV * (EXT + t + 2 * KGUARD) * kv_row_bytes).div_ceil(4), 2112);
            b.sv = take_aligned((NKV * (EXT + t + 2 * KGUARD) * kv_row_bytes).div_ceil(4), 2112);
        } else {
            b.sk = take_aligned(NKV * (EXT + t + 2 * KGUARD) * kv_row_bytes / 4, 64);
            b.sv = take_aligned(NKV * (EXT + t + 2 * KGUARD) * kv_row_bytes / 4, 64);
        }
        // Not `t` rows. At chunk 4096 that would be 32× this buffer (128 rows today). A verify span reuses them.
        b.lg_rows = t.min(MAX_SPANS) as u32;
        b.lg = take_aligned(b.lg_rows as usize * vocab_pad, 64);
        b.tk = take_aligned(b.lg_rows as usize * topk_row_words(vocab_pad), 64);
        b.perm = take_aligned(t * TOPK, 64);
        b.inv = take_aligned(t * TOPK, 64);
        b.tiles = take_aligned(fb((t * TOPK / 32 + NEXP + 1) * 4), 64);
        b.ntiles = take_aligned(64, 64);
        b.act = take_aligned(fb(t * TOPK * FF), 64);
        b.yd = take_aligned(hf(t * TOPK * E), 64);
        b.part_slots = prefill_split_slots(max_ctx, t) as u32;
        b.part = take_aligned(NH * b.part_slots as usize * (HD + 2), 64);
        b.end = o;
        b
    }
    /// Adds the scratch of packed projections behind the regions every model has.
    fn with_packed_scratch(mut self) -> BArena {
        let mut take = |n: usize| { let r = self.end; self.end += (n.div_ceil(64) * 64) as u32; r };
        self.pk_x = [take(self.cap * NH * HD / 2), take(self.cap * E / 2), take(self.cap * E / 2)];
        self.pk_g = take(self.cap * crate::n2_attn::down_floats(3072));
        self
    }
    fn vec(&self, i: usize) -> u32 {
        self.vec0 + (i * self.cap * E) as u32
    }
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct ArgmaxArgs {
    logits_off: u32,
    n: u32,
    part_off: u32,
    nparts: u32,
    out_index: u32,
    checked: u32,
    /// [`Engine::set_never_token`]'s token, never the argmax (`u32::MAX` = none)
    never_tok: u32,
    pad: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct SampArgs {
    logits_off: u32,
    n: u32,
    seed_lo: u32,
    seed_hi: u32,
    pos: u32,
    ban_tok: u32,
    /// [`Engine::set_never_token`]'s token, masked like `ban_tok` (`u32::MAX` = none)
    never_tok: u32,
    temp: f32,
    softcap: f32,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct TopkCandArgs {
    logits_off: u32,
    n: u32,
    nchunks: u32,
    part_off: u32,
    out_off: u32,
    candidates: u32,
    pad: [u32; 2],
}
/// A chunked decode step succeeds only if every chunk completed: a later chunk, and the caller's buffer, still run
/// after an earlier one faults, so the last buffer's status alone would hide it (ChunkedCommit.tla, Bug = "lastonly").
fn chunk_statuses(
    chunks: impl ExactSizeIterator<Item = (objc2_metal::MTLCommandBufferStatus, Option<String>)>,
) -> Result<(), String> {
    let n = chunks.len();
    for (i, (status, err)) in chunks.enumerate() {
        if status != objc2_metal::MTLCommandBufferStatus::Completed {
            return Err(format!("decode chunk {} of {n} did not complete ({status:?}): {}", i + 1, err.unwrap_or_default()));
        }
    }
    Ok(())
}
/// `k_topk_cand1` logits per threadgroup and `TK_ROW`, the u32 stride of one sorted candidate list.
const TOPK_CHUNK: usize = 2048;
const TOPK_ROW: usize = 132;
/// u32 words of `b.tk` scratch per logits row: one partial list per chunk, then the merged list.
fn topk_row_words(vocab_pad: usize) -> usize {
    (vocab_pad.div_ceil(TOPK_CHUNK) + 1) * TOPK_ROW
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct LoopCdArgs {
    logits_off: u32,
    n: u32,
    stride: u32,
    raw_top2: u32,
    softcap: f32,
    pad1: u32,
    pad2: u32,
    pad3: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct DSparkSpanDesc {
    target_off: u32,
    draft_lg_off: u32,
    draft_tok_off: u32,
    out_off: u32,
    k: u32,
    seed_lo: u32,
    seed_hi: u32,
    base_pos: u32,
    ban_tok: u32,
    temp: f32,
    /// [`Engine::set_never_token`]'s token, masked like `ban_tok` (`u32::MAX` = none)
    never_tok: u32,
    /// `1`: the drafts are deterministic (prompt lookup), `q = one_hot(d)`; the draft logits are not read.
    onehot: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct DSparkRejectArgs {
    n_vocab: u32,
    target_stride: u32,
    draft_stride: u32,
    temp: f32,
    target_softcap: f32,
    draft_softcap: f32,
    pad0: u32,
    pad1: u32,
}

/// Per-span input to [`Engine::verify_speculative_gpu`]: verifies `draft_toks` (length `k`) starting
/// from the anchor token placed at `p0` (with `draft_toks` placed at `p0 + 1 .. p0 + 1 + k`).
#[allow(dead_code)]
pub struct SpeculativeVerifySpan<'a> {
    pub lane: &'a Lane,
    pub p0: usize,
    pub draft_toks: &'a [u32],
    /// Contiguous `[k][draft_stride]` f32 draft logits when `temp > 0.0` (may be empty when `temp <= 0.0` or `k == 0`).
    pub draft_logits: &'a [f32],
    pub draft_stride: usize,
    pub seed: u64,
    pub ban_tok: Option<u32>,
}

/// Output of GPU speculative rejection sampling for one span: `n_accepted` (`0..=k`) accepted draft
/// tokens, and `emitted` of length `n_accepted + 1` (`draft_toks[..n_accepted]` + resampled/bonus token).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpeculativeVerifyOut {
    pub n_accepted: usize,
    pub emitted: Vec<u32>,
}

/// Per-span GPU rejection-sampling parameters for mixed-temperature verify batches in `serve`.
#[derive(Clone, Copy, Debug)]
pub struct DSparkRejectSpanParams {
    pub seed: u64,
    pub base_pos: u32,
    pub ban_tok: Option<u32>,
    /// Per-span temperature (`< 1e-5` = greedy raw argmax, `>= 1e-5` = stochastic rejection sampling).
    pub temp: f32,
    /// Deterministic drafts (`INK_PROMPT_LOOKUP`): `q = one_hot(d)`, so `d` is accepted with probability
    /// `p(d)` and a rejection draws from `p` with `d` zeroed. Such a span needs no draft logits.
    pub onehot: bool,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct BenchArgs {
    w_lo: u32,
    w_hi: u32,
    row_bytes: u32,
    nrows: u32,
    k: u32,
    x_off: u32,
    out_off: u32,
    pad: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct TouchArgs {
    lo: u32,
    hi: u32,
    n16: u32,
    pad: u32,
}

// ----------------------------------------------------------------------------- activation arena (f32 offsets)
#[derive(Clone, Copy, Debug)]
pub struct Arena {
    pub q: u32,
    pub gate: u32,
    pub k: u32,
    pub v: u32,
    pub rel: u32,
    pub sink: u32,
    pub kdyn: u32,
    pub vdyn: u32,
    pub attn_g: u32,
    pub inp: [u32; 3],
    pub msg: [u32; 4],
    pub cin: [u32; 3],
    pub ctrlg: [u32; 4],
    pub ssp: [u32; 4],
    pub cat: [u32; 4],
    pub fin: u32,
    pub finc: u32,
    pub fout: u32,
    pub rlog: u32,
    pub sel: u32,
    pub sel_log: u32,
    pub act: u32,
    pub part: u32,
    pub logits: u32,
    pub amax: u32,
    pub total: u32,
}
const N_VEC: usize = 16;
/// hidden-state vectors of the batch arena: at most 4 block states + the current one + 3 pinned + the one being written
const B_NVEC: usize = 10;

// Process-wide for an isolated experimental server. Its prefill and decode must use
// the same transformation so restoring a prompt produces the same coda cache.
#[derive(Debug, Default, Copy, Clone)]
pub struct LoopCdExperiment {
    pub hidden: f32,
    pub raw_top2: bool,
    pub greedy_shortlist: bool,
}

static LOOPCD_EXPERIMENT: std::sync::OnceLock<LoopCdExperiment> = std::sync::OnceLock::new();

// Count encoded GPU operations. Polling a configuration flag alone cannot distinguish
// an active experiment from a workload that never used it.
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
pub static LOOPCD_GREEDY_ELIGIBLE_ROWS: AtomicU64 = AtomicU64::new(0);
pub static LOOPCD_GREEDY_SHORTLIST_ROWS: AtomicU64 = AtomicU64::new(0);
pub static LOOPCD_GREEDY_SHORTLIST_FALLBACK_ROWS: AtomicU64 = AtomicU64::new(0);
pub static LOOPCD_HIDDEN_BLENDS: AtomicU64 = AtomicU64::new(0);
pub static LOOPCD_LOGITS_BLENDS: AtomicU64 = AtomicU64::new(0);
pub static LOOPCD_RAW_TOP2_BLENDS: AtomicU64 = AtomicU64::new(0);

pub fn loopcd_experiment() -> LoopCdExperiment {
    LOOPCD_EXPERIMENT.get().copied().unwrap_or_default()
}

pub fn configure_loopcd(experiment: LoopCdExperiment) {
    LOOPCD_EXPERIMENT.set(experiment).expect("LoopCD experiment already initialized");
    if experiment.hidden > 0.0 || experiment.raw_top2 {
        eprintln!("[inky] LoopCD hidden strength {}, raw top-two {}", experiment.hidden, experiment.raw_top2);
    }
}

fn hidden_strength() -> f32 {
    LOOPCD_EXPERIMENT.get().map_or(0.0, |cfg| cfg.hidden)
}

fn raw_top2() -> u32 {
    u32::from(LOOPCD_EXPERIMENT.get().is_some_and(|cfg| cfg.raw_top2))
}

fn hidden_reference_slots() -> usize {
    if hidden_strength() > 0.0 { 2 } else { 0 }
}


impl Arena {
    fn new(max_split: usize, vocab_pad: usize) -> Arena {
        let mut o = ((N_VEC + hidden_reference_slots()) * E) as u32;
        let mut take = |n: usize| {
            let r = o;
            o += (n.div_ceil(64) * 64) as u32;
            r
        };
        let q = take(NH * HD);
        let gate = take(NH * HD);
        let k = take(NKV * HD);
        let v = take(NKV * HD);
        let rel = take(NH * NREL);
        let sink = take(NH);
        let kdyn = take(32);
        let vdyn = take(32);
        let attn_g = take(NH * HD);
        let inp = [take(E), take(E), take(E)];
        let msg = [take(E), take(E), take(E), take(E)];
        let cin = [take(E), take(E), take(E)];
        let ctrlg = [take(64), take(64), take(64), take(64)];
        let ssp = [take(128), take(128), take(128), take(128)];
        let cat = [take(2 * E), take(2 * E), take(2 * E), take(2 * E)];
        let fin = take(E);
        let finc = take(E);
        let fout = take(E);
        let rlog = take(NEXP);
        let sel = take(2 * TOPK);
        let sel_log = take(64 * 16);
        let act = take(TOPK * FF);
        let part = take(NH * max_split * (HD + 2));
        let logits = take(vocab_pad);
        let amax = take(2 * 256);
        Arena {
            q,
            gate,
            k,
            v,
            rel,
            sink,
            kdyn,
            vdyn,
            attn_g,
            inp,
            msg,
            cin,
            ctrlg,
            ssp,
            cat,
            fin,
            finc,
            fout,
            rlog,
            sel,
            sel_log,
            act,
            part,
            logits,
            amax,
            total: o,
        }
    }
    pub fn vec(i: usize) -> u32 {
        (i * E) as u32
    }
    /// the same layout starting `b` floats further into the activation buffer (a lane's own copy in a decode batch)
    fn shift(&self, b: u32) -> Arena {
        let mut a = *self;
        for f in [
            &mut a.q,
            &mut a.gate,
            &mut a.k,
            &mut a.v,
            &mut a.rel,
            &mut a.sink,
            &mut a.kdyn,
            &mut a.vdyn,
            &mut a.attn_g,
            &mut a.fin,
            &mut a.finc,
            &mut a.fout,
            &mut a.rlog,
            &mut a.sel,
            &mut a.sel_log,
            &mut a.act,
            &mut a.part,
            &mut a.logits,
            &mut a.amax,
        ] {
            *f += b;
        }
        for f in a
            .inp
            .iter_mut()
            .chain(a.msg.iter_mut())
            .chain(a.cin.iter_mut())
            .chain(a.ctrlg.iter_mut())
            .chain(a.ssp.iter_mut())
            .chain(a.cat.iter_mut())
        {
            *f += b;
        }
        a
    }
}

// round-robin vector allocator that never hands out a live vector
#[derive(Clone)]
struct VecAlloc {
    next: usize,
    n: usize,
}
impl VecAlloc {
    fn alloc(&mut self, live: &[usize]) -> usize {
        for _ in 0..self.n {
            let c = self.next;
            self.next = (self.next + 1) % self.n;
            if c != 0 && !live.contains(&c) {
                return c;
            }
        }
        panic!("vector pool exhausted");
    }
}

#[cfg(test)]
pub(crate) type TestLogitTarget = fn(usize) -> u32;

pub(crate) struct PinnedNonterminalStep {
    early_cbs: Vec<CmdBuf>,
    cb: CmdBuf,
    _lanes: Vec<Lane>,
}

#[cfg(test)]
impl PinnedNonterminalStep {
    pub(crate) fn cb(&self) -> &CmdBuf {
        &self.cb
    }

    pub(crate) fn lanes(&self) -> &[Lane] {
        &self._lanes
    }
}

#[inline]
fn wait_committed_cmdbuf_terminal(cb: &CmdBuf) {
    if matches!(
        cb.status(),
        objc2_metal::MTLCommandBufferStatus::Committed
            | objc2_metal::MTLCommandBufferStatus::Scheduled
            | objc2_metal::MTLCommandBufferStatus::Completed
            | objc2_metal::MTLCommandBufferStatus::Error
    ) {
        cb.waitUntilCompleted();
    }
}

#[cfg(test)]
pub(crate) type TestSharedEvent =
    objc2::rc::Retained<objc2::runtime::ProtocolObject<dyn objc2_metal::MTLSharedEvent>>;

#[cfg(test)]
struct TestHeldCmdBufState {
    armed_verify_event: Option<TestSharedEvent>,
    gated_cb: Option<(CmdBuf, TestSharedEvent)>,
    rescued_nonterminal_status: Option<objc2_metal::MTLCommandBufferStatus>,
}

#[cfg(test)]
pub(crate) struct TestTeardownWitness {
    events: std::sync::Mutex<Vec<&'static str>>,
    cvar: std::sync::Condvar,
    dropped_lanes: std::sync::atomic::AtomicUsize,
    engine_fields_dropped: std::sync::atomic::AtomicBool,
    nonterminal_drops: std::sync::Mutex<Vec<String>>,
}

#[cfg(test)]
impl TestTeardownWitness {
    pub(crate) fn new() -> std::sync::Arc<Self> {
        std::sync::Arc::new(Self {
            events: std::sync::Mutex::new(Vec::new()),
            cvar: std::sync::Condvar::new(),
            dropped_lanes: std::sync::atomic::AtomicUsize::new(0),
            engine_fields_dropped: std::sync::atomic::AtomicBool::new(false),
            nonterminal_drops: std::sync::Mutex::new(Vec::new()),
        })
    }

    pub(crate) fn record(&self, event: &'static str) {
        self.events.lock().unwrap_or_else(|e| e.into_inner()).push(event);
        self.cvar.notify_all();
    }

    fn record_nonterminal_drop(&self, detail: String) {
        self.nonterminal_drops.lock().unwrap_or_else(|e| e.into_inner()).push(detail);
    }

    pub(crate) fn nonterminal_drops(&self) -> Vec<String> {
        self.nonterminal_drops.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    pub(crate) fn violated_nonterminal_drop(&self) -> bool {
        !self.nonterminal_drops.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
    }

    pub(crate) fn wait_for_event(&self, event: &'static str, timeout: std::time::Duration) {
        let guard = self.events.lock().unwrap_or_else(|e| e.into_inner());
        let (_guard, wait_res) = self
            .cvar
            .wait_timeout_while(guard, timeout, |evs| !evs.contains(&event))
            .unwrap_or_else(|e| e.into_inner());
        assert!(!wait_res.timed_out(), "timed out waiting for teardown witness event {event:?}");
    }

    pub(crate) fn events(&self) -> Vec<&'static str> {
        self.events.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    pub(crate) fn dropped_lanes(&self) -> usize {
        self.dropped_lanes.load(std::sync::atomic::Ordering::Acquire)
    }

    pub(crate) fn engine_fields_dropped(&self) -> bool {
        self.engine_fields_dropped.load(std::sync::atomic::Ordering::Acquire)
    }
}

#[cfg(test)]
fn check_and_record_teardown_drop(
    event: &'static str,
    witness: &TestTeardownWitness,
    held: &RefCell<TestHeldCmdBufState>,
) {
    use objc2_metal::{MTLCommandBuffer, MTLCommandBufferStatus, MTLSharedEvent};
    let mut state = held.borrow_mut();
    if let Some(prev_st) = state.rescued_nonterminal_status {
        witness.record_nonterminal_drop(format!(
            "{event}: pinned MTLCommandBuffer was nonterminal ({prev_st:?}) during owner teardown"
        ));
    } else if let Some((cb, ev)) = state.gated_cb.as_ref().map(|(cb, ev)| (cb.clone(), ev.clone())) {
        let st = cb.status();
        if st != MTLCommandBufferStatus::Completed {
            state.rescued_nonterminal_status = Some(st);
            witness.record_nonterminal_drop(format!(
                "{event}: pinned MTLCommandBuffer status was {st:?} (expected Completed)"
            ));
            // Signal and drain only AFTER recording the violation so a mutant deleting
            // `step.cb.waitUntilCompleted()` fails RED cleanly without faulting unretained buffers.
            ev.setSignaledValue(1);
            cb.waitUntilCompleted();
        }
    }
    witness.record(event);
}

#[cfg(test)]
pub(crate) struct TestLaneDropGuard {
    witness: std::sync::Arc<TestTeardownWitness>,
    held: Rc<RefCell<TestHeldCmdBufState>>,
}

#[cfg(test)]
impl Drop for TestLaneDropGuard {
    fn drop(&mut self) {
        self.witness.dropped_lanes.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        check_and_record_teardown_drop("lane_dropped", &self.witness, &self.held);
    }
}

#[cfg(test)]
struct TestEngineFieldsDropGuard {
    witness: std::sync::Arc<TestTeardownWitness>,
    held: Rc<RefCell<TestHeldCmdBufState>>,
}

#[cfg(test)]
impl Drop for TestEngineFieldsDropGuard {
    fn drop(&mut self) {
        self.witness.engine_fields_dropped.store(true, std::sync::atomic::Ordering::Release);
        check_and_record_teardown_drop("engine_fields_dropped", &self.witness, &self.held);
    }
}

pub struct Engine {
    /// Command buffers and lanes retained when the serve worker shuts down while a timed-out GPU
    /// command buffer is still nonterminal. Drained to terminal GPU completion inside
    /// `<Engine as Drop>::drop` strictly before any `Lane` or `Engine` GPU buffer/pool/slab/mmap
    /// field is released, and declared before `blocked_slab` so `BlockedSlot::drop` runs cleanly.
    pinned_nonterminal_steps: RefCell<Vec<PinnedNonterminalStep>>,
    #[cfg(test)]
    test_drop_witness: RefCell<Option<TestEngineFieldsDropGuard>>,
    // Drop all Metal buffers (including the no-copy weights buffer `w`) before `gpu` and `g` (which unmaps the file).
    w: Buf,
    pub pb: Buf,
    ctr: Buf,
    /// activations: the small decode arena, followed by the batch (prefill) arena while a prefill needs one
    act: std::cell::RefCell<Buf>,
    /// per slot: (is sliding-window, index among the slots of its kind)
    slot_kind: Vec<(bool, usize)>,
    /// dev: capture of the full-attention layers' prepared queries and sinks during a prefill (per slot: n x 24 x 128 fp16, n x 24 f32)
    qcap: RefCell<Option<(Buf, usize)>>,
    pub layers: Vec<Layer>,
    loops: Vec<LoopW>,
    tok_embd: QW,
    tok_norm: u32,
    output: QW,
    output_norm: u32,
    output_res_query: u32,
    pub ar: Arena,
    /// where the decode path's arena starts in the activation buffer: 0, or a lane's copy during a decode batch
    abase: Cell<u32>,
    /// first float of the decode batch's lane arenas (see `ensure_dbatch`)
    dstart: Cell<u32>,
    pub kv8: bool,
    pub kv4: bool,
    pub exact: bool,
    kvb: usize,
    kv_row_bytes: usize,
    k_dc_rot_off: u32,
    ba: std::cell::Cell<BArena>,
    pub chunk: usize,
    pub use_mpp: bool,
    pub kv_window_pct: u64,
    pub decode_splits: usize,
    pub tensor: bool,
    pub hgemm: bool,
    /// Runtime LoRA adapters by id (`lora.rs`; `INK_LORA` loads id 1). A lane's `adapter` picks one for its rows of the
    /// batched path; id 0 (and an empty registry) dispatches nothing extra.
    pub(crate) lora: crate::lora::Registry,
    sep_comb: bool,
    sep_topk: bool,
    /// last-layer tail mode of the prefill (dev tools switch it off to profile full layers)
    pub tail: std::cell::Cell<bool>,
    /// one LM-head GEMM per span in a multi-span prefill step instead of one for all their logits rows
    /// (`INK_PER_SPAN_LOGITS`; [`fast_paths::batched_span_logits_gate`]); tests switch it to compare the two
    pub per_span_logits: std::cell::Cell<bool>,
    /// last-layer tail trim on a mixed step's prefill spans (`INK_MIXED_TAIL_TRIM`, on by default;
    /// [`fast_paths::mixed_tail_trim_gate`]); tests switch it to compare a mixed step with and without the trim
    pub mixed_tail: std::cell::Cell<bool>,
    /// Project the speculative verifier's contiguous positions in a single GEMM.
    pub(crate) packed_verify_head: Cell<bool>,
    pub(crate) packed_verify_batches: Cell<u64>,
    /// mixed steps whose last layer took a tail-trim plan (the M5 parity test checks the trim ran; `/metrics`
    /// `mixed_tail_plans_total`)
    pub mixed_tail_plans: std::cell::Cell<u64>,
    pub skip: std::cell::Cell<u32>,
    pub stop: std::cell::Cell<usize>,
    done: std::cell::Cell<usize>,
    pub last_out: std::cell::Cell<usize>,
    pub last_mid: std::cell::Cell<usize>,
    pub max_ctx: usize,
    pub n_vocab: usize,
    eps: f32,
    log_alpha: f32,
    log_floor: f32,
    situ_beta: f32,
    situ_lbeta: f32,
    wscale: f32,
    pub softcap: f32,
    /// Convolution images for the verify span in flight, one per position, plus the K/V bytes that span overwrote.
    /// Not `cs_at_prompt`: a rejected tail must not become the next turn's resume point.
    verify_keep: RefCell<Option<VerifyKeep>>,
    /// Set only while `encode_verify`'s layers run, so a later prefill does not write into the images.
    verify_record: Cell<bool>,
    /// Convolution images for prefill spans that run through a start-point checkpoint (`keep_span_states`).
    span_keep: RefCell<Option<SpanKeep>>,
    /// Set only while the layers of the step `keep_span_states` armed are encoded.
    span_keep_record: Cell<bool>,
    /// Layer 3 pools, one per kind. One contiguous GPU slab per kind, sized by `kvb`,
    /// splitting into at most four slabs at `maxBufferLength`. Attention does not read them yet. The table lives on the lane.
    /// `RefCell` because a step mutates the pool through `&Engine`.
    block_pool: std::cell::RefCell<crate::blocks::BlockPools>,
    /// Shared GPU slab for all Layer 3 blocked lanes' `cs` and 64-bit GPU block tables (`full` + `win`),
    /// with free-list slot recycling on `Drop` of `Lane`.
    blocked_slab: Rc<RefCell<BlockedSlab>>,
    /// Maximum adaptive LoopCD contrast weight (`0.0` = disabled, `0.0..=4.0`).
    loopcd_omega: Cell<f32>,
    /// A token the GPU samplers (`k_gumbel`, `k_dspark_reject`) never draw (`<|endoftext|>`; `u32::MAX` = none).
    never_tok: Cell<u32>,
    /// Command buffers `encode_decode_chunked` committed for the step in flight, in queue order; drained by
    /// `finish_decode_chunks` (specs/ChunkedCommit.tla).
    early_cbs: RefCell<Vec<CmdBuf>>,
    /// One bit for each output row whose logits have already been softcapped by LoopCD.
    guided_logit_rows: Cell<u128>,
    /// Up-front GPU buffer for weak-pass logits `z_1` (`n_lanes * vocab_pad * 4` bytes), reserved before pool budgeting.
    lg_weak: RefCell<Option<Buf>>,
    /// Force `count = 1` groups in Layer 3 `k_attn_grp_dec` (`INK_NO_GRP_DEC=1` for A/B parity testing).
    no_grp_dec: Cell<bool>,
    /// Disable right-sized single-read grouped MoE/GEMM decode kernels (`INK_NO_GRP_MOE=1` for A/B parity & timing).
    no_grp_moe: Cell<bool>,
    /// Keep the Metal 3 GEMMs of steps of at most 8 tokens on `k_gemm` / `k_moe_gemm` instead of their bit-identical
    /// small-batch forms (`INK_NO_GEMM_DEC=1`, for A/B identity and timing).
    no_gemm_dec: Cell<bool>,
    pub(crate) q8_four_outputs: Cell<bool>,
    /// Opt-in far-key pruning budget on full-attention passes (`None` = exact unpruned default).
    full_attn_budget: Cell<Option<usize>>,
    /// Opt-in dynamic `WHT-2bit-sketch` Top-K `Full` block count (`None` = disabled).
    sparse_topk: Cell<Option<usize>>,
    /// Pinned prefix `Full` block count when `sparse_topk` is active (default `4` = `256` tokens).
    sparse_anchors: Cell<usize>,
    /// Minimum sequence length (`pos + 1 > sparse_min_ctx`) before `sparse_topk` activates (`0` = immediate above block budget).
    sparse_min_ctx: Cell<usize>,
    /// Test override forcing 4K-block `k_score_full_sketch_dec` even when `max_total_blks <= 1,024` (to prove 1K/4K bit-parity).
    force_sparse_4k_scorer: Cell<bool>,
    /// Test override forcing wide `k_score_full_sketch_dec_wide` even when `max_total_blks <= 4,096` (to prove 1K/4K/wide bit-parity).
    force_sparse_wide_scorer: Cell<bool>,
    /// Shared GPU scratch buffer for `SparseDecTask` descriptors, dirty-slot lists, and sorted selected-block indices.
    sparse_buf: RefCell<Option<Buf>>,
    /// `(n_tasks, pass_sel_stride, sel_u32_base)` from the most recent active sparse decode step.
    last_sparse_meta: Cell<(usize, usize, usize)>,
    /// `(sel_out_base, total_sel_blks)` per active sparse task from the most recent active sparse decode step.
    last_sparse_task_blks: RefCell<Vec<(usize, usize)>>,
    /// Layer 2 sparse decode steps encoded so far: step `n` keeps its `SparseDecTask` in slot `n % L2_SPARSE_TASK_SLOTS`.
    l2_sparse_task_seq: Cell<usize>,
    /// The command buffer and `sparse_buf` allocation bound by each Layer 2 task slot, until a later step takes the slot.
    l2_sparse_task_users: RefCell<[Option<(CmdBuf, Buf)>; L2_SPARSE_TASK_SLOTS]>,
    /// u32 offset in `sparse_buf` of the task of the Layer 2 step being encoded.
    l2_sparse_task_off: Cell<u32>,
    /// Staged `sketch_valid_len` updates encoded into in-flight GPU command buffers, committed only after GPU completion.
    pending_sketch_batches: RefCell<std::collections::VecDeque<PendingSketchBatch>>,
    /// Count of `k_build_full_sketch_l2` catch-up dispatches emitted by `catch_up_l2_sketch` (for pipelined CLI telemetry/tests).
    l2_catchup_dispatches: Cell<usize>,
    /// Sparse prefill (`INK_SPARSE_PREFILL=1`, off by default, past 65,536 tokens): settings, scratch and counters.
    sparse_prefill: sparse_prefill::SparsePrefillState,
    /// Sparse top-k rows of the verify step being encoded ([`plan_verify_sparse_rows`]); set only while its layers run.
    verify_sparse: RefCell<Option<VerifySparseStep>>,
    /// Task / selected-block buffers of encoded verify steps with the command buffer that reads each, reused once
    /// that command buffer is terminal (command buffers do not retain their buffers).
    verify_sparse_bufs: RefCell<Vec<(CmdBuf, Buf)>>,
    #[cfg(test)]
    pub(crate) test_logit_target: Cell<Option<TestLogitTarget>>,
    #[cfg(test)]
    pub(crate) test_pin_full_after_prefill: Cell<bool>,
    #[cfg(test)]
    pub(crate) test_pinned_full_slot: Cell<Option<crate::blocks::Slot>>,
    #[cfg(test)]
    pub(crate) test_verify_dispatches: Cell<usize>,
    #[cfg(test)]
    pub(crate) test_decode_dispatches: Cell<usize>,
    #[cfg(test)]
    pub(crate) test_mixed_dispatches: Cell<usize>,
    /// Layer passes whose grouped MoE decode took the register-fed class-1 kernels (`/metrics`
    /// `moe_decode_rg_passes_total`).
    moe_rg_passes: Cell<u64>,
    /// Plain decode steps committed in chunks (`INK_CB_CHUNK`; `/metrics` `chunked_decode_steps_total`).
    pub(crate) chunked_decode_steps: Cell<u64>,
    /// Mixer dispatches that ran several jobs as one `k_mix_wave` (`INK_DEC_FIXED_COST`; `/metrics`
    /// `mix_wave_dispatches_total`).
    pub(crate) mix_wave_dispatches: Cell<u64>,
    /// Prefill steps whose logits rows ran through one batched LM-head pass (`/metrics`
    /// `batched_span_logits_steps_total`).
    batched_logits_steps: Cell<u64>,
    // Last fields so Metal device/pipelines and the mmapped GGUF outlive every Metal buffer on Engine.
    pub gpu: Gpu,
    pub g: Gguf,
    /// Set for a packed weight file (`gguf::packed`).
    packed: Option<packed::PackedProjections>,
    /// A GGUF lending its experts and vocabulary to a packed model, and its file's buffer.
    #[cfg(test)]
    lender: Option<(Buf, Gguf)>,
}

impl Drop for Engine {
    fn drop(&mut self) {
        // Every `Engine` command buffer uses `commandBufferWithUnretainedReferences()`, so all
        // committed command buffers (`early_cbs`, `pending_sketch_batches`, and any
        // `pinned_nonterminal_steps` transferred across nonterminal worker shutdown) must reach a
        // terminal Metal status (`Completed | Error`) here before Rust drops any `Lane` buffer,
        // `BlockPools` slab, `BlockedSlab`, scratch arena, `Gpu`, or mmapped `Gguf`.
        for c in self.early_cbs.get_mut().iter() {
            c.waitUntilCompleted();
        }
        for b in self.pending_sketch_batches.get_mut().iter() {
            wait_committed_cmdbuf_terminal(&b.cb);
        }
        for (cb, _) in self.l2_sparse_task_users.get_mut().iter().flatten() {
            wait_committed_cmdbuf_terminal(cb);
        }
        for (cb, _) in self.verify_sparse_bufs.get_mut().iter() {
            wait_committed_cmdbuf_terminal(cb);
        }
        #[cfg(test)]
        let record_teardown = !self.pinned_nonterminal_steps.get_mut().is_empty();
        #[cfg(test)]
        if record_teardown {
            if let Some(guard) = self.test_drop_witness.get_mut() {
                guard.witness.record("engine_drop_waiting_terminal");
            }
        }
        for step in self.pinned_nonterminal_steps.get_mut().iter_mut() {
            for c in &step.early_cbs {
                c.waitUntilCompleted();
            }
            step.cb.waitUntilCompleted();
        }
        #[cfg(test)]
        if record_teardown {
            if let Some(guard) = self.test_drop_witness.get_mut() {
                guard.witness.record("terminal_drain_completed");
            }
        }
    }
}

#[derive(Default)]
pub(crate) struct L2SketchTracker {
    pub(crate) epoch: u64,
    /// Valid token count (`0..=64`) committed after `wait_step` / `DecodeStep::wait` succeeded.
    pub(crate) committed_valid: Vec<u8>,
    /// In-flight ordered-queue high-water mark (`>= committed_valid`) so pipelined 2-in-flight CLI decode
    /// knows the preceding command buffer on `gpu.queue` already built/updated the sketch; rolled back on error/discard.
    pub(crate) encoded_valid: Vec<u8>,
}

pub(crate) type L2SketchWeak = std::rc::Weak<RefCell<L2SketchTracker>>;
/// `(slot, generation, sketch_epoch, req_prev_valid, new_valid)`.
pub(crate) type PagedSketchUpd = (crate::blocks::Slot, u32, u64, u8, u8);
/// `(weak_tracker, epoch, blk, req_prev_valid, new_valid)`.
pub(crate) type L2SketchUpd = (L2SketchWeak, u64, usize, u8, u8);

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum SketchBatchState {
    InFlight,
    Completed,
    Failed,
}

/// Deferred `sketch_valid_len` updates associated with a single `MTLCommandBuffer` (`cb`).
/// Committed into `BlockPools::full` / `Lane::full_sketch_valid` only once `cb` finishes with `Completed`.
struct PendingSketchBatch {
    cb: CmdBuf,
    paged_updates: Vec<PagedSketchUpd>,
    l2_updates: Vec<L2SketchUpd>,
}

pub(crate) fn apply_completed_sketch_updates(
    full_pool: &mut crate::blocks::BlockPool,
    paged_updates: &[PagedSketchUpd],
    l2_updates: &[L2SketchUpd],
) {
    for &(slot, gen, sk_epoch, req_prev, new_valid) in paged_updates {
        if full_pool.record(slot).is_ok_and(|r| r.generation() == gen)
            && full_pool.slot_sketch_epoch(slot).ok() == Some(sk_epoch)
        {
            let prev = full_pool.slot_sketch_valid_len(slot).unwrap_or(0);
            if prev >= req_prev && new_valid > prev {
                let _ = full_pool.set_slot_sketch_valid_len(slot, new_valid);
            }
        }
    }
    for (weak_st, epoch, blk, req_prev, new_valid) in l2_updates {
        if let Some(rc) = weak_st.upgrade() {
            let mut st = rc.borrow_mut();
            if st.epoch == *epoch && *blk < st.committed_valid.len() {
                if st.committed_valid[*blk] >= *req_prev && *new_valid > st.committed_valid[*blk] {
                    st.committed_valid[*blk] = *new_valid;
                }
                if st.committed_valid[*blk] > st.encoded_valid[*blk] {
                    st.encoded_valid[*blk] = st.committed_valid[*blk];
                }
            }
        }
    }
}

pub(crate) fn fail_sketch_updates(
    full_pool: &mut crate::blocks::BlockPool,
    paged_updates: &[PagedSketchUpd],
    l2_updates: &[L2SketchUpd],
) {
    for &(slot, gen, sk_epoch, _, _) in paged_updates {
        if full_pool.record(slot).is_ok_and(|r| r.generation() == gen)
            && full_pool.slot_sketch_epoch(slot).ok() == Some(sk_epoch)
        {
            full_pool.mark_slot_sketch_dirty(slot);
        }
    }
    for (weak_st, epoch, _, _, _) in l2_updates {
        if let Some(rc) = weak_st.upgrade() {
            let mut st = rc.borrow_mut();
            if st.epoch == *epoch {
                st.epoch = st.epoch.wrapping_add(1);
                let L2SketchTracker { committed_valid, encoded_valid, .. } = &mut *st;
                encoded_valid.clone_from(committed_valid);
            }
        }
    }
}

/// Process queued sketch batches in strict submission order:
/// - Never advances past an unresolved `InFlight` prefix batch.
/// - `Completed` commits only when `committed_valid >= req_prev_valid` (contiguous advancement).
/// - `Failed` immediately bumps `epoch` and resets `encoded_valid = committed_valid` BEFORE inspecting
///   subsequent batches, invalidating every dependent in-flight batch queued behind the failure.
pub(crate) fn drain_ordered_sketch_queue<B>(
    full_pool: &mut crate::blocks::BlockPool,
    queue: &mut std::collections::VecDeque<B>,
    mut inspect: impl FnMut(&B) -> (SketchBatchState, &[PagedSketchUpd], &[L2SketchUpd]),
) {
    while let Some(front) = queue.front() {
        let (state, _, _) = inspect(front);
        if state == SketchBatchState::InFlight {
            break;
        }
        let batch = queue.pop_front().unwrap();
        let (st, paged, l2) = inspect(&batch);
        match st {
            SketchBatchState::Completed => apply_completed_sketch_updates(full_pool, paged, l2),
            SketchBatchState::Failed => fail_sketch_updates(full_pool, paged, l2),
            SketchBatchState::InFlight => unreachable!(),
        }
    }
}

const _: () = assert!(crate::blocks::CLEARED_GPU_TABLE_ENTRY == u64::MAX);

/// Shared GPU slab backing all Layer 3 blocked lanes' convolution states (`cs_buf`) and 64-bit
/// block tables (`bt_buf`, storing `[full | win]` per slot, each 256-byte aligned).
struct BlockedSlab {
    cs_buf: Option<Buf>,
    bt_buf: Option<Buf>,
    cap: usize,
    used: usize,
    bt_stride_u64: usize,
    free_slots: Vec<usize>,
}

impl BlockedSlab {
    fn new(default_blocks: usize) -> BlockedSlab {
        let bt_stride_u64 = default_blocks.max(1).div_ceil(BT_STRIDE_ALIGN_U64) * BT_STRIDE_ALIGN_U64;
        BlockedSlab { cs_buf: None, bt_buf: None, cap: 0, used: 0, bt_stride_u64, free_slots: Vec::new() }
    }

    fn next_cap(need: usize) -> usize {
        if need <= 1 {
            1
        } else if need <= 8 {
            need.next_power_of_two()
        } else {
            need.div_ceil(8) * 8
        }
    }

    #[inline]
    fn cs_f32_base(&self, slot_idx: usize) -> u32 {
        u32::try_from(slot_idx * CS_STRIDE_F32).expect("blocked cs offset fits u32")
    }

    #[inline]
    fn bt_u64_base(&self, slot_idx: usize, swa: bool) -> usize {
        (slot_idx * 2 + usize::from(swa)) * self.bt_stride_u64
    }

    fn alloc_slot(&mut self, gpu: &Gpu, need_blocks: usize) -> usize {
        let slot_idx = if let Some(idx) = self.free_slots.pop() {
            idx
        } else {
            let idx = self.used;
            self.used += 1;
            idx
        };
        let need_stride = need_blocks.max(1).div_ceil(BT_STRIDE_ALIGN_U64) * BT_STRIDE_ALIGN_U64;
        let new_cap = if self.used > self.cap { Self::next_cap(self.used) } else { self.cap };
        let stride_grew = need_stride > self.bt_stride_u64;
        if new_cap > self.cap {
            let nb = gpu.buffer(new_cap * CS_STRIDE_BYTES);
            unsafe {
                let dst = nb.contents().as_ptr() as *mut u8;
                let old_bytes = self.cap * CS_STRIDE_BYTES;
                if let Some(old) = &self.cs_buf {
                    std::ptr::copy_nonoverlapping(old.contents().as_ptr() as *const u8, dst, old_bytes);
                }
                std::ptr::write_bytes(dst.add(old_bytes), 0, new_cap * CS_STRIDE_BYTES - old_bytes);
            }
            self.cs_buf = Some(nb);
        }
        if new_cap > self.cap || stride_grew {
            let old_stride = self.bt_stride_u64;
            let new_stride = old_stride.max(need_stride);
            let new_bytes = new_cap * 2 * new_stride * 8;
            let nb = gpu.buffer(new_bytes);
            unsafe {
                let dst_u8 = nb.contents().as_ptr() as *mut u8;
                // Initialize unmapped GPU block-table words to `CLEARED_GPU_TABLE_ENTRY` (`u64::MAX`),
                // distinct from `(slab = 0, byte_offset = 0)` (`0`) of `Slot(1)`.
                std::ptr::write_bytes(dst_u8, 0xff, new_bytes);
                if let Some(old) = &self.bt_buf {
                    if stride_grew {
                        let src_u64 = old.contents().as_ptr() as *const u64;
                        let dst_u64 = dst_u8 as *mut u64;
                        for s in 0..self.cap {
                            std::ptr::copy_nonoverlapping(
                                src_u64.add(s * 2 * old_stride),
                                dst_u64.add(s * 2 * new_stride),
                                old_stride,
                            );
                            std::ptr::copy_nonoverlapping(
                                src_u64.add((s * 2 + 1) * old_stride),
                                dst_u64.add((s * 2 + 1) * new_stride),
                                old_stride,
                            );
                        }
                    } else {
                        std::ptr::copy_nonoverlapping(
                            old.contents().as_ptr() as *const u8,
                            dst_u8,
                            self.cap * 2 * old_stride * 8,
                        );
                    }
                }
            }
            self.bt_buf = Some(nb);
            self.bt_stride_u64 = new_stride;
        }
        self.cap = new_cap;
        // Zero-fill this slot's `cs` and mark both GPU block tables cleared (`CLEARED_GPU_TABLE_ENTRY`).
        unsafe {
            let cs_ptr = (self.cs_buf.as_ref().unwrap().contents().as_ptr() as *mut u8).add(slot_idx * CS_STRIDE_BYTES);
            std::ptr::write_bytes(cs_ptr, 0, CS_STRIDE_BYTES);
            let bt_ptr = (self.bt_buf.as_ref().unwrap().contents().as_ptr() as *mut u8)
                .add(slot_idx * 2 * self.bt_stride_u64 * 8);
            std::ptr::write_bytes(bt_ptr, 0xff, 2 * self.bt_stride_u64 * 8);
        }
        slot_idx
    }
}

struct BlockedSlot {
    slab: Rc<RefCell<BlockedSlab>>,
    slot_idx: usize,
    bt_blocks: usize,
}

impl Drop for BlockedSlot {
    fn drop(&mut self) {
        self.slab.borrow_mut().free_slots.push(self.slot_idx);
    }
}

/// One stream's state: everything a token's computation reads or writes besides the weights and the scratch arenas.
/// Two lanes on one engine are independent streams; the engine works on one lane at a time (`Engine::on`).
pub struct Lane {
    #[cfg(test)]
    pub(crate) test_drop_witness: Option<TestLaneDropGuard>,
    /// The runtime-LoRA adapter this lane's rows run with (`crate::lora::AdapterId`, 0 = the base model). Starts at
    /// the engine's default (`INK_LORA`'s adapter, or none); a request's adapter would be set here at admission.
    pub(crate) adapter: Cell<crate::lora::AdapterId>,
    /// K/V cache (fp16). Sliding-window layers keep exactly their window (a ring of EXT keys per slot), full-attention
    /// layers every key. Both buffers are sized to the context and grow with it.
    kv_swa: RefCell<Buf>,
    kv_full: RefCell<Buf>,
    swa_cap: Cell<usize>,
    full_cap: Cell<usize>,
    /// causal-convolution rows of every slot for Layer 2 lanes (Layer 3 blocked lanes sub-allocate from `Engine::blocked_slab`)
    cs_own: Option<Buf>,
    /// the stream's tokens by position (greedy decoding writes each step's argmax here, GPU to GPU)
    pub toks: Buf,
    tier: Option<Tier>,
    pub prune: RefCell<Option<Prune>>,
    /// `RefCell` because a step mutates the table through `&Lane`.
    block_table: std::cell::RefCell<crate::blocks::BlockTable>,
    /// True when this lane reads/writes K/V through `Engine::block_pool` and `Engine::blocked_slab`.
    use_blocks: Cell<bool>,
    /// Sub-allocated slot inside `Engine::blocked_slab` for Layer 3 blocked lanes (recycled on `Drop`).
    blocked_slot: Option<BlockedSlot>,
    /// Layer 2 `WHT-2bit` sketch sidecar (`None` until `sparse_topk` is active on this Layer 2 lane).
    full_sketch: RefCell<Option<Buf>>,
    /// Committed + in-flight encoded `sketch_valid_len` per 64-token `Full` block on Layer 2; `epoch` bumps on reset/tail-clear.
    full_sketch_valid: Rc<RefCell<L2SketchTracker>>,
}

/// One lane's GPU Gumbel-max sampling request for [`Engine::encode_gumbel_spans`].
#[derive(Clone, Copy)]
pub struct GumbelSpan<'a> {
    pub span_idx: usize,
    pub lane: &'a Lane,
    pub out_index: usize,
    pub seed: u64,
    pub pos: usize,
    pub temp: f32,
    pub ban_tok: Option<u32>,
}

#[derive(Clone, Copy)]
struct DecBatchMeta {
    desc_off: u32,
    kv_cur_off: u32,
    swa_solo_off: u32,
    swa_shared_off: u32,
    n_swa_solo: usize,
    n_swa_shared: usize,
    full_solo_off: u32,
    full_shared_off: u32,
    n_full_solo: usize,
    n_full_shared: usize,
    swa_kps: u32,
    full_kps: u32,
    n_sparse_tasks: usize,
    sparse_max_nsplit: usize,
    sparse_max_total_blks: usize,
    sparse_tasks_u32_off: u32,
    sparse_sel_u32_base: u32,
    sparse_pass_sel_stride: u32,
}

/// The engine working on one lane. Methods that touch a stream's state are on `Run`; the rest are the engine's, which
/// `Run` reaches through Deref.
#[derive(Clone, Copy)]
pub struct Run<'a> {
    pub eng: &'a Engine,
    pub lane: &'a Lane,
}
impl std::ops::Deref for Run<'_> {
    type Target = Engine;
    fn deref(&self) -> &Engine {
        self.eng
    }
}

/// One lane's part of a step: positions [p0, p0 + t) of that lane.
#[derive(Clone, Copy)]
pub struct Span<'a> {
    pub lane: &'a Lane,
    pub p0: usize,
    pub t: usize,
}

/// K/V rows one verify or session-checkpoint position overwrote, copied before the span ran.
#[derive(Clone)]
pub(crate) struct KvUndo {
    pub(crate) pos: usize,
    pub(crate) rows: Vec<u8>,
}

pub(crate) fn snapshot_paged_kv_pos(
    pools: &crate::blocks::BlockPools,
    tbl: &crate::blocks::BlockTable,
    slot_kind: &[(bool, usize)],
    kvb: u32,
    pos: usize,
) -> KvUndo {
    debug_assert_eq!(slot_kind.len(), N_SLOT);
    let mode = crate::blocks::KvMode::from_kvb_tag(kvb).expect("valid kvb tag");
    let row = mode.row_bytes() as usize;
    let bi = crate::blocks::BlockIndex::new((pos / crate::blocks::BLOCK) as u32);
    let mut rows = Vec::with_capacity(N_SLOT * 2 * NKV * row);
    for &(swa, pass_idx) in slot_kind.iter().take(N_SLOT) {
        let kind = if swa { crate::blocks::BlockKind::Window } else { crate::blocks::BlockKind::Full };
        let entry = tbl
            .get(kind, bi)
            .expect("paged block in range")
            .unwrap_or_else(|| panic!("paged lane missing {kind:?} block at pos {pos}"));
        let slot_slice = pools.of(kind).slot_bytes(entry.slot()).expect("paged slot bytes");
        for plane in [crate::blocks::Kv::Key, crate::blocks::Kv::Value] {
            for h in 0..NKV as u32 {
                let off = crate::blocks::metal_in_slot_byte_offset_mode(kind, mode, pass_idx as u32, plane, h, pos as u32)
                    .expect("in-slot offset") as usize;
                rows.extend_from_slice(&slot_slice[off..off + row]);
            }
        }
    }
    KvUndo { pos, rows }
}

pub(crate) fn restore_paged_kv_pos(
    pools: &mut crate::blocks::BlockPools,
    tbl: &crate::blocks::BlockTable,
    slot_kind: &[(bool, usize)],
    kvb: u32,
    undo: &KvUndo,
) {
    debug_assert_eq!(slot_kind.len(), N_SLOT);
    let mode = crate::blocks::KvMode::from_kvb_tag(kvb).expect("valid kvb tag");
    let row = mode.row_bytes() as usize;
    let pos = undo.pos;
    let bi = crate::blocks::BlockIndex::new((pos / crate::blocks::BLOCK) as u32);
    let mut at = 0usize;
    for &(swa, pass_idx) in slot_kind.iter().take(N_SLOT) {
        let kind = if swa { crate::blocks::BlockKind::Window } else { crate::blocks::BlockKind::Full };
        let entry = tbl
            .get(kind, bi)
            .expect("paged block in range")
            .unwrap_or_else(|| panic!("paged lane missing {kind:?} block at pos {pos}"));
        let slot_slice = pools.of_mut(kind).slot_bytes_mut(entry.slot()).expect("paged slot bytes mut");
        for plane in [crate::blocks::Kv::Key, crate::blocks::Kv::Value] {
            for h in 0..NKV as u32 {
                let off = crate::blocks::metal_in_slot_byte_offset_mode(kind, mode, pass_idx as u32, plane, h, pos as u32)
                    .expect("in-slot offset") as usize;
                slot_slice[off..off + row].copy_from_slice(&undo.rows[at..at + row]);
                at += row;
            }
        }
        if kind == crate::blocks::BlockKind::Full {
            pools.full.mark_slot_sketch_dirty(entry.slot());
        }
    }
    assert_eq!(at, undo.rows.len());
}
struct VerifySpan {
    lane: *const Lane,
    p0: usize,
    kv: Vec<KvUndo>,
    cs_before: Vec<u8>,
    tokens_before: Vec<u32>,
    paged_lengths_before: Vec<(crate::blocks::BlockKind, crate::blocks::BlockIndex, u32)>,
    /// `p0 + n_keep` after rollback. Absent until then. Not a seal of the span's end, and not `cs_at_prompt`.
    accepted_end: Option<usize>,
}
/// Rows a span keeping its state after `m` rows computes in the last layer before `m` (`Engine::keep_trim_start`): the
/// three the state holds and the three before them, which make the FFN post-conv's inputs exact.
const KEEP_TRIM_ROWS: usize = 6;

/// The conv state of chosen prefill spans after their first `m` rows, captured inside the step (`k_state_keep`), so a span
/// can run through a start-point checkpoint and the checkpoint still keeps the state a span ending there leaves in `cs`.
struct SpanKeep {
    /// One image per kept span, each `cs`'s layout (`CS_STRIDE_F32` floats). Reused across steps; grows only.
    cs: Buf,
    /// `(span index, m)`: span `si` keeps its state after `m` rows, `1 <= m < t` (a span may keep several).
    at: Vec<(usize, usize)>,
    /// The lane of each kept span, checked on readback.
    lanes: Vec<*const Lane>,
    /// The length of each kept span: a trimmed conv site's rows start `t - site rows` into it.
    span_t: Vec<usize>,
    /// The step these images belong to has been encoded: they are read once it completes.
    encoded: bool,
}
struct VerifyKeep {
    /// `spans * (1+k)` convolution images, span-major, each `cs`'s layout. Transient.
    cs: Buf,
    stride: usize,
    t: usize,
    spans: Vec<VerifySpan>,
}

static LANE_SEQ: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Open an exclusive, private (`0600`), non-symlink-following, `flock(LOCK_EX | LOCK_NB)`-locked
/// temporary file at `path` for `--kv-disk` tier storage without unlinking (caller unlinks or tests inspect).
fn create_locked_kv_tier_file_at(path: &std::path::Path) -> std::io::Result<std::fs::File> {
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::OpenOptionsExt;

    let mut opts = std::fs::OpenOptions::new();
    opts.read(true).write(true).create_new(true).mode(0o600).custom_flags(libc::O_NOFOLLOW);
    let file = opts.open(path)?;
    let fd = file.as_raw_fd();
    if unsafe { libc::flock(fd, libc::LOCK_EX | libc::LOCK_NB) } != 0 {
        let err = std::io::Error::last_os_error();
        let _ = std::fs::remove_file(path);
        return Err(err);
    }
    // uncached I/O: the point of the file is that its contents are NOT in memory
    unsafe {
        libc::fcntl(fd, libc::F_NOCACHE, 1);
    }
    Ok(file)
}

fn open_exclusive_kv_tier_file(dir: &std::path::Path) -> std::io::Result<std::fs::File> {
    let pid = std::process::id();
    for attempt in 0..64u64 {
        let seq = LANE_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed) as u64;
        let nanos =
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_nanos() as u64;
        let mut z = nanos ^ ((pid as u64) << 32) ^ seq.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ attempt;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let path = dir.join(format!("inky-kv-{pid}-{seq}-{z:016x}.bin"));
        match create_locked_kv_tier_file_at(&path) {
            Ok(file) => {
                let _ = std::fs::remove_file(&path); // it lives as long as the lane
                return Ok(file);
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    }
    Err(std::io::Error::new(std::io::ErrorKind::AlreadyExists, "exhausted retries creating exclusive --kv-disk file"))
}

fn validate_snapshot_lengths(
    cs_len: usize,
    expected_cs_len: usize,
    swa_len: usize,
    dst_swa_len: usize,
) -> Result<(), String> {
    if cs_len != expected_cs_len {
        return Err(format!(
            "snapshot conv-state byte length mismatch: snapshot has {cs_len}, lane expects {expected_cs_len}"
        ));
    }
    if swa_len != dst_swa_len {
        return Err(format!(
            "snapshot window K/V byte length mismatch: snapshot has {swa_len}, lane buffer has {dst_swa_len}"
        ));
    }
    Ok(())
}

impl Lane {
    /// A fresh, empty stream for `eng`: a small cache that grows with the context, zeroed convolution rows.
    /// Panics on an engine whose context is above `MAX_CONTIGUOUS_CONTEXT`: every lane there is `Lane::new_blocked`.
    pub fn new(eng: &Engine) -> Lane {
        if let Err(err) = eng.check_contiguous_lane() {
            panic!("{err}");
        }
        Self::contiguous(eng)
    }

    /// The contiguous lane behind `Lane::new`, without the engine-context check. `Run::reserve` bounds its growth
    /// to `MAX_CONTIGUOUS_CONTEXT` positions.
    fn contiguous(eng: &Engine) -> Lane {
        let n_swa = eng.slot_kind.iter().filter(|k| k.0).count();
        let n_full = N_SLOT - n_swa;
        let cap0 = KV_CAP0.min(eng.max_ctx);
        let gpu = &eng.gpu;
        let tier = if KV_DISK.load(std::sync::atomic::Ordering::Relaxed) {
            assert!(!eng.kv8 && !eng.kv4, "--kv-disk keeps the exact fp16 cache; it cannot be combined with --kv8 or --kv4");
            let dir = std::env::var_os("INK_TIER_DIR").map(std::path::PathBuf::from).unwrap_or_else(std::env::temp_dir);
            let file = open_exclusive_kv_tier_file(&dir).expect("create exclusive K/V file");
            Some(Tier {
                file,
                on: Cell::new(false),
                lo: Default::default(),
                cold: Default::default(),
                filed: Default::default(),
                next: Cell::new(0),
                min_n: std::env::var("INK_TIER_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(512),
                stg: RefCell::new(gpu.buffer(16384)),
                half: Cell::new(0),
                pending: RefCell::new([None, None]),
                plan: RefCell::new(Vec::new()),
                execs: RefCell::new(Vec::new()),
                loaded: Cell::new(usize::MAX),
                read_bytes: Cell::new(0),
                read_time: Cell::new(Default::default()),
                unaligned: Cell::new(false),
            })
        } else {
            None
        };
        Lane {
            #[cfg(test)]
            test_drop_witness: eng.lane_drop_guard(),
            adapter: Cell::new(eng.lora.default_id),
            kv_swa: RefCell::new(gpu.buffer(n_swa * 2 * NKV * cap0 * eng.kv_row_bytes)),
            kv_full: RefCell::new(gpu.buffer(n_full * 2 * NKV * cap0 * eng.kv_row_bytes)),
            swa_cap: Cell::new(cap0),
            full_cap: Cell::new(cap0),
            cs_own: Some(gpu.buffer(CS_STRIDE_BYTES)),
            toks: gpu.buffer((eng.max_ctx + 8) * 4),
            tier,
            prune: RefCell::new(None),
            block_table: std::cell::RefCell::new(crate::blocks::BlockTable::empty()),
            use_blocks: Cell::new(false),
            blocked_slot: None,
            full_sketch: RefCell::new(None),
            full_sketch_valid: Rc::new(RefCell::new(L2SketchTracker::default())),
        }
    }

    /// A Layer 3 block-addressed lane: no contiguous Layer 2 KV cache buffers; K/V lives in
    /// `Engine::block_pool`, while `cs` and 64-bit block tables are sub-allocated from `Engine::blocked_slab`
    /// and recycled on `Drop`.
    pub fn new_blocked(eng: &Engine, max_pos: usize) -> Lane {
        let gpu = &eng.gpu;
        let blocks = max_pos.div_ceil(crate::blocks::BLOCK).max(1);
        let blocks_u32 = u32::try_from(blocks).expect("block count fits u32");
        let slot_idx = eng.blocked_slab.borrow_mut().alloc_slot(gpu, blocks);
        Lane {
            #[cfg(test)]
            test_drop_witness: eng.lane_drop_guard(),
            adapter: Cell::new(eng.lora.default_id),
            kv_swa: RefCell::new(gpu.buffer(16)),
            kv_full: RefCell::new(gpu.buffer(16)),
            swa_cap: Cell::new(0),
            full_cap: Cell::new(0),
            cs_own: None,
            toks: gpu.buffer((eng.max_ctx + 8) * 4),
            tier: None,
            prune: RefCell::new(None),
            block_table: RefCell::new(crate::blocks::BlockTable::new(blocks_u32).expect("block table")),
            use_blocks: Cell::new(true),
            blocked_slot: Some(BlockedSlot { slab: eng.blocked_slab.clone(), slot_idx, bt_blocks: blocks }),
            full_sketch: RefCell::new(None),
            full_sketch_valid: Rc::new(RefCell::new(L2SketchTracker::default())),
        }
    }

    #[cfg(test)]
    pub(crate) fn has_test_drop_witness(&self) -> bool {
        self.test_drop_witness.is_some()
    }

    /// Access `(buffer, byte_offset, byte_len)` for this lane's convolution state.
    #[inline]
    fn with_cs_buf<R>(&self, f: impl FnOnce(&Buf, usize, usize) -> R) -> R {
        if let Some(slot) = &self.blocked_slot {
            let slab = slot.slab.borrow();
            let buf = slab.cs_buf.as_ref().expect("blocked slab missing cs_buf");
            f(buf, slot.slot_idx * CS_STRIDE_BYTES, CS_STRIDE_BYTES)
        } else {
            let buf = self.cs_own.as_ref().expect("Layer 2 lane missing cs buffer");
            f(buf, 0, buf.length())
        }
    }

    #[cfg(test)]
    pub(crate) fn test_bt_word(&self, swa: bool, blk: usize) -> u64 {
        self.with_bt_buf(swa, |bt_buf, byte_off, cap_blk| {
            assert!(blk < cap_blk);
            unsafe { *((bt_buf.contents().as_ptr() as *const u8).add(byte_off) as *const u64).add(blk) }
        })
    }

    /// Access `(buffer, byte_offset, n_blocks)` for this blocked lane's 64-bit GPU block table.
    #[inline]
    fn with_bt_buf<R>(&self, swa: bool, f: impl FnOnce(&Buf, usize, usize) -> R) -> R {
        let slot = self.blocked_slot.as_ref().expect("blocked lane missing slab slot");
        let slab = slot.slab.borrow();
        let buf = slab.bt_buf.as_ref().expect("blocked slab missing bt_buf");
        let base_u64 = slab.bt_u64_base(slot.slot_idx, swa);
        f(buf, base_u64 * 8, slot.bt_blocks)
    }

    /// The lane's 64-bit paged block table (`Lane::new_blocked`), synced incrementally to GPU memory
    /// by [`Engine::sync_lane_block_table`] and read by `ServeBlockCache` and `Layer3Pool`.
    pub fn block_table(&self) -> &std::cell::RefCell<crate::blocks::BlockTable> {
        &self.block_table
    }

    /// True iff this lane uses 64-bit paged `BlockPools` + `BlockTable` (`Lane::new_blocked`).
    #[inline]
    pub fn is_blocked(&self) -> bool {
        self.use_blocks.get()
    }
}

fn slot_of(pass: usize, ip: usize) -> usize {
    if pass == 0 || !(LOOP_START..LOOP_END).contains(&ip) {
        ip
    } else {
        N_PHYS + (pass - 1) * (LOOP_END - LOOP_START) + (ip - LOOP_START)
    }
}

impl Engine {
    /// Byte length of the calibrated rotated Key DC-mean table (`48 * 8 * 128 * 2 == 98,304` B).
    pub const KV4_DC_TABLE_BYTES: usize = N_SLOT * NKV * HD * 2;

    /// Active KV codec mode (`Fp16`, `Kv8`, or `Kv4`).
    pub fn kv_mode(&self) -> crate::blocks::KvMode {
        crate::blocks::KvMode::from_flags(self.kv8, self.kv4).expect("valid Engine KV mode")
    }
    /// Whether Key DC-mean calibration is enabled (`true` unless `INK_NO_KV4_DC` is truthy).
    pub fn kv4_dc_enabled() -> bool {
        !switches::env("INK_NO_KV4_DC")
    }
    /// Raw `98,304`-byte `K_DC_ROT[slot][g][d]` `fp16` table in `self.pb` when `self.kv4` is active (`&[]` otherwise).
    pub fn kv4_dc_table_bytes(&self) -> &[u8] {
        if !self.kv4 {
            return &[];
        }
        unsafe {
            std::slice::from_raw_parts(
                (self.pb.contents().as_ptr() as *const u8).add(self.k_dc_rot_off as usize),
                Self::KV4_DC_TABLE_BYTES,
            )
        }
    }
    /// Pure SHA-256 digest helper binding the KV4 Metal shader source (`kernels.metal` + `prefill.metal`),
    /// Lloyd-Max tables (`KV4_LM4_VAL` / `KV4_LM4_THR`), Triple32 Rademacher constants, codec flags
    /// (`dc_enabled`, `use_mpp`, `hgemm`), and the `98,304`-byte calibrated `K_DC_ROT` table.
    pub fn kv4_codec_digest_from_parts(
        kernels_src: &[u8],
        prefill_src: &[u8],
        dc_enabled: bool,
        use_mpp: bool,
        hgemm: bool,
        dc_table: &[u8],
    ) -> [u8; 32] {
        let mut h = crate::spill::Sha256::new();
        h.update(b"inky-kv4-codec-v1\0");
        h.update(&(kernels_src.len() as u64).to_le_bytes());
        h.update(kernels_src);
        h.update(&(prefill_src.len() as u64).to_le_bytes());
        h.update(prefill_src);
        for &v in &crate::blocks::KV4_LM4_VAL {
            h.update(&v.to_le_bytes());
        }
        for &t in &crate::blocks::KV4_LM4_THR {
            h.update(&t.to_le_bytes());
        }
        for c in [
            crate::blocks::KV4_RAD_SEED,
            crate::blocks::KV4_RAD_MUL1,
            crate::blocks::KV4_RAD_MUL2,
            crate::blocks::KV4_INV_SQRT_128.to_bits(),
        ] {
            h.update(&c.to_le_bytes());
        }
        h.update(&[dc_enabled as u8, use_mpp as u8, hgemm as u8]);
        h.update(&(dc_table.len() as u64).to_le_bytes());
        h.update(dc_table);
        h.finalize()
    }
    /// SHA-256 digest binding the active `--kv4` shader source, Lloyd-Max/Rademacher tables, codec flags,
    /// and the exact `98,304`-byte calibrated `K_DC_ROT` table so `SpillStore` and `ServeBlockCache`
    /// never reuse incompatible spilled KV4 blocks across shader, flag, or calibration changes.
    pub fn kv4_codec_digest(&self) -> [u8; 32] {
        Self::kv4_codec_digest_from_parts(
            include_bytes!("kernels.metal"),
            include_bytes!("prefill.metal"),
            Self::kv4_dc_enabled(),
            self.use_mpp,
            self.hgemm,
            self.kv4_dc_table_bytes(),
        )
    }
    #[cfg(test)]
    pub(crate) fn set_kv4_dc_table_bytes(&self, src: &[u8]) {
        assert!(self.kv4 && src.len() == Self::KV4_DC_TABLE_BYTES);
        let dst = unsafe {
            std::slice::from_raw_parts_mut(
                (self.pb.contents().as_ptr() as *mut u8).add(self.k_dc_rot_off as usize),
                Self::KV4_DC_TABLE_BYTES,
            )
        };
        dst.copy_from_slice(src);
    }
    /// Multi-layer, multi-position exact FP32-input CPU-vs-GPU quantised K/V writer parity test helper, for
    /// `--kv4` (`WHT-KV4` rows) and `--kv8` (8-bit rows whose scale code rides in bytes 0..7).
    ///
    /// For every `(slot, pos)` across `slots` and `0..n_pos`:
    /// 1. Taps the **exact pre-quantization 32-bit `float k` and `float v`** produced by the GPU's own
    ///    ShortConv + clip/norm arithmetic (`k_kvprep_dec` compiled without `KV4`/`KV8`, `half_io = false`).
    /// 2. Runs all three production GPU writers of the engine's mode (`k_kvprep_b`, `k_kvprep_b_blk`, and `k_kvprep_dec`)
    ///    on the exact same FP32 activation & ShortConv inputs and asserts byte-for-byte identical rows
    ///    across all three GPU kernels: the prefill writers and the decode writer quantise alike.
    /// 3. Feeds those exact pre-quantization FP32 `k` and `v` vectors into the CPU codec (`kv4_pack_row_cpu`,
    ///    or `kv8_tc_tests::kv8_quant_row`) and asserts byte-exact rows (and `0` scale ULP diff under KV4).
    ///
    /// `dec_pso` replaces the decode writer (a negative control plants a slip in it).
    /// Returns `(rows, byte_exact_rows, exact_elements, max_sc_ulp)`; an element is a nibble (KV4) or a byte (KV8).
    #[cfg(test)]
    pub(crate) fn verify_quant_kv_writer_parity(
        &self,
        slots: &[usize],
        n_pos: usize,
        dec_pso: Option<&crate::metal::Pso>,
    ) -> (usize, usize, usize, u16) {
        use crate::blocks::{
            f16_bits_to_f32, kv4_pack_row_cpu, kv4_rademacher, metal_in_slot_byte_offset_mode,
            wht128_cpu, BlockIndex, BlockKind, BlockPools, BlockTable, Kv,
        };
        use objc2_foundation::NSString;
        use objc2_metal::{MTLCompileOptions, MTLLanguageVersion, MTLLibrary, MTLMathMode};

        assert!((self.kv4 || self.kv8) && (4..=64).contains(&n_pos) && !slots.is_empty());
        let mode = self.kv_mode();
        let rb = self.kv_row_bytes;

        // Compile `k_kvprep_dec` without `KV4` on the same `MTLDevice` so `A[kc_off]` and `A[vc_off]`
        // capture the exact 32-bit IEEE `f32` pre-quantization `k` and `v` vectors right before `wht128_tg`.
        let tap_pso = {
            let opts = MTLCompileOptions::new();
            opts.setMathMode(MTLMathMode::Safe);
            opts.setLanguageVersion(MTLLanguageVersion::Version3_2);
            let tap_src = format!("#define NO_MPP 1\n{}", include_str!("kernels.metal"));
            let lib = self
                .gpu
                .dev
                .newLibraryWithSource_options_error(&NSString::from_str(&tap_src), Some(&opts))
                .expect("compile FP16 tap k_kvprep_dec");
            let func = lib.newFunctionWithName(&NSString::from_str("k_kvprep_dec")).expect("tap k_kvprep_dec fn");
            self.gpu.dev.newComputePipelineStateWithFunction_error(&func).expect("tap k_kvprep_dec pso")
        };

        // Float offsets inside `act_buf`:
        let desc_off = 0u32; // 16 u32s
        let q_off = 64u32;
        let k_off = q_off + (n_pos * NH * HD) as u32;
        let v_off = k_off + (n_pos * NKV * HD) as u32;
        let r_off = v_off + (n_pos * NKV * HD) as u32;
        let kdyn_off = r_off + (n_pos * NH * NREL) as u32;
        let vdyn_off = kdyn_off + (n_pos * 32) as u32;
        let qp_off = vdyn_off + (n_pos * 32) as u32;
        let rp_off = qp_off + (n_pos * NH * HD) as u32;
        let sink_off = rp_off + (n_pos * NH * NREL) as u32;
        let kv_cur_off = sink_off + (n_pos * NH).div_ceil(64) as u32 * 64;
        let total_floats = kv_cur_off as usize + 2 * NKV * HD + 64;

        let act_buf = self.gpu.buffer(total_floats * 4);
        let cs_init_len = 2 * NKV * HD * 3;
        let cs_b_buf = self.gpu.buffer(cs_init_len * 4);
        let cs_blk_buf = self.gpu.buffer(cs_init_len * 4);
        let cs_dec_buf = self.gpu.buffer(cs_init_len * 4);
        let cs_tap_buf = self.gpu.buffer(cs_init_len * 4);

        let mut pools_blk = BlockPools::gpu_mode(&self.gpu.dev, 2, 2, mode);
        let mut pools_dec = BlockPools::gpu_mode(&self.gpu.dev, 2, 2, mode);
        let mut tbl_blk = BlockTable::new(1).unwrap();
        let mut tbl_dec = BlockTable::new(1).unwrap();
        for (pools, tbl) in [(&mut pools_blk, &mut tbl_blk), (&mut pools_dec, &mut tbl_dec)] {
            let (ws, _) = pools.window.take_free().unwrap();
            let wg = pools.window.record(ws).unwrap().generation();
            tbl.fill(&mut pools.window, BlockIndex::new(0), ws, wg).unwrap();
            let (fs, _) = pools.full.take_free().unwrap();
            let fg = pools.full.record(fs).unwrap().generation();
            tbl.fill(&mut pools.full, BlockIndex::new(0), fs, fg).unwrap();
        }
        let bt_blk_win = pools_blk.window.gpu_table_entry(tbl_blk.get(BlockKind::Window, BlockIndex::new(0)).unwrap().unwrap()).unwrap();
        let bt_blk_full = pools_blk.full.gpu_table_entry(tbl_blk.get(BlockKind::Full, BlockIndex::new(0)).unwrap().unwrap()).unwrap();
        let bt_dec_win = pools_dec.window.gpu_table_entry(tbl_dec.get(BlockKind::Window, BlockIndex::new(0)).unwrap().unwrap()).unwrap();
        let bt_dec_full = pools_dec.full.gpu_table_entry(tbl_dec.get(BlockKind::Full, BlockIndex::new(0)).unwrap().unwrap()).unwrap();
        let mut bt_words = [u64::MAX; 64];
        bt_words[0] = bt_blk_full;
        bt_words[16] = bt_blk_win;
        bt_words[32] = bt_dec_full;
        bt_words[48] = bt_dec_win;
        let bt_bytes: Vec<u8> = bt_words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let bt_buf = self.gpu.buffer_with(&bt_bytes);

        let contig_cap = 64u32;
        let contig_kv = self.gpu.buffer(2 * NKV * (contig_cap as usize) * rb);
        let tap_kv = self.gpu.buffer(2 * crate::blocks::WINDOW_STRIDE as usize);

        let dc_bytes = self.kv4_dc_table_bytes();
        let loop_n = LOOP_END - LOOP_START;
        let mut total_rows = 0usize;
        let mut byte_exact_rows = 0usize;
        let mut exact_nibbles = 0usize;
        let mut max_sc_ulp = 0u16;

        for &slot in slots {
            assert!(slot < N_SLOT);
            let ip = if slot < N_PHYS { slot } else { LOOP_START + (slot - N_PHYS) % loop_n };
            let l = &self.layers[ip];
            let (is_swa, pass_idx) = self.slot_kind[slot];
            let kind = if is_swa { BlockKind::Window } else { BlockKind::Full };

            // Deterministic, non-degenerate multi-scale activations & ShortConv history distinct per `(slot, pos, dim)`.
            unsafe {
                let a = std::slice::from_raw_parts_mut(act_buf.contents().as_ptr() as *mut f32, total_floats);
                a.fill(0.0);
                let mut seed = (slot as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                let mut next_f32 = |scale: f32| -> f32 {
                    seed ^= seed >> 12;
                    seed ^= seed << 25;
                    seed ^= seed >> 27;
                    let u = seed.wrapping_mul(0x2545_F491_4F6C_DD1D);
                    let unit = ((u >> 40) as f32) * (1.0 / ((1u32 << 24) as f32)) * 2.0 - 1.0;
                    unit * scale
                };
                for t in 0..n_pos {
                    let mag = 0.35 + 0.45 * ((t + slot) % 5) as f32;
                    for i in 0..(NH * HD) {
                        a[q_off as usize + t * NH * HD + i] = next_f32(mag);
                    }
                    for i in 0..(NKV * HD) {
                        a[k_off as usize + t * NKV * HD + i] = next_f32(mag * 1.3);
                        a[v_off as usize + t * NKV * HD + i] = next_f32(mag * 0.9);
                    }
                    for i in 0..(NH * NREL) {
                        a[r_off as usize + t * NH * NREL + i] = next_f32(0.5);
                    }
                    for i in 0..32 {
                        a[kdyn_off as usize + t * 32 + i] = next_f32(0.25);
                        a[vdyn_off as usize + t * 32 + i] = next_f32(0.25);
                    }
                }
                let mut cs_init = vec![0.0f32; cs_init_len];
                for v in &mut cs_init {
                    *v = next_f32(0.4);
                }
                for buf in [&cs_b_buf, &cs_blk_buf, &cs_dec_buf, &cs_tap_buf] {
                    std::slice::from_raw_parts_mut(buf.contents().as_ptr() as *mut f32, cs_init_len)
                        .copy_from_slice(&cs_init);
                }
            }

            // 1. Batched contiguous GPU KV4 writer (`k_kvprep_b`) across `0..n_pos`.
            {
                let cb = self.gpu.cmd();
                let e = Enc::new(&cb);
                e.buf(&self.w, 0, 0);
                e.buf(&self.pb, 0, 1);
                e.buf(&act_buf, 0, 2);
                e.buf(&contig_kv, 0, 3);
                e.buf(&cs_b_buf, 0, 4);
                let ka = KvPrepArgs {
                    t: n_pos as u32,
                    p0: 0,
                    ring: 0,
                    cap: contig_cap,
                    k_base: 0,
                    // `k_kvprep_b` indexes KV4 rows and KV8 bytes.
                    v_base: if self.kv4 { NKV as u32 * contig_cap } else { NKV as u32 * contig_cap * HD as u32 },
                    cs_off: 0,
                    q_off,
                    k_off,
                    v_off,
                    r_off,
                    kdyn_off: if is_swa { -1 } else { kdyn_off as i32 },
                    vdyn_off: if is_swa { -1 } else { vdyn_off as i32 },
                    qp_off,
                    rp_off,
                    qhalf: 0,
                    kconv_w: l.k_conv,
                    vconv_w: l.v_conv,
                    qclip_w: l.q_clip,
                    relclip_w: l.rel_clip,
                    log_alpha: self.log_alpha,
                    log_floor: self.log_floor,
                    is_full: (!is_swa) as u32,
                    kpos0: 0,
                    sink_off,
                    slot_idx: slot as u32,
                    pad0: 0,
                    pad1: 0,
                };
                e.pso(&self.gpu.pso("k_kvprep_b"));
                e.bytes(&ka, 5);
                e.dispatch((n_pos, NKV, 1), 128);
                e.end();
                cb.commit();
                cb.waitUntilCompleted();
                Self::assert_cmd_ok(&cb, "parity(k_kvprep_b)");
            }

            // 2. Batched paged GPU KV4 writer (`k_kvprep_b_blk`) across `0..n_pos`.
            {
                let cb = self.gpu.cmd();
                let e = Enc::new(&cb);
                e.buf(&self.w, 0, 0);
                e.buf(&self.pb, 0, 1);
                e.buf(&act_buf, 0, 2);
                let slabs = pools_blk.of(kind).gpu_slabs();
                e.buf(slabs[0], 0, 3);
                e.buf(slabs.get(1).copied().unwrap_or(slabs[0]), 0, 10);
                e.buf(slabs.get(2).copied().unwrap_or(slabs[0]), 0, 11);
                e.buf(slabs.get(3).copied().unwrap_or(slabs[0]), 0, 12);
                e.buf(&cs_blk_buf, 0, 4);
                e.buf(&bt_buf, if is_swa { 16 * 8 } else { 0 }, 8);
                let ka = KvPrepArgs {
                    t: n_pos as u32,
                    p0: 0,
                    ring: 0,
                    cap: 0,
                    k_base: pass_idx as u32,
                    v_base: 0,
                    cs_off: 0,
                    q_off,
                    k_off,
                    v_off,
                    r_off,
                    kdyn_off: if is_swa { -1 } else { kdyn_off as i32 },
                    vdyn_off: if is_swa { -1 } else { vdyn_off as i32 },
                    qp_off,
                    rp_off,
                    qhalf: 0,
                    kconv_w: l.k_conv,
                    vconv_w: l.v_conv,
                    qclip_w: l.q_clip,
                    relclip_w: l.rel_clip,
                    log_alpha: self.log_alpha,
                    log_floor: self.log_floor,
                    is_full: (!is_swa) as u32,
                    kpos0: 0,
                    sink_off,
                    slot_idx: slot as u32,
                    pad0: 0,
                    pad1: 0,
                };
                e.pso(&self.gpu.pso("k_kvprep_b_blk"));
                e.bytes(&ka, 5);
                e.dispatch((n_pos, NKV, 1), 128);
                e.end();
                cb.commit();
                cb.waitUntilCompleted();
                Self::assert_cmd_ok(&cb, "parity(k_kvprep_b_blk)");
            }

            // 3. Step-by-step paged decode GPU KV4 writer (`k_kvprep_dec`) + exact pre-quantization FP32 tap (`tap_pso`).
            let mut tapped_k = vec![[0.0f32; HD]; n_pos * NKV];
            let mut tapped_v = vec![[0.0f32; HD]; n_pos * NKV];
            for pos in 0..n_pos {
                let tau = if is_swa {
                    1.0
                } else {
                    1.0 + self.log_alpha * (((pos + 1) as f32 / self.log_floor).max(1.0)).ln()
                };
                unsafe {
                    let d_ptr = act_buf.contents().as_ptr() as *mut DecodeSpanDesc;
                    *d_ptr = DecodeSpanDesc {
                        tok_id: 1,
                        pos: pos as u32,
                        cs_base: 0,
                        bt_full_base: 32,
                        bt_win_base: 48,
                        part_off: 0,
                        swa_nkeys: (pos + 1) as u32,
                        swa_first_pos: 0,
                        swa_kps: 64,
                        swa_nsplit: 1,
                        full_nkeys: (pos + 1) as u32,
                        full_kps: 64,
                        full_nsplit: 1,
                        full_tau: tau,
                        swa_tau: 1.0,
                        full_recent_start: 0,
                    };
                }
                let ka_dec = KvPrepDecArgs {
                    desc_off,
                    pass_idx: pass_idx as u32,
                    cs_slot: 0,
                    swa: (is_swa as u32) | ((slot as u32) << 8),
                    q_off: q_off + (pos * NH * HD) as u32,
                    k_off: k_off + (pos * NKV * HD) as u32,
                    v_off: v_off + (pos * NKV * HD) as u32,
                    r_off: r_off + (pos * NH * NREL) as u32,
                    qp_off,
                    rp_off,
                    kv_cur_off,
                    kdyn_off: if is_swa { -1 } else { (kdyn_off + (pos * 32) as u32) as i32 },
                    vdyn_off: if is_swa { -1 } else { (vdyn_off + (pos * 32) as u32) as i32 },
                    kconv_w: l.k_conv,
                    vconv_w: l.v_conv,
                    qclip_w: l.q_clip,
                    relclip_w: l.rel_clip,
                    log_alpha: self.log_alpha,
                    log_floor: self.log_floor,
                    sink_off,
                };
                // 3a. KV4 `k_kvprep_dec`:
                {
                    let cb = self.gpu.cmd();
                    let e = Enc::new(&cb);
                    e.buf(&self.w, 0, 0);
                    e.buf(&self.pb, 0, 1);
                    e.buf(&act_buf, 0, 2);
                    let slabs = pools_dec.of(kind).gpu_slabs();
                    e.buf(slabs[0], 0, 3);
                    e.buf(slabs.get(1).copied().unwrap_or(slabs[0]), 0, 10);
                    e.buf(slabs.get(2).copied().unwrap_or(slabs[0]), 0, 11);
                    e.buf(slabs.get(3).copied().unwrap_or(slabs[0]), 0, 12);
                    e.buf(&cs_dec_buf, 0, 4);
                    e.buf(&bt_buf, 0, 8);
                    e.pso(&dec_pso.cloned().unwrap_or_else(|| self.gpu.pso("k_kvprep_dec")));
                    e.bytes(&ka_dec, 5);
                    e.dispatch((NKV, 1, 1), 128);
                    e.end();
                    cb.commit();
                    cb.waitUntilCompleted();
                    Self::assert_cmd_ok(&cb, "parity(k_kvprep_dec)");
                }
                // 3b. FP16 tap `k_kvprep_dec` (`dry = false`, `half_io = false`, `pass_idx = 0` into `tap_kv`):
                {
                    let mut ka_tap = ka_dec;
                    ka_tap.pass_idx = 0;
                    ka_tap.swa = is_swa as u32;
                    unsafe {
                        let d_ptr = act_buf.contents().as_ptr() as *mut DecodeSpanDesc;
                        (*d_ptr).bt_full_base = 0;
                        (*d_ptr).bt_win_base = 16;
                    }
                    let mut tap_bt_words = [0u64; 32];
                    tap_bt_words[0] = 0;
                    tap_bt_words[16] = 0;
                    let tap_bt_bytes: Vec<u8> = tap_bt_words.iter().flat_map(|w| w.to_le_bytes()).collect();
                    let tap_bt = self.gpu.buffer_with(&tap_bt_bytes);
                    let cb = self.gpu.cmd();
                    let e = Enc::new(&cb);
                    e.buf(&self.w, 0, 0);
                    e.buf(&self.pb, 0, 1);
                    e.buf(&act_buf, 0, 2);
                    e.buf(&tap_kv, 0, 3);
                    e.buf(&tap_kv, 0, 10);
                    e.buf(&tap_kv, 0, 11);
                    e.buf(&tap_kv, 0, 12);
                    e.buf(&cs_tap_buf, 0, 4);
                    e.buf(&tap_bt, 0, 8);
                    e.pso(&tap_pso);
                    e.bytes(&ka_tap, 5);
                    e.dispatch((NKV, 1, 1), 128);
                    e.end();
                    cb.commit();
                    cb.waitUntilCompleted();
                    Self::assert_cmd_ok(&cb, "parity(tap_kvprep_dec)");
                    unsafe {
                        let kv_cur = std::slice::from_raw_parts(
                            (act_buf.contents().as_ptr() as *const f32).add(kv_cur_off as usize),
                            2 * NKV * HD,
                        );
                        for g in 0..NKV {
                            tapped_k[pos * NKV + g].copy_from_slice(&kv_cur[g * HD..(g + 1) * HD]);
                            tapped_v[pos * NKV + g]
                                .copy_from_slice(&kv_cur[NKV * HD + g * HD..NKV * HD + (g + 1) * HD]);
                        }
                    }
                }
            }

            // 4. Compare all 3 GPU writers (`k_kvprep_b`, `k_kvprep_b_blk`, `k_kvprep_dec`) AND CPU `kv4_pack_row_cpu`
            //    fed the exact tapped FP32 `k` & `v` vectors across every `(pos, plane, g)`.
            let blk_slot = tbl_blk.get(kind, BlockIndex::new(0)).unwrap().unwrap().slot();
            let dec_slot = tbl_dec.get(kind, BlockIndex::new(0)).unwrap().unwrap().slot();
            let blk_bytes = pools_blk.of(kind).slot_bytes(blk_slot).unwrap();
            let dec_bytes = pools_dec.of(kind).slot_bytes(dec_slot).unwrap();
            let contig_bytes = unsafe {
                std::slice::from_raw_parts(
                    contig_kv.contents().as_ptr() as *const u8,
                    contig_kv.length(),
                )
            };

            for pos in 0..n_pos {
                for (plane_idx, plane) in [Kv::Key, Kv::Value].into_iter().enumerate() {
                    let is_val = plane == Kv::Value;
                    for g in 0..NKV {
                        let pool_off = metal_in_slot_byte_offset_mode(
                            kind,
                            mode,
                            pass_idx as u32,
                            plane,
                            g as u32,
                            pos as u32,
                        )
                        .unwrap() as usize;
                        let contig_off = ((plane_idx * NKV + g) * (contig_cap as usize) + pos) * rb;
                        let gpu_b = &contig_bytes[contig_off..contig_off + rb];
                        let gpu_blk = &blk_bytes[pool_off..pool_off + rb];
                        let gpu_dec = &dec_bytes[pool_off..pool_off + rb];
                        assert_eq!(
                            gpu_b, gpu_blk,
                            "k_kvprep_b vs k_kvprep_b_blk mismatch at slot={slot} pos={pos} plane={plane:?} g={g}"
                        );
                        assert_eq!(
                            gpu_blk, gpu_dec,
                            "k_kvprep_b_blk vs k_kvprep_dec mismatch at slot={slot} pos={pos} plane={plane:?} g={g}"
                        );

                        let vec128 = if is_val { &tapped_v[pos * NKV + g] } else { &tapped_k[pos * NKV + g] };
                        if self.kv8 {
                            let cpu_row = kv8_tc_tests::kv8_quant_row(vec128);
                            let cpu_bytes: Vec<u8> = cpu_row.iter().map(|&q| q as u8).collect();
                            exact_nibbles += cpu_bytes.iter().zip(gpu_dec).filter(|(a, b)| a == b).count();
                            assert_eq!(
                                cpu_bytes.as_slice(),
                                gpu_dec,
                                "CPU vs GPU KV8 row mismatch at slot={slot} pos={pos} plane={plane:?} g={g}"
                            );
                            byte_exact_rows += 1;
                            total_rows += 1;
                            continue;
                        }
                        let slot2 = (slot as u32) * 2 + u32::from(is_val);
                        let mut signed = [0.0f32; HD];
                        for d in 0..HD {
                            signed[d] = kv4_rademacher(slot2, g as u32, d as u32) * vec128[d];
                        }
                        let mut x_rot = wht128_cpu(&signed);
                        if !is_val {
                            let dc_off = (slot * NKV + g) * HD * 2;
                            for (d, &pair) in dc_bytes[dc_off..dc_off + 256].as_chunks::<2>().0.iter().enumerate() {
                                x_rot[d] -= f16_bits_to_f32(u16::from_le_bytes(pair));
                            }
                        }
                        let (cpu_row, _) = kv4_pack_row_cpu(&x_rot);
                        let cpu_sc_bits = u16::from_le_bytes([cpu_row[64], cpu_row[65]]);
                        let gpu_sc_bits = u16::from_le_bytes([gpu_dec[64], gpu_dec[65]]);
                        let sc_ulp = cpu_sc_bits.abs_diff(gpu_sc_bits);
                        max_sc_ulp = max_sc_ulp.max(sc_ulp);
                        assert_eq!(
                            sc_ulp, 0,
                            "CPU vs GPU KV4 fp16 scale mismatch at slot={slot} pos={pos} plane={plane:?} g={g}: cpu=0x{cpu_sc_bits:04x} gpu=0x{gpu_sc_bits:04x}"
                        );

                        for j in 0..64 {
                            let c_lo = cpu_row[j] & 0x0f;
                            let c_hi = cpu_row[j] >> 4;
                            let g_lo = gpu_dec[j] & 0x0f;
                            let g_hi = gpu_dec[j] >> 4;
                            for (sub, cn, gn) in [(0usize, c_lo, g_lo), (1usize, c_hi, g_hi)] {
                                let d = 2 * j + sub;
                                assert_eq!(
                                    cn, gn,
                                    "CPU vs GPU KV4 nibble mismatch at slot={slot} pos={pos} plane={plane:?} g={g} d={d}: cpu={cn} gpu={gn}"
                                );
                                exact_nibbles += 1;
                            }
                        }
                        assert_eq!(
                            &cpu_row, gpu_dec,
                            "CPU vs GPU KV4 66-byte row mismatch at slot={slot} pos={pos} plane={plane:?} g={g}"
                        );
                        byte_exact_rows += 1;
                        total_rows += 1;
                    }
                }
            }
        }
        (total_rows, byte_exact_rows, exact_nibbles, max_sc_ulp)
    }
    /// Deterministic 2-pass weight-intrinsic calibration of `K_DC_ROT[slot][g][d]` (`96 KiB` `fp16`
    /// table in `self.pb` at `self.k_dc_rot_off`) for `--kv4`.
    ///
    /// Checks Metal command-buffer completion status after every calibration pass so a failed GPU
    /// dispatch can never silently leave a zero or half-calibrated `K_DC_ROT` table in `self.pb`.
    pub(crate) fn calibrate_kv4_dc_mean(&self) -> io::Result<()> {
        if !self.kv4 || !Self::kv4_dc_enabled() {
            return Ok(());
        }
        let cal_n = 64usize.min(self.max_ctx);
        if cal_n <= 8 || self.n_vocab < 16 {
            return Ok(());
        }
        let zero_dc_table = || unsafe {
            std::slice::from_raw_parts_mut(
                (self.pb.contents().as_ptr() as *mut u16).add(self.k_dc_rot_off as usize / 2),
                N_SLOT * NKV * HD,
            )
            .fill(0);
        };
        zero_dc_table();
        let vlim = self.n_vocab.min(self.tok_embd.rows as usize).min(4096) as u32;
        let cal_toks: Vec<u32> = (0..cal_n)
            .map(|t| if t == 0 { 1.min(vlim - 1) } else { ((t as u32 * 257 + 13) % (vlim - 1)) + 1 })
            .collect();

        // The calibration lane holds `cal_n <= 64` positions, so it is contiguous at every engine context.
        let tmp_lane = Lane::contiguous(self);
        let run = self.on(&tmp_lane);
        run.reserve(cal_n, false);
        self.ensure_batch(cal_n);
        run.set_tokens(0, &cal_toks);

        let mut mu_rot = vec![0.0f32; N_SLOT * NKV * HD];
        let count = (cal_n - 4) as f32;
        for iter in 0..2 {
            run.reset();
            let cb = self.gpu.cmd();
            self.encode_spans(&cb, &[Span { lane: &tmp_lane, p0: 0, t: cal_n }], false, false);
            cb.commit();
            if let Err(err) = crate::metal::wait_completed(&cb, "kv4 dc calibration", iter) {
                zero_dc_table();
                self.release_batch();
                return Err(io::Error::other(format!("kv4 dc calibration pass {iter}: {err}")));
            }

            let swa_buf = tmp_lane.kv_swa.borrow();
            let full_buf = tmp_lane.kv_full.borrow();
            let swa_ptr = swa_buf.contents().as_ptr() as *const u8;
            let full_ptr = full_buf.contents().as_ptr() as *const u8;
            let swa_cap = tmp_lane.swa_cap.get();
            let full_cap = tmp_lane.full_cap.get();
            let row_b = crate::blocks::KV4_ROW_BYTES as usize;

            for slot in 0..N_SLOT {
                let (is_swa, pass_i) = self.slot_kind[slot];
                let (base_ptr, cap) = if is_swa { (swa_ptr, swa_cap) } else { (full_ptr, full_cap) };
                let k_plane_off = pass_i * 2 * NKV * cap * row_b;
                for g in 0..NKV {
                    let mut sum = [0.0f32; HD];
                    for pos in 4..cal_n {
                        let idx = if is_swa { pos % cap } else { pos };
                        let r_off = k_plane_off + (g * cap + idx) * row_b;
                        let row_slice = unsafe { std::slice::from_raw_parts(base_ptr.add(r_off), row_b) };
                        let sc = crate::blocks::f16_bits_to_f32(
                            u16::from_le_bytes([row_slice[64], row_slice[65]]),
                        );
                        if sc.is_finite() && sc > 0.0 {
                            for j in 0..64 {
                                let b = row_slice[j];
                                sum[2 * j] += crate::blocks::KV4_LM4_VAL[(b & 0x0f) as usize] * sc;
                                sum[2 * j + 1] += crate::blocks::KV4_LM4_VAL[(b >> 4) as usize] * sc;
                            }
                        }
                    }
                    let dst_base = (slot * NKV + g) * HD;
                    for d in 0..HD {
                        mu_rot[dst_base + d] += sum[d] / count;
                    }
                }
            }

            let pb_dst = unsafe {
                std::slice::from_raw_parts_mut(
                    (self.pb.contents().as_ptr() as *mut u16).add(self.k_dc_rot_off as usize / 2),
                    N_SLOT * NKV * HD,
                )
            };
            for (dst, &val) in pb_dst.iter_mut().zip(&mu_rot) {
                *dst = crate::blocks::f32_to_f16_bits(if val.is_finite() { val } else { 0.0 });
            }
        }
        self.release_batch();
        Ok(())
    }
    /// `Ok` when this engine's context is short enough for a contiguous `Lane::new` (see `check_context_fits`).
    pub fn check_contiguous_lane(&self) -> Result<(), String> {
        let n_full = self.slot_kind.iter().filter(|k| !k.0).count();
        check_context_fits(self.max_ctx, n_full, LaneStore::Contiguous)
    }
    /// the vocabulary as the arena stores it (rounded up to 64)
    pub fn vocab_pad(&self) -> usize {
        (self.ar.amax - self.ar.logits) as usize
    }
    /// Shared Layer 3 `Window` and `Full` GPU block pools (`init_serve_block_pools` sizes multi-slab pools for
    /// `inky serve` and `Layer3Pool`). Interior mutability: callers borrow through the `RefCell`.
    pub fn block_pool(&self) -> &std::cell::RefCell<crate::blocks::BlockPools> {
        &self.block_pool
    }

    /// One convolution image: `N_SLOT × NCH × 3` floats. The page's 3.66 MiB.
    pub fn cs_image_bytes() -> usize {
        N_SLOT * NCH * 3 * 4
    }
    /// Byte range within a `get_cs()` image covering cache slots `slots` (e.g. `LOOP_END..N_PHYS` = `18..24`).
    pub fn cs_slot_byte_range(slots: std::ops::Range<usize>) -> std::ops::Range<usize> {
        assert!(slots.start <= slots.end && slots.end <= N_SLOT);
        (slots.start * NCH * 3 * 4)..(slots.end * NCH * 3 * 4)
    }
    /// Returns `(is_swa, pass_idx_within_kind)` for cache slot `slot` (`0..N_SLOT`).
    pub fn slot_kind_pass(&self, slot: usize) -> (bool, usize) {
        self.slot_kind[slot]
    }
    /// dev: a hash of a lane's cache (both buffers, or live Layer 3 paged blocks + lengths + seals)
    /// and convolution rows, to compare two runs bit for bit
    pub fn lane_hash(&self, lane: &Lane) -> u64 {
        fn fnv_u64(h: u64, v: u64) -> u64 {
            (h ^ v).wrapping_mul(0x100000001b3)
        }
        fn fnv_bytes(mut h: u64, bytes: &[u8]) -> u64 {
            let (chunks, rem) = bytes.as_chunks::<8>();
            for &c in chunks {
                h = fnv_u64(h, u64::from_le_bytes(c));
            }
            for &b in rem {
                h = fnv_u64(h, u64::from(b));
            }
            h
        }
        fn fnv_buf_slice(h: u64, b: &Buf, off: usize, len: usize) -> u64 {
            let s = unsafe { std::slice::from_raw_parts((b.contents().as_ptr() as *const u8).add(off), len) };
            fnv_bytes(h, s)
        }
        let mut h = 0xcbf29ce484222325u64;
        if lane.use_blocks.get() {
            let pools = self.block_pool.borrow();
            let tbl = lane.block_table.borrow();
            for (bi, entry) in tbl.entries() {
                let pool = pools.of(entry.kind());
                let rec = pool.record(entry.slot()).expect("live paged slot record in lane_hash");
                assert_eq!(rec.generation(), entry.generation(), "stale block entry in lane_hash");
                let kind_tag = match entry.kind() {
                    crate::blocks::BlockKind::Full => 1u64,
                    crate::blocks::BlockKind::Window => 2u64,
                };
                h = fnv_u64(
                    h,
                    (kind_tag << 48)
                        | (u64::from(bi.get()) << 16)
                        | (u64::from(rec.length()) << 1)
                        | u64::from(rec.sealed()),
                );
                h = fnv_bytes(h, pool.slot_bytes(entry.slot()).expect("slot bytes in lane_hash"));
            }
        } else {
            {
                let b = lane.kv_swa.borrow();
                h = fnv_buf_slice(h, &b, 0, b.length());
            }
            {
                let b = lane.kv_full.borrow();
                h = fnv_buf_slice(h, &b, 0, b.length());
            }
        }
        lane.with_cs_buf(|b, off, len| {
            h = fnv_buf_slice(h, b, off, len);
        });
        h
    }
    /// Maximum vocabulary rows a single `encode_verify` step can fit (`min(chunk, ba.cap, ba.lg_rows)`).
    pub fn verify_row_capacity(&self) -> usize {
        let b = self.ba.get();
        self.chunk.min(b.cap).min(b.lg_rows as usize)
    }
    /// dev: make `dst` a copy of `src` (cache and convolution rows); `dst` must have been reserved to the same capacity
    pub fn copy_lane(&self, src: &Lane, dst: &Lane) {
        let cp = |a: &Buf, b: &Buf| {
            assert_eq!(a.length(), b.length());
            unsafe {
                std::ptr::copy_nonoverlapping(
                    a.contents().as_ptr() as *const u8,
                    b.contents().as_ptr() as *mut u8,
                    a.length(),
                );
            }
        };
        cp(&src.kv_swa.borrow(), &dst.kv_swa.borrow());
        cp(&src.kv_full.borrow(), &dst.kv_full.borrow());
        {
            let mut st = dst.full_sketch_valid.borrow_mut();
            st.epoch = st.epoch.wrapping_add(1);
            st.committed_valid.fill(0);
            st.encoded_valid.fill(0);
        }
        src.with_cs_buf(|sb, soff, slen| {
            dst.with_cs_buf(|db, doff, dlen| {
                assert_eq!(slen, dlen);
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        (sb.contents().as_ptr() as *const u8).add(soff),
                        (db.contents().as_ptr() as *mut u8).add(doff),
                        slen,
                    );
                }
            })
        });
    }
    /// dev: make `dst` hold `src`'s first `n` positions (cache rows of every slot, convolution rows); the two may have
    /// different capacities
    pub fn copy_lane_prefix(&self, src: &Lane, dst: &Lane, n: usize) {
        for (sb, db, sc, dc, nk) in [
            (&src.kv_swa, &dst.kv_swa, src.swa_cap.get(), dst.swa_cap.get(), n.min(EXT)),
            (&src.kv_full, &dst.kv_full, src.full_cap.get(), dst.full_cap.get(), n),
        ] {
            assert!(nk <= sc && nk <= dc);
            let (sp, dp) = (sb.borrow().contents().as_ptr() as *const u8, db.borrow().contents().as_ptr() as *mut u8);
            let row = self.kv_row_bytes;
            let rows = sb.borrow().length() / (sc * row);
            assert_eq!(rows, db.borrow().length() / (dc * row));
            for r in 0..rows {
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        sp.add(r * sc * row),
                        dp.add(r * dc * row),
                        nk * row,
                    );
                }
            }
        }
        {
            let mut st = dst.full_sketch_valid.borrow_mut();
            st.epoch = st.epoch.wrapping_add(1);
            st.committed_valid.fill(0);
            st.encoded_valid.fill(0);
        }
        src.with_cs_buf(|sb, soff, slen| {
            dst.with_cs_buf(|db, doff, dlen| {
                assert_eq!(slen, dlen);
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        (sb.contents().as_ptr() as *const u8).add(soff),
                        (db.contents().as_ptr() as *mut u8).add(doff),
                        slen,
                    );
                }
            })
        });
    }
    /// dev, the poisoned-pool gate (`src/poolgate.rs`): raw CPU views of a layer-2 lane's cache:
    /// its window buffer and its full buffer.
    ///
    /// # Safety
    /// Returned pointers are valid only until `lane`'s next `reserve` / `tier_*` reallocation, and the
    /// caller must ensure nothing is in flight on the GPU while reading or writing through them.
    pub unsafe fn lane_regions(&self, lane: &Lane) -> [(*mut u8, usize); 2] {
        let r = |b: &Buf| (b.contents().as_ptr() as *mut u8, b.length());
        [r(&lane.kv_swa.borrow()), r(&lane.kv_full.borrow())]
    }
    /// GPU memory the device has allocated (bytes) and the working set it recommends
    pub fn gpu_mem(&self) -> (usize, usize) {
        (self.gpu.current_allocated_size(), self.gpu.recommended_max_working_set_size() as usize)
    }
    /// Exact Metal buffer bytes currently allocated for model weights and shared scratch arenas.
    /// Called after `ensure_batch` and before lanes are created; never undercounts Metal's own
    /// reported device allocation.
    pub fn model_and_scratch_bytes(&self) -> u64 {
        let buffers = self
            .w
            .length()
            .saturating_add(self.pb.length())
            .saturating_add(self.ctr.length())
            .saturating_add(self.act.borrow().length())
            .saturating_add(self.lg_weak.borrow().as_ref().map_or(0, |b| b.length()))
            .saturating_add(self.packed_expert_bytes());
        buffers.max(self.gpu.current_allocated_size()) as u64
    }
    /// Pure worst-case per-lane GPU memory formula at `max_ctx`: full KV + sliding-window KV +
    /// convolution/recurrent state + per-lane token buffer + per-lane decode-batch arena slice.
    pub fn lane_worst_case_bytes_for(
        n_swa: usize,
        n_full: usize,
        max_ctx: usize,
        kvb: usize,
        arena_floats: usize,
    ) -> u64 {
        let head_row = if kvb == crate::blocks::KVB_KV4 as usize {
            crate::blocks::KV4_ROW_BYTES as usize
        } else {
            HD.saturating_mul(kvb)
        };
        let kv_row = 2usize.saturating_mul(NKV).saturating_mul(head_row);
        let swa_kv = n_swa.saturating_mul(max_ctx.min(EXT)).saturating_mul(kv_row);
        let full_kv = n_full.saturating_mul(max_ctx).saturating_mul(kv_row);
        let cs = Self::cs_image_bytes();
        let toks = max_ctx.saturating_add(8).saturating_mul(4);
        let dbatch_arena = arena_floats.saturating_mul(4);
        swa_kv.saturating_add(full_kv).saturating_add(cs).saturating_add(toks).saturating_add(dbatch_arena) as u64
    }
    /// Realistic paged per-lane working reserve for Layer 3 `serve`: KV blocks are paged from
    /// shared `BlockPools` rather than pre-allocated to `max_ctx`, so admission sizes lanes using
    /// `min(max_ctx, 32768)` KV tokens plus full `max_ctx` token/block-table metadata.
    pub fn per_lane_paged_reserve_bytes(&self) -> u64 {
        let n_swa = self.slot_kind.iter().filter(|k| k.0).count();
        let n_full = N_SLOT - n_swa;
        let working_ctx = self.max_ctx.min(32768);
        let kv_row = 2usize.saturating_mul(NKV).saturating_mul(self.kv_row_bytes);
        let swa_kv = n_swa.saturating_mul(working_ctx.min(EXT)).saturating_mul(kv_row) as u64;
        let full_kv = n_full.saturating_mul(working_ctx).saturating_mul(kv_row) as u64;
        let non_kv = Self::serve_non_kv_bytes_for(
            1,
            self.max_ctx,
            self.ar.total as usize,
            self.vocab_pad(),
            self.loopcd_omega.get() > 0.0,
        );
        swa_kv.saturating_add(full_kv).saturating_add(non_kv)
    }
    /// Pure non-KV GPU allocation required by `lanes` Layer 3 `serve` lanes after `ensure_batch`:
    /// decode-batch arena slice + shared decode descriptors, `BlockedSlab` (`cs_buf` + `bt_buf`),
    /// per-lane `toks` (+ stub buffers), and `lg_weak` when LoopCD is enabled.
    pub fn serve_non_kv_bytes_for(
        lanes: usize,
        max_ctx: usize,
        arena_floats: usize,
        vocab_padded: usize,
        loopcd_enabled: bool,
    ) -> u64 {
        let n = lanes.max(1);
        let dbatch_bytes =
            n.saturating_mul(arena_floats).saturating_add(decode_batch_extra_floats(n, max_ctx)).saturating_mul(4) as u64;
        let blocks = max_ctx.div_ceil(crate::blocks::BLOCK).max(1);
        let slab_cs = (n as u64).saturating_mul(Self::cs_image_bytes() as u64);
        let slab_bt = (n as u64).saturating_mul(blocks as u64).saturating_mul(16);
        let toks_and_stubs = (n as u64).saturating_mul((max_ctx.saturating_add(8).saturating_mul(4) + 32) as u64);
        let loopcd_bytes =
            if loopcd_enabled { (n as u64).saturating_mul(vocab_padded as u64).saturating_mul(4) } else { 0 };
        dbatch_bytes
            .saturating_add(slab_cs)
            .saturating_add(slab_bt)
            .saturating_add(toks_and_stubs)
            .saturating_add(loopcd_bytes)
    }
    /// Non-KV GPU bytes consumed by `lanes` Layer 3 `serve` lanes beyond `model_and_scratch_bytes()`.
    pub fn serve_non_kv_bytes(&self, lanes: usize) -> u64 {
        Self::serve_non_kv_bytes_for(
            lanes,
            self.max_ctx,
            self.ar.total as usize,
            self.vocab_pad(),
            self.loopcd_omega.get() > 0.0,
        )
    }
    /// Deterministic 64-bit GGUF identity fingerprint of this loaded model.
    /// With `INK_LORA`, the adapter's identity is mixed in: no cache made without it (or with another) is reused.
    pub fn model_fingerprint(&self) -> u64 {
        match self.lora.default_fingerprint() {
            0 => self.g.fingerprint_u64(),
            f => self.g.fingerprint_u64() ^ f.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(17),
        }
    }

    /// Whether Metal 4 MPP kernels will be compiled for `(no_mpp_flag, tuning_use_mpp)` under the active env.
    pub fn effective_use_mpp_for_tuning(no_mpp_flag: bool, tuning_use_mpp: bool) -> bool {
        let env = fast_paths::EnvFlags::from_process();
        fast_paths::mpp_gate(no_mpp_flag, env.disable_mpp, env.no_tensor, tuning_use_mpp).is_on()
    }

    /// Whether Metal 4 MPP kernels will be compiled on this machine for `no_mpp_flag`.
    pub fn effective_use_mpp(no_mpp_flag: bool) -> bool {
        let (chip, mem) = crate::tuning::this_machine();
        let tuning = crate::tuning::select(&chip, mem);
        Self::effective_use_mpp_for_tuning(no_mpp_flag, tuning.use_mpp)
    }

    /// Resolve effective `hgemm` precision from `(use_mpp, no_hgemm_env, layout_ok)`, including the
    /// `model.rs` accumulator-layout fallback (`layout_ok == false` -> `hgemm = false`).
    #[inline]
    pub const fn resolve_effective_hgemm(use_mpp: bool, no_hgemm_env: bool, layout_ok: bool) -> bool {
        fast_paths::hgemm_gate(use_mpp, no_hgemm_env, layout_ok).is_on()
    }

    /// Pure classifier mapping post-init `(use_mpp, hgemm, exact, no_tc_attn)` to [`PrefillArithMode`].
    /// Every cache format (`FP16`, `KV4`, `KV8`) takes the same prefill attention family (`MppHalfTensorCore`
    /// by default, rotating any legacy scalar-KV8 spill).
    #[inline]
    pub const fn prefill_arith_mode_from_parts(
        use_mpp: bool,
        hgemm: bool,
        exact: bool,
        no_tc_attn: bool,
    ) -> crate::blocks::PrefillArithMode {
        let eff_hgemm = use_mpp && hgemm;
        let tc_attn = prefill_tc_attn(eff_hgemm, exact, no_tc_attn);
        crate::blocks::PrefillArithMode::from_effective_engine(use_mpp, eff_hgemm, tc_attn)
    }

    /// Effective prefill backend, GEMM precision, and attention arithmetic active on this `Engine`
    /// (evaluated after `into_engine_mode` and any `layout_ok()` fallback).
    pub fn prefill_arith_mode(&self) -> crate::blocks::PrefillArithMode {
        Self::prefill_arith_mode_from_parts(
            self.use_mpp,
            self.hgemm,
            self.exact,
            switches::env("INK_NO_TC_ATTN"),
        )
    }

    /// Persisted spill/cartridge model fingerprint combining the GGUF fingerprint with the active [`PrefillArithMode`].
    pub fn persisted_model_fingerprint(&self) -> u64 {
        let fp = self.prefill_arith_mode().persisted_model_fingerprint(self.model_fingerprint());
        let strength = hidden_strength();
        if self.exact || strength == 0.0 {
            fp
        } else {
            // Hidden guidance changes the coda KV written for a prompt.
            fp ^ u64::from(strength.to_bits()).wrapping_mul(0xD6E8_FEB8_6659_FD93)
        }
    }
    /// Minimum `(window_slots, full_slots)` required for `serve` to hold one full request at
    /// `max_ctx` without degrading below `--ctx` or failing sliding-window rollover.
    pub fn serve_pool_floor_counts(chunk: usize, max_ctx: usize) -> (usize, usize) {
        use crate::blocks::{span_bound, BLOCK, WINDOW};
        let eff_ctx = max_ctx.max(BLOCK);
        let min_full = eff_ctx.div_ceil(BLOCK).max(1);
        let min_win =
            if eff_ctx <= WINDOW { min_full } else { span_bound(chunk.min(eff_ctx)).max((WINDOW / BLOCK) + 2).max(32) };
        (min_win, min_full)
    }
    /// Checked Layer 3 block-pool sizing for `serve`: returns `Err` when `kv_budget_bytes` (or
    /// `max_slab_bytes`) cannot hold the single-request hard floor `(min_win, min_full)` for
    /// `(chunk, max_ctx)`. When `Ok((n_window, n_full))` is returned, `n_window >= min_win`,
    /// `n_full >= min_full`, and total pool bytes never exceed `kv_budget_bytes`.
    #[cfg(test)]
    pub fn checked_serve_block_pool_counts(
        kv_budget_bytes: u64,
        kvb: u32,
        chunk: usize,
        max_ctx: usize,
        max_lanes: usize,
        max_slab_bytes: u64,
    ) -> Result<(usize, usize), String> {
        Self::checked_serve_block_pool_counts_with_window_pct(
            kv_budget_bytes,
            kvb,
            chunk,
            max_ctx,
            max_lanes,
            max_slab_bytes,
            15,
        )
    }

    /// Effective GPU bytes per `BlockKind::Full` pool slot across `Fp16` (`kvb=2`), `Kv8` (`kvb=1`),
    /// and `Kv4` (`kvb=66`): exact `full_stride` when `--sparse-topk` is disabled (`false`), or
    /// `full_stride + FULL_SKETCH_BYTES` (`+17,408 B`) when enabled (`true`).
    pub fn effective_full_slot_bytes(kvb: u32, sparse_enabled: bool) -> Result<u64, String> {
        let mode = crate::blocks::KvMode::from_kvb_tag(kvb).map_err(|_| format!("invalid kvb {kvb}"))?;
        let full_stride = mode.stride_bytes(crate::blocks::BlockKind::Full);
        Ok(if sparse_enabled {
            full_stride.saturating_add(crate::blocks::FULL_SKETCH_BYTES as u64)
        } else {
            full_stride
        })
    }

    /// Checked Layer 3 block-pool sizing parameterized by target sliding-window budget share (`kv_window_pct` in `1..=99`; tuning files allow `1..=45`, `INK_KV_WINDOW_PCT` up to 99).
    #[cfg(test)]
    pub fn checked_serve_block_pool_counts_with_window_pct(
        kv_budget_bytes: u64,
        kvb: u32,
        chunk: usize,
        max_ctx: usize,
        max_lanes: usize,
        max_slab_bytes: u64,
        kv_window_pct: u64,
    ) -> Result<(usize, usize), String> {
        Self::checked_serve_block_pool_counts_for(
            kv_budget_bytes,
            kvb,
            chunk,
            max_ctx,
            max_lanes,
            max_slab_bytes,
            kv_window_pct,
            false,
        )
    }

    #[cfg(test)]
    pub fn checked_serve_block_pool_counts_for_mode(
        kv_budget_bytes: u64,
        mode: crate::blocks::KvMode,
        chunk: usize,
        max_ctx: usize,
        max_lanes: usize,
        max_slab_bytes: u64,
        kv_window_pct: u64,
    ) -> Result<(usize, usize), String> {
        Self::checked_serve_block_pool_counts_for(
            kv_budget_bytes,
            mode.kvb_tag(),
            chunk,
            max_ctx,
            max_lanes,
            max_slab_bytes,
            kv_window_pct,
            false,
        )
    }

    /// Checked Layer 3 block-pool sizing accounting for `effective_full_slot_bytes(kvb, sparse_enabled)`
    /// across `Fp16`, `Kv8`, and `Kv4`, so default (`sparse_enabled = false`) matches `main` identically
    /// (`0` sketch bytes), while `--sparse-topk` (`sparse_enabled = true`) guarantees `Full` pool + sketch
    /// buffer never exceed `kv_budget_bytes`.
    #[allow(clippy::too_many_arguments)]
    pub fn checked_serve_block_pool_counts_for(
        kv_budget_bytes: u64,
        kvb: u32,
        chunk: usize,
        max_ctx: usize,
        max_lanes: usize,
        max_slab_bytes: u64,
        kv_window_pct: u64,
        sparse_enabled: bool,
    ) -> Result<(usize, usize), String> {
        use crate::blocks::{span_bound, BlockKind, KvMode, FULL_SKETCH_BYTES, MAX_SLABS};
        let mode = KvMode::from_kvb_tag(kvb).map_err(|_| format!("invalid kvb {kvb}"))?;
        let kvb_tag = mode.kvb_tag();
        let win_pct = kv_window_pct.clamp(1, 99);
        let win_stride = mode.stride_bytes(BlockKind::Window);
        let full_raw_stride = mode.stride_bytes(BlockKind::Full);
        let full_slot_bytes = Self::effective_full_slot_bytes(kvb, sparse_enabled)?;
        let (min_win, min_full) = Self::serve_pool_floor_counts(chunk, max_ctx);
        let min_win_bytes = (min_win as u64).saturating_mul(win_stride);
        let min_full_bytes = (min_full as u64).saturating_mul(full_slot_bytes);
        let min_total_bytes = min_win_bytes.saturating_add(min_full_bytes);
        if kv_budget_bytes < min_total_bytes {
            let mib = |b: u64| b as f64 / (1024.0 * 1024.0);
            return Err(format!(
                "insufficient Metal K/V pool budget for --ctx {max_ctx} (kvb={kvb_tag}): {:.1} MiB available, need at least {:.1} MiB for the single-request pool floor ({min_win} window + {min_full} full blocks); lower --ctx or pass --kv8 / --kv4",
                mib(kv_budget_bytes),
                mib(min_total_bytes),
            ));
        }
        let max_win_slab = MAX_SLABS.saturating_mul((max_slab_bytes / win_stride) as usize);
        let mut max_full_slab = MAX_SLABS.saturating_mul((max_slab_bytes / full_raw_stride) as usize);
        if sparse_enabled {
            max_full_slab = max_full_slab.min((max_slab_bytes / (FULL_SKETCH_BYTES as u64)) as usize);
        }
        if max_win_slab < min_win || max_full_slab < min_full {
            return Err(format!(
                "Metal maxBufferLength ({max_slab_bytes} B) cannot hold the serve pool floor ({min_win} window + {min_full} full blocks)"
            ));
        }
        let max_win_preserving_full = ((kv_budget_bytes.saturating_sub(min_full_bytes)) / win_stride) as usize;
        let win_upper = max_win_preserving_full.min(max_win_slab);
        let lanes = max_lanes.max(1);
        let target_win = ((kv_budget_bytes.saturating_mul(win_pct) / 100) / win_stride) as usize;
        let desired_min_win = lanes.saturating_mul(span_bound(chunk.min(max_ctx.max(64)))).saturating_add(256);
        let budget_win_cap = ((kv_budget_bytes.saturating_mul(45) / 100) / win_stride) as usize;
        let floor_win = desired_min_win.min(budget_win_cap.max(min_win));
        let n_window = target_win.max(floor_win).clamp(min_win, win_upper);
        let win_bytes = (n_window as u64).saturating_mul(win_stride);
        let rem_bytes = kv_budget_bytes.saturating_sub(win_bytes);
        let n_full = ((rem_bytes / full_slot_bytes) as usize).clamp(min_full, max_full_slab);
        Ok((n_window, n_full))
    }
    /// Pure Layer 3 block-pool sizing from `kv_budget_bytes`: allocates ~15% to `Window` slots
    /// and ~85% to `Full` slots while ensuring at least `max_lanes * span_bound(chunk) + 256`
    /// window slots when budget permits (capped to 45% of `kv_budget_bytes` so `Full` is never starved,
    /// with a hard floor of `span_bound(chunk)`), bounded by `MAX_SLABS` per kind.
    #[cfg(test)]
    pub fn serve_block_pool_counts(
        kv_budget_bytes: u64,
        kvb: u32,
        chunk: usize,
        max_lanes: usize,
        max_slab_bytes: u64,
    ) -> (usize, usize) {
        use crate::blocks::{span_bound, BlockKind, KvMode, MAX_SLABS};
        let mode = KvMode::from_kvb_tag(kvb).expect("valid kvb");
        let win_stride = mode.stride_bytes(BlockKind::Window);
        let full_stride = mode.stride_bytes(BlockKind::Full);
        let max_win_slab = MAX_SLABS.saturating_mul((max_slab_bytes / win_stride) as usize).max(1);
        let max_full_slab = MAX_SLABS.saturating_mul((max_slab_bytes / full_stride) as usize).max(1);
        let total_win_cap = ((kv_budget_bytes / win_stride) as usize).max(1);
        let lanes = max_lanes.max(1);
        let target_win = ((kv_budget_bytes.saturating_mul(15) / 100) / win_stride) as usize;
        let desired_min_win = lanes.saturating_mul(span_bound(chunk)).saturating_add(256);
        let hard_min_win = span_bound(chunk).max(32);
        let budget_win_cap = ((kv_budget_bytes.saturating_mul(45) / 100) / win_stride) as usize;
        let floor_win = desired_min_win.min(budget_win_cap.max(hard_min_win));
        let n_window = target_win.max(floor_win).clamp(1, total_win_cap.min(max_win_slab));
        let win_bytes = (n_window as u64).saturating_mul(win_stride);
        let rem_bytes = kv_budget_bytes.saturating_sub(win_bytes);
        let n_full = ((rem_bytes / full_stride) as usize).clamp(1, max_full_slab);
        (n_window, n_full)
    }
    /// Bound `kv_budget_bytes` to what `max_lanes` at `max_ctx` can usefully address (including
    /// retained prefix checkpoints), so small-context servers (such as `tests/serve.sh` at
    /// `-c 6144 --lanes 1..4`) allocate a few GiB rather than wiring the entire machine's working
    /// set, while production `-c 65536..131072` servers still use the full `kv_budget_bytes`.
    #[cfg(test)]
    pub fn capped_serve_kv_budget(
        kv_budget_bytes: u64,
        kvb: u32,
        chunk: usize,
        max_ctx: usize,
        max_lanes: usize,
    ) -> u64 {
        Self::capped_serve_kv_budget_for(kv_budget_bytes, kvb, chunk, max_ctx, max_lanes, false)
    }

    /// Bound `kv_budget_bytes` to useful `Window` + `Full` (+ sketch when `sparse_enabled`) bytes.
    pub fn capped_serve_kv_budget_for(
        kv_budget_bytes: u64,
        kvb: u32,
        chunk: usize,
        max_ctx: usize,
        max_lanes: usize,
        sparse_enabled: bool,
    ) -> u64 {
        use crate::blocks::{span_bound, BlockKind, KvMode, BLOCK, WINDOW};
        let mode = KvMode::from_kvb_tag(kvb).expect("valid kvb");
        let win_stride = mode.stride_bytes(BlockKind::Window);
        let full_slot_bytes = Self::effective_full_slot_bytes(kvb, sparse_enabled).expect("valid kvb");
        let lanes = max_lanes.max(1) as u64;
        let blocks_per_lane = max_ctx.div_ceil(BLOCK).max(1) as u64;
        let win_per_lane = ((WINDOW / BLOCK) + 2) as u64;
        let active_span_win = span_bound(chunk.min(max_ctx.max(BLOCK))) as u64;
        let useful_win =
            lanes.saturating_mul(win_per_lane).saturating_mul(2).saturating_add(active_span_win).saturating_add(32);
        let useful_full = lanes.saturating_mul(blocks_per_lane).saturating_mul(2).saturating_add(64);
        let useful_bytes =
            useful_win.saturating_mul(win_stride).saturating_add(useful_full.saturating_mul(full_slot_bytes));
        kv_budget_bytes.min(useful_bytes)
    }
    /// Checked Layer 3 block-pool sizing under an explicit `INK_KV_POOL_BYTES` byte cap,
    /// sizing `(n_window, n_full)` independently of `lanes × -c` while unlocking sliding-window
    /// rollover whenever `kv_budget_bytes` holds at least `(WINDOW / BLOCK) + 2` block pairs.
    #[allow(clippy::too_many_arguments)]
    pub fn checked_capped_serve_block_pool_counts_for(
        kv_budget_bytes: u64,
        kvb: u32,
        chunk: usize,
        max_ctx: usize,
        max_lanes: usize,
        max_slab_bytes: u64,
        kv_window_pct: u64,
        sparse_enabled: bool,
    ) -> Result<(usize, usize), String> {
        use crate::blocks::{span_bound, BlockKind, KvMode, BLOCK, FULL_SKETCH_BYTES, MAX_SLABS, MIN_ROLLOVER_WINDOW_SLOTS};
        let mode = KvMode::from_kvb_tag(kvb).map_err(|_| format!("invalid kvb {kvb}"))?;
        let kvb_tag = mode.kvb_tag();
        let win_pct = kv_window_pct.clamp(1, 99);
        let win_stride = mode.stride_bytes(BlockKind::Window);
        let full_raw_stride = mode.stride_bytes(BlockKind::Full);
        let full_slot_bytes = Self::effective_full_slot_bytes(kvb, sparse_enabled)?;
        let min_pair_bytes = win_stride.saturating_add(full_slot_bytes);
        if kv_budget_bytes < min_pair_bytes {
            let mib = |b: u64| b as f64 / (1024.0 * 1024.0);
            return Err(format!(
                "insufficient Metal K/V pool budget for INK_KV_POOL_BYTES (kvb={kvb_tag}): {:.1} MiB available, need at least {:.1} MiB for 1 window + 1 full block",
                mib(kv_budget_bytes),
                mib(min_pair_bytes),
            ));
        }
        let max_win_slab = MAX_SLABS.saturating_mul((max_slab_bytes / win_stride) as usize);
        let mut max_full_slab = MAX_SLABS.saturating_mul((max_slab_bytes / full_raw_stride) as usize);
        if sparse_enabled {
            max_full_slab = max_full_slab.min((max_slab_bytes / (FULL_SKETCH_BYTES as u64)) as usize);
        }
        if max_win_slab < 1 || max_full_slab < 1 {
            return Err(format!(
                "Metal maxBufferLength ({max_slab_bytes} B) cannot hold 1 window + 1 full block"
            ));
        }
        let sliding_win_floor = MIN_ROLLOVER_WINDOW_SLOTS;
        let sliding_threshold_bytes = (sliding_win_floor as u64).saturating_mul(min_pair_bytes);
        let (n_window, n_full) = if kv_budget_bytes < sliding_threshold_bytes || max_win_slab < sliding_win_floor {
            let pairs = ((kv_budget_bytes / min_pair_bytes) as usize)
                .max(1)
                .min(max_win_slab)
                .min(max_full_slab);
            (pairs, pairs)
        } else {
            let min_win = sliding_win_floor.min(max_win_slab);
            let min_full = sliding_win_floor.min(max_full_slab);
            let min_full_bytes = (min_full as u64).saturating_mul(full_slot_bytes);
            let max_win_preserving_full =
                ((kv_budget_bytes.saturating_sub(min_full_bytes)) / win_stride) as usize;
            let win_upper = max_win_preserving_full.min(max_win_slab);
            let lanes = max_lanes.max(1);
            let target_win = ((kv_budget_bytes.saturating_mul(win_pct) / 100) / win_stride) as usize;
            let active_span_win = span_bound(chunk.min(max_ctx.max(BLOCK)));
            let desired_min_win = lanes
                .saturating_mul(sliding_win_floor)
                .saturating_add(active_span_win)
                .saturating_add(256);
            let budget_win_cap = ((kv_budget_bytes.saturating_mul(45) / 100) / win_stride) as usize;
            let floor_win = desired_min_win.min(budget_win_cap.max(min_win));
            let n_win = target_win.max(floor_win).clamp(min_win, win_upper);
            let win_bytes = (n_win as u64).saturating_mul(win_stride);
            let rem_bytes = kv_budget_bytes.saturating_sub(win_bytes);
            let n_fl = ((rem_bytes / full_slot_bytes) as usize).clamp(1, max_full_slab);
            (n_win, n_fl)
        };
        Ok((n_window, n_full))
    }

    /// Plan `(n_window, n_full)` Layer 3 `BlockPools` slot counts for `serve`.
    #[allow(clippy::too_many_arguments)]
    pub fn plan_serve_block_pools_for(
        kv_budget_bytes: u64,
        kvb: u32,
        chunk: usize,
        max_ctx: usize,
        max_lanes: usize,
        max_slab_bytes: u64,
        kv_window_pct: u64,
        sparse_enabled: bool,
        explicit_pool_cap: bool,
    ) -> Result<(usize, usize), String> {
        if explicit_pool_cap {
            Self::checked_capped_serve_block_pool_counts_for(
                kv_budget_bytes,
                kvb,
                chunk,
                max_ctx,
                max_lanes,
                max_slab_bytes,
                kv_window_pct,
                sparse_enabled,
            )
        } else {
            let capped_budget = Self::capped_serve_kv_budget_for(
                kv_budget_bytes,
                kvb,
                chunk,
                max_ctx,
                max_lanes,
                sparse_enabled,
            );
            Self::checked_serve_block_pool_counts_for(
                capped_budget,
                kvb,
                chunk,
                max_ctx,
                max_lanes,
                max_slab_bytes,
                kv_window_pct,
                sparse_enabled,
            )
        }
    }

    /// Size and allocate GPU Layer 3 `BlockPools` for `serve` from `kv_budget_bytes` and `max_lanes`,
    /// returning `Err` if `kv_budget_bytes` cannot satisfy the single-request pool floor.
    pub fn try_init_serve_block_pools(&self, kv_budget_bytes: u64, max_lanes: usize) -> Result<(usize, usize), String> {
        self.try_init_serve_block_pools_with_cap(kv_budget_bytes, max_lanes, false)
    }

    /// Size and allocate GPU Layer 3 `BlockPools` for `serve`, optionally using an explicit
    /// `INK_KV_POOL_BYTES` cap independent of `lanes × -c`.
    pub fn try_init_serve_block_pools_with_cap(
        &self,
        kv_budget_bytes: u64,
        max_lanes: usize,
        explicit_pool_cap: bool,
    ) -> Result<(usize, usize), String> {
        let mode = self.kv_mode();
        let sparse_enabled = self.sparse_topk().is_some();
        self.discard_pending_sketch_updates();
        if let Ok(spec) = std::env::var("INKY_TEST_POOL_SLOTS") {
            if let Some((w_str, f_str)) = spec.trim().split_once(',') {
                if let (Ok(nw), Ok(nf)) = (w_str.trim().parse::<usize>(), f_str.trim().parse::<usize>()) {
                    if nw >= 1 && nf >= 1 {
                        let pools = crate::blocks::BlockPools::gpu_mode_with_sketches(
                            &self.gpu.dev,
                            nw,
                            nf,
                            mode,
                            sparse_enabled,
                        );
                        *self.block_pool.borrow_mut() = pools;
                        return Ok((nw, nf));
                    }
                }
            }
        }
        let max_slab = self.gpu.dev.maxBufferLength() as u64;
        let (n_window, n_full) = Self::plan_serve_block_pools_for(
            kv_budget_bytes,
            mode.kvb_tag(),
            self.chunk,
            self.max_ctx,
            max_lanes,
            max_slab,
            self.kv_window_pct,
            sparse_enabled,
            explicit_pool_cap,
        )?;
        let pools = crate::blocks::BlockPools::gpu_mode_with_sketches(
            &self.gpu.dev,
            n_window,
            n_full,
            mode,
            sparse_enabled,
        );
        *self.block_pool.borrow_mut() = pools;
        Ok((n_window, n_full))
    }
    /// Size and allocate GPU Layer 3 `BlockPools` for `serve` from `kv_budget_bytes` and `max_lanes`.
    /// Returns `(n_window, n_full)`.
    #[cfg(test)]
    pub fn init_serve_block_pools(&self, kv_budget_bytes: u64, max_lanes: usize) -> (usize, usize) {
        self.try_init_serve_block_pools(kv_budget_bytes, max_lanes)
            .expect("insufficient Metal K/V pool budget for serve block pools")
    }
    /// Allocate exact `(n_window, n_full)` GPU Layer 3 `BlockPools` (used by `poolgate`'s poisoned-slot `ServeBlockCache` gate).
    pub fn init_block_pools_exact(&self, n_window: usize, n_full: usize) {
        self.discard_pending_sketch_updates();
        let pools = crate::blocks::BlockPools::gpu_mode_with_sketches(
            &self.gpu.dev,
            n_window.max(1),
            n_full.max(1),
            self.kv_mode(),
            self.sparse_topk().is_some(),
        );
        *self.block_pool.borrow_mut() = pools;
    }
    /// dev: a copy of the decode arena words `[0, ar.total)` of the activation buffer (`check`'s `INK_CHECK_STOP`)
    pub fn decode_arena_words(&self) -> Vec<u32> {
        self.borrow_act_slice::<u32>(0, self.ar.total as usize, "Engine::decode_arena_words").to_vec()
    }
    fn borrow_act_slice<T>(&self, off_elems: usize, len_elems: usize, who: &str) -> std::cell::Ref<'_, [T]> {
        borrow_buf_slice(&self.act, off_elems, len_elems, who)
    }
    /// Vocabulary row `i` in `b.lg` from the last step that wrote it, tied to an active `RefCell` borrow
    /// of `self.act` so `ensure_batch` / `release_batch` / `ensure_dbatch` cannot reallocate `act` while held.
    /// A prefill with several spans stores one row per span, so `i` is the span. A verify span stores
    /// `1 + k` rows, so `i` is the position in that span (span `s`, position `r`, at `s * (1 + k) + r`).
    pub fn span_logits(&self, i: usize) -> std::cell::Ref<'_, [f32]> {
        let b = self.ba.get();
        assert!(i < b.lg_rows as usize, "span_logits: row {i} but b.lg has {} rows", b.lg_rows);
        let off = (b.lg as usize)
            .checked_add(i.checked_mul(self.vocab_pad()).expect("span_logits row stride overflow"))
            .expect("span_logits offset overflow");
        self.borrow_act_slice(off, self.n_vocab, "Engine::span_logits")
    }
    /// Exact byte size required for `n_rows` weak-pass logits rows (`z_1`) in LoopCD.
    pub fn loopcd_weak_bytes_for(n_rows: usize, vocab_pad: usize) -> usize {
        n_rows
            .max(1)
            .checked_mul(vocab_pad)
            .and_then(|elems| elems.checked_mul(std::mem::size_of::<f32>()))
            .expect("lg_weak byte size fits usize")
    }
    /// Pre-allocate the LoopCD weak-logits buffer (`lg_weak`) up front for up to `n_rows` concurrent lanes
    /// so [`Engine::model_and_scratch_bytes`] includes it before sizing `BlockPools` and decode never
    /// allocates lazily mid-serve. Nothing may be in flight on the GPU.
    pub fn reserve_loopcd_weak(&self, n_rows: usize) {
        let need_bytes = Self::loopcd_weak_bytes_for(n_rows, self.vocab_pad());
        let mut slot = self.lg_weak.borrow_mut();
        if slot.as_ref().is_none_or(|b| b.length() < need_bytes) {
            *slot = Some(self.gpu.buffer(need_bytes));
        }
    }
    /// Configure maximum adaptive LoopCD-Logits contrast weight (`0.0` disables LoopCD).
    /// When `omega > 0.0`, reserves single-stream `lg_weak` up front immediately.
    pub fn set_loopcd_omega(&self, omega: f32) {
        assert!(omega.is_finite() && (0.0..=4.0).contains(&omega), "loopcd_omega must be finite in [0, 4]");
        self.loopcd_omega.set(omega);
        if omega > 0.0 {
            self.reserve_loopcd_weak(1);
        }
    }
    /// Never let the GPU samplers draw `tok` (`<|endoftext|>`), as [`crate::sampler::Sampler::with_never`] does on
    /// the CPU.
    pub fn set_never_token(&self, tok: Option<u32>) {
        self.never_tok.set(tok.unwrap_or(u32::MAX));
    }
    /// The token [`Self::set_never_token`] masks, if any.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn never_token(&self) -> Option<u32> {
        Some(self.never_tok.get()).filter(|&t| t != u32::MAX)
    }
    /// Current default adaptive LoopCD-Logits contrast weight (`0.0` = disabled).
    pub fn loopcd_omega(&self) -> f32 {
        self.loopcd_omega.get()
    }
    /// Configure opt-in far-key pruning budget on full-attention passes (`None` = exact unpruned default).
    pub fn set_full_attn_budget(&self, budget: Option<usize>) {
        if let Some(b) = budget {
            assert!(b >= FULL_ATTN_MIN_BUDGET, "full_attn_budget must be >= {FULL_ATTN_MIN_BUDGET}");
            assert!(
                self.sparse_topk.get().is_none(),
                "--full-attn-budget cannot be combined with --sparse-topk"
            );
        }
        self.full_attn_budget.set(budget);
    }
    /// Current opt-in full-attention key budget (`None` = exact unpruned default).
    pub fn full_attn_budget(&self) -> Option<usize> {
        self.full_attn_budget.get()
    }
    /// Snapshot of every engine setting that governs decode-vs-prefill arithmetic parity.
    pub fn arith_knobs(&self) -> ArithKnobs {
        ArithKnobs {
            use_mpp: self.use_mpp,
            tensor: self.tensor,
            hgemm: self.hgemm,
            sep_comb: self.sep_comb,
            sep_topk: self.sep_topk,
            tail: self.tail.get(),
            kv4: self.kv4,
            kv8: self.kv8,
            pruned: self.full_attn_budget().is_some(),
            sparse_topk: self.sparse_topk(),
            sparse_anchors: self.sparse_anchors(),
            sparse_min_ctx: self.sparse_min_ctx(),
            no_grp_dec: self.no_grp_dec.get(),
            no_grp_moe: self.no_grp_moe.get(),
            split_attn: split_attn(self.hgemm, self.exact, self.kv4, env_value),
            tc_dec: tc_dec_attn(self.hgemm, self.exact, self.kv4, env_value),
            env_override: arith_env_override(env_value),
        }
    }
    /// Exclusive upper bound on decode position `pos` where a decode step writes the exact same K/V
    /// and convolution bits as a prefill row (`0` = never, `usize::MAX` = all positions).
    ///
    /// In the default mode this returns `0`: prefill attention runs on the tensor cores, and decode attention runs on
    /// the tensor-core decode kernels (`ArithKnobs::tc_dec`, the default) or, under `INK_TC_ATTN_DEC=0`, on the
    /// simdgroup kernels (`ArithKnobs::split_attn`); no whole-step gate shows either writes prefill's bits. With
    /// `--exact` (16-bit cache, prefill attention on the decode kernels, no sparse retrieval) it returns
    /// `usize::MAX`: every decode position matches prefill bit for bit, which `inky crosspath --exact` gates.
    pub fn decode_kv_exact_ceiling(&self) -> usize {
        self.arith_knobs().decode_exact_ceiling().unwrap_or(usize::MAX)
    }
    /// Whether a decode step at sequence position `pos` writes the exact same K/V and convolution
    /// bits as a prefill row (`pos < self.decode_kv_exact_ceiling()`).
    pub fn decode_kv_matches_prefill_at(&self, pos: usize) -> bool {
        self.arith_knobs().matches_crosspath_at(pos)
    }
    /// Whether every decode step across `0..self.max_ctx` writes the same K/V and convolution bits
    /// as a prefill row (`DecodeExact` in `specs/CacheScheduler.tla`; see `ArithKnobs`).
    ///
    /// Position-aware callers (`seal-reply-kv`, `mixed-steps`, `grammar-fastforward`) should prefer
    /// [`Engine::decode_kv_exact_ceiling`] / [`Engine::decode_kv_matches_prefill_at`] so they stay
    /// enabled below `sparse_min_ctx` in v2.0.0's default configuration while gating off once
    /// sparse decode activates.
    #[allow(dead_code)]
    pub fn decode_kv_matches_prefill(&self) -> bool {
        self.decode_kv_exact_ceiling() >= self.max_ctx
    }
    /// Configure opt-in dynamic `WHT-2bit-sketch` Top-K `Full` block count (`None` = disabled).
    pub fn set_sparse_topk(&self, topk: Option<usize>) {
        if let Some(k) = topk {
            assert!(
                (SPARSE_MIN_TOPK..=SPARSE_MAX_TOPK).contains(&k),
                "sparse_topk must be in {SPARSE_MIN_TOPK}..={SPARSE_MAX_TOPK}"
            );
            assert!(
                self.full_attn_budget.get().is_none(),
                "--sparse-topk cannot be combined with --full-attn-budget"
            );
            self.block_pool
                .borrow_mut()
                .full
                .enable_sketches()
                .expect("enable Layer 3 Full pool sketches");
        }
        self.sparse_topk.set(topk);
    }
    /// Current opt-in dynamic `WHT-2bit-sketch` Top-K `Full` block count (`None` = disabled).
    pub fn sparse_topk(&self) -> Option<usize> {
        self.sparse_topk.get()
    }
    /// Configure pinned prefix `Full` block count when `sparse_topk` is active (`0..=4095`).
    pub fn set_sparse_anchors(&self, anchors: usize) {
        assert!(
            anchors <= SPARSE_MAX_ANCHORS,
            "sparse_anchors must be <= {SPARSE_MAX_ANCHORS}"
        );
        self.sparse_anchors.set(anchors);
    }
    /// Current pinned prefix `Full` block count when `sparse_topk` is active.
    pub fn sparse_anchors(&self) -> usize {
        self.sparse_anchors.get()
    }
    /// Configure minimum sequence length (`pos + 1 > min_ctx`) before `sparse_topk` activates (`0` = immediate).
    pub fn set_sparse_min_ctx(&self, min_ctx: usize) {
        self.sparse_min_ctx.set(min_ctx);
    }
    /// Current minimum sequence length before `sparse_topk` activates (`0` = immediate).
    pub fn sparse_min_ctx(&self) -> usize {
        self.sparse_min_ctx.get()
    }
    #[cfg(test)]
    pub fn set_force_sparse_4k_scorer(&self, force: bool) {
        self.force_sparse_4k_scorer.set(force);
    }
    #[cfg(test)]
    pub fn set_force_sparse_wide_scorer(&self, force: bool) {
        self.force_sparse_wide_scorer.set(force);
    }
    #[inline]
    fn sparse_plan_at(&self, pos: usize) -> SparseDecodePlan {
        sparse_full_decode_plan_with_min_ctx(
            pos,
            self.max_ctx,
            self.sparse_topk(),
            self.sparse_anchors(),
            self.sparse_min_ctx(),
        )
    }
    #[inline]
    fn sparse_scorer_kernel(&self, max_total_blks: usize) -> &'static str {
        select_sparse_scorer_kernel_name(
            max_total_blks,
            self.force_sparse_4k_scorer.get(),
            self.force_sparse_wide_scorer.get(),
        )
    }

    fn stage_pending_sketch_batch(
        &self,
        cb: &CmdBuf,
        paged_updates: Vec<PagedSketchUpd>,
        l2_updates: Vec<L2SketchUpd>,
    ) {
        if paged_updates.is_empty() && l2_updates.is_empty() {
            return;
        }
        self.pending_sketch_batches.borrow_mut().push_back(PendingSketchBatch {
            cb: cb.clone(),
            paged_updates,
            l2_updates,
        });
    }

    fn cmd_sketch_state(cb: &CmdBuf) -> SketchBatchState {
        use objc2_metal::{MTLCommandBuffer, MTLCommandBufferStatus};
        match cb.status() {
            MTLCommandBufferStatus::Completed => SketchBatchState::Completed,
            MTLCommandBufferStatus::Error => SketchBatchState::Failed,
            _ => SketchBatchState::InFlight,
        }
    }

    /// Process staged `sketch_valid_len` batches in strict submission order, committing `Completed`
    /// batches contiguously and immediately bumping `epoch` + rolling back `encoded_valid` on any `Error`.
    pub(crate) fn flush_completed_sketch_updates(&self) {
        if self.pending_sketch_batches.borrow().is_empty() {
            return;
        }
        let mut pending = self.pending_sketch_batches.borrow_mut();
        let mut pools = self.block_pool.borrow_mut();
        drain_ordered_sketch_queue(&mut pools.full, &mut pending, |b| {
            (Self::cmd_sketch_state(&b.cb), &b.paged_updates, &b.l2_updates)
        });
    }

    /// Commit staged `sketch_valid_len` updates up through `cb` in strict submission order after wait succeeded.
    pub fn commit_sketch_updates_for(&self, cb: &CmdBuf) {
        if Self::cmd_sketch_state(cb) != SketchBatchState::Completed {
            return;
        }
        self.flush_completed_sketch_updates();
    }

    /// Discard staged `sketch_valid_len` updates for a failed/aborted command buffer `cb` in strict submission order,
    /// bumping `epoch` and resetting `encoded_valid = committed_valid` so subsequent dependent batches are invalidated.
    pub fn discard_sketch_updates_for(&self, cb: &CmdBuf) {
        let target = objc2::rc::Retained::as_ptr(cb);
        let mut pending = self.pending_sketch_batches.borrow_mut();
        if pending.is_empty() {
            return;
        }
        let mut pools = self.block_pool.borrow_mut();
        drain_ordered_sketch_queue(&mut pools.full, &mut pending, |b| {
            if objc2::rc::Retained::as_ptr(&b.cb) == target {
                (SketchBatchState::Failed, &b.paged_updates, &b.l2_updates)
            } else {
                (Self::cmd_sketch_state(&b.cb), &b.paged_updates, &b.l2_updates)
            }
        });
        // If `cb` sat behind an earlier unresolved `InFlight` batch, still fail and remove `cb` explicitly.
        let mut rest = std::collections::VecDeque::with_capacity(pending.len());
        for b in pending.drain(..) {
            if objc2::rc::Retained::as_ptr(&b.cb) == target {
                fail_sketch_updates(&mut pools.full, &b.paged_updates, &b.l2_updates);
            } else {
                rest.push_back(b);
            }
        }
        *pending = rest;
    }

    /// Discard all staged `sketch_valid_len` updates across in-flight command buffers (e.g. on `fail_step`).
    pub fn discard_pending_sketch_updates(&self) {
        let mut pending = self.pending_sketch_batches.borrow_mut();
        if pending.is_empty() {
            return;
        }
        let mut pools = self.block_pool.borrow_mut();
        while let Some(b) = pending.pop_front() {
            fail_sketch_updates(&mut pools.full, &b.paged_updates, &b.l2_updates);
        }
    }

    /// Wait for `cb` to complete via `wait_completed(cb, stage, pos)`, committing staged `sketch_valid_len`
    /// updates iff the step succeeded (`Ok(())`) and discarding them on failure (`Err(_)`).
    pub fn wait_step(&self, cb: &CmdBuf, stage: &str, pos: usize) -> Result<(), String> {
        match wait_completed(cb, stage, pos) {
            Ok(()) => {
                self.commit_sketch_updates_for(cb);
                Ok(())
            }
            Err(err) => {
                self.discard_sketch_updates_for(cb);
                Err(err)
            }
        }
    }

    /// Current committed Layer 2 `sketch_valid_len` for `blk` on `lane` (`0` = dirty; for unit/GPU test assertions).
    #[cfg(test)]
    pub fn lane_l2_sketch_valid_len(&self, lane: &Lane, blk: usize) -> u8 {
        lane.full_sketch_valid.borrow().committed_valid.get(blk).copied().unwrap_or(0)
    }

    /// Reset and read `l2_catchup_dispatches` counter (for verifying 0 redundant catch-ups during pipelined CLI decode).
    #[cfg(test)]
    pub fn take_l2_catchup_dispatches(&self) -> usize {
        self.l2_catchup_dispatches.replace(0)
    }

    /// Sorted ascending 64-token `Full` block indices selected by `k_score_full_sketch_dec` on the most recent
    /// active sparse decode step for `(task_idx, pass_idx, kv_head)`.
    #[cfg(test)]
    pub fn last_sparse_selected_blocks(&self, task_idx: usize, pass_idx: usize, kv_head: usize) -> Vec<u32> {
        let (n_tasks, pass_sel_stride, sel_u32_base) = self.last_sparse_meta.get();
        assert!(task_idx < n_tasks, "sparse task_idx {task_idx} out of range (n_tasks = {n_tasks})");
        assert!(pass_idx < crate::blocks::FULL_PASSES, "sparse pass_idx {pass_idx} out of range");
        assert!(kv_head < NKV, "sparse kv_head {kv_head} out of range");
        let task_blks = self.last_sparse_task_blks.borrow();
        let (sel_out_base, total_sel_blks) = task_blks[task_idx];
        let borrow = self.sparse_buf.borrow();
        let buf = borrow.as_ref().expect("last_sparse_selected_blocks: sparse_buf not allocated");
        let start = sel_u32_base + pass_idx * pass_sel_stride + sel_out_base + kv_head * total_sel_blks;
        assert!((start + total_sel_blks) * 4 <= buf.length(), "sparse selected-block slice out of bounds");
        unsafe { std::slice::from_raw_parts((buf.contents().as_ptr() as *const u32).add(start), total_sel_blks).to_vec() }
    }
    fn ensure_sparse_buf(&self, need_u32: usize) -> Buf {
        let need_bytes = need_u32.max(64).div_ceil(64) * 256;
        let mut slot = self.sparse_buf.borrow_mut();
        if slot.as_ref().is_none_or(|b| b.length() < need_bytes) {
            *slot = Some(self.gpu.buffer(need_bytes));
        }
        slot.as_ref().unwrap().clone()
    }
    /// The u32 offset in `sparse_buf` (and retained buffer handle) where the Layer 2 sparse step being encoded
    /// into `cb` keeps its task. A slot's last committed reader finishes before the caller rewrites it, and
    /// retaining each slot's `Buf` alongside `cb` keeps unretained Metal buffer references alive across growth
    /// even when an earlier step's command buffer has not yet been committed.
    fn take_l2_sparse_task_slot(&self, cb: Option<&CmdBuf>, need_u32: usize) -> (usize, Buf) {
        let seq = self.l2_sparse_task_seq.get();
        self.l2_sparse_task_seq.set(seq.wrapping_add(1));
        let slot = seq % L2_SPARSE_TASK_SLOTS;
        let need_bytes = need_u32.max(64).div_ceil(64) * 256;
        let grows = self.sparse_buf.borrow().as_ref().is_some_and(|b| b.length() < need_bytes);
        {
            let users = self.l2_sparse_task_users.borrow();
            if grows {
                for (user, _) in users.iter().flatten() {
                    wait_committed_cmdbuf_terminal(user);
                }
            }
            if let Some((user, _)) = &users[slot] {
                wait_committed_cmdbuf_terminal(user);
            }
        }
        let sbuf = self.ensure_sparse_buf(need_u32);
        self.l2_sparse_task_users.borrow_mut()[slot] = cb.map(|c| (c.clone(), sbuf.clone()));
        (slot * L2_SPARSE_TASK_U32, sbuf)
    }
    fn ensure_l2_sketch_buf(&self, lane: &Lane, need_blocks: usize) -> Buf {
        let cap_blocks = need_blocks.max(1).max(self.max_ctx.div_ceil(crate::blocks::BLOCK).max(1));
        let need_bytes = cap_blocks * crate::blocks::FULL_SKETCH_BYTES;
        let mut sk = lane.full_sketch.borrow_mut();
        if sk.as_ref().is_none_or(|b| b.length() < need_bytes) {
            let new_buf = self.gpu.buffer(need_bytes);
            if let Some(old) = sk.as_ref() {
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        old.contents().as_ptr() as *const u8,
                        new_buf.contents().as_ptr() as *mut u8,
                        old.length(),
                    );
                }
            }
            *sk = Some(new_buf);
        }
        let mut st = lane.full_sketch_valid.borrow_mut();
        if st.committed_valid.len() < cap_blocks {
            st.committed_valid.resize(cap_blocks, 0);
        }
        if st.encoded_valid.len() < cap_blocks {
            st.encoded_valid.resize(cap_blocks, 0);
        }
        sk.as_ref().unwrap().clone()
    }
    fn catch_up_l2_sketch(
        &self,
        e: &Enc,
        lane: &Lane,
        pos: usize,
        staged_l2: &mut Vec<L2SketchUpd>,
    ) -> (Buf, u8) {
        let total_blks = (pos / crate::blocks::BLOCK) + 1;
        let cur_blk = pos / crate::blocks::BLOCK;
        let sk_buf = self.ensure_l2_sketch_buf(lane, total_blks);
        let mut lo_dirty = usize::MAX;
        let mut hi_dirty = 0usize;
        let mut cur_blk_valid = 0u8;
        {
            let weak = Rc::downgrade(&lane.full_sketch_valid);
            let mut st = lane.full_sketch_valid.borrow_mut();
            let epoch = st.epoch;
            for (blk, v) in st.encoded_valid.iter_mut().enumerate().take(total_blks) {
                let exp = if blk + 1 < total_blks {
                    crate::blocks::BLOCK as u8
                } else {
                    (pos & (crate::blocks::BLOCK - 1)) as u8
                };
                let eff = if exp > 0 && *v < exp {
                    lo_dirty = lo_dirty.min(blk);
                    hi_dirty = hi_dirty.max(blk);
                    *v = exp;
                    staged_l2.push((weak.clone(), epoch, blk, 0, exp));
                    exp
                } else {
                    *v
                };
                if blk == cur_blk {
                    cur_blk_valid = eff;
                }
            }
        }
        if lo_dirty <= hi_dirty {
            self.l2_catchup_dispatches.set(self.l2_catchup_dispatches.get() + 1);
            let n_blks = (hi_dirty - lo_dirty + 1) as u32;
            let kcap = lane.full_cap.get() as u32;
            e.buf(&lane.kv_full.borrow(), 0, 3);
            e.buf(&sk_buf, 0, 13);
            for pass_idx in 0..crate::blocks::FULL_PASSES as u32 {
                let ba = BuildSketchL2Args {
                    pass_idx,
                    cap: kcap,
                    lo_blk: lo_dirty as u32,
                    n_blks,
                    end_pos: pos as u32,
                    single_sb_pos: 0,
                    use_single_sb: 0,
                    pad0: 0,
                };
                self.go(e, C_KVPREP, "k_build_full_sketch_l2", &ba, (n_blks as usize, NKV, 1), 128);
            }
        }
        (sk_buf, cur_blk_valid)
    }
    /// True iff output row `span_idx` of the most recent forward step ran `k_loopcd_blend` (`omega > 0.0`).
    pub fn span_loopcd(&self, span_idx: usize) -> bool {
        span_idx < u128::BITS as usize && (self.guided_logit_rows.get() & (1u128 << span_idx)) != 0
    }
    /// The sampler applies the model softcap only to raw rows of the last forward step.
    pub fn effective_sampler_softcap(&self, row: usize) -> f32 {
        if self.span_loopcd(row) {
            0.0
        } else {
            self.softcap
        }
    }
    /// Alias for [`Engine::effective_sampler_softcap`] used by LoopCD invariance gates.
    pub fn span_effective_sampler_softcap(&self, span_idx: usize) -> f32 {
        self.effective_sampler_softcap(span_idx)
    }
    /// Dry weak-pass vocabulary row `i` (`z_1`) written during the most recent LoopCD decode step.
    pub fn span_weak_logits(&self, i: usize) -> &[f32] {
        let borrow = self.lg_weak.borrow();
        let buf = borrow.as_ref().expect("span_weak_logits: no LoopCD weak pass has run");
        let vp = self.vocab_pad();
        let off = i * vp;
        assert!((off + self.n_vocab) * 4 <= buf.length(), "span_weak_logits: row {i} out of bounds");
        unsafe { std::slice::from_raw_parts((buf.contents().as_ptr() as *const f32).add(off), self.n_vocab) }
    }
    fn expect_lg_weak(&self, n_rows: usize) -> Buf {
        let need_bytes = Self::loopcd_weak_bytes_for(n_rows, self.vocab_pad());
        let slot = self.lg_weak.borrow();
        let buf = slot.as_ref().unwrap_or_else(|| {
            panic!("LoopCD weak-logits buffer not reserved for {n_rows} lanes: call reserve_loopcd_weak / ensure_dbatch / set_loopcd_omega up front")
        });
        assert!(
            buf.length() >= need_bytes,
            "LoopCD weak-logits buffer too small ({} < {need_bytes} bytes for {n_rows} lanes): call reserve_loopcd_weak({n_rows}) up front",
            buf.length()
        );
        buf.clone()
    }
    fn encode_gumbel_at(
        &self,
        cb: &CmdBuf,
        logits_off: u32,
        row: usize,
        lane: &Lane,
        out_index: usize,
        seed: u64,
        pos: usize,
        temp: f32,
        ban_tok: Option<u32>,
    ) {
        assert!(out_index * 4 < lane.toks.length(), "encode_gumbel: out_index {out_index} out of bounds");
        let sa = SampArgs {
            logits_off,
            n: self.n_vocab as u32,
            seed_lo: seed as u32,
            seed_hi: (seed >> 32) as u32,
            pos: pos as u32,
            ban_tok: ban_tok.unwrap_or(u32::MAX),
            never_tok: self.never_tok.get(),
            temp,
            softcap: self.effective_sampler_softcap(row),
        };
        let nparts = self.n_vocab.div_ceil(1024).min(256) as u32;
        let am = ArgmaxArgs {
            logits_off,
            n: self.n_vocab as u32,
            part_off: self.ar.part,
            nparts,
            out_index: out_index as u32,
            checked: 1,
            never_tok: self.never_tok.get(),
            pad: 0,
        };
        let e = Enc::new(cb);
        self.bind_eng(&e);
        self.bind_lane(&e, lane);
        self.go(&e, C_ARGMAX, "k_gumbel", &sa, (self.n_vocab.div_ceil(256), 1, 1), 256);
        self.go(&e, C_ARGMAX, "k_argmax1", &am, (nparts as usize, 1, 1), 1024);
        self.go(&e, C_ARGMAX, "k_argmax2", &am, (1, 1, 1), 32);
        e.end();
    }
    /// GPU Gumbel-max sampling for a batch span's logits row (`top_k == 0 && top_p >= 1.0`, chadlyb/erisinky):
    /// transforms logits in-place with softcap + Gumbel noise (and optional `ban_tok` mask) and writes the drawn
    /// token ID into `lane.toks[out_index]`.
    pub fn encode_gumbel_span(
        &self,
        cb: &CmdBuf,
        span_idx: usize,
        lane: &Lane,
        out_index: usize,
        seed: u64,
        pos: usize,
        temp: f32,
        ban_tok: Option<u32>,
    ) {
        let b = self.ba.get();
        assert!(span_idx < b.lg_rows as usize, "encode_gumbel_span: row {span_idx} >= {}", b.lg_rows);
        let logits_off = b.lg + (span_idx * self.vocab_pad()) as u32;
        self.encode_gumbel_at(cb, logits_off, span_idx, lane, out_index, seed, pos, temp, ban_tok);
    }
    /// Batched GPU Gumbel-max sampling for multiple batch spans inside a SINGLE `MTLComputeCommandEncoder`:
    /// dispatches all `k_gumbel`s concurrently, one barrier, all `k_argmax1`s concurrently into disjoint
    /// partial slices of `ar.part`, one barrier, then all `k_argmax2`s concurrently into each lane's `toks`.
    /// Bit-identical to calling [`Engine::encode_gumbel_span`] per item; called by `inky serve` batched sampling.
    pub fn encode_gumbel_spans(&self, cb: &CmdBuf, items: &[GumbelSpan<'_>]) {
        if items.is_empty() {
            return;
        }
        let b = self.ba.get();
        let vp = self.vocab_pad();
        let nparts = self.n_vocab.div_ceil(1024).min(256) as u32;
        const PART_STRIDE: usize = 512; // 2 * 256 floats per span partial buffer
        assert!(
            items.len() * PART_STRIDE <= NH * MAX_SPLIT * (HD + 2),
            "encode_gumbel_spans: {} spans exceed ar.part scratch capacity",
            items.len()
        );
        for item in items {
            assert!(item.span_idx < b.lg_rows as usize, "encode_gumbel_spans: row {} >= {}", item.span_idx, b.lg_rows);
            assert!(
                item.out_index * 4 < item.lane.toks.length(),
                "encode_gumbel_spans: out_index {} out of bounds",
                item.out_index
            );
        }
        let e = Enc::new(cb);
        self.bind_eng(&e);
        let gumbel_grid = (self.n_vocab.div_ceil(256), 1, 1);
        for item in items {
            let logits_off = b.lg + (item.span_idx * vp) as u32;
            let sa = SampArgs {
                logits_off,
                n: self.n_vocab as u32,
                seed_lo: item.seed as u32,
                seed_hi: (item.seed >> 32) as u32,
                pos: item.pos as u32,
                ban_tok: item.ban_tok.unwrap_or(u32::MAX),
                never_tok: self.never_tok.get(),
                temp: item.temp,
                softcap: self.effective_sampler_softcap(item.span_idx),
            };
            self.go_nb(&e, C_ARGMAX, "k_gumbel", &sa, gumbel_grid, 256);
        }
        e.barrier();
        for (idx, item) in items.iter().enumerate() {
            let logits_off = b.lg + (item.span_idx * vp) as u32;
            let am = ArgmaxArgs {
                logits_off,
                n: self.n_vocab as u32,
                part_off: self.ar.part + (idx * PART_STRIDE) as u32,
                nparts,
                out_index: item.out_index as u32,
                checked: 1,
                never_tok: self.never_tok.get(),
                pad: 0,
            };
            self.go_nb(&e, C_ARGMAX, "k_argmax1", &am, (nparts as usize, 1, 1), 1024);
        }
        e.barrier();
        for (idx, item) in items.iter().enumerate() {
            let logits_off = b.lg + (item.span_idx * vp) as u32;
            let am = ArgmaxArgs {
                logits_off,
                n: self.n_vocab as u32,
                part_off: self.ar.part + (idx * PART_STRIDE) as u32,
                nparts,
                out_index: item.out_index as u32,
                checked: 1,
                never_tok: self.never_tok.get(),
                pad: 0,
            };
            e.buf(&item.lane.toks, 0, 6);
            self.go_nb(&e, C_ARGMAX, "k_argmax2", &am, (1, 1, 1), 32);
        }
        e.end();
    }

    /// Exact GPU top-[`crate::sampler::TOPK_CAND`] candidates of logits rows `rows` of `b.lg` (raw logits,
    /// `cmp_cand` order) for [`crate::sampler::Sampler::sample_next_from_topk`], in one encoder: every
    /// row's chunk pass concurrently, one barrier, every row's merge. Read with [`Engine::span_topk`].
    pub fn encode_topk_spans(&self, cb: &CmdBuf, rows: &[usize]) {
        self.encode_topk_spans_with_shortlist(cb, rows, 0);
    }

    pub fn encode_topk_spans_with_shortlist(&self, cb: &CmdBuf, rows: &[usize], shortlist: u128) {
        if rows.is_empty() {
            return;
        }
        let b = self.ba.get();
        let vp = self.vocab_pad();
        let nchunks = self.n_vocab.div_ceil(TOPK_CHUNK);
        assert!(nchunks <= 1024, "encode_topk_spans: {nchunks} chunks exceed one merge threadgroup");
        let args = |row: usize| {
            assert!(row < b.lg_rows as usize, "encode_topk_spans: row {row} >= {}", b.lg_rows);
            let base = b.tk as usize + row * topk_row_words(vp);
            TopkCandArgs {
                logits_off: b.lg + (row * vp) as u32,
                n: self.n_vocab as u32,
                nchunks: nchunks as u32,
                part_off: base as u32,
                out_off: (base + nchunks * TOPK_ROW) as u32,
                candidates: if row < 128 && shortlist & (1u128 << row) != 0 {
                    crate::sampler::GREEDY_CAND as u32
                } else {
                    crate::sampler::TOPK_CAND as u32
                },
                pad: [0; 2],
            }
        };
        let e = Enc::new(cb);
        self.bind_eng(&e);
        for &row in rows {
            self.go_nb(&e, C_ARGMAX, "k_topk_cand1", &args(row), (nchunks, 1, 1), 256);
        }
        e.barrier();
        for &row in rows {
            self.go_nb(&e, C_ARGMAX, "k_topk_cand2", &args(row), (1, 1, 1), nchunks.div_ceil(32) * 32);
        }
        e.end();
    }
    /// The `(nonfinite, candidates)` [`Engine::encode_topk_spans`] wrote for logits row `row`.
    pub fn span_topk(&self, row: usize) -> (bool, Vec<(f32, u32)>) {
        self.span_sampling_topk(row).1
    }

    pub fn span_sampling_topk(&self, row: usize) -> (usize, (bool, Vec<(f32, u32)>)) {
        let b = self.ba.get();
        assert!(row < b.lg_rows as usize, "span_topk: row {row} but b.lg has {} rows", b.lg_rows);
        let off = b.tk as usize + row * topk_row_words(self.vocab_pad()) + self.n_vocab.div_ceil(TOPK_CHUNK) * TOPK_ROW;
        let words = self.borrow_act_slice::<u32>(off, TOPK_ROW, "Engine::span_topk");
        (words[TOPK_ROW - 1] as usize, crate::sampler::decode_topk_row(&words))
    }

    pub fn split_target(&self) -> usize {
        configured_split_target_default(std::env::var("INK_SPLITS"), self.decode_splits).unwrap_or_else(|err| {
            eprintln!("[inky] {err}");
            std::process::exit(2);
        })
    }
    /// GPU Gumbel-max sampling for a single-span prefill whose logits live in `ar.logits`.
    /// Ensures solo (`spans.len() == 1`) and batched (`spans.len() > 1`) prefills draw from
    /// the exact same RNG/sampling kernel for bit-identical `temperature = 1.0` equivalence.
    pub fn encode_gumbel_solo(
        &self,
        cb: &CmdBuf,
        lane: &Lane,
        out_index: usize,
        seed: u64,
        pos: usize,
        temp: f32,
        ban_tok: Option<u32>,
    ) {
        self.encode_gumbel_at(cb, self.ar.logits, 0, lane, out_index, seed, pos, temp, ban_tok);
    }
    /// the decode path's arena at the current base
    fn ar_at(&self) -> Arena {
        self.ar.shift(self.abase.get())
    }
    // The coda reads two loop-produced block states and a common prelude. Apply
    // Liu et al. Eq. 2 to both varying components; leave the common prelude alone.
    fn hidden_loop_boundary(&self, e: &Enc, pass: usize, bank: [u32; 2], saved: [u32; 2], rows: usize) {
        let omega = hidden_strength();
        if self.exact || omega == 0.0 || (pass != 0 && pass + 1 != N_PASS) {
            return;
        }
        let words = rows * E;
        let args = [bank[0], bank[1], saved[0], saved[1], words as u32, omega.to_bits(), u32::from(pass == 0)];
        self.go(e, C_OMIX, "k_loopcd_hidden", &args, (words.div_ceil(256), 2, 1), 256);
        if pass + 1 == N_PASS && self.skip.get() & (1 << C_OMIX) == 0 {
            LOOPCD_HIDDEN_BLENDS.fetch_add(1, Relaxed);
        }
    }

    fn dispatch_loopcd_blend(&self, e: &Enc, args: &LoopCdArgs, lanes: usize) {
        if self.skip.get() & (1 << C_LMHEAD) != 0 {
            return;
        }
        self.go(e, C_LMHEAD, "k_loopcd_blend", args, (1, lanes, 1), 1024);
        LOOPCD_LOGITS_BLENDS.fetch_add(1, Relaxed);
        if args.raw_top2 != 0 && args.softcap > 0.0 {
            LOOPCD_RAW_TOP2_BLENDS.fetch_add(1, Relaxed);
        }
    }
    /// offset of residual vector `i` of the decode path at the current base
    fn v(&self, i: usize) -> u32 {
        self.abase.get() + Arena::vec(i)
    }
    fn decode_span_limit(&self) -> usize {
        MAX_SPANS.min(self.chunk).min(self.ba.get().cap / 2)
    }

    /// The server builds a batch from every ready decoding lane. Check the eventual batch size and GPU path
    /// after the prefill arena is allocated and the device's fp16 layout has been probed.
    pub fn check_serve_decode(&self, lanes: usize) -> Result<(), String> {
        if !fast_paths::sep_comb_gate(self.sep_comb).is_on() {
            return Err("serve needs separate split attention combines; unset INK_FUSE_COMB".into());
        }
        let limit = self.decode_span_limit();
        if lanes > limit {
            return Err(format!("--lanes {lanes} exceeds the decode batch capacity of {limit} for the selected context and prefill chunk"));
        }
        Ok(())
    }

    /// Toggle grouped shared-KV decode (`true` forces `count = 1` groups, matching `INK_NO_GRP_DEC=1`).
    pub fn set_no_grp_dec(&self, no_grp: bool) {
        self.no_grp_dec.set(no_grp);
    }
    /// Whether grouped shared-KV decode is currently disabled (`count = 1` forced).
    #[allow(dead_code)]
    pub fn no_grp_dec(&self) -> bool {
        self.no_grp_dec.get()
    }
    /// Toggle right-sized single-read grouped MoE/GEMM decode kernels (`true` falls back to `cnt = 1` tiles, matching `INK_NO_GRP_MOE=1`).
    pub fn set_no_grp_moe(&self, no_grp: bool) {
        self.no_grp_moe.set(no_grp);
    }
    /// Whether right-sized single-read grouped MoE/GEMM decode kernels are disabled.
    pub fn no_grp_moe(&self) -> bool {
        self.no_grp_moe.get()
    }
    /// Toggle the small-batch Metal 3 GEMM kernels off (`true`, as `INK_NO_GEMM_DEC=1`) or on.
    pub fn set_no_gemm_dec(&self, off: bool) {
        self.no_gemm_dec.set(off);
    }
    /// The Metal 3 GEMMs (`k_gemm`, `k_moe_gemm`) of a step of at most `GM_DEC_TOKENS` tokens run as their
    /// small-batch forms (`k_gemm_dec`, `k_moe_gemm_dec`): the same arithmetic per output over twice as many
    /// threadgroups, a quarter of the MMAs and a staged ring of weight loads. The tensor (Metal 4) path keeps its own kernels.
    fn small_t_gemm(&self, t: usize) -> bool {
        !self.tensor && (1..=GM_DEC_TOKENS).contains(&t) && !self.no_gemm_dec.get()
    }

    /// Room for a decode batch of `n` lanes: a copy of the decode arena per lane, followed by Layer 3
    /// batched-decode scratch (`DecodeSpanDesc`, `kv_cur`, and `DecAttnGroup` lists), after everything else
    /// in the activation buffer. Call after `ensure_batch` (a later batch arena may overlap it). Nothing may
    /// be in flight on the GPU.
    pub fn ensure_dbatch(&self, n: usize) {
        let start = (self.ar.total).max(self.ba.get().end);
        let lane_floats = n
            .checked_mul(self.ar.total as usize)
            .expect("decode batch lane arena float count overflow");
        let total_floats = (start as usize)
            .checked_add(lane_floats)
            .and_then(|v| v.checked_add(decode_batch_extra_floats(n, self.max_ctx)))
            .expect("decode batch total float count overflow");
        let _ = u32::try_from(total_floats)
            .expect("decode batch arena float count fits u32 activation addressing");
        let need = total_floats
            .checked_mul(4)
            .expect("decode batch byte length overflow");
        self.dstart.set(start);
        if self.act.borrow().length() < need {
            let nb = self.gpu.buffer(need);
            unsafe {
                std::ptr::copy_nonoverlapping(
                    self.act.borrow().contents().as_ptr() as *const u8,
                    nb.contents().as_ptr() as *mut u8,
                    self.act.borrow().length(),
                );
            }
            *self.act.borrow_mut() = nb;
        }
        if n > 0 {
            self.reserve_loopcd_weak(n);
        }
    }
    /// the logits lane `j` of the last decode batch produced, bounds-checked and borrow-tied to `self.act`
    pub fn dbatch_logits(&self, j: usize) -> std::cell::Ref<'_, [f32]> {
        let dstart = self.dstart.get() as usize;
        assert!(
            dstart >= self.ar.total as usize && dstart >= self.ba.get().end as usize,
            "dbatch_logits: decode batch arena not initialized; call ensure_dbatch() after ensure_batch()"
        );
        let off = dstart
            .checked_add(j.checked_mul(self.ar.total as usize).expect("dbatch_logits lane stride overflow"))
            .and_then(|o| o.checked_add(self.ar.logits as usize))
            .expect("dbatch_logits offset overflow");
        self.borrow_act_slice(off, self.n_vocab, "Engine::dbatch_logits")
    }
    /// the engine working on `lane`
    pub fn on<'a>(&'a self, lane: &'a Lane) -> Run<'a> {
        Run { eng: self, lane }
    }
    /// Allocate (or enlarge) the batch arena for a prefill of `t` tokens. Nothing may be in flight on the GPU.
    pub fn ensure_batch(&self, t: usize) {
        let t = t.div_ceil(64) * 64;
        if t <= self.ba.get().cap {
            return;
        }
        let nb = BArena::new(self.ar.total, t, self.hgemm, self.kv_mode().kvb_tag() as usize, self.vocab_pad(), self.max_ctx);
        let nb = if self.packed.is_some() { nb.with_packed_scratch() } else { nb };
        self.realloc_act(nb.end as usize * 4);
        self.ba.set(nb);
        self.lora.reserve_rows(&self.gpu, t);
    }
    /// Give the batch arena back (the decode arena and the last logits stay). Nothing may be in flight on the GPU.
    pub fn release_batch(&self) {
        if self.ba.get().cap == 0 {
            return;
        }
        self.realloc_act(self.ar.total as usize * 4);
        self.ba.set(BArena::default());
    }
    fn realloc_act(&self, bytes: usize) {
        let nb = self.gpu.buffer(bytes);
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.act.borrow().contents().as_ptr() as *const u8,
                nb.contents().as_ptr() as *mut u8,
                self.ar.total as usize * 4,
            );
        }
        *self.act.borrow_mut() = nb;
    }
    // ======================================================================== dev: key eviction experiments
    pub fn qcap_alloc(&self, n: usize) {
        let nf = self.slot_kind.iter().filter(|k| !k.0).count();
        *self.qcap.borrow_mut() = Some((self.gpu.buffer(nf * n * (NH * HD / 2 + NH) * 4), n));
    }
    fn assert_cmd_ok(cb: &CmdBuf, stage: &str) {
        let status = cb.status();
        if status != objc2_metal::MTLCommandBufferStatus::Completed || cb.error().is_some() {
            let detail = cb.error().map(|e| e.localizedDescription().to_string()).unwrap_or_default();
            panic!("Metal command buffer failed in {stage} ({status:?}): {detail}");
        }
    }
    pub fn arena(&self, off: u32, n: usize) -> Vec<f32> {
        self.borrow_act_slice::<f32>(off as usize, n, "Engine::arena").to_vec()
    }
    /// expert ids chosen by each of the 48 layer executions of the last decode step
    pub fn routes(&self) -> Vec<[u8; TOPK]> {
        let v = self.arena(self.ar.sel_log, 48 * 16);
        (0..48)
            .map(|l| {
                let mut r = [0u8; TOPK];
                for k in 0..TOPK {
                    r[k] = v[l * 16 + k] as u8;
                }
                r
            })
            .collect()
    }
    /// dev: MoE tiles of the last prefilled layer: per width class (128, 64, 32) the per-tile token counts
    pub fn moe_tiles(&self) -> [Vec<u32>; NTC] {
        let b = self.ba.get();
        assert!(b.cap > 0, "Engine::moe_tiles requires an allocated batch arena");
        let cls = |c: usize| {
            let ind = self.borrow_act_slice::<u32>(b.ind as usize + c * 4, 1, "Engine::moe_tiles(ind)");
            let n = ind[0] as usize;
            drop(ind);
            let tiles = self.borrow_act_slice::<u32>(
                b.tl[c] as usize,
                n.checked_mul(4).expect("moe_tiles overflow"),
                "Engine::moe_tiles(tl)",
            );
            (0..n).map(|i| tiles[i * 4 + 2]).collect::<Vec<u32>>()
        };
        [cls(0), cls(1)]
    }
    /// Decode-batch MoE tiles of the last layer (`65..=128` and `1..=64`).
    pub fn moe_dec_tiles(&self) -> [Vec<u32>; NTC_DEC] {
        let b = self.ba.get();
        assert!(b.cap > 0, "Engine::moe_dec_tiles requires an allocated batch arena");
        let tl_offs = if self.no_grp_moe.get() { [b.tl[0], b.sk] } else { b.tl };
        let cls = |c: usize| {
            let ind = self.borrow_act_slice::<u32>(b.ind as usize + c * 4 + 3, 1, "Engine::moe_dec_tiles(ind)");
            let n = ind[0] as usize;
            drop(ind);
            let tiles = self.borrow_act_slice::<u32>(
                tl_offs[c] as usize,
                n.checked_mul(4).expect("moe_dec_tiles overflow"),
                "Engine::moe_dec_tiles(tl)",
            );
            (0..n).map(|i| tiles[i * 4 + 2]).collect::<Vec<u32>>()
        };
        [cls(0), cls(1)]
    }
    /// The register epilogues of the fp16 kernels assume how the tensor ops spread their accumulators over threads
    /// (see the comment above k_gemm_sg in prefill.metal).
    fn layout_ok(&self) -> bool {
        {
            let out_off = self.ba.get().yd;
            let cb = self.gpu.cmd();
            let e = Enc::new(&cb);
            self.bind_eng(&e);
            e.pso(&self.gpu.pso("k_layout_sg"));
            e.bytes(&out_off, 5);
            e.dispatch((1, 1, 1), 32);
            e.end();
            cb.commit();
            cb.waitUntilCompleted();
            Self::assert_cmd_ok(&cb, "layout_ok(k_layout_sg)");
            let o = self.borrow_act_slice::<i32>(out_off as usize, 32 * 64, "Engine::layout_ok(sg)");
            for t in 0..32 {
                if o[t * 64 + 63] != 32 {
                    return false;
                }
                let rt = |i: usize| (o[t * 64 + i] >> 16, o[t * 64 + i] & 0xffff);
                for q in 0..8 {
                    let (r0, t0) = rt(4 * q);
                    if o[t * 64 + 4 * q] < 0 || r0 % 4 != 0 || t0 >= 16 {
                        return false;
                    }
                    for e in 1..4 {
                        if rt(4 * q + e) != (r0 + e as i32, t0) {
                            return false;
                        }
                    }
                    if q < 4 && (r0 >= 32 || rt(4 * q + 16) != (r0 + 32, t0)) {
                        return false;
                    }
                }
            }
        }
        // attention P.V accumulators: 16 per thread, quads of 4 consecutive dims of one query row
        {
            let out_off = self.ba.get().yd;
            let cb = self.gpu.cmd();
            let e = Enc::new(&cb);
            self.bind_eng(&e);
            e.pso(&self.gpu.pso("k_layout_att"));
            e.bytes(&out_off, 5);
            e.dispatch((1, 1, 1), 256);
            e.end();
            cb.commit();
            cb.waitUntilCompleted();
            Self::assert_cmd_ok(&cb, "layout_ok(k_layout_att)");
            let o = self.borrow_act_slice::<i32>(out_off as usize, 256 * 64, "Engine::layout_ok(att)");
            for t in 0..256 {
                if o[t * 64 + 63] != 16 {
                    return false;
                }
                for q in 0..4 {
                    let (d0, r0) = (o[t * 64 + 4 * q] >> 16, o[t * 64 + 4 * q] & 0xffff);
                    if o[t * 64 + 4 * q] < 0 || d0 % 4 != 0 {
                        return false;
                    }
                    for e in 1..4 {
                        if o[t * 64 + 4 * q + e] != ((d0 + e as i32) << 16 | r0) {
                            return false;
                        }
                    }
                }
            }
        }
        true
    }
    pub fn logits(&self) -> std::cell::Ref<'_, [f32]> {
        self.borrow_act_slice(self.ar.logits as usize, self.n_vocab, "Engine::logits")
    }

    /// micro-benchmark a Q4_K matvec variant over the gate_up expert weights of every layer (no cache reuse)
    pub fn kbench(&self, name: &str, nr: usize, nsg: usize) -> f64 {
        let rows = 8 * E; // 8 experts' worth of gate_up rows
        let mut best = f64::MAX;
        for rep in 0..4 {
            let cb = self.gpu.cmd();
            let e = Enc::new(&cb);
            self.bind_eng(&e);
            e.pso(&self.gpu.pso(name));
            let mut bytes = 0usize;
            for l in 0..N_PHYS {
                for chunk in 0..4 {
                    let gu = &self.layers[l].gu;
                    let off = gu.off + ((rep * 4 + chunk) % 16) as u64 * 8 * gu.expert_bytes;
                    let a = BenchArgs {
                        w_lo: off as u32,
                        w_hi: (off >> 32) as u32,
                        row_bytes: gu.row_bytes,
                        nrows: rows as u32,
                        k: E as u32,
                        x_off: Arena::vec(1),
                        out_off: self.ar.logits,
                        pad: 0,
                    };
                    e.bytes(&a, 5);
                    e.dispatch((rows / (nr * nsg), 1, 1), 32 * nsg);
                    e.barrier();
                    bytes += rows * gu.row_bytes as usize;
                }
            }
            e.end();
            cb.commit();
            cb.waitUntilCompleted();
            Self::assert_cmd_ok(&cb, "kbench");
            let t = cb.GPUEndTime() - cb.GPUStartTime();
            if rep > 0 {
                best = best.min(bytes as f64 / t / 1e9);
            }
        }
        best
    }

    /// dev: the decode tensor kernels at `t` tokens (`k_gemm_dec_sg8` / `k_moe_dec_sg8` above 64, sg4 below) on every
    /// layer's real weights: wk, wv and wo as a decode step dispatches them, and 8 synthetic full tiles of `t` tokens
    /// through each layer's expert gate_up and down. Inputs are fixed half patterns, so the FNV hash of every output
    /// after every layer is the 0-bit check between two builds; the rates are weight bytes over the best of 7 GPU times.
    /// Returns (dense GB/s, expert GB/s, hash). It calls the kernels directly, so it also runs where hgemm is off (M3,
    /// whose tensor layout probe fails) in a build with MPP on; without MPP the kernel lookup panics.
    /// `nx` distinct experts (1..=NEXP) with `t` tokens each.
    pub fn kbench_dec(&self, t: usize, nx: usize) -> (f64, f64, u64) {
        kbench_dec_tokens(t).unwrap_or_else(|err| panic!("{err}"));
        assert!((1..=NEXP).contains(&nx), "kbench_dec: {nx} experts, 1..={NEXP}");
        self.ensure_batch(t.max(self.chunk));
        assert!(nx * t <= TOPK * t.max(self.chunk), "kbench_dec: {nx} x {t} assignments overflow the batch buffers");
        let b = self.ba.get();
        let (cls, tg) = if t > 64 { (0, 256) } else { (1, 128) };
        let es = E as u32;
        {
            let a = self.act.borrow().contents().as_ptr() as *mut u32;
            for i in b.vec0 as usize..b.end as usize {
                let h = |x: usize| 0x3000 | (x * 7919 % 0x800) as u32 | ((x >> 3) as u32 & 1) << 15;
                unsafe { *a.add(i) = h(2 * i) | h(2 * i + 1) << 16 };
            }
            for j in 0..nx {
                // distinct experts spread over the tensor (37 is coprime with NEXP)
                let tl = [(j * 37 % NEXP) as u32, (j * t) as u32, t as u32, 0];
                for (k, v) in tl.iter().enumerate() {
                    unsafe { *a.add(b.tl[cls] as usize + j * 4 + k) = *v };
                }
            }
            unsafe { *a.add(b.ind as usize) = nx as u32 };
            for i in 0..nx * t {
                unsafe { *a.add(b.aw as usize + i) = 0.125f32.to_bits() };
            }
        }
        let moe = |e: &Enc, w: &QW, situ: bool| {
            let g = MoeGemmHArgs {
                w_lo: w.off as u32,
                w_hi: (w.off >> 32) as u32,
                expert_bytes: w.expert_bytes as u32,
                row_bytes: w.row_bytes,
                wtype: w.ty,
                nrows: if situ { (2 * FF) as u32 } else { es },
                k: if situ { es } else { FF as u32 },
                xh_off: if situ { b.xgh } else { b.acth },
                tiles_off: b.tl[cls],
                ntiles_off: b.ind,
                out_off: if situ { b.acth } else { b.yd },
                ldo: if situ { FF as u32 } else { es },
                situ: situ as u32,
                aw_off: b.aw,
                beta: self.situ_beta,
                lbeta: self.situ_lbeta,
                gs_lo: w.gs as u32,
                gs_hi: (w.gs >> 32) as u32,
                pad0: 0,
                pad1: 0,
            };
            // class 1 as the grouped decode runs it (`k_moe_dec_rg<MOE_RG_NSG>` unless INK_OLD_MOE_RG=1); INK_MOE_RG=n
            // benches `k_moe_dec_rg<n>` (0: the sg4 kernels)
            let rg = std::env::var("INK_MOE_RG")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(if moe_rg_on() { MOE_RG_NSG } else { 0 });
            let blocks = if situ { FF / 8 } else { E / 16 };
            if let Some(kname) = moe_dec_rg_kernel(rg, w.ty, situ).filter(|_| cls == 1) {
                e.pso(&self.gpu.pso(kname));
                e.bytes(&g, 5);
                e.dispatch((blocks / rg, nx, 1), 32 * rg);
                e.barrier();
                return;
            }
            let kname = if cls == 1 { moe_dec_sg4_kernel(w.ty, situ) } else { MOE_DEC_CLS[cls].0 };
            e.pso(&self.gpu.pso(kname));
            e.bytes(&g, 5);
            e.dispatch((blocks, nx, 1), tg);
            e.barrier();
        };
        let dense = |e: &Enc, l: &Layer| {
            let segs = [Engine::hseg(&l.wk, b.xh[0], b.k), Engine::hseg(&l.wv, b.xh[0], b.v)];
            self.gemm_h_dec(e, C_QKV, &segs, t, true);
            self.gemm_h_dec(e, C_WO, &[Engine::hseg(&l.wo, b.agh, b.wo_y)], t, true);
        };
        let run = |f: &dyn Fn(&Enc)| {
            let cb = self.gpu.cmd();
            let e = Enc::new(&cb);
            self.bind_eng(&e);
            f(&e);
            e.end();
            cb.commit();
            cb.waitUntilCompleted();
            Self::assert_cmd_ok(&cb, "kbench_dec");
            cb.GPUEndTime() - cb.GPUStartTime()
        };
        let mut h = 0xcbf29ce484222325u64;
        for l in &self.layers {
            run(&|e| {
                dense(e, l);
                moe(e, &l.gu, true);
                moe(e, &l.dn, false);
            });
            for (off, n) in [(b.k, t * l.wk.rows as usize), (b.v, t * l.wv.rows as usize), (b.wo_y, t * E), (b.acth, nx * t * FF / 2), (b.yd, nx * t * E / 2)] {
                for x in self.borrow_act_slice::<u32>(off as usize, n, "kbench_dec").iter() {
                    h = (h ^ *x as u64).wrapping_mul(0x100000001b3);
                }
            }
        }
        let rate = |f: &dyn Fn(&Enc), bytes: usize| (1..8).map(|_| run(f)).fold(f64::MAX, f64::min).recip() * bytes as f64 / 1e9;
        let wb = |w: &QW| w.rows as usize * w.row_bytes as usize;
        let dense_b: usize = self.layers.iter().map(|l| wb(&l.wk) + wb(&l.wv) + wb(&l.wo)).sum();
        let moe_b: usize = self.layers.iter().map(|l| nx * (2 * FF * l.gu.row_bytes as usize + E * l.dn.row_bytes as usize)).sum();
        let gd = rate(&|e| self.layers.iter().for_each(|l| dense(e, l)), dense_b);
        let gm = rate(&|e| self.layers.iter().for_each(|l| { moe(e, &l.gu, true); moe(e, &l.dn, false) }), moe_b);
        (gd, gm, h)
    }

    /// micro-benchmark a MoE-down variant over all layers' down experts (random-ish expert picks)
    pub fn kbench_down(&self, name: &str, rows_per_tg: usize, tg_threads: usize, only_type: u32) -> f64 {
        let ar = self.ar;
        let cs_scratch = self.gpu.buffer(CS_STRIDE_BYTES);
        // synthetic act + selection
        let a = self.act.borrow().contents().as_ptr() as *mut f32;
        unsafe {
            for i in 0..TOPK * FF {
                *a.add(ar.act as usize + i) = ((i * 7919) % 1000) as f32 / 1000.0 - 0.5;
            }
            for k in 0..TOPK {
                *a.add(ar.sel as usize + TOPK + k) = 0.125;
            }
        }
        let mut best = f64::MAX;
        for rep in 0..4 {
            let cb = self.gpu.cmd();
            let e = Enc::new(&cb);
            self.bind_eng(&e);
            e.buf(&cs_scratch, 0, 4);
            let mut bytes = 0usize;
            let mut sels = Vec::new();
            for l in 0..N_PHYS {
                if only_type != 0 && self.layers[l].dn.ty != only_type {
                    continue;
                }
                for it in 0..4 {
                    let dn = &self.layers[l].dn;
                    let ma = MoeArgs {
                        sel_off: ar.logits + 100000 + ((l * 4 + it) as u32 % 32) * 16,
                        act_off: ar.act,
                        out_off: Arena::vec(2),
                        res_off: Arena::vec(3) as i32,
                        dn_lo: dn.off as u32,
                        dn_hi: (dn.off >> 32) as u32,
                        dn_expert_bytes: dn.expert_bytes as u32,
                        dn_row_bytes: dn.row_bytes,
                        dn_type: dn.ty,
                        dn_gs_lo: dn.gs as u32,
                        dn_gs_hi: (dn.gs >> 32) as u32,
                        ..Default::default()
                    };
                    sels.push(ma.sel_off);
                    e.pso(&self.gpu.pso(name));
                    e.bytes(&ma, 5);
                    e.dispatch((E / rows_per_tg, 1, 1), tg_threads);
                    e.barrier();
                    bytes += TOPK * E * dn.row_bytes as usize;
                }
            }
            unsafe {
                for (j, &so) in sels.iter().enumerate() {
                    for k in 0..TOPK {
                        *a.add(so as usize + k) = (((j * 37 + k * 13 + rep * 5) % 128) as f32).max(0.0);
                        *a.add(so as usize + TOPK + k) = 0.125;
                    }
                }
            }
            e.end();
            cb.commit();
            cb.waitUntilCompleted();
            Self::assert_cmd_ok(&cb, "kbench_down");
            let t = cb.GPUEndTime() - cb.GPUStartTime();
            if rep > 0 {
                best = best.min(bytes as f64 / t / 1e9);
            }
        }
        best
    }

    /// touch every page of the mapped model from the GPU once (wires the GPU page mappings: avoids first-use
    /// page-fault stalls when a rarely used expert is hit for the first time mid-generation)
    pub fn warm(&self) {
        let t0 = std::time::Instant::now();
        let chunk = 1usize << 30;
        let mut off = 0usize;
        let cb = self.gpu.cmd();
        let e = Enc::new(&cb);
        self.bind_eng(&e);
        e.pso(&self.gpu.pso("k_touch"));
        while off < self.g.file_len() {
            let n = chunk.min(self.g.file_len() - off) / 16;
            let ta = TouchArgs { lo: off as u32, hi: (off >> 32) as u32, n16: n as u32, pad: 0 };
            e.bytes(&ta, 5);
            e.dispatch((4096, 1, 1), 256);
            off += chunk;
        }
        e.end();
        cb.commit();
        cb.waitUntilCompleted();
        Self::assert_cmd_ok(&cb, "warm");
        eprintln!(
            "[inky] warmed {:.1} GiB of weights in {:.0?}",
            self.g.file_len() as f64 / (1u64 << 30) as f64,
            t0.elapsed()
        );
    }

    /// raw GPU read bandwidth over the mapped weights
    pub fn bw_weights(&self) {
        for (gb, tgs) in [(1usize, 1024usize), (2, 2048), (4, 4096), (8, 8192)] {
            let mut best = 0.0f64;
            for rep in 0..3 {
                let off = (1u64 << 30) + rep as u64 * (1u64 << 28);
                let cb = self.gpu.cmd();
                let e = Enc::new(&cb);
                self.bind_eng(&e);
                let ta = TouchArgs { lo: off as u32, hi: (off >> 32) as u32, n16: ((gb << 30) / 16) as u32, pad: 0 };
                e.pso(&self.gpu.pso("k_touch"));
                e.bytes(&ta, 5);
                e.dispatch((tgs, 1, 1), 256);
                e.end();
                cb.commit();
                cb.waitUntilCompleted();
                Self::assert_cmd_ok(&cb, "bw_weights");
                best = best.max((gb << 30) as f64 / (cb.GPUEndTime() - cb.GPUStartTime()) / 1e9);
            }
            println!("weights read {gb} GB: {best:.1} GB/s");
        }
    }

    /// benchmark the production MoE kernels over every layer with random expert picks (GB/s of expert weights)
    pub fn kbench_moe(&self, which: &str, grid: (usize, usize), tgs: usize) -> f64 {
        let ar = self.ar;
        let cs_scratch = self.gpu.buffer(CS_STRIDE_BYTES);
        let a = self.act.borrow().contents().as_ptr() as *mut f32;
        let mut best = 0.0f64;
        for rep in 0..5 {
            let cb = self.gpu.cmd();
            let e = Enc::new(&cb);
            self.bind_eng(&e);
            e.buf(&cs_scratch, 0, 4);
            let mut bytes = 0usize;
            for l in 0..N_PHYS {
                for it in 0..2 {
                    let sel = ar.logits + 100000 + ((l * 2 + it) as u32) * 16;
                    unsafe {
                        for k in 0..TOPK {
                            *a.add(sel as usize + k) = (((l * 2 + it) * 53 + k * 17 + rep * 29) % 128) as f32;
                            *a.add(sel as usize + TOPK + k) = 0.125;
                        }
                    }
                    let ld = &self.layers[l];
                    let ma = MoeArgs {
                        sel_off: sel,
                        x_off: Arena::vec(1),
                        act_off: ar.act,
                        out_off: Arena::vec(2),
                        res_off: Arena::vec(3) as i32,
                        gu_lo: ld.gu.off as u32,
                        gu_hi: (ld.gu.off >> 32) as u32,
                        gu_expert_bytes: ld.gu.expert_bytes as u32,
                        gu_row_bytes: ld.gu.row_bytes,
                        gu_type: ld.gu.ty,
                        gu_gs_lo: ld.gu.gs as u32,
                        gu_gs_hi: (ld.gu.gs >> 32) as u32,
                        dn_lo: ld.dn.off as u32,
                        dn_hi: (ld.dn.off >> 32) as u32,
                        dn_expert_bytes: ld.dn.expert_bytes as u32,
                        dn_row_bytes: ld.dn.row_bytes,
                        dn_type: ld.dn.ty,
                        dn_gs_lo: ld.dn.gs as u32,
                        dn_gs_hi: (ld.dn.gs >> 32) as u32,
                        beta: 4.0,
                        lbeta: 25.0,
                        cs_off: 0,
                        convw_off: ld.ffn_post_conv,
                        ..Default::default()
                    };
                    e.pso(&self.gpu.pso(which));
                    e.bytes(&ma, 5);
                    e.dispatch((grid.0, grid.1, 1), tgs);
                    e.barrier();
                    bytes += TOPK
                        * if which.contains("gu") { ld.gu.expert_bytes as usize } else { ld.dn.expert_bytes as usize };
                }
            }
            e.end();
            cb.commit();
            cb.waitUntilCompleted();
            Self::assert_cmd_ok(&cb, "kbench_moe");
            if rep > 0 {
                best = best.max(bytes as f64 / (cb.GPUEndTime() - cb.GPUStartTime()) / 1e9);
            }
        }
        best
    }

    /// dense GEMM tiling benchmark: QKV-sized Q4_K matrices of all layers, T tokens of random activations
    pub fn kbench_gemm(&self, name: &str, bm: usize, bn: usize, t: usize) -> f64 {
        self.ensure_batch(self.chunk);
        let b = self.ba.get();
        let a = self.act.borrow().contents().as_ptr() as *mut f32;
        let half_x = name.ends_with("_3") || name.starts_with("kgb") || name.starts_with("kgs");
        let nsg: usize = if name.starts_with("kgb") || name.starts_with("kgs") {
            name.rsplit('_').next().unwrap().parse().unwrap()
        } else {
            4
        };
        let swap = name.starts_with("kgs");
        unsafe {
            for i in 0..t * E {
                let v = ((i * 7919) % 1000) as f32 / 500.0 - 1.0;
                if half_x {
                    // f32 -> f16 bits (simple round-to-nearest for normal range)
                    let bits = v.to_bits();
                    let sign = (bits >> 16) & 0x8000;
                    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
                    let h: u16 = if v == 0.0 || exp <= 0 {
                        sign as u16
                    } else {
                        (sign | ((exp as u32) << 10) | ((bits >> 13) & 0x3ff)) as u16
                    };
                    *(a.add(b.inp[0] as usize) as *mut u16).add(i) = h;
                } else {
                    *a.add(b.inp[0] as usize + i) = v;
                }
            }
        }
        let mut best = 0.0f64;
        for _ in 0..3 {
            let cb = self.gpu.cmd();
            let e = Enc::new(&cb);
            self.bind_eng(&e);
            let tt = t as u32;
            let mut flops = 0.0;
            for l in &self.layers {
                let w = &l.wq;
                let sg = GSeg {
                    w_lo: w.off as u32,
                    w_hi: (w.off >> 32) as u32,
                    row_bytes: w.row_bytes,
                    wtype: w.ty,
                    nrows: w.rows,
                    k: w.k,
                    in_off: b.inp[0],
                    out_off: b.gain_o[0],
                    ldo: w.rows,
                    ..Default::default()
                };
                e.pso(&self.gpu.pso(name));
                e.bytes(&sg, 5);
                e.bytes(&tt, 9);
                {
                    if swap {
                        e.dispatch((t.div_ceil(bn), (w.rows as usize).div_ceil(bm), 1), 32 * nsg);
                    } else {
                        e.dispatch(((w.rows as usize).div_ceil(bm), t.div_ceil(bn), 1), 32 * nsg);
                    }
                    e.barrier();
                    flops += 2.0 * t as f64 * w.rows as f64 * w.k as f64;
                }
            }
            e.end();
            cb.commit();
            cb.waitUntilCompleted();
            Self::assert_cmd_ok(&cb, "kbench_gemm");
            best = best.max(flops / (cb.GPUEndTime() - cb.GPUStartTime()) / 1e12);
        }
        best
    }

    /// dev: after a prefill of `t` tokens, re-run only the MoE GEMM kernels of every layer on the buffers of the last layer
    /// (real routing, gathered inputs already in place): (gate/up TFLOPs, down TFLOPs)
    pub fn kbench_moe_pf(&self, t: usize) -> (f64, f64) {
        let b = self.ba.get();
        let mut res = [0.0f64; 2];
        for (which, slot_res) in res.iter_mut().enumerate() {
            for _ in 0..3 {
                let cb = self.gpu.cmd();
                let e = Enc::new(&cb);
                self.bind_eng(&e);
                for l in &self.layers {
                    for (c, (_, _, tg)) in MOE_CLS.iter().enumerate() {
                        let g = if which == 0 {
                            MoeGemmHArgs {
                                w_lo: l.gu.off as u32,
                                w_hi: (l.gu.off >> 32) as u32,
                                expert_bytes: l.gu.expert_bytes as u32,
                                row_bytes: l.gu.row_bytes,
                                wtype: l.gu.ty,
                                nrows: (2 * FF) as u32,
                                k: E as u32,
                                xh_off: b.xgh,
                                tiles_off: b.tl[c],
                                ntiles_off: b.ind + (c * 4) as u32,
                                out_off: b.acth,
                                ldo: FF as u32,
                                situ: 1,
                                aw_off: b.aw,
                                beta: self.situ_beta,
                                lbeta: self.situ_lbeta,
                                gs_lo: l.gu.gs as u32,
                                gs_hi: (l.gu.gs >> 32) as u32,
                                pad0: 0,
                                pad1: 0,
                            }
                        } else {
                            MoeGemmHArgs {
                                w_lo: l.dn.off as u32,
                                w_hi: (l.dn.off >> 32) as u32,
                                expert_bytes: l.dn.expert_bytes as u32,
                                row_bytes: l.dn.row_bytes,
                                wtype: l.dn.ty,
                                nrows: E as u32,
                                k: FF as u32,
                                xh_off: b.acth,
                                tiles_off: b.tl[c],
                                ntiles_off: b.ind + (c * 4) as u32,
                                out_off: b.yd,
                                ldo: E as u32,
                                situ: 0,
                                aw_off: 0,
                                beta: 0.0,
                                lbeta: 0.0,
                                gs_lo: l.dn.gs as u32,
                                gs_hi: (l.dn.gs >> 32) as u32,
                                pad0: 0,
                                pad1: 0,
                            }
                        };
                        e.pso(&self.gpu.pso(moe_sg_kernel(c, if which == 0 { l.gu.ty } else { l.dn.ty }, which == 0)));
                        e.bytes(&g, 5);
                        e.dispatch_indirect(&self.act.borrow(), (b.ind as usize + which * 4 * NTC + c * 4) * 4, *tg);
                    }
                    e.barrier();
                }
                e.end();
                cb.commit();
                cb.waitUntilCompleted();
                Self::assert_cmd_ok(&cb, "kbench_moe_pf");
                let flops = self.layers.len() as f64
                    * (t * TOPK) as f64
                    * 2.0
                    * (E * FF) as f64
                    * if which == 0 { 2.0 } else { 1.0 };
                *slot_res = slot_res.max(flops / (cb.GPUEndTime() - cb.GPUStartTime()) / 1e12);
            }
        }
        (res[0], res[1])
    }

    /// per-simdgroup tile benchmark: `nact` of `nsg` simdgroups per tile do the matmul. Returns TFLOPs over the ACTIVE tokens.
    /// tensor-unit ceiling probe (fp16 x fp16 from device memory, no weight staging): TFLOPs
    pub fn kbench_peak(&self, name: &str, nsg: usize, t: usize) -> f64 {
        self.ensure_batch(self.chunk);
        let b = self.ba.get();
        let h = self.act.borrow().contents().as_ptr() as *mut u16;
        unsafe {
            for i in 0..t * E {
                *h.add(b.inp[0] as usize * 2 + i) = 0x3800 + ((i * 7919) % 512) as u16;
            }
        }
        let rows = 3072usize;
        let mut best = 0.0f64;
        for _ in 0..3 {
            let cb = self.gpu.cmd();
            let e = Enc::new(&cb);
            self.bind_eng(&e);
            let tt = t as u32;
            for _ in 0..8 {
                let sg = GSeg {
                    k: E as u32,
                    in_off: b.inp[0],
                    out_off: b.gain_o[0],
                    ldo: rows as u32,
                    nrows: rows as u32,
                    ..Default::default()
                };
                e.pso(&self.gpu.pso(name));
                e.bytes(&sg, 5);
                e.bytes(&tt, 9);
                e.dispatch((t / (16 * nsg), rows / 64, 1), 32 * nsg);
                e.barrier();
            }
            e.end();
            cb.commit();
            cb.waitUntilCompleted();
            Self::assert_cmd_ok(&cb, "kbench_peak");
            best = best.max(8.0 * 2.0 * (t * rows * E) as f64 / (cb.GPUEndTime() - cb.GPUStartTime()) / 1e12);
        }
        best
    }
    /// precision-mode probe: TFLOPs of a tile-op variant and its error against the exact-accumulation variant (layer 0 wq, realistic x)
    pub fn kbench_mode(&self, name: &str, t: usize) -> (f64, f64, f64) {
        self.ensure_batch(self.chunk);
        let b = self.ba.get();
        let a = self.act.borrow().contents().as_ptr() as *mut f32;
        let h = self.act.borrow().contents().as_ptr() as *mut u16;
        // x ~ unit-variance pseudo-normal values, as fp16
        let f16 = |v: f32| -> u16 {
            let bits = v.to_bits();
            let sign = (bits >> 16) & 0x8000;
            let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
            if v == 0.0 || exp <= 0 {
                sign as u16
            } else {
                (sign | ((exp as u32) << 10) | ((bits >> 13) & 0x3ff)) as u16
            }
        };
        let mut st = 0x9E3779B97F4A7C15u64;
        let mut rnd = || {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            (st >> 40) as f32 / (1u64 << 24) as f32
        };
        unsafe {
            for i in 0..t * E {
                let v = rnd() + rnd() + rnd() + rnd() - 2.0;
                *h.add(b.inp[0] as usize * 2 + i) = f16(v * 1.7);
            }
        }
        let w = &self.layers[0].wq;
        let run = |nm: &str, out: u32| -> f64 {
            let mut best = 0.0f64;
            for _ in 0..3 {
                let cb = self.gpu.cmd();
                let e = Enc::new(&cb);
                self.bind_eng(&e);
                let tt = t as u32;
                for _ in 0..8 {
                    let sg = GSeg {
                        w_lo: w.off as u32,
                        w_hi: (w.off >> 32) as u32,
                        row_bytes: w.row_bytes,
                        wtype: w.ty,
                        nrows: w.rows,
                        k: w.k,
                        in_off: b.inp[0],
                        out_off: out,
                        ldo: w.rows,
                        ..Default::default()
                    };
                    e.pso(&self.gpu.pso(nm));
                    e.bytes(&sg, 5);
                    e.bytes(&tt, 9);
                    e.dispatch((t / 128, w.rows as usize / 64, 1), 256);
                    e.barrier();
                }
                e.end();
                cb.commit();
                cb.waitUntilCompleted();
                Self::assert_cmd_ok(&cb, "kbench_mode");
                best = best.max(
                    8.0 * 2.0 * t as f64 * w.rows as f64 * w.k as f64 / (cb.GPUEndTime() - cb.GPUStartTime()) / 1e12,
                );
            }
            best
        };
        run("kgmode_0_0", b.q);
        let tf = run(name, b.gate);
        let n = t * w.rows as usize;
        let (mut se, mut sr, mut mx) = (0.0f64, 0.0f64, 0.0f64);
        unsafe {
            for i in 0..n {
                let (x, y) = (*a.add(b.gate as usize + i) as f64, *a.add(b.q as usize + i) as f64);
                se += (x - y) * (x - y);
                sr += y * y;
                mx = mx.max((x - y).abs());
            }
        }
        (tf, (se / sr).sqrt(), mx / (sr / n as f64).sqrt())
    }
    pub fn kbench_sgn(&self, name: &str, nsg: usize, nact: usize, t: usize) -> f64 {
        self.ensure_batch(self.chunk);
        let b = self.ba.get();
        let a = self.act.borrow().contents().as_ptr() as *mut u16;
        unsafe {
            for i in 0..t * E {
                *a.add(b.inp[0] as usize * 2 + i) = 0x3800 + ((i * 7919) % 512) as u16;
            }
        }
        let mut best = 0.0f64;
        for _ in 0..3 {
            let cb = self.gpu.cmd();
            let e = Enc::new(&cb);
            self.bind_eng(&e);
            let tt = (t | nact << 16) as u32;
            let mut flops = 0.0;
            for l in &self.layers {
                let w = &l.wq;
                let sg = GSeg {
                    w_lo: w.off as u32,
                    w_hi: (w.off >> 32) as u32,
                    row_bytes: w.row_bytes,
                    wtype: w.ty,
                    nrows: w.rows,
                    k: w.k,
                    in_off: b.inp[0],
                    out_off: b.gain_o[0],
                    ldo: w.rows,
                    ..Default::default()
                };
                e.pso(&self.gpu.pso(name));
                e.bytes(&sg, 5);
                e.bytes(&tt, 9);
                e.dispatch((t / (16 * nsg), w.rows as usize / 64, 1), 32 * nsg);
                e.barrier();
                flops += 2.0 * (t * nact / nsg) as f64 * w.rows as f64 * w.k as f64;
            }
            e.end();
            cb.commit();
            cb.waitUntilCompleted();
            Self::assert_cmd_ok(&cb, "kbench_sgn");
            best = best.max(flops / (cb.GPUEndTime() - cb.GPUStartTime()) / 1e12);
        }
        best
    }

    /// dev: overwrite the scratch arenas (decode and batch) with NaN in both f32 and fp16 readings, so a result that still
    /// depends on what a previous step left there shows. The counters are not touched: their kernels leave them at zero.
    pub fn arena_map(&self) -> String {
        format!("{:?}\nbatch {:?}", self.ar, self.ba.get())
    }
    pub fn poison_scratch(&self) {
        let a = self.act.borrow();
        let p = a.contents().as_ptr() as *mut u32;
        // dev: INK_POISON_RANGE=lo,hi poisons only words [lo, hi), to find a region that is read before it is written
        let (lo, hi) = std::env::var("INK_POISON_RANGE")
            .ok()
            .and_then(|v| v.split_once(',').map(|(x, y)| (x.parse().unwrap(), y.parse().unwrap())))
            .unwrap_or((0usize, usize::MAX));
        for i in lo..hi.min(a.length() / 4) {
            unsafe {
                *p.add(i) = 0x7fc0_7fc0;
            }
        }
    }
    /// bind a lane's cache (sliding-window buffer), convolution rows and tokens
    fn bind_lane(&self, e: &Enc, lane: &Lane) {
        e.buf(&lane.kv_swa.borrow(), 0, 3);
        lane.with_cs_buf(|b, off, _| e.buf(b, off, 4));
        e.buf(&lane.toks, 0, 6);
    }
    /// Bind the 1..=4 GPU slab buffers of `kind` (`Window` if `swa`, else `Full`) at buffer slots 3, 10, 11, 12.
    fn bind_pool_slabs(&self, e: &Enc, swa: bool) {
        let pools = self.block_pool.borrow();
        let pool = if swa { &pools.window } else { &pools.full };
        let slabs = pool.gpu_slabs();
        assert!(!slabs.is_empty(), "Layer 3 block pool ({}) has no GPU slabs", if swa { "window" } else { "full" });
        e.buf(slabs[0], 0, 3);
        e.buf(slabs.get(1).copied().unwrap_or(slabs[0]), 0, 10);
        e.buf(slabs.get(2).copied().unwrap_or(slabs[0]), 0, 11);
        e.buf(slabs.get(3).copied().unwrap_or(slabs[0]), 0, 12);
    }
    /// Bind a blocked lane's 64-bit GPU block table (`Window` if `swa`, else `Full`) at buffer slot 8.
    fn bind_lane_bt(e: &Enc, lane: &Lane, swa: bool) {
        lane.with_bt_buf(swa, |b, off, _| e.buf(b, off, 8));
    }
    /// Validate every required block across `[lo..=hi_blk]` (`0..=hi_blk` for `Full`, `lo_win_blk..=hi_blk`
    /// for `Window`) in both debug and release builds, then incrementally upload ONLY the lane's dirty
    /// 64-bit block-table range `[dirty_lo..=dirty_hi]` to GPU memory (0 bytes written on clean decode steps).
    pub fn sync_lane_block_table(&self, lane: &Lane, p0: usize, t: usize) {
        let _ = self.sync_lane_block_table_counts(lane, p0, t);
    }
    /// Reconcile and upload dirty Layer 3 block-table entries after a step or truncation commits `0..committed_len`.
    pub fn sync_committed_lane_block_table(&self, lane: &Lane, committed_len: usize) {
        let _ = sync_committed_blocked_lane_table(&self.block_pool.borrow(), lane, committed_len);
    }
    /// Upload one dirty block-table slice (`Full` or `Window`) from `table` into `lane`'s GPU `bt_buf`.
    pub(crate) fn upload_dirty_lane_table_kind(
        lane: &Lane,
        kind: crate::blocks::BlockKind,
        pool: &crate::blocks::BlockPool,
        table: &mut crate::blocks::BlockTable,
    ) -> Result<usize, String> {
        assert!(lane.use_blocks.get(), "upload_dirty_lane_table_kind called on a Layer 2 lane");
        let n_blk = table.blocks_per_kind() as usize;
        lane.with_bt_buf(kind == crate::blocks::BlockKind::Window, |bt_buf, byte_off, cap_blk| {
            assert!(n_blk <= cap_blk, "blocked lane GPU table smaller than BlockTable");
            let dst = unsafe {
                std::slice::from_raw_parts_mut(
                    (bt_buf.contents().as_ptr() as *mut u8).add(byte_off) as *mut u64,
                    n_blk,
                )
            };
            table
                .sync_dirty_to_slice(kind, pool, dst)
                .map_err(|err| format!("Layer 3 {kind:?} dirty block-table sync failed: {err}"))
        })
    }
    /// Finalize Layer 3 `ServeBlockCache` state, sliding-window retirement, and GPU `bt_buf` upload
    /// after speculative verify at `p0` commits `n_keep` tokens via [`crate::blocks::finalize_verify_blocks_at`].
    pub fn finalize_verify_lane(
        &self,
        cache: &mut crate::serve::block_cache::ServeBlockCache,
        lane: &Lane,
        state: &mut crate::serve::block_cache::LaneBlockState,
        allocated: &[(crate::blocks::BlockKind, crate::blocks::BlockIndex)],
        p0: usize,
        n_keep: usize,
    ) -> crate::blocks::VerifyBlockFinalize {
        let mut pools = self.block_pool.borrow_mut();
        let mut tbl = lane.block_table.borrow_mut();
        cache
            .finish_verify_span_and_sync(&mut pools, &mut tbl, state, allocated, p0, n_keep, |kind, pool, tbl| {
                Self::upload_dirty_lane_table_kind(lane, kind, pool, tbl)
            })
            .unwrap_or_else(|err| panic!("{err}"))
    }
    /// Same as [`Engine::sync_lane_block_table`], returning `(full_words_written, window_words_written)`.
    pub fn sync_lane_block_table_counts(&self, lane: &Lane, p0: usize, t: usize) -> (usize, usize) {
        sync_blocked_lane_table(&self.block_pool.borrow(), lane, p0, t)
    }
    /// bind the engine's buffers: weights, parameters, scratch arenas, counters
    fn bind_eng(&self, e: &Enc) {
        e.buf(&self.w, 0, 0);
        e.buf(&self.pb, 0, 1);
        e.buf(&self.act.borrow(), 0, 2);
        e.buf(&self.ctr, 0, 7);
    }

    fn seg(w: &QW, in_off: u32, out_off: u32) -> Seg {
        debug_assert!(matches!(w.ty, T_Q4_K | T_Q6_K | T_Q8_0 | T_Q3_K | T_Q2_K | T_Q3_0 | T_BF16));
        Seg {
            w_lo: w.off as u32,
            w_hi: (w.off >> 32) as u32,
            row_bytes: w.row_bytes,
            wtype: w.ty,
            nrows: w.rows,
            k: w.k,
            in_off,
            in2_off: -1,
            norm_off: -1,
            ss_off: -1,
            ss_n: 0,
            out_off,
            ..Default::default()
        }
    }
    fn seg_pb(off: u32, rows: u32, k: u32, in_off: u32, out_off: u32) -> Seg {
        Seg {
            w_lo: off,
            w_hi: 0,
            row_bytes: k * 2,
            wtype: T_BF16,
            nrows: rows,
            k,
            in_off,
            in2_off: -1,
            norm_off: -1,
            ss_off: -1,
            ss_n: 0,
            out_off,
            ..Default::default()
        }
    }
    #[inline]
    /// `go` without the barrier: for dispatches that do not depend on each other (one per lane), followed by one barrier
    fn go_nb<T>(&self, e: &Enc, cls: u32, pso: &str, args: &T, grid: (usize, usize, usize), tg: usize) {
        if self.skip.get() & (1 << cls) != 0 {
            return;
        }
        e.tag(cls);
        e.pso(&self.gpu.pso(pso));
        e.bytes(args, 5);
        e.dispatch(grid, tg);
        fast_paths::count_dispatch(pso);
    }
    fn go<T>(&self, e: &Enc, cls: u32, pso: &str, args: &T, grid: (usize, usize, usize), tg: usize) {
        if self.skip.get() & (1 << cls) != 0 {
            return;
        }
        e.tag(cls);
        e.pso(&self.gpu.pso(pso));
        e.bytes(args, 5);
        e.dispatch(grid, tg);
        e.barrier();
        fast_paths::count_dispatch(pso);
    }
    fn mv(&self, e: &Enc, cls: u32, segs: &[Seg]) {
        self.mv_post(e, cls, segs, MvArgs::default());
    }
    fn mv_post(&self, e: &Enc, cls: u32, segs: &[Seg], post: MvArgs) {
        let mut a = MvArgs { nseg: segs.len() as u32, eps: self.eps, ..post };
        let mut tg = 0u32;
        for (i, s) in segs.iter().enumerate() {
            a.seg[i] = *s;
            a.seg[i].tg_start = tg;
            tg += s.nrows.div_ceil(8);
        }
        self.go(e, cls, "k_mv", &a, (tg as usize, 1, 1), 128);
    }
    /// k_mv for the `n` lanes of a decode batch (segments at lane 0's offsets; lane j's are `j * ar.total` further)
    fn mvb(&self, e: &Enc, cls: u32, segs: &[Seg], post: MvArgs, n: usize) {
        if self.skip.get() & (1 << cls) != 0 {
            return;
        }
        let mut a = MvArgs { nseg: segs.len() as u32, eps: self.eps, ..post };
        let mut tg = 0u32;
        for (i, s) in segs.iter().enumerate() {
            assert!(s.epi == 0);
            a.seg[i] = *s;
            a.seg[i].tg_start = tg;
            tg += s.nrows.div_ceil(8);
        }
        e.tag(cls);
        e.pso(&self.gpu.pso("k_mvb"));
        e.bytes(&a, 5);
        e.bytes(&[n as u32, self.ar.total], 8);
        e.dispatch((tg as usize, 1, 1), 128);
        e.barrier();
    }
    /// decode: one token, the decode arena's layout
    fn mix(&self, e: &Enc, cls: u32, jobs: &[MixJob]) {
        self.mix_impl(e, cls, jobs, 1, false);
    }
    /// prefill: `t` tokens in the batch arena's layout. A batch of one token is still a batch: its jobs carry the batch
    /// layout (token stride, fp16 outputs), which the decode kernel does not read.
    fn mix_t(&self, e: &Enc, cls: u32, jobs: &[MixJob], t: usize) {
        self.mix_impl(e, cls, jobs, t, true);
    }
    fn mix_impl(&self, e: &Enc, cls: u32, jobs: &[MixJob], t: usize, batch: bool) {
        if self.skip.get() & (1 << cls) != 0 {
            return;
        }
        if batch && fast_paths::batched_mix_gate(switches::env("INK_OLD_MIXB")).is_on() {
            // Several jobs of one mix (the loop controllers' attention mix is two) share one dispatch.
            // k_mix_wave runs the same specialized bodies; a job shape it does not have falls back to one launch each.
            let wave = dec_fixed_cost_on()
                && jobs.len() > 1
                && jobs.iter().all(|j| j.q_off < 0 || ((1..=6).contains(&j.n_s) && matches!(j.n_q, 1 | 3 | 4)));
            if wave {
                let js: Vec<MixJob> = jobs.iter().map(|j| MixJob { ntok: t as u32, ..*j }).collect();
                e.tag(cls);
                e.pso(&self.gpu.pso("k_mix_wave"));
                e.bytes_slice(&js, 5);
                e.dispatch((t.div_ceil(4), js.len(), 1), 128);
                self.mix_wave_dispatches.set(self.mix_wave_dispatches.get() + 1);
            } else {
                for j in jobs {
                    let j = MixJob { ntok: t as u32, ..*j };
                    let name = if j.q_off < 0 { "k_mix_b_id".to_string() } else { format!("k_mix_b_{}_{}", j.n_s, j.n_q) };
                    e.tag(cls);
                    e.pso(&self.gpu.pso(&name));
                    e.bytes(&j, 5);
                    e.dispatch((t.div_ceil(4), 1, 1), 128);
                }
            }
            e.barrier();
            return;
        }
        e.tag(cls);
        e.pso(&self.gpu.pso("k_mix"));
        e.bytes_slice(jobs, 5);
        e.dispatch((jobs.len(), t, 1), 768);
        e.barrier();
    }
    fn mix_job(&self, states: &[usize], q_off: i32, n_q: u32, outs: &[u32], norms: &[i32]) -> MixJob {
        let offs: Vec<u32> = states.iter().map(|&s| self.v(s)).collect();
        self.mix_job_off(&offs, q_off, n_q, outs, norms, 0)
    }
    fn mix_job_off(&self, states: &[u32], q_off: i32, n_q: u32, outs: &[u32], norms: &[i32], tstride: u32) -> MixJob {
        let mut j = MixJob { n_s: states.len() as u32, n_q, q_off, eps: self.eps, tstride, ..Default::default() };
        assert!(states.len() <= 6);
        for (i, &s) in states.iter().enumerate() {
            j.s_off[i] = s;
        }
        for i in 0..4 {
            j.norm_off[i] = -1;
            j.ncopy[i] = [-1; 3];
            j.hcopy[i] = [-1; 3];
            j.hout[i] = -1;
        }
        j.hstride = (2 * E) as u32;
        for (i, &o) in outs.iter().enumerate() {
            j.out_off[i] = o;
        }
        for (i, &n) in norms.iter().enumerate() {
            j.norm_off[i] = n;
        }
        j
    }
    /// loop controllers, then RMSNorm of each controlled vector (norm weight w, written to out)
    /// decode loop controllers: g = D.cat[j] (bf16 matvec on the mix kernel's normalized copies), then gain/forget apply
    /// with the RMSNorm fused into the last threadgroup of each controller
    fn ctrl_dec(&self, e: &Enc, jobs: &[CtrlJob]) {
        let ar = self.ar_at();
        let segs: Vec<Seg> = jobs
            .iter()
            .map(|j| {
                let c = ar.ctrlg.iter().position(|&o| o == j.out_off).unwrap();
                Self::seg_pb(j.d_off, 64, (2 * E) as u32, ar.cat[c], j.out_off)
            })
            .collect();
        self.mv(e, C_CTRLD, &segs);
        let mut a = CtrlArgs { n_c: jobs.len() as u32, ..Default::default() };
        for (i, j) in jobs.iter().enumerate() {
            a.job[i] = *j;
        }
        self.go(e, C_CTRLA, "k_ctrl_apply", &a, (E / 32, jobs.len(), 1), 256);
    }

    fn gemm(&self, e: &Enc, cls: u32, segs: &[GSeg], t: usize) {
        let mut a = GemmArgs { nseg: segs.len() as u32, t: t as u32, ..Default::default() };
        // A GEMM with enough rows to fill the GPU on k_gemm's own tiles (the output head) keeps them.
        let rows: u32 = segs.iter().map(|s| s.nrows).sum();
        let small = self.small_t_gemm(t) && rows <= GM_DEC_MAX_ROWS;
        let rows_per_tile = if small { GM_DEC_ROWS } else { 64 };
        let mut tiles = 0u32;
        for (i, sg) in segs.iter().enumerate() {
            a.seg[i] = *sg;
            a.seg[i].tile_start = tiles;
            tiles += sg.nrows.div_ceil(rows_per_tile);
        }
        if small {
            // k_gemm's per-output MMA chain over 32-row tiles (prefill.metal)
            self.go(e, cls, "k_gemm_dec", &a, (tiles as usize, 1, 1), 128);
            return;
        }
        self.go(e, cls, if self.tensor { "k_gemm_t" } else { "k_gemm" }, &a, (tiles as usize, t.div_ceil(32), 1), 128);
    }
    /// batched loop controllers as GEMMs: g = D.[u^;m^] (split-input GEMM over the mix kernel's normalized copies),
    /// gain/forget pre-activations = G.g, F.g (K=64 GEMM), then a fused apply + RMSNorm per token
    /// jobs: (controller index c, loop weights, u_off, m_off, out_off, norm weight)
    /// fp16 path: the mix kernels already wrote [u^ | m^] as half into cath; `hout[i]` receives job i's output as half
    /// (`nof32[i]`: only as half)
    fn ctrl_b(&self, e: &Enc, lw: &LoopW, jobs: &[(usize, u32, u32, u32, u32)], t: usize, hout: &[(u32, bool)], dec: bool) {
        let b = self.ba.get();
        let pb = |off: u32, rows: u32, k: u32, in_off: u32, in2: u32, out: u32| GSeg {
            w_lo: off,
            w_hi: 0,
            row_bytes: k * 2,
            wtype: T_BF16,
            nrows: rows,
            k,
            in_off,
            out_off: out,
            ldo: rows,
            wsrc: 1,
            in2,
            ..Default::default()
        };
        if self.hgemm {
            let fuse_down_half = ctrl_down_direct_half(self.skip.get());
            let down: Vec<HSeg> = jobs
                .iter()
                .map(|&(c, _, _, _, _)| {
                    let mut sg = Self::hseg_pb(
                        lw.down[c],
                        64,
                        (2 * E) as u32,
                        b.cath[c],
                        if fuse_down_half { b.gh[c] } else { b.ctrlg[c] },
                    );
                    sg.hout = fuse_down_half as u32;
                    sg.wtype = self.side_type();
                    sg
                })
                .collect();
            // A verify step (DSpark / prompt lookup, `dec == false`, 1 + k rows) takes the decode-sized GEMM like the
            // QKV, output and router projections do; `k_gemm_dec_sg4*` writes each row's bits independently of `t`.
            self.gemm_h_dec(e, C_CTRLD, &down, t, Self::want_decode_sized(dec, self.verify_record.get(), t));
            if !fuse_down_half {
                for &(c, _, _, _, _) in jobs {
                    self.tohalf(e, C_CTRLA, b.ctrlg[c], 64, b.gh[c], 64, 64, t, None);
                }
                e.barrier();
            }
            // gain/forget GEMM with the apply fused into its epilogue: raw (un-normalized) outputs land in gain_o
            let mut ga = CtrlGfArgs { t: t as u32, njobs: jobs.len() as u32, ..Default::default() };
            for (i, &(c, u, m, _, _)) in jobs.iter().enumerate() {
                ga.job[i] = CtrlGfJob {
                    gain_w: lw.gain[c],
                    forget_w: lw.forget[c],
                    gh_off: b.gh[c],
                    u_off: u,
                    m_off: m,
                    raw_off: b.gain_o[c],
                    pad: [0; 2],
                };
            }
            self.go(e, C_CTRLA, "k_ctrl_gf", &ga, (t.div_ceil(128), jobs.len() * (E / 32), 1), 256);
        } else {
            let down: Vec<GSeg> = jobs
                .iter()
                .map(|&(c, _, _, _, _)| pb(lw.down[c], 64, (2 * E) as u32, b.cat_u[c], b.cat_m[c], b.ctrlg[c]))
                .collect();
            self.gemm(e, C_CTRLD, &down, t);
            let mut gf = Vec::new();
            for &(c, _, _, _, _) in jobs {
                gf.push(pb(lw.gain[c], E as u32, 64, b.ctrlg[c], 0, b.gain_o[c]));
                gf.push(pb(lw.forget[c], E as u32, 64, b.ctrlg[c], 0, b.forget_o[c]));
            }
            self.gemm(e, C_CTRLA, &gf, t);
        }
        let mut a = CtrlBArgs { n: jobs.len() as u32, ..Default::default() };
        for (i, &(c, u, m, out, nw)) in jobs.iter().enumerate() {
            let (h, nof) = hout.get(i).map(|&(h, n)| (h as i32, n as u32)).unwrap_or((-1, 0));
            a.job[i] = if self.hgemm {
                CtrlBJob {
                    u_off: b.gain_o[c],
                    m_off: u32::MAX,
                    g_off: 0,
                    f_off: 0,
                    out_off: out,
                    norm_w: nw,
                    h_off: h,
                    nof32: nof,
                }
            } else {
                CtrlBJob {
                    u_off: u,
                    m_off: m,
                    g_off: b.gain_o[c],
                    f_off: b.forget_o[c],
                    out_off: out,
                    norm_w: nw,
                    h_off: h,
                    nof32: nof,
                }
            };
        }
        self.go(e, C_CTRLN, "k_ctrl_apply_b", &a, (t, jobs.len(), 1), 256);
    }

    /// Copy each span's tail rows of a `words`-wide array between the batch layout (`batch`, row stride `batch_stride`
    /// words) and the compact layout of a multi-span tail trim (`compact`, stride `words`): `gather` moves batch to
    /// compact, otherwise compact to batch. No barrier: copies into distinct arrays may run together.
    #[allow(clippy::too_many_arguments)]
    fn tail_copy(
        &self,
        e: &Enc,
        plan: &TailPlan,
        row0: &[usize],
        gather: bool,
        batch: u32,
        batch_stride: usize,
        compact: u32,
        words: usize,
    ) {
        let table = plan.copy_table(row0, gather);
        let mut a = RowCopyArgs {
            src_off: if gather { batch } else { compact },
            dst_off: if gather { compact } else { batch },
            words: words as u32,
            src_stride: if gather { batch_stride } else { words } as u32,
            dst_stride: if gather { words } else { batch_stride } as u32,
            nspan: table.len() as u32,
            pad: [0; 2],
            sp: [RowCopySpan::default(); MAX_SPANS],
        };
        a.sp[..table.len()].copy_from_slice(&table);
        let max_rows = plan.spans.iter().map(|s| s.rows).max().unwrap_or(0);
        self.go_nb(e, C_GATHER, "k_rowcopy", &a, (words.div_ceil(256), max_rows, table.len()), 256);
    }

    /// f32 [rows][k] (row stride src_stride, optional row gather) -> half [rows][dst_stride] at dst
    #[allow(clippy::too_many_arguments)]
    fn tohalf(
        &self,
        e: &Enc,
        cls: u32,
        src: u32,
        src_stride: usize,
        dst: u32,
        dst_stride: usize,
        k: usize,
        rows: usize,
        perm: Option<u32>,
    ) {
        self.tohalf_x(e, cls, src, src_stride, dst, dst_stride, k, rows, perm, false)
    }
    /// `half_src`: the source is already half (row stride in halves): a plain (gathered) copy
    #[allow(clippy::too_many_arguments)]
    fn tohalf_x(
        &self,
        e: &Enc,
        cls: u32,
        src: u32,
        src_stride: usize,
        dst: u32,
        dst_stride: usize,
        k: usize,
        rows: usize,
        perm: Option<u32>,
        half_src: bool,
    ) {
        let a = ToHalfArgs {
            src_off: src,
            dst_off: dst,
            k: k as u32,
            rows: rows as u32,
            perm_off: perm.unwrap_or(0),
            gather: perm.is_some() as u32 | (half_src as u32) << 1,
            src_stride: src_stride as u32,
            dst_stride: dst_stride as u32,
        };
        if self.skip.get() & (1 << cls) != 0 {
            return;
        }
        e.tag(cls);
        e.pso(&self.gpu.pso("k_tohalf"));
        e.bytes(&a, 5);
        e.dispatch((k.div_ceil(1024), rows, 1), 256);
    }
    /// fp16-activation tensor GEMM over segments (weight, wsrc, half input, output, ldo); barrier after
    fn gemm_h(&self, e: &Enc, cls: u32, segs: &[HSeg], t: usize) {
        if segs.iter().any(packed::is_packed_projection) {
            return self.gemm_packed(e, cls, segs, t, false);
        }
        let mut a = GemmHArgs { nseg: segs.len() as u32, t: t as u32, ..Default::default() };
        let mut tiles = 0u32;
        for (i, sg) in segs.iter().enumerate() {
            a.seg[i] = *sg;
            a.seg[i].tile_start = tiles;
            tiles += sg.nrows.div_ceil(64);
        }
        if t > 64 {
            self.go(e, cls, "k_gemm_sg8", &a, (t.div_ceil(128), tiles as usize, 1), 256);
        } else {
            self.go(e, cls, "k_gemm_sg4", &a, (1, tiles as usize, 1), 128);
        }
    }
    /// True when `rows` should take the decode-sized GEMM and grouped MoE kernels.
    /// A DSpark verify step has `dec == false` and `t = 1 + k` rows (often 4..=32). Keying
    /// those kernels on `dec` alone sends that step through the 32-row padded prefill MoE path.
    fn want_decode_sized(dec: bool, verify: bool, rows: usize) -> bool {
        (dec || verify) && rows <= MAX_SPANS
    }

    fn gemm_h_dec(&self, e: &Enc, cls: u32, segs: &[HSeg], t: usize, dec: bool) {
        if segs.iter().any(packed::is_packed_projection) {
            return self.gemm_packed(e, cls, segs, t, dec);
        }
        if !dec || t > MAX_SPANS || !fast_paths::decode_gemm_gate(switches::env("INK_OLD_MOE_DEC")).is_on() {
            self.gemm_h(e, cls, segs, t);
            return;
        }
        let mut a = GemmHArgs { nseg: segs.len() as u32, t: t as u32, ..Default::default() };
        let mut tiles = 0u32;
        for (i, sg) in segs.iter().enumerate() {
            a.seg[i] = *sg;
            a.seg[i].tile_start = tiles;
            tiles += sg.nrows.div_ceil(16);
        }
        if self.q8_four_outputs.get() && !self.exact && (2..=8).contains(&t) && segs.iter().all(|s| s.wtype == T_Q8_0) {
            self.go(e, cls, "k_gemm_q8_four_outputs", &a, (t, tiles as usize, 1), 128);
            return;
        }
        if t > 64 {
            self.go(e, cls, "k_gemm_dec_sg8", &a, (t.div_ceil(128), tiles as usize, 1), 256);
        } else {
            let uniform = segs.iter().all(|sg| sg.wtype == segs[0].wtype);
            let kname = gemm_dec_sg4_kernel_for(segs[0].wtype, segs.len(), uniform, dec_fixed_cost_on());
            self.go(e, cls, kname, &a, (1, tiles as usize, 1), 128);
        }
    }
    /// The adapter of a batch's rows: every span's lane must carry the same one today. Per-row adapters (lanes of one
    /// batch on different adapters) need a row -> adapter table read by `k_lora_a` / `k_lora_b` (see `lora.rs`).
    fn batch_adapter(&self, spans: &[Span]) -> crate::lora::AdapterId {
        let id = spans.first().map_or(crate::lora::NO_ADAPTER, |s| s.lane.adapter.get());
        assert!(
            spans.iter().all(|s| s.lane.adapter.get() == id),
            "lanes on different LoRA adapters in one batch: per-row adapter selection is not wired yet"
        );
        id
    }

    /// Runtime LoRA (`INK_LORA`): `y += scale * B (A x)` for each job, on layer `ip`'s adapter, in two dispatches
    /// (`k_lora_a`: the rank-32 projections as fixed-order k-slice partials; `k_lora_b`: their sum, `B`, the add)
    /// with a barrier after each. Nothing without an adapter.
    pub(crate) fn lora_apply(&self, e: &Enc, cls: u32, adapter: crate::lora::AdapterId, ip: usize, jobs: &[LoraJob]) {
        let Some(lo) = self.lora.get(adapter) else { return };
        let plan = LoraPlan::new(&lo.slots[ip], lo.scale, jobs);
        assert!(
            plan.u_floats <= self.lora.scratch_cap.get(),
            "LoRA scratch holds {} floats, a batch of {} row tiles needs {}",
            self.lora.scratch_cap.get(),
            plan.row_tiles,
            plan.u_floats
        );
        if plan.row_tiles == 0 || self.skip.get() & (1 << cls) != 0 {
            return;
        }
        e.buf(&lo.w, 0, 15);
        e.buf(self.lora.scratch.borrow().as_ref().expect("LoRA scratch"), 0, 16);
        self.go(e, cls, "k_lora_a", &plan.a, plan.grid_a(), 256);
        self.go(e, cls, "k_lora_b", &plan.b, plan.grid_b(), 256);
    }

    fn hseg(w: &QW, xh: u32, out: u32) -> HSeg {
        HSeg {
            w_lo: w.off as u32,
            w_hi: (w.off >> 32) as u32,
            row_bytes: w.row_bytes,
            wtype: w.ty,
            nrows: w.rows,
            k: w.k,
            xh_off: xh,
            out_off: out,
            ldo: w.rows,
            wsrc: u32::from(w.ty == T_BF16),
            ..Default::default()
        }
    }
    /// The 16-bit type of the router and loop-controller matrices in the parameter buffer.
    fn side_type(&self) -> u32 { if self.packed.is_some() { T_F16 } else { T_BF16 } }
    fn hseg_pb(off: u32, rows: u32, k: u32, xh: u32, out: u32) -> HSeg {
        HSeg {
            w_lo: off,
            w_hi: 0,
            row_bytes: k * 2,
            wtype: T_BF16,
            nrows: rows,
            k,
            xh_off: xh,
            out_off: out,
            ldo: rows,
            wsrc: 1,
            ..Default::default()
        }
    }

    fn gseg(w: &QW, in_off: u32, out_off: u32) -> GSeg {
        GSeg {
            w_lo: w.off as u32,
            w_hi: (w.off >> 32) as u32,
            row_bytes: w.row_bytes,
            wtype: w.ty,
            nrows: w.rows,
            k: w.k,
            in_off,
            out_off,
            ldo: w.rows,
            wsrc: u32::from(w.ty == T_BF16),
            ..Default::default()
        }
    }

    /// Encode one decode step for each of `lanes` (lane, position of the token it decodes) in one command buffer, through
    /// the decode path: every lane runs today's single-stream kernels on its own copy of the decode arena with its own
    /// buffers bound, layer by layer, so each lane's numbers are exactly what it gets decoding alone. Logits for each lane
    /// land in its arena (`dbatch_logits`). Needs `ensure_dbatch(lanes.len())`; no disk tier, no pruning.
    /// This is the decode-path reference the `dbatch` harness checks (`INK_DB_OLD`), not the serving path:
    /// `inky serve` decodes through `encode_decode`.
    pub fn encode_dbatch(&self, cb: &CmdBuf, lanes: &[(&Lane, usize)], logits: bool) {
        self.guided_logit_rows.set(0);
        let n = lanes.len();
        let lane_ptrs: Vec<usize> = lanes.iter().map(|&(l, _)| std::ptr::from_ref(l) as usize).collect();
        check_distinct_lane_ptrs(&lane_ptrs).unwrap_or_else(|err| panic!("{err}"));
        let (start, tot) = (self.dstart.get(), self.ar.total);
        assert!(
            n >= 1
                && start >= self.ar.total
                && start >= self.ba.get().end
                && self.act.borrow().length() >= (start + n as u32 * tot) as usize * 4,
            "decode batch arenas: call ensure_dbatch() after ensure_batch()"
        );
        for (l, pos) in lanes {
            assert!(
                l.tier.is_none() && l.prune.borrow().is_none() && *pos < self.on(l).kv_capacity(),
                "K/V capacity: call reserve() first"
            );
        }
        let base = |j: usize| start + j as u32 * tot;
        let mut cx = Cx { e: Enc::new(cb), cb: None, prior: Vec::new() };
        self.bind_eng(&cx.e);
        for (j, (l, pos)) in lanes.iter().enumerate() {
            self.abase.set(base(j));
            self.bind_lane(&cx.e, l);
            let ea = EmbedArgs {
                emb_lo: self.tok_embd.off as u32,
                emb_hi: (self.tok_embd.off >> 32) as u32,
                row_bytes: self.tok_embd.row_bytes,
                norm_off: self.tok_norm,
                out0: self.v(0),
                out1: self.v(0),
                tok_index: *pos as u32,
                eps: self.eps,
            };
            self.go(&cx.e, C_EMBED, "k_embed", &ea, (1, 1, 1), 256);
        }
        // the residual bookkeeping is the same for every lane: run it once per layer, and every lane's layer from it
        let (mut cur, mut blocks, mut va, mut exec) =
            (0usize, Vec::<usize>::new(), VecAlloc { next: 1, n: N_VEC }, 0usize);
        let stage_a = std::env::var("INK_DBATCH_A").is_ok();
        let mut layer_all = |cx: &mut Cx,
                             cur: &mut usize,
                             blocks: &mut Vec<usize>,
                             va: &mut VecAlloc,
                             slot: usize,
                             ip: usize,
                             msg: Option<(usize, usize)>,
                             pinned: &[usize]| {
            if !stage_a {
                *cur = self.layer_db(&cx.e, lanes, start, exec, slot, ip, *cur, blocks, msg, va, pinned);
                exec += 1;
                return;
            }
            let mut after = None;
            for (j, (l, pos)) in lanes.iter().enumerate() {
                self.abase.set(base(j));
                self.bind_lane(&cx.e, l);
                self.done.set(exec);
                let (mut b2, mut v2) = (blocks.clone(), va.clone());
                let c2 = self.on(l).layer(cx, *pos, slot, ip, *cur, &mut b2, msg, &mut v2, pinned);
                after = Some((c2, b2, v2));
            }
            let (c2, b2, v2) = after.unwrap();
            *cur = c2;
            *blocks = b2;
            *va = v2;
            exec += 1;
        };
        for ip in 0..LOOP_START {
            layer_all(&mut cx, &mut cur, &mut blocks, &mut va, ip, ip, None, &[]);
        }
        let prelude = cur;
        let prelude_blocks = blocks.clone();
        let mut bank = (0usize, 0usize);
        for pass in 0..N_PASS {
            if pass > 0 {
                cur = prelude;
                blocks = prelude_blocks.clone();
            }
            let msg = if pass > 0 { Some(bank) } else { None };
            let pinned: Vec<usize> = {
                let mut p = vec![prelude];
                if pass > 0 {
                    p.push(bank.0);
                    p.push(bank.1);
                }
                p
            };
            for ip in LOOP_START..LOOP_END {
                layer_all(&mut cx, &mut cur, &mut blocks, &mut va, slot_of(pass, ip), ip, msg, &pinned);
            }
            bank = (*blocks.get(prelude_blocks.len() + 1).unwrap_or(&0), cur);
            if hidden_strength() > 0.0 {
                for j in 0..n {
                    let v = |i| base(j) + Arena::vec(i);
                    self.hidden_loop_boundary(&cx.e, pass, [v(bank.0), v(bank.1)], [v(N_VEC), v(N_VEC + 1)], 1);
                }
            }
        }
        for ip in LOOP_END..N_PHYS {
            layer_all(&mut cx, &mut cur, &mut blocks, &mut va, ip, ip, None, &[]);
        }
        if logits {
            self.abase.set(base(0));
            let ar = self.ar_at();
            let mut st = blocks.clone();
            st.push(cur);
            let mut jb = self.mix_job(&st, self.output_res_query as i32, 1, &[ar.fout], &[self.output_norm as i32]);
            jb.tstride = tot;
            self.mix_impl(&cx.e, C_OMIX, &[jb], n, false);
            self.mvb(&cx.e, C_LMHEAD, &[Engine::seg(&self.output, ar.fout, ar.logits)], MvArgs::default(), n);
        }
        self.abase.set(0);
        cx.e.end();
    }

    /// One layer execution of a decode batch: the decode path's layer for every lane, with the row-wise work (mixes,
    /// projections, output projection, router) run once over all lanes and the rest per lane. Each lane's arithmetic is
    /// the decode path's, so its numbers are exactly what it gets decoding alone.
    #[allow(clippy::too_many_arguments)]
    fn layer_db(
        &self,
        e: &Enc,
        lanes: &[(&Lane, usize)],
        start: u32,
        exec: usize,
        slot: usize,
        ip: usize,
        cur: usize,
        blocks: &mut Vec<usize>,
        msg: Option<(usize, usize)>,
        va: &mut VecAlloc,
        pinned: &[usize],
    ) -> usize {
        assert!(
            self.lora.is_empty(),
            "INK_LORA applies on the batched span path (encode_spans / encode_decode / verify); the single-stream path has no LoRA"
        );
        let n = lanes.len();
        let tot = self.ar.total;
        let at = |j: usize| self.abase.set(start + j as u32 * tot);
        let l = &self.layers[ip];
        let ctl = msg.map(|_| &self.loops[ip - LOOP_START]);
        let cs_slot = (slot * NCH * 3) as u32;
        let ts = |mut j: MixJob| {
            j.tstride = tot;
            j
        };
        at(0);
        let ar = self.ar_at();
        // ---- attention inputs: depth mix (+ loop control) -> normalized q/k/v inputs
        let norms: [i32; 3] = if l.swa { [l.attn_norm; 3] } else { [l.q_inp_norm, l.k_inp_norm, l.v_inp_norm] };
        let mut st = blocks.clone();
        st.push(cur);
        let nq = if l.attn_res_query >= 0 { l.n_attn_q } else { 1 };
        let xin: [u32; 3];
        if let Some(lw) = ctl {
            let (b0, b1) = msg.unwrap();
            let mut ja = self.mix_job(&st, l.attn_res_query, nq, &ar.inp[..nq as usize], &[]);
            if l.swa {
                ja.ncopy[0] = [ar.cat[0] as i32, ar.cat[1] as i32, ar.cat[2] as i32];
            } else {
                for j in 0..3 {
                    ja.ncopy[j][0] = ar.cat[j] as i32;
                }
            }
            let mut jm = self.mix_job(&[b0, b1], lw.msg_query as i32, 4, &ar.msg, &[]);
            for j in 0..4 {
                jm.ncopy[j][0] = (ar.cat[j] + E as u32) as i32;
            }
            self.mix_impl(e, C_MIXA, &[ts(ja), ts(jm)], n, false);
            for jl in 0..n {
                at(jl);
                let ar = self.ar_at();
                let mut cj = Vec::new();
                for (j, &norm_w) in norms.iter().enumerate() {
                    let u = if l.swa { ar.inp[0] } else { ar.inp[j] };
                    cj.push(CtrlJob {
                        u_off: u,
                        m_off: ar.msg[j],
                        d_off: lw.down[j],
                        out_off: ar.ctrlg[j],
                        gain_off: lw.gain[j],
                        forget_off: lw.forget[j],
                        res_out: ar.cin[j],
                        ss_off: ar.ssp[j],
                        norm_w,
                        ctr: 8 + j as u32,
                    });
                }
                self.ctrl_dec(e, &cj);
            }
            at(0);
            xin = ar.cin;
        } else {
            let nn: Vec<i32> = if l.swa { vec![l.attn_norm] } else { norms.to_vec() };
            self.mix_impl(
                e,
                C_MIXA,
                &[ts(self.mix_job(&st, l.attn_res_query, nq, &ar.inp[..nq as usize], &nn))],
                n,
                false,
            );
            xin = if l.swa { [ar.inp[0]; 3] } else { [ar.inp[0], ar.inp[1], ar.inp[2]] };
        }
        // ---- fused projections, once for every lane
        let mut segs = vec![
            Engine::seg(&l.wq, xin[0], ar.q),
            Engine::seg(&l.wgate, xin[0], ar.gate),
            Engine::seg(&l.wrel, xin[0], ar.rel),
            Engine::seg(&l.wsink, xin[0], ar.sink),
            Engine::seg(&l.wk, xin[1], ar.k),
            Engine::seg(&l.wv, xin[2], ar.v),
        ];
        if let (Some(kp), Some(vp)) = (&l.kconvp, &l.vconvp) {
            segs.push(Engine::seg(kp, xin[1], ar.kdyn));
            segs.push(Engine::seg(vp, xin[2], ar.vdyn));
        }
        self.mvb(e, C_QKV, &segs, MvArgs::default(), n);
        // ---- attention (split-K, fused K/V conv and cache write) per lane, on the lane's cache and state
        for (jl, (lane, pos)) in lanes.iter().enumerate() {
            at(jl);
            let ar = self.ar_at();
            let run = self.on(lane);
            self.bind_lane(e, lane);
            let pos = *pos;
            let (kb, vb, kcap) = run.kv_slot(slot);
            let tau =
                if l.swa { 1.0 } else { 1.0 + self.log_alpha * (((pos + 1) as f32 / self.log_floor).max(1.0)).ln() };
            let slot_bits = if self.kv4 { (slot as u32) << 8 } else { 0 };
            let base = AttnArgs {
                pos: pos as u32,
                cap: kcap,
                k_base: kb,
                v_base: vb,
                cs_off: cs_slot,
                q_off: ar.q,
                k_off: ar.k,
                v_off: ar.v,
                r_off: ar.rel,
                sink_off: ar.sink,
                kdyn_off: if l.swa { -1 } else { ar.kdyn as i32 },
                vdyn_off: if l.swa { -1 } else { ar.vdyn as i32 },
                part_off: ar.part,
                kconv_w: l.k_conv,
                vconv_w: l.v_conv,
                qclip_w: l.q_clip,
                relclip_w: l.rel_clip,
                relbias_w: l.rel_bias,
                tau,
                ctr: 0,
                gate_off: ar.gate,
                out_off: ar.attn_g,
                gstr: if self.kv4 { kcap } else { kcap * HD as u32 },
                istr: if self.kv4 { 1 } else { HD as u32 },
                ..Default::default()
            };
            run.bind_kv(e, l.swa);
            let nsplit = if !l.swa {
                let fp = full_attn_decode_plan(pos, self.max_ctx, self.full_attn_budget());
                if fp.recent_start > 0 {
                    let (recent_kps, recent_splits, rel_flag) = full_attn_layer2_recent_splits(pos, self.max_ctx, fp);
                    let total_splits = 1 + recent_splits;
                    let a_sink = AttnArgs {
                        nkeys: FULL_ATTN_SINK as u32,
                        first_pos: 0,
                        ring: 0,
                        kps: FULL_ATTN_SINK as u32,
                        nsplit: total_splits as u32,
                        sp0: 0,
                        noown: 1,
                        pad: 1 | 4 | slot_bits,
                        ..base
                    };
                    self.go(e, C_ATTN, "k_attn", &a_sink, (1, NKV, 1), 128);
                    let a_rec = AttnArgs {
                        nkeys: (pos + 1 - fp.recent_start) as u32,
                        first_pos: fp.recent_start as u32,
                        ring: 0,
                        kps: recent_kps as u32,
                        nsplit: total_splits as u32,
                        sp0: 1,
                        noown: 0,
                        pad: 1 | rel_flag | slot_bits,
                        ..base
                    };
                    self.go(e, C_ATTN, "k_attn", &a_rec, (recent_splits, NKV, 1), 128);
                    total_splits
                } else {
                    let (first_pos, kps, _sp_lo, nsplit) = decode_split_grid(false, pos, self.max_ctx);
                    let nkeys = pos + 1 - first_pos;
                    let aa = AttnArgs {
                        nkeys: nkeys as u32,
                        first_pos: first_pos as u32,
                        ring: 0,
                        kps: kps as u32,
                        nsplit: nsplit as u32,
                        pad: (self.sep_comb as u32) | slot_bits,
                        ..base
                    };
                    self.go(e, C_ATTN, "k_attn", &aa, (nsplit, NKV, 1), 128);
                    nsplit
                }
            } else {
                let (first_pos, kps, _sp_lo, nsplit) = decode_split_grid(true, pos, self.max_ctx);
                let nkeys = pos + 1 - first_pos;
                let aa = AttnArgs {
                    nkeys: nkeys as u32,
                    first_pos: first_pos as u32,
                    ring: 1,
                    kps: kps as u32,
                    nsplit: nsplit as u32,
                    pad: (self.sep_comb as u32) | slot_bits,
                    ..base
                };
                self.go(e, C_ATTN, "k_attn", &aa, (nsplit, NKV, 1), 128);
                nsplit
            };
            if self.sep_comb || (!l.swa && self.full_attn_budget().is_some_and(|b| pos + 1 > b)) {
                let ca = CombineArgs {
                    part_off: ar.part,
                    nsplit: nsplit as u32,
                    gate_off: ar.gate,
                    out_off: ar.attn_g,
                    hout: 0,
                    pad: if self.kv4 { [slot as u32, 0, 0] } else { [0; 3] },
                };
                self.go(e, C_COMB, "k_attn_combine", &ca, (NH, 1, 1), 128);
            }
        }
        at(0);
        // ---- output projection once for every lane, then each lane's post-conv (+ residual) on its own state
        let block_start = ip.is_multiple_of(BLOCK);
        let mut live: Vec<usize> = blocks.clone();
        live.push(cur);
        live.extend_from_slice(pinned);
        let mid = va.alloc(&live);
        self.mvb(e, C_WO, &[Engine::seg(&l.wo, ar.attn_g, self.v(mid))], MvArgs::default(), n);
        for (jl, (lane, _)) in lanes.iter().enumerate() {
            at(jl);
            self.bind_lane(e, lane);
            let ea = EpiArgs {
                out_off: self.v(mid),
                res_off: if block_start { -1 } else { self.v(cur) as i32 },
                cs_off: cs_slot + (2 * NKV * HD * 3) as u32,
                convw_off: l.attn_post_conv,
                n: E as u32,
                pad: [0; 3],
            };
            self.go(e, C_WO, "k_epi", &ea, (E.div_ceil(256), 1, 1), 256);
        }
        at(0);
        if block_start {
            blocks.push(cur);
        }
        // ---- FFN input: depth mix (+ control) -> normalized
        let mut st = blocks.clone();
        st.push(mid);
        let x_off = if let Some(lw) = ctl {
            let mut jf = self.mix_job(&st, l.ffn_res_query as i32, 1, &[ar.fin], &[]);
            jf.ncopy[0][0] = ar.cat[3] as i32;
            self.mix_impl(e, C_MIXF, &[ts(jf)], n, false);
            for jl in 0..n {
                at(jl);
                let ar = self.ar_at();
                self.ctrl_dec(
                    e,
                    &[CtrlJob {
                        u_off: ar.fin,
                        m_off: ar.msg[3],
                        d_off: lw.down[3],
                        out_off: ar.ctrlg[3],
                        gain_off: lw.gain[3],
                        forget_off: lw.forget[3],
                        res_out: ar.finc,
                        ss_off: ar.ssp[3],
                        norm_w: l.ffn_norm as i32,
                        ctr: 11,
                    }],
                );
            }
            at(0);
            ar.finc
        } else {
            self.mix_impl(
                e,
                C_MIXF,
                &[ts(self.mix_job(&st, l.ffn_res_query as i32, 1, &[ar.fin], &[l.ffn_norm as i32]))],
                n,
                false,
            );
            ar.fin
        };
        // ---- router with fused top-k, once for every lane
        assert!(!self.sep_topk);
        let sel = ar.sel_log + (exec * 16) as u32;
        let rpost =
            MvArgs { post: 1, ctr: 12, bias_off: l.exp_bias, sel_off: sel, wscale: self.wscale, ..Default::default() };
        self.mvb(e, C_ROUTER, &[Engine::seg_pb(l.router, NEXP as u32, E as u32, x_off, ar.rlog)], rpost, n);
        let mut live: Vec<usize> = blocks.clone();
        live.push(mid);
        live.extend_from_slice(pinned);
        let out = va.alloc(&live);
        // ---- experts per lane (the down projection's epilogue updates the lane's state)
        for (jl, (lane, _)) in lanes.iter().enumerate() {
            at(jl);
            let ar = self.ar_at();
            self.bind_lane(e, lane);
            let sel = ar.sel_log + (exec * 16) as u32;
            let x = if ctl.is_some() { ar.finc } else { ar.fin };
            let ma = MoeArgs {
                logits_off: ar.rlog,
                bias_off: l.exp_bias,
                sel_off: sel,
                x_off: x,
                norm_off: -1,
                ss_off: -1,
                ss_n: 0,
                eps: self.eps,
                gu_lo: l.gu.off as u32,
                gu_hi: (l.gu.off >> 32) as u32,
                gu_expert_bytes: l.gu.expert_bytes as u32,
                gu_row_bytes: l.gu.row_bytes,
                act_off: ar.act,
                wscale: self.wscale,
                beta: self.situ_beta,
                lbeta: self.situ_lbeta,
                dn_lo: l.dn.off as u32,
                dn_hi: (l.dn.off >> 32) as u32,
                dn_expert_bytes: l.dn.expert_bytes as u32,
                dn_row_bytes: l.dn.row_bytes,
                dn_type: l.dn.ty,
                out_off: self.v(out),
                res_off: self.v(mid) as i32,
                cs_off: cs_slot + ((2 * NKV * HD + E) * 3) as u32,
                convw_off: l.ffn_post_conv,
                gu_type: l.gu.ty,
                gu_gs_lo: l.gu.gs as u32,
                gu_gs_hi: (l.gu.gs >> 32) as u32,
                dn_gs_lo: l.dn.gs as u32,
                dn_gs_hi: (l.dn.gs >> 32) as u32,
                no_state_write: 0,
                pad1: 0,
            };
            self.go(e, C_GU, "k_moe_gu", &ma, (FF / 4, TOPK, 1), 128);
            self.go(e, C_DOWN, "k_moe_down", &ma, (E / 4, 1, 1), 64);
        }
        at(0);
        out
    }

    /// Encode one step over `spans`, each lane's positions [p0, p0 + t), as one batch: row-wise work (mixes, controllers,
    /// projections, router, experts) runs once over every span's rows; what couples a row to its lane (embedding, K/V
    /// preparation and cache writes, attention, the convolutions and their state) runs span by span with that lane's
    /// buffers bound. Optionally computes each span's logits (and argmax, written to the lane's tokens) for its last row:
    /// in the decode arena for a single span (`logits()`), in the batch arena for several (`span_logits`).
    pub fn encode_spans(&self, cb: &CmdBuf, spans: &[Span], logits: bool, argmax: bool) {
        self.encode_spans_x(cb, spans, logits, None, argmax, 0, None, None, None, 0);
    }
    /// Encode one prefill step over `spans`, running the final output-matrix projection (`C_OMIX + C_LMHEAD`,
    /// reading the 380 MiB `output.weight` matrix) ONLY for spans `si` where `span_logits[si]` is `true`.
    pub fn encode_spans_logits(&self, cb: &CmdBuf, spans: &[Span], span_logits: &[bool], argmax: bool) {
        assert_eq!(span_logits.len(), spans.len(), "encode_spans_logits: one bool per span");
        let any_logits = span_logits.iter().copied().any(|x| x);
        self.encode_spans_x(cb, spans, any_logits, Some(span_logits), argmax, 0, None, None, None, 0);
    }
    /// Encode one mixed step with leading 1-token decode rows `spans[0..n_dec]` and prefill spans `spans[n_dec..]`,
    /// sharing depth-mix, loop controllers, QKV, O-proj, and MoE across all `n_dec + T_pf` rows while splitting
    /// attention + short-conv state into `k_*_dec` on `0..n_dec` and `k_*_blk` on `n_dec..`.
    pub fn encode_mixed_logits(
        &self,
        cb: &CmdBuf,
        spans: &[Span],
        n_dec: usize,
        span_logits: &[bool],
        omegas: &[f32],
    ) {
        assert!(n_dec <= spans.len(), "encode_mixed_logits: n_dec ({n_dec}) > spans ({})", spans.len());
        assert!(
            spans[..n_dec].iter().all(|s| s.t == 1),
            "encode_mixed_logits: leading decode spans 0..n_dec must have t == 1"
        );
        assert_eq!(span_logits.len(), spans.len(), "encode_mixed_logits: one bool per span");
        assert_eq!(omegas.len(), n_dec, "encode_mixed_logits: one omega per decode span");
        assert!(omegas.iter().all(|&w| w == 0.0), "encode_mixed_logits: LoopCD steps must run homogeneous");
        if n_dec == 0 {
            self.encode_spans_logits(cb, spans, span_logits, false);
            return;
        }
        if n_dec == spans.len() {
            self.encode_decode_with_omegas(cb, spans, true, false, omegas);
            return;
        }
        assert!(
            span_logits[..n_dec].iter().all(|&x| x),
            "encode_mixed_logits: every decode row in 0..n_dec computes logits"
        );
        self.encode_spans_x(cb, spans, true, Some(span_logits), false, n_dec, None, None, None, 0);
    }
    #[cfg(test)]
    pub(crate) fn mixed_step_split_dispatch_enabled() -> bool {
        true
    }
    /// Validate that a speculative verify batch of `n_spans` spans with `k` draft tokens each
    /// (`n_spans * (1 + k)` total positions and logits rows) fits within `MAX_SPANS`, `chunk`,
    /// `ba.cap`, and the batch logits arena `ba.lg_rows` (`<= 128`).
    pub fn check_verify_capacity(&self, n_spans: usize, k: usize) -> Result<usize, String> {
        if n_spans == 0 {
            return Err("verify batch requires at least 1 span".into());
        }
        if n_spans > MAX_SPANS {
            return Err(format!("verify span count {n_spans} exceeds MAX_SPANS ({MAX_SPANS})"));
        }
        let step_len = 1usize.checked_add(k).ok_or_else(|| "verify 1 + k overflowed usize".to_string())?;
        let total_rows =
            n_spans.checked_mul(step_len).ok_or_else(|| "verify total_rows overflowed usize".to_string())?;
        let b = self.ba.get();
        if total_rows > self.chunk || total_rows > b.cap {
            return Err(format!(
                "verify batch needs {total_rows} token rows ({n_spans} spans x {step_len}), exceeding batch arena capacity {} (chunk {})",
                b.cap, self.chunk
            ));
        }
        let lg_rows = b.lg_rows as usize;
        if total_rows > lg_rows {
            return Err(format!(
                "verify batch needs {total_rows} logits rows ({n_spans} spans x (1 + {k})), exceeding lg_rows capacity of {lg_rows}"
            ));
        }
        Ok(total_rows)
    }

    /// Arm the next encoded step to keep, for each `(span index, m)`, that prefill span's convolution state after its
    /// first `m` rows (`1 <= m < t`; a span may keep several). Serve uses it when a span runs through start-point
    /// checkpoints at `p0 + m`: each keeps the state a span ending there would leave in `cs`, read with
    /// [`Self::kept_span_state`] once the step completes. An empty list disarms. Decode and verify spans keep nothing.
    /// Layer passes whose grouped MoE decode took the register-fed class-1 kernels, since load.
    pub fn moe_rg_passes(&self) -> u64 {
        self.moe_rg_passes.get()
    }

    /// Prefill steps whose logits rows ran through one batched LM-head pass, since load.
    pub fn batched_logits_steps(&self) -> u64 {
        self.batched_logits_steps.get()
    }

    pub fn keep_span_states(&self, at: &[(usize, usize)]) {
        let mut slot = self.span_keep.borrow_mut();
        if at.is_empty() {
            if let Some(g) = slot.as_mut() {
                g.at.clear();
                g.lanes.clear();
                g.encoded = false;
            }
            return;
        }
        let bytes = at.len() * CS_STRIDE_BYTES;
        let reuse = slot.as_ref().is_some_and(|g| g.cs.length() >= bytes);
        if !reuse {
            *slot = Some(SpanKeep { cs: self.gpu.buffer(bytes), at: Vec::new(), lanes: Vec::new(), span_t: Vec::new(), encoded: false });
        }
        let g = slot.as_mut().unwrap();
        g.at = at.to_vec();
        g.lanes.clear();
        g.encoded = false;
    }

    /// The last layer's trim start for span `si`: the tail trim's, but no later than `KEEP_TRIM_ROWS` rows before the
    /// first prefix the span keeps. Rows from `ts + 3` on are exact at the FFN post-conv's input (`ts` at the attention
    /// post-conv's), so a kept prefix `m` with `m - 3 >= ts + 3` reads only exact rows.
    fn keep_trim_start(&self, spans: &[Span], si: usize, keeping: bool) -> usize {
        let ts = fast_paths::tail_trim_start(spans[si].t);
        if !keeping {
            return ts;
        }
        let slot = self.span_keep.borrow();
        let first = slot.as_ref().and_then(|g| g.at.iter().filter(|&&(s, _)| s == si).map(|&(_, m)| m).min());
        match first {
            Some(m) => ts.min(m.saturating_sub(KEEP_TRIM_ROWS)),
            None => ts,
        }
    }

    /// Check the armed keeps against this step's spans and start recording; false when none is armed.
    fn arm_span_keep(&self, spans: &[Span], n_dec: usize) -> bool {
        let mut slot = self.span_keep.borrow_mut();
        let Some(g) = slot.as_mut().filter(|g| !g.at.is_empty() && !g.encoded) else { return false };
        g.lanes.clear();
        g.span_t.clear();
        for (k, &(si, m)) in g.at.iter().enumerate() {
            assert!(!g.at[..k].contains(&(si, m)), "span {si} keeps prefix {m} twice");
            assert!(si >= n_dec && si < spans.len(), "kept span {si} is not a prefill span of this step");
            assert!(m >= 1 && m < spans[si].t, "kept prefix {m} is not inside span {si} (t = {})", spans[si].t);
            g.lanes.push(spans[si].lane as *const Lane);
            g.span_t.push(spans[si].t);
        }
        self.span_keep_record.set(true);
        true
    }

    /// The convolution state span `si` of the last armed step had after its first `m` rows, in `get_cs`'s layout. Read
    /// after the step completes; `None` when that span did not keep that prefix.
    pub fn kept_span_state(&self, lane: &Lane, si: usize, m: usize) -> Option<Vec<u8>> {
        let slot = self.span_keep.borrow();
        let g = slot.as_ref()?;
        if !g.encoded {
            return None;
        }
        let k = g.at.iter().position(|&a| a == (si, m))?;
        assert!(std::ptr::eq(g.lanes[k], lane), "kept span {si} belongs to another lane");
        unsafe {
            let src = (g.cs.contents().as_ptr() as *const u8).add(k * CS_STRIDE_BYTES);
            Some(std::slice::from_raw_parts(src, CS_STRIDE_BYTES).to_vec())
        }
    }

    /// Validate verify preconditions and populate [`VerifyKeep`] (`cs`, `kv` undo rows, `tokens_before`,
    /// and `paged_lengths_before`) prior to GPU command-buffer submission.
    pub(crate) fn record_verify_keep(&self, spans: &[Span], k: usize) -> Result<(), String> {
        let _total_rows = self.check_verify_capacity(spans.len(), k)?;
        let t = 1 + k;
        if spans.iter().any(|s| s.t != t) {
            return Err(format!("every verify span must have length 1 + k = {t}"));
        }
        if spans.iter().any(|s| s.lane.tier.is_some()) {
            return Err("verify does not run on a --kv-disk lane".into());
        }
        let blocked = spans[0].lane.use_blocks.get();
        if spans.iter().any(|s| s.lane.use_blocks.get() != blocked) {
            return Err("cannot mix Layer 2 and Layer 3 lanes in one verify step".into());
        }
        if spans.len() > 1 && !self.hgemm {
            return Err("multi-span verify requires the fp16 tensor path".into());
        }
        for i in 0..spans.len() {
            for j in (i + 1)..spans.len() {
                if std::ptr::eq(spans[i].lane, spans[j].lane) {
                    return Err(format!("verify spans {i} and {j} reference the same lane"));
                }
            }
            if !blocked {
                let kv_cap = self.on(spans[i].lane).kv_capacity();
                if spans[i].p0.saturating_add(t) > kv_cap {
                    return Err(format!(
                        "verify span {i} end {} exceeds lane K/V capacity {kv_cap}: call reserve() first",
                        spans[i].p0.saturating_add(t)
                    ));
                }
            }
        }
        let stride = N_SLOT * NCH * 3;
        let cs = self.gpu.buffer(spans.len() * t * stride * 4);
        unsafe {
            std::ptr::write_bytes(cs.contents().as_ptr() as *mut u8, 0, spans.len() * t * stride * 4);
        }
        let mut kept = Vec::with_capacity(spans.len());
        for sp in spans {
            let mut paged_lengths_before = Vec::new();
            if sp.lane.use_blocks.get() {
                let pools = self.block_pool.borrow();
                let tbl = sp.lane.block_table.borrow();
                let lo_b = sp.p0 / crate::blocks::BLOCK;
                let hi_b = (sp.p0 + sp.t - 1) / crate::blocks::BLOCK;
                for b in lo_b..=hi_b {
                    let bi = crate::blocks::BlockIndex::new(b as u32);
                    for kind in [crate::blocks::BlockKind::Full, crate::blocks::BlockKind::Window] {
                        let e = tbl
                            .get(kind, bi)
                            .map_err(|err| format!("verify block index {b} out of range: {err}"))?
                            .ok_or_else(|| format!("verify paged lane missing {kind:?} block {b}"))?;
                        let rec = pools
                            .of(kind)
                            .record(e.slot())
                            .map_err(|err| format!("verify missing slot record for {kind:?} block {b}: {err}"))?;
                        if rec.generation() != e.generation() {
                            return Err(format!("stale {kind:?} block {b} in verify"));
                        }
                        if rec.sealed() {
                            return Err(format!("verify must never write into sealed {kind:?} block {b}"));
                        }
                        paged_lengths_before.push((kind, bi, rec.length()));
                    }
                }
            }
            kept.push(VerifySpan {
                lane: sp.lane as *const Lane,
                p0: sp.p0,
                kv: self.snapshot_kv_positions(sp.lane, sp.p0, sp.t),
                cs_before: self.on(sp.lane).get_cs(),
                tokens_before: (sp.p0..sp.p0 + sp.t).map(|i| self.on(sp.lane).token_at(i)).collect(),
                paged_lengths_before,
                accepted_end: None,
            });
        }
        *self.verify_keep.borrow_mut() = Some(VerifyKeep { cs, stride, t, spans: kept });
        Ok(())
    }

    /// Preserve the completed canonical decode row for the single-lane guided lookup
    /// transaction. Row 1 can then use row 0's strong recurrent state and KV history.
    /// Call only after the command buffer for this row completed successfully.
    pub(crate) fn keep_guided_lookup_row(&self, lane: &Lane, row: usize) {
        let keep = self.verify_keep.borrow();
        let g = keep.as_ref().expect("guided lookup requires a verify transaction");
        assert!(g.spans.len() == 1 && g.t == 2 && row < g.t);
        assert!(std::ptr::eq(g.spans[0].lane, lane));
        assert!(self.span_loopcd(0), "guided lookup must use adaptive target logits");
        lane.with_cs_buf(|buf, off, len| {
            assert_eq!(len, g.stride * 4);
            unsafe {
                std::ptr::copy_nonoverlapping(
                    (buf.contents().as_ptr() as *const u8).add(off),
                    (g.cs.contents().as_ptr() as *mut u8).add(row * len),
                    len,
                );
            }
        });
    }

    /// Fallible speculative verify step: checks arena row capacity (`spans.len() * (1 + k) <= lg_rows`),
    /// span lengths, distinct non-tiered lanes, and Layer 2/3 block/KV preconditions BEFORE allocating
    /// snapshots or encoding GPU work.
    pub fn try_encode_verify(&self, cb: &CmdBuf, spans: &[Span], k: usize) -> Result<(), String> {
        self.record_verify_keep(spans, k)?;
        self.encode_spans_x(cb, spans, true, None, false, 0, Some(k), None, None, 0);
        Ok(())
    }

    /// Lightweight Metal-backed `Engine` for unit tests of Layer 3 paged `Lane::new_blocked`,
    /// `record_verify_keep`, `rollback_verify`, `finalize_verify_lane`, and scheduler fallback paths
    /// without requiring a multi-GiB GGUF model on disk.
    #[cfg(test)]
    pub(crate) fn stub_for_paged_verify_test(max_ctx: usize) -> Engine {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static STUB_SEQ: AtomicUsize = AtomicUsize::new(0);
        let id = STUB_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_path = std::env::temp_dir().join(format!("inky-stub-eng-{}-{id}.gguf", std::process::id()));
        std::fs::write(&tmp_path, crate::gguf::valid_gguf_with_tokenizer_for_test()).expect("write tiny gguf");
        let g = crate::gguf::Gguf::open(tmp_path.to_str().unwrap()).expect("open tiny gguf");
        let _ = std::fs::remove_file(&tmp_path);

        let gpu = crate::metal::Gpu::new_with_lang("kernel void k_noop() {}", &["k_noop"], false);
        let w = gpu.buffer(4096);
        let pb = gpu.buffer(4096);
        let ctr = gpu.buffer(4096 * 4);
        let max_split = split_scratch_slots(max_ctx);
        let ar = Arena::new(max_split, 256);
        let ba = BArena::new(0, 128, false, 2, 256, max_ctx);
        let act = gpu.buffer((ba.end as usize + 4096) * 4);
        let mut slot_kind = Vec::with_capacity(N_SLOT);
        for i in 0..crate::blocks::WINDOW_PASSES {
            slot_kind.push((true, i));
        }
        for i in 0..crate::blocks::FULL_PASSES {
            slot_kind.push((false, i));
        }
        assert_eq!(slot_kind.len(), N_SLOT);
        let block_pool = RefCell::new(crate::blocks::BlockPools::gpu(&gpu.dev, 8, 8, 2));
        let blocked_slab = Rc::new(RefCell::new(BlockedSlab::new(max_ctx.div_ceil(crate::blocks::BLOCK).max(1))));
        let zero_qw = model::QW { off: 0, row_bytes: 0, ty: 0, rows: 256, k: 0, expert_bytes: 0, gs: 0 };
        Engine {
            packed: None,
            lender: None,
            w,
            pb,
            ctr,
            act: RefCell::new(act),
            slot_kind,
            qcap: RefCell::new(None),
            layers: Vec::new(),
            loops: Vec::new(),
            tok_embd: zero_qw,
            tok_norm: 0,
            output: zero_qw,
            output_norm: 0,
            output_res_query: 0,
            ar,
            abase: Cell::new(0),
            dstart: Cell::new(0),
            kv8: false,
            kv4: false,
            exact: false,
            kvb: 2,
            kv_row_bytes: crate::blocks::KvMode::Fp16.row_bytes() as usize,
            k_dc_rot_off: 0,
            ba: Cell::new(ba),
            chunk: 128,
            use_mpp: true,
            kv_window_pct: 15,
            decode_splits: 8,
            tensor: true,
            hgemm: true,
            lora: Default::default(),
            sep_comb: true,
            sep_topk: false,
            tail: Cell::new(true),
            per_span_logits: Cell::new(switches::env("INK_PER_SPAN_LOGITS")),
            packed_verify_head: Cell::new(false),
            packed_verify_batches: Cell::new(0),
            mixed_tail: Cell::new(switches::env("INK_MIXED_TAIL_TRIM")),
            mixed_tail_plans: Cell::new(0),
            skip: Cell::new(0),
            stop: Cell::new(usize::MAX),
            done: Cell::new(0),
            last_out: Cell::new(0),
            last_mid: Cell::new(0),
            max_ctx,
            n_vocab: 256,
            eps: 1e-5,
            log_alpha: 0.0,
            log_floor: 1.0,
            situ_beta: 0.0,
            situ_lbeta: 0.0,
            wscale: 1.0,
            softcap: 30.0,
            verify_keep: RefCell::new(None),
            verify_record: Cell::new(false),
            span_keep: RefCell::new(None),
            span_keep_record: Cell::new(false),
            pinned_nonterminal_steps: RefCell::new(Vec::new()),
            test_drop_witness: RefCell::new(None),
            block_pool,
            blocked_slab,
            loopcd_omega: Cell::new(0.0),
            never_tok: Cell::new(u32::MAX),
            early_cbs: RefCell::new(Vec::new()),
            guided_logit_rows: Cell::new(0),
            lg_weak: RefCell::new(None),
            no_grp_dec: Cell::new(false),
            no_grp_moe: Cell::new(false),
            no_gemm_dec: Cell::new(false),
            q8_four_outputs: Cell::new(switches::env("INK_Q8_FOUR_OUTPUTS")),
            full_attn_budget: Cell::new(None),
            sparse_topk: Cell::new(None),
            sparse_anchors: Cell::new(4),
            sparse_min_ctx: Cell::new(0),
            force_sparse_4k_scorer: Cell::new(false),
            force_sparse_wide_scorer: Cell::new(false),
            sparse_buf: RefCell::new(None),
            last_sparse_meta: Cell::new((0, 0, 0)),
            last_sparse_task_blks: RefCell::new(Vec::new()),
            l2_sparse_task_seq: Cell::new(0),
            l2_sparse_task_users: RefCell::new(Default::default()),
            l2_sparse_task_off: Cell::new(0),
            pending_sketch_batches: RefCell::new(std::collections::VecDeque::new()),
            l2_catchup_dispatches: Cell::new(0),
            sparse_prefill: Default::default(),
            verify_sparse: RefCell::new(None),
            verify_sparse_bufs: RefCell::new(Vec::new()),
            test_logit_target: Cell::new(None),
            test_pin_full_after_prefill: Cell::new(false),
            test_pinned_full_slot: Cell::new(None),
            test_verify_dispatches: Cell::new(0),
            test_decode_dispatches: Cell::new(0),
            test_mixed_dispatches: Cell::new(0),
            moe_rg_passes: Cell::new(0),
            chunked_decode_steps: Cell::new(0),
            mix_wave_dispatches: Cell::new(0),
            batched_logits_steps: Cell::new(0),
            gpu,
            g,
        }
    }

    /// Retain a nonterminal GPU command buffer (along with any committed chunked-decode
    /// `early_cbs`) and the scheduler's lanes on `Engine` across worker shutdown so neither
    /// `BlockedSlot`s nor `Lane` / `BlockPools` buffers are recycled while Metal may still be
    /// writing, and so `<Engine as Drop>::drop` drains them to terminal completion on teardown.
    pub(crate) fn pin_nonterminal_step(&self, cb: CmdBuf, lanes: Vec<Lane>) {
        let early_cbs = std::mem::take(&mut *self.early_cbs.borrow_mut());
        self.pinned_nonterminal_steps.borrow_mut().push(PinnedNonterminalStep {
            early_cbs,
            cb,
            _lanes: lanes,
        });
    }

    #[cfg(test)]
    pub(crate) fn arm_test_teardown_witness_with_verify_shared_event(
        &self,
        witness: std::sync::Arc<TestTeardownWitness>,
    ) -> TestSharedEvent {
        use objc2_metal::MTLDevice;
        let ev = self.gpu.dev.newSharedEvent().expect("create Metal shared event");
        let held = Rc::new(RefCell::new(TestHeldCmdBufState {
            armed_verify_event: Some(ev.clone()),
            gated_cb: None,
            rescued_nonterminal_status: None,
        }));
        *self.test_drop_witness.borrow_mut() = Some(TestEngineFieldsDropGuard { witness, held });
        ev
    }

    #[cfg(test)]
    fn lane_drop_guard(&self) -> Option<TestLaneDropGuard> {
        self.test_drop_witness.borrow().as_ref().map(|g| TestLaneDropGuard {
            witness: g.witness.clone(),
            held: g.held.clone(),
        })
    }

    #[cfg(test)]
    pub(crate) fn stub_for_scheduler_verify_test(
        max_ctx: usize,
        n_vocab: usize,
        full_slots: usize,
        window_slots: usize,
        target_tok: TestLogitTarget,
    ) -> Engine {
        let mut eng = Self::stub_for_paged_verify_test(max_ctx);
        eng.n_vocab = n_vocab;
        eng.tok_embd.rows = n_vocab as u32;
        eng.output.rows = n_vocab as u32;
        eng.chunk = 256;
        *eng.block_pool.borrow_mut() =
            crate::blocks::BlockPools::gpu(&eng.gpu.dev, window_slots, full_slots, 2);
        eng.ensure_batch(eng.chunk);
        eng.ensure_dbatch(4);
        eng.test_logit_target.set(Some(target_tok));
        eng
    }

    #[cfg(test)]
    pub(crate) fn stub_for_scheduler_dspark_test(
        max_ctx: usize,
        n_vocab: usize,
        full_slots: usize,
        window_slots: usize,
        target_tok: TestLogitTarget,
        pin_full_after_prefill: bool,
    ) -> Engine {
        let eng = Self::stub_for_scheduler_verify_test(
            max_ctx,
            n_vocab,
            full_slots,
            window_slots,
            target_tok,
        );
        eng.test_pin_full_after_prefill.set(pin_full_after_prefill);
        eng
    }

    #[cfg(test)]
    pub(crate) fn pinned_nonterminal_steps(&self) -> std::cell::Ref<'_, [PinnedNonterminalStep]> {
        std::cell::Ref::map(self.pinned_nonterminal_steps.borrow(), Vec::as_slice)
    }

    #[cfg(test)]
    pub(crate) fn test_blocked_slab_free_count(&self) -> usize {
        self.blocked_slab.borrow().free_slots.len()
    }

    /// Verify step. Each span has length `1 + k` (the anchor token, then `k` drafts). `k` is the
    /// argument, not a fixed 8. Writes one vocabulary row per position into `b.lg`; `span_logits` names the row.
    /// Argmax is off: that flag writes `toks[p0 + t]`, where the host has just placed the draft tokens.
    /// Long prefills stay on `encode_spans` (one row per span, the last). This does not grow `lg` to one row per token.
    pub fn encode_verify(&self, cb: &CmdBuf, spans: &[Span], k: usize) {
        self.try_encode_verify(cb, spans, k).unwrap_or_else(|e| panic!("{e}"));
    }

    /// Execute `k_dspark_reject` on the GPU over pre-populated target logits (`target_buf`,
    /// `[n_spans * (1 + k)][target_stride]`) and draft proposals/logits, supporting per-span
    /// temperatures (`temp < 1e-5` greedy raw argmax, `temp >= 1e-5` exact rejection sampling).
    #[allow(clippy::too_many_arguments)]
    pub fn reject_sample_gpu_spans(
        &self,
        target_buf: &Buf,
        base_target_off: u32,
        target_stride: usize,
        draft_stride: usize,
        k: usize,
        draft_toks_flat: &[u32],
        draft_logits_flat: &[f32],
        spans: &[DSparkRejectSpanParams],
        target_softcap: f32,
        draft_softcap: f32,
    ) -> Result<Vec<SpeculativeVerifyOut>, String> {
        let n_spans = spans.len();
        if n_spans == 0 {
            return Ok(Vec::new());
        }
        let any_stochastic = spans.iter().any(|s| s.temp >= 1e-5 && !s.onehot);
        for (si, s) in spans.iter().enumerate() {
            if !s.temp.is_finite() || s.temp < 0.0 {
                return Err(format!("span {si}: invalid temperature {}", s.temp));
            }
        }
        if draft_toks_flat.len() != n_spans * k {
            return Err(format!("draft_toks length {} != {} * {k}", draft_toks_flat.len(), n_spans));
        }
        if any_stochastic && k > 0 && draft_logits_flat.len() < n_spans * k * draft_stride {
            return Err(format!(
                "draft_logits length {} < {} * {k} * {draft_stride}",
                draft_logits_flat.len(),
                n_spans
            ));
        }
        let out_stride = k + 3;
        let mut descs = Vec::with_capacity(n_spans);
        for (si, s) in spans.iter().enumerate() {
            let span_target_off = base_target_off
                .checked_add(
                    u32::try_from(si * (1 + k) * target_stride).map_err(|_| "target_off overflow".to_string())?,
                )
                .ok_or_else(|| "target_off overflow".to_string())?;
            descs.push(DSparkSpanDesc {
                target_off: span_target_off,
                draft_lg_off: (si * k * draft_stride) as u32,
                draft_tok_off: (si * k) as u32,
                out_off: (si * out_stride) as u32,
                k: k as u32,
                seed_lo: s.seed as u32,
                seed_hi: (s.seed >> 32) as u32,
                base_pos: s.base_pos,
                ban_tok: s.ban_tok.unwrap_or(u32::MAX),
                temp: s.temp,
                never_tok: self.never_tok.get(),
                onehot: u32::from(s.onehot),
            });
        }
        // One-hot spans never read draft logits: Metal still wants a non-empty buffer bound.
        let dummy_lg = [0.0f32];
        let draft_logits_flat = if draft_logits_flat.is_empty() { &dummy_lg[..] } else { draft_logits_flat };
        let args = DSparkRejectArgs {
            n_vocab: self.n_vocab as u32,
            target_stride: target_stride as u32,
            draft_stride: draft_stride.max(1) as u32,
            temp: spans[0].temp,
            target_softcap,
            draft_softcap,
            pad0: 0,
            pad1: 0,
        };
        let desc_bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(descs.as_ptr() as *const u8, descs.len() * std::mem::size_of::<DSparkSpanDesc>())
        };
        let dtok_bytes: &[u8] =
            unsafe { std::slice::from_raw_parts(draft_toks_flat.as_ptr() as *const u8, draft_toks_flat.len() * 4) };
        let dlg_bytes: &[u8] =
            unsafe { std::slice::from_raw_parts(draft_logits_flat.as_ptr() as *const u8, draft_logits_flat.len() * 4) };
        let desc_buf = self.gpu.buffer_with(desc_bytes);
        let dtok_buf = self.gpu.buffer_with(dtok_bytes);
        let dlg_buf = self.gpu.buffer_with(dlg_bytes);
        let out_buf = self.gpu.buffer(n_spans * out_stride * 4);
        unsafe {
            std::ptr::write_bytes(out_buf.contents().as_ptr() as *mut u8, 0, n_spans * out_stride * 4);
        }

        let cb = self.gpu.cmd();
        let e = Enc::new(&cb);
        e.pso(&self.gpu.pso("k_dspark_reject"));
        e.buf(target_buf, 0, 2);
        e.bytes(&args, 5);
        e.buf(&desc_buf, 0, 6);
        e.buf(&dtok_buf, 0, 8);
        e.buf(&dlg_buf, 0, 9);
        e.buf(&out_buf, 0, 10);
        e.dispatch((1, n_spans, 1), 1024);
        e.end();
        cb.commit();
        cb.waitUntilCompleted();
        if cb.status() != objc2_metal::MTLCommandBufferStatus::Completed {
            return Err(format!("k_dspark_reject GPU command buffer failed: {:?}", cb.status()));
        }

        let raw_out =
            unsafe { std::slice::from_raw_parts(out_buf.contents().as_ptr() as *const u32, n_spans * out_stride) };
        let mut results = Vec::with_capacity(n_spans);
        for si in 0..n_spans {
            let base = si * out_stride;
            let status = raw_out[base];
            if status == 1 {
                return Err(format!("span {si}: target model returned non-finite logits"));
            }
            if status != 0 {
                return Err(format!("span {si}: invalid draft logits or out-of-range draft token (status={status})"));
            }
            let n_accepted = raw_out[base + 1] as usize;
            if n_accepted > k {
                return Err(format!("span {si}: kernel reported n_accepted={n_accepted} > k={k}"));
            }
            let emitted = raw_out[base + 2..base + 2 + n_accepted + 1].to_vec();
            results.push(SpeculativeVerifyOut { n_accepted, emitted });
        }
        Ok(results)
    }

    /// Execute `k_dspark_reject` on the GPU directly against the engine's current batch logits buffer (`b.lg`).
    pub fn reject_sample_verify_batch_gpu(
        &self,
        draft_stride: usize,
        k: usize,
        draft_toks_flat: &[u32],
        draft_logits_flat: &[f32],
        spans: &[DSparkRejectSpanParams],
        draft_softcap: f32,
    ) -> Result<Vec<SpeculativeVerifyOut>, String> {
        let b = self.ba.get();
        let act_buf = self.act.borrow().clone();
        self.reject_sample_gpu_spans(
            &act_buf,
            b.lg,
            self.vocab_pad(),
            draft_stride,
            k,
            draft_toks_flat,
            draft_logits_flat,
            spans,
            self.softcap,
            draft_softcap,
        )
    }

    /// Execute `k_dspark_reject` on the GPU over pre-populated target logits (`target_buf`) with shared temperature.
    #[allow(dead_code)]
    #[allow(clippy::too_many_arguments)]
    pub fn reject_sample_gpu(
        &self,
        target_buf: &Buf,
        base_target_off: u32,
        target_stride: usize,
        draft_stride: usize,
        k: usize,
        draft_toks_flat: &[u32],
        draft_logits_flat: &[f32],
        seeds_and_pos: &[(u64, u32, Option<u32>)],
        temp: f32,
        target_softcap: f32,
        draft_softcap: f32,
    ) -> Result<Vec<SpeculativeVerifyOut>, String> {
        let span_params: Vec<DSparkRejectSpanParams> = seeds_and_pos
            .iter()
            .map(|&(seed, base_pos, ban_tok)| DSparkRejectSpanParams { seed, base_pos, ban_tok, temp, onehot: false })
            .collect();
        self.reject_sample_gpu_spans(
            target_buf,
            base_target_off,
            target_stride,
            draft_stride,
            k,
            draft_toks_flat,
            draft_logits_flat,
            &span_params,
            target_softcap,
            draft_softcap,
        )
    }

    /// End-to-end fallible GPU speculative verification:
    /// 1. Validates batch-arena row capacity (`spans.len() * (1 + k) <= lg_rows`) and lane preconditions.
    /// 2. Runs `try_encode_verify` to compute target logits across all `1 + k` positions per span while recording `CS` & `KV`.
    /// 3. Dispatches `k_dspark_reject` on the GPU to accept/reject draft tokens and draw the exact residual/bonus token.
    /// 4. Rolls back each lane's `CS` and `KV` to `n_keep = n_accepted + 1` via `rollback_verify` and writes the final
    ///    resampled/bonus token into `lane.toks[p0 + 1 + n_accepted]` ready for the next step.
    #[allow(dead_code)] // wired into serve once DSpark speculative decoding is enabled
    pub fn verify_speculative_gpu(
        &self,
        reqs: &[SpeculativeVerifySpan<'_>],
        temp: f32,
        draft_softcap: f32,
    ) -> Result<Vec<SpeculativeVerifyOut>, String> {
        if reqs.is_empty() {
            return Err("verify_speculative_gpu requires at least 1 span".into());
        }
        let k = reqs[0].draft_toks.len();
        if reqs.iter().any(|r| r.draft_toks.len() != k) {
            return Err("all spans in verify_speculative_gpu must share the same draft length k".into());
        }
        let draft_stride = reqs[0].draft_stride.max(self.n_vocab);
        if temp >= 1e-5
            && k > 0
            && reqs
                .iter()
                .any(|r| r.draft_stride != reqs[0].draft_stride || r.draft_logits.len() < k * reqs[0].draft_stride)
        {
            return Err("when temp > 0 and k > 0, each span must supply k * draft_stride draft logits".into());
        }
        let _ = self.check_verify_capacity(reqs.len(), k)?;
        for (si, r) in reqs.iter().enumerate() {
            if r.draft_toks.iter().any(|&tok| tok as usize >= self.n_vocab) {
                return Err(format!("span {si}: draft token out of vocabulary range (n_vocab={})", self.n_vocab));
            }
        }
        let spans: Vec<Span<'_>> = reqs.iter().map(|r| Span { lane: r.lane, p0: r.p0, t: 1 + k }).collect();
        let cb = self.gpu.cmd();
        self.try_encode_verify(&cb, &spans, k)?;
        for r in reqs {
            if !r.draft_toks.is_empty() {
                self.on(r.lane).set_tokens(r.p0 + 1, r.draft_toks);
            }
        }
        cb.commit();
        cb.waitUntilCompleted();
        if cb.status() != objc2_metal::MTLCommandBufferStatus::Completed {
            for (si, r) in reqs.iter().enumerate() {
                self.rollback_verify(r.lane, si, 0);
            }
            return Err(format!("verify_speculative_gpu forward command buffer failed: {:?}", cb.status()));
        }

        let mut draft_toks_flat = Vec::with_capacity(reqs.len() * k);
        let mut draft_logits_flat = Vec::with_capacity(if temp >= 1e-5 { reqs.len() * k * draft_stride } else { 0 });
        let mut span_params = Vec::with_capacity(reqs.len());
        for r in reqs {
            draft_toks_flat.extend_from_slice(r.draft_toks);
            if temp >= 1e-5 && k > 0 {
                draft_logits_flat.extend_from_slice(&r.draft_logits[..k * r.draft_stride]);
            }
            span_params.push(DSparkRejectSpanParams {
                seed: r.seed,
                base_pos: (r.p0 + 1) as u32,
                ban_tok: r.ban_tok,
                temp,
                onehot: false,
            });
        }
        let outs = match self.reject_sample_verify_batch_gpu(
            if temp >= 1e-5 && k > 0 { reqs[0].draft_stride } else { draft_stride },
            k,
            &draft_toks_flat,
            &draft_logits_flat,
            &span_params,
            draft_softcap,
        ) {
            Ok(outs) => outs,
            Err(err) => {
                for (si, r) in reqs.iter().enumerate() {
                    self.rollback_verify(r.lane, si, 0);
                }
                return Err(err);
            }
        };
        for (si, (r, out)) in reqs.iter().zip(&outs).enumerate() {
            let n_keep = out.n_accepted + 1;
            self.rollback_verify(r.lane, si, n_keep);
            let last_tok = *out.emitted.last().expect("verify emits >= 1 token");
            if r.p0 + n_keep < self.max_ctx {
                self.on(r.lane).set_tokens(r.p0 + n_keep, &[last_tok]);
            }
        }
        Ok(outs)
    }
    /// Convolution rows of span `si` of the last `encode_verify` after its `kept`th position (`1..=1+k`),
    /// read before [`Self::rollback_verify`] clears the verify buffer.
    pub fn verify_cs_after(&self, lane: &Lane, si: usize, kept: usize) -> Vec<u8> {
        let slot = self.verify_keep.borrow();
        let g = slot.as_ref().expect("verify_cs_after without encode_verify");
        assert!(si < g.spans.len(), "verify span {si} is out of range");
        assert!(kept >= 1 && kept <= g.t, "kept {kept} is outside 1..={}", g.t);
        let rec = &g.spans[si];
        assert!(std::ptr::eq(rec.lane, lane), "verify_cs_after lane is not the lane encode_verify ran");
        let bytes = g.stride * 4;
        unsafe {
            let src = (g.cs.contents().as_ptr() as *const u8).add((si * g.t + (kept - 1)) * bytes);
            std::slice::from_raw_parts(src, bytes).to_vec()
        }
    }
    /// Put span `si` of the last `encode_verify` back to its first `n_keep` positions (`0..=1+k`).
    /// `0` aborts the entire span and restores `cs_before`, `tokens_before`, and all `1+k` K/V positions.
    /// The convolution image at `n_keep - 1` replaces `cs` when `n_keep >= 1`. K/V rows past `p0 + n_keep`
    /// are restored to their pre-verify bytes on both Layer 2 contiguous and Layer 3 paged lanes, and
    /// rejected blocks are never sealed.
    pub fn rollback_verify(&self, lane: &Lane, si: usize, n_keep: usize) {
        assert!(lane.tier.is_none(), "verify does not run on a --kv-disk lane");
        let (tail, tokens_tail, cs_before_opt, paged_before, p0, end) = {
            let mut slot = self.verify_keep.borrow_mut();
            let g = slot.as_mut().expect("rollback_verify without encode_verify");
            assert!(si < g.spans.len(), "verify span {si} is out of range");
            let t = g.t;
            let stride = g.stride;
            let cs = g.cs.clone();
            assert!(n_keep <= t, "n_keep {n_keep} is outside the verify span of {t}");
            let rec = &mut g.spans[si];
            assert!(std::ptr::eq(rec.lane, lane), "rollback lane is not the lane encode_verify ran");
            assert!(rec.accepted_end.is_none(), "verify span already finalized");
            let p0 = rec.p0;
            let end = p0 + n_keep;
            rec.accepted_end = Some(end);
            assert!(end <= p0 + t);
            if n_keep < t {
                assert!(end < p0 + t, "a rejected tail is not sealed");
            }
            let bytes = stride * 4;
            let cs_before_opt = if n_keep == 0 {
                Some(rec.cs_before.clone())
            } else {
                lane.with_cs_buf(|dst_buf, dst_off, dst_len| {
                    assert_eq!(bytes, dst_len);
                    unsafe {
                        let src = (cs.contents().as_ptr() as *const u8).add((si * t + (n_keep - 1)) * bytes);
                        std::ptr::copy_nonoverlapping(
                            src,
                            (dst_buf.contents().as_ptr() as *mut u8).add(dst_off),
                            bytes,
                        );
                    }
                });
                None
            };
            let tail = rec.kv[n_keep..].to_vec();
            let tokens_tail = rec.tokens_before[n_keep..].to_vec();
            let paged_before = rec.paged_lengths_before.clone();
            if g.spans.iter().all(|s| s.accepted_end.is_some()) {
                *slot = None;
            }
            (tail, tokens_tail, cs_before_opt, paged_before, p0, end)
        };
        let run = self.on(lane);
        if let Some(cs_before) = cs_before_opt {
            run.set_cs(&cs_before);
        }
        if !tokens_tail.is_empty() {
            run.set_tokens(end, &tokens_tail);
        }
        for undo in &tail {
            self.restore_kv_pos(lane, undo);
        }
        if lane.use_blocks.get() {
            let mut pools = self.block_pool.borrow_mut();
            let tbl = lane.block_table.borrow();
            for (kind, bi, pre_len) in paged_before {
                let Some(entry) = tbl.get(kind, bi).expect("verify block index in range") else { continue };
                let rec = pools.of_mut(kind).record_mut(entry.slot()).expect("verify slot record");
                assert!(!rec.sealed(), "verify must never seal {kind:?} block {}", bi.get());
                let blk_start = (bi.get() as usize) * crate::blocks::BLOCK;
                let new_len = if n_keep == 0 || end <= blk_start {
                    let _ = p0;
                    pre_len
                } else {
                    ((end - blk_start).min(crate::blocks::BLOCK)) as u32
                };
                rec.set_length(new_len).expect("restore paged block length");
            }
        }
    }
    /// Bytes of every slot's K and V row at positions [p0, p0+t), before the span writes them.
    pub(crate) fn snapshot_kv_positions(&self, lane: &Lane, p0: usize, t: usize) -> Vec<KvUndo> {
        let row = self.kv_row_bytes;
        let mut out = Vec::with_capacity(t);
        if lane.use_blocks.get() {
            let pools = self.block_pool.borrow();
            let tbl = lane.block_table.borrow();
            let kvb = self.kv_mode().kvb_tag();
            for d in 0..t {
                out.push(snapshot_paged_kv_pos(&pools, &tbl, &self.slot_kind, kvb, p0 + d));
            }
            return out;
        }
        for d in 0..t {
            let pos = p0 + d;
            let mut rows = Vec::new();
            for slot in 0..N_SLOT {
                let (swa, i) = self.slot_kind[slot];
                let cap = if swa { lane.swa_cap.get() } else { lane.full_cap.get() };
                assert!(swa || pos < cap, "full-attention row {pos} is past the cache");
                let idx = if swa { pos % cap } else { pos };
                let buf = if swa { lane.kv_swa.borrow() } else { lane.kv_full.borrow() };
                let base = buf.contents().as_ptr() as *const u8;
                let k0 = i * 2 * NKV * cap * row;
                for which in 0..2 {
                    let b0 = k0 + which * NKV * cap * row;
                    for g in 0..NKV {
                        let off = b0 + (g * cap + idx) * row;
                        rows.extend_from_slice(unsafe { std::slice::from_raw_parts(base.add(off), row) });
                    }
                }
            }
            out.push(KvUndo { pos, rows });
        }
        out
    }
    pub(crate) fn restore_kv_pos(&self, lane: &Lane, undo: &KvUndo) {
        let row = self.kv_row_bytes;
        let pos = undo.pos;
        let mut at = 0usize;
        if lane.use_blocks.get() {
            let mut pools = self.block_pool.borrow_mut();
            let tbl = lane.block_table.borrow();
            restore_paged_kv_pos(&mut pools, &tbl, &self.slot_kind, self.kv_mode().kvb_tag(), undo);
            return;
        }
        for slot in 0..N_SLOT {
            let (swa, i) = self.slot_kind[slot];
            let cap = if swa { lane.swa_cap.get() } else { lane.full_cap.get() };
            assert!(swa || pos < cap, "full-attention row {pos} is past the cache");
            let idx = if swa { pos % cap } else { pos };
            let buf = if swa { lane.kv_swa.borrow() } else { lane.kv_full.borrow() };
            let base = buf.contents().as_ptr() as *mut u8;
            let k0 = i * 2 * NKV * cap * row;
            for which in 0..2 {
                let b0 = k0 + which * NKV * cap * row;
                for g in 0..NKV {
                    let off = b0 + (g * cap + idx) * row;
                    unsafe {
                        std::ptr::copy_nonoverlapping(undo.rows.as_ptr().add(at), base.add(off), row);
                    }
                    at += row;
                }
            }
        }
        assert_eq!(at, undo.rows.len());
        let blk = pos / crate::blocks::BLOCK;
        let mut st = lane.full_sketch_valid.borrow_mut();
        st.epoch = st.epoch.wrapping_add(1);
        if blk < st.committed_valid.len() {
            st.committed_valid[blk] = 0;
        }
        if blk < st.encoded_valid.len() {
            st.encoded_valid[blk] = 0;
        }
    }
    /// Zero uncommitted K/V positions from `from_pos` to buffer/table capacity (leaving the live
    /// sliding-window history `from_pos.saturating_sub(swa_cap)..from_pos` intact).
    pub(crate) fn clear_kv_tail(&self, lane: &Lane, from_pos: usize) {
        if lane.use_blocks.get() {
            use crate::blocks::{BlockIndex, BlockKind, BLOCK, FULL_PASSES, WINDOW_PASSES};
            self.discard_pending_sketch_updates();
            let row = self.kv_row_bytes;
            let first_drop_blk = from_pos.div_ceil(BLOCK) as u32;
            {
                let mut pools = self.block_pool.borrow_mut();
                let mut tbl = lane.block_table.borrow_mut();
                let total_blks = tbl.blocks_per_kind();
                for b in first_drop_blk..total_blks {
                    let bi = BlockIndex::new(b);
                    let _ = tbl.clear_kind_entry(&mut pools.full, bi);
                    let _ = tbl.clear_kind_entry(&mut pools.window, bi);
                }
                if from_pos > 0 && !from_pos.is_multiple_of(BLOCK) {
                    let active_b = ((from_pos - 1) / BLOCK) as u32;
                    let keep_ib = from_pos % BLOCK;
                    let bi = BlockIndex::new(active_b);
                    let head_step = BLOCK * row;
                    let plane_step = NKV * head_step;
                    let pass_step = 2 * plane_step;
                    for (kind, npass) in [(BlockKind::Full, FULL_PASSES), (BlockKind::Window, WINDOW_PASSES)] {
                        if let Ok(Some(entry)) = tbl.get(kind, bi) {
                            let pool = pools.of_mut(kind);
                            if let Ok(rec) = pool.record_mut(entry.slot()) {
                                assert!(!rec.sealed(), "clear_kv_tail must never mutate a sealed shared block");
                                let _ = rec.set_length(keep_ib as u32);
                            }
                            if kind == BlockKind::Full {
                                pool.mark_slot_sketch_dirty(entry.slot());
                            }
                            if let Ok(slot_bytes) = pool.slot_bytes_mut(entry.slot()) {
                                for pass_idx in 0..npass {
                                    for plane in 0..2 {
                                        for g in 0..NKV {
                                            let base_off = pass_idx * pass_step + plane * plane_step + g * head_step;
                                            slot_bytes[base_off + keep_ib * row..base_off + BLOCK * row].fill(0);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            self.sync_committed_lane_block_table(lane, from_pos);
            return;
        }
        {
            let first_blk = from_pos / crate::blocks::BLOCK;
            let mut st = lane.full_sketch_valid.borrow_mut();
            st.epoch = st.epoch.wrapping_add(1);
            for v in st.committed_valid.iter_mut().skip(first_blk) {
                *v = 0;
            }
            for v in st.encoded_valid.iter_mut().skip(first_blk) {
                *v = 0;
            }
        }
        let row = self.kv_row_bytes;
        let swa_cap = lane.swa_cap.get();
        let full_cap = lane.full_cap.get();
        let live_swa_len = from_pos.min(swa_cap);
        for slot in 0..N_SLOT {
            let (swa, i) = self.slot_kind[slot];
            let cap = if swa { swa_cap } else { full_cap };
            let buf = if swa { lane.kv_swa.borrow() } else { lane.kv_full.borrow() };
            let base = buf.contents().as_ptr() as *mut u8;
            let k0 = i * 2 * NKV * cap * row;
            for which in 0..2 {
                let b0 = k0 + which * NKV * cap * row;
                for g in 0..NKV {
                    if swa {
                        if live_swa_len < cap {
                            for d in live_swa_len..cap {
                                let idx = (from_pos - live_swa_len + d) % cap;
                                let off = b0 + (g * cap + idx) * row;
                                unsafe {
                                    std::ptr::write_bytes(base.add(off), 0, row);
                                }
                            }
                        }
                    } else if from_pos < cap {
                        let off = b0 + (g * cap + from_pos) * row;
                        unsafe {
                            std::ptr::write_bytes(base.add(off), 0, (cap - from_pos) * row);
                        }
                    }
                }
            }
        }
    }
    /// Write this conv site's state after every prefix of the span. Runs only while a verify span is recording,
    /// and only before `k_state_upd` overwrites `cs` with the state at the end.
    ///
    /// A prefill span that runs through a start-point checkpoint (`keep_span_states`) keeps instead the one prefix that
    /// ends at the checkpoint: the state a span ending there would leave in `cs`, bit for bit (the same three raw rows).
    fn keep_state(&self, e: &Enc, si: usize, su: &StateArgs, cls: u32, grid: (usize, usize, usize)) {
        if self.span_keep_record.get() {
            let found: Vec<(StateKeepArgs, Buf)> = {
                let slot = self.span_keep.borrow();
                let g = slot.as_ref().expect("span keep recording without convolution images");
                g.at.iter()
                    .enumerate()
                    .filter(|&(_, &(s, _))| s == si)
                    .map(|(k, &(_, m))| {
                        // A trimmed site's rows are the span's last `su.t`: the prefix is counted from its first.
                        let skipped = g.span_t[k] - su.t as usize;
                        assert!(skipped == 0 || m >= skipped + KEEP_TRIM_ROWS, "kept prefix {m} reads trimmed rows");
                        let m = m - skipped;
                        let sk = StateKeepArgs {
                            x_off: su.x_off,
                            ldx: su.ldx,
                            cs_off: su.cs_off,
                            nch: su.nch,
                            t: m as u32,
                            snap_off: (k * CS_STRIDE_F32) as u32,
                            stride: 0,
                            m_lo: m as u32,
                        };
                        (sk, g.cs.clone())
                    })
                    .collect()
            };
            for (sk, buf) in found {
                e.buf(&buf, 0, 9);
                self.go(e, cls, "k_state_keep", &sk, grid, 256);
            }
            return;
        }
        if !self.verify_record.get() {
            return;
        }
        let (sk, buf) = {
            let slot = self.verify_keep.borrow();
            let g = slot.as_ref().expect("verify recording without convolution images");
            let sk = StateKeepArgs {
                x_off: su.x_off,
                ldx: su.ldx,
                cs_off: su.cs_off,
                nch: su.nch,
                t: su.t,
                snap_off: (si * g.t * g.stride) as u32,
                stride: g.stride as u32,
                m_lo: 1,
            };
            (sk, g.cs.clone())
        };
        e.buf(&buf, 0, 9);
        self.go(e, cls, "k_state_keep", &sk, grid, 256);
    }
    /// Encode one decode step: one token for each lane in `spans` (every span has t = 1). Row-wise work runs through the
    /// batched tensor path as in `encode_spans`; each lane's attention is the decode path's fused kernel (K/V conv, cache
    /// write, split-K attention over its own cache). A decode step's arithmetic is its own: a token's numbers depend
    /// neither on the other lanes in the step nor on how many there are, but differ from a prefill row's, so cache
    /// blocks written by decode steps are never shared (docs/DESIGN.md).
    pub fn encode_decode(&self, cb: &CmdBuf, spans: &[Span], logits: bool, argmax: bool) {
        assert!(spans.iter().all(|s| s.t == 1));
        self.encode_spans_x(cb, spans, logits, None, argmax, spans.len(), None, None, None, 0);
    }
    /// Encode one decode step with explicit per-span `omega_max` values for adaptive `LoopCD-Logits`
    /// (`0.0` disables LoopCD for that span). When every entry is `0.0`, behaves identically to `encode_decode`
    /// with zero extra buffers or dispatches.
    pub fn encode_decode_with_omegas(&self, cb: &CmdBuf, spans: &[Span], logits: bool, argmax: bool, omegas: &[f32]) {
        assert!(spans.iter().all(|s| s.t == 1));
        assert_eq!(omegas.len(), spans.len(), "encode_decode_with_omegas: one omega per span");
        self.encode_spans_x(cb, spans, logits, None, argmax, spans.len(), None, Some(omegas), None, 0);
    }
    /// [`Engine::encode_decode_with_omegas`] whose layers go into the engine's own command buffers, one committed
    /// every `chunk_layers` layers while the rest is still being encoded, so the GPU starts before the CPU finishes;
    /// the last one (with the logits head) is committed before this returns. `cb` must be empty: what the caller
    /// encodes into it afterwards (sampling) runs after every chunk, in queue order. After waiting for `cb`, call
    /// [`Engine::finish_decode_chunks`], which fails the step if any chunk faulted. A LoopCD step, or
    /// `chunk_layers == 0`, encodes into `cb` as usual (the drain then has nothing to check).
    pub fn encode_decode_chunked(&self, cb: &CmdBuf, spans: &[Span], omegas: &[f32], chunk_layers: usize) {
        assert!(self.early_cbs.borrow().is_empty(), "encode_decode_chunked: the previous chunked step was not finished");
        assert!(spans.iter().all(|s| s.t == 1));
        assert_eq!(omegas.len(), spans.len(), "encode_decode_chunked: one omega per span");
        self.encode_spans_x(cb, spans, true, None, false, spans.len(), None, Some(omegas), None, chunk_layers);
    }
    /// Drain the chunks of the last [`Engine::encode_decode_chunked`] step. Call once its `cb` has completed (or
    /// failed): every chunk ran before it on the queue. Errors name the first chunk that did not complete; `Ok` is the
    /// chunks' summed GPU busy milliseconds.
    pub fn finish_decode_chunks(&self) -> Result<f64, String> {
        let chunks = std::mem::take(&mut *self.early_cbs.borrow_mut());
        chunk_statuses(chunks.iter().map(|c| {
            c.waitUntilCompleted();
            (c.status(), c.error().map(|e| e.to_string()))
        }))?;
        Ok(chunks.iter().map(|c| (c.GPUEndTime() - c.GPUStartTime()) * 1e3).sum())
    }
    /// After a failed or timed-out wait: forget the chunks without blocking on them (the step has failed).
    pub fn discard_decode_chunks(&self) {
        self.early_cbs.borrow_mut().clear();
    }
    /// Encode a 1-pass decode step (prelude `0..6` + loop pass 0 `6..18` + coda `18..24` + output mix + `lm_head`)
    /// into `span_logits`. When `dry_coda` is true, coda layers `18..24` execute with `dry_state = true`
    /// (the exact LoopCD weak pass, leaving `CS[18..24]` and `KV[18..24]` untouched).
    pub fn encode_decode_one_pass(&self, cb: &CmdBuf, spans: &[Span], dry_coda: bool) {
        assert!(spans.iter().all(|s| s.t == 1));
        self.encode_spans_x(cb, spans, true, None, false, spans.len(), None, Some(&vec![0.0; spans.len()]), Some(dry_coda), 0);
    }
    /// A verify step with `--sparse-topk`: plan its sparse rows ([`plan_verify_sparse_rows`]), upload their decode
    /// tasks, and bring every far block's sketch up to date first, as a decode step does before it scores. Far blocks
    /// lie wholly before each span's `p0`, so their rows are final; the blocks the span writes are rebuilt by every
    /// layer pass (`k_build_full_sketch_blk` / `_l2`) and sit in the pinned recent window, which the scorer never ranks.
    #[allow(clippy::too_many_arguments)]
    fn prepare_verify_sparse(
        &self,
        cb: &CmdBuf,
        e: &Enc,
        spans: &[Span],
        row0: &[usize],
        blocked: bool,
        paged_updates: &mut Vec<PagedSketchUpd>,
        l2_updates: &mut Vec<L2SketchUpd>,
    ) {
        let b = self.ba.get();
        let span_rows: Vec<(usize, usize)> = spans.iter().map(|sp| (sp.p0, sp.t)).collect();
        let (rows, layout, pass_sel_stride) =
            plan_verify_sparse_rows(&span_rows, |pos| self.sparse_plan_at(pos), b.part_slots as usize);
        if rows.is_empty() {
            return;
        }
        // Far-block catch-up (the dirty-slot rebuild of a Layer 3 decode step, `catch_up_l2_sketch` on Layer 2).
        let mut dirty_slots: Vec<[u32; 2]> = Vec::new();
        for (si, sp) in spans.iter().enumerate() {
            if layout[si].chunks.is_empty() {
                continue;
            }
            if !blocked {
                self.catch_up_l2_sketch(e, sp.lane, sp.p0, l2_updates);
                continue;
            }
            let pools = self.block_pool.borrow();
            let tbl = sp.lane.block_table.borrow();
            for blk in 0..sp.p0 / crate::blocks::BLOCK {
                let bi = crate::blocks::BlockIndex::new(blk as u32);
                let Some(entry) = tbl.get(crate::blocks::BlockKind::Full, bi).ok().flatten() else { continue };
                let slot = entry.slot();
                let full = crate::blocks::BLOCK as u8;
                let staged = paged_updates.iter().any(|u| u.0 == slot && u.4 >= full);
                if staged || pools.full.slot_sketch_valid_len(slot).unwrap_or(0) >= full {
                    continue;
                }
                dirty_slots.push([slot.pool_index().get(), u32::from(full)]);
                let sk_epoch = pools.full.slot_sketch_epoch(slot).unwrap_or(0);
                paged_updates.push((slot, entry.generation(), sk_epoch, 0, full));
            }
        }
        let task_u32 = std::mem::size_of::<SparseDecTask>() / 4;
        let tasks_u32_off = (dirty_slots.len() * 2).div_ceil(64) * 64;
        let sel_u32_base = (tasks_u32_off + rows.len() * task_u32).div_ceil(64) * 64;
        let need_bytes = (sel_u32_base + crate::blocks::FULL_PASSES * pass_sel_stride) * 4;
        let buf = self.take_verify_sparse_buf(cb, need_bytes);
        let qstride = if self.hgemm { NH * HD / 2 } else { NH * HD };
        let tasks: Vec<SparseDecTask> = rows
            .iter()
            .map(|vr| {
                let sp = &spans[vr.span];
                let row = row0[vr.span] + vr.row;
                let p = vr.plan;
                SparseDecTask {
                    span_idx: vr.span as u32,
                    pos: (sp.p0 + vr.row) as u32,
                    // Layer 3: the lane's own `Full` table is bound at buffer 8 (`bind_lane_bt`); Layer 2: unused.
                    bt_full_base: 0,
                    anchor_blks: p.anchor_blocks as u32,
                    far_start_blk: p.far_start_blk as u32,
                    n_far_blks: p.n_far_blocks as u32,
                    recent_start_blk: p.recent_start_blk as u32,
                    total_blks: p.total_blocks as u32,
                    top_k: p.top_k as u32,
                    total_sel_blks: p.total_sel_blocks as u32,
                    blks_per_split: p.blks_per_split as u32,
                    nsplit: p.nsplit as u32,
                    sel_out_base: vr.sel_out_base as u32,
                    qp_off: b.qp + (row * qstride) as u32,
                    rp_off: b.rp + (row * (NH * NREL)) as u32,
                    sink_off: b.sink + (row * NH) as u32,
                    // The row's own key and value come from the cache, which `k_kvprep_b*` wrote this layer.
                    kv_cur_off: 0,
                    part_off: b.part + (vr.part_slot * NH * (HD + 2)) as u32,
                    kv_cap: if blocked { 0 } else { sp.lane.full_cap.get() as u32 },
                    flags: self.hgemm as u32,
                }
            })
            .collect();
        unsafe {
            let base = buf.contents().as_ptr() as *mut u32;
            if !dirty_slots.is_empty() {
                std::ptr::copy_nonoverlapping(dirty_slots.as_ptr() as *const u32, base, dirty_slots.len() * 2);
            }
            std::ptr::copy_nonoverlapping(tasks.as_ptr(), base.add(tasks_u32_off) as *mut SparseDecTask, tasks.len());
        }
        if !dirty_slots.is_empty() {
            let (slots_per_slab, sketch_buf) = {
                let pools = self.block_pool.borrow();
                let sk = pools.full.gpu_sketch_buffer().expect("Layer 3 Full pool missing GPU sketch buffer").clone();
                (pools.full.slots_per_slab() as u32, sk)
            };
            self.bind_pool_slabs(e, false);
            e.buf(&sketch_buf, 0, 13);
            e.buf(&buf, 0, 14);
            let ba = BuildSketchSlotsArgs { n_slots: dirty_slots.len() as u32, slots_per_slab, pad: [0; 2] };
            self.go(
                e,
                C_KVPREP,
                "k_build_full_sketch_slots",
                &ba,
                (dirty_slots.len(), NKV, crate::blocks::FULL_PASSES),
                128,
            );
        }
        self.bind_eng(e);
        *self.verify_sparse.borrow_mut() =
            Some(VerifySparseStep { buf, tasks_u32_off, sel_u32_base, pass_sel_stride, spans: layout });
    }

    /// A buffer of at least `need_bytes` for the verify step encoded into `cb`, reusing one whose reader is terminal.
    fn take_verify_sparse_buf(&self, cb: &CmdBuf, need_bytes: usize) -> Buf {
        use objc2_metal::MTLCommandBufferStatus;
        let mut bufs = self.verify_sparse_bufs.borrow_mut();
        let terminal =
            |c: &CmdBuf| matches!(c.status(), MTLCommandBufferStatus::Completed | MTLCommandBufferStatus::Error);
        if let Some(i) = bufs.iter().position(|(c, b)| terminal(c) && b.length() >= need_bytes) {
            bufs[i].0 = cb.clone();
            return bufs[i].1.clone();
        }
        bufs.retain(|(c, _)| !terminal(c));
        let buf = self.gpu.buffer(need_bytes.max(4096).next_power_of_two());
        bufs.push((cb.clone(), buf.clone()));
        buf
    }

    /// Full-attention rows `dense_rows..t` of verify span `si` on the sparse decode kernels: score the far blocks with
    /// each row's query, attend over the selected, anchor and recent blocks, and combine, exactly as a decode step at
    /// that row's position does. The span's K/V, queries and sketches for this pass are already written.
    #[allow(clippy::too_many_arguments)]
    fn encode_verify_sparse_rows(
        &self,
        e: &Enc,
        si: usize,
        sp: &Span,
        r0: usize,
        pass_idx: u32,
        rel_bias: u32,
        slot: usize,
        tc_dec: bool,
        blocked: bool,
    ) {
        let vs = self.verify_sparse.borrow();
        let Some(vs) = vs.as_ref() else { return };
        let span = &vs.spans[si];
        if span.chunks.is_empty() {
            return;
        }
        let b = self.ba.get();
        let hatt = self.hgemm;
        let (qd, gd) = (if hatt { NH * HD / 2 } else { NH * HD }, if hatt { NH * HD / 2 } else { NH * HD });
        let attn_out = if hatt { b.agh } else { b.attn_g };
        let slots_per_slab = if blocked {
            let pools = self.block_pool.borrow();
            e.buf(pools.full.gpu_sketch_buffer().expect("Layer 3 Full pool missing GPU sketch buffer"), 0, 13);
            pools.full.slots_per_slab() as u32
        } else {
            let sk = self.ensure_l2_sketch_buf(sp.lane, (sp.p0 + sp.t).div_ceil(crate::blocks::BLOCK));
            e.buf(&sk, 0, 13);
            e.buf(&sp.lane.kv_full.borrow(), 0, 3);
            for idx in [8, 10, 11, 12] {
                e.buf(&self.ctr, 0, idx);
            }
            1
        };
        e.buf(&vs.buf, 0, 14);
        let task_u32 = std::mem::size_of::<SparseDecTask>() / 4;
        for c in &span.chunks {
            let tasks_u32_off = (vs.tasks_u32_off + c.task_lo * task_u32) as u32;
            let sa = ScoreFullSketchArgs {
                pass_idx,
                slots_per_slab,
                n_tasks: c.n_tasks as u32,
                is_paged: blocked as u32,
                tasks_u32_off,
                sel_u32_base: vs.sel_u32_base as u32,
                pass_sel_stride: vs.pass_sel_stride as u32,
                pad0: 0,
            };
            self.go(e, C_KVPREP, self.sparse_scorer_kernel(c.max_total_blks), &sa, (NKV, c.n_tasks, 1), 256);
            let aa = AttnSparseDecArgs {
                pass_idx,
                n_tasks: c.n_tasks as u32,
                is_paged: blocked as u32,
                relbias_w: rel_bias,
                tasks_u32_off,
                sel_u32_base: vs.sel_u32_base as u32,
                pass_sel_stride: vs.pass_sel_stride as u32,
                pad0: 0,
            };
            self.go(
                e,
                C_ATTN,
                if tc_dec { "k_attn_tc_sparse_dec" } else { "k_attn_sparse_dec" },
                &aa,
                (c.max_nsplit, NKV, c.n_tasks),
                if tc_dec { 96 } else { 128 },
            );
            let ca = CombineSparseRowsArgs {
                tasks_u32_off,
                n_tasks: c.n_tasks as u32,
                pos0: sp.p0 as u32,
                gate_off: b.gate + (r0 * gd) as u32,
                out_off: attn_out + (r0 * qd) as u32,
                hout: (hatt as u32) | ((hatt as u32) << 1),
                pad0: if self.kv4 { slot as u32 } else { 0 },
                pad1: 0,
            };
            self.go(e, C_COMB, "k_attn_combine_sparse_rows", &ca, (NH, c.n_tasks, 1), 128);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_spans_x(
        &self,
        cb: &CmdBuf,
        spans: &[Span],
        logits: bool,
        span_logits_mask: Option<&[bool]>,
        argmax: bool,
        n_dec: usize,
        verify_k: Option<usize>,
        omegas: Option<&[f32]>,
        one_pass_dry: Option<bool>,
        chunk_layers: usize,
    ) {
        self.flush_completed_sketch_updates();
        self.guided_logit_rows.set(0);
        let mut paged_sketch_updates: Vec<PagedSketchUpd> = Vec::new();
        let mut l2_sketch_updates: Vec<L2SketchUpd> = Vec::new();
        validate_distinct_span_lanes(spans).unwrap_or_else(|err| panic!("{err}"));
        assert!(n_dec <= spans.len(), "n_dec ({n_dec}) exceeds spans ({})", spans.len());
        assert!(
            spans[..n_dec].iter().all(|s| s.t == 1),
            "leading decode spans 0..n_dec must have t == 1"
        );
        let pure_dec = n_dec == spans.len() && !spans.is_empty();
        if let Some(mask) = span_logits_mask {
            assert!(!pure_dec && verify_k.is_none(), "per-span logits mask applies only to prefill/mixed steps");
            assert_eq!(mask.len(), spans.len(), "span_logits_mask length must match spans");
        }
        let lane_omegas: Vec<f32> = if pure_dec && logits {
            match omegas {
                Some(ws) => ws.to_vec(),
                None => vec![self.loopcd_omega.get(); spans.len()],
            }
        } else {
            Vec::new()
        };
        let run_loopcd = pure_dec && logits && lane_omegas.iter().any(|&w| w > 0.0);
        let t: usize = spans.iter().map(|s| s.t).sum();
        let blocked = spans[0].lane.use_blocks.get();
        assert!(
            spans.iter().all(|s| s.lane.use_blocks.get() == blocked),
            "cannot mix Layer 2 and Layer 3 lanes in one step"
        );
        if blocked {
            for sp in spans {
                self.sync_lane_block_table(sp.lane, sp.p0, sp.t);
            }
        } else {
            for sp in spans {
                assert!(
                    sp.t >= 1 && sp.p0 + sp.t <= self.on(sp.lane).kv_capacity(),
                    "K/V capacity: call reserve() first"
                );
            }
        }
        assert!(!spans.is_empty(), "encode_spans_x requires at least one span");
        assert!(n_dec == 0 || n_dec <= self.decode_span_limit(), "decode step spans exceed decode batch capacity");
        assert!(
            n_dec == 0
                || (self.dstart.get() >= self.ba.get().end
                    && self.act.borrow().length()
                        >= (self.dstart.get() as usize
                            + n_dec * self.ar.total as usize
                            + decode_batch_extra_floats(n_dec, self.max_ctx))
                            * 4),
            "a decode/mixed step keeps each decode lane's split partials and descriptors in the decode-batch region: call ensure_dbatch(n) after ensure_batch()"
        );
        assert!(t <= self.chunk && t <= self.ba.get().cap, "batch arena: call ensure_batch() first");
        assert!(
            !logits || verify_k.is_some() || spans.len() == 1 || spans.len() <= self.ba.get().lg_rows as usize,
            "batch logits rows {} exceed lg_rows {}",
            spans.len(),
            self.ba.get().lg_rows
        );
        if let Some(k) = verify_k {
            assert!(n_dec == 0 && !argmax, "verify is not a decode step, and argmax would overwrite toks[p0 + t]");
            let need = spans.len() * (1 + k);
            assert!(
                need <= self.ba.get().lg_rows as usize,
                "verify needs {need} vocabulary rows and this batch has {}; lg is not grown to one row per token",
                self.ba.get().lg_rows
            );
        }
        #[cfg(test)]
        if self.layers.is_empty() {
            // A model-free test engine computes no state: each kept prefix is the lane's state as it stands.
            if self.arm_span_keep(spans, n_dec) {
                self.span_keep_record.set(false);
                let mut slot = self.span_keep.borrow_mut();
                let g = slot.as_mut().unwrap();
                for (k, &(si, _)) in g.at.iter().enumerate() {
                    let cs = self.on(spans[si].lane).get_cs();
                    assert_eq!(cs.len(), CS_STRIDE_BYTES);
                    unsafe {
                        let dst = (g.cs.contents().as_ptr() as *mut u8).add(k * CS_STRIDE_BYTES);
                        std::ptr::copy_nonoverlapping(cs.as_ptr(), dst, CS_STRIDE_BYTES);
                    }
                }
                g.encoded = true;
            }
            let b = self.ba.get();
            let vp = self.vocab_pad();
            if verify_k.is_some() {
                self.test_verify_dispatches.set(self.test_verify_dispatches.get() + 1);
            } else if pure_dec {
                self.test_decode_dispatches.set(self.test_decode_dispatches.get() + 1);
            } else if n_dec > 0 {
                self.test_mixed_dispatches.set(self.test_mixed_dispatches.get() + 1);
            }
            if logits {
                if let Some(pick) = self.test_logit_target.get() {
                    let act = self.act.borrow();
                    let base_ptr = unsafe { (act.contents().as_ptr() as *mut f32).add(b.lg as usize) };
                    if let Some(k) = verify_k {
                        for (si, sp) in spans.iter().enumerate() {
                            for r in 0..=k {
                                let row = si * (1 + k) + r;
                                let row_slice = unsafe {
                                    std::slice::from_raw_parts_mut(base_ptr.add(row * vp), self.n_vocab)
                                };
                                row_slice.fill(-25.0);
                                let want = (pick(sp.p0 + r) as usize).min(self.n_vocab - 1);
                                row_slice[want] = 25.0;
                            }
                        }
                    } else {
                        for (si, sp) in spans.iter().enumerate() {
                            let want = (pick(sp.p0 + sp.t - 1) as usize).min(self.n_vocab - 1);
                            let row_slice =
                                unsafe { std::slice::from_raw_parts_mut(base_ptr.add(si * vp), self.n_vocab) };
                            row_slice.fill(-25.0);
                            row_slice[want] = 25.0;
                            if n_dec == 0 && spans.len() == 1 {
                                let solo_ptr = unsafe {
                                    (act.contents().as_ptr() as *mut f32).add(self.ar.logits as usize)
                                };
                                let solo_slice =
                                    unsafe { std::slice::from_raw_parts_mut(solo_ptr, self.n_vocab) };
                                solo_slice.fill(-25.0);
                                solo_slice[want] = 25.0;
                            }
                        }
                    }
                }
            }
            if verify_k.is_some() {
                if let Some(guard) = self.test_drop_witness.borrow().as_ref() {
                    let mut held = guard.held.borrow_mut();
                    if let Some(ev) = held.armed_verify_event.take() {
                        use objc2_metal::MTLCommandBuffer;
                        cb.encodeWaitForEvent_value(
                            objc2::runtime::ProtocolObject::from_ref(&*ev),
                            1,
                        );
                        held.gated_cb = Some((cb.clone(), ev));
                    }
                }
            }
            if n_dec < spans.len() && verify_k.is_none() && self.test_pin_full_after_prefill.replace(false) {
                let mut pools = self.block_pool.borrow_mut();
                if let Some(s) = pools.full.lowest_free() {
                    let _ = pools.full.take_unzeroed(s).unwrap();
                    pools.full.record_mut(s).unwrap().add_ref().unwrap();
                    self.test_pinned_full_slot.set(Some(s));
                }
            }
            let e = Enc::new(cb);
            e.pso(&self.gpu.pso("k_noop"));
            e.dispatch((1, 1, 1), 1);
            e.end();
            return;
        }
        let mut row0 = Vec::with_capacity(spans.len());
        {
            let mut r = 0;
            for sp in spans {
                row0.push(r);
                r += sp.t;
            }
        }
        // Plain decode steps may commit every `chunk` layers (encode_decode_chunked, specs/ChunkedCommit.tla).
        let chunk = if pure_dec && verify_k.is_none() && one_pass_dry.is_none() && !run_loopcd { chunk_layers } else { 0 };
        let mut seg_cb: CmdBuf = if chunk > 0 { self.gpu.cmd() } else { cb.clone() };
        let mut e = Enc::new(&seg_cb);
        let mut slab_bufs: Option<(Buf, Buf)> = None;
        if blocked {
            // Clear any reused GPU block-pool slots that will NOT be completely overwritten
            // by a 64-token prefill chunk on the GPU via `k_zero`, avoiding 2-10 MiB host CPU memsets.
            let mut pending_zeros: Vec<(Buf, usize, u32)> = Vec::new();
            {
                let mut pools = self.block_pool.borrow_mut();
                for (si, sp) in spans.iter().enumerate() {
                    let tbl = sp.lane.block_table.borrow();
                    let lo_blk = sp.p0 / crate::blocks::BLOCK;
                    let hi_blk = (sp.p0 + sp.t - 1) / crate::blocks::BLOCK;
                    for b in lo_blk..=hi_blk {
                        let full_overwrite = si >= n_dec
                            && verify_k.is_none()
                            && sp.p0 <= b * crate::blocks::BLOCK
                            && sp.p0 + sp.t >= (b + 1) * crate::blocks::BLOCK;
                        let bi = crate::blocks::BlockIndex::new(b as u32);
                        for kind in [crate::blocks::BlockKind::Window, crate::blocks::BlockKind::Full] {
                            let Some(entry) = tbl.get(kind, bi).ok().flatten() else { continue };
                            let pool = pools.of_mut(kind);
                            if pool.take_gpu_zero_pending(entry.slot()) && !full_overwrite {
                                if let Ok(Some((buf, off, len))) = pool.gpu_slot_region(entry.slot()) {
                                    pending_zeros.push((buf.clone(), off, (len / 4) as u32));
                                }
                            }
                        }
                    }
                }
            }
            if !pending_zeros.is_empty() {
                e.pso(&self.gpu.pso("k_zero"));
                for (buf, off, words) in &pending_zeros {
                    let zr = [0u32, *words];
                    e.buf(buf, *off, 2);
                    e.bytes(&zr, 5);
                    e.dispatch(((*words as usize).div_ceil(1024), 1, 1), 256);
                }
                e.barrier();
            }
            if n_dec < spans.len() && one_pass_dry.is_none() {
                // sparse prefill (off by default): stale sketches below a selecting span are rebuilt first
                // (a mixed step's prefill spans only: its decode rows select through the decode path)
                self.encode_sparse_prefill_sketch_catchup(&e, &spans[n_dec..], &mut paged_sketch_updates);
            }
        }
        self.bind_eng(&e);
        let b = self.ba.get();
        if verify_k.is_some() && self.sparse_topk().is_some() {
            self.prepare_verify_sparse(cb, &e, spans, &row0, blocked, &mut paged_sketch_updates, &mut l2_sketch_updates);
        }
        // Zero contiguous window K/V scratch (`[bz.sk, bz.lg)`) before prefill/mixed spans on Layer 2.
        if n_dec < spans.len() && !blocked {
            let bz = self.ba.get();
            let zr = prefill_scratch_zero_range(&bz);
            e.pso(&self.gpu.pso("k_zero"));
            e.bytes(&zr, 5);
            e.dispatch(((zr[1] as usize).div_ceil(1024), 1, 1), 256);
            e.barrier();
        }
        let dec_meta = if n_dec > 0 && blocked {
            let dec_spans = &spans[..n_dec];
            let n = n_dec;
            let align64 = |x: usize| x.div_ceil(64) * 64;
            let grp_floats = std::mem::size_of::<DecAttnGroup>() / 4;
            let desc_off = self.dstart.get() + n as u32 * self.ar.total;
            let kv_cur_off = desc_off + align64(n * (std::mem::size_of::<DecodeSpanDesc>() / 4)) as u32;
            let swa_grp_off = kv_cur_off + align64(n * 2 * NKV * HD) as u32;
            let full_grp_off = swa_grp_off + align64(n * MAX_SWA_SPLIT * grp_floats) as u32;
            let swa_kps = decode_split_kps(true, self.max_ctx);
            let full_kps = decode_split_kps(false, self.max_ctx);
            let mut swa_ranges = Vec::with_capacity(n);
            let mut full_ranges = Vec::with_capacity(n);
            let mut full_recent_starts = Vec::with_capacity(n);
            let full_budget = self.full_attn_budget();
            let mut dense_full_spans: Vec<usize> = Vec::with_capacity(n);
            let mut sparse_tasks: Vec<SparseDecTask> = Vec::new();
            let mut sparse_task_blks: Vec<(usize, usize)> = Vec::new();
            let mut pass_sel_stride = 0usize;
            let mut sparse_max_nsplit = 0usize;
            let mut sparse_max_total_blks = 0usize;
            let qstride = if self.hgemm { NH * HD / 2 } else { NH * HD };
            let slab = self.blocked_slab.borrow();
            {
                let act = self.act.borrow();
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(
                        (act.contents().as_ptr() as *mut f32).add(desc_off as usize) as *mut DecodeSpanDesc,
                        n,
                    )
                };
                for (si, sp) in dec_spans.iter().enumerate() {
                    let slot = sp.lane.blocked_slot.as_ref().expect("blocked lane missing slab slot");
                    assert!(Rc::ptr_eq(&slot.slab, &self.blocked_slab), "blocked lane belongs to a different Engine");
                    let pos = sp.p0;
                    assert!(pos * 4 < sp.lane.toks.length(), "decode pos {pos} out of bounds for lane.toks");
                    let tok_id = unsafe { *(sp.lane.toks.contents().as_ptr() as *const i32).add(pos) };
                    let (swa_first_pos, _sk, _swa_sp_lo, swa_nsplit) = decode_split_grid(true, pos, self.max_ctx);
                    let swa_nkeys = pos + 1 - swa_first_pos;
                    let sp_plan = self.sparse_plan_at(pos);
                    let fp = full_attn_decode_plan(pos, self.max_ctx, full_budget);
                    let full_tau = 1.0 + self.log_alpha * (((pos + 1) as f32 / self.log_floor).max(1.0)).ln();
                    let bt_full_base =
                        u32::try_from(slab.bt_u64_base(slot.slot_idx, false)).expect("bt_full_base fits u32");
                    let part_off = self.dstart.get() + si as u32 * self.ar.total + self.ar.part;
                    swa_ranges.push((swa_first_pos, pos));
                    full_ranges.push((0usize, pos));
                    full_recent_starts.push(fp.recent_start);
                    let (f_nkeys, f_kps, f_nsplit, f_recent_start) = if sp_plan.passthrough {
                        dense_full_spans.push(si);
                        (fp.nkeys as u32, full_kps as u32, fp.nsplit as u32, fp.recent_start as u32)
                    } else {
                        let sel_out_base = pass_sel_stride;
                        pass_sel_stride += NKV * sp_plan.total_sel_blocks;
                        sparse_max_nsplit = sparse_max_nsplit.max(sp_plan.nsplit);
                        sparse_max_total_blks = sparse_max_total_blks.max(sp_plan.total_blocks);
                        sparse_task_blks.push((sel_out_base, sp_plan.total_sel_blocks));
                        sparse_tasks.push(SparseDecTask {
                            span_idx: si as u32,
                            pos: pos as u32,
                            bt_full_base,
                            anchor_blks: sp_plan.anchor_blocks as u32,
                            far_start_blk: sp_plan.far_start_blk as u32,
                            n_far_blks: sp_plan.n_far_blocks as u32,
                            recent_start_blk: sp_plan.recent_start_blk as u32,
                            total_blks: sp_plan.total_blocks as u32,
                            top_k: sp_plan.top_k as u32,
                            total_sel_blks: sp_plan.total_sel_blocks as u32,
                            blks_per_split: sp_plan.blks_per_split as u32,
                            nsplit: sp_plan.nsplit as u32,
                            sel_out_base: sel_out_base as u32,
                            qp_off: b.qp + (si * qstride) as u32,
                            rp_off: b.rp + (si * (NH * NREL)) as u32,
                            sink_off: b.sink + (si * NH) as u32,
                            kv_cur_off: kv_cur_off + (si * (2 * NKV * HD)) as u32,
                            part_off,
                            kv_cap: 0,
                            flags: (self.hgemm as u32) | (((!self.hgemm) as u32) << 1),
                        });
                        (
                            (sp_plan.total_sel_blocks * crate::blocks::BLOCK) as u32,
                            (sp_plan.blks_per_split * crate::blocks::BLOCK) as u32,
                            sp_plan.nsplit as u32,
                            0u32,
                        )
                    };
                    dst[si] = DecodeSpanDesc {
                        tok_id,
                        pos: pos as u32,
                        cs_base: slab.cs_f32_base(slot.slot_idx),
                        bt_full_base,
                        bt_win_base: u32::try_from(slab.bt_u64_base(slot.slot_idx, true))
                            .expect("bt_win_base fits u32"),
                        part_off,
                        swa_nkeys: swa_nkeys as u32,
                        swa_first_pos: swa_first_pos as u32,
                        swa_kps: swa_kps as u32,
                        swa_nsplit: swa_nsplit as u32,
                        full_nkeys: f_nkeys,
                        full_kps: f_kps,
                        full_nsplit: f_nsplit,
                        full_tau,
                        swa_tau: 1.0,
                        full_recent_start: f_recent_start,
                    };
                }
            }
            // Build grouped shared-KV decode descriptors ONCE for all 40 SWA passes and all 8 full passes.
            let no_grp = !fast_paths::grouped_decode_attn_gate(self.no_grp_dec.get()).is_on();
            let tables: Vec<std::cell::Ref<'_, crate::blocks::BlockTable>> =
                dec_spans.iter().map(|sp| sp.lane.block_table.borrow()).collect();
            let swa_groups = build_decode_groups(&swa_ranges, swa_kps, no_grp, |si, blk| {
                tables[si]
                    .get(crate::blocks::BlockKind::Window, crate::blocks::BlockIndex::new(blk as u32))
                    .ok()
                    .flatten()
                    .map(|e| (e.slot().get(), e.generation()))
            });
            let full_groups = if sparse_tasks.is_empty() {
                build_full_decode_groups(&full_ranges, &full_recent_starts, full_kps, no_grp, |si, blk| {
                    tables[si]
                        .get(crate::blocks::BlockKind::Full, crate::blocks::BlockIndex::new(blk as u32))
                        .ok()
                        .flatten()
                        .map(|e| (e.slot().get(), e.generation()))
                })
            } else if dense_full_spans.is_empty() {
                Vec::new()
            } else {
                let sub_ranges: Vec<(usize, usize)> = dense_full_spans.iter().map(|&si| full_ranges[si]).collect();
                let sub_recent: Vec<usize> = dense_full_spans.iter().map(|&si| full_recent_starts[si]).collect();
                let mut grps = build_full_decode_groups(&sub_ranges, &sub_recent, full_kps, no_grp, |sub_i, blk| {
                    let si = dense_full_spans[sub_i];
                    tables[si]
                        .get(crate::blocks::BlockKind::Full, crate::blocks::BlockIndex::new(blk as u32))
                        .ok()
                        .flatten()
                        .map(|e| (e.slot().get(), e.generation()))
                });
                for g in &mut grps {
                    for u in 0..g.count as usize {
                        g.span_idx[u] = dense_full_spans[g.span_idx[u] as usize] as u16;
                    }
                }
                grps
            };
            let (mut sparse_tasks_u32_off, mut sparse_sel_u32_base) = (0u32, 0u32);
            if !sparse_tasks.is_empty() {
                let mut dirty_slots: Vec<[u32; 2]> = Vec::new();
                let mut seen_pool_idx = std::collections::HashSet::new();
                let mut staged_slot_valid: std::collections::HashMap<u32, u8> = std::collections::HashMap::new();
                {
                    let pools = self.block_pool.borrow();
                    for task in &sparse_tasks {
                        let si = task.span_idx as usize;
                        let pos = task.pos as usize;
                        let total_blks = task.total_blks as usize;
                        for blk in 0..total_blks {
                            let exp = if blk + 1 < total_blks {
                                crate::blocks::BLOCK as u8
                            } else {
                                (pos & (crate::blocks::BLOCK - 1)) as u8
                            };
                            if exp == 0 {
                                continue;
                            }
                            let bi = crate::blocks::BlockIndex::new(blk as u32);
                            let Some(entry) = tables[si].get(crate::blocks::BlockKind::Full, bi).ok().flatten() else {
                                continue;
                            };
                            let slot = entry.slot();
                            let cur_valid = staged_slot_valid
                                .get(&slot.get())
                                .copied()
                                .unwrap_or_else(|| pools.full.slot_sketch_valid_len(slot).unwrap_or(0));
                            if cur_valid < exp {
                                let p_idx = slot.pool_index().get();
                                if seen_pool_idx.insert(p_idx) {
                                    dirty_slots.push([p_idx, u32::from(exp)]);
                                }
                                let sk_epoch = pools.full.slot_sketch_epoch(slot).unwrap_or(0);
                                staged_slot_valid.insert(slot.get(), exp);
                                paged_sketch_updates.push((slot, entry.generation(), sk_epoch, 0, exp));
                            }
                        }
                    }
                    if one_pass_dry.is_none() {
                        for (si, sp) in dec_spans.iter().enumerate() {
                            let cur_blk = sp.p0 / crate::blocks::BLOCK;
                            let bi = crate::blocks::BlockIndex::new(cur_blk as u32);
                            if let Some(entry) = tables[si].get(crate::blocks::BlockKind::Full, bi).ok().flatten() {
                                let slot = entry.slot();
                                let prev = staged_slot_valid
                                    .get(&slot.get())
                                    .copied()
                                    .unwrap_or_else(|| pools.full.slot_sketch_valid_len(slot).unwrap_or(0));
                                let ib = sp.p0 & (crate::blocks::BLOCK - 1);
                                let sb_start = ((ib / crate::blocks::WHT2_SUB_TOKS) * crate::blocks::WHT2_SUB_TOKS) as u8;
                                let next_valid = crate::blocks::advance_contiguous_sketch_valid_len(prev, ib);
                                if next_valid > prev {
                                    let sk_epoch = pools.full.slot_sketch_epoch(slot).unwrap_or(0);
                                    staged_slot_valid.insert(slot.get(), next_valid);
                                    paged_sketch_updates.push((slot, entry.generation(), sk_epoch, sb_start, next_valid));
                                }
                            }
                        }
                    }
                }
                let dirty_u32 = dirty_slots.len() * 2;
                let tasks_off = dirty_u32.div_ceil(64) * 64;
                let tasks_u32_len = sparse_tasks.len() * (std::mem::size_of::<SparseDecTask>() / 4);
                let sel_base = (tasks_off + tasks_u32_len).div_ceil(64) * 64;
                let total_u32 = sel_base + crate::blocks::FULL_PASSES * pass_sel_stride;
                let sbuf = self.ensure_sparse_buf(total_u32);
                unsafe {
                    let base_u32 = sbuf.contents().as_ptr() as *mut u32;
                    if !dirty_slots.is_empty() {
                        std::ptr::copy_nonoverlapping(dirty_slots.as_ptr() as *const u32, base_u32, dirty_u32);
                    }
                    std::ptr::copy_nonoverlapping(
                        sparse_tasks.as_ptr(),
                        base_u32.add(tasks_off) as *mut SparseDecTask,
                        sparse_tasks.len(),
                    );
                }
                sparse_tasks_u32_off = tasks_off as u32;
                sparse_sel_u32_base = sel_base as u32;
                self.last_sparse_meta.set((sparse_tasks.len(), pass_sel_stride, sel_base));
                self.sparse_prefill.count_decode_tasks(sparse_tasks.len());
                *self.last_sparse_task_blks.borrow_mut() = sparse_task_blks;
                if !dirty_slots.is_empty() {
                    let (slots_per_slab, sketch_buf) = {
                        let pools = self.block_pool.borrow();
                        (
                            pools.full.slots_per_slab() as u32,
                            pools
                                .full
                                .gpu_sketch_buffer()
                                .expect("Layer 3 Full pool missing GPU sketch buffer")
                                .clone(),
                        )
                    };
                    self.bind_pool_slabs(&e, false);
                    e.buf(&sketch_buf, 0, 13);
                    e.buf(&sbuf, 0, 14);
                    let ba = BuildSketchSlotsArgs {
                        n_slots: dirty_slots.len() as u32,
                        slots_per_slab,
                        pad: [0; 2],
                    };
                    self.go(
                        &e,
                        C_KVPREP,
                        "k_build_full_sketch_slots",
                        &ba,
                        (dirty_slots.len(), NKV, crate::blocks::FULL_PASSES),
                        128,
                    );
                    e.buf(&self.act.borrow(), 0, 3);
                }
            }
            debug_assert!(swa_groups.len() <= n * MAX_SWA_SPLIT);
            debug_assert!(full_groups.len() <= n * split_scratch_slots(self.max_ctx));
            let partition_copy = |groups: &[DecAttnGroup], base_off: u32| -> (u32, usize, u32, usize) {
                let mut n_solo = 0usize;
                for g in groups {
                    if g.count == 1 {
                        n_solo += 1;
                    }
                }
                let n_shared = groups.len() - n_solo;
                let shared_off = base_off + (n_solo * grp_floats) as u32;
                let act = self.act.borrow();
                unsafe {
                    let dst_solo = (act.contents().as_ptr() as *mut f32).add(base_off as usize) as *mut DecAttnGroup;
                    let dst_shared =
                        (act.contents().as_ptr() as *mut f32).add(shared_off as usize) as *mut DecAttnGroup;
                    let (mut is, mut ig) = (0usize, 0usize);
                    for &g in groups {
                        if g.count == 1 {
                            *dst_solo.add(is) = g;
                            is += 1;
                        } else {
                            *dst_shared.add(ig) = g;
                            ig += 1;
                        }
                    }
                }
                (base_off, n_solo, shared_off, n_shared)
            };
            let (swa_solo_off, n_swa_solo, swa_shared_off, n_swa_shared) = partition_copy(&swa_groups, swa_grp_off);
            let (full_solo_off, n_full_solo, full_shared_off, n_full_shared) =
                partition_copy(&full_groups, full_grp_off);
            drop(tables);
            // Bind shared blocked `CS` (buffer 4) and `BT` (buffer 8) ONCE for the entire decode step.
            e.buf(slab.cs_buf.as_ref().expect("blocked slab missing cs_buf"), 0, 4);
            e.buf(slab.bt_buf.as_ref().expect("blocked slab missing bt_buf"), 0, 8);
            if chunk > 0 {
                slab_bufs = Some((slab.cs_buf.clone().expect("cs_buf"), slab.bt_buf.clone().expect("bt_buf")));
            }
            let ea = EmbedDecArgs {
                emb_lo: self.tok_embd.off as u32,
                emb_hi: (self.tok_embd.off >> 32) as u32,
                row_bytes: self.tok_embd.row_bytes,
                norm_off: self.tok_norm,
                out_off: b.vec(0),
                desc_off,
                eps: self.eps,
                pad: 0,
            };
            if self.embed_packed(&e, packed::Tokens::Descriptors(desc_off), b.vec(0), n) {
                e.barrier();
            } else {
                self.on_weights_of(&e, &self.tok_embd, || self.go(&e, C_EMBED, "k_embed_dec", &ea, (n, 1, 1), 256));
            }
            drop(slab);
            if n_dec < spans.len() {
                for (si, sp) in spans.iter().enumerate().skip(n_dec) {
                    let r0 = (row0[si] * E) as u32;
                    let ea_pf = EmbedArgs {
                        emb_lo: self.tok_embd.off as u32,
                        emb_hi: (self.tok_embd.off >> 32) as u32,
                        row_bytes: self.tok_embd.row_bytes,
                        norm_off: self.tok_norm,
                        out0: b.vec(0) + r0,
                        out1: b.vec(0) + r0,
                        tok_index: sp.p0 as u32,
                        eps: self.eps,
                    };
                    e.buf(&sp.lane.toks, 0, 6);
                    if !self.embed_packed(&e, packed::Tokens::Buffer(sp.p0 as u32), b.vec(0) + r0, sp.t) {
                        self.on_weights_of(&e, &self.tok_embd, || self.go_nb(&e, C_EMBED, "k_embed", &ea_pf, (sp.t, 1, 1), 256));
                    }
                }
                e.barrier();
            }
            Some(DecBatchMeta {
                desc_off,
                kv_cur_off,
                swa_solo_off,
                swa_shared_off,
                n_swa_solo,
                n_swa_shared,
                full_solo_off,
                full_shared_off,
                n_full_solo,
                n_full_shared,
                swa_kps: swa_kps as u32,
                full_kps: full_kps as u32,
                n_sparse_tasks: sparse_tasks.len(),
                sparse_max_nsplit,
                sparse_max_total_blks,
                sparse_tasks_u32_off,
                sparse_sel_u32_base,
                sparse_pass_sel_stride: pass_sel_stride as u32,
            })
        } else {
            if n_dec > 0 && !blocked && self.sparse_topk().is_some() {
                assert!(spans[..n_dec].iter().all(|sp| !self.on(sp.lane).tier_on()), "--sparse-topk cannot be combined with --kv-disk");
                let align64 = |x: usize| x.div_ceil(64) * 64;
                let n = n_dec;
                let desc_off = self.dstart.get() + n as u32 * self.ar.total;
                let kv_cur_off = desc_off + align64(n * (std::mem::size_of::<DecodeSpanDesc>() / 4)) as u32;
                let qstride = if self.hgemm { NH * HD / 2 } else { NH * HD };
                let mut l2_tasks: Vec<SparseDecTask> = Vec::new();
                let mut l2_task_blks: Vec<(usize, usize)> = Vec::new();
                let mut pass_sel_stride = 0usize;
                for (si, sp) in spans[..n_dec].iter().enumerate() {
                    let pos = sp.p0;
                    let r0 = row0[si];
                    let sp_plan = self.sparse_plan_at(pos);
                    if !sp_plan.passthrough {
                        let (_, cur_blk_valid) =
                            self.catch_up_l2_sketch(&e, sp.lane, pos, &mut l2_sketch_updates);
                        if one_pass_dry.is_none() {
                            let cur_blk = pos / crate::blocks::BLOCK;
                            let ib = pos & (crate::blocks::BLOCK - 1);
                            let next_valid =
                                crate::blocks::advance_contiguous_sketch_valid_len(cur_blk_valid, ib);
                            if next_valid > cur_blk_valid {
                                let sb_start = ((ib / crate::blocks::WHT2_SUB_TOKS) * crate::blocks::WHT2_SUB_TOKS) as u8;
                                let mut st = sp.lane.full_sketch_valid.borrow_mut();
                                let epoch = st.epoch;
                                if cur_blk < st.encoded_valid.len() && next_valid > st.encoded_valid[cur_blk] {
                                    st.encoded_valid[cur_blk] = next_valid;
                                }
                                drop(st);
                                l2_sketch_updates.push((
                                    Rc::downgrade(&sp.lane.full_sketch_valid),
                                    epoch,
                                    cur_blk,
                                    sb_start,
                                    next_valid,
                                ));
                            }
                        }
                        let sel_out_base = pass_sel_stride;
                        pass_sel_stride += NKV * sp_plan.total_sel_blocks;
                        l2_task_blks.push((sel_out_base, sp_plan.total_sel_blocks));
                        l2_tasks.push(SparseDecTask {
                            span_idx: si as u32,
                            pos: pos as u32,
                            bt_full_base: 0,
                            anchor_blks: sp_plan.anchor_blocks as u32,
                            far_start_blk: sp_plan.far_start_blk as u32,
                            n_far_blks: sp_plan.n_far_blocks as u32,
                            recent_start_blk: sp_plan.recent_start_blk as u32,
                            total_blks: sp_plan.total_blocks as u32,
                            top_k: sp_plan.top_k as u32,
                            total_sel_blks: sp_plan.total_sel_blocks as u32,
                            blks_per_split: sp_plan.blks_per_split as u32,
                            nsplit: sp_plan.nsplit as u32,
                            sel_out_base: sel_out_base as u32,
                            qp_off: b.qp + (r0 * qstride) as u32,
                            rp_off: b.rp + (r0 * (NH * NREL)) as u32,
                            sink_off: b.sink + (r0 * NH) as u32,
                            kv_cur_off: kv_cur_off + (si * (2 * NKV * HD)) as u32,
                            part_off: self.dstart.get() + si as u32 * self.ar.total + self.ar.part,
                            kv_cap: sp.lane.full_cap.get() as u32,
                            flags: (self.hgemm as u32) | (((!self.hgemm) as u32) << 1),
                        });
                    }
                }
                if !l2_tasks.is_empty() {
                    let tasks_u32_len = l2_tasks.len() * (std::mem::size_of::<SparseDecTask>() / 4);
                    let sel_base = tasks_u32_len.div_ceil(64) * 64;
                    let total_u32 = sel_base + crate::blocks::FULL_PASSES * pass_sel_stride;
                    let sbuf = self.ensure_sparse_buf(total_u32);
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            l2_tasks.as_ptr(),
                            sbuf.contents().as_ptr() as *mut SparseDecTask,
                            l2_tasks.len(),
                        );
                    }
                    self.last_sparse_meta.set((l2_tasks.len(), pass_sel_stride, sel_base));
                self.sparse_prefill.count_decode_tasks(l2_tasks.len());
                    *self.last_sparse_task_blks.borrow_mut() = l2_task_blks;
                }
            }
            self.bind_lane(&e, spans[0].lane);
            for (si, sp) in spans.iter().enumerate() {
                let r0 = (row0[si] * E) as u32;
                let ea = EmbedArgs {
                    emb_lo: self.tok_embd.off as u32,
                    emb_hi: (self.tok_embd.off >> 32) as u32,
                    row_bytes: self.tok_embd.row_bytes,
                    norm_off: self.tok_norm,
                    out0: b.vec(0) + r0,
                    out1: b.vec(0) + r0,
                    tok_index: sp.p0 as u32,
                    eps: self.eps,
                };
                e.buf(&sp.lane.toks, 0, 6);
                if !self.embed_packed(&e, packed::Tokens::Buffer(sp.p0 as u32), b.vec(0) + r0, sp.t) {
                    self.on_weights_of(&e, &self.tok_embd, || self.go_nb(&e, C_EMBED, "k_embed", &ea, (sp.t, 1, 1), 256));
                }
            }
            e.barrier();
            None
        };
        // Last layer: nothing after the batch reads its outputs except the final token (logits) and the conv states (last 3
        // rows of the two branch outputs). It is a full-attention layer, so K/V still cover every token, but queries, attention,
        // output projection and FFN only run from row t-8: the conv/residual chain makes rows >= t-2 of the result exact.
        // A single span keeps its tail rows in place (`trim`); several spans gather theirs into compact rows (`tail_plan`).
        let mut trim = [0usize; N_PHYS];
        let mut tail_plan: Option<TailPlan> = None;
        // A mixed step trims its prefill spans too (`INK_MIXED_TAIL_TRIM`): its one-row decode rows keep their row, at
        // compact row `si` = batch row `si` (`TailPlan::for_step`), where the decode kernels read and write it.
        // A span keeping its state after `m` rows needs the last layer's convolution inputs on rows `m - 3..m`, exact:
        // its trim starts at most `KEEP_TRIM_ROWS` rows before the first kept prefix (`keep_trim_start`).
        let keeping = self.arm_span_keep(spans, n_dec);
        if fast_paths::tail_trim_step(self.hgemm, self.tail.get(), self.mixed_tail.get(), n_dec, spans.len(), verify_k.is_some()) {
            let starts: Vec<usize> = (0..spans.len()).map(|si| self.keep_trim_start(spans, si, keeping)).collect();
            if spans.len() == 1 {
                trim[N_PHYS - 1] = starts[0];
            } else if self.batch_adapter(spans) == crate::lora::NO_ADAPTER {
                // (a runtime LoRA's q / o jobs address the batch rows `[ts, t)` of one span, not compact tails)
                tail_plan = TailPlan::for_step(&spans.iter().map(|sp| sp.t).collect::<Vec<_>>(), &starts, n_dec, &row0);
                if tail_plan.is_some() && n_dec > 0 {
                    self.mixed_tail_plans.set(self.mixed_tail_plans.get() + 1);
                }
            }
        }
        // After each layer: every `chunk` layers, commit what is encoded and continue in a new buffer, bound alike.
        let mut layers_done = 0usize;
        let mut flush = |e: &mut Enc, seg_cb: &mut CmdBuf| {
            layers_done += 1;
            if chunk == 0 || !layers_done.is_multiple_of(chunk) {
                return;
            }
            let next = self.gpu.cmd();
            std::mem::replace(e, Enc::new(&next)).end();
            seg_cb.commit();
            self.early_cbs.borrow_mut().push(std::mem::replace(seg_cb, next));
            self.bind_eng(e);
            match &slab_bufs {
                Some((cs, bt)) => {
                    e.buf(cs, 0, 4);
                    e.buf(bt, 0, 8);
                }
                None => self.bind_lane(e, spans[0].lane),
            }
        };
        let mut va = VecAlloc { next: 1, n: B_NVEC };
        let mut blocks: Vec<usize> = Vec::new();
        let mut cur = 0usize;
        if verify_k.is_some() {
            self.verify_record.set(true);
        }
        for (ip, &tr) in trim.iter().enumerate().take(LOOP_START) {
            cur = self.layer_b_ex(
                &e,
                spans,
                &row0,
                t,
                n_dec,
                dec_meta,
                ip,
                ip,
                cur,
                &mut blocks,
                None,
                &mut va,
                &[],
                tr,
                None,
                false,
            );
            flush(&mut e, &mut seg_cb);
        }
        let prelude = cur;
        let prelude_blocks = blocks.clone();
        let mut bank = (0usize, 0usize);
        let mut lg_weak_buf: Option<Buf> = None;
        let n_passes = if one_pass_dry.is_some() { 1 } else { N_PASS };
        let coda_dry = one_pass_dry.unwrap_or(false);
        // The test binary can plant a weak-pass state write to verify the model gate.
        let dry_weak_state = !cfg!(test) || std::env::var_os("INKY_TEST_LOOPCD_WRITE_WEAK_STATE").is_none();
        for pass in 0..n_passes {
            if pass > 0 {
                cur = prelude;
                blocks = prelude_blocks.clone();
            }
            let msg = if pass > 0 { Some(bank) } else { None };
            let pinned: Vec<usize> = {
                let mut p = vec![prelude];
                if pass > 0 {
                    p.push(bank.0);
                    p.push(bank.1);
                }
                p
            };
            for ip in LOOP_START..LOOP_END {
                cur = self.layer_b_ex(
                    &e,
                    spans,
                    &row0,
                    t,
                    n_dec,
                    dec_meta,
                    slot_of(pass, ip),
                    ip,
                    cur,
                    &mut blocks,
                    msg,
                    &mut va,
                    &pinned,
                    0,
                    None,
                    false,
                );
                flush(&mut e, &mut seg_cb);
            }
            bank = (blocks[prelude_blocks.len() + 1], cur);
            if one_pass_dry.is_none() {
                self.hidden_loop_boundary(&e, pass, [b.vec(bank.0), b.vec(bank.1)],
                    [b.vec(B_NVEC), b.vec(B_NVEC + 1)], t);
            }
            if pass == 0 && run_loopcd && one_pass_dry.is_none() {
                // Exact dry-state weak reference pass (z_1) immediately after pass 0, while CS[18..24] and
                // KV[18..24] still hold the untouched pos - 1 state.
                let mut cur_w = cur;
                let mut blocks_w = blocks.clone();
                let pinned_w = [prelude, bank.0, bank.1];
                for ip in LOOP_END..N_PHYS {
                    cur_w = self.layer_b_ex(
                        &e,
                        spans,
                        &row0,
                        t,
                        n_dec,
                        dec_meta,
                        ip,
                        ip,
                        cur_w,
                        &mut blocks_w,
                        None,
                        &mut va,
                        &pinned_w,
                        0,
                        None,
                        dry_weak_state,
                    );
                }
                let n = spans.len();
                self.encode_logits_head(&e, &blocks_w, cur_w, n, b.lg, true);
                let weak_buf = self.expect_lg_weak(n);
                let n_words = n * self.vocab_pad();
                let dc = DevCopyArgs { src: b.lg, dst: 0, n: n_words as u32, pad: 0 };
                e.buf(&weak_buf, 0, 3);
                self.go(&e, C_LMHEAD, "k_devcopy", &dc, (n_words.div_ceil(1024), 1, 1), 1024);
                e.buf(&self.act.borrow(), 0, 3);
                lg_weak_buf = Some(weak_buf);
            }
        }
        for (ip, &tr) in trim.iter().enumerate().take(N_PHYS).skip(LOOP_END) {
            cur = self.layer_b_ex(
                &e,
                spans,
                &row0,
                t,
                n_dec,
                dec_meta,
                ip,
                ip,
                cur,
                &mut blocks,
                None,
                &mut va,
                &[],
                tr,
                if ip == N_PHYS - 1 { tail_plan.as_ref() } else { None },
                coda_dry,
            );
            flush(&mut e, &mut seg_cb);
        }
        self.verify_record.set(false);
        if keeping {
            self.span_keep_record.set(false);
            if let Some(g) = self.span_keep.borrow_mut().as_mut() {
                g.encoded = true;
            }
        }
        *self.verify_sparse.borrow_mut() = None;
        // Three logit destinations stay as they are. A single-span prefill reads ar.logits. A multi-span prefill
        // reads b.lg, one row per span. Decode writes gemm_h into b.lg with ldo = vocab_pad. Verify is a fourth
        // use of b.lg, for that span only: 1+k rows, one per position, argmax off.
        if verify_k.is_some() && self.hgemm && !self.exact && t > 1 && self.packed_verify_head.get() {
            // Every verify position needs a row. The packed input order is already
            // the span-major order read by the rejection sampler.
            self.encode_logits_head(&e, &blocks, cur, t, b.lg, false);
            self.packed_verify_batches.set(self.packed_verify_batches.get() + 1);
        } else if let Some(k) = verify_k {
            let ar = self.ar;
            let rows = 1 + k;
            let vp = self.vocab_pad();
            for (si, sp) in spans.iter().enumerate() {
                for r in 0..sp.t {
                    let row = ((row0[si] + r) * E) as u32;
                    let lg = b.lg + ((si * rows + r) * vp) as u32;
                    let mut st: Vec<u32> = blocks.iter().map(|&v| b.vec(v) + row).collect();
                    st.push(b.vec(cur) + row);
                    let j = self.mix_job_off(
                        &st,
                        self.output_res_query as i32,
                        1,
                        &[ar.fout],
                        &[self.output_norm as i32],
                        0,
                    );
                    self.span_row_logits(&e, j, lg);
                }
            }
        } else if logits {
            let ar = self.ar;
            if n_dec > 0 {
                // Decode rows `0..n_dec`: one batched output mix + LM-head GEMM (`dec = true`) into `b.lg[0..n_dec]`.
                self.encode_logits_head(&e, &blocks, cur, n_dec, b.lg, true);
                if pure_dec {
                    if let Some(weak_buf) = lg_weak_buf.as_ref() {
                        let la = LoopCdArgs {
                            logits_off: b.lg,
                            n: self.n_vocab as u32,
                            stride: self.vocab_pad() as u32,
                            raw_top2: raw_top2(),
                            softcap: self.softcap,
                            pad1: 0,
                            pad2: 0,
                            pad3: 0,
                        };
                        e.bytes_slice(&lane_omegas, 8);
                        e.buf(weak_buf, 0, 9);
                        self.dispatch_loopcd_blend(&e, &la, n_dec);
                        self.guided_logit_rows.set(guided_rows(&lane_omegas));
                    }
                }
                if argmax {
                    for (si, sp) in spans[..n_dec].iter().enumerate() {
                        let nparts = 128u32;
                        let am = ArgmaxArgs {
                            logits_off: b.lg + (si * self.vocab_pad()) as u32,
                            n: self.n_vocab as u32,
                            part_off: ar.amax,
                            nparts,
                            out_index: (sp.p0 + 1) as u32,
                            checked: 0,
                            never_tok: self.never_tok.get(),
                            pad: 0,
                        };
                        e.buf(&sp.lane.toks, 0, 6);
                        self.go(&e, C_ARGMAX, "k_argmax1", &am, (nparts as usize, 1, 1), 1024);
                        self.go(&e, C_ARGMAX, "k_argmax2", &am, (1, 1, 1), 32);
                    }
                }
            }
            if n_dec < spans.len() {
                // Prefill spans `n_dec..` that read logits. Several spans (decode rows of a mixed step count, they
                // put the prefill rows in `b.lg`): their logits rows through one LM-head GEMM, the output matrix read
                // once, not once a span ([`Self::span_logits_batched`]).
                let want: Vec<usize> =
                    (n_dec..spans.len()).filter(|&si| prefill_span_reads_logits(logits, span_logits_mask, si)).collect();
                let batched =
                    fast_paths::span_logits_batch_step(self.hgemm, self.per_span_logits.get(), spans.len(), want.len())
                        && self.span_logits_batched(&e, spans, &row0, &blocks, cur, &want);
                if batched {
                    self.batched_logits_steps.set(self.batched_logits_steps.get() + 1);
                }
                for &si in &want {
                    let sp = &spans[si];
                    let lg = if spans.len() == 1 { ar.logits } else { b.lg + (si * self.vocab_pad()) as u32 };
                    if !batched {
                        let last = ((row0[si] + sp.t - 1) * E) as u32;
                        let mut st: Vec<u32> = blocks.iter().map(|&v| b.vec(v) + last).collect();
                        st.push(b.vec(cur) + last);
                        let j = self.mix_job_off(
                            &st,
                            self.output_res_query as i32,
                            1,
                            &[ar.fout],
                            &[self.output_norm as i32],
                            0,
                        );
                        self.span_row_logits(&e, j, lg);
                    }
                    if argmax {
                        let nparts = 128u32;
                        let am = ArgmaxArgs {
                            logits_off: lg,
                            n: self.n_vocab as u32,
                            part_off: ar.amax,
                            nparts,
                            out_index: (sp.p0 + sp.t) as u32,
                            checked: 0,
                            never_tok: self.never_tok.get(),
                            pad: 0,
                        };
                        e.buf(&sp.lane.toks, 0, 6);
                        self.go(&e, C_ARGMAX, "k_argmax1", &am, (nparts as usize, 1, 1), 1024);
                        self.go(&e, C_ARGMAX, "k_argmax2", &am, (1, 1, 1), 32);
                    }
                }
            }
        }
        // Verify spans record their blocks like prefill: on full acceptance every row is final; any rejected row is
        // restored by `rollback_verify`, which marks its block's sketch dirty (bumping the epoch past this batch).
        if n_dec < spans.len() && self.sparse_topk().is_some() && one_pass_dry.is_none() {
            if blocked {
                let pools = self.block_pool.borrow();
                for sp in &spans[n_dec..] {
                    let end_pos = sp.p0 + sp.t;
                    let lo_blk = sp.p0 / crate::blocks::BLOCK;
                    let hi_blk = (end_pos - 1) / crate::blocks::BLOCK;
                    let tbl = sp.lane.block_table.borrow();
                    for blk in lo_blk..=hi_blk {
                        let bi = crate::blocks::BlockIndex::new(blk as u32);
                        if let Some(entry) = tbl.get(crate::blocks::BlockKind::Full, bi).ok().flatten() {
                            let slot = entry.slot();
                            let valid_toks = (end_pos - blk * crate::blocks::BLOCK).min(crate::blocks::BLOCK) as u8;
                            let prev = pools.full.slot_sketch_valid_len(slot).unwrap_or(0);
                            if valid_toks > prev {
                                let sk_epoch = pools.full.slot_sketch_epoch(slot).unwrap_or(0);
                                paged_sketch_updates.push((slot, entry.generation(), sk_epoch, 0, valid_toks));
                            }
                        }
                    }
                }
            } else {
                for sp in &spans[n_dec..] {
                    let end_pos = sp.p0 + sp.t;
                    let lo_blk = sp.p0 / crate::blocks::BLOCK;
                    let hi_blk = (end_pos - 1) / crate::blocks::BLOCK;
                    let weak = Rc::downgrade(&sp.lane.full_sketch_valid);
                    let mut st = sp.lane.full_sketch_valid.borrow_mut();
                    let epoch = st.epoch;
                    for blk in lo_blk..=hi_blk {
                        let valid_toks = (end_pos - blk * crate::blocks::BLOCK).min(crate::blocks::BLOCK) as u8;
                        if blk < st.encoded_valid.len() && valid_toks > st.encoded_valid[blk] {
                            st.encoded_valid[blk] = valid_toks;
                        }
                        if blk < st.committed_valid.len() && valid_toks > st.committed_valid[blk] {
                            l2_sketch_updates.push((weak.clone(), epoch, blk, 0, valid_toks));
                        }
                    }
                }
            }
        }
        self.stage_pending_sketch_batch(cb, paged_sketch_updates, l2_sketch_updates);
        e.end();
        if chunk > 0 {
            seg_cb.commit();
            self.early_cbs.borrow_mut().push(seg_cb);
            self.chunked_decode_steps.set(self.chunked_decode_steps.get() + 1);
        }
    }

    fn span_row_logits(&self, e: &Enc, mut job: MixJob, logits: u32) {
        if self.hgemm {
            let half = self.ba.get().xh[0];
            job.hout[0] = half as i32;
            job.nof32 = 1;
            self.mix_t(e, C_OMIX, &[job], 1);
            let mut hs = Engine::hseg(&self.output, half, logits);
            hs.ldo = self.vocab_pad() as u32;
            self.on_weights_of(e, &self.output, || self.gemm_h(e, C_LMHEAD, &[hs], 1));
        } else {
            self.mix(e, C_OMIX, &[job]);
            self.mv(e, C_LMHEAD, &[Engine::seg(&self.output, self.ar.fout, logits)]);
        }
    }

    /// The logits rows of a multi-span prefill step in one LM-head pass: span `want[k]`'s last row through the output
    /// mix into half row `k` of `xh[0]` (the same mix job [`Self::span_row_logits`] runs, so the same bits), then the
    /// GEMMs [`span_logits_gemms`] plans over those rows. A GEMM's rows are independent of how many it runs (each
    /// simdgroup owns its 16 tokens), so every row matches the one-span GEMM bit for bit. Rows land at `b.lg` row
    /// `want[k]`: straight there when `want` is `0..m`, else through the MoE output scratch (`b.yd`, idle after the
    /// last layer) and a `k_rowcopy` scatter. False, with nothing encoded, when that scratch holds no vocabulary row.
    fn span_logits_batched(&self, e: &Enc, spans: &[Span], row0: &[usize], blocks: &[usize], cur: usize, want: &[usize]) -> bool {
        let b = self.ba.get();
        let vp = self.vocab_pad();
        let Some(gemms) = span_logits_gemms(want, span_logits_scratch_rows(&b, vp)) else {
            return false;
        };
        let half = b.xh[0];
        let jobs: Vec<MixJob> = want
            .iter()
            .enumerate()
            .map(|(k, &si)| {
                let last = ((row0[si] + spans[si].t - 1) * E) as u32;
                let mut st: Vec<u32> = blocks.iter().map(|&v| b.vec(v) + last).collect();
                st.push(b.vec(cur) + last);
                let mut j = self.mix_job_off(&st, self.output_res_query as i32, 1, &[self.ar.fout], &[self.output_norm as i32], 0);
                j.hout[0] = (half + (k * E / 2) as u32) as i32;
                j.nof32 = 1;
                j
            })
            .collect();
        // inline constants hold 4 KiB: the `k_mix` fallback (INK_OLD_MIXB) passes its jobs as one array
        for c in jobs.chunks(4096 / std::mem::size_of::<MixJob>()) {
            self.mix_t(e, C_OMIX, c, 1);
        }
        for g in &gemms {
            let mut hs = Engine::hseg(&self.output, half + (g.k0 * E / 2) as u32, if g.direct { b.lg + (g.k0 * vp) as u32 } else { b.yd });
            hs.ldo = vp as u32;
            self.on_weights_of(e, &self.output, || self.gemm_h(e, C_LMHEAD, &[hs], g.rows));
            if !g.direct {
                let mut a = RowCopyArgs {
                    src_off: b.yd,
                    dst_off: b.lg,
                    words: vp as u32,
                    src_stride: vp as u32,
                    dst_stride: vp as u32,
                    nspan: g.copies.len() as u32,
                    pad: [0; 2],
                    sp: [RowCopySpan::default(); MAX_SPANS],
                };
                a.sp[..g.copies.len()].copy_from_slice(&g.copies);
                let max_rows = g.copies.iter().map(|c| c.rows as usize).max().unwrap_or(0);
                // barrier after: argmax reads b.lg, and the next GEMM rewrites the scratch
                self.go(e, C_LMHEAD, "k_rowcopy", &a, (vp.div_ceil(256), max_rows, g.copies.len()), 256);
            }
        }
        true
    }

    /// Output depth-mix and head for contiguous decode lanes or packed verification positions.
    /// Uses fp16 MPP `gemm_h` when `self.hgemm`, or f32 Metal 3 simdgroup `gemm` (`k_gemm`) when `!self.hgemm`.
    fn encode_logits_head(&self, e: &Enc, blocks: &[usize], cur: usize, n: usize, lg_off: u32, decode: bool) {
        let b = self.ba.get();
        let st: Vec<u32> = blocks.iter().map(|&v| b.vec(v)).chain(std::iter::once(b.vec(cur))).collect();
        let mut j = self.mix_job_off(&st, self.output_res_query as i32, 1, &[b.fin], &[self.output_norm as i32], E as u32);
        if self.hgemm {
            j.hout[0] = b.xh[0] as i32;
            j.nof32 = 1;
            self.mix_t(e, C_OMIX, &[j], n);
            let mut hs = Engine::hseg(&self.output, b.xh[0], lg_off);
            hs.ldo = self.vocab_pad() as u32;
            self.on_weights_of(e, &self.output, || self.gemm_h_dec(e, C_LMHEAD, &[hs], n, decode));
        } else {
            self.mix_t(e, C_OMIX, &[j], n);
            let mut gs = Engine::gseg(&self.output, b.fin, lg_off);
            gs.ldo = self.vocab_pad() as u32;
            self.gemm(e, C_LMHEAD, &[gs], n);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn layer_b_ex(
        &self,
        e: &Enc,
        spans: &[Span],
        row0: &[usize],
        t: usize,
        n_dec: usize,
        dec_meta: Option<DecBatchMeta>,
        slot: usize,
        ip: usize,
        cur: usize,
        blocks: &mut Vec<usize>,
        msg: Option<(usize, usize)>,
        va: &mut VecAlloc,
        pinned: &[usize],
        ts: usize,
        mt: Option<&TailPlan>,
        dry_state: bool,
    ) -> usize {
        let dec = n_dec == spans.len();
        let l = &self.layers[ip];
        let b = self.ba.get();
        let vo = |i: usize| b.vec(i);
        let ctl = msg.map(|_| &self.loops[ip - LOOP_START]);
        let cs_slot = (slot * NCH * 3) as u32;
        let tt = t as u32;
        let es = E as u32;
        let hatt = self.hgemm; // fp16 path: k_attn_h, half q / gate, router on the fp16 FFN input
        // Default prefill attention runs on the tensor cores across FP16, KV4, and KV8; --exact uses the deterministic path.
        let tc_attn = prefill_tc_attn(hatt, self.exact, switches::env("INK_NO_TC_ATTN"));
        // decode attention runs the tensor-core kernels by default under FP16 and KV8; KV4 stays on the simdgroup
        // kernels unless INK_TC_ATTN_DEC=1 (M5 defaultgate); =0, INK_NO_TC_ATTN and --exact keep it off.
        let tc_dec = fast_paths::tc_decode_attn_gate(
            hatt,
            self.exact,
            switches::env("INK_NO_TC_ATTN"),
            switches::env_setting("INK_TC_ATTN_DEC"),
            self.kv4,
        )
        .is_on();
        let (qgh, rth) = (hatt, hatt);
        // the query side (queries, attention, output projection, FFN) covers rows [ts, t); the key side always all rows.
        // Several spans (`mt`): the query side covers each span's tail rows, gathered into compact rows [0, n).
        assert!(ts == 0 || (ctl.is_none() && hatt));
        assert!(
            mt.is_none() || (ts == 0 && ctl.is_none() && hatt && !dec && !self.verify_record.get()),
            "a multi-span tail trim is a prefill step's last layer on the fp16 path"
        );
        let n = mt.map_or(t - ts, |p| p.n);
        // Compact scratch of a multi-span trim. This layer has no controller and takes the fp16 path, so nothing in it
        // touches the controller messages and gains (`msg`, `gain_o`) or the f32 mix outputs (`inp`; the mixes write
        // half only), and nothing after it reads them. Each holds the arena's row count of E words.
        let tail_x = b.msg[0]; // the query input (E / 2 words a row), then the attention output (NH * HD / 2)
        let tail_q = [b.msg[1], b.msg[2], b.msg[3], b.inp[0]]; // q, gate, rel, sink
        let tail_blocks = [b.gain_o[0], b.gain_o[1], b.gain_o[2], b.gain_o[3], b.inp[1]];
        let tail_out = b.inp[2];
        let nn_ = n as u32;
        let sh = |off: u32, dim: usize| off + (ts * dim) as u32;
        // ---- attention inputs
        let norms: [i32; 3] = if l.swa { [l.attn_norm; 3] } else { [l.q_inp_norm, l.k_inp_norm, l.v_inp_norm] };
        let mut st: Vec<u32> = blocks.iter().map(|&v| vo(v)).collect();
        st.push(vo(cur));
        let nq = if l.attn_res_query >= 0 { l.n_attn_q } else { 1 };
        let xin: [u32; 3];
        if let Some(lw) = ctl {
            let (b0, b1) = msg.unwrap();
            let mut ja = self.mix_job_off(&st, l.attn_res_query, nq, &b.inp[..nq as usize], &[], es);
            let mut jm = self.mix_job_off(&[vo(b0), vo(b1)], lw.msg_query as i32, 4, &b.msg, &[], es);
            if self.hgemm {
                // normalized copies straight into the controllers' fp16 inputs [u^ | m^]
                if l.swa {
                    ja.hcopy[0] = [b.cath[0] as i32, b.cath[1] as i32, b.cath[2] as i32];
                } else {
                    for j in 0..3 {
                        ja.hcopy[j][0] = b.cath[j] as i32;
                    }
                }
                for j in 0..4 {
                    jm.hcopy[j][0] = (b.cath[j] + (E / 2) as u32) as i32;
                }
            } else {
                if l.swa {
                    ja.ncopy[0] = [b.cat_u[0] as i32, b.cat_u[1] as i32, b.cat_u[2] as i32];
                } else {
                    for j in 0..3 {
                        ja.ncopy[j][0] = b.cat_u[j] as i32;
                    }
                }
                for j in 0..4 {
                    jm.ncopy[j][0] = b.cat_m[j] as i32;
                }
            }
            self.mix_t(e, C_MIXA, &[ja, jm], t);
            let jobs: Vec<(usize, u32, u32, u32, u32)> = (0..3)
                .map(|j| (j, if l.swa { b.inp[0] } else { b.inp[j] }, b.msg[j], b.cin[j], norms[j] as u32))
                .collect();
            let ho: Vec<(u32, bool)> = if self.hgemm { (0..3).map(|j| (b.xh[j], true)).collect() } else { vec![] };
            self.ctrl_b(e, lw, &jobs, t, &ho, dec);
            xin = b.cin;
        } else {
            let nn: Vec<i32> = if l.swa { vec![l.attn_norm] } else { norms.to_vec() };
            let mut ja = self.mix_job_off(&st, l.attn_res_query, nq, &b.inp[..nq as usize], &nn, es);
            if self.hgemm {
                for q in 0..nq as usize {
                    ja.hout[q] = b.xh[q] as i32;
                }
                ja.nof32 = 0xF;
            }
            self.mix_t(e, C_MIXA, &[ja], t);
            xin = if l.swa { [b.inp[0]; 3] } else { [b.inp[0], b.inp[1], b.inp[2]] };
        }
        // ---- projections (one batched GEMM over all segments)
        let mut segs = vec![
            Engine::gseg(&l.wq, xin[0], b.q),
            Engine::gseg(&l.wgate, xin[0], b.gate),
            Engine::gseg(&l.wrel, xin[0], b.rel),
            Engine::gseg(&l.wsink, xin[0], b.sink),
            Engine::gseg(&l.wk, xin[1], b.k),
            Engine::gseg(&l.wv, xin[2], b.v),
        ];
        if let (Some(kp), Some(vp)) = (&l.kconvp, &l.vconvp) {
            segs.push(Engine::gseg(kp, xin[1], b.kdyn));
            segs.push(Engine::gseg(vp, xin[2], b.vdyn));
        }
        if self.hgemm {
            // the fp16 inputs b.xh[..] were written by the mix / controller kernels: one shared input in an uncontrolled
            // sliding-window layer, separate q / k / v inputs otherwise
            let xi: [usize; 3] = if ctl.is_some() || !l.swa { [0, 1, 2] } else { [0, 0, 0] };
            let mut hq = vec![
                Engine::hseg(&l.wq, b.xh[xi[0]], b.q),
                Engine::hseg(&l.wgate, b.xh[xi[0]], b.gate),
                Engine::hseg(&l.wrel, b.xh[xi[0]], b.rel),
                Engine::hseg(&l.wsink, b.xh[xi[0]], b.sink),
            ];
            // q and the output gate are only read once more (K/V prep, attention epilogue): write them as half
            // on both prefill and decode spans so the tensor paths share one identical arithmetic.
            if hatt && qgh {
                hq[0].hout = 1;
                hq[1].hout = 1;
            }
            let mut hs = vec![Engine::hseg(&l.wk, b.xh[xi[1]], b.k), Engine::hseg(&l.wv, b.xh[xi[2]], b.v)];
            if let (Some(kp), Some(vp)) = (&l.kconvp, &l.vconvp) {
                hs.push(Engine::hseg(kp, b.xh[xi[1]], b.kdyn));
                hs.push(Engine::hseg(vp, b.xh[xi[2]], b.vdyn));
            }
            if let Some(p) = mt {
                // keys and values for every row; queries for the spans' tails: gather their inputs, project them in
                // compact rows, and scatter q / gate / rel / sink back to the batch rows K/V prep and attention read
                self.gemm_h_dec(e, C_QKV, &hs, t, false);
                self.tail_copy(e, p, row0, true, b.xh[xi[0]], E / 2, tail_x, E / 2);
                e.barrier();
                let batch_out: Vec<(u32, usize)> =
                    hq.iter().map(|sg| (sg.out_off, sg.nrows as usize / (1 + sg.hout as usize))).collect();
                for (sg, &dst) in hq.iter_mut().zip(&tail_q) {
                    sg.xh_off = tail_x;
                    sg.out_off = dst;
                }
                self.gemm_h_dec(e, C_QKV, &hq, n, false);
                for (&(out, words), &src) in batch_out.iter().zip(&tail_q) {
                    self.tail_copy(e, p, row0, false, out, words, src, words);
                }
                e.barrier();
            } else if ts == 0 {
                hq.extend_from_slice(&hs);
                self.gemm_h_dec(e, C_QKV, &hq, t, Self::want_decode_sized(dec, self.verify_record.get(), t));
            } else {
                // query-side projections for the tail rows only (the two GEMMs are independent)
                for sg in hq.iter_mut() {
                    sg.xh_off = sh(sg.xh_off, E / 2);
                    sg.out_off = sh(sg.out_off, sg.nrows as usize / (1 + sg.hout as usize));
                }
                self.gemm_h_dec(e, C_QKV, &hs, t, Self::want_decode_sized(dec, self.verify_record.get(), t));
                self.gemm_h_dec(e, C_QKV, &hq, n, Self::want_decode_sized(dec, self.verify_record.get(), n));
            }
        } else {
            self.gemm(e, C_QKV, &segs, t);
        }
        let adapter = self.batch_adapter(spans);
        assert!(mt.is_none() || adapter == crate::lora::NO_ADAPTER, "a multi-span tail trim runs without a runtime LoRA");
        if adapter != crate::lora::NO_ADAPTER {
            // runtime LoRA beside q (query rows [ts, t)), k and v (all rows), on the inputs and outputs the GEMMs used
            use crate::lora::Proj;
            let (qd, kvd) = ((NH * HD) as u32, (NKV * HD) as u32);
            let jobs = if self.hgemm {
                let xi: [usize; 3] = if ctl.is_some() || !l.swa { [0, 1, 2] } else { [0, 0, 0] };
                let qh = hatt && qgh;
                let x = |j: usize, rows0: usize| b.xh[xi[j]] + (rows0 * E / 2) as u32;
                [
                    LoraJob { proj: Proj::Q, x_off: x(0, ts), x_stride: es, x_half: true, y_off: if qh { sh(b.q, NH * HD / 2) } else { sh(b.q, NH * HD) }, y_stride: qd, y_half: qh, rows: n },
                    LoraJob { proj: Proj::K, x_off: x(1, 0), x_stride: es, x_half: true, y_off: b.k, y_stride: kvd, y_half: false, rows: t },
                    LoraJob { proj: Proj::V, x_off: x(2, 0), x_stride: es, x_half: true, y_off: b.v, y_stride: kvd, y_half: false, rows: t },
                ]
            } else {
                debug_assert!(ts == 0);
                [
                    LoraJob { proj: Proj::Q, x_off: xin[0], x_stride: es, x_half: false, y_off: b.q, y_stride: qd, y_half: false, rows: t },
                    LoraJob { proj: Proj::K, x_off: xin[1], x_stride: es, x_half: false, y_off: b.k, y_stride: kvd, y_half: false, rows: t },
                    LoraJob { proj: Proj::V, x_off: xin[2], x_stride: es, x_half: false, y_off: b.v, y_stride: kvd, y_half: false, rows: t },
                ]
            };
            self.lora_apply(e, C_QKV, adapter, ip, &jobs);
        }
        // ---- K/V conv + cache write, Q/R prep, attention: span by span, each with its lane's cache and convolution rows.
        // Sliding-window layers: a span attends through a linear scratch [window history | span keys] in the arena (reused by
        // the next span: every dispatch ends with a barrier), and the ring (exactly one window) only receives the last window
        // of keys. Full layers address their cache directly.
        let scap = (EXT + b.cap + 2 * KGUARD) as u32;
        let blocked = spans[0].lane.use_blocks.get();
        let pass_idx = self.slot_kind[slot].1 as u32;
        if let Some(dm) = dec_meta {
            // Layer 3 blocked multi-query shared-KV grouped decode on leading rows `0..n_dec`:
            //   1. `k_kvprep_dec` once per (kv_head g, span si)
            //   2. `k_attn_dec_solo` / `k_attn_grp_dec` once per (DecAttnGroup, kv_head g), staging shared KV tiles once for up to 8 lanes
            //   3. `k_attn_combine_dec` once per (head h, span si)
            // Rebind shared `CS` (buffer 4) at byte offset 0 (prefill spans rebind buffer(4) at non-zero slot offsets)
            // and `BT` (buffer 8) at byte offset 0 after `mix_t`'s inline buffer(8) constants.
            assert!(self.sep_comb, "a decode step combines the splits in a separate pass");
            self.bind_pool_slabs(e, l.swa);
            {
                let slab = self.blocked_slab.borrow();
                e.buf(slab.cs_buf.as_ref().expect("blocked slab missing cs_buf"), 0, 4);
                e.buf(slab.bt_buf.as_ref().expect("blocked slab missing bt_buf"), 0, 8);
            }
            let swa_flags = (l.swa as u32) | ((dry_state as u32) << 1) | ((hatt as u32) << 2);
            let ka = KvPrepDecArgs {
                desc_off: dm.desc_off,
                pass_idx,
                cs_slot,
                swa: swa_flags | if self.kv4 { (slot as u32) << 8 } else { 0 },
                q_off: b.q,
                k_off: b.k,
                v_off: b.v,
                r_off: b.rel,
                qp_off: b.qp,
                rp_off: b.rp,
                kv_cur_off: dm.kv_cur_off,
                kdyn_off: if l.swa { -1 } else { b.kdyn as i32 },
                vdyn_off: if l.swa { -1 } else { b.vdyn as i32 },
                kconv_w: l.k_conv,
                vconv_w: l.v_conv,
                qclip_w: l.q_clip,
                relclip_w: l.rel_clip,
                log_alpha: self.log_alpha,
                log_floor: self.log_floor,
                sink_off: if self.kv4 { b.sink } else { 0 },
            };
            self.go(e, C_KVPREP, "k_kvprep_dec", &ka, (NKV, n_dec, 1), 128);
            if !l.swa && dm.n_sparse_tasks > 0 {
                let (slots_per_slab, sketch_buf) = {
                    let pools = self.block_pool.borrow();
                    (
                        pools.full.slots_per_slab() as u32,
                        pools
                            .full
                            .gpu_sketch_buffer()
                            .expect("Layer 3 Full pool missing GPU sketch buffer")
                            .clone(),
                    )
                };
                let sbuf = self.sparse_buf.borrow().as_ref().expect("sparse_buf missing").clone();
                e.buf(&sketch_buf, 0, 13);
                e.buf(&sbuf, 0, 14);
                if !dry_state {
                    let ua = UpdateSketchDecArgs {
                        desc_off: dm.desc_off,
                        pass_idx,
                        slots_per_slab,
                        nspans: n_dec as u32,
                    };
                    self.go(e, C_KVPREP, "k_update_full_sketch_dec", &ua, (NKV, n_dec, 1), 128);
                }
                let sa = ScoreFullSketchArgs {
                    pass_idx,
                    slots_per_slab,
                    n_tasks: dm.n_sparse_tasks as u32,
                    is_paged: 1,
                    tasks_u32_off: dm.sparse_tasks_u32_off,
                    sel_u32_base: dm.sparse_sel_u32_base,
                    pass_sel_stride: dm.sparse_pass_sel_stride,
                    pad0: 0,
                };
                self.go(
                    e,
                    C_KVPREP,
                    self.sparse_scorer_kernel(dm.sparse_max_total_blks),
                    &sa,
                    (NKV, dm.n_sparse_tasks, 1),
                    256,
                );
            }
            let (solo_off, n_solo, shared_off, n_shared, kps) = if l.swa {
                (dm.swa_solo_off, dm.n_swa_solo, dm.swa_shared_off, dm.n_swa_shared, dm.swa_kps)
            } else {
                (dm.full_solo_off, dm.n_full_solo, dm.full_shared_off, dm.n_full_shared, dm.full_kps)
            };
            if n_solo > 0 {
                let ga_solo = AttnGrpDecArgs {
                    desc_off: dm.desc_off,
                    grp_off: solo_off,
                    qp_off: b.qp,
                    rp_off: b.rp,
                    kv_cur_off: dm.kv_cur_off,
                    sink_off: b.sink,
                    relbias_w: l.rel_bias,
                    pass_idx,
                    kps,
                    swa: swa_flags,
                    pad0: 0,
                    pad1: 0,
                };
                if tc_dec {
                    self.go_nb(e, C_ATTN, "k_attn_tc_dec_solo", &ga_solo, (n_solo, NKV, 1), tc_dec_solo_threads(self.kv8));
                } else {
                    self.go_nb(e, C_ATTN, "k_attn_dec_solo", &ga_solo, (n_solo, NKV, 1), 128);
                }
            }
            if n_shared > 0 {
                let ga_shared = AttnGrpDecArgs {
                    desc_off: dm.desc_off,
                    grp_off: shared_off,
                    qp_off: b.qp,
                    rp_off: b.rp,
                    kv_cur_off: dm.kv_cur_off,
                    sink_off: b.sink,
                    relbias_w: l.rel_bias,
                    pass_idx,
                    kps,
                    swa: swa_flags,
                    pad0: 0,
                    pad1: 0,
                };
                if tc_dec {
                    self.go_nb(e, C_ATTN, "k_attn_tc_grp_dec", &ga_shared, (n_shared, NKV, 1), 96);
                } else {
                    self.go_nb(e, C_ATTN, "k_attn_grp_dec", &ga_shared, (n_shared, NKV, 1), 512);
                }
            }
            if !l.swa && dm.n_sparse_tasks > 0 {
                let aa_sp = AttnSparseDecArgs {
                    pass_idx,
                    n_tasks: dm.n_sparse_tasks as u32,
                    is_paged: 1,
                    relbias_w: l.rel_bias,
                    tasks_u32_off: dm.sparse_tasks_u32_off,
                    sel_u32_base: dm.sparse_sel_u32_base,
                    pass_sel_stride: dm.sparse_pass_sel_stride,
                    pad0: dry_state as u32,
                };
                self.go_nb(
                    e,
                    C_ATTN,
                    if tc_dec { "k_attn_tc_sparse_dec" } else { "k_attn_sparse_dec" },
                    &aa_sp,
                    (dm.sparse_max_nsplit, NKV, dm.n_sparse_tasks),
                    if tc_dec { 96 } else { 128 },
                );
            }
            e.barrier();
            let direct_half = decode_combine_direct_half(self.hgemm, self.skip.get());
            let ca = CombineDecArgs {
                desc_off: dm.desc_off,
                gate_off: b.gate,
                out_off: if direct_half { b.agh } else if self.hgemm { b.qp } else { b.attn_g },
                swa: l.swa as u32,
                hout: (direct_half as u32) | ((hatt as u32) << 1),
                pad: if self.kv4 { [slot as u32, 0, 0] } else { [0; 3] },
            };
            self.go(e, C_COMB, "k_attn_combine_dec", &ca, (NH, n_dec, 1), 128);
            e.buf(&self.act.borrow(), 0, 3);
            if !direct_half && self.hgemm {
                // f32 attention outputs -> the half rows `0..n_dec` the output projection reads
                self.tohalf(e, C_WO, b.qp, NH * HD, b.agh, NH * HD, NH * HD, n_dec, None);
                e.barrier();
            }
        } else if n_dec > 0 {
            // Layer 2 decode sub-pass on `0..n_dec`: each lane's token through cache-fixed split-K attention with the
            // exact same half q/gate/KV precision as prefill spans (`pad & 8` when `hatt`).
            let direct_half = decode_combine_direct_half(self.hgemm, self.skip.get());
            let qstride = if hatt { NH * HD / 2 } else { NH * HD };
            let half_flag = (hatt as u32) << 3;
            let slot_bits = if self.kv4 { (slot as u32) << 8 } else { 0 };
            let align64 = |x: usize| x.div_ceil(64) * 64;
            let l2_kv_cur_base = self.dstart.get()
                + n_dec as u32 * self.ar.total
                + align64(n_dec * (std::mem::size_of::<DecodeSpanDesc>() / 4)) as u32;
            let mut l2_sparse_task_idx = 0usize;
            let mut combs: Vec<CombineArgs> = Vec::with_capacity(n_dec);
            for (si, sp) in spans[..n_dec].iter().enumerate() {
                let run = self.on(sp.lane);
                let (pos, r0) = (sp.p0, row0[si]);
                let tau = if l.swa {
                    1.0
                } else {
                    1.0 + self.log_alpha * (((pos + 1) as f32 / self.log_floor).max(1.0)).ln()
                };
                let ar = self.ar;
                self.bind_lane(e, sp.lane);
                run.bind_kv(e, l.swa);
                let (kb, vb, kcap) = run.kv_slot(slot);
                let base = AttnArgs {
                    pos: pos as u32,
                    cap: kcap,
                    k_base: kb,
                    v_base: vb,
                    cs_off: cs_slot,
                    q_off: b.q + (r0 * qstride) as u32,
                    k_off: b.k + (r0 * NKV * HD) as u32,
                    v_off: b.v + (r0 * NKV * HD) as u32,
                    r_off: b.rel + (r0 * NH * NREL) as u32,
                    sink_off: b.sink + (r0 * NH) as u32,
                    kdyn_off: if l.swa { -1 } else { (b.kdyn + (r0 * 32) as u32) as i32 },
                    vdyn_off: if l.swa { -1 } else { (b.vdyn + (r0 * 32) as u32) as i32 },
                    part_off: self.dstart.get() + si as u32 * ar.total + ar.part,
                    kconv_w: l.k_conv,
                    vconv_w: l.v_conv,
                    qclip_w: l.q_clip,
                    relclip_w: l.rel_clip,
                    relbias_w: l.rel_bias,
                    tau,
                    ctr: 0,
                    gate_off: b.gate + (r0 * qstride) as u32,
                    out_off: b.qp + (r0 * NH * HD) as u32,
                    gstr: if self.kv4 { kcap } else { kcap * HD as u32 },
                    istr: if self.kv4 { 1 } else { HD as u32 },
                    log_alpha: self.log_alpha,
                    log_floor: self.log_floor,
                    ..Default::default()
                };
                let nsplit = if !l.swa {
                    let sp_plan = self.sparse_plan_at(pos);
                    if !sp_plan.passthrough {
                        let u_task = l2_sparse_task_idx;
                        l2_sparse_task_idx += 1;
                        let (_, pass_sel_stride, sel_base) = self.last_sparse_meta.get();
                        let sk_buf = sp.lane.full_sketch.borrow().as_ref().expect("Layer 2 full_sketch missing").clone();
                        let sbuf = self.sparse_buf.borrow().as_ref().expect("sparse_buf missing").clone();
                        e.buf(&sk_buf, 0, 13);
                        e.buf(&sbuf, 0, 14);
                        e.buf(&self.ctr, 0, 8);
                        e.buf(&self.ctr, 0, 10);
                        e.buf(&self.ctr, 0, 11);
                        e.buf(&self.ctr, 0, 12);
                        let ka_l2 = KvPrepL2DecArgs {
                            pos: pos as u32,
                            cap: kcap,
                            k_base: kb,
                            v_base: vb,
                            cs_off: cs_slot,
                            q_off: base.q_off,
                            k_off: base.k_off,
                            v_off: base.v_off,
                            r_off: base.r_off,
                            qp_off: b.qp + (r0 * qstride) as u32,
                            rp_off: b.rp + (r0 * (NH * NREL)) as u32,
                            kv_cur_off: l2_kv_cur_base + (si * (2 * NKV * HD)) as u32,
                            kdyn_off: base.kdyn_off,
                            vdyn_off: base.vdyn_off,
                            kconv_w: l.k_conv,
                            vconv_w: l.v_conv,
                            qclip_w: l.q_clip,
                            relclip_w: l.rel_clip,
                            pass_idx,
                            flags: (hatt as u32)
                                | ((dry_state as u32) << 1)
                                | (((!dry_state) as u32) << 2)
                                | slot_bits,
                            tau,
                            log_alpha: self.log_alpha,
                            log_floor: self.log_floor,
                            sink_off: if self.kv4 { base.sink_off } else { 0 },
                        };
                        self.go(e, C_KVPREP, "k_kvprep_l2_dec", &ka_l2, (NKV, 1, 1), 128);
                        let task_u32_off = (u_task * (std::mem::size_of::<SparseDecTask>() / 4)) as u32;
                        let sa_l2 = ScoreFullSketchArgs {
                            pass_idx,
                            slots_per_slab: 1,
                            n_tasks: 1,
                            is_paged: 0,
                            tasks_u32_off: task_u32_off,
                            sel_u32_base: sel_base as u32,
                            pass_sel_stride: pass_sel_stride as u32,
                            pad0: 0,
                        };
                        self.go(
                            e,
                            C_KVPREP,
                            self.sparse_scorer_kernel(sp_plan.total_blocks),
                            &sa_l2,
                            (NKV, 1, 1),
                            256,
                        );
                        let aa_l2 = AttnSparseDecArgs {
                            pass_idx,
                            n_tasks: 1,
                            is_paged: 0,
                            relbias_w: l.rel_bias,
                            tasks_u32_off: task_u32_off,
                            sel_u32_base: sel_base as u32,
                            pass_sel_stride: pass_sel_stride as u32,
                            pad0: dry_state as u32,
                        };
                        self.go_nb(
                            e,
                            C_ATTN,
                            if tc_dec { "k_attn_tc_sparse_dec" } else { "k_attn_sparse_dec" },
                            &aa_l2,
                            (sp_plan.nsplit, NKV, 1),
                            if tc_dec { 96 } else { 128 },
                        );
                        sp_plan.nsplit
                    } else {
                        let dec_k = if tc_dec { "k_attn_tc_dec" } else { "k_attn" };
                        let fp = full_attn_decode_plan(pos, self.max_ctx, self.full_attn_budget());
                        if fp.recent_start > 0 {
                            let (recent_kps, recent_splits, rel_flag) = full_attn_layer2_recent_splits(pos, self.max_ctx, fp);
                            let total_splits = 1 + recent_splits;
                            let a_sink = AttnArgs {
                                nkeys: FULL_ATTN_SINK as u32,
                                first_pos: 0,
                                ring: 0,
                                kps: FULL_ATTN_SINK as u32,
                                nsplit: total_splits as u32,
                                sp0: 0,
                                noown: 1,
                                pad: 1 | 4 | ((dry_state as u32) << 1) | half_flag | slot_bits,
                                ..base
                            };
                            self.go_nb(e, C_ATTN, dec_k, &a_sink, (1, NKV, 1), 128);
                            let a_rec = AttnArgs {
                                nkeys: (pos + 1 - fp.recent_start) as u32,
                                first_pos: fp.recent_start as u32,
                                ring: 0,
                                kps: recent_kps as u32,
                                nsplit: total_splits as u32,
                                sp0: 1,
                                noown: 0,
                                pad: 1 | rel_flag | ((dry_state as u32) << 1) | half_flag | slot_bits,
                                ..base
                            };
                            self.go_nb(e, C_ATTN, dec_k, &a_rec, (recent_splits, NKV, 1), 128);
                            total_splits
                        } else {
                            let (first_pos, kps, _sp_lo, nsplit) = decode_split_grid(false, pos, self.max_ctx);
                            let nkeys = pos + 1 - first_pos;
                            let aa = AttnArgs {
                                nkeys: nkeys as u32,
                                first_pos: first_pos as u32,
                                ring: 0,
                                kps: kps as u32,
                                nsplit: nsplit as u32,
                                pad: (self.sep_comb as u32) | ((dry_state as u32) << 1) | half_flag | slot_bits,
                                ..base
                            };
                            self.go_nb(e, C_ATTN, dec_k, &aa, (nsplit, NKV, 1), 128);
                            nsplit
                        }
                    }
                } else {
                    let dec_k = if tc_dec { "k_attn_tc_dec" } else { "k_attn" };
                    let (first_pos, kps, _sp_lo, nsplit) = decode_split_grid(true, pos, self.max_ctx);
                    let nkeys = pos + 1 - first_pos;
                    let aa = AttnArgs {
                        nkeys: nkeys as u32,
                        first_pos: first_pos as u32,
                        ring: 1,
                        kps: kps as u32,
                        nsplit: nsplit as u32,
                        pad: (self.sep_comb as u32) | ((dry_state as u32) << 1) | half_flag | slot_bits,
                        ..base
                    };
                    self.go_nb(e, C_ATTN, dec_k, &aa, (nsplit, NKV, 1), 128);
                    nsplit
                };
                assert!(self.sep_comb, "a decode step combines the splits in a separate pass");
                let comb_out = if direct_half {
                    b.agh + (r0 * (NH * HD / 2)) as u32
                } else if self.hgemm {
                    base.out_off
                } else {
                    b.attn_g + (r0 * (NH * HD)) as u32
                };
                combs.push(CombineArgs {
                    part_off: base.part_off,
                    nsplit: nsplit as u32,
                    gate_off: base.gate_off,
                    out_off: comb_out,
                    hout: (direct_half as u32) | ((hatt as u32) << 1),
                    pad: if self.kv4 { [slot as u32, 0, 0] } else { [0; 3] },
                });
            }
            e.barrier();
            for ca in &combs {
                self.go_nb(e, C_COMB, "k_attn_combine", ca, (NH, 1, 1), 128);
            }
            e.barrier();
            e.buf(&self.act.borrow(), 0, 3);
            if !direct_half && self.hgemm {
                // f32 attention outputs -> the half rows `0..n_dec` the output projection reads
                self.tohalf(e, C_WO, b.qp, NH * HD, b.agh, NH * HD, NH * HD, n_dec, None);
                e.barrier();
            }
        }
        if n_dec < spans.len() && blocked {
            self.bind_pool_slabs(e, l.swa);
        }
        for (si, sp) in spans.iter().enumerate().skip(n_dec) {
            let run = self.on(sp.lane);
            let (p0, t, r0) = (sp.p0, sp.t, row0[si]);
            // this span's first query row: K/V prep covers all its rows, attention only [ts, t)
            let ts = mt.map_or(ts, |p| p.spans[si].ts);
            let tt = t as u32;
            // A verify span's rows past the sparse activation attend on the sparse decode kernels (`dense_end..t`).
            let dense_end = if l.swa {
                t
            } else {
                self.verify_sparse.borrow().as_ref().map_or(t, |vs| vs.spans[si].dense_rows.max(ts))
            };
            // a row-major region shifted to this span's first row
            let rs = |off: u32, dim: usize| off + (r0 * dim) as u32;
            sp.lane.with_cs_buf(|buf, off, _| e.buf(buf, off, 4));
            let (qd, gd) = (if hatt && qgh { NH * HD / 2 } else { NH * HD }, if qgh { NH * HD / 2 } else { NH * HD });
            let qpd = if hatt { NH * HD / 2 } else { NH * HD };
            let kps = decode_split_kps(l.swa, self.max_ctx);
            let (nsplit, batch_rows) = fixed_attn_batch(l.swa, p0 + t, b.part_slots as usize);
            let attn_out = if hatt { b.agh } else { b.attn_g };
            let full_budget_arg = if l.swa { 0u32 } else { self.full_attn_budget().unwrap_or(0) as u32 };
            let (tg_rows, nsplit_grid) = prefill_attn_grid(tc_attn, l.swa, p0 + t, full_budget_arg, nsplit);
            if blocked {
                Self::bind_lane_bt(e, sp.lane, l.swa);
                let ka = KvPrepArgs {
                    t: tt,
                    p0: p0 as u32,
                    ring: 0,
                    cap: 0,
                    k_base: pass_idx,
                    v_base: 0,
                    cs_off: cs_slot,
                    q_off: rs(b.q, qd),
                    k_off: rs(b.k, NKV * HD),
                    v_off: rs(b.v, NKV * HD),
                    r_off: rs(b.rel, NH * NREL),
                    kdyn_off: if l.swa { -1 } else { rs(b.kdyn, 32) as i32 },
                    vdyn_off: if l.swa { -1 } else { rs(b.vdyn, 32) as i32 },
                    qp_off: rs(b.qp, qpd),
                    rp_off: rs(b.rp, NH * NREL),
                    qhalf: hatt as u32 | ((hatt && qgh) as u32) << 1,
                    kconv_w: l.k_conv,
                    vconv_w: l.v_conv,
                    qclip_w: l.q_clip,
                    relclip_w: l.rel_clip,
                    log_alpha: self.log_alpha,
                    log_floor: self.log_floor,
                    is_full: (!l.swa) as u32,
                    kpos0: 0,
                    sink_off: if self.kv4 { rs(b.sink, NH) } else { 0 },
                    slot_idx: if self.kv4 { slot as u32 } else { 0 },
                    pad0: 0,
                    pad1: 0,
                };
                self.go(e, C_KVPREP, "k_kvprep_b_blk", &ka, (t, NKV, 1), 128);
                if !l.swa && self.sparse_topk().is_some() {
                    let lo_blk = p0 / crate::blocks::BLOCK;
                    let hi_blk = (p0 + t - 1) / crate::blocks::BLOCK;
                    let n_blks = hi_blk - lo_blk + 1;
                    let (slots_per_slab, sketch_buf) = {
                        let pools = self.block_pool.borrow();
                        (
                            pools.full.slots_per_slab() as u32,
                            pools
                                .full
                                .gpu_sketch_buffer()
                                .expect("Layer 3 Full pool missing GPU sketch buffer")
                                .clone(),
                        )
                    };
                    e.buf(&sketch_buf, 0, 13);
                    let ba = BuildSketchBlkArgs {
                        pass_idx,
                        slots_per_slab,
                        lo_blk: lo_blk as u32,
                        n_blks: n_blks as u32,
                        end_pos: (p0 + t) as u32,
                        pad: [0; 3],
                    };
                    self.go(e, C_KVPREP, "k_build_full_sketch_blk", &ba, (n_blks, NKV, 1), 128);
                }
                if let (false, Some((qc, ncap))) = (l.swa, self.qcap.borrow().as_ref()) {
                    assert!(
                        spans.len() == 1 && hatt && ts == 0 && p0 + t <= *ncap,
                        "query capture needs one span, the fp16 attention path, no tail trimming and room"
                    );
                    let (fi, per) = (self.slot_kind[slot].1, ncap * (NH * HD / 2 + NH));
                    e.buf(qc, 0, 3);
                    let a = DevCopyArgs {
                        src: b.qp,
                        dst: (fi * per + p0 * (NH * HD / 2)) as u32,
                        n: (t * NH * HD / 2) as u32,
                        pad: 0,
                    };
                    self.go(e, C_KVPREP, "k_devcopy", &a, ((t * NH * HD / 2).div_ceil(1024), 1, 1), 1024);
                    let a = DevCopyArgs {
                        src: b.sink,
                        dst: (fi * per + ncap * (NH * HD / 2) + p0 * NH) as u32,
                        n: (t * NH) as u32,
                        pad: 0,
                    };
                    self.go(e, C_KVPREP, "k_devcopy", &a, ((t * NH).div_ceil(1024), 1, 1), 1024);
                    self.bind_pool_slabs(e, l.swa);
                }
                let su = StateArgs {
                    x_off: rs(b.k, NKV * HD),
                    ldx: (NKV * HD) as u32,
                    cs_off: cs_slot,
                    nch: (NKV * HD) as u32,
                    t: tt,
                    pad: [0; 3],
                };
                self.keep_state(e, si, &su, C_KVPREP, (NKV * HD / 256, 1, 1));
                self.go(e, C_KVPREP, "k_state_upd", &su, (NKV * HD / 256, 1, 1), 256);
                let su = StateArgs {
                    x_off: rs(b.v, NKV * HD),
                    ldx: (NKV * HD) as u32,
                    cs_off: cs_slot + (NKV * HD * 3) as u32,
                    nch: (NKV * HD) as u32,
                    t: tt,
                    pad: [0; 3],
                };
                self.keep_state(e, si, &su, C_KVPREP, (NKV * HD / 256, 1, 1));
                self.go(e, C_KVPREP, "k_state_upd", &su, (NKV * HD / 256, 1, 1), 256);
                // Sparse prefill (`INK_SPARSE_PREFILL=1`, off by default, past 65,536 tokens): per 64-row query block,
                // the key blocks this full pass attends to; `None` (always when off) runs the dense path unchanged.
                let sparse_sel = if l.swa {
                    None
                } else {
                    let rows = sparse_prefill::SparsePrefillRows {
                        q_pos0: p0 + ts,
                        q_rows: t - ts,
                        qp_off: rs(b.qp, qpd) + (ts * qpd) as u32,
                        sink_off: rs(b.sink, NH) + (ts * NH) as u32,
                        half_io: hatt,
                    };
                    let available = fast_paths::sparse_prefill_gate(
                        self.sparse_prefill().is_some(),
                        tc_attn,
                        self.sparse_topk().is_some(),
                        full_budget_arg != 0,
                    )
                    .is_on();
                    self.encode_sparse_prefill_select(e, pass_idx, &rows, available)
                };
                for start in (ts..dense_end).step_by(batch_rows) {
                    let bn = (dense_end - start).min(batch_rows);
                    let off = |base: u32, stride: usize| base + ((r0 + start) * stride) as u32;
                    let args = PreparedAttnArgs {
                        pos0: (p0 + start) as u32,
                        window: if l.swa { EXT as u32 } else { 0 },
                        cap: 0,
                        idx0: 0,
                        k_base: pass_idx,
                        v_base: 0,
                        q_off: off(b.qp, qpd),
                        r_off: off(b.rp, NH * NREL),
                        sink_off: off(b.sink, NH),
                        gate_off: off(b.gate, gd),
                        out_off: off(attn_out, qpd),
                        relbias_w: l.rel_bias,
                        part_off: b.part,
                        kps: kps as u32,
                        nsplit: nsplit as u32,
                        half_io: hatt as u32,
                        ring: 0,
                        full_budget: full_budget_arg,
                        kv4_slot: if self.kv4 { slot as u32 } else { 0 },
                        tg_rows: tg_rows as u32,
                        nrows: bn as u32,
                        // [sel_words, sel_qb0, 0]: the sparse prefill masks bound at buffer 14 (0: dense)
                        pad: sparse_sel.map_or([0; 3], |(w, qb0)| [w, qb0, 0]),
                    };
                    if tc_attn {
                        self.go(e, C_ATTN, "k_attn_tc_fixed_blk", &args, tc_attn_dispatch_grid(self.kv4, nsplit_grid, bn, tg_rows), 96);
                    } else {
                        self.go(e, C_ATTN, "k_attn_fixed_b_blk", &args, (nsplit, NKV, bn.div_ceil(tg_rows)), 128);
                    }
                    self.go(e, C_COMB, "k_attn_fixed_combine", &args, (NH, bn, 1), 128);
                }
                if dense_end < t {
                    self.encode_verify_sparse_rows(e, si, sp, r0, pass_idx, l.rel_bias, slot, tc_dec, true);
                }
                continue;
            }
            let (kb, vb, kcap) = run.kv_slot(slot);
            let (pk, pv, cap, kpos0) = if l.swa {
                let (sk_base, sv_base) = if self.kv4 {
                    (((b.sk as usize * 4) / crate::blocks::KV4_ROW_BYTES as usize) as u32, ((b.sv as usize * 4) / crate::blocks::KV4_ROW_BYTES as usize) as u32)
                } else {
                    (b.sk * (4 / self.kvb) as u32, b.sv * (4 / self.kvb) as u32)
                };
                (sk_base, sv_base, scap, p0 as i32 - (EXT + KGUARD) as i32)
            } else {
                (kb, vb, kcap, 0)
            };
            let kcopy = |n: usize, pos0: usize, to_ring: u32| {
                let a = KvCopyArgs {
                    n: n as u32,
                    pos0: pos0 as u32,
                    ring_k: kb,
                    ring_v: vb,
                    cap: kcap,
                    sk_off: b.sk,
                    sv_off: b.sv,
                    scap,
                    kpos0,
                    to_ring,
                    pad: [0; 2],
                };
                e.buf(&sp.lane.kv_swa.borrow(), 0, 3);
                self.go(e, C_KVPREP, "k_kvcopy", &a, (n, NKV, 1), 32);
                e.buf(&self.act.borrow(), 0, 3);
            };
            if l.swa {
                if spans.len() > 1 && p0 > EXT {
                    let hist_lo = p0 - EXT;
                    let aligned_lo = (hist_lo / ATT_AK) * ATT_AK;
                    if aligned_lo < hist_lo {
                        kcopy(hist_lo - aligned_lo, aligned_lo, 2);
                    }
                }
                if p0 > 0 {
                    kcopy(p0.min(EXT), p0 - p0.min(EXT), 0);
                }
                e.buf(&self.act.borrow(), 0, 3);
            } else {
                e.buf(&sp.lane.kv_full.borrow(), 0, 3);
            }
            let ka = KvPrepArgs {
                t: tt,
                p0: p0 as u32,
                ring: 0,
                cap,
                k_base: pk,
                v_base: pv,
                cs_off: cs_slot,
                q_off: rs(b.q, qd),
                k_off: rs(b.k, NKV * HD),
                v_off: rs(b.v, NKV * HD),
                r_off: rs(b.rel, NH * NREL),
                kdyn_off: if l.swa { -1 } else { rs(b.kdyn, 32) as i32 },
                vdyn_off: if l.swa { -1 } else { rs(b.vdyn, 32) as i32 },
                qp_off: rs(b.qp, qpd),
                rp_off: rs(b.rp, NH * NREL),
                qhalf: hatt as u32 | ((hatt && qgh) as u32) << 1,
                kconv_w: l.k_conv,
                vconv_w: l.v_conv,
                qclip_w: l.q_clip,
                relclip_w: l.rel_clip,
                log_alpha: self.log_alpha,
                log_floor: self.log_floor,
                is_full: (!l.swa) as u32,
                kpos0,
                sink_off: if self.kv4 { rs(b.sink, NH) } else { 0 },
                slot_idx: if self.kv4 { slot as u32 } else { 0 },
                pad0: 0,
                pad1: 0,
            };
            self.go(e, C_KVPREP, "k_kvprep_b", &ka, (t, NKV, 1), 128);
            if !l.swa && self.sparse_topk().is_some() {
                let lo_blk = p0 / crate::blocks::BLOCK;
                let hi_blk = (p0 + t - 1) / crate::blocks::BLOCK;
                let n_blks = hi_blk - lo_blk + 1;
                let sk_buf = self.ensure_l2_sketch_buf(sp.lane, hi_blk + 1);
                e.buf(&sk_buf, 0, 13);
                let ba = BuildSketchL2Args {
                    pass_idx,
                    cap: kcap,
                    lo_blk: lo_blk as u32,
                    n_blks: n_blks as u32,
                    end_pos: (p0 + t) as u32,
                    single_sb_pos: 0,
                    use_single_sb: 0,
                    pad0: 0,
                };
                self.go(e, C_KVPREP, "k_build_full_sketch_l2", &ba, (n_blks, NKV, 1), 128);
            }
            if let (false, Some((qc, ncap))) = (l.swa, self.qcap.borrow().as_ref()) {
                assert!(
                    spans.len() == 1 && hatt && ts == 0 && p0 + t <= *ncap,
                    "query capture needs one span, the fp16 attention path, no tail trimming and room"
                );
                let (fi, per) = (self.slot_kind[slot].1, ncap * (NH * HD / 2 + NH));
                e.buf(qc, 0, 3);
                let a = DevCopyArgs {
                    src: b.qp,
                    dst: (fi * per + p0 * (NH * HD / 2)) as u32,
                    n: (t * NH * HD / 2) as u32,
                    pad: 0,
                };
                self.go(e, C_KVPREP, "k_devcopy", &a, ((t * NH * HD / 2).div_ceil(1024), 1, 1), 1024);
                let a = DevCopyArgs {
                    src: b.sink,
                    dst: (fi * per + ncap * (NH * HD / 2) + p0 * NH) as u32,
                    n: (t * NH) as u32,
                    pad: 0,
                };
                self.go(e, C_KVPREP, "k_devcopy", &a, ((t * NH).div_ceil(1024), 1, 1), 1024);
                e.buf(&sp.lane.kv_full.borrow(), 0, 3);
            }
            if l.swa {
                kcopy(t.min(EXT), p0 + t - t.min(EXT), 1);
            }
            // Keep the masked tail of the last ATT_AK scratch tile zeroed between private spans
            // (verified by `specs/ScratchTail.tla` and `private_prefill_clears_the_last_window_tile_between_lanes`).
            if l.swa && spans.len() > 1 {
                let (end, tail) = (p0 + t, (p0 + t).next_multiple_of(ATT_AK) - (p0 + t));
                if tail > 0 {
                    kcopy(tail, end, 2);
                }
            }
            let su = StateArgs {
                x_off: rs(b.k, NKV * HD),
                ldx: (NKV * HD) as u32,
                cs_off: cs_slot,
                nch: (NKV * HD) as u32,
                t: tt,
                pad: [0; 3],
            };
            self.keep_state(e, si, &su, C_KVPREP, (NKV * HD / 256, 1, 1));
            self.go(e, C_KVPREP, "k_state_upd", &su, (NKV * HD / 256, 1, 1), 256);
            let su = StateArgs {
                x_off: rs(b.v, NKV * HD),
                ldx: (NKV * HD) as u32,
                cs_off: cs_slot + (NKV * HD * 3) as u32,
                nch: (NKV * HD) as u32,
                t: tt,
                pad: [0; 3],
            };
            self.keep_state(e, si, &su, C_KVPREP, (NKV * HD / 256, 1, 1));
            self.go(e, C_KVPREP, "k_state_upd", &su, (NKV * HD / 256, 1, 1), 256);
            // ---- cache-fixed-split attention (bit-identical across prefill and decode)
            for start in (ts..dense_end).step_by(batch_rows) {
                let bn = (dense_end - start).min(batch_rows);
                let off = |base: u32, stride: usize| base + ((r0 + start) * stride) as u32;
                let args = PreparedAttnArgs {
                    pos0: (p0 + start) as u32,
                    window: if l.swa { EXT as u32 } else { 0 },
                    cap,
                    idx0: kpos0,
                    k_base: pk,
                    v_base: pv,
                    q_off: off(b.qp, qpd),
                    r_off: off(b.rp, NH * NREL),
                    sink_off: off(b.sink, NH),
                    gate_off: off(b.gate, gd),
                    out_off: off(attn_out, qpd),
                    relbias_w: l.rel_bias,
                    part_off: b.part,
                    kps: kps as u32,
                    nsplit: nsplit as u32,
                    half_io: hatt as u32,
                    ring: 0,
                    full_budget: full_budget_arg,
                    kv4_slot: if self.kv4 { slot as u32 } else { 0 },
                    tg_rows: if tc_attn { tg_rows as u32 } else { 1 },
                    nrows: bn as u32,
                    pad: [0; 3],
                };
                if tc_attn {
                    self.go(e, C_ATTN, "k_attn_tc_fixed_b", &args, tc_attn_dispatch_grid(self.kv4, nsplit_grid, bn, tg_rows), 96);
                } else {
                    self.go(e, C_ATTN, "k_attn_fixed_b", &args, (nsplit, NKV, bn), 128);
                }
                self.go(e, C_COMB, "k_attn_fixed_combine", &args, (NH, bn, 1), 128);
            }
            if dense_end < t {
                self.encode_verify_sparse_rows(e, si, sp, r0, pass_idx, l.rel_bias, slot, tc_dec, false);
            }
        }
        // ---- output projection + post-conv (+ residual)
        if self.hgemm {
            if !hatt {
                self.tohalf(e, C_WO, b.attn_g, NH * HD, b.agh, NH * HD, NH * HD, t, None);
                e.barrier();
            }
            if let Some(p) = mt {
                // the spans' attention rows into compact rows; the output projection writes compact rows of wo_y
                self.tail_copy(e, p, row0, true, b.agh, NH * HD / 2, tail_x, NH * HD / 2);
                e.barrier();
                self.gemm_h_dec(e, C_WO, &[Engine::hseg(&l.wo, tail_x, b.wo_y)], n, false);
            } else {
                self.gemm_h_dec(e, C_WO, &[Engine::hseg(&l.wo, sh(b.agh, NH * HD / 2), sh(b.wo_y, E))], n, Self::want_decode_sized(dec, self.verify_record.get(), n));
            }
        } else {
            self.gemm(e, C_WO, &[Engine::gseg(&l.wo, b.attn_g, b.wo_y)], t);
        }
        if adapter != crate::lora::NO_ADAPTER {
            use crate::lora::Proj;
            let qd = (NH * HD) as u32;
            let job = if self.hgemm {
                LoraJob { proj: Proj::O, x_off: sh(b.agh, NH * HD / 2), x_stride: qd, x_half: true, y_off: sh(b.wo_y, E), y_stride: es, y_half: false, rows: n }
            } else {
                LoraJob { proj: Proj::O, x_off: b.attn_g, x_stride: qd, x_half: false, y_off: b.wo_y, y_stride: es, y_half: false, rows: t }
            };
            self.lora_apply(e, C_WO, adapter, ip, &[job]);
        }
        let block_start = ip.is_multiple_of(BLOCK);
        let mut live: Vec<usize> = blocks.clone();
        live.push(cur);
        live.extend_from_slice(pinned);
        let mid = va.alloc(&live);
        // (tail mode: the first 3 tail rows see the conv state instead of their real predecessors; they are never used)
        // post-conv and its state: fused single 2D dispatch for Layer 3 decode, span by span otherwise.
        if let Some(dm) = dec_meta {
            debug_assert!(ts == 0 && !self.verify_record.get());
            e.buf(self.blocked_slab.borrow().cs_buf.as_ref().expect("blocked slab missing cs_buf"), 0, 4);
            let pc = PostConvDecArgs {
                desc_off: dm.desc_off,
                y_off: b.wo_y,
                res_off: vo(cur),
                out_off: vo(mid),
                cs_slot_off: cs_slot + (2 * NKV * HD * 3) as u32,
                convw_off: l.attn_post_conv,
                has_res: (!block_start) as u32,
                no_state_write: dry_state as u32,
            };
            self.go(e, C_WOPOST, "k_postconv_state_dec", &pc, (E / 256, n_dec, 1), 256);
        }
        let pf_conv_start = if dec_meta.is_some() { n_dec } else { 0 };
        if pf_conv_start < spans.len() {
            for (si, sp) in spans.iter().enumerate().skip(pf_conv_start) {
                // (batch row of the residual, row of y and the output, rows): a multi-span trim reads the residual
                // in the batch layout and writes compact rows
                let (rq, q0, qn) = match mt {
                    Some(p) => {
                        let ps = p.spans[si];
                        (((row0[si] + ps.ts) * E) as u32, (ps.c0 * E) as u32, ps.rows)
                    }
                    None => (((row0[si] + ts) * E) as u32, ((row0[si] + ts) * E) as u32, sp.t - ts),
                };
                sp.lane.with_cs_buf(|buf, off, _| e.buf(buf, off, 4));
                let cv = ConvBArgs {
                    y_off: b.wo_y + q0,
                    ldy: es,
                    res_off: vo(cur) + rq,
                    out_off: vo(mid) + q0,
                    cs_off: cs_slot + (2 * NKV * HD * 3) as u32,
                    convw_off: l.attn_post_conv,
                    has_res: (!block_start) as u32,
                    pad: 0,
                };
                self.go_nb(e, C_WOPOST, "k_postconv_b", &cv, (E / 256, qn, 1), 256);
            }
            e.barrier();
            if !dry_state {
                for (si, sp) in spans.iter().enumerate().skip(pf_conv_start) {
                    sp.lane.with_cs_buf(|buf, off, _| e.buf(buf, off, 4));
                    // the state is the last three rows of y (all of them when shorter): a trimmed span's are its compact
                    // tail's last three, an untrimmed span's compact rows are all of its rows
                    let (x0, xt) = match mt {
                        Some(p) => (p.spans[si].c0, p.spans[si].rows),
                        None => (row0[si], sp.t),
                    };
                    let su = StateArgs {
                        x_off: b.wo_y + (x0 * E) as u32,
                        ldx: es,
                        cs_off: cs_slot + (2 * NKV * HD * 3) as u32,
                        nch: es,
                        t: xt as u32,
                        pad: [0; 3],
                    };
                    self.keep_state(e, si, &su, C_WOPOST, (E / 256, 1, 1));
                    self.go_nb(e, C_WOPOST, "k_state_upd", &su, (E / 256, 1, 1), 256);
                }
                e.barrier();
            }
        }
        if block_start {
            blocks.push(cur);
        }
        // ---- FFN input
        let mut st: Vec<u32> = match mt {
            Some(p) => {
                // the block outputs mixed in, at the compact rows of the trimmed layer (mid already is)
                assert!(blocks.len() <= tail_blocks.len(), "a multi-span tail trim has room for {} block outputs", tail_blocks.len());
                for (&v, &dst) in blocks.iter().zip(&tail_blocks) {
                    self.tail_copy(e, p, row0, true, vo(v), E, dst, E);
                }
                e.barrier();
                tail_blocks[..blocks.len()].to_vec()
            }
            None => blocks.iter().map(|&v| sh(vo(v), E)).collect(),
        };
        st.push(sh(vo(mid), E));
        let x = if let Some(lw) = ctl {
            let mut jf = self.mix_job_off(&st, l.ffn_res_query as i32, 1, &[b.fin], &[], es);
            if self.hgemm {
                jf.hcopy[0][0] = b.cath[3] as i32;
            } else {
                jf.ncopy[0][0] = b.cat_u[3] as i32;
            }
            self.mix_t(e, C_MIXF, &[jf], t);
            let ho: Vec<(u32, bool)> = if self.hgemm { vec![(b.fh, rth)] } else { vec![] };
            self.ctrl_b(e, lw, &[(3, b.fin, b.msg[3], b.finc, l.ffn_norm)], t, &ho, dec);
            b.finc
        } else {
            let mut jf = self.mix_job_off(&st, l.ffn_res_query as i32, 1, &[sh(b.fin, E)], &[l.ffn_norm as i32], es);
            if self.hgemm {
                jf.hout[0] = sh(b.fh, E / 2) as i32;
                jf.nof32 = rth as u32;
            }
            self.mix_t(e, C_MIXF, &[jf], n);
            b.fin
        };
        // ---- router + top-k + expert grouping
        let rs = GSeg {
            w_lo: l.router,
            w_hi: 0,
            row_bytes: es * 2,
            wtype: T_BF16,
            nrows: NEXP as u32,
            k: es,
            in_off: sh(x, E),
            out_off: b.rlog,
            ldo: NEXP as u32,
            wsrc: 1,
            ..Default::default()
        };
        if rth {
            let rs = HSeg { wtype: self.side_type(), ..Engine::hseg_pb(l.router, NEXP as u32, es, sh(b.fh, E / 2), b.rlog) };
            self.gemm_h_dec(e, C_ROUTER, &[rs], n, Self::want_decode_sized(dec, self.verify_record.get(), n));
        } else {
            self.gemm(e, C_ROUTER, &[rs], n);
        }
        let tile = 32usize;
        let packed_experts = l.gu.ty == T_PK_TRELLIS;
        let (gu_y, dn_y) = if packed_experts { Self::EXPERT_BLOCKS } else { ((FF / 32) as u32, (E / 64) as u32) };
        let old_moe_dec = switches::env("INK_OLD_MOE_DEC");
        let grp_moe_dec = Self::want_decode_sized(dec, self.verify_record.get(), n)
            && fast_paths::grouped_moe_decode_gate(self.hgemm, old_moe_dec).is_on();
        let dec_tl_offs = if self.no_grp_moe.get() { [b.tl[0], b.sk] } else { b.tl };
        // class 1 (1..=64 tokens per expert) of the grouped decode: the register-fed kernels where compiled for the format
        let rg_dec = MoeRgDec::pick(moe_rg_on(), l.gu.ty, l.dn.ty);
        if grp_moe_dec && (rg_dec.gu.is_some() || rg_dec.dn.is_some()) {
            self.moe_rg_passes.set(self.moe_rg_passes.get() + 1);
        }
        if grp_moe_dec {
            let no_grp = self.no_grp_moe.get();
            let tra = TopkRouteDecArgs {
                logits_off: b.rlog,
                bias_off: l.exp_bias,
                sel_off: b.sel,
                t: nn_,
                wscale: self.wscale,
                perm_off: b.perm,
                inv_off: b.inv,
                aw_off: b.aw,
                ind_off: b.ind,
                gu_y: (FF / 8) as u32,
                dn_y: (E / 16) as u32,
                no_grp: no_grp as u32,
                tiles_off: dec_tl_offs,
                gu_y1: (FF / 8 / rg_dec.gu.map_or(1, |_| MOE_RG_NSG)) as u32,
                dn_y1: (E / 16 / rg_dec.dn.map_or(1, |_| MOE_RG_NSG)) as u32,
            };
            self.go(e, C_TOPK, "k_moe_topk_route_dec", &tra, (1, 1, 1), 1024);
        } else if use_fused_topk_route3(self.hgemm, n) {
            let tra = TopkRoute3Args {
                logits_off: b.rlog,
                bias_off: l.exp_bias,
                sel_off: b.sel,
                t: nn_,
                wscale: self.wscale,
                perm_off: b.perm,
                inv_off: b.inv,
                aw_off: b.aw,
                ind_off: b.ind,
                gu_y,
                dn_y,
                tiles_off: b.tl,
                pad: [0; 3],
            };
            self.go(e, C_TOPK, "k_moe_topk_route3", &tra, (1, 1, 1), 1024);
        } else {
            let ta = TopkBArgs {
                logits_off: b.rlog,
                bias_off: l.exp_bias,
                sel_off: b.sel,
                t: nn_,
                wscale: self.wscale,
                pad: [0; 3],
            };
            self.go(e, C_TOPK, "k_topk_b", &ta, (n, 1, 1), 32);
            if self.hgemm {
                let ra = Route3Args {
                    sel_off: b.sel,
                    t: nn_,
                    perm_off: b.perm,
                    inv_off: b.inv,
                    aw_off: b.aw,
                    ind_off: b.ind,
                    gu_y,
                    dn_y,
                    tiles_off: b.tl,
                    pad: [0; 2],
                };
                self.go(e, C_TOPK, "k_moe_route3", &ra, (1, 1, 1), 1024);
            } else {
                let ra = RouteArgs {
                    sel_off: b.sel,
                    t: tt,
                    perm_off: b.perm,
                    inv_off: b.inv,
                    tiles_off: b.tiles,
                    ntiles_off: b.ntiles,
                    tile: tile as u32,
                    pad: 0,
                };
                self.go(e, C_ROUTER, "k_moe_route", &ra, (1, 1, 1), 1024);
            }
        }
        // The expert slot: reads the routed rows (`b.fh`, `b.perm`, tiles) and leaves each assignment's output in `b.yd`.
        if packed_experts { self.packed_experts(e, l, sh(b.fh, E / 2), n, grp_moe_dec.then_some(dec_tl_offs)); } else { self.on_weights_of(e, &l.gu, || {
        let max_tiles = (t * TOPK).div_ceil(tile) + NEXP;
        let gu = MoeGemmArgs {
            w_lo: l.gu.off as u32,
            w_hi: (l.gu.off >> 32) as u32,
            expert_bytes: l.gu.expert_bytes as u32,
            row_bytes: l.gu.row_bytes,
            wtype: l.gu.ty,
            nrows: (2 * FF) as u32,
            k: es,
            x_off: x,
            gather: 1,
            perm_off: b.perm,
            tiles_off: b.tiles,
            ntiles_off: b.ntiles,
            out_off: b.act,
            ldo: FF as u32,
            situ: 1,
            pad: 0,
            beta: self.situ_beta,
            lbeta: self.situ_lbeta,
            gs_lo: l.gu.gs as u32,
            gs_hi: (l.gu.gs >> 32) as u32,
        };
        let small_moe = self.small_t_gemm(t);
        let mg = if self.tensor {
            "k_moe_gemm_t"
        } else if small_moe {
            "k_moe_gemm_dec"
        } else {
            "k_moe_gemm"
        };
        // (grid, threads) of the Metal 3 expert GEMMs over `rows` output rows. With a few tokens every routed expert
        // holds one tile, so tiles past `t * TOPK` would only return.
        let moe_grid = |rows: usize| {
            if small_moe {
                ((rows / GM_DEC_ROWS as usize, max_tiles.min(t * TOPK), 1), 128)
            } else {
                ((rows / 64, max_tiles, 1), 128)
            }
        };
        if self.hgemm {
            // gather the FFN input rows of every (token, expert) assignment into contiguous half rows
            self.tohalf_x(e, C_GATHER, sh(b.fh, E / 2), E, b.xgh, E, E, n * TOPK, Some(b.perm), true);
            e.barrier();
            if grp_moe_dec {
                let cls_start = if self.no_grp_moe.get() || n <= 64 { 1 } else { 0 };
                if self.skip.get() & (1 << C_GU) == 0 {
                    for (c, (name, _, tg)) in MOE_DEC_CLS.iter().enumerate().skip(cls_start) {
                        let (kname, tg) = match (c, rg_dec.gu) {
                            (1, Some(rg)) => (rg, 32 * MOE_RG_NSG),
                            (1, None) => (moe_dec_sg4_kernel(l.gu.ty, true), *tg),
                            _ => (*name, *tg),
                        };
                        let g = MoeGemmHArgs {
                            w_lo: l.gu.off as u32,
                            w_hi: (l.gu.off >> 32) as u32,
                            expert_bytes: l.gu.expert_bytes as u32,
                            row_bytes: l.gu.row_bytes,
                            wtype: l.gu.ty,
                            nrows: (2 * FF) as u32,
                            k: es,
                            xh_off: b.xgh,
                            tiles_off: dec_tl_offs[c],
                            ntiles_off: b.ind + (c * 4 + 3) as u32,
                            out_off: b.acth,
                            ldo: FF as u32,
                            situ: 1,
                            aw_off: b.aw,
                            beta: self.situ_beta,
                            lbeta: self.situ_lbeta,
                            gs_lo: l.gu.gs as u32,
                            gs_hi: (l.gu.gs >> 32) as u32,
                            pad0: 0,
                            pad1: 0,
                        };
                        e.pso(&self.gpu.pso(kname));
                        e.bytes(&g, 5);
                        e.dispatch_indirect(&self.act.borrow(), (b.ind as usize + c * 4) * 4, tg);
                    }
                    e.barrier();
                }
                if self.skip.get() & (1 << C_DOWN) == 0 {
                    for (c, (name, _, tg)) in MOE_DEC_CLS.iter().enumerate().skip(cls_start) {
                        let (kname, tg) = match (c, rg_dec.dn) {
                            (1, Some(rg)) => (rg, 32 * MOE_RG_NSG),
                            (1, None) => (moe_dec_sg4_kernel(l.dn.ty, false), *tg),
                            _ => (*name, *tg),
                        };
                        let d = MoeGemmHArgs {
                            w_lo: l.dn.off as u32,
                            w_hi: (l.dn.off >> 32) as u32,
                            expert_bytes: l.dn.expert_bytes as u32,
                            row_bytes: l.dn.row_bytes,
                            wtype: l.dn.ty,
                            nrows: es,
                            k: FF as u32,
                            xh_off: b.acth,
                            tiles_off: dec_tl_offs[c],
                            ntiles_off: b.ind + (c * 4 + 3) as u32,
                            out_off: b.yd,
                            ldo: es,
                            situ: 0,
                            aw_off: 0,
                            beta: 0.0,
                            lbeta: 0.0,
                            gs_lo: l.dn.gs as u32,
                            gs_hi: (l.dn.gs >> 32) as u32,
                            pad0: 0,
                            pad1: 0,
                        };
                        e.pso(&self.gpu.pso(kname));
                        e.bytes(&d, 5);
                        e.dispatch_indirect(&self.act.borrow(), (b.ind as usize + 4 * NTC_DEC + c * 4) * 4, tg);
                    }
                    e.barrier();
                }
            } else {
                // tiles in two width classes, sized on the GPU by the routing kernel (indirect dispatch); classes run concurrently.
                // Each token picks TOPK distinct experts, so when n <= 64 every expert receives <= 64 tokens and class 0 (65..128) is empty.
                let cls_start = moe_class_start(n);
                if self.skip.get() & (1 << C_GU) == 0 {
                    for (c, (_, _, tg)) in MOE_CLS.iter().enumerate().skip(cls_start) {
                        let g = MoeGemmHArgs {
                            w_lo: l.gu.off as u32,
                            w_hi: (l.gu.off >> 32) as u32,
                            expert_bytes: l.gu.expert_bytes as u32,
                            row_bytes: l.gu.row_bytes,
                            wtype: l.gu.ty,
                            nrows: (2 * FF) as u32,
                            k: es,
                            xh_off: b.xgh,
                            tiles_off: b.tl[c],
                            ntiles_off: b.ind + (c * 4) as u32,
                            out_off: b.acth,
                            ldo: FF as u32,
                            situ: 1,
                            aw_off: b.aw,
                            beta: self.situ_beta,
                            lbeta: self.situ_lbeta,
                            gs_lo: l.gu.gs as u32,
                            gs_hi: (l.gu.gs >> 32) as u32,
                            pad0: 0,
                            pad1: 0,
                        };
                        e.pso(&self.gpu.pso(moe_sg_kernel(c, l.gu.ty, true)));
                        e.bytes(&g, 5);
                        e.dispatch_indirect(&self.act.borrow(), (b.ind as usize + c * 4) * 4, *tg);
                    }
                    e.barrier();
                }
                if self.skip.get() & (1 << C_DOWN) == 0 {
                    for (c, (_, _, tg)) in MOE_CLS.iter().enumerate().skip(cls_start) {
                        let d = MoeGemmHArgs {
                            w_lo: l.dn.off as u32,
                            w_hi: (l.dn.off >> 32) as u32,
                            expert_bytes: l.dn.expert_bytes as u32,
                            row_bytes: l.dn.row_bytes,
                            wtype: l.dn.ty,
                            nrows: es,
                            k: FF as u32,
                            xh_off: b.acth,
                            tiles_off: b.tl[c],
                            ntiles_off: b.ind + (c * 4) as u32,
                            out_off: b.yd,
                            ldo: es,
                            situ: 0,
                            aw_off: 0,
                            beta: 0.0,
                            lbeta: 0.0,
                            gs_lo: l.dn.gs as u32,
                            gs_hi: (l.dn.gs >> 32) as u32,
                            pad0: 0,
                            pad1: 0,
                        };
                        e.pso(&self.gpu.pso(moe_sg_kernel(c, l.dn.ty, false)));
                        e.bytes(&d, 5);
                        e.dispatch_indirect(&self.act.borrow(), (b.ind as usize + 4 * NTC + c * 4) * 4, *tg);
                    }
                    e.barrier();
                }
            }
        } else {
            let (grid, tg) = moe_grid(2 * FF);
            self.go(e, C_GU, mg, &gu, grid, tg);
            let dn = MoeGemmArgs {
                w_lo: l.dn.off as u32,
                w_hi: (l.dn.off >> 32) as u32,
                expert_bytes: l.dn.expert_bytes as u32,
                row_bytes: l.dn.row_bytes,
                wtype: l.dn.ty,
                nrows: es,
                k: FF as u32,
                x_off: b.act,
                gather: 0,
                perm_off: b.perm,
                tiles_off: b.tiles,
                ntiles_off: b.ntiles,
                out_off: b.yd,
                ldo: es,
                situ: 0,
                pad: 0,
                beta: 0.0,
                lbeta: 0.0,
                gs_lo: l.dn.gs as u32,
                gs_hi: (l.dn.gs >> 32) as u32,
            };
            let (grid, tg) = moe_grid(E);
            self.go(e, C_DOWN, mg, &dn, grid, tg);
        }
        }); }
        let ca = MoeCombArgs { yd_off: b.yd, inv_off: b.inv, sel_off: b.sel, out_off: sh(b.ffn_y, E) };
        if self.hgemm {
            self.go(e, C_COMB2, "k_moe_comb_h", &ca, (n, E.div_ceil(1024), 1), 256);
        } else {
            self.go(e, C_DOWN, "k_moe_comb_b", &ca, (E / 256, t, 1), 256);
        }
        let mut live: Vec<usize> = blocks.clone();
        live.push(mid);
        live.extend_from_slice(pinned);
        let out = va.alloc(&live);
        if let Some(dm) = dec_meta {
            debug_assert!(ts == 0 && !self.verify_record.get());
            e.buf(self.blocked_slab.borrow().cs_buf.as_ref().expect("blocked slab missing cs_buf"), 0, 4);
            // A trimmed mixed step: the decode rows are compact rows `0..n_dec` (`TailPlan::for_step`), written into
            // the compact output like the prefill spans' and scattered back with them.
            debug_assert!(mt.is_none_or(|p| p.spans[..n_dec].iter().enumerate().all(|(si, s)| s.c0 == si && s.rows == 1)));
            let pc = PostConvDecArgs {
                desc_off: dm.desc_off,
                y_off: b.ffn_y,
                res_off: vo(mid),
                out_off: if mt.is_some() { tail_out } else { vo(out) },
                cs_slot_off: cs_slot + ((2 * NKV * HD + E) * 3) as u32,
                convw_off: l.ffn_post_conv,
                has_res: 1,
                no_state_write: dry_state as u32,
            };
            self.go(e, C_FFNPOST, "k_postconv_state_dec", &pc, (E / 256, n_dec, 1), 256);
        }
        let pf_ffn_start = if dec_meta.is_some() { n_dec } else { 0 };
        if pf_ffn_start < spans.len() {
            for (si, sp) in spans.iter().enumerate().skip(pf_ffn_start) {
                // a multi-span trim writes compact rows of its scratch, scattered into `out` below
                let (q0, qn, dst) = match mt {
                    Some(p) => ((p.spans[si].c0 * E) as u32, p.spans[si].rows, tail_out),
                    None => (((row0[si] + ts) * E) as u32, sp.t - ts, vo(out)),
                };
                sp.lane.with_cs_buf(|buf, off, _| e.buf(buf, off, 4));
                let cv = ConvBArgs {
                    y_off: b.ffn_y + q0,
                    ldy: es,
                    res_off: vo(mid) + q0,
                    out_off: dst + q0,
                    cs_off: cs_slot + ((2 * NKV * HD + E) * 3) as u32,
                    convw_off: l.ffn_post_conv,
                    has_res: 1,
                    pad: 0,
                };
                self.go_nb(e, C_FFNPOST, "k_postconv_b", &cv, (E / 256, qn, 1), 256);
            }
            e.barrier();
            if !dry_state {
                for (si, sp) in spans.iter().enumerate().skip(pf_ffn_start) {
                    sp.lane.with_cs_buf(|buf, off, _| e.buf(buf, off, 4));
                    let (x0, xt) = match mt {
                        Some(p) => (p.spans[si].c0, p.spans[si].rows),
                        None => (row0[si], sp.t),
                    };
                    let su = StateArgs {
                        x_off: b.ffn_y + (x0 * E) as u32,
                        ldx: es,
                        cs_off: cs_slot + ((2 * NKV * HD + E) * 3) as u32,
                        nch: es,
                        t: xt as u32,
                        pad: [0; 3],
                    };
                    self.keep_state(e, si, &su, C_FFNPOST, (E / 256, 1, 1));
                    self.go_nb(e, C_FFNPOST, "k_state_upd", &su, (E / 256, 1, 1), 256);
                }
                e.barrier();
            }
        }
        if let Some(p) = mt {
            // the layer's output rows back to the batch layout, where the logits read each span's last row
            self.tail_copy(e, p, row0, false, vo(out), E, tail_out, E);
            e.barrier();
        }
        out
    }
}

/// The engine working on one lane: every method that reads or writes a stream's state (its K/V cache, convolution
/// rows, tokens, disk tier) lives here; the weights, kernels and scratch arenas are the engine's, reached through Deref.
impl<'a> Run<'a> {
    /// bind everything a kernel may read: the engine's buffers and this lane's cache, convolution rows and tokens
    fn bind(&self, e: &Enc) {
        self.bind_eng(e);
        self.bind_lane(e, self.lane);
    }
    /// (k_base, v_base, cap) of a slot's K/V inside its layer-2 buffer (offsets in cache
    /// elements: fp16, or bytes with --kv8). This is the contiguous cache, not the block
    /// table. A block-cache key address comes from `BlockPool::gpu_table_entry` and `key_row_at`.
    fn kv_slot(&self, slot: usize) -> (u32, u32, u32) {
        let (swa, i) = self.slot_kind[slot];
        let cap = if swa { self.lane.swa_cap.get() } else { self.lane.full_cap.get() };
        let row_elems = if self.kv4 { 1 } else { HD };
        ((i * 2 * NKV * cap * row_elems) as u32, ((i * 2 + 1) * NKV * cap * row_elems) as u32, cap as u32)
    }
    /// bind the K/V buffer a layer's kernels address through buffer 3
    fn bind_kv(&self, e: &Enc, swa: bool) {
        if swa {
            e.buf(&self.lane.kv_swa.borrow(), 0, 3);
        } else {
            e.buf(&self.lane.kv_full.borrow(), 0, 3);
        }
    }
    /// positions the K/V cache can hold right now
    pub fn kv_capacity(&self) -> usize {
        if self.lane.use_blocks.get() {
            (self.lane.block_table.borrow().blocks_per_kind() as usize * crate::blocks::BLOCK).min(self.max_ctx)
        } else if self.lane.swa_cap.get() >= EXT {
            self.lane.full_cap.get()
        } else {
            self.lane.swa_cap.get().min(self.lane.full_cap.get())
        }
    }
    /// first position a generation loop must call `gen_reserve` for (with an idle GPU) before it may run that step
    pub fn gen_capacity(&self) -> usize {
        match &self.lane.tier {
            Some(t) if t.on.get() => t.next.get(),
            Some(t) => self.kv_capacity().min(t.min_n),
            None => self.kv_capacity(),
        }
    }
    /// bytes of K/V cache held in memory (with the disk tier: the hot rings and the read staging;
    /// with a Layer 3 blocked lane: live mapped `Window` and `Full` pool slots plus sketches)
    pub fn kv_bytes(&self) -> usize {
        if self.lane.use_blocks.get() {
            let bt = self.lane.block_table.borrow();
            let pools = self.block_pool.borrow();
            let mut win_slots = 0usize;
            let mut full_slots = 0usize;
            for b in 0..bt.blocks_per_kind() {
                let bi = crate::blocks::BlockIndex::new(b);
                if bt.get(crate::blocks::BlockKind::Window, bi).ok().flatten().is_some() {
                    win_slots += 1;
                }
                if bt.get(crate::blocks::BlockKind::Full, bi).ok().flatten().is_some() {
                    full_slots += 1;
                }
            }
            let full_per_slot = pools.full.stride_bytes() as usize
                + if pools.full.has_sketches() { crate::blocks::FULL_SKETCH_BYTES } else { 0 };
            return win_slots * (pools.window.stride_bytes() as usize) + full_slots * full_per_slot;
        }
        self.lane.kv_swa.borrow().length()
            + self.lane.kv_full.borrow().length()
            + self.lane.tier.as_ref().map_or(0, |t| if t.on.get() { t.stg.borrow().length() } else { 0 })
    }
    /// Make room for `n` positions in the K/V cache (no-op if they fit). Nothing may be in flight on the GPU.
    /// Sliding-window layers keep one window (their ring is linear until the context reaches it, so it can grow like the
    /// full-attention rows); `headroom` adds slack for the tokens about to be generated so growth stays rare.
    pub fn reserve(&self, n: usize, headroom: bool) {
        assert!(n <= self.max_ctx, "context full ({} tokens)", self.max_ctx);
        if self.lane.use_blocks.get() {
            return;
        }
        assert!(
            n <= MAX_CONTIGUOUS_CONTEXT,
            "contiguous unpooled Lane supports at most {MAX_CONTIGUOUS_CONTEXT} tokens (requested {n}); use Lane::new_blocked for > {MAX_CONTIGUOUS_CONTEXT}"
        );
        let max_buf_len = self.gpu.dev.maxBufferLength();
        let grow =
            |buf: &std::cell::RefCell<Buf>, capc: &std::cell::Cell<usize>, need: usize, limit: usize, nslots: usize| {
                let old = capc.get();
                if need <= old {
                    return;
                }
                // slack for the tokens about to be generated: INK_HEADROOM=a,b -> need/a (at least b positions)
                let (hd, hm) = std::env::var("INK_HEADROOM")
                    .ok()
                    .and_then(|v| {
                        v.split_once(',').map(|(a, b)| (a.parse::<usize>().unwrap(), b.parse::<usize>().unwrap()))
                    })
                    .unwrap_or((16, 0));
                let want = if headroom { need + (need / hd).max(hm) } else { need };
                let cap = (want.div_ceil(64) * 64).min(limit);
                let row = self.kv_row_bytes;
                let buf_bytes = nslots
                    .checked_mul(2 * NKV)
                    .and_then(|v| v.checked_mul(cap))
                    .and_then(|v| v.checked_mul(row))
                    .expect("contiguous K/V buffer byte size overflow");
                assert!(
                    buf_bytes <= max_buf_len,
                    "contiguous K/V buffer ({buf_bytes} B for {cap} tokens) exceeds Metal maxBufferLength ({max_buf_len} B); use block-pooled mode or --kv8 / --kv4"
                );
                let nb = self.gpu.buffer(buf_bytes);
                // every (slot, K|V, group) row block moves to its place in the larger layout
                unsafe {
                    let (src, dst) = (buf.borrow().contents().as_ptr() as *const u8, nb.contents().as_ptr() as *mut u8);
                    for blk in 0..nslots * 2 * NKV {
                        std::ptr::copy_nonoverlapping(
                            src.add(blk * old * row),
                            dst.add(blk * cap * row),
                            old * row,
                        );
                    }
                }
                *buf.borrow_mut() = nb;
                capc.set(cap);
            };
        let n_swa = self.slot_kind.iter().filter(|k| k.0).count();
        grow(&self.lane.kv_swa, &self.lane.swa_cap, n.min(EXT), EXT, n_swa);
        grow(
            &self.lane.kv_full,
            &self.lane.full_cap,
            n,
            self.max_ctx.min(MAX_CONTIGUOUS_CONTEXT),
            N_SLOT - n_swa,
        );
    }
    /// Allocate everything a prefill of `t` tokens ending at context length `n` needs and let the GPU map it now.
    /// The first use of a new buffer costs ~20 ms per GiB; a caller that knows its prompt before it starts the clock
    /// (one-shot runs: while the model loads) pays that here instead of inside the prefill.
    /// On a blocked lane this grows the shared block pools; a pool that cannot grow is an error.
    pub fn prepare(&self, n: usize, t: usize) -> Result<(), String> {
        if self.lane.use_blocks.get() {
            self.ensure_batch(t.min(self.chunk).max(2));
            self.ensure_dbatch(1);
            let want_full = (n + 1).min(self.max_ctx).div_ceil(crate::blocks::BLOCK).max(1);
            let want_win = crate::blocks::span_bound(t.min(self.chunk).max(crate::blocks::BLOCK))
                .max((crate::blocks::WINDOW / crate::blocks::BLOCK) + 4)
                .max(32);
            let mut pools = self.block_pool.borrow_mut();
            if pools.window.len() < want_win {
                let add = want_win - pools.window.len();
                pools
                    .window
                    .grow_by(add)
                    .map_err(|e| format!("cannot grow the Window block pool to {want_win} blocks: {e}"))?;
            }
            if pools.full.len() < want_full {
                let add = want_full - pools.full.len();
                pools
                    .full
                    .grow_by(add)
                    .map_err(|e| format!("cannot grow the Full block pool to {want_full} blocks: {e}"))?;
            }
            return Ok(());
        }
        self.reserve(n + 1, true);
        self.ensure_batch(t.min(self.chunk));
        let cb = self.gpu.cmd();
        let e = Enc::new(&cb);
        self.bind(&e);
        // one trivial dispatch per buffer (a window-history copy of key 0 into the scratch guard area) makes the driver wire them
        let b = self.ba.get();
        let a = KvCopyArgs {
            n: 1,
            pos0: 0,
            ring_k: 0,
            ring_v: 0,
            cap: 64,
            sk_off: b.sk,
            sv_off: b.sv,
            scap: (EXT + b.cap + 2 * KGUARD) as u32,
            kpos0: 0,
            to_ring: 0,
            pad: [0; 2],
        };
        e.pso(&self.gpu.pso("k_kvcopy"));
        e.bytes(&a, 5);
        self.bind_kv(&e, true);
        e.dispatch((1, 1, 1), 32);
        e.barrier();
        self.bind_kv(&e, false);
        e.dispatch((1, 1, 1), 32);
        e.end();
        cb.commit();
        cb.waitUntilCompleted();
        Ok(())
    }
    /// bytes of GPU working memory besides the weights: (K/V cache, activations incl. the batch arena if allocated)
    pub fn mem(&self) -> (usize, usize) {
        (self.kv_bytes(), self.act.borrow().length())
    }

    // ======================================================================== disk tier of the K/V cache (--kv-disk)
    pub fn tier_on(&self) -> bool {
        self.lane.tier.as_ref().is_some_and(|t| t.on.get())
    }
    fn kind_bufs(&self, kind: usize) -> (&RefCell<Buf>, &Cell<usize>, usize) {
        let n_swa = self.slot_kind.iter().filter(|k| k.0).count();
        if kind == 0 {
            (&self.lane.kv_swa, &self.lane.swa_cap, n_swa)
        } else {
            (&self.lane.kv_full, &self.lane.full_cap, N_SLOT - n_swa)
        }
    }
    /// what the cache would hold in memory for `n` positions without the tier, bytes
    pub fn kv_exact_bytes(&self, n: usize) -> usize {
        let n_swa = self.slot_kind.iter().filter(|k| k.0).count();
        let rec = 2 * NKV * self.kv_row_bytes;
        (n_swa * n.min(EXT) + (N_SLOT - n_swa) * n) * rec
    }
    /// bytes of the cache that are on disk only (read back for every token)
    pub fn kv_disk_bytes(&self, n: usize) -> usize {
        let Some(t) = &self.lane.tier else { return 0 };
        if !t.on.get() {
            return 0;
        }
        let n_swa = self.slot_kind.iter().filter(|k| k.0).count();
        let cold = |kind: usize, w0: usize| t.lo[kind].get().saturating_sub(w0);
        (n_swa * cold(0, n.saturating_sub(EXT)) + (N_SLOT - n_swa) * cold(1, 0)) * REC
    }
    /// (bytes read from the K/V file, time spent reading) since the engine was loaded
    pub fn tier_io(&self) -> (u64, std::time::Duration) {
        self.lane.tier.as_ref().map_or((0, Default::default()), |t| (t.read_bytes.get(), t.read_time.get()))
    }
    /// hot ring sizes (positions) and staging bytes for a context of `n` positions: together at most half of what the
    /// cache would take in memory
    fn tier_targets(&self, n: usize) -> (usize, usize, usize) {
        // dev: INK_TIER_HOT=positions forces small hot rings so short tests exercise the file
        if let Some(h) = std::env::var("INK_TIER_HOT").ok().and_then(|v| v.parse::<usize>().ok()) {
            return (h, h, 2 << 20);
        }
        let c = self.kv_exact_bytes(n);
        // staging: two halves, each at least one split of the longest attention (see `step`),
        // and each hot ring at least `kps + 64` so a split boundary always lies in the shared overlap (`b <= pos - 32`).
        let kps_swa = decode_split_kps(true, self.max_ctx);
        let kps_full = decode_split_kps(false, self.max_ctx);
        let s = Self::tier_staging(c, self.max_ctx);
        let hot = (c / 2).saturating_sub(s);
        let hs = (n.min(EXT) * hot / c / 64 * 64).max(kps_swa + 64);
        let hf = (n * hot / c / 64 * 64).max(kps_full + 64);
        (hs, hf, s)
    }
    fn tier_staging(c: usize, max_ctx: usize) -> usize {
        let max_kps = decode_split_kps(false, max_ctx).max(decode_split_kps(true, max_ctx));
        (((c / 16) >> 20).clamp(2, 32) << 20).max(2 * max_kps * REC)
    }
    fn tier_foff(&self, kind: usize, i: usize, p: usize) -> u64 {
        let n_swa = self.slot_kind.iter().filter(|k| k.0).count();
        ((if kind == 0 { i * EXT + p % EXT } else { n_swa * EXT + i * self.max_ctx + p }) * REC) as u64
    }
    /// file pieces (offset, positions) that hold positions [a, b) of a slot, in position order (a sliding-window slot's
    /// file is a ring of one window)
    fn tier_pieces(&self, kind: usize, i: usize, a: usize, b: usize) -> Vec<(u64, usize)> {
        let mut v = Vec::new();
        let mut p = a;
        while p < b {
            let e = if kind == 0 { b.min((p / EXT + 1) * EXT) } else { b };
            v.push((self.tier_foff(kind, i, p), e - p));
            p = e;
        }
        v
    }
    /// copy one position (16 rows of 128 fp16) between two cache buffers / between a cache buffer and a file record
    unsafe fn rows_copy(
        src: *const u8,
        i: usize,
        cap_s: usize,
        idx_s: usize,
        dst: *mut u8,
        cap_d: usize,
        idx_d: usize,
    ) {
        for r in 0..2 * NKV {
            std::ptr::copy_nonoverlapping(
                src.add(((i * 2 * NKV + r) * cap_s + idx_s) * HD * 2),
                dst.add(((i * 2 * NKV + r) * cap_d + idx_d) * HD * 2),
                HD * 2,
            );
        }
    }
    unsafe fn rows_to_rec(src: *const u8, i: usize, cap: usize, idx: usize, rec: *mut u8) {
        for r in 0..2 * NKV {
            std::ptr::copy_nonoverlapping(
                src.add(((i * 2 * NKV + r) * cap + idx) * HD * 2),
                rec.add(r * HD * 2),
                HD * 2,
            );
        }
    }
    unsafe fn rec_to_rows(rec: *const u8, dst: *mut u8, i: usize, cap: usize, idx: usize) {
        for r in 0..2 * NKV {
            std::ptr::copy_nonoverlapping(
                rec.add(r * HD * 2),
                dst.add(((i * 2 * NKV + r) * cap + idx) * HD * 2),
                HD * 2,
            );
        }
    }
    /// write positions [a, b) of every slot of a kind to the file; `idx(p)` is where position p sits in the kind's buffer now
    fn tier_write(&self, kind: usize, a: usize, b: usize, idx: impl Fn(usize) -> usize) {
        if a >= b {
            return;
        }
        let t = self.lane.tier.as_ref().unwrap();
        let (buf, capc, nsl) = self.kind_bufs(kind);
        let (src, cap) = (buf.borrow().contents().as_ptr() as *const u8, capc.get());
        let mut recs = vec![0u8; (b - a).min(2048) * REC];
        for i in 0..nsl {
            let mut p = a;
            while p < b {
                let e = b.min(p + 2048);
                for q in p..e {
                    unsafe {
                        Self::rows_to_rec(src, i, cap, idx(q), recs.as_mut_ptr().add((q - p) * REC));
                    }
                }
                let mut o = 0;
                for (off, n) in self.tier_pieces(kind, i, p, e) {
                    t.file.write_all_at(&recs[o..o + n * REC], off).expect("write the K/V file");
                    o += n * REC;
                }
                p = e;
            }
        }
    }
    /// read file pieces (offset, bytes, destination) into memory, several at a time (uncached reads; large pieces are split)
    fn tier_read(&self, jobs: &[(u64, usize, *mut u8)]) {
        let t = self.lane.tier.as_ref().unwrap();
        let t0 = std::time::Instant::now();
        let piece: usize =
            std::env::var("INK_TIER_PIECE").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(4) << 20;
        let nthreads: usize = std::env::var("INK_TIER_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
        let mut parts: Vec<(u64, usize, usize)> = Vec::new(); // (file offset, bytes, destination address)
        for &(off, bytes, dst) in jobs {
            let mut o = 0;
            while o < bytes {
                let n = (bytes - o).min(piece);
                parts.push((off + o as u64, n, dst as usize + o));
                o += n;
            }
        }
        let total: usize = parts.iter().map(|p| p.1).sum();
        let file = &t.file;
        let read = |&(off, n, dst): &(u64, usize, usize)| {
            let sl = unsafe { std::slice::from_raw_parts_mut(dst as *mut u8, n) };
            file.read_exact_at(sl, off).expect("read the K/V file");
        };
        if parts.len() <= 1 {
            parts.iter().for_each(read);
        } else {
            let next = std::sync::atomic::AtomicUsize::new(0);
            let (parts, next, read) = (&parts, &next, &read);
            std::thread::scope(|sc| {
                for _ in 0..parts.len().min(nthreads) {
                    sc.spawn(move || loop {
                        let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if k >= parts.len() {
                            break;
                        }
                        read(&parts[k]);
                    });
                }
            });
        }
        t.read_bytes.set(t.read_bytes.get() + total as u64);
        t.read_time.set(t.read_time.get() + t0.elapsed());
    }
    fn tier_wait(&self) {
        let t = self.lane.tier.as_ref().unwrap();
        for p in t.pending.borrow_mut().iter_mut() {
            if let Some(cb) = p.take() {
                cb.waitUntilCompleted();
            }
        }
    }
    /// Start keeping only the newest positions in memory: `n` positions are cached, in the normal layout. GPU idle.
    fn tier_enter(&self, n: usize) {
        let t = self.lane.tier.as_ref().unwrap();
        if t.on.get() || n < t.min_n {
            return;
        }
        let (hs, hf, s) = self.tier_targets(n);
        for (kind, h) in [(0usize, hs), (1usize, hf)] {
            let (buf, capc, nsl) = self.kind_bufs(kind);
            let old_cap = capc.get();
            let (first, lo) = (if kind == 0 { n.saturating_sub(EXT) } else { 0 }, n.saturating_sub(h));
            let idx_old = |p: usize| if kind == 0 { p % old_cap } else { p };
            // the file runs one split ahead of the hot ring's start, so a split boundary always lies where both have the keys
            let kps = decode_split_kps(kind == 0, self.max_ctx);
            let cold = (lo + kps + 64).min(n);
            self.tier_write(kind, first.max(t.filed[kind].get()), cold, idx_old);
            t.filed[kind].set(cold.max(t.filed[kind].get()));
            let nb = self.gpu.buffer(nsl * 2 * NKV * h * HD * 2);
            unsafe {
                let (src, dst) = (buf.borrow().contents().as_ptr() as *const u8, nb.contents().as_ptr() as *mut u8);
                for i in 0..nsl {
                    for p in lo.max(first)..n {
                        Self::rows_copy(src, i, old_cap, idx_old(p), dst, h, p % h);
                    }
                }
            }
            *buf.borrow_mut() = nb;
            capc.set(h);
            t.lo[kind].set(lo);
            t.cold[kind].set(cold);
        }
        *t.stg.borrow_mut() = self.gpu.buffer(s);
        t.half.set(0);
        t.loaded.set(usize::MAX);
        t.on.set(true);
        t.next.set(n + 64);
    }
    /// Bring the whole cache back into memory in the normal layout (a prefill attends through it directly). GPU idle.
    pub fn tier_leave(&self, n: usize) {
        let Some(t) = &self.lane.tier else { return };
        if !t.on.get() {
            return;
        }
        self.tier_wait();
        for kind in 0..2 {
            let (buf, capc, nsl) = self.kind_bufs(kind);
            let (h, lo) = (capc.get(), t.lo[kind].get());
            let first = if kind == 0 { n.saturating_sub(EXT) } else { 0 };
            let cap = if kind == 0 {
                (n.min(EXT).div_ceil(64) * 64).clamp(KV_CAP0, EXT)
            } else {
                (n.div_ceil(64) * 64).clamp(KV_CAP0, self.max_ctx)
            };
            let idx_new = |p: usize| if kind == 0 { p % cap } else { p };
            let nb = self.gpu.buffer(nsl * 2 * NKV * cap * HD * 2);
            let (src, dst) = (buf.borrow().contents().as_ptr() as *const u8, nb.contents().as_ptr() as *mut u8);
            let mut recs = vec![0u8; 2048 * REC];
            let rp = recs.as_mut_ptr();
            let cold_end = lo.max(first).min(n);
            for i in 0..nsl {
                let mut p = first;
                while p < cold_end {
                    let e = cold_end.min(p + 2048);
                    let mut o = 0;
                    let mut jobs: Vec<(u64, usize, *mut u8)> = Vec::new();
                    for (off, k) in self.tier_pieces(kind, i, p, e) {
                        jobs.push((off, k * REC, unsafe { rp.add(o) }));
                        o += k * REC;
                    }
                    self.tier_read(&jobs);
                    for q in p..e {
                        unsafe {
                            Self::rec_to_rows(rp.add((q - p) * REC), dst, i, cap, idx_new(q));
                        }
                    }
                    p = e;
                }
                for q in cold_end..n {
                    unsafe {
                        Self::rows_copy(src, i, h, q % h, dst, cap, idx_new(q));
                    }
                }
            }
            drop(recs);
            *buf.borrow_mut() = nb;
            capc.set(cap);
        }
        *t.stg.borrow_mut() = self.gpu.buffer(16384);
        t.on.set(false);
    }
    /// Roll back any `--kv-disk` hot-ring and cold-file state past `n` so `kv_swa`/`kv_full`
    /// sit in their normal in-memory layout (`full_cap >= n`) before restoring a turn checkpoint.
    pub fn tier_rollback(&self, n: usize) {
        let Some(t) = &self.lane.tier else { return };
        if t.on.get() {
            self.tier_leave(n);
        } else {
            self.tier_wait();
        }
        t.lo[0].set(0);
        t.lo[1].set(0);
        t.cold[0].set(0);
        t.cold[1].set(0);
        // SWA file storage is a modulo-EXT ring, so writes at >= n can overwrite earlier window
        // slots in the file; rewrite SWA on the next tier_enter. Full-attention file storage is
        // linear (0..max_ctx), so [0..filed[1].min(n)) stays valid while >= n must be rewritten.
        t.filed[0].set(0);
        t.filed[1].set(t.filed[1].get().min(n));
        t.next.set(0);
        t.half.set(0);
        t.plan.borrow_mut().clear();
        t.execs.borrow_mut().clear();
        t.loaded.set(usize::MAX);
    }
    /// forget the cache (a new session)
    fn tier_reset(&self) {
        let Some(t) = &self.lane.tier else { return };
        t.lo[0].set(0);
        t.lo[1].set(0);
        t.cold[0].set(0);
        t.cold[1].set(0);
        t.filed[0].set(0);
        t.filed[1].set(0);
        t.next.set(0);
        t.half.set(0);
        t.plan.borrow_mut().clear();
        t.execs.borrow_mut().clear();
        t.loaded.set(usize::MAX);
        if !t.on.get() {
            return;
        }
        self.tier_wait();
        for kind in 0..2 {
            let (buf, capc, nsl) = self.kind_bufs(kind);
            *buf.borrow_mut() = self.gpu.buffer(nsl * 2 * NKV * KV_CAP0 * HD * 2);
            capc.set(KV_CAP0);
        }
        *t.stg.borrow_mut() = self.gpu.buffer(16384);
        t.on.set(false);
    }
    /// Make room for the step at `pos` (positions 0..pos are cached). Nothing may be in flight on the GPU.
    pub fn gen_reserve(&self, pos: usize) {
        let Some(t) = &self.lane.tier else {
            self.reserve(pos + 1, true);
            return;
        };
        if !t.on.get() {
            self.tier_enter(pos);
        }
        if !t.on.get() {
            self.reserve(pos + 1, true);
            return;
        }
        // the hot rings follow the context so memory stays at half of the cache
        self.tier_wait();
        let (hs, hf, s) = self.tier_targets(pos + 1);
        for (kind, h) in [(0usize, hs), (1usize, hf)] {
            let (buf, capc, nsl) = self.kind_bufs(kind);
            let cap = capc.get();
            if h < cap + 64 {
                continue;
            }
            let nb = self.gpu.buffer(nsl * 2 * NKV * h * HD * 2);
            unsafe {
                let (src, dst) = (buf.borrow().contents().as_ptr() as *const u8, nb.contents().as_ptr() as *mut u8);
                for i in 0..nsl {
                    for p in t.lo[kind].get()..pos {
                        Self::rows_copy(src, i, cap, p % cap, dst, h, p % h);
                    }
                }
            }
            *buf.borrow_mut() = nb;
            capc.set(h);
        }
        if s > t.stg.borrow().length() {
            *t.stg.borrow_mut() = self.gpu.buffer(s);
            t.half.set(0);
        }
        t.next.set(pos + 64);
    }
    /// Commit one decode step. Tiered decoding can submit several command buffers per step.
    pub fn step(&self, pos: usize, logits: bool, argmax: bool) -> DecodeStep<'a> {
        let cb = self.gpu.cmd();
        if !self.tier_on() {
            self.encode_step(&cb, pos, logits, argmax);
            cb.commit();
            return DecodeStep { eng: self.eng, prior: Vec::new(), last: cb };
        }
        let t = self.lane.tier.as_ref().unwrap();
        // Rows this step overwrites go to the file first - in fact one split earlier than that (and in batches of 16), so the
        // keys around the hot ring's start are in both places. Rows older than 32 steps are final (2 steps are in flight).
        for kind in 0..2 {
            let (_, capc, _) = self.kind_bufs(kind);
            let cap = capc.get();
            let need = (pos + 1).saturating_sub(cap);
            let lo = t.lo[kind].get().max(need);
            let done = pos.saturating_sub(32);
            let kps = decode_split_kps(kind == 0, self.max_ctx);
            let want = (lo + kps).min(done).max(need);
            if t.cold[kind].get() < want {
                let upto = (want + 15).min(done).max(want);
                self.tier_write(kind, t.cold[kind].get().max(t.filed[kind].get()), upto, |p| p % cap);
                t.cold[kind].set(upto);
                t.filed[kind].set(upto.max(t.filed[kind].get()));
            }
            t.lo[kind].set(lo);
        }
        // Plan this step's file reads: per layer execution the splits older than its hot ring, packed into staging halves.
        // The layer's keys are divided into cache-fixed absolute splits exactly as without the tier; the file supplies whole
        // splits up to an absolute split boundary `b` that the hot ring also reaches, so every split sums the same keys in
        // the same order as the in-memory path and the results are bit-identical.
        let half_recs = t.stg.borrow().length() / 2 / REC;
        let (mut plan, mut execs) = (Vec::new(), Vec::new());
        let (mut round, mut room) = (0usize, half_recs);
        let mut order: Vec<usize> = (0..LOOP_START).collect();
        for pass in 0..N_PASS {
            for ip in LOOP_START..LOOP_END {
                order.push(slot_of(pass, ip));
            }
        }
        order.extend(LOOP_END..N_PHYS);
        for (exec, &slot) in order.iter().enumerate() {
            let (swa, i) = self.slot_kind[slot];
            let kind = if swa { 0 } else { 1 };
            let (w0, kps, sp_lo, nsplit) = decode_split_grid(swa, pos, self.max_ctx);
            let lo = t.lo[kind].get().max(w0);
            let b = if lo <= w0 { w0 } else { lo.div_ceil(kps) * kps };
            if b <= pos && b <= t.cold[kind].get().max(w0) && kps <= half_recs {
                let sp_end = if b > w0 { b / kps - sp_lo } else { 0 };
                let (mut c, mut sp) = (w0, 0usize);
                while sp < sp_end {
                    let next_boundary = (c / kps + 1) * kps;
                    let first_len = next_boundary - c;
                    if room < first_len {
                        round += 1;
                        room = half_recs;
                    }
                    let mut ns = 1usize;
                    let mut c1 = next_boundary;
                    while sp + ns < sp_end && (c1 - c) + kps <= room {
                        c1 += kps;
                        ns += 1;
                    }
                    plan.push(Chunk {
                        exec,
                        kind,
                        i,
                        c0: c,
                        c1,
                        round,
                        off: (half_recs - room) * REC,
                        sp0: sp,
                        ns,
                        kps,
                        rel_split: false,
                    });
                    room -= c1 - c;
                    c = c1;
                    sp += ns;
                }
                debug_assert_eq!(c, b);
                execs.push(ExecPlan { b, kps, nsplit, sp0: sp, ns: nsplit - sp, rel_split: false });
            } else {
                // (tiny hot rings in tests) no common boundary: divide the file part and the hot part separately - the same
                // keys, summed in a different grouping
                if lo > w0 && !t.unaligned.replace(true) {
                    eprintln!("[inky] --kv-disk: hot ring shorter than a split, sums are grouped differently from the in-memory path");
                }
                let spl = |nk: usize| {
                    let kps = KPS_CHUNK * nk.div_ceil(KPS_CHUNK * self.eng.split_target());
                    (kps, nk.div_ceil(kps))
                };
                let (mut c, mut sp) = (w0, 0usize);
                while c < lo {
                    if room < (lo - c).min(64) {
                        round += 1;
                        room = half_recs;
                    }
                    let n = room.min(lo - c);
                    let (kps, ns) = spl(n);
                    plan.push(Chunk {
                        exec,
                        kind,
                        i,
                        c0: c,
                        c1: c + n,
                        round,
                        off: (half_recs - room) * REC,
                        sp0: sp,
                        ns,
                        kps,
                        rel_split: true,
                    });
                    c += n;
                    sp += ns;
                    room -= n;
                }
                let (kps, ns) = spl(pos + 1 - lo);
                assert!(sp + ns <= split_scratch_slots(self.max_ctx), "too many K/V file chunks for one layer");
                execs.push(ExecPlan { b: lo, kps, nsplit: sp + ns, sp0: sp, ns, rel_split: true });
            }
        }
        *t.execs.borrow_mut() = execs;
        *t.plan.borrow_mut() = plan;
        t.loaded.set(usize::MAX);
        let mut cx = Cx { e: Enc::new(&cb), cb: Some(cb), prior: Vec::new() };
        self.encode_step_cx(&mut cx, None, pos, logits, argmax);
        let Cx { e, cb, prior } = cx;
        e.end();
        let cb = cb.unwrap();
        cb.commit();
        // the next step starts in the other staging half
        let h = t.half.get();
        t.pending.borrow_mut()[h] = Some(cb.clone());
        t.half.set(h ^ 1);
        DecodeStep { eng: self.eng, prior, last: cb }
    }
    /// make the staging round of chunk `k` of the plan available: switch halves if it is a new one and read it from the file
    fn tier_load(&self, cx: &mut Cx, k: usize) {
        let t = self.lane.tier.as_ref().unwrap();
        let plan = t.plan.borrow();
        let round = plan[k].round;
        if t.loaded.get() == round {
            return;
        }
        if round > 0 {
            // hand the commands written so far to the GPU; they keep reading the half we are leaving
            let ncb = self.gpu.cmd();
            let oe = std::mem::replace(&mut cx.e, Enc::new(&ncb));
            oe.end();
            let ocb = cx.cb.replace(ncb).unwrap();
            ocb.commit();
            let h = t.half.get();
            t.pending.borrow_mut()[h] = Some(ocb.clone());
            cx.prior.push(ocb);
            t.half.set(h ^ 1);
            self.bind(&cx.e);
        }
        // whatever last used this half must be finished before it is overwritten
        let h = t.half.get();
        let prev = t.pending.borrow_mut()[h].take();
        if let Some(cb) = prev {
            cb.waitUntilCompleted();
        }
        let stg = t.stg.borrow();
        let base = unsafe { (stg.contents().as_ptr() as *mut u8).add(h * (stg.length() / 2)) };
        let mut jobs = Vec::new();
        for c in plan.iter().filter(|c| c.round == round) {
            let mut o = c.off;
            for (off, n) in self.tier_pieces(c.kind, c.i, c.c0, c.c1) {
                jobs.push((off, n * REC, unsafe { base.add(o) }));
                o += n * REC;
            }
        }
        self.tier_read(&jobs);
        t.loaded.set(round);
    }

    /// conv state and sliding-window rings, to rerun the same decode steps
    pub fn snapshot(&self) -> (Vec<u8>, Vec<u8>) {
        let g =
            |b: &Buf| unsafe { std::slice::from_raw_parts(b.contents().as_ptr() as *const u8, b.length()).to_vec() };
        (self.get_cs(), g(&self.lane.kv_swa.borrow()))
    }
    pub fn restore(&self, s: &(Vec<u8>, Vec<u8>)) {
        let swa_dst_len = self.lane.kv_swa.borrow().length();
        let cs_dst_len = self.lane.with_cs_buf(|_, _, len| len);
        validate_snapshot_lengths(s.0.len(), cs_dst_len, s.1.len(), swa_dst_len).unwrap_or_else(|e| panic!("{e}"));
        self.set_cs(&s.0);
        unsafe {
            std::ptr::copy_nonoverlapping(
                s.1.as_ptr(),
                self.lane.kv_swa.borrow().contents().as_ptr() as *mut u8,
                swa_dst_len,
            );
        }
    }
    /// Score every far key (older than one window at context `n`) of the full-attention slots by the attention it received
    /// from a sample of the prompt's own queries, keep the best `keep` share per (slot, group) and optionally one summary
    /// key (mean of the evicted keys and values, score bias ln(count)). Returns (far keys, kept per group).
    pub fn prune_build(&self, n: usize, keep: f64, use_sum: bool, nq: usize, mode: &str) -> (usize, usize) {
        assert!(!self.kv8 && !self.kv4 && !self.tier_on() && n > EXT);
        let qc = self.qcap.borrow();
        let (qbuf, ncap) = qc.as_ref().expect("qcap_alloc + prefill first");
        let r0 = n - EXT;
        let f = ((r0 as f64 * keep).round() as usize).min(r0);
        let rows = f + 1;
        let nf = self.slot_kind.iter().filter(|k| !k.0).count();
        let bag = self.gpu.buffer(nf * 2 * NKV * rows * HD * 2);
        let lut: Vec<f32> = (0..65536u32)
            .map(|h| {
                let sg = if h & 0x8000 != 0 { -1.0f32 } else { 1.0 };
                let e = ((h >> 10) & 31) as i32;
                let m = (h & 1023) as f32;
                if e == 0 {
                    sg * m * 2f32.powi(-24)
                } else if e == 31 {
                    0.0
                } else {
                    sg * (1.0 + m / 1024.0) * 2f32.powi(e - 15)
                }
            })
            .collect();
        let f2h = |v: f32| -> u16 {
            let bits = v.to_bits();
            let sign = ((bits >> 16) & 0x8000) as u16;
            let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
            if v == 0.0 || exp <= 0 {
                sign
            } else {
                let mant = (bits >> 13) & 0x3ff;
                let rem = bits & 0x1fff;
                let mut h =
                    ((exp as u32) << 10 | mant) + if rem > 0x1000 || (rem == 0x1000 && mant & 1 == 1) { 1 } else { 0 };
                if h >= 0x7c00 {
                    h = 0x7bff;
                }
                sign | h as u16
            }
        };
        let cap = self.lane.full_cap.get();
        let (kvp, qp, bp) = (
            self.lane.kv_full.borrow().contents().as_ptr() as usize,
            qbuf.contents().as_ptr() as usize,
            bag.contents().as_ptr() as usize,
        );
        let per = ncap * (NH * HD / 2 + NH) * 4;
        // sampled query positions: spread over the context, denser at the end
        let mut qpos: Vec<usize> = (0..nq).map(|i| (n - 1) - i * (n - 1) / nq.max(1)).collect();
        qpos.dedup();
        let tasks: Vec<(usize, usize)> = (0..nf).flat_map(|fi| (0..NKV).map(move |g| (fi, g))).collect();
        let next = std::sync::atomic::AtomicUsize::new(0);
        let (lut, qpos, tasks, f2h) = (&lut, &qpos, &tasks, &f2h);
        std::thread::scope(|sc| {
            for _ in 0..8 {
                sc.spawn(|| loop {
                    let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if k >= tasks.len() {
                        break;
                    }
                    let (fi, g) = tasks[k];
                    let row = |kv: usize, j: usize| unsafe {
                        std::slice::from_raw_parts(
                            (kvp as *const u16).add(((fi * 2 + kv) * NKV + g) * cap * HD + j * HD),
                            HD,
                        )
                    };
                    let keys: Vec<f32> = (0..n).flat_map(|j| row(0, j).iter().map(|&h| lut[h as usize])).collect();
                    let mut imp = vec![0f32; n];
                    let mut sc_ = vec![0f32; n];
                    for &t in qpos.iter() {
                        for hh in 0..3 {
                            let h = g * 3 + hh;
                            let q: Vec<f32> =
                                unsafe { std::slice::from_raw_parts((qp + fi * per) as *const u16, ncap * NH * HD) }
                                    [(t * NH + h) * HD..(t * NH + h + 1) * HD]
                                    .iter()
                                    .map(|&x| lut[x as usize])
                                    .collect();
                            let sink = unsafe { *((qp + fi * per + ncap * NH * HD * 2) as *const f32).add(t * NH + h) };
                            let mut m = sink;
                            for j in 0..=t {
                                let kr = &keys[j * HD..(j + 1) * HD];
                                let mut a = [0f32; 8];
                                for c in (0..HD).step_by(8) {
                                    for u in 0..8 {
                                        a[u] += q[c + u] * kr[c + u];
                                    }
                                }
                                let s = a.iter().sum::<f32>();
                                sc_[j] = s;
                                if s > m {
                                    m = s;
                                }
                            }
                            let mut z = (sink - m).exp();
                            for sc in sc_.iter_mut().take(t + 1) {
                                *sc = (*sc - m).exp();
                                z += *sc;
                            }
                            match mode {
                                "max" => {
                                    for j in 0..=t {
                                        let p = sc_[j] / z;
                                        if p > imp[j] {
                                            imp[j] = p;
                                        }
                                    }
                                }
                                // only what a key received while it was inside one window of the query / only from further away
                                "near" => {
                                    for j in t.saturating_sub(EXT - 1)..=t {
                                        imp[j] += sc_[j] / z;
                                    }
                                }
                                "far" => {
                                    for j in 0..=t.saturating_sub(EXT) {
                                        imp[j] += sc_[j] / z;
                                    }
                                }
                                _ => {
                                    for j in 0..=t {
                                        imp[j] += sc_[j] / z;
                                    }
                                }
                            }
                        }
                    }
                    if mode == "rand" {
                        for (j, x) in imp.iter_mut().enumerate() {
                            *x = ((j as u64 * 0x9E3779B97F4A7C15 + (k as u64) * 0xD1B54A32D192ED03) >> 40) as f32;
                        }
                    }
                    let mut order: Vec<usize> = (0..r0).collect();
                    order.sort_by(|&a, &b| imp[b].partial_cmp(&imp[a]).unwrap());
                    let mut kept: Vec<usize> = order[..f].to_vec();
                    kept.sort();
                    let out = |kv: usize, r: usize| unsafe {
                        std::slice::from_raw_parts_mut(
                            (bp as *mut u16).add(((fi * 2 + kv) * NKV + g) * rows * HD + r * HD),
                            HD,
                        )
                    };
                    for kv in 0..2 {
                        for (r, &j) in kept.iter().enumerate() {
                            out(kv, r).copy_from_slice(row(kv, j));
                        }
                        let mut mean = vec![0f64; HD];
                        for &j in &order[f..] {
                            for (mm, &h) in mean.iter_mut().zip(row(kv, j)) {
                                *mm += lut[h as usize] as f64;
                            }
                        }
                        let cnt = (r0 - f).max(1) as f64;
                        for (o, mm) in out(kv, f).iter_mut().zip(&mean) {
                            *o = f2h((*mm / cnt) as f32);
                        }
                    }
                });
            }
        });
        drop(qc);
        *self.lane.prune.borrow_mut() =
            Some(Prune { bag, rows, r0, lastbias: ((r0 - f).max(1) as f32).ln(), use_sum: use_sum && r0 > f });
        (r0, f)
    }
    /// dev: how peaked is full attention? After a prefill of `n` tokens (tail mode off) the arena still holds the last layer's
    /// prepared queries. For the last `nq` query tokens and every head: how many of its keys score within `margin` logits of
    /// the best one (keys further down contribute less than e^-margin of it). Relative bias is ignored (it only exists within
    /// 1024 tokens). Returns per margin the mean fraction of keys that are within it, and the worst head's fraction.
    pub fn kv_screen(&self, n: usize, nq: usize, margins: &[f32]) -> Vec<(f32, f64, f64)> {
        assert!(!self.kv8 && !self.kv4, "this dev tool reads the fp16 cache");
        let b = self.ba.get();
        let slot = N_PHYS - 1;
        assert!(!self.slot_kind[slot].0, "last layer is expected to be a full-attention layer");
        let (kb, _, cap) = self.kv_slot(slot);
        let h2f = |h: u16| -> f32 {
            let sg = if h & 0x8000 != 0 { -1.0f32 } else { 1.0 };
            let e = ((h >> 10) & 31) as i32;
            let m = (h & 1023) as f32;
            if e == 0 {
                sg * m * 2f32.powi(-24)
            } else {
                sg * (1.0 + m / 1024.0) * 2f32.powi(e - 15)
            }
        };
        let kv = self.lane.kv_full.borrow();
        let kp = kv.contents().as_ptr() as *const u16;
        let act = self.act.borrow();
        let qp = unsafe { (act.contents().as_ptr() as *const u16).add(b.qp as usize * 2) };
        let sink = unsafe { (act.contents().as_ptr() as *const f32).add(b.sink as usize) };
        let mut within = vec![(0.0f64, 0.0f64); margins.len()];
        let mut cnt = 0usize;
        for g in 0..NKV {
            // keys of this group as f32
            let keys: Vec<f32> =
                (0..n * HD).map(|i| h2f(unsafe { *kp.add(kb as usize + g * cap as usize * HD + i) })).collect();
            for t in n - nq..n {
                for hh in 0..3 {
                    let h = g * 3 + hh;
                    let q: Vec<f32> = (0..HD).map(|d| h2f(unsafe { *qp.add((t * NH + h) * HD + d) })).collect();
                    let sc: Vec<f32> = (0..=t)
                        .map(|j| {
                            let k = &keys[j * HD..(j + 1) * HD];
                            q.iter().zip(k).map(|(a, c)| a * c).sum::<f32>()
                        })
                        .collect();
                    let m = sc.iter().cloned().fold(unsafe { *sink.add(t * NH + h) }, f32::max);
                    for (i, &mg) in margins.iter().enumerate() {
                        let f = sc.iter().filter(|&&x| x > m - mg).count() as f64 / sc.len() as f64;
                        within[i].0 += f;
                        within[i].1 = within[i].1.max(f);
                    }
                    cnt += 1;
                }
            }
        }
        margins.iter().zip(within).map(|(&m, (s, w))| (m, s / cnt as f64, w)).collect()
    }
    /// dev: what would storing the cache at `bits` per value cost in accuracy? Rounds the keys and values of positions
    /// [from, to) in place to a per-vector linear grid (the storage stays fp16; nothing gets smaller). kbits / vbits = 0: untouched.
    pub fn kv_quant_sim(&self, from: usize, to: usize, kbits: u32, vbits: u32) {
        assert!(!self.kv8 && !self.kv4, "this dev tool reads the fp16 cache");
        let h2f = |h: u16| -> f32 {
            let sg = if h & 0x8000 != 0 { -1.0f32 } else { 1.0 };
            let e = ((h >> 10) & 31) as i32;
            let m = (h & 1023) as f32;
            if e == 0 {
                sg * m * 2f32.powi(-24)
            } else {
                sg * (1.0 + m / 1024.0) * 2f32.powi(e - 15)
            }
        };
        let f2h = |v: f32| -> u16 {
            let bits = v.to_bits();
            let sign = ((bits >> 16) & 0x8000) as u16;
            let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
            if v == 0.0 || exp <= 0 {
                sign
            } else {
                let mant = (bits >> 13) & 0x3ff;
                let rem = bits & 0x1fff;
                let mut h =
                    ((exp as u32) << 10 | mant) + if rem > 0x1000 || (rem == 0x1000 && mant & 1 == 1) { 1 } else { 0 };
                if h >= 0x7c00 {
                    h = 0x7bff;
                }
                sign | h as u16
            }
        };
        for slot in 0..N_SLOT {
            let (is_swa, _) = self.slot_kind[slot];
            let (kb, vb, cap) = self.kv_slot(slot);
            let buf = if is_swa { self.lane.kv_swa.borrow() } else { self.lane.kv_full.borrow() };
            let base = buf.contents().as_ptr() as *mut u16;
            for (b, bits) in [(kb, kbits), (vb, vbits)] {
                if bits == 0 {
                    continue;
                }
                let lv = ((1u32 << (bits - 1)) - 1) as f32;
                for g in 0..NKV {
                    for pos in from.max(if is_swa { to.saturating_sub(EXT) } else { 0 })..to {
                        let idx = if is_swa { pos % cap as usize } else { pos };
                        let row = unsafe {
                            std::slice::from_raw_parts_mut(base.add(b as usize + (g * cap as usize + idx) * HD), HD)
                        };
                        let v: Vec<f32> = row.iter().map(|&h| h2f(h)).collect();
                        if bits >= 100 {
                            // floating formats: 100 + m = round every value to m mantissa bits; 200 + m = the same with a 3-bit exponent
                            // (binades [0.25, 32), fixed step 2^-(m+2) below)
                            let (m, lim) = ((bits % 100) as i32, bits >= 200);
                            for (r, &x) in row.iter_mut().zip(&v) {
                                if x == 0.0 {
                                    continue;
                                }
                                let mut e = x.abs().log2().floor() as i32;
                                if lim {
                                    e = e.clamp(-2, 4);
                                }
                                let q = 2f32.powi(e - m);
                                let mut y = (x / q).round() * q;
                                if lim {
                                    y = y.clamp(-(2f32.powi(5) - q), 2f32.powi(5) - q);
                                }
                                *r = f2h(y);
                            }
                            continue;
                        }
                        let mx = v.iter().fold(0f32, |a, x| a.max(x.abs()));
                        if mx == 0.0 {
                            continue;
                        }
                        for (r, x) in row.iter_mut().zip(&v) {
                            *r = f2h((x / mx * lv).round() * mx / lv);
                        }
                    }
                }
            }
        }
    }
    /// dev: raw bytes of the K/V cache holding real keys after `n` positions: (sliding-window rings, full-attention rows)
    pub fn kv_dump(&self, n: usize) -> (Vec<u8>, Vec<u8>) {
        assert!(!self.kv8 && !self.kv4, "this dev tool reads the fp16 cache");
        let (mut swa, mut full) = (Vec::new(), Vec::new());
        for slot in 0..N_SLOT {
            let (is_swa, _) = self.slot_kind[slot];
            let (kb, vb, cap) = self.kv_slot(slot);
            let buf = if is_swa { self.lane.kv_swa.borrow() } else { self.lane.kv_full.borrow() };
            let base = buf.contents().as_ptr() as *const u8;
            let rows = if is_swa { n.min(EXT) } else { n };
            for b in [kb, vb] {
                for g in 0..NKV {
                    let sl = unsafe {
                        std::slice::from_raw_parts(base.add((b as usize + g * cap as usize * HD) * 2), rows * HD * 2)
                    };
                    if is_swa {
                        swa.extend_from_slice(sl);
                    } else {
                        full.extend_from_slice(sl);
                    }
                }
            }
        }
        (swa, full)
    }

    /// Copy `[p0 .. p0 + count)` (`count <= 64`) of a Layer 2 lane's full-attention K/V rows into
    /// `dst_page` in exact Layer 3 `BlockKind::Full` slot layout (`[pass: 0..8][plane: 0..2][head: 0..8][ib: 0..64][HD * kvb]`).
    pub fn extract_full_page_into(&self, p0: usize, count: usize, dst_page: &mut [u8]) {
        assert!(!self.lane.use_blocks.get(), "extract_full_page_into requires a Layer 2 lane");
        assert!(count <= crate::blocks::BLOCK, "count {count} exceeds BLOCK");
        let row = self.kv_row_bytes;
        let head_step = crate::blocks::BLOCK * row;
        let plane_step = NKV * head_step;
        let pass_step = 2 * plane_step;
        assert_eq!(dst_page.len(), crate::blocks::FULL_PASSES * pass_step);
        dst_page.fill(0);
        if count == 0 {
            return;
        }
        let cap = self.lane.full_cap.get();
        assert!(p0 + count <= cap, "full-attention slice [{p0}..{}) exceeds full_cap {cap}", p0 + count);
        let buf = self.lane.kv_full.borrow();
        let base = buf.contents().as_ptr() as *const u8;
        let copy_bytes = count * row;
        for slot in 0..N_SLOT {
            let (is_swa, pass_idx) = self.slot_kind[slot];
            if is_swa {
                continue;
            }
            let k0 = pass_idx * 2 * NKV * cap * row;
            for plane in 0..2 {
                let b0 = k0 + plane * NKV * cap * row;
                for g in 0..NKV {
                    let src_off = b0 + (g * cap + p0) * row;
                    let dst_off = pass_idx * pass_step + plane * plane_step + g * head_step;
                    let src = unsafe { std::slice::from_raw_parts(base.add(src_off), copy_bytes) };
                    dst_page[dst_off..dst_off + copy_bytes].copy_from_slice(src);
                }
            }
        }
    }

    /// Copy `[p0 .. p0 + count)` (`count <= 64`) of a Layer 3 blocked lane's full-attention K/V rows into
    /// `dst_page` in exact `BlockKind::Full` slot layout (`[pass: 0..8][plane: 0..2][head: 0..8][ib: 0..64][row_bytes]`),
    /// supporting both block-aligned (`p0 % 64 == 0`) and prefix-offset (`p0 % 64 != 0`) cartridge spans.
    pub fn extract_full_page_from_blocked_into(&self, p0: usize, count: usize, dst_page: &mut [u8]) {
        use crate::blocks::{BlockIndex, BlockKind, BLOCK, FULL_PASSES};
        assert!(self.lane.use_blocks.get(), "extract_full_page_from_blocked_into requires a Layer 3 blocked lane");
        assert!(count <= BLOCK, "count {count} exceeds BLOCK");
        let row = self.kv_row_bytes;
        let head_step = BLOCK * row;
        let plane_step = NKV * head_step;
        let pass_step = 2 * plane_step;
        assert_eq!(dst_page.len(), FULL_PASSES * pass_step);
        dst_page.fill(0);
        if count == 0 {
            return;
        }
        let bt = self.lane.block_table.borrow();
        let pools = self.block_pool.borrow();
        let blk0 = p0 / BLOCK;
        let ib0 = p0 % BLOCK;
        let len0 = count.min(BLOCK - ib0);
        let segs: [(usize, usize, usize, usize); 2] = [
            (blk0, ib0, 0, len0),
            (blk0 + 1, 0, len0, count - len0),
        ];
        for (blk, src_ib, dst_ib, seg_len) in segs {
            if seg_len == 0 {
                continue;
            }
            let entry = bt
                .get(BlockKind::Full, BlockIndex::new(blk as u32))
                .expect("valid Full block index")
                .unwrap_or_else(|| panic!("unmapped Full block {blk} at slice [{p0}..{})", p0 + count));
            let src_slot = pools.full.slot_bytes(entry.slot()).expect("valid Full pool slot");
            if src_ib == 0 && dst_ib == 0 && seg_len == BLOCK {
                dst_page.copy_from_slice(src_slot);
                continue;
            }
            for pass_idx in 0..FULL_PASSES {
                for plane in 0..2 {
                    for g in 0..NKV {
                        let base_off = pass_idx * pass_step + plane * plane_step + g * head_step;
                        let s0 = base_off + src_ib * row;
                        let d0 = base_off + dst_ib * row;
                        let nbytes = seg_len * row;
                        dst_page[d0..d0 + nbytes].copy_from_slice(&src_slot[s0..s0 + nbytes]);
                    }
                }
            }
        }
    }

    /// a copy of this lane's convolution rows (its recurrent state at the current position)
    pub fn get_cs(&self) -> Vec<u8> {
        self.lane.with_cs_buf(|b, off, len| unsafe {
            std::slice::from_raw_parts((b.contents().as_ptr() as *const u8).add(off), len).to_vec()
        })
    }
    /// put back convolution rows `get_cs` copied. Nothing may be in flight on the GPU.
    pub fn set_cs(&self, v: &[u8]) {
        self.lane.with_cs_buf(|b, off, len| {
            assert_eq!(v.len(), len);
            unsafe {
                std::ptr::copy_nonoverlapping(v.as_ptr(), (b.contents().as_ptr() as *mut u8).add(off), len);
            }
        });
    }
    pub fn reset(&self) {
        self.tier_reset();
        {
            let mut st = self.lane.full_sketch_valid.borrow_mut();
            st.epoch = st.epoch.wrapping_add(1);
            st.committed_valid.fill(0);
            st.encoded_valid.fill(0);
        }
        self.lane.with_cs_buf(|b, off, len| unsafe {
            std::ptr::write_bytes((b.contents().as_ptr() as *mut u8).add(off), 0, len);
        });
    }

    pub fn set_tokens(&self, start: usize, toks: &[u32]) {
        self.try_set_tokens(start, toks).unwrap_or_else(|err| panic!("{err}"));
    }
    pub fn try_set_tokens(&self, start: usize, toks: &[u32]) -> Result<(), String> {
        let capacity = self.max_ctx.min(self.lane.toks.length() / size_of::<u32>());
        // The embedding kernel reads signed token IDs.
        let limit = self.n_vocab.min(self.tok_embd.rows as usize).min(i32::MAX as usize + 1);
        validate_token_write(start, toks, capacity, limit)?;
        let p = self.lane.toks.contents().as_ptr().cast::<u32>();
        unsafe {
            std::ptr::copy_nonoverlapping(toks.as_ptr(), p.add(start), toks.len());
        }
        Ok(())
    }
    pub fn token_at(&self, i: usize) -> u32 {
        checked_byte_end(i, 1, std::mem::size_of::<i32>(), self.lane.toks.length(), "Run::token_at")
            .unwrap_or_else(|err| panic!("{err}"));
        unsafe { *(self.lane.toks.contents().as_ptr() as *const i32).add(i) as u32 }
    }
    /// Read a checked GPU sample after its command buffer completed.
    pub fn sampled_token_at(&self, pos: usize) -> Result<u32, &'static str> {
        let tok = self.token_at(pos);
        if tok == u32::MAX {
            Err("model returned invalid sampling logits")
        } else {
            Ok(tok)
        }
    }
    /// Encode one full decode step for token at `pos` (input token read from toks[pos]).
    /// If `logits` is set, also computes lm_head and writes argmax to toks[pos+1].
    pub fn encode_step(&self, cb: &CmdBuf, pos: usize, logits: bool, argmax: bool) {
        assert!(!self.tier_on(), "with the disk tier a step spans several command buffers: use step()");
        assert!(pos < self.kv_capacity(), "K/V capacity: call reserve() first");
        let mut cx = Cx { e: Enc::new(cb), cb: None, prior: Vec::new() };
        self.encode_step_cx(&mut cx, Some(cb), pos, logits, argmax);
        cx.e.end();
    }
    fn encode_step_cx(&self, cx: &mut Cx, stage_cb: Option<&CmdBuf>, pos: usize, logits: bool, argmax: bool) {
        assert!(!self.batched_only(), "packed weights have no single-stream kernels: decode through encode_decode");
        self.flush_completed_sketch_updates();
        self.guided_logit_rows.set(0);
        let omega = self.loopcd_omega.get();
        let run_loopcd = logits && omega > 0.0;
        assert!(!run_loopcd || !self.tier_on(), "--loopcd cannot be combined with --kv-disk");
        let e = &cx.e;
        self.bind(e);
        let ar = self.ar_at();
        let sp_plan_step = self.sparse_plan_at(pos);
        if !sp_plan_step.passthrough {
            assert!(!self.tier_on(), "--sparse-topk cannot be combined with --kv-disk");
            let mut l2_updates: Vec<L2SketchUpd> = Vec::new();
            let (_, cur_blk_valid) = self.catch_up_l2_sketch(e, self.lane, pos, &mut l2_updates);
            let cur_blk = pos / crate::blocks::BLOCK;
            let ib = pos & (crate::blocks::BLOCK - 1);
            let next_valid = crate::blocks::advance_contiguous_sketch_valid_len(cur_blk_valid, ib);
            if next_valid > cur_blk_valid {
                let sb_start = ((ib / crate::blocks::WHT2_SUB_TOKS) * crate::blocks::WHT2_SUB_TOKS) as u8;
                let mut st = self.lane.full_sketch_valid.borrow_mut();
                let epoch = st.epoch;
                if cur_blk < st.encoded_valid.len() && next_valid > st.encoded_valid[cur_blk] {
                    st.encoded_valid[cur_blk] = next_valid;
                }
                drop(st);
                l2_updates.push((
                    Rc::downgrade(&self.lane.full_sketch_valid),
                    epoch,
                    cur_blk,
                    sb_start,
                    next_valid,
                ));
            }
            if let Some(cb) = stage_cb {
                self.stage_pending_sketch_batch(cb, Vec::new(), l2_updates);
            }
            let task = SparseDecTask {
                span_idx: 0,
                pos: pos as u32,
                bt_full_base: 0,
                anchor_blks: sp_plan_step.anchor_blocks as u32,
                far_start_blk: sp_plan_step.far_start_blk as u32,
                n_far_blks: sp_plan_step.n_far_blocks as u32,
                recent_start_blk: sp_plan_step.recent_start_blk as u32,
                total_blks: sp_plan_step.total_blocks as u32,
                top_k: sp_plan_step.top_k as u32,
                total_sel_blks: sp_plan_step.total_sel_blocks as u32,
                blks_per_split: sp_plan_step.blks_per_split as u32,
                nsplit: sp_plan_step.nsplit as u32,
                sel_out_base: 0,
                qp_off: ar.q,
                rp_off: ar.rel,
                sink_off: ar.sink,
                kv_cur_off: ar.act,
                part_off: ar.part,
                kv_cap: self.lane.full_cap.get() as u32,
                flags: 2,
            };
            let pass_sel_stride = NKV * sp_plan_step.total_sel_blocks;
            let sel_u32_base = L2_SPARSE_SEL_BASE;
            let need_u32 = sel_u32_base + crate::blocks::FULL_PASSES * pass_sel_stride;
            let (task_u32_off, sbuf) = self.take_l2_sparse_task_slot(stage_cb, need_u32);
            unsafe {
                *((sbuf.contents().as_ptr() as *mut u32).add(task_u32_off) as *mut SparseDecTask) = task;
            }
            self.l2_sparse_task_off.set(task_u32_off as u32);
            self.last_sparse_meta.set((1, pass_sel_stride, sel_u32_base));
                self.sparse_prefill.count_decode_tasks(1);
            *self.last_sparse_task_blks.borrow_mut() = vec![(0, sp_plan_step.total_sel_blocks)];
            self.bind_kv(e, true);
        }
        // embedding -> vec 0 (x0)
        let ea = EmbedArgs {
            emb_lo: self.tok_embd.off as u32,
            emb_hi: (self.tok_embd.off >> 32) as u32,
            row_bytes: self.tok_embd.row_bytes,
            norm_off: self.tok_norm,
            out0: self.v(0),
            out1: self.v(0),
            tok_index: pos as u32,
            eps: self.eps,
        };
        self.go(e, C_EMBED, "k_embed", &ea, (1, 1, 1), 256);

        self.done.set(0);
        let mut va = VecAlloc { next: 1, n: N_VEC };
        let mut blocks: Vec<usize> = Vec::new();
        let mut cur = 0usize;
        for ip in 0..LOOP_START {
            cur = self.layer_ex(cx, pos, ip, ip, cur, &mut blocks, None, &mut va, &[], false);
        }
        let prelude = cur;
        let prelude_blocks = blocks.clone();
        let mut bank = (0usize, 0usize);
        let mut lg_weak_buf: Option<Buf> = None;
        for pass in 0..N_PASS {
            if pass > 0 {
                cur = prelude;
                blocks = prelude_blocks.clone();
            }
            let msg = if pass > 0 { Some(bank) } else { None };
            let pinned: Vec<usize> = {
                let mut p = vec![prelude];
                if pass > 0 {
                    p.push(bank.0);
                    p.push(bank.1);
                }
                p
            };
            for ip in LOOP_START..LOOP_END {
                cur = self.layer_ex(cx, pos, slot_of(pass, ip), ip, cur, &mut blocks, msg, &mut va, &pinned, false);
            }
            bank = (*blocks.get(prelude_blocks.len() + 1).unwrap_or(&0), cur);
            self.hidden_loop_boundary(&cx.e, pass, [self.v(bank.0), self.v(bank.1)],
                [self.v(N_VEC), self.v(N_VEC + 1)], 1);
            if pass == 0 && run_loopcd {
                // Exact dry-state weak reference pass (z_1) immediately after pass 0, while CS[18..24] and
                // KV[18..24] still hold the untouched pos - 1 state.
                let mut cur_w = cur;
                let mut blocks_w = blocks.clone();
                let pinned_w = [prelude, bank.0, bank.1];
                for ip in LOOP_END..N_PHYS {
                    cur_w = self.layer_ex(cx, pos, ip, ip, cur_w, &mut blocks_w, None, &mut va, &pinned_w, true);
                }
                let e = &cx.e;
                let mut st_w = blocks_w.clone();
                st_w.push(cur_w);
                let j = self.mix_job(&st_w, self.output_res_query as i32, 1, &[ar.fout], &[self.output_norm as i32]);
                self.mix(e, C_OMIX, &[j]);
                self.mv(e, C_LMHEAD, &[Engine::seg(&self.output, ar.fout, ar.logits)]);
                let weak_buf = self.expect_lg_weak(1);
                let n_words = self.vocab_pad();
                let dc = DevCopyArgs { src: ar.logits, dst: 0, n: n_words as u32, pad: 0 };
                e.buf(&weak_buf, 0, 3);
                self.go(e, C_LMHEAD, "k_devcopy", &dc, (n_words.div_ceil(1024), 1, 1), 1024);
                self.bind_kv(e, true);
                lg_weak_buf = Some(weak_buf);
            }
        }
        for ip in LOOP_END..N_PHYS {
            cur = self.layer_ex(cx, pos, ip, ip, cur, &mut blocks, None, &mut va, &[], false);
        }

        let e = &cx.e;
        if logits {
            let mut st = blocks.clone();
            st.push(cur);
            let j = self.mix_job(&st, self.output_res_query as i32, 1, &[ar.fout], &[self.output_norm as i32]);
            self.mix(e, C_OMIX, &[j]);
            self.mv(e, C_LMHEAD, &[Engine::seg(&self.output, ar.fout, ar.logits)]);
            if let Some(weak_buf) = lg_weak_buf.as_ref() {
                let la = LoopCdArgs {
                    logits_off: ar.logits,
                    n: self.n_vocab as u32,
                    stride: self.vocab_pad() as u32,
                    raw_top2: raw_top2(),
                    softcap: self.softcap,
                    pad1: 0,
                    pad2: 0,
                    pad3: 0,
                };
                let omegas = [omega];
                e.bytes_slice(&omegas, 8);
                e.buf(weak_buf, 0, 9);
                self.dispatch_loopcd_blend(e, &la, 1);
                self.guided_logit_rows.set(1);
            }
        }
        if logits && argmax {
            let nparts = 128u32;
            let am = ArgmaxArgs {
                logits_off: ar.logits,
                n: self.n_vocab as u32,
                part_off: ar.amax,
                nparts,
                out_index: pos as u32 + 1,
                checked: 0,
                never_tok: self.never_tok.get(),
                pad: 0,
            };
            self.go(e, C_ARGMAX, "k_argmax1", &am, (nparts as usize, 1, 1), 1024);
            self.go(e, C_ARGMAX, "k_argmax2", &am, (1, 1, 1), 32);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn layer(
        &self,
        cx: &mut Cx,
        pos: usize,
        slot: usize,
        ip: usize,
        cur: usize,
        blocks: &mut Vec<usize>,
        msg: Option<(usize, usize)>,
        va: &mut VecAlloc,
        pinned: &[usize],
    ) -> usize {
        self.layer_ex(cx, pos, slot, ip, cur, blocks, msg, va, pinned, false)
    }

    #[allow(clippy::too_many_arguments)]
    fn layer_ex(
        &self,
        cx: &mut Cx,
        pos: usize,
        slot: usize,
        ip: usize,
        cur: usize,
        blocks: &mut Vec<usize>,
        msg: Option<(usize, usize)>,
        va: &mut VecAlloc,
        pinned: &[usize],
        dry_state: bool,
    ) -> usize {
        assert!(
            self.lora.is_empty(),
            "INK_LORA applies on the batched span path (encode_spans / encode_decode / verify); the single-stream path has no LoRA"
        );
        if !dry_state {
            if self.done.get() >= self.stop.get() {
                return cur;
            }
            self.done.set(self.done.get() + 1);
        }
        let e = &cx.e;
        let l = &self.layers[ip];
        let ar = self.ar_at();
        let ctl = msg.map(|_| &self.loops[ip - LOOP_START]);
        let cs_slot = (slot * NCH * 3) as u32;

        // ---- attention inputs: depth mix (+ loop control) -> normalized q/k/v inputs
        let norms: [i32; 3] = if l.swa { [l.attn_norm; 3] } else { [l.q_inp_norm, l.k_inp_norm, l.v_inp_norm] };
        let mut st = blocks.clone();
        st.push(cur);
        let nq = if l.attn_res_query >= 0 { l.n_attn_q } else { 1 };
        let xin: [u32; 3];
        if let Some(lw) = ctl {
            let (b0, b1) = msg.unwrap();
            // raw mixed inputs u_j -> inp[j]; RMSNorm'd copies -> cat[j][0:E]; messages m_j -> msg[j], normalized -> cat[j][E:2E]
            let mut ja = self.mix_job(&st, l.attn_res_query, nq, &ar.inp[..nq as usize], &[]);
            if l.swa {
                ja.ncopy[0] = [ar.cat[0] as i32, ar.cat[1] as i32, ar.cat[2] as i32];
            } else {
                for j in 0..3 {
                    ja.ncopy[j][0] = ar.cat[j] as i32;
                }
            }
            let mut jm = self.mix_job(&[b0, b1], lw.msg_query as i32, 4, &ar.msg, &[]);
            for j in 0..4 {
                jm.ncopy[j][0] = (ar.cat[j] + E as u32) as i32;
            }
            self.mix(e, C_MIXA, &[ja, jm]);
            let mut cj = Vec::new();
            for (j, &norm_w) in norms.iter().enumerate() {
                let u = if l.swa { ar.inp[0] } else { ar.inp[j] };
                cj.push(CtrlJob {
                    u_off: u,
                    m_off: ar.msg[j],
                    d_off: lw.down[j],
                    out_off: ar.ctrlg[j],
                    gain_off: lw.gain[j],
                    forget_off: lw.forget[j],
                    res_out: ar.cin[j],
                    ss_off: ar.ssp[j],
                    norm_w,
                    ctr: 8 + j as u32,
                });
            }
            self.ctrl_dec(e, &cj);
            xin = ar.cin;
        } else {
            let nn: Vec<i32> = if l.swa { vec![l.attn_norm] } else { norms.to_vec() };
            self.mix(e, C_MIXA, &[self.mix_job(&st, l.attn_res_query, nq, &ar.inp[..nq as usize], &nn)]);
            xin = if l.swa { [ar.inp[0]; 3] } else { [ar.inp[0], ar.inp[1], ar.inp[2]] };
        }
        // ---- fused projections (one dispatch)
        let mut segs = vec![
            Engine::seg(&l.wq, xin[0], ar.q),
            Engine::seg(&l.wgate, xin[0], ar.gate),
            Engine::seg(&l.wrel, xin[0], ar.rel),
            Engine::seg(&l.wsink, xin[0], ar.sink),
            Engine::seg(&l.wk, xin[1], ar.k),
            Engine::seg(&l.wv, xin[2], ar.v),
        ];
        if let (Some(kp), Some(vp)) = (&l.kconvp, &l.vconvp) {
            segs.push(Engine::seg(kp, xin[1], ar.kdyn));
            segs.push(Engine::seg(vp, xin[2], ar.vdyn));
        }
        self.mv(e, C_QKV, &segs);
        // ---- attention (split-K) with the split combine + output gate fused into the last split per kv group
        let (kb, vb, kcap) = self.kv_slot(slot);
        let tau = if l.swa { 1.0 } else { 1.0 + self.log_alpha * (((pos + 1) as f32 / self.log_floor).max(1.0)).ln() };
        let slot_bits = if self.kv4 { (slot as u32) << 8 } else { 0 };
        let base = AttnArgs {
            pos: pos as u32,
            cap: kcap,
            k_base: kb,
            v_base: vb,
            cs_off: cs_slot,
            q_off: ar.q,
            k_off: ar.k,
            v_off: ar.v,
            r_off: ar.rel,
            sink_off: ar.sink,
            kdyn_off: if l.swa { -1 } else { ar.kdyn as i32 },
            vdyn_off: if l.swa { -1 } else { ar.vdyn as i32 },
            part_off: ar.part,
            kconv_w: l.k_conv,
            vconv_w: l.v_conv,
            qclip_w: l.q_clip,
            relclip_w: l.rel_clip,
            relbias_w: l.rel_bias,
            tau,
            ctr: 0,
            gate_off: ar.gate,
            out_off: ar.attn_g,
            gstr: if self.kv4 { kcap } else { kcap * HD as u32 },
            istr: if self.kv4 { 1 } else { HD as u32 },
            ..Default::default()
        };
        let nsplit;
        if self.tier_on() {
            // disk tier: the keys older than the hot ring come from the file (staged in chunks, each its own dispatch writing
            // its share of the split partials); the hot ring is one more dispatch and also stores this token's K/V
            let t = self.lane.tier.as_ref().unwrap();
            let exec = self.done.get() - 1;
            let x = t.execs.borrow()[exec];
            let chunks: Vec<(usize, Chunk)> =
                t.plan.borrow().iter().cloned().enumerate().filter(|(_, c)| c.exec == exec).collect();
            for (k, c) in chunks {
                self.tier_load(cx, k);
                let e = &cx.e;
                let off = ((t.half.get() * (t.stg.borrow().length() / 2) + c.off) / 2) as u32; // in fp16 elements
                let a = AttnArgs {
                    nkeys: (c.c1 - c.c0) as u32,
                    first_pos: c.c0 as u32,
                    ring: 0,
                    idx0: c.c0 as u32,
                    k_base: off,
                    v_base: off + (NKV * HD) as u32,
                    gstr: HD as u32,
                    istr: (2 * NKV * HD) as u32,
                    kps: c.kps as u32,
                    nsplit: x.nsplit as u32,
                    sp0: c.sp0 as u32,
                    noown: 1,
                    pad: 1 | if c.rel_split { 4 } else { 0 } | slot_bits,
                    ..base
                };
                e.buf(&t.stg.borrow(), 0, 3);
                self.go(e, C_ATTN, "k_attn", &a, (c.ns, NKV, 1), 128);
            }
            let e = &cx.e;
            let a = AttnArgs {
                nkeys: (pos + 1 - x.b) as u32,
                first_pos: x.b as u32,
                ring: 1,
                kps: x.kps as u32,
                nsplit: x.nsplit as u32,
                sp0: x.sp0 as u32,
                pad: 1 | if x.rel_split { 4 } else { 0 } | slot_bits,
                ..base
            };
            self.bind_kv(e, l.swa);
            self.go(e, C_ATTN, "k_attn", &a, (x.ns, NKV, 1), 128);
            let total = x.nsplit;
            nsplit = total;
        } else if let (false, Some(pr)) = (l.swa, self.lane.prune.borrow().as_ref()) {
            // dev: far keys from the selection, recent keys from the cache
            let fi = self.slot_kind[slot].1;
            let spl = |nk: usize| {
                let kps = KPS_CHUNK * nk.div_ceil(KPS_CHUNK * self.eng.split_target());
                (kps, nk.div_ceil(kps))
            };
            let nb = if pr.use_sum { pr.rows } else { pr.rows - 1 };
            let ((k1, n1), (k2, n2)) = (if nb > 0 { spl(nb) } else { (32, 0) }, spl(pos + 1 - pr.r0));
            if nb > 0 {
                let kb2 = (fi * 2 * NKV * pr.rows * HD) as u32;
                let a = AttnArgs {
                    nkeys: nb as u32,
                    first_pos: 0,
                    ring: 0,
                    cap: pr.rows as u32,
                    k_base: kb2,
                    v_base: kb2 + (NKV * pr.rows * HD) as u32,
                    gstr: (pr.rows * HD) as u32,
                    kps: k1 as u32,
                    nsplit: (n1 + n2) as u32,
                    sp0: 0,
                    noown: 1,
                    pad: 1 | 4 | slot_bits,
                    lastbias: if pr.use_sum { pr.lastbias } else { 0.0 },
                    ..base
                };
                e.buf(&pr.bag, 0, 3);
                self.go(e, C_ATTN, "k_attn", &a, (n1, NKV, 1), 128);
            }
            let a = AttnArgs {
                nkeys: (pos + 1 - pr.r0) as u32,
                first_pos: pr.r0 as u32,
                ring: 0,
                kps: k2 as u32,
                nsplit: (n1 + n2) as u32,
                sp0: n1 as u32,
                pad: 1 | 4 | ((dry_state as u32) << 1) | slot_bits,
                ..base
            };
            self.bind_kv(e, false);
            self.go(e, C_ATTN, "k_attn", &a, (n2, NKV, 1), 128);
            nsplit = n1 + n2;
        } else if !l.swa && !self.sparse_plan_at(pos).passthrough {
            let sp_plan = self.sparse_plan_at(pos);
            self.bind_kv(e, false);
            let pass_idx = self.slot_kind[slot].1 as u32;
            let sk_buf = self.lane.full_sketch.borrow().as_ref().expect("Layer 2 full_sketch missing").clone();
            let sbuf = self.sparse_buf.borrow().as_ref().expect("sparse_buf missing").clone();
            e.buf(&sk_buf, 0, 13);
            e.buf(&sbuf, 0, 14);
            e.buf(&self.ctr, 0, 8);
            e.buf(&self.ctr, 0, 10);
            e.buf(&self.ctr, 0, 11);
            e.buf(&self.ctr, 0, 12);
            let ka_l2 = KvPrepL2DecArgs {
                pos: pos as u32,
                cap: kcap,
                k_base: kb,
                v_base: vb,
                cs_off: cs_slot,
                q_off: ar.q,
                k_off: ar.k,
                v_off: ar.v,
                r_off: ar.rel,
                qp_off: ar.q,
                rp_off: ar.rel,
                kv_cur_off: ar.act,
                kdyn_off: ar.kdyn as i32,
                vdyn_off: ar.vdyn as i32,
                kconv_w: l.k_conv,
                vconv_w: l.v_conv,
                qclip_w: l.q_clip,
                relclip_w: l.rel_clip,
                pass_idx,
                flags: ((dry_state as u32) << 1) | (((!dry_state) as u32) << 2) | slot_bits,
                tau,
                log_alpha: self.log_alpha,
                log_floor: self.log_floor,
                sink_off: if self.kv4 { ar.sink } else { 0 },
            };
            self.go(e, C_KVPREP, "k_kvprep_l2_dec", &ka_l2, (NKV, 1, 1), 128);
            let pass_sel_stride = (NKV * sp_plan.total_sel_blocks) as u32;
            let sa_l2 = ScoreFullSketchArgs {
                pass_idx,
                slots_per_slab: 1,
                n_tasks: 1,
                is_paged: 0,
                tasks_u32_off: self.l2_sparse_task_off.get(),
                sel_u32_base: L2_SPARSE_SEL_BASE as u32,
                pass_sel_stride,
                pad0: 0,
            };
            self.go(
                e,
                C_KVPREP,
                self.sparse_scorer_kernel(sp_plan.total_blocks),
                &sa_l2,
                (NKV, 1, 1),
                256,
            );
            let aa_l2 = AttnSparseDecArgs {
                pass_idx,
                n_tasks: 1,
                is_paged: 0,
                relbias_w: l.rel_bias,
                tasks_u32_off: self.l2_sparse_task_off.get(),
                sel_u32_base: L2_SPARSE_SEL_BASE as u32,
                pass_sel_stride,
                pad0: 1,
            };
            self.go(e, C_ATTN, "k_attn_sparse_dec", &aa_l2, (sp_plan.nsplit, NKV, 1), 128);
            nsplit = sp_plan.nsplit;
        } else if !l.swa && self.full_attn_budget().is_some_and(|b| pos + 1 > b) {
            self.bind_kv(e, false);
            let fp = full_attn_decode_plan(pos, self.max_ctx, self.full_attn_budget());
            let (recent_kps, recent_splits, rel_flag) = full_attn_layer2_recent_splits(pos, self.max_ctx, fp);
            let total_splits = 1 + recent_splits;
            let a_sink = AttnArgs {
                nkeys: FULL_ATTN_SINK as u32, first_pos: 0, ring: 0, kps: FULL_ATTN_SINK as u32,
                nsplit: total_splits as u32, sp0: 0, noown: 1,
                pad: 1 | 4 | ((dry_state as u32) << 1) | slot_bits, ..base
            };
            self.go(e, C_ATTN, "k_attn", &a_sink, (1, NKV, 1), 128);
            let a_rec = AttnArgs {
                nkeys: (pos + 1 - fp.recent_start) as u32, first_pos: fp.recent_start as u32, ring: 0,
                kps: recent_kps as u32, nsplit: total_splits as u32, sp0: 1, noown: 0,
                pad: 1 | rel_flag | ((dry_state as u32) << 1) | slot_bits, ..base
            };
            self.go(e, C_ATTN, "k_attn", &a_rec, (recent_splits, NKV, 1), 128);
            nsplit = total_splits;
        } else {
            // ---- attention (split-K) with the split combine + output gate fused into the last split per kv group
            self.bind_kv(e, l.swa);
            let (first_pos, kps, _sp_lo, nsplit_val) = decode_split_grid(l.swa, pos, self.max_ctx);
            let nkeys = pos + 1 - first_pos;
            nsplit = nsplit_val;
            let aa = AttnArgs {
                nkeys: nkeys as u32,
                first_pos: first_pos as u32,
                ring: l.swa as u32,
                kps: kps as u32,
                nsplit: nsplit as u32,
                pad: (self.sep_comb as u32) | ((dry_state as u32) << 1) | slot_bits,
                ..base
            };
            self.go(e, C_ATTN, "k_attn", &aa, (nsplit, NKV, 1), 128);
        }
        let e = &cx.e;
        if self.sep_comb
            || self.tier_on()
            || self.lane.prune.borrow().is_some()
            || (!l.swa && self.full_attn_budget().is_some_and(|b| pos + 1 > b))
            || (!l.swa && !self.sparse_plan_at(pos).passthrough)
        {
            let ca = CombineArgs {
                part_off: ar.part,
                nsplit: nsplit as u32,
                gate_off: ar.gate,
                out_off: ar.attn_g,
                hout: 0,
                pad: if self.kv4 { [slot as u32, 0, 0] } else { [0; 3] },
            };
            self.go(e, C_COMB, "k_attn_combine", &ca, (NH, 1, 1), 128);
        }
        // ---- output projection + post-conv (+ residual unless this layer starts a new block)
        let block_start = ip.is_multiple_of(BLOCK);
        let mut live: Vec<usize> = blocks.clone();
        live.push(cur);
        live.extend_from_slice(pinned);
        let mid = va.alloc(&live);
        let mut so = Engine::seg(&l.wo, ar.attn_g, self.v(mid));
        so.epi = if dry_state { 2 } else { 1 };
        so.res_off = if block_start { -1 } else { self.v(cur) as i32 };
        so.cs_off = cs_slot + (2 * NKV * HD * 3) as u32;
        so.convw_off = l.attn_post_conv;
        self.mv(e, C_WO, &[so]);
        if block_start {
            blocks.push(cur);
        }
        // ---- FFN input: depth mix (+ control) -> normalized
        let mut st = blocks.clone();
        st.push(mid);
        let x_off = if let Some(lw) = ctl {
            let mut jf = self.mix_job(&st, l.ffn_res_query as i32, 1, &[ar.fin], &[]);
            jf.ncopy[0][0] = ar.cat[3] as i32;
            self.mix(e, C_MIXF, &[jf]);
            self.ctrl_dec(
                e,
                &[CtrlJob {
                    u_off: ar.fin,
                    m_off: ar.msg[3],
                    d_off: lw.down[3],
                    out_off: ar.ctrlg[3],
                    gain_off: lw.gain[3],
                    forget_off: lw.forget[3],
                    res_out: ar.finc,
                    ss_off: ar.ssp[3],
                    norm_w: l.ffn_norm as i32,
                    ctr: 11,
                }],
            );
            ar.finc
        } else {
            self.mix(e, C_MIXF, &[self.mix_job(&st, l.ffn_res_query as i32, 1, &[ar.fin], &[l.ffn_norm as i32])]);
            ar.fin
        };
        // ---- router with fused top-k (last threadgroup)
        let sel = if dry_state { ar.sel } else { ar.sel_log + ((self.done.get() - 1) * 16) as u32 };
        let rpost = MvArgs {
            post: (!self.sep_topk) as u32,
            ctr: 12,
            bias_off: l.exp_bias,
            sel_off: sel,
            wscale: self.wscale,
            ..Default::default()
        };
        self.mv_post(e, C_ROUTER, &[Engine::seg_pb(l.router, NEXP as u32, E as u32, x_off, ar.rlog)], rpost);
        let mut live: Vec<usize> = blocks.clone();
        live.push(mid);
        live.extend_from_slice(pinned);
        let out = va.alloc(&live);
        let topk_args = MoeArgs {
            logits_off: ar.rlog,
            bias_off: l.exp_bias,
            sel_off: sel,
            wscale: self.wscale,
            ..Default::default()
        };
        if self.sep_topk {
            self.go(e, C_ROUTER, "k_topk", &topk_args, (1, 1, 1), 32);
        }
        let ma = MoeArgs {
            logits_off: ar.rlog,
            bias_off: l.exp_bias,
            sel_off: sel,
            x_off,
            norm_off: -1,
            ss_off: -1,
            ss_n: 0,
            eps: self.eps,
            gu_lo: l.gu.off as u32,
            gu_hi: (l.gu.off >> 32) as u32,
            gu_expert_bytes: l.gu.expert_bytes as u32,
            gu_row_bytes: l.gu.row_bytes,
            act_off: ar.act,
            wscale: self.wscale,
            beta: self.situ_beta,
            lbeta: self.situ_lbeta,
            dn_lo: l.dn.off as u32,
            dn_hi: (l.dn.off >> 32) as u32,
            dn_expert_bytes: l.dn.expert_bytes as u32,
            dn_row_bytes: l.dn.row_bytes,
            dn_type: l.dn.ty,
            out_off: self.v(out),
            res_off: self.v(mid) as i32,
            cs_off: cs_slot + ((2 * NKV * HD + E) * 3) as u32,
            convw_off: l.ffn_post_conv,
            gu_type: l.gu.ty,
            gu_gs_lo: l.gu.gs as u32,
            gu_gs_hi: (l.gu.gs >> 32) as u32,
            dn_gs_lo: l.dn.gs as u32,
            dn_gs_hi: (l.dn.gs >> 32) as u32,
            no_state_write: dry_state as u32,
            pad1: 0,
        };
        // ---- experts
        self.go(e, C_GU, "k_moe_gu", &ma, (FF / 4, TOPK, 1), 128);
        self.go(e, C_DOWN, "k_moe_down", &ma, (E / 4, 1, 1), 64);
        if !dry_state {
            self.last_out.set(out);
            self.last_mid.set(mid);
        }
        out
    }

    // ======================================================================== batched prefill
    /// Encode prefill of `t` tokens (toks[p0..p0+t]) of this lane as one batch: a step with one span.
    pub fn encode_prefill(&self, cb: &CmdBuf, p0: usize, t: usize, logits: bool, argmax: bool) {
        if logits && self.loopcd_omega() > 0.0 {
            // A guided first draw needs both the one-pass and full-depth logits at the last
            // prompt position. Feed it through the same private decode path as later draws.
            if t > 1 {
                self.eng.encode_spans(cb, &[Span { lane: self.lane, p0, t: t - 1 }], false, false);
            }
            if self.lane.use_blocks.get() {
                self.eng.encode_decode(cb, &[Span { lane: self.lane, p0: p0 + t - 1, t: 1 }], true, argmax);
            } else {
                self.encode_step(cb, p0 + t - 1, true, argmax);
            }
        } else {
            self.eng.encode_spans(cb, &[Span { lane: self.lane, p0, t }], logits, argmax);
        }
    }
}

fn validate_token_write(start: usize, toks: &[u32], capacity: usize, limit: usize) -> Result<(), String> {
    if start > capacity || toks.len() > capacity - start {
        return Err(format!("cannot write {} tokens at position {start} in a {capacity}-token context", toks.len()));
    }
    if let Some((i, &id)) = toks.iter().enumerate().find(|&(_, &id)| id as usize >= limit) {
        return Err(format!("token {id} at position {} is outside the embedding vocabulary (0..{limit})", start + i));
    }
    Ok(())
}

fn checked_byte_end(
    off_elems: usize,
    len_elems: usize,
    elem_bytes: usize,
    buf_bytes: usize,
    who: &str,
) -> Result<usize, String> {
    let end = off_elems
        .checked_add(len_elems)
        .and_then(|elems| elems.checked_mul(elem_bytes))
        .ok_or_else(|| format!("{who}: slice [{off_elems}..+{len_elems}] ({elem_bytes}B) overflows usize"))?;
    if end > buf_bytes {
        return Err(format!(
            "{who}: byte end {end} exceeds buffer length {buf_bytes} (off={off_elems}, len={len_elems})"
        ));
    }
    Ok(end)
}

fn borrow_buf_slice<'a, T>(
    cell: &'a RefCell<Buf>,
    off_elems: usize,
    len_elems: usize,
    who: &str,
) -> std::cell::Ref<'a, [T]> {
    std::cell::Ref::map(cell.borrow(), |buf| {
        checked_byte_end(off_elems, len_elems, std::mem::size_of::<T>(), buf.length(), who)
            .unwrap_or_else(|err| panic!("{err}"));
        let ptr = buf.contents().as_ptr() as *const T;
        debug_assert_eq!((ptr as usize) % std::mem::align_of::<T>(), 0);
        // SAFETY: `buf` is kept alive and shared-borrowed via `Ref<'a, Buf>` for the full lifetime of the
        // returned slice, preventing any `RefCell::borrow_mut` reallocation, and `[off_elems..+len_elems]` is in bounds.
        unsafe { std::slice::from_raw_parts(ptr.add(off_elems), len_elems) }
    })
}

fn check_distinct_lane_ptrs(ptrs: &[usize]) -> Result<(), String> {
    if ptrs.is_empty() || ptrs.len() > MAX_SPANS {
        return Err(format!("step span count {} must be in 1..={MAX_SPANS}", ptrs.len()));
    }
    for i in 0..ptrs.len() {
        for j in (i + 1)..ptrs.len() {
            if ptrs[i] == ptrs[j] {
                return Err(format!(
                    "step spans {i} and {j} name the same lane; each span in a step must own a distinct lane"
                ));
            }
        }
    }
    Ok(())
}

fn validate_distinct_span_lanes(spans: &[Span]) -> Result<(), String> {
    let ptrs: Vec<usize> = spans.iter().map(|sp| std::ptr::from_ref(sp.lane) as usize).collect();
    check_distinct_lane_ptrs(&ptrs)
}

fn configured_split_target_default(value: Result<String, std::env::VarError>, default_splits: usize) -> Result<usize, &'static str> {
    let target = match value {
        Err(std::env::VarError::NotPresent) => Some(default_splits),
        Ok(v) => v.parse::<usize>().ok(),
        Err(std::env::VarError::NotUnicode(_)) => None,
    };
    target.filter(|&n| (1..=MAX_SPLIT).contains(&n)).ok_or("INK_SPLITS must be an integer between 1 and 256")
}

/// The engine settings a decode step's and a prefill row's arithmetic depend on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArithKnobs {
    pub use_mpp: bool,
    pub tensor: bool,
    pub hgemm: bool,
    pub sep_comb: bool,
    pub sep_topk: bool,
    pub tail: bool,
    pub kv4: bool,
    pub kv8: bool,
    pub pruned: bool,
    /// Configured `--sparse-topk` block count (`None` = disabled).
    pub sparse_topk: Option<usize>,
    /// Configured `--sparse-anchors` block count (effective only when `sparse_topk.is_some()`).
    pub sparse_anchors: usize,
    /// Configured `--sparse-min-ctx` activation floor (effective only when `sparse_topk.is_some()`).
    pub sparse_min_ctx: usize,
    pub no_grp_dec: bool,
    pub no_grp_moe: bool,
    /// Prefill attention on the tensor cores while decode attention runs the simdgroup kernels: the two kernel
    /// families agree with themselves and not with each other, so decode does not write prefill's bits.
    pub split_attn: bool,
    /// Decode attention on the tensor cores (on by default for FP16 and KV8 outside `--exact`; KV4 only with
    /// `INK_TC_ATTN_DEC=1`). The solo and grouped kernels match
    /// tensor-core prefill to 0 ULP on sealed rows (`tc_attn_cross_kernel_0ulp_m5`), but no whole-step `crosspath`
    /// gate covers a tensor-core decode step, so it stays out of `CROSSPATH` and `decode_exact_ceiling` is 0 with
    /// it on, the same as with `split_attn` (mixed steps, seal-reply-kv and grammar fast-forward unchanged).
    pub tc_dec: bool,
    /// A dev variable that picks another kernel set (`arith_env_override`).
    pub env_override: bool,
}

impl ArithKnobs {
    /// The FP16 configuration `inky crosspath` runs with in CI (`tests/ci.sh`, M5 tensor path).
    pub const CROSSPATH: ArithKnobs = ArithKnobs {
        use_mpp: true,
        tensor: true,
        hgemm: true,
        sep_comb: true,
        sep_topk: false,
        tail: true,
        kv4: false,
        kv8: false,
        pruned: false,
        sparse_topk: None,
        sparse_anchors: 0,
        sparse_min_ctx: 0,
        no_grp_dec: false,
        no_grp_moe: false,
        split_attn: false,
        tc_dec: false,
        env_override: false,
    };

    /// The KV4 configuration with prefill attention moved off the tensor cores (`INK_NO_TC_ATTN=1 --kv4`), a dev setup
    /// no user can reach; no CI gate runs it since v2.0.3, when the strict gates became `--exact`-only.
    pub const CROSSPATH_KV4: ArithKnobs = ArithKnobs {
        kv4: true,
        ..Self::CROSSPATH
    };

    /// Whether the position-independent arithmetic knobs match a CI-verified `crosspath` configuration
    /// (FP16 or KV4 on M5 tensor kernels, no KV8, no far-key pruning, no dev overrides).
    /// Any newly added field defaults to off until explicitly covered by `CROSSPATH` / `CROSSPATH_KV4`.
    pub fn base_matches_crosspath(&self) -> bool {
        let base = ArithKnobs {
            sparse_topk: None,
            sparse_anchors: 0,
            sparse_min_ctx: 0,
            ..*self
        };
        base == Self::CROSSPATH || base == Self::CROSSPATH_KV4
    }

    /// Exclusive decode-position ceiling below which decode writes prefill's exact K/V and conv bits:
    /// - `Some(0)` when position-independent knobs do not match CI `crosspath`.
    /// - `None` when unbounded (no `sparse_topk` configured).
    /// - `Some(ceiling)` when `sparse_topk` is configured: matches `sparse_full_decode_plan_with_min_ctx`'s
    ///   exact passthrough boundary (`sparse_min_ctx.max((sparse_anchors + SPARSE_RECENT_BLOCKS + topk) * BLOCK)`).
    pub fn decode_exact_ceiling(&self) -> Option<usize> {
        if !self.base_matches_crosspath() {
            return Some(0);
        }
        let topk = self.sparse_topk?;
        let budget_blocks = self
            .sparse_anchors
            .saturating_add(SPARSE_RECENT_BLOCKS)
            .saturating_add(topk);
        let budget_tokens = budget_blocks.saturating_mul(crate::blocks::BLOCK);
        Some(self.sparse_min_ctx.max(budget_tokens))
    }

    /// True iff decode at sequence position `pos` matches prefill bit-for-bit.
    pub fn matches_crosspath_at(&self, pos: usize) -> bool {
        match self.decode_exact_ceiling() {
            None => true,
            Some(ceiling) => pos < ceiling,
        }
    }

    /// True iff decode matches prefill unconditionally at every sequence position (`sparse_topk == None`).
    #[allow(dead_code)]
    pub fn matches_crosspath(&self) -> bool {
        self.decode_exact_ceiling().is_none()
    }
}

/// Dev variables, read by the engine at step or load time, that switch kernels away from the crosspath set.
pub const ARITH_ENV: [&str; 4] = ["INK_SPLITS", "INK_OLD_MIXB", "INK_OLD_MOE_DEC", "INK_NO_KV4_DC"];

/// `ArithKnobs::split_attn`: whether prefill and decode attention run on different kernel families: prefill on the
/// tensor cores while decode stays on the simdgroup kernels (`INK_TC_ATTN_DEC=0`, and the KV4 default). Every cache
/// format (FP16, KV4, KV8) has tensor-core decode kernels; they are on by default for FP16 and KV8, so there the
/// families are joined.
/// `get` reads a variable's value (the process environment in production).
pub fn split_attn(hgemm: bool, exact: bool, kv4: bool, get: impl Fn(&str) -> Option<String>) -> bool {
    let no_tc_attn = switches::value("INK_NO_TC_ATTN", get("INK_NO_TC_ATTN").as_deref());
    prefill_tc_attn(hgemm, exact, no_tc_attn) && !tc_dec_attn(hgemm, exact, kv4, &get)
}

/// `ArithKnobs::tc_dec`: decode attention on the tensor cores (`fast_paths::tc_decode_attn_gate`).
pub fn tc_dec_attn(hgemm: bool, exact: bool, kv4: bool, get: impl Fn(&str) -> Option<String>) -> bool {
    fast_paths::tc_decode_attn_gate(
        hgemm,
        exact,
        switches::value("INK_NO_TC_ATTN", get("INK_NO_TC_ATTN").as_deref()),
        switches::setting("INK_TC_ATTN_DEC", get("INK_TC_ATTN_DEC").as_deref()),
        kv4,
    )
    .is_on()
}

/// A variable's value from the process environment, lossy UTF-8 (the `get` argument of [`split_attn`]).
pub fn env_value(name: &str) -> Option<String> {
    std::env::var_os(name).map(|v| v.to_string_lossy().into_owned())
}

/// Whether a variable in [`ARITH_ENV`] picks another kernel set: `INK_SPLITS` set to anything, or one of the on/off
/// switches set to `1` (`0` leaves the default kernels).
pub fn arith_env_override(get: impl Fn(&str) -> Option<String>) -> bool {
    ARITH_ENV.iter().any(|&name| match get(name) {
        None => false,
        Some(_) if name == "INK_SPLITS" => true,
        Some(v) => switches::value(name, Some(&v)),
    })
}

#[cfg(test)]
fn configured_split_target(value: Result<String, std::env::VarError>) -> Result<usize, &'static str> {
    configured_split_target_default(value, 8)
}

/// Exact `[start_f32_word, count_f32_words]` range of `BArena`'s Layer 2 sliding-window K/V scratch (`sk` + `sv`),
/// stopping before `b.lg` so prefill never zeroes vocabulary logits rows.
#[inline]
fn prefill_scratch_zero_range(b: &BArena) -> [u32; 2] {
    assert!(b.sv >= b.sk && b.lg >= b.sv && b.perm >= b.lg, "unexpected BArena scratch/lg order");
    [b.sk, b.lg - b.sk]
}

#[inline]
fn prefill_span_reads_logits(logits: bool, span_logits_mask: Option<&[bool]>, si: usize) -> bool {
    logits && span_logits_mask.is_none_or(|mask| mask[si])
}

pub(crate) fn validate_lane_block_span(
    table: &crate::blocks::BlockTable,
    pools: &crate::blocks::BlockPools,
    p0: usize,
    t: usize,
) -> Result<(), String> {
    crate::blocks::validate_span_blocks_at(table, pools, p0, t, EXT, crate::blocks::BLOCK)
}

pub(crate) fn validate_committed_lane_blocks(
    table: &crate::blocks::BlockTable,
    pools: &crate::blocks::BlockPools,
    committed_len: usize,
) -> Result<(), String> {
    crate::blocks::validate_committed_blocks_at(table, pools, committed_len, EXT, crate::blocks::BLOCK)
}

/// Write `half` directly from `k_attn_combine` / `k_attn_combine_dec` into `b.agh` on the fp16 decode path,
/// skipping the standalone `k_tohalf` + barrier unless skip-mask profiling isolates `C_COMB` or `C_WO`.
#[inline]
fn decode_combine_direct_half(hgemm: bool, skip: u32) -> bool {
    hgemm && (skip & ((1 << C_COMB) | (1 << C_WO)) == 0)
}

/// Threads per `k_attn_tc_dec_solo` threadgroup: under KV8 one simdgroup serves all 3 GQA heads of its KV head (the
/// heads are the rows of one tensor-op tile), other formats run one simdgroup per head.
pub const fn tc_dec_solo_threads(kv8: bool) -> usize {
    if kv8 {
        32
    } else {
        96
    }
}

/// Cache-fixed absolute split width for prefill and decode attention (independent of `pos`,
/// configured context limit `max_ctx`, and batch membership):
/// - Sliding-window (`EXT = 1024`): always 64 tokens (1 block), giving at most `17` splits.
/// - Full attention: always 256 tokens (4 blocks), anchored at absolute position 0 (`specs/SplitArena.tla`).
#[inline]
pub const fn decode_split_kps(swa: bool, _max_ctx: usize) -> usize {
    if swa {
        crate::blocks::BLOCK
    } else {
        256
    }
}

/// Cache-fixed absolute decode split range `(first_pos, kps, sp_lo, nsplit)` for a token at `pos`.
/// Local split `s` in `0..nsplit` covers absolute split `abs_sp = sp_lo + s`, i.e., absolute positions
/// `[abs_sp * kps, (abs_sp + 1) * kps)` clipped to `[first_pos, pos + 1)`.
#[inline]
pub fn decode_split_grid(swa: bool, pos: usize, max_ctx: usize) -> (usize, usize, usize, usize) {
    let kps = decode_split_kps(swa, max_ctx);
    let first_pos = if swa { (pos + 1).saturating_sub(EXT) } else { 0 };
    let sp_lo = first_pos / kps;
    let sp_hi = pos / kps;
    let nsplit = sp_hi - sp_lo + 1;
    debug_assert!(nsplit <= split_scratch_slots(max_ctx));
    (first_pos, kps, sp_lo, nsplit)
}

/// Extra `f32` scratch slots appended after `n * ar.total` in `ensure_dbatch(n)` for Layer 3
/// batched decode (`DecodeSpanDesc`, `kv_cur`, SWA `DecAttnGroup`, Full `DecAttnGroup`).
#[inline]
pub fn decode_batch_extra_floats(n: usize, max_ctx: usize) -> usize {
    let align64 = |x: usize| x.div_ceil(64) * 64;
    let desc = align64(n * (std::mem::size_of::<DecodeSpanDesc>() / 4));
    let kv_cur = align64(n * 2 * NKV * HD);
    let grp_floats = std::mem::size_of::<DecAttnGroup>() / 4;
    let swa_grps = align64(n * MAX_SWA_SPLIT * grp_floats);
    let full_grps = align64(n * split_scratch_slots(max_ctx) * grp_floats);
    desc + kv_cur + swa_grps + full_grps
}

/// Number of fixed-width `kps` splits touched by `[first, end)` (`specs/SplitArena.tla` `SplitCount`).
pub const fn fixed_split_count(first: usize, end: usize, kps: usize) -> usize {
    if first >= end {
        0
    } else {
        (end - 1) / kps + 1 - first / kps
    }
}

/// Split-partials scratch slots per query head for `max_ctx` (`specs/SplitArena.tla` `Slots`):
/// `max(MAX_SPLIT, ceil(max_ctx / 256) + 1)`. The extra slot accommodates clipped boundaries
/// in the experimental pruning path.
pub const fn split_scratch_slots(max_ctx: usize) -> usize {
    let need = max_ctx.div_ceil(256) + 1;
    if need > MAX_SPLIT {
        need
    } else {
        MAX_SPLIT
    }
}

/// Bytes of the batch arena's dedicated prefill split-partials region at most (`specs/SplitArena.tla` `PCap`).
pub const PREFILL_PART_BYTES: usize = 256 << 20;
/// Query rows per threadgroup sharing K/V reads in `k_attn_fixed_b_blk` (`ATT_TG_ROWS` in `kernels.metal`).
pub const ATT_TG_ROWS: usize = 4;
/// Query rows per threadgroup sharing K/V reads in `k_attn_tc_fixed_b` and `k_attn_tc_fixed_blk` (`TC_ATT_ROWS` in `prefill.metal`).
pub const TC_ATT_TG_ROWS: usize = 16;

/// Shader defines for the two reorderings of the tensor-core prefill softmax (`tc_softmax_row` in `prefill.metal`),
/// each its own switch (off by default after the M5 KV8 KL gate, `=1` opts in): `INK_TC_EXP2` (`TC_ATT_EXP2`: scores in log2 units, `exp2`
/// for `exp`) and `INK_TC_LAZY_RESCALE` (`TC_ATT_LAZY_RESCALE`: a row's reference max moves only when the tile max
/// passes it by more than 8). They change the order of float operations, so they apply under `--kv8` only, which
/// promises no bits; the tensor-core prefill kernels never run in `--exact` (`prefill_tc_attn`).
///
/// The gates are `fast_paths::tc_exp2_gate` and `tc_lazy_rescale_gate` (the fast-path report reads the same ones); the
/// defines only change `k_attn_tc_fixed_b` / `_blk`, so they are compiled whatever `tc_prefill_attn` resolves to.
pub fn tc_softmax_defines(kv8: bool, exp2: bool, lazy_rescale: bool) -> String {
    let mut d = String::new();
    if fast_paths::tc_exp2_gate(exp2, kv8, true).is_on() {
        d.push_str("#define TC_ATT_EXP2 1\n");
    }
    if fast_paths::tc_lazy_rescale_gate(lazy_rescale, kv8, true).is_on() {
        d.push_str("#define TC_ATT_LAZY_RESCALE 1\n");
    }
    d
}

/// Whether prefill attention runs on the tensor cores (`k_attn_tc_fixed_b`, `k_attn_tc_fixed_blk`): the fp16 path,
/// outside `--exact`, unless `INK_NO_TC_ATTN` is set. Covers FP16, KV4, and KV8 alike.
#[inline]
pub const fn prefill_tc_attn(hgemm: bool, exact: bool, no_tc_attn: bool) -> bool {
    fast_paths::tc_prefill_attn_gate(hgemm, exact, no_tc_attn).is_on()
}

/// Prefill attention grid `(tg_rows, nsplit_grid)` for a span ending at `span_end`.
#[inline]
pub const fn prefill_attn_grid(tc_attn: bool, swa: bool, span_end: usize, full_budget: u32, nsplit: usize) -> (usize, usize) {
    let tg_rows = if tc_attn {
        if fast_paths::tc_attn_row_blocks_gate(full_budget != 0).is_on() {
            TC_ATT_TG_ROWS
        } else {
            1
        }
    } else if !swa && full_budget == 0 {
        ATT_TG_ROWS
    } else {
        1
    };
    let nsplit_grid = if tc_attn && swa && span_end > EXT { nsplit + 1 } else { nsplit };
    (tg_rows, nsplit_grid)
}

/// Threadgroup grid of `k_attn_tc_fixed_b` / `k_attn_tc_fixed_blk`. FP16 and KV8: (query row blocks, KV heads,
/// split columns), the row block fastest so the row blocks that read one K/V split of a head run together and share
/// it through the cache. KV4 (`kv4`): (split columns, KV heads, query row blocks), where the row-major grid measured
/// slower on M5; the kernels decode `threadgroup_position_in_grid` to match (`#if ... defined(KV4)`).
/// Threadgroups write disjoint partial slots, so the order is free: bit-identical output either way.
#[inline]
pub const fn tc_attn_dispatch_grid(kv4: bool, nsplit_grid: usize, nrows: usize, tg_rows: usize) -> (usize, usize, usize) {
    if kv4 {
        (nsplit_grid, NKV, nrows.div_ceil(tg_rows))
    } else {
        (nrows.div_ceil(tg_rows), NKV, nsplit_grid)
    }
}

/// Reserved split stride of a span ending at `span_end` (`specs/SplitArena.tla` `NSplitOf`), with the extra
/// sliding-window edge split whenever `swa && span_end > EXT`.
pub const fn fixed_attn_nsplit(swa: bool, span_end: usize) -> usize {
    if swa && span_end > EXT {
        (EXT - 1).div_ceil(decode_split_kps(true, 0)) + 1
    } else if span_end == 0 {
        1
    } else {
        fixed_split_count(0, span_end, decode_split_kps(swa, 0))
    }
}

/// Split-partials slots per query head of the prefill region of a batch arena for `t` tokens
/// (`specs/SplitArena.tla` `PSlots`): `max(Slots, min(PCap, t * NeedSplit))`. Never fewer than the decode
/// arena's slots (every span keeps at least one row per batch), never more than `t` rows of the widest stride.
pub const fn prefill_split_slots(max_ctx: usize, t: usize) -> usize {
    let cap = PREFILL_PART_BYTES / (NH * (HD + 2) * 4);
    let (w, f) = (fixed_attn_nsplit(true, max_ctx), fixed_attn_nsplit(false, max_ctx));
    let need = t * if w > f { w } else { f };
    let slots = if need < cap { need } else { cap };
    let floor = split_scratch_slots(max_ctx);
    if slots > floor {
        slots
    } else {
        floor
    }
}

/// `(nsplit_stride, max_rows_per_batch)` for a span ending at `span_end = p0 + t` in an arena of `slots` split
/// partials per head (`specs/SplitArena.tla` `NSplit` & `Rows`).
pub const fn fixed_attn_batch(swa: bool, span_end: usize, slots: usize) -> (usize, usize) {
    let nsplit = fixed_attn_nsplit(swa, span_end);
    (nsplit, slots / nsplit)
}

/// - Every `(si, abs_sp)` with `abs_sp in (first_pos / kps)..=(pos / kps)` appears in EXACTLY ONE group.
/// - Only strictly interior full splits (`first_pos <= abs_sp * kps && pos >= (abs_sp + 1) * kps`, so
///   `p == pos` is never in the split and every key in `[abs_sp * kps, (abs_sp + 1) * kps)` is visible)
///   with identical `Some((slot != 0, gen != 0))` across ALL `kps / 64` blocks in `abs_sp` may be grouped,
///   capped at `DEC_GRP_MAX = 8` lanes per group.
/// - Partial/boundary/divergent splits (and all splits when `no_grp` is true) emit `count = 1`.
pub fn build_decode_groups<F>(
    ranges: &[(usize, usize)],
    kps: usize,
    no_grp: bool,
    mut block_entry: F,
) -> Vec<DecAttnGroup>
where
    F: FnMut(usize, usize) -> Option<(u32, u32)>,
{
    debug_assert!(kps >= crate::blocks::BLOCK && kps.is_multiple_of(crate::blocks::BLOCK));
    let blks_per_split = kps / crate::blocks::BLOCK;
    let n = ranges.len();
    let mut out = Vec::with_capacity(n * if blks_per_split == 1 { MAX_SWA_SPLIT } else { 16 });

    if no_grp || n <= 1 {
        for (si, &(first_pos, pos)) in ranges.iter().enumerate() {
            let sp_lo = first_pos / kps;
            let sp_hi = pos / kps;
            for abs_sp in sp_lo..=sp_hi {
                let mut g = DecAttnGroup { abs_sp: abs_sp as u32, count: 1, span_idx: [0; DEC_GRP_MAX] };
                g.span_idx[0] = si as u16;
                out.push(g);
            }
        }
        return out;
    }

    let mut interior: Vec<(u32, u64, u16)> = Vec::new();
    for (si, &(first_pos, pos)) in ranges.iter().enumerate() {
        let sp_lo = first_pos / kps;
        let sp_hi = pos / kps;
        for abs_sp in sp_lo..=sp_hi {
            let split_start = abs_sp * kps;
            let split_end = split_start + kps;
            let is_interior = first_pos <= split_start && pos >= split_end;
            if !is_interior {
                let mut g = DecAttnGroup { abs_sp: abs_sp as u32, count: 1, span_idx: [0; DEC_GRP_MAX] };
                g.span_idx[0] = si as u16;
                out.push(g);
            } else {
                let blk0 = abs_sp * blks_per_split;
                match block_entry(si, blk0) {
                    Some((slot, gen)) if slot != 0 && gen != 0 => {
                        let key = ((slot as u64) << 32) | (gen as u64);
                        interior.push((abs_sp as u32, key, si as u16));
                    }
                    _ => {
                        let mut g = DecAttnGroup { abs_sp: abs_sp as u32, count: 1, span_idx: [0; DEC_GRP_MAX] };
                        g.span_idx[0] = si as u16;
                        out.push(g);
                    }
                }
            }
        }
    }

    if interior.is_empty() {
        return out;
    }

    interior.sort_unstable();

    let mut i = 0;
    while i < interior.len() {
        let abs_sp = interior[i].0;
        let first_key = interior[i].1;
        let mut j = i + 1;
        while j < interior.len() && interior[j].0 == abs_sp && interior[j].1 == first_key {
            j += 1;
        }
        let run = &interior[i..j];
        if run.len() == 1 || blks_per_split == 1 {
            for chunk in run.chunks(DEC_GRP_MAX) {
                let mut g = DecAttnGroup { abs_sp, count: chunk.len() as u32, span_idx: [0; DEC_GRP_MAX] };
                for (u, item) in chunk.iter().enumerate() {
                    g.span_idx[u] = item.2;
                }
                out.push(g);
            }
        } else {
            let blk0 = abs_sp as usize * blks_per_split;
            let mut open: Vec<(usize, DecAttnGroup)> = Vec::new();
            for &(_, _, si_u16) in run {
                let si = si_u16 as usize;
                let mut all_valid = true;
                for b in 1..blks_per_split {
                    if !matches!(block_entry(si, blk0 + b), Some((s, g)) if s != 0 && g != 0) {
                        all_valid = false;
                        break;
                    }
                }
                if !all_valid {
                    let mut g = DecAttnGroup { abs_sp, count: 1, span_idx: [0; DEC_GRP_MAX] };
                    g.span_idx[0] = si_u16;
                    out.push(g);
                    continue;
                }
                let mut placed = false;
                for (rep_si, grp) in open.iter_mut() {
                    if (grp.count as usize) >= DEC_GRP_MAX {
                        continue;
                    }
                    let mut same = true;
                    for b in 1..blks_per_split {
                        if block_entry(si, blk0 + b) != block_entry(*rep_si, blk0 + b) {
                            same = false;
                            break;
                        }
                    }
                    if same {
                        grp.span_idx[grp.count as usize] = si_u16;
                        grp.count += 1;
                        placed = true;
                        break;
                    }
                }
                if !placed {
                    let mut g = DecAttnGroup { abs_sp, count: 1, span_idx: [0; DEC_GRP_MAX] };
                    g.span_idx[0] = si_u16;
                    open.push((si, g));
                }
            }
            for (_, g) in open {
                out.push(g);
            }
        }
        i = j;
    }

    out
}

/// Cache-fixed full-attention decode split plan when opt-in `--full-attn-budget` is configured.
/// When `budget` is `None` or `pos + 1 <= budget`, `recent_start == 0` and every field matches
/// `decode_split_grid(false, pos, max_ctx)` identically.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FullAttnDecodePlan {
    pub nkeys: usize,
    pub kps: usize,
    pub nsplit: usize,
    pub recent_start: usize,
    pub recent_splits: usize,
    pub recent_sp_lo: usize,
}

#[inline]
pub fn full_attn_decode_plan(pos: usize, max_ctx: usize, budget: Option<usize>) -> FullAttnDecodePlan {
    let (_first_pos, kps, _sp_lo, full_nsplit) = decode_split_grid(false, pos, max_ctx);
    let Some(b) = budget else {
        return FullAttnDecodePlan {
            nkeys: pos + 1,
            kps,
            nsplit: full_nsplit,
            recent_start: 0,
            recent_splits: full_nsplit,
            recent_sp_lo: 0,
        };
    };
    debug_assert!(b >= FULL_ATTN_MIN_BUDGET);
    if pos < b {
        return FullAttnDecodePlan {
            nkeys: pos + 1,
            kps,
            nsplit: full_nsplit,
            recent_start: 0,
            recent_splits: full_nsplit,
            recent_sp_lo: 0,
        };
    }
    let recent_len = b - FULL_ATTN_SINK;
    let recent_start = (pos + 1) - recent_len;
    let recent_sp_lo = recent_start / kps;
    let sp_hi = pos / kps;
    let recent_splits = sp_hi - recent_sp_lo + 1;
    let nsplit = if recent_sp_lo == 0 { sp_hi + 1 } else { 1 + recent_splits };
    debug_assert!(nsplit <= split_scratch_slots(max_ctx));
    FullAttnDecodePlan {
        nkeys: b,
        kps,
        nsplit,
        recent_start,
        recent_splits,
        recent_sp_lo,
    }
}

/// Dynamic per-token `WHT-2bit-sketch` Top-K full-attention decode plan (`--sparse-topk`).
/// Whenever `sparse_topk` is `None` or `pos + 1 <= (sparse_anchors + 16 + topk) * 64`,
/// `passthrough` is `true` and decode runs exact dense attention with zero scoring overhead.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SparseDecodePlan {
    pub passthrough: bool,
    pub total_blocks: usize,
    pub anchor_blocks: usize,
    pub far_start_blk: usize,
    pub n_far_blocks: usize,
    pub recent_start_blk: usize,
    pub top_k: usize,
    pub total_sel_blocks: usize,
    pub blks_per_split: usize,
    pub nsplit: usize,
}

/// Select the Metal full-sketch decode scorer kernel for `max_total_blks`:
/// - `<= 1,024` (`64K`): `k_score_full_sketch_dec_1k` (`4 KB` SRAM)
/// - `1,025 ..= 4,096` (`256K`): `k_score_full_sketch_dec` (`16 KB` SRAM)
/// - `4,097 ..= 32,768` (`2M`): `k_score_full_sketch_dec_wide` (chunked `<= 29.04 KiB` SRAM tournament)
#[inline]
pub fn select_sparse_scorer_kernel_name(
    max_total_blks: usize,
    force_4k: bool,
    force_wide: bool,
) -> &'static str {
    if max_total_blks > crate::blocks::SPARSE_4K_MAX_BLKS || force_wide {
        "k_score_full_sketch_dec_wide"
    } else if !force_4k && max_total_blks <= 1024 {
        "k_score_full_sketch_dec_1k"
    } else {
        "k_score_full_sketch_dec"
    }
}

#[cfg(test)]
#[inline]
pub fn sparse_full_decode_plan(
    pos: usize,
    max_ctx: usize,
    sparse_topk: Option<usize>,
    sparse_anchors: usize,
) -> SparseDecodePlan {
    sparse_full_decode_plan_with_min_ctx(pos, max_ctx, sparse_topk, sparse_anchors, 0)
}

#[inline]
pub fn sparse_full_decode_plan_with_min_ctx(
    pos: usize,
    max_ctx: usize,
    sparse_topk: Option<usize>,
    sparse_anchors: usize,
    sparse_min_ctx: usize,
) -> SparseDecodePlan {
    if let Some(topk) = sparse_topk {
        debug_assert!((SPARSE_MIN_TOPK..=SPARSE_MAX_TOPK).contains(&topk));
        debug_assert!(sparse_anchors <= SPARSE_MAX_ANCHORS);
    }
    let eff_topk = if pos < sparse_min_ctx { None } else { sparse_topk };
    let bp = crate::blocks::sparse_block_window_plan(pos, sparse_anchors, SPARSE_RECENT_BLOCKS, eff_topk);
    if bp.passthrough {
        return SparseDecodePlan {
            passthrough: true,
            total_blocks: bp.total_blocks,
            anchor_blocks: bp.anchor_blocks,
            far_start_blk: bp.far_start_blk,
            n_far_blocks: bp.n_far_blocks,
            recent_start_blk: bp.recent_start_blk,
            top_k: bp.top_k,
            total_sel_blocks: bp.total_sel_blocks,
            blks_per_split: 1,
            nsplit: 1,
        };
    }
    let max_slots = split_scratch_slots(max_ctx).max(1);
    let target_splits = 32usize.min(max_slots);
    let blks_per_split = bp.total_sel_blocks.div_ceil(target_splits).max(1);
    let nsplit = bp.total_sel_blocks.div_ceil(blks_per_split).max(1);
    debug_assert!(nsplit <= max_slots);
    SparseDecodePlan {
        passthrough: false,
        total_blocks: bp.total_blocks,
        anchor_blocks: bp.anchor_blocks,
        far_start_blk: bp.far_start_blk,
        n_far_blocks: bp.n_far_blocks,
        recent_start_blk: bp.recent_start_blk,
        top_k: bp.top_k,
        total_sel_blocks: bp.total_sel_blocks,
        blks_per_split,
        nsplit,
    }
}

/// Verify rows of one span that run sparse decode attention, in one dispatch of the scorer, `k_attn_sparse_dec`
/// and `k_attn_combine_sparse_rows`: tasks `task_lo..task_lo + n_tasks` of the step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct VerifySparseChunk {
    pub task_lo: usize,
    pub n_tasks: usize,
    pub max_nsplit: usize,
    pub max_total_blks: usize,
}

/// One verify span's full-attention rows: `0..dense_rows` take the prefill attention (passthrough, dense in decode
/// too), `dense_rows..t` take the sparse decode attention a decode step at that position would.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct VerifySparseSpan {
    pub dense_rows: usize,
    pub chunks: Vec<VerifySparseChunk>,
}

/// One sparse verify row: span `span`, row `row` of it, its decode plan, the first split-partials slot of its
/// chunk's region (`NH * (HD + 2)` floats a slot), and its selected-block list offset within a pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct VerifySparseRow {
    pub span: usize,
    pub row: usize,
    pub plan: SparseDecodePlan,
    pub part_slot: usize,
    pub sel_out_base: usize,
}

/// Plan the sparse top-k rows of a verify step (DSpark / prompt lookup with `--sparse-topk`).
///
/// A decode step at position `p` attends with `plan_at(p)`; a verify row at `p` must attend the same way to be a
/// lossless speculation of it, so each row whose plan is active becomes one sparse decode task. Activation is
/// monotone in the position, so a span's sparse rows are a suffix. Each chunk's split partials fit the batch arena's
/// `part_slots` (one span's chunks run one after another, reusing the region). Returns the rows in task order, the
/// per-span layout, and the per-pass selected-block stride.
pub(crate) fn plan_verify_sparse_rows(
    spans: &[(usize, usize)],
    plan_at: impl Fn(usize) -> SparseDecodePlan,
    part_slots: usize,
) -> (Vec<VerifySparseRow>, Vec<VerifySparseSpan>, usize) {
    let mut rows = Vec::new();
    let mut out = Vec::with_capacity(spans.len());
    let mut sel_stride = 0usize;
    for (si, &(p0, t)) in spans.iter().enumerate() {
        let plans: Vec<SparseDecodePlan> = (0..t).map(|r| plan_at(p0 + r)).collect();
        let dense_rows = plans.iter().take_while(|p| p.passthrough).count();
        assert!(
            plans[dense_rows..].iter().all(|p| !p.passthrough),
            "sparse activation is monotone in the position: span at {p0} turns dense again"
        );
        let mut chunks: Vec<VerifySparseChunk> = Vec::new();
        let mut used = 0usize;
        for (r, plan) in plans.iter().enumerate().skip(dense_rows) {
            assert!(plan.nsplit <= part_slots, "one sparse row needs {} split slots of {part_slots}", plan.nsplit);
            let task = rows.len();
            let open = chunks.last().is_some_and(|c| c.task_lo + c.n_tasks == task) && used + plan.nsplit <= part_slots;
            if !open {
                chunks.push(VerifySparseChunk { task_lo: task, n_tasks: 0, max_nsplit: 0, max_total_blks: 0 });
                used = 0;
            }
            let c = chunks.last_mut().unwrap();
            c.n_tasks += 1;
            c.max_nsplit = c.max_nsplit.max(plan.nsplit);
            c.max_total_blks = c.max_total_blks.max(plan.total_blocks);
            rows.push(VerifySparseRow { span: si, row: r, plan: *plan, part_slot: used, sel_out_base: sel_stride });
            used += plan.nsplit;
            sel_stride += NKV * plan.total_sel_blocks;
        }
        out.push(VerifySparseSpan { dense_rows, chunks });
    }
    (rows, out, sel_stride)
}

/// The sparse verify rows of the step being encoded: their tasks, dirty-slot list and selected blocks live in `buf`.
pub(crate) struct VerifySparseStep {
    buf: Buf,
    tasks_u32_off: usize,
    sel_u32_base: usize,
    pass_sel_stride: usize,
    spans: Vec<VerifySparseSpan>,
}

/// Split sizing for the Layer 2 `k_attn` recent-range dispatch when `fp.recent_start > 0`,
/// guaranteeing `1 + recent_splits <= split_scratch_slots(max_ctx)` even at maximum context.
#[inline]
fn full_attn_layer2_recent_splits(pos: usize, max_ctx: usize, fp: FullAttnDecodePlan) -> (usize, usize, u32) {
    let slots = split_scratch_slots(max_ctx);
    if fp.recent_splits < slots {
        (fp.kps, fp.recent_splits, 0)
    } else {
        let recent_len = pos + 1 - fp.recent_start;
        let kps = recent_len.div_ceil(slots - 1).next_multiple_of(32);
        let splits = recent_len.div_ceil(kps);
        (kps, splits, 4)
    }
}

/// Build `DecAttnGroup` descriptors for full-attention decode lanes, supporting optional
/// per-lane far-key pruning (`recent_starts[si] > 0` retains `[0, 64) ∪ [recent_start, pos + 1)`).
/// When every lane has `recent_starts[si] == 0`, delegates directly to `build_decode_groups`
/// so default unpruned behavior is 100% bit-identical.
pub fn build_full_decode_groups<F>(
    ranges: &[(usize, usize)],
    recent_starts: &[usize],
    kps: usize,
    no_grp: bool,
    mut block_entry: F,
) -> Vec<DecAttnGroup>
where
    F: FnMut(usize, usize) -> Option<(u32, u32)>,
{
    debug_assert_eq!(ranges.len(), recent_starts.len());
    if recent_starts.iter().all(|&rs| rs == 0) {
        return build_decode_groups(ranges, kps, no_grp, block_entry);
    }
    let blks_per_split = kps / crate::blocks::BLOCK;
    let n = ranges.len();
    let mut out = Vec::with_capacity(n * 16);
    let mut interior: Vec<(u32, u64, u16)> = Vec::new();
    for (si, &(_first_pos, pos)) in ranges.iter().enumerate() {
        let recent_start = recent_starts[si];
        let sp_hi = pos / kps;
        if recent_start == 0 {
            for abs_sp in 0..=sp_hi {
                let split_end = (abs_sp + 1) * kps;
                let is_interior = !no_grp && n > 1 && pos >= split_end;
                if is_interior {
                    let blk0 = abs_sp * blks_per_split;
                    if let Some((slot, gen)) = block_entry(si, blk0).filter(|&(s, g)| s != 0 && g != 0) {
                        interior.push((abs_sp as u32, ((slot as u64) << 32) | (gen as u64), si as u16));
                        continue;
                    }
                }
                let mut g = DecAttnGroup { abs_sp: abs_sp as u32, count: 1, span_idx: [0; DEC_GRP_MAX] };
                g.span_idx[0] = si as u16;
                out.push(g);
            }
        } else {
            // Split 0 carries the 64-token sink (or gapped sink + early recent) as a solo dispatch.
            let mut g0 = DecAttnGroup { abs_sp: 0, count: 1, span_idx: [0; DEC_GRP_MAX] };
            g0.span_idx[0] = si as u16;
            out.push(g0);
            let rlo = (recent_start / kps).max(1);
            for abs_sp in rlo..=sp_hi {
                let split_start = abs_sp * kps;
                let split_end = split_start + kps;
                let is_interior = !no_grp && n > 1 && recent_start <= split_start && pos >= split_end;
                if is_interior {
                    let blk0 = abs_sp * blks_per_split;
                    if let Some((slot, gen)) = block_entry(si, blk0).filter(|&(s, g)| s != 0 && g != 0) {
                        interior.push((abs_sp as u32, ((slot as u64) << 32) | (gen as u64), si as u16));
                        continue;
                    }
                }
                let mut g = DecAttnGroup { abs_sp: abs_sp as u32, count: 1, span_idx: [0; DEC_GRP_MAX] };
                g.span_idx[0] = si as u16;
                out.push(g);
            }
        }
    }
    if interior.is_empty() {
        return out;
    }
    interior.sort_unstable();
    let mut i = 0;
    while i < interior.len() {
        let abs_sp = interior[i].0;
        let first_key = interior[i].1;
        let mut j = i + 1;
        while j < interior.len() && interior[j].0 == abs_sp && interior[j].1 == first_key {
            j += 1;
        }
        let run = &interior[i..j];
        if run.len() == 1 || blks_per_split == 1 {
            for chunk in run.chunks(DEC_GRP_MAX) {
                let mut g = DecAttnGroup { abs_sp, count: chunk.len() as u32, span_idx: [0; DEC_GRP_MAX] };
                for (u, item) in chunk.iter().enumerate() {
                    g.span_idx[u] = item.2;
                }
                out.push(g);
            }
        } else {
            let blk0 = abs_sp as usize * blks_per_split;
            let mut open: Vec<(usize, DecAttnGroup)> = Vec::new();
            for &(_, _, si_u16) in run {
                let si = si_u16 as usize;
                let mut all_valid = true;
                for b in 1..blks_per_split {
                    if !matches!(block_entry(si, blk0 + b), Some((s, g)) if s != 0 && g != 0) {
                        all_valid = false;
                        break;
                    }
                }
                if !all_valid {
                    let mut g = DecAttnGroup { abs_sp, count: 1, span_idx: [0; DEC_GRP_MAX] };
                    g.span_idx[0] = si_u16;
                    out.push(g);
                    continue;
                }
                let mut placed = false;
                for (rep_si, grp) in open.iter_mut() {
                    if (grp.count as usize) >= DEC_GRP_MAX {
                        continue;
                    }
                    let mut same = true;
                    for b in 1..blks_per_split {
                        if block_entry(si, blk0 + b) != block_entry(*rep_si, blk0 + b) {
                            same = false;
                            break;
                        }
                    }
                    if same {
                        grp.span_idx[grp.count as usize] = si_u16;
                        grp.count += 1;
                        placed = true;
                        break;
                    }
                }
                if !placed {
                    let mut g = DecAttnGroup { abs_sp, count: 1, span_idx: [0; DEC_GRP_MAX] };
                    g.span_idx[0] = si_u16;
                    open.push((si, g));
                }
            }
            for (_, g) in open {
                out.push(g);
            }
        }
        i = j;
    }
    out
}

/// Write `half` directly from `ctrl_b`'s `down` `gemm_h` into `b.gh[c]`, skipping `k_tohalf` + barrier
/// unless skip-mask profiling isolates `C_CTRLD` or `C_CTRLA`.
#[inline]
fn ctrl_down_direct_half(skip: u32) -> bool {
    skip & ((1 << C_CTRLD) | (1 << C_CTRLA)) == 0
}

/// Starting index in `MOE_CLS`: each token selects `TOPK` distinct experts, so when `n <= 64` every expert
/// receives at most 64 tokens and class 0 (`65..128` tokens, `k_moe_sg8`) is guaranteed to have 0 tiles.
#[inline]
fn moe_class_start(n: usize) -> usize {
    if n <= 64 {
        1
    } else {
        0
    }
}

/// Output rows of one `k_gemm_dec` / `k_moe_gemm_dec` threadgroup (`GM_RR` in prefill.metal).
const GM_DEC_ROWS: u32 = 32;
/// Above this many output rows a small-batch dense GEMM stays on `k_gemm` (both are exact; this is speed only).
const GM_DEC_MAX_ROWS: u32 = 65_536;
/// Tokens of one small-batch GEMM tile (`GM_DT` in prefill.metal).
const GM_DEC_TOKENS: usize = 8;

/// Use fused 1-TG `k_moe_topk_route3` on the fp16 path whenever `n <= 64`.
#[inline]
fn use_fused_topk_route3(hgemm: bool, n: usize) -> bool {
    hgemm && n <= 64
}

fn sync_committed_blocked_lane_table(
    pools: &crate::blocks::BlockPools,
    lane: &Lane,
    committed_len: usize,
) -> (usize, usize) {
    use crate::blocks::BlockKind;
    assert!(lane.use_blocks.get(), "sync_committed_lane_block_table called on a Layer 2 lane");
    let mut table = lane.block_table.borrow_mut();
    let n_blk = table.blocks_per_kind() as usize;
    validate_committed_lane_blocks(&table, pools, committed_len).unwrap_or_else(|err| panic!("{err}"));
    let mut full_written = 0usize;
    let mut win_written = 0usize;
    for kind in [BlockKind::Full, BlockKind::Window] {
        let pool = pools.of(kind);
        if table.dirty_range(kind).is_some() {
            let written = lane.with_bt_buf(kind == BlockKind::Window, |bt_buf, byte_off, cap_blk| {
                assert!(n_blk <= cap_blk, "blocked lane GPU table smaller than BlockTable");
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(
                        (bt_buf.contents().as_ptr() as *mut u8).add(byte_off) as *mut u64,
                        n_blk,
                    )
                };
                table
                    .sync_dirty_to_slice(kind, pool, dst)
                    .unwrap_or_else(|err| panic!("Layer 3 {kind:?} dirty block-table sync failed: {err}"))
            });
            if kind == BlockKind::Window {
                win_written = written;
            } else {
                full_written = written;
            }
        }
    }
    (full_written, win_written)
}

#[cfg(test)]
pub(crate) fn sync_committed_table_slices(
    table: &mut crate::blocks::BlockTable,
    pools: &crate::blocks::BlockPools,
    committed_len: usize,
    full_dst: &mut [u64],
    win_dst: &mut [u64],
) -> Result<(usize, usize), String> {
    use crate::blocks::BlockKind;
    validate_committed_lane_blocks(table, pools, committed_len)?;
    let fw = if table.dirty_range(BlockKind::Full).is_some() {
        table.sync_dirty_to_slice(BlockKind::Full, &pools.full, full_dst).map_err(|e| format!("{e}"))?
    } else {
        0
    };
    let ww = if table.dirty_range(BlockKind::Window).is_some() {
        table.sync_dirty_to_slice(BlockKind::Window, &pools.window, win_dst).map_err(|e| format!("{e}"))?
    } else {
        0
    };
    Ok((fw, ww))
}

#[cfg(test)]
pub(crate) fn sync_span_table_slices(
    table: &mut crate::blocks::BlockTable,
    pools: &crate::blocks::BlockPools,
    p0: usize,
    t: usize,
    full_dst: &mut [u64],
    win_dst: &mut [u64],
) -> Result<(usize, usize), String> {
    use crate::blocks::BlockKind;
    validate_lane_block_span(table, pools, p0, t)?;
    let fw = if table.dirty_range(BlockKind::Full).is_some() {
        table.sync_dirty_to_slice(BlockKind::Full, &pools.full, full_dst).map_err(|e| format!("{e}"))?
    } else {
        0
    };
    let ww = if table.dirty_range(BlockKind::Window).is_some() {
        table.sync_dirty_to_slice(BlockKind::Window, &pools.window, win_dst).map_err(|e| format!("{e}"))?
    } else {
        0
    };
    Ok((fw, ww))
}

fn sync_blocked_lane_table(pools: &crate::blocks::BlockPools, lane: &Lane, p0: usize, t: usize) -> (usize, usize) {
    use crate::blocks::BlockKind;
    assert!(lane.use_blocks.get(), "sync_lane_block_table called on a Layer 2 lane");
    let mut table = lane.block_table.borrow_mut();
    let n_blk = table.blocks_per_kind() as usize;
    validate_lane_block_span(&table, pools, p0, t).unwrap_or_else(|err| panic!("{err}"));
    let mut full_written = 0usize;
    let mut win_written = 0usize;
    for kind in [BlockKind::Full, BlockKind::Window] {
        let pool = pools.of(kind);
        if table.dirty_range(kind).is_some() {
            let written = lane.with_bt_buf(kind == BlockKind::Window, |bt_buf, byte_off, cap_blk| {
                assert!(n_blk <= cap_blk, "blocked lane GPU table smaller than BlockTable");
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(
                        (bt_buf.contents().as_ptr() as *mut u8).add(byte_off) as *mut u64,
                        n_blk,
                    )
                };
                table
                    .sync_dirty_to_slice(kind, pool, dst)
                    .unwrap_or_else(|err| panic!("Layer 3 {kind:?} dirty block-table sync failed: {err}"))
            });
            if kind == BlockKind::Window {
                win_written = written;
            } else {
                full_written = written;
            }
        }
    }
    (full_written, win_written)
}

/// `kbench_dec` token counts: one 16x128 decode tile class covers 1..=128 tokens (a k_moe_dec_sg8 tile holds at most
/// 128), and more would leave rows unwritten but hashed (finding from Emma Gemini's cold review).
fn kbench_dec_tokens(t: usize) -> Result<(), String> {
    if (1..=128).contains(&t) { Ok(()) } else { Err(format!("kbench_dec: {t} tokens, the decode tiles take 1..=128")) }
}

fn guided_rows(omegas: &[f32]) -> u128 {
    const {
        assert!(MAX_SPANS <= u128::BITS as usize);
    }
    let mut mask = 0u128;
    for (i, &w) in omegas.iter().enumerate() {
        if w > 0.0 {
            mask |= 1u128 << i;
        }
    }
    mask
}

/// Pure Rust reference implementation of `k_loopcd_blend` (Liu et al., 2026, arXiv:2610.02185,
/// Eqs. 3-4 & Appendix A.1-A.3) with exact logit softcapping:
///   s3(v) = softcap(z3(v)), s1(v) = softcap(z1(v))
///   omega_t = omega_max * clamp(1 - (p_{3,(1)} - p_{3,(2)}), 0, 1)
///   z3[v] <- s3(v) + omega_t * (s3(v) - s1(v))
/// Returns the computed adaptive weight `omega_t`. Disabled lanes (`omega_max <= 0.0`) stay raw.
#[cfg_attr(not(test), allow(dead_code))]
pub fn loopcd_blend_row(z3: &mut [f32], z1: &[f32], softcap: f32, omega_max: f32) -> f32 {
    assert_eq!(z3.len(), z1.len(), "loopcd_blend_row: z3 and z1 must have equal length");
    let cap = |x: f32| if softcap > 0.0 { softcap * (x / softcap).tanh() } else { x };
    if z3.is_empty() || omega_max <= 0.0 {
        return 0.0;
    }
    let mut max1 = f32::NEG_INFINITY;
    let mut max2 = f32::NEG_INFINITY;
    for &raw in z3.iter() {
        let s3 = cap(raw);
        if s3 >= max1 {
            max2 = max1;
            max1 = s3;
        } else if s3 > max2 {
            max2 = s3;
        }
    }
    let mut z = 0.0f32;
    for &raw in z3.iter() {
        z += (cap(raw) - max1).exp();
    }
    let omega_t = if z.is_finite() && z > 0.0 {
        let p1 = 1.0 / z;
        let p2 = if max2 > -1e30 { (max2 - max1).exp() / z } else { 0.0 };
        omega_max * (1.0 - (p1 - p2)).clamp(0.0, 1.0)
    } else {
        0.0
    };
    for (dst, &raw1) in z3.iter_mut().zip(z1.iter()) {
        if !dst.is_finite() || !raw1.is_finite() {
            *dst = f32::NAN;
            continue;
        }
        let s3 = cap(*dst);
        if omega_t > 0.0 {
            let s1 = cap(raw1);
            *dst = s3 + omega_t * (s3 - s1);
        } else {
            *dst = s3;
        }
    }
    omega_t
}

#[cfg(test)]
pub(crate) mod sampling_tests;

#[cfg(test)]
mod kv8_tc_tests;

#[cfg(test)]
mod lora_tests;

#[cfg(test)]
mod verify_sparse_tests;

#[cfg(test)]
mod last_tg_tests;

#[cfg(test)]
mod kv8_tc_dec_tests;

#[cfg(test)]
mod tests;

#[cfg(test)]
mod decode_sized_moe {
    use super::Engine;

    #[test]
    fn verify_rows_use_decode_sized_moe_and_long_prefill_does_not() {
        for n in [4usize, 8, 16, 32, 128] {
            assert!(Engine::want_decode_sized(false, true, n), "verify rows {n}");
        }
        assert!(!Engine::want_decode_sized(false, true, 129));
        assert!(!Engine::want_decode_sized(false, false, 32));
        assert!(Engine::want_decode_sized(true, false, 1));
        assert!(!Engine::want_decode_sized(true, false, super::MAX_SPANS + 1));
    }

    /// Review of #277: 24 lanes verifying 7 drafts each would be 192 rows, past `MAX_SPANS`, but no verify step ever
    /// has that many: `plan_verify` packs spans up to the engine's verify row capacity (at most `MAX_SPANS`, the rows
    /// of `b.lg`) and the rest wait for the next step. Every packed step therefore keeps the decode-sized kernels.
    #[test]
    fn w24_verify_k7_steps_stay_within_max_spans_and_decode_sized() {
        use crate::scheduler::verify::{plan_verify, VerifyCand};
        let cands: Vec<VerifyCand> = (0..24).map(|lane| VerifyCand { lane, p0: 1000, k: 7, kv_cap: 32_768 }).collect();
        let mut left = &cands[..];
        let mut steps = 0;
        while !left.is_empty() {
            let plan = plan_verify(left, super::MAX_SPANS, true);
            let rows: usize = plan.iter().map(|p| 1 + p.k).sum();
            assert!(!plan.is_empty() && rows <= super::MAX_SPANS, "step {steps}: {rows} rows");
            assert!(plan.iter().all(|p| p.k == 7));
            assert!(Engine::want_decode_sized(false, true, rows), "step {steps}: {rows} verify rows take decode-sized kernels");
            left = &left[plan.len()..];
            steps += 1;
        }
        assert_eq!(steps, 2, "16 lanes (128 rows), then 8 (64 rows)");
    }
}
