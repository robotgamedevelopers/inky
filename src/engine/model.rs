//! Model validation, weight binding, and Metal engine initialization.

use super::*;

/// Whether this build can run a packed weight file. Every dispatch of a `T_PK_*` weight needs its kernel first.
const PACKED_KERNELS: bool = false;

fn check_runnable(packed: bool) -> io::Result<()> {
    if packed && !PACKED_KERNELS {
        return Err(invalid_model("this build reads packed weights but has no kernels to run them yet"));
    }
    Ok(())
}

const MAX_PREFILL_CHUNK: usize = 4096;

pub(super) fn configured_prefill_chunk(value: Result<String, std::env::VarError>, context: usize) -> Result<usize, &'static str> {
    let chunk = match value {
        Err(std::env::VarError::NotPresent) => Some(MAX_PREFILL_CHUNK),
        Ok(value) => value.parse::<usize>().ok(),
        Err(std::env::VarError::NotUnicode(_)) => None,
    };
    chunk.filter(|&n| (32..=MAX_PREFILL_CHUNK).contains(&n) && n % 32 == 0)
        .map(|n| n.min(context))
        .ok_or("INK_CHUNK must be a multiple of 32 between 32 and 4096")
}

/// The context checks of `Engine::prepare_model`, made before the model file is opened: a positive multiple of 64
/// that lanes stored as `store` can address (`check_context_fits` with the model's `FULL_PASSES` full-attention slots).
pub(super) fn check_load_context(max_ctx: usize, store: LaneStore) -> io::Result<()> {
    if max_ctx == 0 || !max_ctx.is_multiple_of(64) {
        return Err(invalid_model("context size must be a positive multiple of 64"));
    }
    check_context_fits(max_ctx, crate::blocks::FULL_PASSES, store)
        .map_err(|err| io::Error::new(io::ErrorKind::InvalidInput, err))
}

// ----------------------------------------------------------------------------- weights
#[derive(Clone, Copy, Default, Debug)]
pub struct QW { pub off: u64, pub row_bytes: u32, pub ty: u32, pub rows: u32, pub k: u32, pub expert_bytes: u64, pub gs: u64 }

fn qw(g: &Gguf, name: &str, shape: &[usize], types: &[u32]) -> io::Result<QW> {
    let t = g.tensor(name, shape, types)?;
    let rb = t.row_bytes;
    // All callers pass the target model's fixed geometry. The shaders use 32-bit strides.
    let expert_bytes = u32::try_from(rb * t.ne[1])
        .map_err(|_| invalid_model(format_args!("tensor {name} exceeds the GPU stride limit")))?;
    let gs = if t.ty == T_NV4 {
        let gname = name.replace(".weight", ".gscale");
        g.tensor(&gname, &[NEXP], &[T_F32])?.file_off as u64
    } else if crate::gguf::packed::is_packed(t.ty) && t.ty != T_PK_VOCAB {
        let sname = name.replace(".weight", ".pkscale");
        let sc = g.opt(&sname).ok_or_else(|| invalid_model(format_args!("missing tensor {sname}")))?;
        sc.file_off as u64
    } else {
        0
    };
    Ok(QW {
        off: t.file_off as u64,
        row_bytes: rb as u32,
        ty: t.ty,
        rows: t.ne[1] as u32,
        k: t.ne[0] as u32,
        expert_bytes: u64::from(expert_bytes),
        gs,
    })
}

fn validate_vocab(g: &Gguf, unpadded: u64, padded: usize) -> io::Result<usize> {
    let token_count = match g.kv.get("tokenizer.ggml.tokens") {
        Some(Value::AS(tokens)) => tokens.len(),
        _ => return Err(invalid_model("missing GGUF tokenizer tokens")),
    };
    let type_count = match g.kv.get("tokenizer.ggml.token_type") {
        Some(Value::AI(types)) => types.len(),
        _ => return Err(invalid_model("missing GGUF tokenizer token types")),
    };
    let eos = g.uint("tokenizer.ggml.eos_token_id")?;
    check_vocab_lengths(unpadded, padded, token_count, type_count, eos)
}

pub(super) fn check_vocab_lengths(unpadded: u64, padded: usize, tokens: usize, types: usize, eos: u64) -> io::Result<usize> {
    if unpadded == 0 || unpadded > padded as u64 || unpadded != tokens as u64 || tokens != types {
        return Err(invalid_model(format_args!(
            "vocabulary length {unpadded} must fit {padded} rows and match the tokenizer's {tokens} tokens and {types} token types",
        )));
    }
    if eos >= unpadded {
        return Err(invalid_model(format_args!("EOS token ID {eos} is outside the vocabulary")));
    }
    Ok(tokens)
}

pub struct Layer {
    pub swa: bool,
    pub wq: QW, pub wgate: QW, pub wk: QW, pub wv: QW, pub wo: QW, pub wrel: QW, pub wsink: QW,
    pub kconvp: Option<QW>, pub vconvp: Option<QW>,
    pub attn_norm: i32, pub q_inp_norm: i32, pub k_inp_norm: i32, pub v_inp_norm: i32,
    pub attn_res_query: i32, pub n_attn_q: u32,
    pub ffn_res_query: u32, pub ffn_norm: u32,
    pub q_clip: u32, pub rel_clip: u32, pub rel_bias: u32, pub k_conv: u32, pub v_conv: u32,
    pub attn_post_conv: u32, pub ffn_post_conv: u32,
    pub router: u32, pub exp_bias: u32,
    pub gu: QW, pub dn: QW,
}

pub struct LoopW { pub msg_query: u32, pub down: [u32; 4], pub gain: [u32; 4], pub forget: [u32; 4] }

/// dev: INK_SIDE_F16=1 keeps a GGUF's router and loop matrices as f16 instead of rounding them to BF16.
pub(super) fn side_f16() -> bool { std::env::var("INK_SIDE_F16").is_ok_and(|v| v == "1") }

/// f32 to IEEE half, for values that are already halves; panics on any other, so nothing is rounded silently.
fn half_bits(x: f32) -> u16 {
    let b = x.to_bits();
    let (s, e, m) = ((b >> 16) as u16 & 0x8000, ((b >> 23) & 255) as i32 - 127, b & 0x7f_ffff);
    if x == 0.0 { return s; }
    assert!((-24..16).contains(&e), "{x} is not a half");
    if e >= -14 {
        assert_eq!(m & 0x1fff, 0, "{x} is not a half");
        return s | (((e + 15) as u16) << 10) | (m >> 13) as u16;
    }
    let (full, sh) = (m | 0x80_0000, (-1 - e) as u32);
    assert_eq!(full & ((1 << sh) - 1), 0, "{x} is not a half");
    s | (full >> sh) as u16
}

pub(super) struct Pb { data: Vec<u8> }
impl Pb {
    /// Appends `bytes` at the next 256-byte boundary and returns their byte offset.
    pub(super) fn raw(&mut self, bytes: &[u8]) -> u32 {
        self.align();
        let off = self.data.len() as u32;
        self.data.extend_from_slice(bytes);
        off
    }
    fn align(&mut self) { while !self.data.len().is_multiple_of(256) { self.data.push(0); } }
    fn f32(&mut self, g: &Gguf, name: &str, shape: &[usize]) -> io::Result<u32> {
        let t = g.tensor(name, shape, &[T_F32])?;
        self.align();
        let off = self.data.len() as u32;
        self.data.extend_from_slice(g.bytes(t));
        Ok(off)
    }
    /// F32 -> BF16 (round to nearest even). Lossless for this model's bf16-origin matrices.
    fn bf16(&mut self, g: &Gguf, name: &str, shape: &[usize]) -> io::Result<u32> {
        let t = g.tensor(name, shape, &[T_F32])?;
        self.align();
        let off = self.data.len() as u32;
        for &c in g.bytes(t).as_chunks::<4>().0 {
            let u = u32::from_le_bytes(c);
            let r = u.wrapping_add(0x7FFF + ((u >> 16) & 1)) >> 16;
            self.data.extend_from_slice(&(r as u16).to_le_bytes());
        }
        Ok(off)
    }
    /// The router and loop-controller matrices, 16 bits a weight in the engine's `side_type`: BF16 from a GGUF's f32. A
    /// packed file has them as f16, and some were retrained there, so BF16 would round them; they are kept as they are.
    fn half(&mut self, g: &Gguf, name: &str, shape: &[usize]) -> io::Result<u32> {
        if g.packed.is_none() {
            if !side_f16() { return self.bf16(g, name, shape); }
            // dev: a GGUF written from a packed file has the f16 values widened to f32, so this is exact
            let t = g.tensor(name, shape, &[T_F32])?;
            let b: Vec<u8> = g.bytes(t).as_chunks::<4>().0.iter().flat_map(|c| half_bits(f32::from_le_bytes(*c)).to_le_bytes()).collect();
            return Ok(self.raw(&b));
        }
        Ok(self.raw(g.bytes(g.tensor(name, shape, &[T_F16])?)))
    }
    /// A small matrix that a GGUF quantizes and a packed file keeps as floats. The float form goes into the parameter
    /// buffer as BF16, which every matrix kernel already reads from there (`T_BF16`). The shipped ones are BF16 values,
    /// so nothing is lost (`tests/packed-model.sh` checks it).
    fn small(&mut self, g: &Gguf, name: &str, shape: &[usize; 2], types: &[u32]) -> io::Result<QW> {
        if g.packed.is_none() { return qw(g, name, shape, types); }
        let off = self.bf16(g, name, shape)?;
        let row_bytes = (shape[0] * 2) as u32;
        Ok(QW {
            off: u64::from(off), row_bytes, ty: T_BF16, rows: shape[1] as u32, k: shape[0] as u32,
            expert_bytes: u64::from(row_bytes) * shape[1] as u64, gs: 0,
        })
    }
}

/// CPU-validated GGUF model image ready to bind onto Metal after `enter_inky_mode()`.
pub struct PreparedModel {
    path: String,
    max_ctx: usize,
    t0: std::time::Instant,
    pub g: Gguf,
    pb: Pb,
    layers: Vec<Layer>,
    loops: Vec<LoopW>,
    tok_embd: QW,
    tok_norm: u32,
    output: QW,
    output_norm: u32,
    output_res_query: u32,
    pub(crate) n_vocab: usize,
    eps: f32,
    log_alpha: f32,
    log_floor: f32,
    situ_beta: f32,
    situ_lbeta: f32,
    wscale: f32,
    softcap: f32,
    slot_kind: Vec<(bool, usize)>,
        lender: Option<Gguf>,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A GGUF of one tensor, `t`, of eight weights.
    fn one_tensor(ty: u32, data: &[u8]) -> Gguf {
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend(1u64.to_le_bytes());
        b.extend(0u64.to_le_bytes());
        crate::gguf::test_builder::push_str(&mut b, "t");
        b.extend(1u32.to_le_bytes());
        b.extend(8u64.to_le_bytes());
        b.extend(ty.to_le_bytes());
        b.extend(0u64.to_le_bytes());
        b.resize(b.len().next_multiple_of(32), 0);
        b.extend(data);
        Gguf::open_bytes(&b).unwrap()
    }

    #[test]
    fn an_f16_side_matrix_in_a_gguf_is_refused_not_rounded() {
        let mut pb = Pb { data: Vec::new() };
        assert!(pb.half(&one_tensor(T_F32, &[0; 32]), "t", &[8]).is_ok());
        assert!(pb.half(&one_tensor(T_F16, &[0; 16]), "t", &[8]).is_err());
    }

    #[test]
    fn a_packed_file_is_refused_until_its_kernels_exist() {
        assert_eq!(check_runnable(true).is_ok(), PACKED_KERNELS);
        assert!(check_runnable(false).is_ok());
    }
}

impl PreparedModel {
    /// Takes the experts, embedding and head of an ordinary model of the same architecture, so the packed attention path
    /// runs whole prompts without the packed expert and vocabulary kernels.
        pub fn borrow_experts_and_vocabulary(mut self, from: PreparedModel) -> PreparedModel {
        for (l, f) in self.layers.iter_mut().zip(&from.layers) { (l.gu, l.dn) = (f.gu, f.dn); }
        (self.tok_embd, self.output) = (from.tok_embd, from.output);
        self.lender = Some(from.g);
        self
    }

    #[cfg(test)]
    pub fn into_engine(self, kv8: bool, chunk: usize) -> io::Result<Engine> {
        let mode = if kv8 { crate::blocks::KvMode::Kv8 } else { crate::blocks::KvMode::Fp16 };
        self.into_engine_mode(mode, chunk)
    }

    pub fn into_engine_mode(mut self, mode: crate::blocks::KvMode, chunk: usize) -> io::Result<Engine> {
                check_runnable(self.g.packed.is_some() && self.lender.is_none())?;
        let kv8 = mode == crate::blocks::KvMode::Kv8;
        let kv4 = mode == crate::blocks::KvMode::Kv4;
        let exact = !kv8 && !kv4 && EXACT.load(std::sync::atomic::Ordering::Relaxed);
        let (chip, mem) = crate::tuning::this_machine();
        let tuning = crate::tuning::select(&chip, mem);
        let use_mpp = Engine::effective_use_mpp_for_tuning(
            DISABLE_MPP.load(std::sync::atomic::Ordering::Relaxed),
            tuning.use_mpp,
        );
        let projections =
            self.g.packed.as_ref().map(|p| super::packed::PackedProjections::build(&self.g, p, &self.layers, &mut self.pb));
        self.pb.data.extend(std::iter::repeat_n(0u8, 128 * NREL * 4)); // k_attn_h reads up to 95 rows past a relative-bias table
        let k_dc_rot_off = if kv4 {
            let align = (256 - (self.pb.data.len() % 256)) % 256;
            self.pb.data.extend(std::iter::repeat_n(0u8, align));
            let off = u32::try_from(self.pb.data.len()).expect("PB k_dc_rot_off fits u32");
            self.pb.data.extend(std::iter::repeat_n(0u8, N_SLOT * NKV * HD * 2));
            off
        } else {
            0
        };
        let reorderings = ["INK_TC_EXP2", "INK_TC_LAZY_RESCALE"];
        let [tc_exp2, tc_lazy] = reorderings.map(super::switches::env);
        let asked = |name: &&str| std::env::var(name).is_ok_and(|v| v == "1");
        if !kv8 && reorderings.iter().any(asked) {
            eprintln!("[inky] tensor-core prefill softmax reordering refused: KV8 only (--kv8); this cache keeps the exact order");
        }
        // which reorderings this library compiles (`/metrics` `fast_path_tc_exp2_dispatches_total`, ...): set for every
        // library, so a later FP16/KV4 engine clears a KV8 one's flags
        let compiled = super::tc_softmax_defines(kv8, tc_exp2, tc_lazy);
        let relaxed = std::sync::atomic::Ordering::Relaxed;
        super::fast_paths::EXPOSURE.exp2_compiled.store(compiled.contains("TC_ATT_EXP2"), relaxed);
        super::fast_paths::EXPOSURE.lazy_rescale_compiled.store(compiled.contains("TC_ATT_LAZY_RESCALE"), relaxed);
        let kv_header = if kv4 {
            format!("#define KV4 1\n#define KV4_DC_OFF {k_dc_rot_off}u\n")
        } else if kv8 {
            let softmax = super::tc_softmax_defines(kv8, tc_exp2, tc_lazy);
            if !softmax.is_empty() {
                eprintln!("[inky] tensor-core prefill softmax reordered: {}", softmax.trim_end().replace('\n', ", "));
            }
            format!("#define KV8 1\n{softmax}")
        } else {
            String::new()
        };
        let src = format!(
            "{}{}{}\n{}\n{}\n{}\n{}",
            if projections.is_some() || side_f16() { format!("#define SIDE_F16 1\n{kv_header}") } else { kv_header },
            if !use_mpp { "#define NO_MPP 1\n" } else { "" },
            include_str!("../kernels.metal"),
            include_str!("../prefill.metal"),
            include_str!("../bench_kernels.metal"),
            include_str!("../lora.metal"),
            if projections.is_some() { include_str!("../n2_attn.metal") } else { "" }
        );
        let kvb = mode.kvb_tag() as usize;
        let kv_row_bytes = mode.row_bytes() as usize;
        let gpu = Gpu::new_with_lang(&src, if use_mpp { KERNELS } else { KERNELS_NON_MPP }, use_mpp);
        if self.g.map_len() > gpu.dev.maxBufferLength() {
            return Err(invalid_model("GGUF exceeds the Metal buffer size limit"));
        }
        let w = gpu.buffer_nocopy(self.g.ptr(), self.g.map_len());
        let pbuf = gpu.buffer_with(&self.pb.data);
        if projections.is_some() && !use_mpp {
            return Err(invalid_model("packed weights need the tensor kernels of an M5 or later"));
        }
        let packed = projections;
        if packed.is_some() {
            for name in super::packed::PACKED_KERNEL_NAMES { gpu.pso(name); }
        }
                let lender = self.lender.take().map(|g| (gpu.buffer_nocopy(g.ptr(), g.map_len()), g));
        let lora = {
            use crate::lora::Proj;
            let layers = &self.layers;
            crate::lora::Registry::from_env(
                &gpu,
                layers.len(),
                |l, p| {
                    let w = match p {
                        Proj::Q => &layers[l].wq,
                        Proj::K => &layers[l].wk,
                        Proj::V => &layers[l].wv,
                        Proj::O => &layers[l].wo,
                    };
                    (w.k as usize, w.rows as usize)
                },
                64,
            )?
        };

        let max_split = super::split_scratch_slots(self.max_ctx);
        let ar = Arena::new(max_split, N_VOCAB_PAD);
        // the batch arena is allocated when a prefill needs it and released when generation starts
        let act = gpu.buffer(ar.total as usize * 4);
        let ctr = gpu.buffer(4096 * 4);
        eprintln!(
            "[inky] loaded {} ({:.1} GiB mapped, {:.1} MiB params) in {:.2?}",
            self.path.rsplit('/').next().unwrap_or(&self.path),
            self.g.file_len() as f64 / (1u64 << 30) as f64,
            self.pb.data.len() as f64 / (1 << 20) as f64,
            self.t0.elapsed()
        );
        // KV_CAP0 positions is one block. Further slots come from `BlockPool::grow`.
        // Default (`--sparse-topk` unset) allocates 0 sketch bytes and 0 sketch `MTLBuffer`.
        let init_sparse_topk = match SPARSE_TOPK.load(std::sync::atomic::Ordering::Relaxed) {
            0 => None,
            k => Some(k),
        };
        let block_pool = std::cell::RefCell::new(crate::blocks::BlockPools::gpu_mode_with_sketches(
            &gpu.dev,
            1,
            1,
            mode,
            init_sparse_topk.is_some(),
        ));
        let blocked_slab = Rc::new(RefCell::new(BlockedSlab::new(self.max_ctx.div_ceil(crate::blocks::BLOCK))));
        let mut eng = Engine {
            eps: self.eps, log_alpha: self.log_alpha, log_floor: self.log_floor,
            situ_beta: self.situ_beta, situ_lbeta: self.situ_lbeta, wscale: self.wscale, softcap: self.softcap,
            packed,
                        lender,
            g: self.g, gpu, w, pb: pbuf, act: std::cell::RefCell::new(act),
            slot_kind: self.slot_kind, qcap: RefCell::new(None), ctr, layers: self.layers, loops: self.loops,
            tok_embd: self.tok_embd, tok_norm: self.tok_norm, output: self.output,
            output_norm: self.output_norm, output_res_query: self.output_res_query,
            ar, abase: Cell::new(0), dstart: Cell::new(0), kv8, kv4, exact, kvb, kv_row_bytes, k_dc_rot_off,
            ba: Default::default(), chunk,
            use_mpp,
            kv_window_pct: tuning.kv_window_pct,
            decode_splits: tuning.decode_splits,
            tensor: use_mpp,
            hgemm: Engine::resolve_effective_hgemm(use_mpp, super::switches::env("INK_NO_HGEMM"), true),
            lora,
            sep_comb: !super::switches::env("INK_FUSE_COMB"),
            sep_topk: super::switches::env("INK_SEP_TOPK"),
            tail: std::cell::Cell::new(!super::switches::env("INK_NO_TAIL")),
            per_span_logits: std::cell::Cell::new(super::switches::env("INK_PER_SPAN_LOGITS")),
            packed_verify_head: Cell::new(false),
            packed_verify_batches: Cell::new(0),
            mixed_tail: std::cell::Cell::new(super::switches::env("INK_MIXED_TAIL_TRIM")),
            mixed_tail_plans: std::cell::Cell::new(0),
            skip: Default::default(), stop: std::cell::Cell::new(usize::MAX), done: std::cell::Cell::new(0),
            last_out: Default::default(), last_mid: Default::default(),
            max_ctx: self.max_ctx, n_vocab: self.n_vocab,
            verify_keep: RefCell::new(None), verify_record: Cell::new(false),
            span_keep: RefCell::new(None), span_keep_record: Cell::new(false),
            pinned_nonterminal_steps: RefCell::new(Vec::new()),
            #[cfg(test)]
            test_drop_witness: RefCell::new(None),
            block_pool,
            blocked_slab,
            loopcd_omega: Cell::new(0.0),
            never_tok: Cell::new(u32::MAX),
            early_cbs: RefCell::new(Vec::new()),
            guided_logit_rows: Cell::new(0),
            lg_weak: RefCell::new(None),
            no_grp_dec: Cell::new(super::switches::env("INK_NO_GRP_DEC")),
            no_grp_moe: Cell::new(super::switches::env("INK_NO_GRP_MOE")),
            no_gemm_dec: Cell::new(super::switches::env("INK_NO_GEMM_DEC")),
            q8_four_outputs: Cell::new(super::switches::env("INK_Q8_FOUR_OUTPUTS")),
            full_attn_budget: Cell::new(match FULL_ATTN_BUDGET.load(std::sync::atomic::Ordering::Relaxed) {
                0 => None,
                b => Some(b),
            }),
            sparse_topk: Cell::new(init_sparse_topk),
            sparse_anchors: Cell::new(SPARSE_ANCHORS.load(std::sync::atomic::Ordering::Relaxed)),
            sparse_min_ctx: Cell::new(SPARSE_MIN_CTX.load(std::sync::atomic::Ordering::Relaxed)),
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
            sparse_prefill: sparse_prefill::SparsePrefillState::from_env(),
            verify_sparse: RefCell::new(None),
            verify_sparse_bufs: RefCell::new(Vec::new()),
            #[cfg(test)]
            test_logit_target: Cell::new(None),
            #[cfg(test)]
            test_pin_full_after_prefill: Cell::new(false),
            #[cfg(test)]
            test_pinned_full_slot: Cell::new(None),
            #[cfg(test)]
            test_verify_dispatches: Cell::new(0),
            #[cfg(test)]
            test_decode_dispatches: Cell::new(0),
            #[cfg(test)]
            test_mixed_dispatches: Cell::new(0),
            moe_rg_passes: Cell::new(0),
            chunked_decode_steps: Cell::new(0),
            mix_wave_dispatches: Cell::new(0),
            batched_logits_steps: Cell::new(0),
        };
        eng.ensure_batch(64);
        let layout_ok = !eng.hgemm || eng.layout_ok();
        eng.release_batch();
        let eff_hgemm = Engine::resolve_effective_hgemm(eng.use_mpp, !eng.hgemm, layout_ok);
        if eng.hgemm && !eff_hgemm {
            eprintln!("[inky] unexpected tensor accumulator layout on this GPU/OS: using the slower prefill path");
        }
        eng.hgemm = eff_hgemm;
        if eng.packed.is_some() && !eff_hgemm {
            return Err(invalid_model("packed weights need the tensor kernels, which this GPU or an option turns off"));
        }
        if eng.hgemm {
            // build the prefill MoE kernels of this model's expert formats now, not in the first prefill
            for l in &eng.layers {
                for cls in 0..NTC {
                    eng.gpu.pso(moe_sg_kernel(cls, l.gu.ty, true));
                    eng.gpu.pso(moe_sg_kernel(cls, l.dn.ty, false));
                }
            }
        }
        if !super::switches::env("INK_NO_WARM") { eng.warm(); }
        if eng.kv4 { eng.calibrate_kv4_dc_mean()?; }
        Ok(eng)
    }
}

impl Engine {
    pub fn prefill_chunk_for(max_ctx: usize) -> Result<usize, String> {
        configured_prefill_chunk(std::env::var("INK_CHUNK"), max_ctx).map_err(str::to_owned)
    }

    /// Validate the GGUF at `path` for a context of `max_ctx` positions whose lanes are stored as `store`.
    /// `LaneStore::Contiguous` admits at most `MAX_CONTIGUOUS_CONTEXT`; `LaneStore::Pooled` admits up to
    /// `MAX_POOLED_CONTEXT`, and above `MAX_CONTIGUOUS_CONTEXT` the engine refuses `Lane::new`.
    pub fn prepare_model(path: &str, max_ctx: usize, store: LaneStore) -> io::Result<PreparedModel> {
        let prepared = Self::validate_model(path, max_ctx, store)?;
        check_runnable(prepared.g.packed.is_some())?;
        Ok(prepared)
    }

    /// [`Engine::prepare_model`] for a file this build may not be able to run.
    pub(crate) fn validate_model(path: &str, max_ctx: usize, store: LaneStore) -> io::Result<PreparedModel> {
        check_load_context(max_ctx, store)?;
        let t0 = std::time::Instant::now();
        let g = Gguf::open(path)?;
        if !matches!(g.kv.get("general.architecture"), Some(Value::S(s)) if s == "inkling2_loop") {
            return Err(invalid_model("expected inkling2_loop architecture"));
        }
        let a = |k: &str| format!("inkling2_loop.{k}");
        for (name, expected) in [
            ("embedding_length", E), ("block_count", N_PHYS), ("expert_count", NEXP),
            ("expert_used_count", TOPK), ("loop.start", LOOP_START), ("loop.end", LOOP_END),
            ("loop.count", N_PASS), ("attn_res.block_size", BLOCK), ("attention.sliding_window", EXT),
            ("attention.relative_extent", EXT), ("vocab_size", N_VOCAB_PAD),
        ] {
            let value = g.uint(&a(name))?;
            if value != expected as u64 {
                return Err(invalid_model(format_args!("{} is {value}, expected {expected}", a(name))));
            }
        }
        let swa_pat = match g.kv.get(&a("attention.sliding_window_pattern")) {
            Some(Value::AB(v)) if v.len() == N_PHYS
                && v.iter().copied().eq((0..N_PHYS).map(|i| !(i + 1).is_multiple_of(BLOCK))) => v,
            _ => return Err(invalid_model("unexpected sliding-window attention pattern")),
        };

        let n_vocab = validate_vocab(&g, g.uint(&a("vocab_size_unpadded"))?, N_VOCAB_PAD)?;
        let _ = crate::tokenizer::Tokenizer::try_load(&g)?;
        let embed_shape = [E, if g.packed.is_some() { crate::gguf::packed::VOCAB } else { N_VOCAB_PAD }];
        let tok_embd = qw(&g, "token_embd.weight", &embed_shape, &[T_Q4_K, T_Q8_0, T_PK_VOCAB])?;
        let output = qw(&g, "output.weight", &embed_shape, &[T_Q6_K, T_Q8_0, T_Q4_K, T_Q3_K, T_Q2_K, T_PK_VOCAB])?;

        let eps = g.f(&a("attention.layer_norm_rms_epsilon"))?;
        let log_alpha = g.f(&a("attention.log_scale_alpha"))?;
        let log_floor = g.f(&a("attention.log_scale_floor"))?;
        let situ_beta = g.f(&a("activation.situ_beta"))?;
        let situ_lbeta = g.f(&a("activation.situ_linear_beta"))?;
        let wscale = g.f(&a("expert_weights_scale"))?;
        let softcap = g.f(&a("final_logit_softcapping"))?;

        let mut pb = Pb { data: Vec::new() };
        let mut layers = Vec::new();
        for (i, &swa) in swa_pat.iter().enumerate() {
            let n = |s: &str| format!("blk.{i}.{s}");
            let (attn_norm, q_inp_norm, k_inp_norm, v_inp_norm, attn_res_query, n_attn_q, kconvp, vconvp) =
                if swa {
                    let query = n("attn_res_query.weight");
                    let res_query = match g.opt(&query) {
                        Some(t) => {
                            let shape: &[usize] = if t.ne.len() == 2 { &[E, 1] } else { &[E] };
                            pb.f32(&g, &query, shape)? as i32
                        }
                        None => -1,
                    };
                    (pb.f32(&g, &n("attn_norm.weight"), &[E])? as i32, -1, -1, -1, res_query, 1, None, None)
                } else {
                    (
                        -1,
                        pb.f32(&g, &n("attn_q_inp_norm.weight"), &[E])? as i32,
                        pb.f32(&g, &n("attn_k_inp_norm.weight"), &[E])? as i32,
                        pb.f32(&g, &n("attn_v_inp_norm.weight"), &[E])? as i32,
                        pb.f32(&g, &n("attn_res_query.weight"), &[E, 3])? as i32,
                        3,
                        Some(pb.small(&g, &n("attn_k_conv_proj.weight"), &[E, NKV * CONV_TAPS], &[T_Q4_K, T_Q6_K, T_Q8_0, T_Q3_K, T_Q2_K])?),
                        Some(pb.small(&g, &n("attn_v_conv_proj.weight"), &[E, NKV * CONV_TAPS], &[T_Q4_K, T_Q6_K, T_Q8_0, T_Q3_K, T_Q2_K])?),
                    )
                };
            layers.push(Layer {
                swa,
                wq: qw(&g, &n("attn_q.weight"), &[E, NH * HD], &[T_Q4_K, T_Q8_0, T_Q3_K, T_Q2_K, T_PK_A4])?,
                wgate: qw(&g, &n("attn_gate.weight"), &[E, NH * HD], &[T_Q4_K, T_Q8_0, T_Q3_K, T_Q2_K, T_PK_A4])?,
                wk: qw(&g, &n("attn_k.weight"), &[E, NKV * HD], &[T_Q4_K, T_Q8_0, T_Q3_K, T_Q2_K, T_PK_A4, T_PK_A5])?,
                wv: qw(&g, &n("attn_v.weight"), &[E, NKV * HD], &[T_Q4_K, T_Q6_K, T_Q8_0, T_Q3_K, T_Q2_K, T_PK_A4, T_PK_A5])?,
                wo: qw(&g, &n("attn_output.weight"), &[NH * HD, E], &[T_Q4_K, T_Q8_0, T_Q3_K, T_Q2_K, T_PK_A4])?,
                wrel: qw(&g, &n("attn_rel.weight"), &[E, NH * NREL], &[T_Q4_K, T_Q8_0, T_Q3_K, T_Q2_K, T_PK_A4])?,
                wsink: pb.small(&g, &n("attn_sink_proj.weight"), &[E, NH], &[T_Q4_K, T_Q8_0, T_Q3_K, T_Q2_K])?,
                kconvp, vconvp,
                attn_norm, q_inp_norm, k_inp_norm, v_inp_norm, attn_res_query, n_attn_q,
                ffn_res_query: pb.f32(&g, &n("ffn_res_query.weight"), &[E])?,
                ffn_norm: pb.f32(&g, &n("ffn_norm.weight"), &[E])?,
                q_clip: pb.f32(&g, &n("attn_q_clip.weight"), &[HD, NH])?,
                rel_clip: pb.f32(&g, &n("attn_rel_clip.weight"), &[NREL, NH])?,
                rel_bias: pb.f32(&g, &n("attn_rel_bias.weight"), &[NREL, EXT])?,
                k_conv: pb.f32(&g, &n("attn_k_conv.weight"), &[CONV_TAPS, NKV * HD])?,
                v_conv: pb.f32(&g, &n("attn_v_conv.weight"), &[CONV_TAPS, NKV * HD])?,
                attn_post_conv: pb.f32(&g, &n("attn_post_conv.weight"), &[CONV_TAPS, E])?,
                ffn_post_conv: pb.f32(&g, &n("ffn_post_conv.weight"), &[CONV_TAPS, E])?,
                router: pb.half(&g, &n("ffn_gate_inp.weight"), &[E, NEXP])?,
                exp_bias: pb.f32(&g, &n("exp_probs_b.bias"), &[NEXP])?,
                gu: qw(&g, &n("ffn_gate_up_exps.weight"), &[E, 2 * FF, NEXP], &[T_Q4_K, T_Q8_0, T_NV4, T_MX8, T_Q3_K, T_Q2_K, T_Q3_0, T_PK_TRELLIS])?,
                dn: qw(&g, &n("ffn_down_exps.weight"), &[FF, E, NEXP], &[T_Q8_0, T_Q5_0, T_NV4, T_MX8, T_Q3_0, T_PK_TRELLIS])?,
            });
        }
        let mut loops = Vec::new();
        for i in LOOP_START..LOOP_END {
            let n = |s: &str| format!("blk.{i}.{s}");
            let mut lw = LoopW {
                msg_query: pb.f32(&g, &n("loop_msg_query.weight"), &[E, 4])?,
                down: [0; 4], gain: [0; 4], forget: [0; 4],
            };
            for (c, name) in ["q", "k", "v", "ffn"].into_iter().enumerate() {
                lw.down[c] = pb.half(&g, &n(&format!("loop_{name}_ctrl_down.weight")), &[2 * E, CTRL_RANK])?;
                lw.gain[c] = pb.half(&g, &n(&format!("loop_{name}_ctrl_gain.weight")), &[CTRL_RANK, E])?;
                lw.forget[c] = pb.half(&g, &n(&format!("loop_{name}_ctrl_forget.weight")), &[CTRL_RANK, E])?;
            }
            loops.push(lw);
        }
        let tok_norm = pb.f32(&g, "token_embd_norm.weight", &[E])?;
        let output_norm = pb.f32(&g, "output_norm.weight", &[E])?;
        let output_res_query = pb.f32(&g, "output_res_query.weight", &[E])?;

        let mut slot_kind = Vec::new();
        let (mut n_swa, mut n_full) = (0usize, 0usize);
        for s in 0..N_SLOT {
            let phys = if s < N_PHYS { s } else { LOOP_START + (s - N_PHYS) % (LOOP_END - LOOP_START) };
            if layers[phys].swa { slot_kind.push((true, n_swa)); n_swa += 1; } else { slot_kind.push((false, n_full)); n_full += 1; }
        }
        if n_full != crate::blocks::FULL_PASSES {
            return Err(invalid_model(format_args!(
                "{n_full} full-attention slots, expected {}",
                crate::blocks::FULL_PASSES
            )));
        }
        Ok(PreparedModel {
            path: path.to_owned(), max_ctx, t0, g, pb, layers, loops, tok_embd, tok_norm, output, output_norm,
            output_res_query, n_vocab, eps, log_alpha, log_floor, situ_beta, situ_lbeta, wscale, softcap, slot_kind,
                        lender: None,
        })
    }
}

impl Engine {
    /// Load for a caller that builds contiguous lanes (`Lane::new`, `--kv-disk`): `max_ctx` is at most
    /// `MAX_CONTIGUOUS_CONTEXT`. Exits the process with a message on any load error.
    pub fn load(path: &str, max_ctx: usize) -> Engine {
        Self::load_store(path, max_ctx, LaneStore::Contiguous)
    }
    /// Load for a caller whose lanes above `MAX_CONTIGUOUS_CONTEXT` are all `Lane::new_blocked`: `max_ctx` is at
    /// most `MAX_POOLED_CONTEXT`. Exits the process with a message on any load error.
    pub fn load_pooled(path: &str, max_ctx: usize) -> Engine {
        Self::load_store(path, max_ctx, LaneStore::Pooled)
    }
    fn load_store(path: &str, max_ctx: usize, store: LaneStore) -> Engine {
        let chunk = configured_prefill_chunk(std::env::var("INK_CHUNK"), max_ctx).unwrap_or_else(|err| {
            eprintln!("[inky] {err}");
            std::process::exit(2);
        });
        let kv8 = KV8.load(std::sync::atomic::Ordering::Relaxed);
        let kv4 = KV4.load(std::sync::atomic::Ordering::Relaxed);
        let mode = crate::blocks::KvMode::from_flags(kv8, kv4).unwrap_or_else(|_| {
            eprintln!("[inky] --kv4 cannot be combined with --kv8");
            std::process::exit(2);
        });
        Self::prepare_model(path, max_ctx, store)
            .and_then(|prepared| prepared.into_engine_mode(mode, chunk))
            .unwrap_or_else(|err| {
                eprintln!("[inky] could not load {path}: {err}");
                std::process::exit(1);
            })
    }
    /// Load a contiguous-lane engine with explicit [`crate::blocks::KvMode`] (`Fp16`, `Kv8`, or `Kv4`).
    #[cfg(test)]
    pub fn load_with_mode(path: &str, max_ctx: usize, mode: crate::blocks::KvMode, chunk: usize) -> io::Result<Engine> {
        Self::prepare_model(path, max_ctx, LaneStore::Contiguous)?.into_engine_mode(mode, chunk)
    }
}
