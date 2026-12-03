//! Per-row sparse block lists for a blocked verify span.
//!
//! Each query row at `p0 + r` uses `sparse_plan_at` for that position, the same plan a
//! single-token decode would. The selected ids are step scratch. Acceptance and rollback
//! do not read them. Serve lanes are `Lane::new_blocked`; a Layer 2 verify stays on the
//! dense fixed kernel.

use super::{AttnSparseDecArgs, BArena, CombineArgs, DevCopyArgs, Enc, Engine, PreparedAttnArgs, ScoreFullSketchArgs, SparseDecTask, Span, C_ATTN, C_COMB, C_KVPREP, HD, NH, NKV};
use objc2_metal::MTLBuffer;

#[derive(Clone, Debug)]
pub(super) struct VerifySparseRow {
    pub span_idx: u32,
    pub batch_row: u32,
    pub nsplit: u32,
    pub kv_cur_off: u32,
    pub part_off: u32,
}

#[derive(Clone, Debug)]
pub(super) struct VerifySparseMeta {
    pub tasks_u32_off: u32,
    pub sel_u32_base: u32,
    pub pass_sel_stride: u32,
    pub n_tasks: u32,
    pub max_total_blks: usize,
    pub rows: Vec<VerifySparseRow>,
    /// Contiguous task ranges. A later chunk reuses `b.part` only after the earlier chunk's combine.
    pub chunks: Vec<(usize, usize)>,
}

impl Engine {
    /// Build one `SparseDecTask` per verify row whose plan is not passthrough, and upload the
    /// descriptors once. Later layers read the same offsets; the scorer rewrites the selected
    /// ids on the GPU between those layers.
    pub(super) fn build_verify_sparse_tasks(&self, spans: &[Span], row0: &[usize]) -> Option<VerifySparseMeta> {
        if spans.is_empty() || !spans[0].lane.use_blocks.get() || self.sparse_topk().is_none() {
            return None;
        }
        let b = self.ba.get();
        let qstride = if self.hgemm { NH * HD / 2 } else { NH * HD };
        let flags = (self.hgemm as u32) | (((!self.hgemm) as u32) << 1);
        let mut plans: Vec<(usize, usize, usize, super::SparseDecodePlan, u32)> = Vec::new();
        for (si, sp) in spans.iter().enumerate() {
            let slot_idx = sp.lane.blocked_slot.as_ref().expect("blocked verify lane").slot_idx;
            let bt_full_base = {
                let slab = self.blocked_slab.borrow();
                u32::try_from(slab.bt_u64_base(slot_idx, false)).expect("bt_full_base fits u32")
            };
            for r in 0..sp.t {
                let pos = sp.p0 + r;
                let plan = self.sparse_plan_at(pos);
                if plan.passthrough {
                    continue;
                }
                plans.push((si, r, row0[si] + r, plan, bt_full_base));
            }
        }
        if plans.is_empty() {
            return None;
        }
        let kv_base = (b.end as usize).div_ceil(64) * 64;
        if !self.hgemm {
            let need = kv_base + plans.len() * 2 * NKV * HD;
            self.ensure_act_bytes(need * 4);
        }
        let part_slots = b.part_slots as usize;
        let mut tasks: Vec<SparseDecTask> = Vec::with_capacity(plans.len());
        let mut rows: Vec<VerifySparseRow> = Vec::with_capacity(plans.len());
        let mut task_blks: Vec<(usize, usize)> = Vec::with_capacity(plans.len());
        let mut chunks: Vec<(usize, usize)> = Vec::new();
        let mut chunk_start = 0usize;
        let mut cursor = 0usize;
        let mut pass_sel_stride = 0usize;
        let mut max_total_blks = 0usize;
        for (si, _r, batch_row, plan, bt_full_base) in plans {
            if plan.nsplit > part_slots {
                panic!(
                    "sparse verify row needs {} partial splits and the batch arena has {part_slots}",
                    plan.nsplit
                );
            }
            if cursor > 0 && cursor + plan.nsplit > part_slots {
                chunks.push((chunk_start, tasks.len() - chunk_start));
                chunk_start = tasks.len();
                cursor = 0;
            }
            let sel_out_base = pass_sel_stride;
            pass_sel_stride += NKV * plan.total_sel_blocks;
            max_total_blks = max_total_blks.max(plan.total_blocks);
            let task_index = tasks.len();
            let kv_cur_off = if self.hgemm {
                0
            } else {
                u32::try_from(kv_base + task_index * 2 * NKV * HD).expect("kv_cur_off fits u32")
            };
            let part_off = b.part + (cursor as u32) * (NH * (HD + 2)) as u32;
            cursor += plan.nsplit;
            task_blks.push((sel_out_base, plan.total_sel_blocks));
            rows.push(VerifySparseRow {
                span_idx: si as u32,
                batch_row: batch_row as u32,
                nsplit: plan.nsplit as u32,
                kv_cur_off,
                part_off,
            });
            tasks.push(SparseDecTask {
                span_idx: si as u32,
                pos: (spans[si].p0 + (batch_row - row0[si])) as u32,
                bt_full_base,
                anchor_blks: plan.anchor_blocks as u32,
                far_start_blk: plan.far_start_blk as u32,
                n_far_blks: plan.n_far_blocks as u32,
                recent_start_blk: plan.recent_start_blk as u32,
                total_blks: plan.total_blocks as u32,
                top_k: plan.top_k as u32,
                total_sel_blks: plan.total_sel_blocks as u32,
                blks_per_split: plan.blks_per_split as u32,
                nsplit: plan.nsplit as u32,
                sel_out_base: sel_out_base as u32,
                qp_off: b.qp + (batch_row * qstride) as u32,
                rp_off: b.rp + (batch_row * NH * super::NREL) as u32,
                sink_off: b.sink + (batch_row * NH) as u32,
                kv_cur_off,
                part_off,
                kv_cap: 0,
                flags,
            });
        }
        if tasks.len() > chunk_start {
            chunks.push((chunk_start, tasks.len() - chunk_start));
        }
        let task_words = std::mem::size_of::<SparseDecTask>() / 4;
        let tasks_u32_len = tasks.len() * task_words;
        let sel_base = tasks_u32_len.div_ceil(64) * 64;
        let total_u32 = sel_base + crate::blocks::FULL_PASSES * pass_sel_stride;
        let sbuf = self.ensure_sparse_buf(total_u32);
        unsafe {
            std::ptr::copy_nonoverlapping(
                tasks.as_ptr(),
                (sbuf.contents().as_ptr() as *mut u32) as *mut SparseDecTask,
                tasks.len(),
            );
        }
        self.last_sparse_meta.set((tasks.len(), pass_sel_stride, sel_base));
        *self.last_sparse_task_blks.borrow_mut() = task_blks;
        Some(VerifySparseMeta {
            tasks_u32_off: 0,
            sel_u32_base: sel_base as u32,
            pass_sel_stride: pass_sel_stride as u32,
            n_tasks: tasks.len() as u32,
            max_total_blks,
            rows,
            chunks,
        })
    }

    pub(super) fn ensure_act_bytes(&self, bytes: usize) {
        if self.act.borrow().length() >= bytes {
            return;
        }
        let nb = self.gpu.buffer(bytes);
        let n = self.act.borrow().length();
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.act.borrow().contents().as_ptr() as *const u8,
                nb.contents().as_ptr() as *mut u8,
                n,
            );
        }
        *self.act.borrow_mut() = nb;
    }

    /// Copy this span's current K and V into the per-row `kv_cur` slots. The fp16 path reads the
    /// current token from the cache instead, matching a decode step with `hgemm`.
    pub(super) fn copy_verify_kv_cur(&self, e: &Enc, meta: &VerifySparseMeta, span_idx: u32, b: &BArena) {
        let act = self.act.borrow().clone();
        e.buf(&act, 0, 2);
        e.buf(&act, 0, 3);
        let n = (NKV * HD) as u32;
        for row in meta.rows.iter().filter(|row| row.span_idx == span_idx) {
            let src_k = b.k + row.batch_row * n;
            let src_v = b.v + row.batch_row * n;
            let kd = DevCopyArgs { src: src_k, dst: row.kv_cur_off, n, pad: 0 };
            self.go(e, C_KVPREP, "k_devcopy", &kd, ((n as usize).div_ceil(1024), 1, 1), 1024);
            let vd = DevCopyArgs { src: src_v, dst: row.kv_cur_off + n, n, pad: 0 };
            self.go(e, C_KVPREP, "k_devcopy", &vd, ((n as usize).div_ceil(1024), 1, 1), 1024);
        }
        self.bind_pool_slabs(e, false);
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn dense_blocked_verify_row(
        &self,
        e: &Enc,
        pos: usize,
        batch_row: usize,
        b: &BArena,
        qpd: usize,
        gd: usize,
        attn_out: u32,
        kps: usize,
        nsplit: usize,
        nsplit_grid: usize,
        full_budget: u32,
        pass_idx: u32,
        rel_bias: u32,
        hatt: bool,
        tc_attn: bool,
        kv4_slot: u32,
    ) {
        let off = |base: u32, stride: usize| base + (batch_row * stride) as u32;
        let args = PreparedAttnArgs {
            pos0: pos as u32,
            window: 0,
            cap: 0,
            idx0: 0,
            k_base: pass_idx,
            v_base: 0,
            q_off: off(b.qp, qpd),
            r_off: off(b.rp, NH * super::NREL),
            sink_off: off(b.sink, NH),
            gate_off: off(b.gate, gd),
            out_off: off(attn_out, qpd),
            relbias_w: rel_bias,
            part_off: b.part,
            kps: kps as u32,
            nsplit: nsplit as u32,
            half_io: hatt as u32,
            ring: 0,
            full_budget,
            kv4_slot,
            tg_rows: 1,
            nrows: 1,
            pad: [0; 3],
        };
        if tc_attn {
            self.go(e, C_ATTN, "k_attn_tc_fixed_blk", &args, (nsplit_grid, NKV, 1), 96);
        } else {
            self.go(e, C_ATTN, "k_attn_fixed_b_blk", &args, (nsplit, NKV, 1), 128);
        }
        self.go(e, C_COMB, "k_attn_fixed_combine", &args, (NH, 1, 1), 128);
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_verify_sparse_attn(
        &self,
        e: &Enc,
        meta: &VerifySparseMeta,
        pass_idx: u32,
        rel_bias: u32,
        tc_dec: bool,
        kv4_slot: u32,
        dry_state: bool,
        b: &BArena,
    ) {
        if meta.n_tasks == 0 {
            return;
        }
        self.bind_eng(e);
        self.bind_pool_slabs(e, false);
        let bt = {
            let slab = self.blocked_slab.borrow();
            slab.bt_buf.as_ref().expect("blocked slab missing bt_buf").clone()
        };
        e.buf(&bt, 0, 8);
        let (slots_per_slab, sketch) = {
            let pools = self.block_pool.borrow();
            (
                pools.full.slots_per_slab() as u32,
                pools.full.gpu_sketch_buffer().expect("Layer 3 Full pool missing GPU sketch buffer").clone(),
            )
        };
        let sbuf = self.sparse_buf.borrow().as_ref().expect("sparse_buf missing").clone();
        e.buf(&sketch, 0, 13);
        e.buf(&sbuf, 0, 14);
        let hatt = self.hgemm;
        let qrow = if hatt { NH * HD / 2 } else { NH * HD };
        let attn_out = if hatt { b.agh } else { b.attn_g };
        let hout = (hatt as u32) | ((hatt as u32) << 1);
        let task_words = (std::mem::size_of::<SparseDecTask>() / 4) as u32;
        for &(start, len) in &meta.chunks {
            if len == 0 {
                continue;
            }
            let chunk_nsplit = meta.rows[start..start + len].iter().map(|r| r.nsplit).max().unwrap_or(1);
            let sa = ScoreFullSketchArgs {
                pass_idx,
                slots_per_slab,
                n_tasks: len as u32,
                is_paged: 1,
                tasks_u32_off: meta.tasks_u32_off + (start as u32) * task_words,
                sel_u32_base: meta.sel_u32_base,
                pass_sel_stride: meta.pass_sel_stride,
                pad0: 0,
            };
            self.go(
                e,
                C_KVPREP,
                self.sparse_scorer_kernel(meta.max_total_blks),
                &sa,
                (NKV, len, 1),
                256,
            );
            let aa = AttnSparseDecArgs {
                pass_idx,
                n_tasks: len as u32,
                is_paged: 1,
                relbias_w: rel_bias,
                tasks_u32_off: sa.tasks_u32_off,
                sel_u32_base: meta.sel_u32_base,
                pass_sel_stride: meta.pass_sel_stride,
                pad0: dry_state as u32,
            };
            self.go(
                e,
                C_ATTN,
                if tc_dec { "k_attn_tc_sparse_dec" } else { "k_attn_sparse_dec" },
                &aa,
                (chunk_nsplit as usize, NKV, len),
                if tc_dec { 96 } else { 128 },
            );
            for row in &meta.rows[start..start + len] {
                let stride = row.batch_row * qrow as u32;
                let ca = CombineArgs {
                    part_off: row.part_off,
                    nsplit: row.nsplit,
                    gate_off: b.gate + stride,
                    out_off: attn_out + stride,
                    hout,
                    pad: [kv4_slot, 0, 0],
                };
                self.go(e, C_COMB, "k_attn_combine", &ca, (NH, 1, 1), 128);
            }
        }
        self.bind_eng(e);
    }
}
