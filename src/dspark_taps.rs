//! Offsets for a per-lane copy of the target visits the DSpark head reads.
//!
//! The activation arena reuses a vector once it leaves the live set, so a tap is a
//! copy taken while that visit's input is still the live one. This module only
//! plans the copy. An empty visit list copies nothing, and an unarmed step is unchanged.
//!
//! Float layout, visit-major, then span, then row, then `E`:
//! `visit_ord * n_spans * n_rows * E + span * n_rows * E + row * E`.
//! Layer visits use the looped visit index (`0..N_SLOT`). The final norm is the
//! extra visit `N_SLOT`, one row at a time, because that norm is not a packed
//! activation vector.
//!
//! `k_devcopy` reads float words from the activation arena (buffer 2) and writes
//! buffer 3. The caller rebinds buffer 3 to the tap buffer for that dispatch and
//! then rebinds the K/V buffer that was there. This module does not enqueue it.

use crate::engine::{E, N_SLOT};

/// Visit index of the final RMSNorm output (`t_layer_inp[n_layer]`).
pub const FINAL_NORM_VISIT: usize = N_SLOT;

/// One `k_devcopy`: `n` float words from activation offset `src` into tap offset `dst`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TapCopy {
    pub src: u32,
    pub dst: u32,
    pub n: u32,
}

/// Visits to keep, in storage order. Empty means off.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TapPlan {
    pub visits: Vec<u32>,
    pub n_spans: usize,
    pub n_rows: usize,
}

impl TapPlan {
    pub fn armed(&self) -> bool {
        !self.visits.is_empty() && self.n_spans > 0 && self.n_rows > 0
    }

    pub fn floats(&self) -> usize {
        if !self.armed() {
            return 0;
        }
        self.visits.len().saturating_mul(self.n_spans).saturating_mul(self.n_rows).saturating_mul(E)
    }

    pub fn ord(&self, visit: usize) -> Option<usize> {
        self.visits.iter().position(|&v| v as usize == visit)
    }

    /// Packed copy of every span at a layer visit.
    /// `vec_off` is `BArena::vec(cur)`. Spans are packed from row 0 with `n_rows` each,
    /// and `batch_rows` must equal `n_spans * n_rows`.
    pub fn visit_copy(&self, visit: usize, vec_off: u32, batch_rows: usize) -> Option<TapCopy> {
        if !self.armed() || visit == FINAL_NORM_VISIT {
            return None;
        }
        let ord = self.ord(visit)?;
        let rows = self.n_spans.checked_mul(self.n_rows)?;
        if rows != batch_rows {
            return None;
        }
        let n = rows.checked_mul(E)?;
        let dst = ord.checked_mul(n)?;
        Some(TapCopy { src: vec_off, dst: u32::try_from(dst).ok()?, n: u32::try_from(n).ok()? })
    }

    /// One token of the final norm. `src` is that row's float offset.
    pub fn norm_copy(&self, span: usize, row: usize, src: u32) -> Option<TapCopy> {
        if !self.armed() || span >= self.n_spans || row >= self.n_rows {
            return None;
        }
        let ord = self.ord(FINAL_NORM_VISIT)?;
        let dst = ((ord * self.n_spans + span) * self.n_rows + row) * E;
        Some(TapCopy { src, dst: u32::try_from(dst).ok()?, n: u32::try_from(E).ok()? })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_plan_copies_nothing() {
        let plan = TapPlan::default();
        assert!(!plan.armed());
        assert_eq!(plan.floats(), 0);
        assert!(plan.visit_copy(0, 10, 4).is_none());
        assert!(plan.norm_copy(0, 0, 3).is_none());
    }

    #[test]
    fn visit_copy_is_span_major_and_skips_a_short_batch() {
        let plan = TapPlan { visits: vec![0, 6, FINAL_NORM_VISIT as u32], n_spans: 2, n_rows: 4 };
        let rows = 2 * 4;
        let n = rows * E;
        assert_eq!(plan.floats(), 3 * n);
        assert_eq!(
            plan.visit_copy(6, 100, rows),
            Some(TapCopy { src: 100, dst: n as u32, n: n as u32 })
        );
        assert!(plan.visit_copy(6, 100, rows - 1).is_none());
        assert!(plan.visit_copy(FINAL_NORM_VISIT, 100, rows).is_none());
        assert!(plan.visit_copy(1, 100, rows).is_none());
        let norm = plan.norm_copy(1, 3, 7).unwrap();
        assert_eq!(norm.src, 7);
        assert_eq!(norm.n as usize, E);
        assert_eq!(norm.dst as usize, (2 * 2 * 4 + 1 * 4 + 3) * E);
    }
}
