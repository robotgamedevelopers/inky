//! An optional extra exact checkpoint for a cold wave whose prompts fork before the first ordinary one.
use super::block_cache::{effective_pf_target, InflightPrefillLane};
use crate::blocks::BLOCK;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ColdPrefixMode {
    #[default]
    Off,
    Shadow,
    On,
}

#[derive(Default, Clone, Copy)]
struct Slot {
    target: usize,
    wait: Option<(usize, usize)>, // producer lane and prefix length
    seen: Option<u64>,
    rebound: Option<(u64, usize)>, // producer actually retained a checkpoint for this request
}

pub(super) struct Wave {
    mode: ColdPrefixMode,
    slots: Vec<Slot>,
}

impl Wave {
    pub(super) fn new(mode: ColdPrefixMode, lanes: usize) -> Option<Self> {
        (mode != ColdPrefixMode::Off).then(|| Self { mode, slots: vec![Slot::default(); lanes] })
    }

    /// Elect lower-numbered producers in lane order. Only consider work the normal singleflight
    /// election missed. A producer can split once per step and never also waits for a producer.
    pub(super) fn plan(
        &mut self,
        candidates: &[InflightPrefillLane<'_>],
        ordinary: &[Option<usize>],
        eligible_seq: impl Fn(usize) -> Option<u64>,
    ) -> (u64, u64) {
        for slot in &mut self.slots {
            slot.target = 0;
            slot.wait = None;
            slot.rebound = None;
        }
        let (mut observations, mut rows) = (0, 0);
        for (i, follower) in candidates.iter().enumerate() {
            let Some(seq) = eligible_seq(follower.lane) else { continue };
            if ordinary[i].is_some() || !follower.runnable || !follower.eligible_follower || follower.n_past != 0 {
                continue;
            }
            for (p, producer) in candidates[..i].iter().enumerate() {
                if producer.namespace != follower.namespace
                    || ordinary[p].is_some()
                    || !producer.runnable
                    || self.slots[producer.lane].wait.is_some()
                    || eligible_seq(producer.lane).is_none()
                {
                    continue;
                }
                // Leave the final prompt token and both normal checkpoints alone. Native cache
                // namespaces already include principal, tenant and the isolate-cache request salt.
                let limit = effective_pf_target(0, producer.pf_end).min(effective_pf_target(0, follower.pf_end));
                let max = limit.saturating_sub(1) / BLOCK * BLOCK;
                if max == 0 || producer.n_past >= max {
                    continue;
                }
                let target = self.slots[producer.lane].target;
                let depth = if target == 0 {
                    let (left, _) = producer.toks[..max].as_chunks::<BLOCK>();
                    let (right, _) = follower.toks[..max].as_chunks::<BLOCK>();
                    left.iter().zip(right).take_while(|(a, b)| a == b).count() * BLOCK
                } else if target <= max && producer.toks[..target] == follower.toks[..target] {
                    target
                } else {
                    continue;
                };
                if depth <= producer.n_past {
                    continue;
                }
                self.slots[producer.lane].target = depth;
                let slot = &mut self.slots[follower.lane];
                slot.wait = Some((producer.lane, depth));
                if slot.seen != Some(seq) {
                    slot.seen = Some(seq);
                    observations += 1;
                    rows += depth as u64;
                }
                break;
            }
        }
        (observations, rows)
    }

    pub(super) fn target(&self, lane: usize) -> Option<usize> {
        let depth = self.slots[lane].target;
        (self.mode == ColdPrefixMode::On && depth > 0).then_some(depth)
    }

    pub(super) fn waits(&self, lane: usize) -> bool {
        self.mode == ColdPrefixMode::On && self.slots[lane].wait.is_some()
    }

    pub(super) fn sealed(&mut self, lane: usize, depth: usize) {
        debug_assert_eq!(self.target(lane), Some(depth));
        for slot in &mut self.slots {
            if slot.wait == Some((lane, depth)) {
                slot.rebound = slot.seen.map(|seq| (seq, depth));
            }
        }
    }

    pub(super) fn reused(&mut self, lane: usize, seq: u64, depth: usize) -> bool {
        self.slots[lane].rebound.take() == Some((seq, depth))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn job(lane: usize, namespace: u64, toks: &[u32]) -> InflightPrefillLane<'_> {
        InflightPrefillLane {
            lane,
            namespace,
            toks,
            block_hashes: None,
            n_past: 0,
            pf_end: toks.len(),
            runnable: true,
            eligible_follower: true,
        }
    }

    #[test]
    fn cold_prefix_only_counts_work_after_real_seal_and_rebind() {
        let base = vec![13u32; 400];
        let mut fork = base.clone();
        fork[145] += 1;
        let c = [job(0, 1, &base), job(1, 1, &fork), job(2, 1, &fork)];
        assert!(Wave::new(ColdPrefixMode::Off, 3).is_none());
        for mode in [ColdPrefixMode::Shadow, ColdPrefixMode::On] {
            let mut wave = Wave::new(mode, 3).unwrap();
            assert_eq!(wave.plan(&c, &[None; 3], |i| Some(i as u64 + 11)), (2, 256));
            assert_eq!(wave.plan(&c, &[None; 3], |i| Some(i as u64 + 11)), (0, 0));
            assert!(!wave.reused(1, 12, 128));
            assert_eq!(wave.waits(1), mode == ColdPrefixMode::On);
            assert!(!wave.waits(0));
            if mode == ColdPrefixMode::On {
                assert_eq!(wave.target(0), Some(128));
                wave.sealed(0, 128);
                assert!(!wave.reused(2, 99, 128));
                assert!(wave.reused(1, 12, 128));
                assert!(!wave.reused(1, 12, 128));
            } else {
                assert_eq!(wave.target(0), None);
            }
        }
    }

    #[test]
    fn cold_prefix_requires_equal_tokens_and_a_runnable_exact_producer() {
        let base = vec![7u32; 200];
        let mut fork = base.clone();
        fork[90] += 1;
        let mut c = [job(0, 7, &base), job(1, 7, &fork)];
        let mut w = Wave::new(ColdPrefixMode::On, 2).unwrap();
        let seq = |i| Some(i as u64);
        assert_eq!(w.plan(&c, &[None, Some(0)], seq), (0, 0));
        assert_eq!(w.plan(&c, &[None; 2], |i| (i == 1).then_some(i as u64)), (0, 0));
        c[0].runnable = false;
        assert_eq!(w.plan(&c, &[None; 2], seq), (0, 0));
        c[0].runnable = true;
        c[0].n_past = 64;
        assert_eq!(w.plan(&c, &[None; 2], seq), (0, 0));
        c[0].n_past = 0;
        let mut unequal = base.clone();
        unequal[40] += 1;
        c[1] = job(1, 7, &unequal);
        c[0].block_hashes = Some(&[17, 17, 17]);
        c[1].block_hashes = c[0].block_hashes;
        assert_eq!(w.plan(&c, &[None; 2], seq), (0, 0));
        c[1] = job(1, 7, &fork);
        assert_eq!(w.plan(&c, &[None; 2], seq), (1, 64));
        c[0].runnable = false;
        assert_eq!(w.plan(&c, &[None; 2], seq), (0, 0));
        assert!(!w.waits(1));
    }

    #[test]
    fn cold_prefix_never_crosses_principal_tenant_or_isolated_request() {
        use super::super::derive_cache_namespace;
        let base = vec![3; 300];
        let mut fork = base.clone();
        fork[110] += 1;
        let ns = |isolate, seq, auth, tenant| derive_cache_namespace("test", isolate, seq, Some(auth), Some(tenant));
        for (a, b) in [
            (ns(false, 0, "a", "x"), ns(false, 1, "b", "x")),
            (ns(false, 0, "a", "x"), ns(false, 1, "a", "y")),
            (ns(true, 0, "a", "x"), ns(true, 1, "a", "x")),
        ] {
            let mut w = Wave::new(ColdPrefixMode::On, 2).unwrap();
            assert_eq!(w.plan(&[job(0, a, &base), job(1, b, &fork)], &[None; 2], |i| Some(i as u64)), (0, 0));
            assert!(!w.waits(1));
        }
    }
}
