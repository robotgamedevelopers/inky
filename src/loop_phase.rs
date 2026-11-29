//! Lane phase planner for the loop-phase design (docs/LOOP-PHASE.md, specs/LoopPhase.tla).
//!
//! Test-only model of a scheduler that runs each decoding lane through one loop pass per step instead of all three, so
//! lanes at different passes share a step and each physical loop layer's weights are read once for all of them. It
//! is not wired into the engine: docs/LOOP-PHASE.md shows that at a fixed lane count it reads more weight bytes per
//! token than today's lockstep step, not fewer. What it does provide is the plan a phased step would encode (which
//! row runs which physical layer with which K/V and conv slot) and a pass-event trace in the format of the review
//! checker (`tick arrival|join|pass|emit|leave|cancel ...`), so the scheduler half of the design can be checked.

use crate::engine::{LOOP_END, LOOP_START, N_PASS, N_PHYS, N_SLOT};

/// The K/V and ShortConv slot of physical layer `ip` at loop pass `pass` (the same mapping as `engine::slot_of`).
pub fn slot_of(pass: usize, ip: usize) -> usize {
    if pass == 0 || !(LOOP_START..LOOP_END).contains(&ip) {
        ip
    } else {
        N_PHYS + (pass - 1) * (LOOP_END - LOOP_START) + (ip - LOOP_START)
    }
}

/// The layer executions of loop pass `pass` of one token, in order: the prelude belongs to pass 0, the coda (and the
/// logits head and sampling) to the last pass. `(physical layer, slot)`.
pub fn pass_layers(pass: usize) -> Vec<(usize, usize)> {
    assert!(pass < N_PASS);
    let mut v = Vec::new();
    if pass == 0 {
        v.extend((0..LOOP_START).map(|ip| (ip, ip)));
    }
    v.extend((LOOP_START..LOOP_END).map(|ip| (ip, slot_of(pass, ip))));
    if pass == N_PASS - 1 {
        v.extend((LOOP_END..N_PHYS).map(|ip| (ip, ip)));
    }
    v
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Row {
    pub slot: usize,
    pub token: usize,
    pub pass: usize,
}

/// One phased step: per physical layer, the rows that run it and each row's own K/V / conv slot.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StepPlan {
    pub layers: Vec<Vec<(Row, usize)>>,
}

impl StepPlan {
    /// Rows that one read of physical layer `ip`'s weights serves this step.
    pub fn rows_on(&self, ip: usize) -> usize {
        self.layers[ip].len()
    }
}

struct Lane {
    job: String,
    want: usize,
    token: usize,
    pass: usize,
}

/// Fixed lane slots; each active lane carries its own (token, pass). A joining lane starts at pass 0 of token 0
/// whatever passes the others are at (specs/LoopPhase.tla Join); a cancelled lane's partial token is dropped.
pub struct Planner {
    lanes: Vec<Option<Lane>>,
    tick: usize,
    trace: Vec<String>,
}

impl Planner {
    pub fn new(slots: usize) -> Self {
        Planner { lanes: (0..slots).map(|_| None).collect(), tick: 0, trace: Vec::new() }
    }

    fn ev(&mut self, s: String) {
        self.trace.push(format!("{} {s}", self.tick));
    }

    pub fn arrive(&mut self, job: &str, tokens: usize) {
        assert!(tokens > 0);
        self.ev(format!("arrival {job} {tokens}"));
    }

    pub fn join(&mut self, job: &str, slot: usize, tokens: usize) {
        assert!(self.lanes[slot].is_none(), "slot {slot} is occupied");
        self.lanes[slot] = Some(Lane { job: job.to_string(), want: tokens, token: 0, pass: 0 });
        self.ev(format!("join {job} {slot}"));
    }

    pub fn cancel(&mut self, slot: usize) {
        let lane = self.lanes[slot].take().expect("cancel of an empty slot");
        self.ev(format!("cancel {} {slot}", lane.job));
    }

    pub fn active(&self) -> usize {
        self.lanes.iter().flatten().count()
    }

    /// What the next step would encode, without running it.
    pub fn plan(&self) -> StepPlan {
        let mut layers = vec![Vec::new(); N_PHYS];
        for (slot, lane) in self.lanes.iter().enumerate() {
            let Some(l) = lane else { continue };
            for (ip, kv_slot) in pass_layers(l.pass) {
                layers[ip].push((Row { slot, token: l.token, pass: l.pass }, kv_slot));
            }
        }
        StepPlan { layers }
    }

    /// Run one step: every active lane completes its current pass; a lane finishing its last pass emits its token,
    /// and leaves after its last token.
    pub fn step(&mut self) -> StepPlan {
        let plan = self.plan();
        for slot in 0..self.lanes.len() {
            let Some(l) = self.lanes[slot].as_mut() else { continue };
            let (job, token, pass) = (l.job.clone(), l.token, l.pass);
            let emit = pass + 1 == N_PASS;
            if emit {
                l.pass = 0;
                l.token += 1;
            } else {
                l.pass += 1;
            }
            let done = emit && l.token == l.want;
            self.ev(format!("pass {job} {slot} {token} {pass}"));
            if emit {
                self.ev(format!("emit {job} {slot} {token}"));
            }
            if done {
                self.lanes[slot] = None;
                self.ev(format!("leave {job} {slot}"));
            }
        }
        self.tick += 1;
        plan
    }

    pub fn trace(&self) -> &[String] {
        &self.trace
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn passes_cover_every_slot_once() {
        let mut seen = vec![0usize; N_SLOT];
        for p in 0..N_PASS {
            for (_, s) in pass_layers(p) {
                seen[s] += 1;
            }
        }
        assert!(seen.iter().all(|&c| c == 1), "{seen:?}");
        assert_eq!((0..N_PASS).map(|p| pass_layers(p).len()).sum::<usize>(), N_SLOT);
    }

    /// The trace checks the review checker's serial-order rules in Rust (each token's passes 0..N_PASS in order, one
    /// emission after the last pass, release only after the last token), on an odd-occupancy run with joins, a
    /// mid-token cancel, slot reuse and a one-lane drain.
    fn check_trace(trace: &[String]) {
        use std::collections::HashMap;
        let mut want: HashMap<String, usize> = HashMap::new();
        let mut at: HashMap<String, (usize, usize, usize)> = HashMap::new(); // slot, token, passes
        let mut owner: HashMap<usize, String> = HashMap::new();
        for line in trace {
            let f: Vec<&str> = line.split_whitespace().collect();
            let job = f[2].to_string();
            let n = |i: usize| f[i].parse::<usize>().unwrap();
            match f[1] {
                "arrival" => assert!(want.insert(job, n(3)).is_none()),
                "join" => {
                    assert!(owner.insert(n(3), job.clone()).is_none(), "{line}");
                    at.insert(job, (n(3), 0, 0));
                }
                "pass" => {
                    let a = at.get_mut(&job).unwrap();
                    assert_eq!((a.0, a.1, a.2), (n(3), n(4), n(5)), "{line}");
                    a.2 += 1;
                }
                "emit" => {
                    let a = at.get_mut(&job).unwrap();
                    assert_eq!((a.2, a.1), (N_PASS, n(4)), "{line}");
                    a.1 += 1;
                    a.2 = 0;
                }
                "leave" | "cancel" => {
                    let a = at.remove(&job).unwrap();
                    if f[1] == "leave" {
                        assert_eq!(a.1, want[&job], "{line}");
                    }
                    assert_eq!(owner.remove(&n(3)), Some(job));
                }
                k => panic!("unknown event {k}"),
            }
        }
        assert!(at.is_empty() && owner.is_empty(), "not drained");
    }

    fn workload() -> Planner {
        let mut p = Planner::new(3);
        p.arrive("A", 2);
        p.arrive("B", 1);
        p.join("A", 0, 2);
        p.step();
        p.join("B", 1, 1);
        p.arrive("C", 1);
        p.join("C", 2, 1);
        p.step();
        p.cancel(1); // B mid-token: its pass-0 work is dropped
        p.arrive("D", 1);
        p.join("D", 1, 1); // slot reuse
        while p.active() > 0 {
            p.step();
        }
        p
    }

    #[test]
    fn odd_occupancy_trace_is_serial_per_lane() {
        let p = workload();
        check_trace(p.trace());
        // `cargo test loop_phase -- --nocapture` prints the trace for the review checker
        println!("{}", p.trace().join("\n"));
    }

    #[test]
    fn rows_carry_their_own_pass_slot() {
        let mut p = Planner::new(3);
        p.join("A", 0, 1);
        p.step();
        p.join("B", 1, 1);
        let plan = p.plan();
        // physical layer 6 runs A at pass 1 (slot 24) and B at pass 0 (slot 6) in one weight read
        let l6: Vec<(usize, usize, usize)> = plan.layers[6].iter().map(|(r, s)| (r.slot, r.pass, *s)).collect();
        assert_eq!(l6, vec![(0, 1, N_PHYS), (1, 0, 6)]);
        assert_eq!(plan.rows_on(0), 1); // prelude: B only
        assert_eq!(plan.rows_on(N_PHYS - 1), 0); // coda: nobody at the last pass
    }

    /// The design's null result in row counts: over whole tokens at a fixed lane count, the phased step serves a loop
    /// layer's weights to exactly as many rows per read as lockstep does, and the prelude / coda to a third as many.
    #[test]
    fn rows_per_weight_read_do_not_grow() {
        let n = 30usize;
        let mut p = Planner::new(n);
        // three staggered groups of ten lanes, steady state (long jobs)
        for g in 0..N_PASS {
            for i in 0..n / N_PASS {
                p.join(&format!("j{g}_{i}"), g * (n / N_PASS) + i, 1000);
            }
            if g + 1 < N_PASS {
                p.step();
            }
        }
        let (mut loop_rows, mut loop_reads, mut edge_rows, mut edge_reads) = (0, 0, 0, 0);
        for _ in 0..(3 * N_PASS) {
            let plan = p.step();
            for ip in 0..N_PHYS {
                let r = plan.rows_on(ip);
                if r == 0 {
                    continue;
                }
                if (LOOP_START..LOOP_END).contains(&ip) {
                    loop_rows += r;
                    loop_reads += 1;
                } else {
                    edge_rows += r;
                    edge_reads += 1;
                }
            }
        }
        // lockstep with n lanes: every read serves n rows
        assert_eq!(loop_rows, loop_reads * n);
        assert_eq!(edge_rows * N_PASS, edge_reads * n);
    }
}
