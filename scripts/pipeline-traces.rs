// Random walks of src/serve/pipeline.rs (DecodePipeline) in a simulated serve loop, written as the TLA+ module
// DecodePipelineTraceData for specs/DecodePipelineTrace.tla. CPU-only; compiled alone by
// scripts/check-pipeline-traces.sh: `pipeline-traces SEEDS STEPS > DecodePipelineTraceData.tla`.
//
// The production bookkeeping decides what the serve decode step decides: whether a request may be admitted,
// whether an ordinary step may be committed, the lanes and region of a lookahead, which slots of a completed
// step are discarded, and when a stopped lane may be released. This driver plays the rest of the world the
// model abstracts (the GPU queue, slot contents, the logits scratch, token correctness) exactly as
// specs/DecodePipeline.tla defines it, and prints the model's variables after every action.
#[path = "pipeline.rs"]
mod pipeline;

use pipeline::{DecodePipeline, StepKind};
use std::collections::BTreeSet;
use std::fmt::Write as _;

const JOBS: usize = 3;
const SLOTS: usize = 2;
const MAX_LEN: usize = 3;
const DEPTH: usize = 2;
const PRE_REGION: u8 = pipeline::DECODE_REGIONS;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Ph {
    Wait,
    Pre,
    Run,
    Ret,
    Rel,
}

/// What the model knows of a queued step beyond the bookkeeping's record.
struct World {
    ok: BTreeSet<usize>,
    res: BTreeSet<usize>,
    done: bool,
    /// (slot, job) at commit
    jobs: Vec<(usize, usize)>,
}

struct Sim {
    book: DecodePipeline,
    len: [usize; JOBS],
    cpu: [bool; JOBS],
    slot_of: [usize; JOBS], // 0 = none, else 1-based slot
    ph: [Ph; JOBS],
    emitted: [usize; JOBS],
    bad: BTreeSet<usize>,
    dirty: [BTreeSet<usize>; SLOTS],
    world: Vec<(u64, World)>,
    lg: u64,
    race: bool,
}

fn set(s: &BTreeSet<usize>) -> String {
    let v: Vec<String> = s.iter().map(|j| (j + 1).to_string()).collect();
    format!("{{{}}}", v.join(", "))
}

impl Sim {
    fn occupant(&self, slot: usize) -> Option<usize> {
        (0..JOBS).find(|&j| self.slot_of[j] == slot + 1 && !matches!(self.ph[j], Ph::Wait | Ph::Rel))
    }
    fn world(&self, id: u64) -> &World {
        &self.world.iter().find(|(i, _)| *i == id).expect("world of a queued step").1
    }
    fn world_mut(&mut self, id: u64) -> &mut World {
        &mut self.world.iter_mut().find(|(i, _)| *i == id).expect("world of a queued step").1
    }
    fn job_of(&self, id: u64, slot: usize) -> usize {
        self.world(id).jobs.iter().find(|(s, _)| *s == slot).expect("slot in step").1
    }
    fn state(&self) -> String {
        let tup = |v: Vec<String>| format!("<<{}>>", v.join(", "));
        let ph = |p: Ph| match p {
            Ph::Wait => "\"wait\"",
            Ph::Pre => "\"pre\"",
            Ph::Run => "\"run\"",
            Ph::Ret => "\"ret\"",
            Ph::Rel => "\"rel\"",
        };
        let mut q = Vec::new();
        for s in self.book.queued() {
            let w = self.world(s.id);
            let jobs = |slots: &[usize]| -> BTreeSet<usize> { slots.iter().map(|&l| self.job_of(s.id, l)).collect() };
            q.push(format!(
                "[id |-> {}, kind |-> \"{}\", lanes |-> {}, ok |-> {}, res |-> {}, drop |-> {}, region |-> {}, reads |-> {}, done |-> {}]",
                s.id,
                if s.kind == StepKind::Decode { "dec" } else { "pre" },
                set(&jobs(&s.lanes)),
                set(&w.ok),
                set(&w.res),
                set(&jobs(&s.dropped)),
                if s.kind == StepKind::Decode { s.region } else { PRE_REGION },
                if s.host_reads { "TRUE" } else { "FALSE" },
                if w.done { "TRUE" } else { "FALSE" },
            ));
        }
        let cpu: BTreeSet<usize> = (0..JOBS).filter(|&j| self.cpu[j]).collect();
        format!(
            "[len |-> {}, cpu |-> {}, slotOf |-> {}, ph |-> {}, emitted |-> {}, bad |-> {}, dirty |-> {}, q |-> {}, lg |-> {}, race |-> {}, nextId |-> {}]",
            tup(self.len.iter().map(|v| v.to_string()).collect()),
            set(&cpu),
            tup(self.slot_of.iter().map(|v| v.to_string()).collect()),
            tup(self.ph.iter().map(|&p| ph(p).to_string()).collect()),
            tup(self.emitted.iter().map(|v| v.to_string()).collect()),
            set(&self.bad),
            tup(self.dirty.iter().map(set).collect()),
            tup(q),
            self.lg,
            if self.race { "TRUE" } else { "FALSE" },
            self.book.next_id(),
        )
    }

    fn commit_world(&mut self, id: u64, slots: &[usize], ok: BTreeSet<usize>) {
        let jobs = slots.iter().map(|&s| (s, self.occupant(s).expect("committed lane has a job"))).collect();
        self.world.push((id, World { ok, res: BTreeSet::new(), done: false, jobs }));
    }

    /// One action chosen at random among those enabled; false when none is (every job released).
    fn act(&mut self, rng: &mut Rng) -> bool {
        let mut choices: Vec<u8> = Vec::new();
        let free_slot = (0..SLOTS).find(|&s| self.occupant(s).is_none());
        if self.book.may_admit() && free_slot.is_some() && self.ph.contains(&Ph::Wait) {
            choices.push(0);
        }
        let pre: Vec<usize> = (0..JOBS)
            .filter(|&j| self.ph[j] == Ph::Pre && !self.book.in_flight(self.slot_of[j] - 1))
            .collect();
        if self.book.is_drained() && !pre.is_empty() {
            choices.push(1);
        }
        let running: Vec<usize> = (0..JOBS).filter(|&j| self.ph[j] == Ph::Run).collect();
        if self.book.is_drained() && !running.is_empty() {
            choices.push(2);
        }
        let gpu_fed = |slot: usize| self.occupant(slot).is_some_and(|j| self.ph[j] == Ph::Run && !self.cpu[j]);
        let plan = self.book.plan_lookahead(gpu_fed);
        if plan.is_some() {
            choices.push(3);
        }
        if self.book.queued().any(|s| !self.world(s.id).done) {
            choices.push(4);
        }
        if self.book.oldest().is_some_and(|s| self.world(s.id).done) {
            choices.push(5);
        }
        let releasable: Vec<usize> =
            (0..JOBS).filter(|&j| self.ph[j] == Ph::Ret && self.book.may_release(self.slot_of[j] - 1)).collect();
        if !releasable.is_empty() {
            choices.push(6);
        }
        if choices.is_empty() {
            return false;
        }
        match choices[rng.below(choices.len())] {
            0 => {
                let waiting: Vec<usize> = (0..JOBS).filter(|&j| self.ph[j] == Ph::Wait).collect();
                let j = waiting[rng.below(waiting.len())];
                self.slot_of[j] = free_slot.unwrap() + 1;
                self.ph[j] = Ph::Pre;
            }
            1 => {
                let j = pre[rng.below(pre.len())];
                let slot = self.slot_of[j] - 1;
                let id = self.book.commit_step(StepKind::Prefill, vec![slot], true);
                self.commit_world(id, &[slot], BTreeSet::from([j]));
            }
            2 => {
                // a nonempty subset of the running lanes (some may be backpressured or deferred)
                let mut lanes: Vec<usize> = running.iter().copied().filter(|_| rng.below(4) != 0).collect();
                if lanes.is_empty() {
                    lanes.push(running[rng.below(running.len())]);
                }
                let slots: Vec<usize> = lanes.iter().map(|&j| self.slot_of[j] - 1).collect();
                let reads = lanes.iter().any(|&j| self.cpu[j]);
                let id = self.book.commit_step(StepKind::Decode, slots.clone(), reads);
                self.commit_world(id, &slots, lanes.into_iter().collect());
            }
            3 => {
                let plan = plan.unwrap();
                let newest = self.book.queued().last().unwrap();
                let prev: BTreeSet<usize> = newest.lanes.iter().map(|&l| self.job_of(newest.id, l)).collect();
                let reads = plan.lanes.iter().any(|&s| self.occupant(s).is_some_and(|j| self.cpu[j]));
                let ok: BTreeSet<usize> = plan
                    .lanes
                    .iter()
                    .map(|&s| self.occupant(s).unwrap())
                    .filter(|j| prev.contains(j) && !self.cpu[*j])
                    .collect();
                let unfinished: Vec<u8> = self
                    .book
                    .queued()
                    .filter(|s| !self.world(s.id).done)
                    .map(|s| if s.kind == StepKind::Decode { s.region } else { PRE_REGION })
                    .collect();
                self.race |= unfinished.contains(&plan.region);
                let id = self.book.commit_lookahead(&plan, plan.lanes.clone(), reads);
                self.commit_world(id, &plan.lanes, ok);
            }
            4 => {
                let (id, lanes) = {
                    let s = self.book.queued().find(|s| !self.world(s.id).done).unwrap();
                    (s.id, s.lanes.clone())
                };
                let jobs: Vec<usize> = lanes.iter().map(|&l| self.job_of(id, l)).collect();
                let res: BTreeSet<usize> = self
                    .world(id)
                    .ok
                    .iter()
                    .copied()
                    .filter(|&j| self.dirty[self.slot_of[j] - 1].iter().all(|&d| d == j))
                    .collect();
                for &j in &jobs {
                    self.dirty[self.slot_of[j] - 1].insert(j);
                }
                let w = self.world_mut(id);
                w.res = res;
                w.done = true;
                self.lg = id;
            }
            5 => {
                let s = self.book.complete_oldest();
                let w = self.world.remove(self.world.iter().position(|(i, _)| *i == s.id).unwrap()).1;
                let job = |l: usize| w.jobs.iter().find(|(x, _)| *x == l).unwrap().1;
                let mut stopped = Vec::new();
                for &l in &s.lanes {
                    if s.discarded(l) {
                        continue;
                    }
                    let j = job(l);
                    let host = s.kind == StepKind::Prefill || self.cpu[j];
                    let right = w.res.contains(&j) && (!host || self.lg == s.id);
                    if !right {
                        self.bad.insert(j);
                    }
                    self.emitted[j] += 1;
                    if self.emitted[j] >= self.len[j] {
                        self.ph[j] = Ph::Ret;
                        stopped.push(l);
                    } else if self.ph[j] == Ph::Pre {
                        self.ph[j] = Ph::Run;
                    }
                }
                for l in stopped {
                    self.book.retire(l);
                }
            }
            6 => {
                let j = releasable[rng.below(releasable.len())];
                self.ph[j] = Ph::Rel;
                self.dirty[self.slot_of[j] - 1].clear();
            }
            _ => unreachable!(),
        }
        true
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let seeds: u64 = args.get(1).map_or(32, |v| v.parse().expect("SEEDS"));
    let steps: usize = args.get(2).map_or(96, |v| v.parse().expect("STEPS"));
    let mut out = String::from("---- MODULE DecodePipelineTraceData ----\nEXTENDS Sequences\nTraces == <<\n");
    let (mut lookaheads, mut discards) = (0usize, 0usize);
    for seed in 0..seeds {
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15 ^ (seed.wrapping_add(1)).wrapping_mul(0xBF58_476D_1CE4_E5B9));
        let mut sim = Sim {
            book: DecodePipeline::new(DEPTH),
            len: std::array::from_fn(|_| 1 + rng.below(MAX_LEN)),
            cpu: std::array::from_fn(|_| rng.below(4) == 0),
            slot_of: [0; JOBS],
            ph: [Ph::Wait; JOBS],
            emitted: [0; JOBS],
            bad: BTreeSet::new(),
            dirty: std::array::from_fn(|_| BTreeSet::new()),
            world: Vec::new(),
            lg: 0,
            race: false,
        };
        let mut frames = vec![sim.state()];
        for _ in 0..steps {
            let ahead = sim.book.queued().count();
            if !sim.act(&mut rng) {
                break;
            }
            if sim.book.queued().count() > ahead && ahead > 0 {
                lookaheads += 1;
            }
            discards += sim.book.queued().map(|s| s.dropped.len()).sum::<usize>();
            frames.push(sim.state());
        }
        let _ = write!(out, "  <<\n    {}\n  >>{}\n", frames.join(",\n    "), if seed + 1 < seeds { "," } else { "" });
    }
    out.push_str(">>\n====\n");
    print!("{out}");
    eprintln!("{seeds} walks: {lookaheads} lookahead commits, {discards} discarded-slot frames");
}
