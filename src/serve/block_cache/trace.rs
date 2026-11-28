//! CPU-only trace projection of the actual serving cache. Check claims about
//! these observations in specs/ServeCacheTrace.tla.

use super::*;
use std::fmt::Write as _;

const TABLE_BLOCKS: u32 = 36;

fn tuple(items: impl IntoIterator<Item = impl ToString>) -> String {
    let items: Vec<_> = items.into_iter().map(|item| item.to_string()).collect();
    format!("<<{}>>", items.join(", "))
}

fn set(items: impl IntoIterator<Item = String>) -> String {
    let mut items: Vec<_> = items.into_iter().collect();
    items.sort_unstable();
    format!("{{{}}}", items.join(", "))
}

fn id_number(id: SealedId) -> u64 {
    id.index() + 1
}

fn kind_number(kind: BlockKind) -> u8 {
    match kind {
        BlockKind::Full => 1,
        BlockKind::Window => 2,
    }
}

fn handle(entry: BlockEntry) -> String {
    tuple([entry.slot().get(), entry.generation()])
}

fn entry_row(index: BlockIndex, entry: BlockEntry) -> String {
    tuple([
        kind_number(entry.kind()).to_string(),
        index.get().to_string(),
        handle(entry),
    ])
}

#[derive(Default)]
struct Lane {
    state: LaneBlockState,
    prompt: Vec<u32>,
}

struct Trace {
    cache: ServeBlockCache,
    pools: BlockPools,
    tables: [BlockTable; 2],
    lanes: [Lane; 2],
    rows: Vec<String>,
    /// Ghost: heads of released lanes, which a next turn may rely on (not read from the cache).
    claims: HashSet<SealedId>,
}

impl Trace {
    fn new() -> Self {
        Self {
            cache: {
                let mut cache = ServeBlockCache::new();
                cache.set_seal_reply(true);
                cache
            },
            pools: BlockPools::with_capacities(44, 40, 2).unwrap(),
            tables: std::array::from_fn(|_| BlockTable::new(TABLE_BLOCKS).unwrap()),
            lanes: std::array::from_fn(|_| Lane::default()),
            rows: Vec::new(),
            claims: Default::default(),
        }
    }

    fn row(&mut self, op: &str, lane: usize, arg: u64, cs: usize) {
        let pools = tuple([BlockKind::Full, BlockKind::Window].map(|kind| {
            let pool = self.pools.of(kind);
            tuple((1..=pool.len()).map(|slot| {
                let rec = pool.record(Slot::new(slot as u32).unwrap()).unwrap();
                tuple([
                    rec.generation(),
                    rec.length(),
                    rec.refs(),
                    if rec.sealed() { 1 } else { 0 },
                ])
            }))
        }));
        let lanes = tuple(self.lanes.iter().zip(&self.tables).map(|(lane, table)| {
            tuple([
                lane.state.written.to_string(),
                lane.state.prompt_len.to_string(),
                tuple(
                    lane.prompt
                        .chunks_exact(BLOCK)
                        .map(|block| block[BLOCK - 1]),
                ),
                tuple(lane.state.sealed.iter().copied().map(id_number)),
                set(table
                    .entries()
                    .map(|(index, entry)| entry_row(index, entry))),
                lane.state.head.map_or(0, |(id, _)| id_number(id)).to_string(),
            ])
        }));
        let tree = set(self.cache.tree.entries().into_iter().map(|(id, handles)| {
            let (parent, tokens) = self.cache.tree.trace_block(id).unwrap();
            tuple([
                id_number(id).to_string(),
                parent.map_or(0, id_number).to_string(),
                tokens[BLOCK - 1].to_string(),
                self.cache.tree.pin_count(id).to_string(),
                self.cache.tree.start_holders(id).to_string(),
                handle(handles.full()),
                handles.window().map_or("<<0, 0>>".to_string(), handle),
            ])
        }));
        let starts = set(self.cache.starts.iter().map(|(&id, start)| {
            tuple([
                id_number(id).to_string(),
                start.pos.to_string(),
                start.reasons.to_string(),
                decode_cs(&start.cs).to_string(),
                set(start
                    .entries
                    .iter()
                    .map(|&(_, index, entry)| entry_row(index, entry))),
                start.heads.to_string(),
            ])
        }));
        let claims = set(self.claims.iter().map(|&id| id_number(id).to_string()));
        self.rows.push(format!(
            "[op |-> \"{op}\", lane |-> {}, arg |-> {arg}, cs |-> {cs}, pools |-> {pools}, lanes |-> {lanes}, tree |-> {tree}, starts |-> {starts}, claims |-> {claims}]",
            lane + 1,
        ));
    }

    fn bind(&mut self, i: usize, tags: &[u32], tail: usize) {
        // Every block shares its first 63 tokens. A first-token-only walk
        // would match the wrong history at the very last token of a block.
        let prompt = tags
            .iter()
            .flat_map(|&tag| (0..63).chain(std::iter::once(tag)))
            .chain(std::iter::repeat_n(999, tail))
            .collect();
        self.bind_prompt(i, prompt);
    }

    fn bind_prompt(&mut self, i: usize, prompt: Vec<u32>) {
        let lane = &mut self.lanes[i];
        lane.prompt = prompt;
        let hit = self.cache.match_and_bind(
            &mut self.pools,
            &mut self.tables[i],
            &mut lane.state,
            &lane.prompt,
        );
        let (pos, cs) = hit.map_or((0, 0), |(pos, cs)| (pos, decode_cs(&cs)));
        self.row("bind", i, pos as u64, cs);
    }

    fn prefill(&mut self, i: usize, end: usize) {
        let lane = &mut self.lanes[i];
        let start = lane.state.written;
        self.cache
            .ensure_span_blocks(&mut self.pools, &mut self.tables[i], start, end - start)
            .unwrap();
        self.cache.finish_prefill_span(
            &mut self.pools,
            &mut self.tables[i],
            &mut lane.state,
            &lane.prompt,
            start,
            end - start,
            || (end as u32).to_le_bytes().to_vec(),
        );
        self.row("prefill", i, end as u64, 0);
    }

    /// Feed one reply token: block-local positions, the block's tag at its last position.
    fn decode(&mut self, i: usize) {
        let lane = &mut self.lanes[i];
        let pos = lane.state.written;
        lane.prompt.truncate(pos);
        lane.prompt.push(if pos % BLOCK == BLOCK - 1 { 800 + (pos / BLOCK) as u32 } else { (pos % BLOCK) as u32 });
        self.cache
            .ensure_span_blocks(&mut self.pools, &mut self.tables[i], pos, 1)
            .unwrap();
        self.cache
            .finish_decode_span(&mut self.pools, &mut self.tables[i], &mut lane.state, &lane.prompt, pos, || {
                ((pos + 1) as u32).to_le_bytes().to_vec()
            });
        self.row("decode", i, (pos + 1) as u64, 0);
    }

    fn release(&mut self, i: usize) {
        let lane = &mut self.lanes[i];
        self.claims.extend(lane.state.head.map(|(id, _)| id));
        self.cache
            .release_lane(&mut self.pools, &mut self.tables[i], &mut lane.state);
        lane.prompt.clear();
        self.row("release", i, 0, 0);
    }

    fn evict(&mut self, id: SealedId) {
        self.claims.remove(&id);
        assert!(self.cache.evict_start(&mut self.pools, id));
        self.row("evict", 0, id_number(id), 0);
    }
}

fn decode_cs(cs: &[u8]) -> usize {
    u32::from_le_bytes(cs.try_into().unwrap()) as usize
}

pub(crate) fn generate(path: &std::path::Path) {
    let long: Vec<u32> = (100..133).collect();
    let fork = [long[0], 700];
    let mut t = Trace::new();
    t.row("init", 0, 0, 0);

    t.bind(0, &long, 62);
    t.prefill(0, 2048);
    t.prefill(0, 2112);
    t.prefill(0, 2174);
    t.decode(0); // With one new token, the oldest block crosses the window boundary.
    t.decode(0); // The reply completes block 33: sealed, and the lane's head start is kept.
    for _ in 0..BLOCK {
        t.decode(0); // Completing block 34 replaces the head at 2176 with one at 2240.
    }
    let every = t.lanes[0].state.sealed[31];
    let deep = t.lanes[0].state.sealed[32];
    let head = t.lanes[0].state.head.map(|(id, _)| id);
    let mut continuation = t.lanes[0].prompt.clone();
    continuation.extend([500, 501, 502]);
    t.release(0);
    t.bind_prompt(1, continuation); // The next turn repeats the reply: it starts at the head.
    t.release(1);
    if let Some(head) = head.filter(|h| t.cache.starts.contains_key(h)) {
        t.evict(head); // Lookup and StartPoints judge a missing head, not this generator.
    }

    let mut wrong_history = long.clone();
    wrong_history[1] = fork[1];
    t.bind(1, &wrong_history, 62); // A same-length prompt with the wrong history must miss.
    t.release(1);

    // Serving a divergent prompt must replace an expired early window handle
    // while sharing the still-live full handle of the common first block.
    t.bind(1, &fork, 1);
    t.prefill(1, 128);
    let fork_tip = t.lanes[1].state.sealed[1];
    t.release(1);
    t.bind(0, &fork, 1);
    t.evict(fork_tip); // The live lane still pins this branch.
    t.release(0);
    t.bind(0, &fork, 1); // The evicted start must miss.
    t.release(0);

    t.bind(0, &long, 62);
    t.bind(1, &long, 0); // Exact checkpoint must leave the final prompt token unwritten.
    t.release(1);
    t.evict(deep);
    t.release(0); // Removes the deep tip, leaving the EVERY prefix.
    t.bind(1, &long, 62);
    t.release(1);
    t.evict(every); // Final eviction prunes the surviving ancestor chain.

    // Two lanes decode the same reply and share a head at 128 (Emma Gemini's cold review, 2).
    // Lane 1 stops at 130; lane 0 goes on to 192 and must not drop the head lane 1 holds; lane 1
    // is released and its next turn relies on that head.
    t.bind(0, &[900], 10);
    t.prefill(0, 64);
    t.prefill(0, 74);
    while t.lanes[0].state.written < 128 {
        t.decode(0);
    }
    t.bind(1, &[900], 10);
    t.prefill(1, 74);
    while t.lanes[1].state.written < 130 {
        t.decode(1);
    }
    while t.lanes[0].state.written < 192 {
        t.decode(0); // Lane 1 still holds the head at 128.
    }
    t.release(1); // Its finished turn claims the head at 128.
    t.release(0);

    let mut out = String::from("---- MODULE ServeCacheTraceData ----\nTrace == <<\n");
    writeln!(out, "{}\n>>\n====", t.rows.join(",\n")).unwrap();
    std::fs::write(path, out).unwrap();
}
