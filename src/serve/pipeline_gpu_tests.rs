// GPU tests of the decode lookahead (`inky serve --pipeline-depth 2`, src/serve/pipeline.rs): through the real
// scheduler, every request's token stream and end reason are byte-identical to one step in flight.

#[derive(Clone)]
struct PipeReq {
    prompt: Vec<u32>,
    max: usize,
    temp: f32,
    top_k: usize,
    top_p: f32,
    seed: u64,
}

struct PipeRun {
    streams: Vec<(Vec<u32>, &'static str)>,
    decode_steps: u64,
    lookahead_steps: u64,
    discarded: u64,
    wall: Duration,
}

fn pipe_specials(tk: &Tokenizer) -> Specials {
    Specials {
        msg_user: special(tk, "<|message_user|>"),
        msg_model: special(tk, "<|message_model|>"),
        msg_system: special(tk, "<|message_system|>"),
        msg_tool: special(tk, "<|message_tool|>"),
        c_text: special(tk, "<|content_text|>"),
        c_think: special(tk, "<|content_thinking|>"),
        c_xml: special(tk, "<|content_xml|>"),
        c_tool: special(tk, "<|content_invoke_tool_json|>"),
        end: special(tk, "<|end_message|>"),
        end_sampling: special(tk, "<|content_model_end_sampling|>"),
    }
}

/// `n` short chat requests: varied questions (some answered in a few tokens, so they end on a stop token), varied
/// `max_tokens`, and greedy, GPU Gumbel and (every fifth request after the first `early`) host-drawn top-k sampling.
fn pipe_requests(tk: &Tokenizer, sp: &Specials, n: usize, early: usize) -> Vec<PipeReq> {
    let asks = [
        "Say hi.",
        "Count from one to thirty in words.",
        "What is 2+2? Answer with just the number.",
        "Write a haiku about rain.",
        "Name three primary colors, comma separated.",
        "Explain what a ring buffer is in two sentences.",
        "Reply with the single word: yes.",
        "List the planets of the solar system.",
        "Describe a cat in one short sentence.",
        "Write a short poem about the sea.",
        "What is the capital of France? One word.",
        "Give me five random English words.",
    ];
    let maxes = [120usize, 5, 9, 16, 120, 40, 64, 3, 120, 12, 33];
    (0..n)
        .map(|i| {
            let req = json!({
                "reasoning_effort": "none",
                "messages": [{"role": "user", "content": format!("{} (request {i})", asks[i % asks.len()])}]
            });
            let prompt = render(tk, sp, &req, "none").expect("render pipeline test prompt");
            // host-drawn lanes come with the late requests, so the first phase can look ahead
            let (temp, top_k, top_p) = match i % 5 {
                0 | 2 => (0.0, 0, 1.0),
                4 if i >= early => (0.7, 64, 0.95),
                _ => (0.8, 0, 1.0),
            };
            PipeReq { prompt, max: maxes[i % maxes.len()], temp, top_k, top_p, seed: 7000 + i as u64 }
        })
        .collect()
}

/// Run `reqs` through `scheduler` with `nlanes` lanes and `depth` decode steps in flight: the first `early` are
/// sent at once, the rest once tokens flow, so they are admitted while the others decode.
fn run_pipe_workload(
    eng: &Engine,
    tk: &Tokenizer,
    sp: Specials,
    nlanes: usize,
    depth: usize,
    reqs: &[PipeReq],
    early: usize,
) -> PipeRun {
    let (jtx, jrx) = channel::<Job>();
    let metrics = Arc::new(Mutex::new(Counters::new(Instant::now())));
    let reqs = reqs.to_vec();
    let started = Instant::now();
    let client = std::thread::spawn(move || {
        let gate = AdmissionGate::new(reqs.len(), reqs.len(), Duration::from_secs(600));
        let seen = Arc::new(AtomicUsize::new(0));
        let mut handles = Vec::new();
        let mut send = |seq: usize, r: &PipeReq| {
            let (out, events) = job_events();
            let permit = gate.try_acquire().expect("gate sized for every request");
            let job = Job::new(seq as u64, Instant::now(), r.prompt.clone(), r.max, r.temp, r.top_k, r.top_p, r.seed, 0, 0.0, 0, out, permit);
            jtx.send(job).unwrap();
            let seen = seen.clone();
            handles.push(std::thread::spawn(move || {
                let mut toks = Vec::new();
                loop {
                    match events.recv_timeout(Duration::from_secs(600)).expect("pipeline test event") {
                        Ev::Tok(t) => {
                            toks.push(t);
                            seen.fetch_add(1, Ordering::Relaxed);
                        }
                        Ev::Alive => {}
                        Ev::Done { reason, .. } => return (toks, reason),
                        Ev::Err(e) | Ev::Failed(e) => panic!("pipeline test request {seq} failed: {e}"),
                    }
                }
            }));
        };
        for (s, r) in reqs.iter().enumerate().take(early) {
            send(s, r);
        }
        while seen.load(Ordering::Relaxed) == 0 {
            std::thread::sleep(Duration::from_millis(1));
        }
        for (s, r) in reqs.iter().enumerate().skip(early) {
            send(s, r);
        }
        drop(send);
        let streams: Vec<(Vec<u32>, &'static str)> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        drop(jtx);
        streams
    });
    scheduler(
        eng,
        tk,
        sp,
        nlanes,
        jrx,
        Arc::new(AtomicUsize::new(0)),
        &metrics,
        ServeBlockCache::new(),
        None,
        None,
        Arc::new(SchedulerHealth::new(Instant::now())),
        Arc::new(DeferralCounters::default()),
        None,
        depth,
        None,
    );
    let streams = client.join().unwrap();
    let wall = started.elapsed();
    let m = metrics.lock().unwrap();
    PipeRun { streams, decode_steps: m.decode_steps, lookahead_steps: m.lookahead_steps, discarded: m.discarded_slots, wall }
}

fn pipe_engine(ctx: usize, lanes: usize) -> (Engine, Tokenizer, Specials) {
    let model = std::env::var("INKY_TEST_MODEL").unwrap_or_else(|_| crate::default_model());
    assert!(std::path::Path::new(&model).exists(), "model not found at {model}");
    let eng = Engine::load(&model, ctx);
    eng.ensure_batch(eng.chunk);
    eng.check_serve_decode(lanes).expect("serve decode capacity");
    eng.ensure_dbatch_regions(lanes, 2);
    eng.init_serve_block_pools(8u64 << 30, lanes);
    let tk = Tokenizer::load(&eng.g);
    let sp = pipe_specials(&tk);
    (eng, tk, sp)
}

/// The pipelined scheduler sends every request the same tokens and end reason as one step in flight, at 1, 8 and
/// 64 lanes, with stop tokens and length limits at mixed points, host-drawn lanes among GPU-sampled ones, and
/// requests admitted while others decode; and it does look ahead, and discards slots of lanes that stopped (at 64 lanes requests keep arriving as lanes
/// free up, so admissions drain it often).
#[test]
#[ignore = "requires local Inkling-2-Mini GGUF model on Metal GPU"]
fn serve_pipeline_depth2_streams_match_depth1() {
    let (eng, tk, sp) = pipe_engine(4096, 64);
    let mut discarded = 0;
    for (nlanes, nreq, early) in [(1usize, 3usize, 1usize), (8, 12, 6), (64, 80, 56)] {
        let reqs = pipe_requests(&tk, &sp, nreq, early);
        let one = run_pipe_workload(&eng, &tk, sp, nlanes, 1, &reqs, early);
        let two = run_pipe_workload(&eng, &tk, sp, nlanes, 2, &reqs, early);
        let stops = one.streams.iter().filter(|(_, r)| *r == "stop").count();
        let tokens: usize = one.streams.iter().map(|(t, _)| t.len()).sum();
        eprintln!(
            "[pipeline test] {nlanes} lanes, {nreq} requests ({stops} stopped on a token, {tokens} tokens): depth 1 {} \
             steps {:.2}s; depth 2 {} steps, {} looked ahead, {} slots discarded, {:.2}s",
            one.decode_steps,
            one.wall.as_secs_f64(),
            two.decode_steps,
            two.lookahead_steps,
            two.discarded,
            two.wall.as_secs_f64()
        );
        assert_eq!(one.lookahead_steps, 0, "depth 1 never looks ahead");
        for (i, (a, b)) in one.streams.iter().zip(&two.streams).enumerate() {
            assert_eq!(a, b, "{nlanes} lanes: request {i} differs between depth 1 and depth 2");
        }
        assert!(two.lookahead_steps > 0, "{nlanes} lanes: depth 2 never looked ahead");
        assert!(stops > 0, "{nlanes} lanes: the workload must stop some lanes on a token");
        discarded += two.discarded;
    }
    assert!(discarded > 0, "no lookahead slot of a stopped lane was discarded");
}
