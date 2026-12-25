use super::*;
use serde_json::json;

fn file(header: &serde_json::Value, data: usize) -> Vec<u8> {
    let json = header.to_string();
    let mut b = MAGIC.to_vec();
    b.extend((json.len() as u64).to_le_bytes());
    b.extend(json.as_bytes());
    b.resize(b.len().next_multiple_of(ALIGN) + data, 0);
    b
}

fn refusal<T>(r: io::Result<T>) -> String {
    r.err().expect("accepted a malformed file").to_string()
}

#[test]
fn container_refuses_each_malformation_by_name() {
    let head = json!({"format": FORMAT, "entries": []});
    let good = file(&head, 0);
    assert!(refusal(parse(&good[..4])).contains("magic"));
    assert!(refusal(parse(&good[..12])).contains("truncated"));
    let mut long = good.clone();
    long[8..16].copy_from_slice(&u64::MAX.to_le_bytes());
    assert!(refusal(parse(&long)).contains("extends beyond the file"));
    let mut broken = good.clone();
    broken[16] = b'x';
    assert!(refusal(parse(&broken)).contains("not valid JSON"));
    assert!(refusal(parse(&file(&json!({"format": "other", "entries": []}), 0))).contains("other"));
    assert!(refusal(parse(&file(&json!({"format": FORMAT}), 0))).contains("no entries"));
    assert!(refusal(parse(&good)).contains("model_type"));
    // the byte-slice entry point, which the fuzz target uses, reaches this parser too
    assert!(super::super::Gguf::open_bytes(&good).err().unwrap().to_string().contains("model_type"));
}

fn table(entries: serde_json::Value) -> io::Result<Table> {
    Table::parse(&json!({ "entries": entries }), 64, 1024)
}

#[test]
fn table_checks_size_alignment_bounds_overlap_and_names() {
    let e = |name: &str, off: u64, nbytes: u64, dtype: &str, shape: &[u64]| {
        json!({"name": name, "offset": off, "nbytes": nbytes, "dtype": dtype, "shape": shape})
    };
    let t = table(json!([e("a", 64, 8, "<f4", &[2]), e("b", 128, 8, "<f2", &[2, 2])])).unwrap();
    assert_eq!(t.at("a", "<f4", &[2]).unwrap(), 64);
    assert!(refusal(t.at("a", "<f4", &[1, 2])).contains("expected"));
    assert!(refusal(t.at("a", "<f2", &[2])).contains("expected"));
    assert!(refusal(t.at("c", "<f2", &[2])).contains("missing packed tensor c"));
    assert!(refusal(t.all_used()).contains("unexpected packed tensor b"));
    t.at("b", "<f2", &[2, 2]).unwrap();
    t.all_used().unwrap();
    for (bad, why) in [
        (e("a", 64, 9, "<f4", &[2]), "does not match"),
        (e("a", 64, 0, "<f4", &[0]), "does not match"),
        (e("a", 64, 8, "<f4", &[u64::MAX, 4]), "does not match"),
        (e("a", 64, 8, "<f8", &[1]), "unsupported dtype"),
        (e("a", 68, 8, "<f4", &[2]), "unaligned"),
        (e("a", 0, 8, "<f4", &[2]), "overlaps the header"),
        (e("a", 1024, 8, "<f4", &[2]), "beyond the file"),
        (e("a", u64::MAX - 63, 128, "<f4", &[32]), "beyond the file"),
        (e("", 64, 8, "<f4", &[2]), "without a name"),
        (json!({"name": "a", "offset": -64, "nbytes": 8, "dtype": "<f4", "shape": [2]}), "offset must be"),
    ] {
        let got = refusal(table(json!([bad])));
        assert!(got.contains(why), "{got} should say {why}");
    }
    assert!(refusal(table(json!([e("a", 64, 8, "<f4", &[2]), e("a", 128, 8, "<f4", &[2])]))).contains("duplicate"));
    assert!(refusal(table(json!([e("a", 64, 68, "<f4", &[17]), e("b", 128, 8, "<f4", &[2])]))).contains("overlap"));
}

/// A complete file: every tensor with its true shape, laid end to end. Only the small tables the reader looks into have
/// bytes; no payload exists.
struct Synthetic { list: Vec<(String, Entry)>, bytes: HashMap<usize, Vec<u8>>, zeros: Vec<u8>, end: usize }

impl Synthetic {
    fn new() -> Synthetic {
        let (list, meta) = tensors();
        let mut s = Synthetic { list: Vec::new(), bytes: HashMap::new(), zeros: vec![0; 1 << 20], end: 4 << 20 };
        for (name, dtype, shape) in list {
            let nbytes = shape.iter().product::<usize>() * dtype_size(&name, dtype).unwrap();
            let words = |f: &dyn Fn(u32) -> u32| (0..nbytes as u32 / 4).flat_map(|i| f(i).to_le_bytes()).collect::<Vec<u8>>();
            let data = match name.as_str() {
                n if n.ends_with("moe.meta") => Some(meta.clone()),
                // every tier, and in each its last row
                "embed.tier_of_tok" => Some((0..VOCAB).map(|t| (t % 4) as u8).collect()),
                "embed.row_of_tok" => Some(words(&|t| [16383, 32767, 150_847, 57][t as usize % 4])),
                "head.inv_perm" => Some(words(&|t| VOCAB as u32 - 1 - t)),
                n if n.ends_with(".proj") || n.ends_with("static_weight") => Some(words(&|i| (i as f32).to_bits())),
                _ => None,
            };
            if let Some(d) = data { s.bytes.insert(s.end, d); }
            s.list.push((name, Entry { off: s.end, nbytes, dtype: dtype.into(), shape }));
            s.end += nbytes.next_multiple_of(ALIGN);
        }
        s
    }
    fn off(&self, name: &str) -> u64 {
        self.list.iter().find(|(n, _)| n == name).unwrap_or_else(|| panic!("no entry {name}")).1.off as u64
    }
    /// Overwrites one u32 (or the byte at `4 * word` of a byte table) of a small table.
    fn poke(&mut self, name: &str, word: usize, v: u32) {
        let off = self.off(name) as usize;
        let b = self.bytes.get_mut(&off).unwrap();
        if name == "embed.tier_of_tok" { b[word] = v as u8 } else { b[4 * word..][..4].copy_from_slice(&v.to_le_bytes()) }
    }
    fn table(&self) -> Table { Table { entries: self.list.iter().cloned().collect(), used: Default::default() } }
    fn read(&self, e: &Entry) -> &[u8] {
        self.bytes.get(&e.off).and_then(|b| b.get(..e.nbytes)).unwrap_or(&self.zeros[..e.nbytes.min(self.zeros.len())])
    }
    fn bind(&self, t: &Table) -> io::Result<(Tensors, Packed)> { super::bind(t, |e| self.read(e)) }
    fn header(&self) -> serde_json::Value {
        let entries: Vec<_> = self.list.iter().map(|(n, e)| {
            json!({"name": n, "offset": e.off, "nbytes": e.nbytes, "dtype": e.dtype, "shape": e.shape})
        }).collect();
        json!({"format": FORMAT, "entries": entries, "config": {
            "model_type": "inkling2_loop", "eos_token_id": 200_006, "text_config": {
                "hidden_size": 2304, "num_hidden_layers": 24, "n_routed_experts": 128, "num_experts_per_tok": 8,
                "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3}, "n_layers_per_attn_res_block": 6,
                "sliding_window_size": 1024, "rel_extent": 1024, "vocab_size": 201_024, "unpadded_vocab_size": 200_058,
                "rms_norm_eps": 1e-6, "log_scaling_alpha": 0.1, "log_scaling_n_floor": 8192, "mlp_gate_softcap": 4.0,
                "mlp_up_softcap": 25.0, "route_scale": 8.0, "final_logit_softcapping": 30.0, "local_layer_ids": [0, 1],
            }}})
    }
    fn parse(&self, header: &[u8]) -> io::Result<(HashMap<String, Value>, Tensors, Packed)> {
        parse_header(header, self.end, |e| self.read(e))
    }
}

type Declared = (String, &'static str, Vec<usize>);
fn tensors() -> (Vec<Declared>, Vec<u8>) {
    let mut list: Vec<Declared> = Vec::new();
    // rates cycle through 4..=8 on one side and back on the other, so both running offsets are exercised
    let mut meta = Vec::new();
    let mut at = [0usize; 2];
    for x in 0..NEXP {
        let rate = [4 + x % 5, 8 - x % 5];
        for w in [rate[0], rate[1], at[0], at[1]] { meta.extend((w as u32).to_le_bytes()); }
        at[0] += E * E / 4 * rate[0] / 8;
        at[1] += E * FF / 4 * rate[1] / 8;
    }
    let mut add = |n: String, d: &'static str, s: &[usize]| list.push((n, d, s.to_vec()));
    for l in 0..LAYERS {
        let (core, swa) = (LOOP.contains(&l), l % 6 != 5);
        let p = |x: &str| format!("L{l:02}.{x}");
        let s = |x: &str| format!("side.layers.{l}.{x}");
        for (w, n, size) in [("attn_in", 9, E), ("o_in", 3, O_IN), ("gu", 9, E), ("dn", 9, FF)] {
            add(p(&format!("sg.{w}")), "<f4", &[size]);
            add(p(&format!("Q.{w}")), "<f4", &[n, n]);
        }
        let kv = if core { (1_474_560, 36_864) } else { (1_179_648, 18_432) };
        for (w, pay, sc) in [("q", 3_538_944, 55_296), ("o", 3_538_944, 55_296), ("og", 3_538_944, 55_296),
            ("rel", 442_368, 6_912), ("k", kv.0, kv.1), ("v", kv.0, kv.1)]
        {
            add(p(&format!("attn.{w}.pay")), "|u1", &[pay]);
            add(p(&format!("attn.{w}.sc")), "<f2", &[sc]);
        }
        add(p("moe.meta"), "<u4", &[NEXP, 4]);
        add(p("moe.gu_pay"), "|u1", &[at[0]]);
        add(p("moe.dn_pay"), "|u1", &[at[1]]);
        add(p("moe.gu_al"), "<f2", &[NEXP, E]);
        add(p("moe.dn_al"), "<f2", &[NEXP, E]);
        for w in ["mlp_input.query", "post_attention_layernorm.weight"] { add(s(w), "<f4", &[E]); }
        for w in ["attention", "mlp"] { add(s(&format!("post_{w}_convolution.conv1d.weight")), "<f4", &[E, 1, 4]); }
        add(s("self_attn.q_proj.norm.scale"), "<f4", &[24, 128]);
        add(s("self_attn.relative_position_bias.norm.scale"), "<f4", &[24, 16]);
        add(s("self_attn.relative_position_bias.proj"), "<f4", &[16, 1024]);
        add(s("self_attn.sink_proj.weight"), "<f4", &[24, E]);
        add(s("mlp.gate.weight"), "<f2", &[NEXP, E]);
        if swa { add(s("input_layernorm.weight"), "<f4", &[E]); }
        if l != 0 { add(s("attention_input.query"), "<f4", if swa { &[E] } else { &[3, E] }); }
        for c in ["k", "v"] {
            if swa {
                add(s(&format!("self_attn.{c}_proj.sconv.conv1d.weight")), "<f4", &[KV, 1, 4]);
            } else {
                add(s(&format!("self_attn.{c}_proj.sconv.static_weight")), "<f4", &[4, KV]);
                add(s(&format!("self_attn.{c}_proj.sconv.weight_proj.weight")), "<f4", &[32, E]);
            }
        }
        if !swa { for c in ["q", "k", "v"] { add(s(&format!("{c}_input_layernorm.weight")), "<f4", &[E]); } }
        if core {
            for (w, a, b) in [("q", O_IN, E), ("o", E, O_IN)] {
                add(p(&format!("attn.{w}.eora_A")), "<f2", &[a, 32]);
                add(p(&format!("attn.{w}.eora_B")), "<f2", &[32, b]);
            }
            for g in ["q", "k", "v", "mlp"] {
                add(s(&format!("{g}_message_gate.down_proj.weight")), "<f2", &[64, 2 * E]);
                add(s(&format!("{g}_message_gate.message_gate_proj.weight")), "<f2", &[E, 64]);
                add(s(&format!("{g}_message_gate.forget_gate_proj.weight")), "<f2", &[E, 64]);
            }
        }
    }
    for (n, d, s) in [
        ("embed.sg", "<f4", &[E][..]), ("embed.Q", "<f4", &[9, 9]), ("head.sg", "<f4", &[E]), ("head.Q", "<f4", &[9, 9]),
        ("embed.tier_of_tok", "|u1", &[VOCAB]), ("embed.row_of_tok", "<u4", &[VOCAB]),
        ("embed.q4_q", "|u1", &[16384, 1152]), ("embed.q4_sc", "<f2", &[16384, 18]),
        ("embed.q3_q", "|u1", &[32768, 864]), ("embed.q3_sc", "<f2", &[32768, 18]),
        ("embed.tail_p", "|u1", &[150_848, 4, 126]), ("embed.tail_al", "<f2", &[150_848]), ("embed.t0_w", "<f4", &[58, E]),
        ("head.t1_pay", "|u1", &[37_748_736]), ("head.t1_sc", "<f2", &[589_824]),
        ("head.t2_pay", "|u1", &[56_623_104]), ("head.t2_sc", "<f2", &[1_179_648]),
        ("head.t3_pay", "|u1", &[58_576_896]), ("head.t3_al", "<f2", &[101_696]),
        ("head.t0_w", "<f2", &[58, E]), ("head.inv_perm", "<u4", &[VOCAB]),
        ("side.embed_tokens.embed_norm.weight", "<f4", &[E]), ("side.final_input.query", "<f4", &[E]),
        ("side.norm.weight", "<f4", &[E]), ("side.message_input.query", "<f4", &[12, 4, E]),
        ("router_bias", "<f4", &[24, 128]), ("exp_lut_i8", "|i1", &[1024, 4]), ("exp_cb128k", "<f2", &[16384, 4]),
        ("vocab_lut_i8", "|i1", &[1024, 4]), ("vocab_cb128k", "<f2", &[16384, 4]),
    ] {
        list.push((n.into(), d, s.to_vec()));
    }
    (list, meta)
}

#[test]
fn a_complete_file_gives_the_engine_every_tensor() {
    let f = Synthetic::new();
    let (_, tensors, packed) = f.parse(f.header().to_string().as_bytes()).unwrap();
    let get = |n: &str| tensors.get(n).unwrap_or_else(|| panic!("no {n}"));
    assert_eq!(packed.layers.len(), 24);
    let l = &packed.layers[7];
    assert_eq!((l.experts[1].gu_rate, l.experts[1].dn_rate), (5, 7));
    assert_eq!(l.experts[1].gu - l.experts[0].gu, (E * E / 4 * 4 / 8) as u64);
    assert_eq!(l.experts[2].dn - l.experts[1].dn, (E * FF / 4 * 7 / 8) as u64);
    get("blk.7.attn_k.weight").check("k", &[E, KV], &[T_PK_A5]).unwrap();
    get("blk.5.attn_k.weight").check("k", &[E, KV], &[T_PK_A4]).unwrap();
    get("blk.0.ffn_down_exps.weight").check("dn", &[FF, E, NEXP], &[T_PK_TRELLIS]).unwrap();
    get("output.weight").check("head", &[E, 200_058], &[T_PK_VOCAB]).unwrap();
    assert!(!tensors.contains_key("blk.0.attn_res_query.weight"));
    // slices of whole-model tensors land on their own row
    assert_eq!(get("blk.3.exp_probs_b.bias").file_off as u64, f.off("router_bias") + 3 * 128 * 4);
    assert_eq!(get("blk.8.loop_msg_query.weight").file_off as u64, f.off("side.message_input.query") + 2 * 4 * 2304 * 4);
    // a transposed matrix: engine cell [col][row] is file cell [row][col]
    let cell = |n: &str, i: usize| f32::from_le_bytes(get(n).data.as_ref().unwrap()[4 * i..][..4].try_into().unwrap());
    assert_eq!([0, 1, 16, 16 * 1023 + 15].map(|i| cell("blk.2.attn_rel_bias.weight", i)), [0.0, 1024.0, 1.0, 16383.0]);
    // the full-attention convolution also has its taps reversed
    assert_eq!([0, 1, 3, 4].map(|i| cell("blk.5.attn_k_conv.weight", i)), [3072.0, 2048.0, 0.0, 3073.0]);
}

/// Many tensors share a shape, so shapes alone would let two trade places. Every offset is held to its entry's name.
#[test]
fn every_offset_is_its_named_entry() {
    let f = Synthetic::new();
    let (tensors, p) = f.bind(&f.table()).unwrap();
    let at = |n: &str| tensors[n].file_off as u64;
    for (i, l) in p.layers.iter().enumerate() {
        let e = |x: &str| f.off(&format!("L{i:02}.{x}"));
        for (r, name, n, block) in
            [(l.attn_in, "attn_in", 9, 256), (l.o_in, "o_in", 3, 1024), (l.gu_in, "gu", 9, 256), (l.dn_in, "dn", 9, 128)]
        {
            assert_eq!(r, Rotation { sg: e(&format!("sg.{name}")), q: e(&format!("Q.{name}")), n, block });
        }
        for (low, name) in [(l.q_low_rank, "q"), (l.o_low_rank, "o")] {
            let want = LOOP.contains(&i).then(|| LowRank {
                a: e(&format!("attn.{name}.eora_A")),
                b: e(&format!("attn.{name}.eora_B")),
            });
            assert_eq!(low, want);
        }
        assert_eq!([l.meta, l.gu_pay, l.dn_pay, l.gu_scale, l.dn_scale],
            ["moe.meta", "moe.gu_pay", "moe.dn_pay", "moe.gu_al", "moe.dn_al"].map(e));
        assert_eq!((l.experts[0].gu, l.experts[0].dn), (l.gu_pay, l.dn_pay));
        let blk = |x: &str| at(&format!("blk.{i}.{x}"));
        for (ours, theirs) in
            [("attn_q", "q"), ("attn_gate", "og"), ("attn_k", "k"), ("attn_v", "v"), ("attn_output", "o"), ("attn_rel", "rel")]
        {
            assert_eq!(blk(&format!("{ours}.weight")), e(&format!("attn.{theirs}.pay")));
            assert_eq!(blk(&format!("{ours}.pkscale")), e(&format!("attn.{theirs}.sc")));
        }
        for (ours, theirs) in [("ffn_gate_up_exps", "gu"), ("ffn_down_exps", "dn")] {
            assert_eq!(blk(&format!("{ours}.weight")), e(&format!("moe.{theirs}_pay")));
            assert_eq!(blk(&format!("{ours}.pkscale")), e(&format!("moe.{theirs}_al")));
        }
        let s = |x: &str| f.off(&format!("side.layers.{i}.{x}"));
        let mut plain = vec![
            ("ffn_res_query.weight".to_owned(), s("mlp_input.query")),
            ("ffn_norm.weight".into(), s("post_attention_layernorm.weight")),
            ("attn_post_conv.weight".into(), s("post_attention_convolution.conv1d.weight")),
            ("ffn_post_conv.weight".into(), s("post_mlp_convolution.conv1d.weight")),
        ];
        if i % 6 == 5 {
            for c in ["q", "k", "v"] { plain.push((format!("attn_{c}_inp_norm.weight"), s(&format!("{c}_input_layernorm.weight")))); }
            for c in ["k", "v"] {
                plain.push((format!("attn_{c}_conv_proj.weight"), s(&format!("self_attn.{c}_proj.sconv.weight_proj.weight"))));
            }
        } else {
            plain.push(("attn_norm.weight".into(), s("input_layernorm.weight")));
            for c in ["k", "v"] {
                plain.push((format!("attn_{c}_conv.weight"), s(&format!("self_attn.{c}_proj.sconv.conv1d.weight"))));
            }
        }
        if LOOP.contains(&i) {
            for (c, g) in [("q", "q"), ("k", "k"), ("v", "v"), ("ffn", "mlp")] {
                for (x, y) in [("down", "down_proj"), ("gain", "message_gate_proj"), ("forget", "forget_gate_proj")] {
                    plain.push((format!("loop_{c}_ctrl_{x}.weight"), s(&format!("{g}_message_gate.{y}.weight"))));
                }
            }
        }
        for (ours, want) in plain { assert_eq!(blk(&ours), want, "blk.{i}.{ours}"); }
    }
    let (m, h) = (&p.embed, &p.head);
    assert_eq!([m.rot.sg, m.rot.q, m.tier_of_tok, m.row_of_tok, m.q4, m.q4_scale, m.q3, m.q3_scale, m.tail, m.tail_scale, m.raw],
        ["sg", "Q", "tier_of_tok", "row_of_tok", "q4_q", "q4_sc", "q3_q", "q3_sc", "tail_p", "tail_al", "t0_w"]
            .map(|x| f.off(&format!("embed.{x}"))));
    assert_eq!([h.rot.sg, h.rot.q, h.t0, h.t1, h.t1_scale, h.t2, h.t2_scale, h.t3, h.t3_scale, h.inv_perm],
        ["sg", "Q", "t0_w", "t1_pay", "t1_sc", "t2_pay", "t2_sc", "t3_pay", "t3_al", "inv_perm"]
            .map(|x| f.off(&format!("head.{x}"))));
    assert_eq!([p.expert_codebook.lut, p.expert_codebook.codebook, p.vocab_codebook.lut, p.vocab_codebook.codebook],
        ["exp_lut_i8", "exp_cb128k", "vocab_lut_i8", "vocab_cb128k"].map(|x| f.off(x)));
    for (ours, theirs) in [("token_embd_norm.weight", "side.embed_tokens.embed_norm.weight"),
        ("output_norm.weight", "side.norm.weight"), ("output_res_query.weight", "side.final_input.query")]
    {
        assert_eq!(at(ours), f.off(theirs));
    }
}

#[test]
fn damaged_tables_are_refused() {
    let with = |name: &str, word: usize, v: u32| {
        let mut f = Synthetic::new();
        f.poke(name, word, v);
        refusal(f.bind(&f.table()))
    };
    assert!(with("L00.moe.meta", 4, 9).contains("expert 0.1 has rate 9"));
    assert!(with("L00.moe.meta", 4, 3).contains("expert 0.1 has rate 3"));
    assert!(with("L00.moe.meta", 6, 1).contains("expert 0.1 starts at 1"));
    assert!(with("L00.moe.meta", 4 * 127, 8).contains("gu_pay"), "the last rate must agree with the payload size");
    // token i is in tier i % 4 at that tier's last row
    assert!(with("embed.tier_of_tok", 5, 4).contains("token 5 is in tier 4"));
    for (tok, rows) in [(8, 16384), (5, 32768), (6, 150_848), (7, 58)] {
        assert!(with("embed.row_of_tok", tok, rows).contains(&format!("token {tok} is row {rows}")));
    }
    assert!(with("head.inv_perm", 3, VOCAB as u32).contains("row 200058 of token 3"));
    assert!(with("head.inv_perm", 3, VOCAB as u32 - 1).contains("used twice"));
}

#[test]
fn a_vocabulary_of_another_size_is_refused() {
    let f = Synthetic::new();
    for n in [200_057, 200_059, 201_024] {
        let mut h = f.header();
        h["config"]["text_config"]["unpadded_vocab_size"] = json!(n);
        assert!(refusal(f.parse(h.to_string().as_bytes())).contains("expected 200058"));
    }
}

#[test]
fn a_missing_extra_or_reshaped_tensor_is_refused() {
    let f = Synthetic::new();
    for (name, e) in &f.list {
        let mut t = f.table();
        t.entries.remove(name);
        assert!(refusal(f.bind(&t)).contains("missing packed tensor"), "{name}");
        t.entries.insert(name.clone(), Entry { dtype: "<x".into(), ..e.clone() });
        assert!(refusal(f.bind(&t)).contains(name.as_str()));
    }
    let mut t = f.table();
    let extra = t.entries["router_bias"].clone();
    t.entries.insert("L24.surprise".into(), extra);
    assert!(refusal(f.bind(&t)).contains("unexpected packed tensor L24.surprise"));
}

/// Damaged headers never panic, and whatever is still accepted stays inside the file.
#[test]
fn mutated_headers_never_panic() {
    let f = Synthetic::new();
    let seed = f.header();
    let text = seed.to_string().into_bytes();
    assert!(f.parse(&text).is_ok());
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut rnd = |n: usize| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state as usize % n
    };
    let mut refused = 0;
    const ROUNDS: usize = 600;
    for i in 0..ROUNDS {
        let mutated = if i % 2 == 0 {
            // bytes: truncation, flips, deletions
            let mut b = text.clone();
            match i % 6 {
                0 => b.truncate(rnd(b.len())),
                2 => for _ in 0..3 { let at = rnd(b.len()); b[at] ^= 1 << rnd(8); },
                _ => { let at = rnd(b.len() - 32); b.drain(at..at + 1 + rnd(31)); }
            }
            b
        } else {
            // valid JSON with one field of one entry, or of the configuration, replaced
            let v = [json!(0), json!(-1), json!(64), json!(u64::MAX), json!(u64::MAX - 63), json!(f.end), json!(1e300),
                json!(null), json!("<f4"), json!([]), json!([u64::MAX, 2]), json!([0]), json!({})][rnd(13)].clone();
            let mut h = seed.clone();
            if rnd(4) == 0 {
                let c = h["config"]["text_config"].as_object_mut().unwrap();
                let key = c.keys().nth(rnd(c.len())).unwrap().clone();
                c.insert(key, v);
            } else {
                let e = rnd(f.list.len());
                h["entries"][e][["name", "offset", "nbytes", "dtype", "shape"][rnd(5)]] = v;
            }
            h.to_string().into_bytes()
        };
        match f.parse(&mutated) {
            Err(_) => refused += 1,
            Ok((_, tensors, _)) => {
                assert!(tensors.values().all(|t| t.data.is_some() || t.file_off + t.nbytes <= f.end));
            }
        }
    }
    assert!(refused > ROUNDS * 9 / 10, "only {refused} of {ROUNDS} refused");
}

#[test]
fn tokenizer_json_becomes_gguf_tokenizer_metadata() {
    let ok = json!({
        "model": {"vocab": {"b": 1, "a": 0, "ab": 2}, "merges": [["a", "b"]]},
        "added_tokens": [{"id": 3, "content": "<|x|>", "special": true}, {"id": 4, "content": "y", "special": false}],
    });
    let kv = tokenizer(ok.to_string().as_bytes()).unwrap();
    assert!(matches!(&kv["tokenizer.ggml.tokens"], Value::AS(v) if *v == ["a", "b", "ab", "<|x|>", "y"]));
    assert!(matches!(&kv["tokenizer.ggml.token_type"], Value::AI(v) if *v == [1, 1, 1, 3, 4]));
    assert!(matches!(&kv["tokenizer.ggml.merges"], Value::AS(v) if *v == ["a b"]));
    let with = |ptr: &str, v: serde_json::Value| {
        let mut j = ok.clone();
        *j.pointer_mut(ptr).unwrap() = v;
        refusal(tokenizer(j.to_string().as_bytes()))
    };
    assert!(with("/added_tokens/0/id", json!(2)).contains("shares its id"));
    assert!(with("/added_tokens/0/id", json!(99)).contains("out of range"));
    assert!(with("/added_tokens/1/id", json!(3)).contains("shares its id"));
    assert!(with("/model/vocab/a", json!(-1)).contains("out of range"));
    assert!(with("/model/merges", json!([["a"]])).contains("malformed merge"));
    assert!(with("/model/merges", json!(null)).contains("no merges"));
    assert!(refusal(tokenizer(b"{")).contains("tokenizer.json"));
}

/// Maps a real packed file (`INKY_PACKED_MODEL`) and passes it through the engine's whole model validation. With an
/// Inkling 2 Mini GGUF in `INKY_REFERENCE_GGUF`, the tokenizers must be identical and every unquantized tensor must
/// follow the original closely, which a wrong name, slice or transposition would not.
#[test]
#[ignore = "needs a packed weight file"]
fn a_real_packed_file_prepares() {
    let path = std::env::var("INKY_PACKED_MODEL").expect("INKY_PACKED_MODEL");
    let prepared = crate::engine::Engine::validate_model(&path, 2048, crate::engine::LaneStore::Contiguous).unwrap();
    let g = &prepared.g;
    assert!(g.packed.is_some());
    let Ok(reference) = std::env::var("INKY_REFERENCE_GGUF") else { return };
    let r = super::super::Gguf::open(&reference).unwrap();
    for key in ["tokenizer.ggml.tokens", "tokenizer.ggml.token_type", "tokenizer.ggml.merges"] {
        assert!(format!("{:?}", g.kv[key]) == format!("{:?}", r.kv[key]), "{key} differs");
    }
    for key in g.kv.keys().filter(|k| k.starts_with("inkling2_loop.") && !k.ends_with("pattern")) {
        assert_eq!(g.f(key).unwrap(), r.f(key).unwrap(), "{key}");
    }
    let floats = |g: &super::super::Gguf, t: &Tensor| -> Vec<f64> {
        let b = g.bytes(t);
        if t.ty == T_F16 {
            b.as_chunks::<2>().0.iter().map(|&c| crate::blocks::f16_bits_to_f32(u16::from_le_bytes(c)).into()).collect()
        } else {
            b.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c).into()).collect()
        }
    };
    let mut seen = 0;
    let mut bad = Vec::new();
    let mut names: Vec<_> = g.tensors.keys().collect();
    names.sort_unstable();
    for name in names {
        let t = &g.tensors[name];
        let Some(o) = r.opt(name).filter(|o| o.ty == T_F32 && !is_packed(t.ty)) else { continue };
        assert_eq!(o.ne.iter().filter(|&&d| d != 1).collect::<Vec<_>>(), t.ne.iter().collect::<Vec<_>>(), "{name}");
        let (a, b) = (floats(g, t), floats(&r, o));
        let dot = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(x, y)| x * y).sum::<f64>();
        let cosine = dot(&a, &b) / (dot(&a, &a) * dot(&b, &b)).sqrt();
        let gain = dot(&a, &b) / dot(&b, &b);
        seen += 1;
        if cosine < 0.98 || !(0.9..1.1).contains(&gain) { bad.push(format!("{name}: cosine {cosine:.4}, gain {gain:.4}")); }
    }
    println!("{seen} plain tensors compared");
    assert_eq!(seen, 478);
    // these go to the GPU as BF16, which must lose nothing
    for (name, t) in g.tensors.iter().filter(|(n, _)| n.contains("sink_proj") || n.contains("conv_proj")) {
        assert!(g.bytes(t).as_chunks::<4>().0.iter().all(|c| c[..2] == [0, 0]), "{name} is not BF16");
    }
    assert!(bad.is_empty(), "{} of {seen} differ:\n{}", bad.len(), bad.join("\n"));
}
