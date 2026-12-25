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
    assert!(refusal(parse(&good)).contains("missing packed tensor"));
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

/// Every tensor of a real file with its true shape, laid end to end. No payload bytes exist.
fn full_table() -> (Table, Vec<u8>) {
    let mut list: Vec<(String, &str, Vec<usize>)> = Vec::new();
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
    let mut off = 4096;
    let entries = list.into_iter().map(|(name, dtype, shape)| {
        let nbytes = shape.iter().product::<usize>() * dtype_size(&name, dtype).unwrap();
        let e = Entry { off, nbytes, dtype: dtype.into(), shape };
        off += nbytes.next_multiple_of(ALIGN);
        (name, e)
    }).collect();
    (Table { entries, used: Default::default() }, meta)
}

/// The meta table for a meta entry; for any other small table, f32 cells holding their own index.
fn bytes_of(meta: &'static [u8], cells: &'static [u8]) -> impl Fn(&Entry) -> &'static [u8] {
    move |e| if e.dtype == "<u4" { meta } else { &cells[..e.nbytes] }
}

fn leaked(v: Vec<u8>) -> &'static [u8] { Box::leak(v.into_boxed_slice()) }
fn cells() -> &'static [u8] { leaked((0..16 * 1024u32).flat_map(|i| (i as f32).to_le_bytes()).collect()) }

#[test]
fn a_complete_file_gives_the_engine_every_tensor() {
    let (t, meta) = full_table();
    let (tensors, packed) = bind(&t, bytes_of(leaked(meta), cells())).unwrap();
    let get = |n: &str| tensors.get(n).unwrap_or_else(|| panic!("no {n}"));
    assert_eq!(packed.layers.len(), 24);
    // expert offsets are absolute and follow the rates
    let l = &packed.layers[7];
    assert_eq!((l.experts[1].gu_rate, l.experts[1].dn_rate), (5, 7));
    assert_eq!(l.experts[1].gu - l.experts[0].gu, (E * E / 4 * 4 / 8) as u64);
    assert_eq!(l.experts[2].dn - l.experts[1].dn, (E * FF / 4 * 7 / 8) as u64);
    assert_eq!(l.experts[0].gu, t.entries["L07.moe.gu_pay"].off as u64);
    // the low-rank correction exists in the loop only
    assert!(packed.layers.iter().enumerate().all(|(i, p)| p.q_low_rank.is_some() == LOOP.contains(&i)));
    get("blk.7.attn_k.weight").check("k", &[E, KV], &[T_PK_A5]).unwrap();
    get("blk.5.attn_k.weight").check("k", &[E, KV], &[T_PK_A4]).unwrap();
    get("blk.0.ffn_down_exps.weight").check("dn", &[FF, E, NEXP], &[T_PK_TRELLIS]).unwrap();
    assert!(!tensors.contains_key("blk.0.attn_res_query.weight"));
    // slices of whole-model tensors land on their own row
    assert_eq!(get("blk.3.exp_probs_b.bias").file_off, t.entries["router_bias"].off + 3 * NEXP * 4);
    assert_eq!(get("blk.8.loop_msg_query.weight").file_off, t.entries["side.message_input.query"].off + 2 * 4 * E * 4);
    // a transposed matrix: engine cell [col][row] is file cell [row][col]
    let cell = |n: &str, i: usize| f32::from_le_bytes(get(n).data.as_ref().unwrap()[4 * i..][..4].try_into().unwrap());
    assert_eq!([0, 1, 16, 16 * 1023 + 15].map(|i| cell("blk.2.attn_rel_bias.weight", i)), [0.0, 1024.0, 1.0, 16383.0]);
    // the full-attention convolution also has its taps reversed
    assert_eq!([0, 1, 3, 4].map(|i| cell("blk.5.attn_k_conv.weight", i)), [3072.0, 2048.0, 0.0, 3073.0]);
}

#[test]
fn a_damaged_expert_table_is_refused() {
    let (t, meta) = full_table();
    let with = |word: usize, v: u32| {
        let mut m = meta.clone();
        m[4 * word..][..4].copy_from_slice(&v.to_le_bytes());
        refusal(bind(&t, bytes_of(leaked(m), cells())))
    };
    assert!(with(4, 9).contains("expert 0.1 has rate 9"));
    assert!(with(4, 3).contains("expert 0.1 has rate 3"));
    assert!(with(6, 1).contains("expert 0.1 starts at 1"));
    assert!(with(4 * 127, 8).contains("gu_pay"), "the last rate must agree with the payload size");
}

#[test]
fn a_missing_extra_or_reshaped_tensor_is_refused() {
    let (t, meta) = full_table();
    let meta = leaked(meta);
    let names: Vec<String> = t.entries.keys().cloned().collect();
    let cells = cells();
    for name in names {
        let (mut t, _) = full_table();
        let e = t.entries.remove(&name).unwrap();
        let got = refusal(bind(&t, bytes_of(meta, cells)));
        assert!(got.contains("missing packed tensor"), "{name}: {got}");
        t.entries.insert(name.clone(), Entry { dtype: "<x".into(), ..e.clone() });
        assert!(refusal(bind(&t, bytes_of(meta, cells))).contains(&name));
    }
    let (mut t, _) = full_table();
    let extra = t.entries["router_bias"].clone();
    t.entries.insert("L24.surprise".into(), extra);
    assert!(refusal(bind(&t, bytes_of(meta, cells))).contains("unexpected packed tensor L24.surprise"));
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
    let prepared = crate::engine::Engine::prepare_model(&path, 2048, crate::engine::LaneStore::Contiguous).unwrap();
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
    assert!(bad.is_empty(), "{} of {seen} differ:\n{}", bad.len(), bad.join("\n"));
}
