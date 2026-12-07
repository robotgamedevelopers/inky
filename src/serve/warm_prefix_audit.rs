//! CPU-only analysis of a single server's archived OpenAI requests. Never saves K/V or prompt data.
use super::{render_limited, Specials, Tokenizer};
use crate::blocks::BLOCK;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufRead, BufReader};

#[derive(Default)]
struct Card {
    first: Option<FirstTurn>,
    last_end_ms: u64,
    turns: usize,
    last_turn_index: u64,
}

struct FirstTurn {
    tokens: Vec<u32>,
    restore: usize,
    rows: usize,
    ttft_ms: u64,
    prefill_ms: u64,
}

fn number(v: &Value, key: &str) -> Result<u64, String> {
    v[key].as_u64().ok_or_else(|| format!("missing or invalid {key}"))
}

fn lcp(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

// The recorder counts prefilled rows, but does not record their individual positions after stitching.
// Intersect the prefix with the measured row set using rigorous bounds; never charge previously restored rows.
fn eligible_rows(depth: usize, turn: &FirstTurn) -> (usize, usize) {
    let shared = depth.saturating_sub(turn.restore);
    let skipped_elsewhere_or_in_prefix = turn.tokens.len() - turn.restore - turn.rows;
    (shared.saturating_sub(skipped_elsewhere_or_in_prefix), shared.min(turn.rows))
}

fn summarize(
    cards: &BTreeMap<String, Card>,
    single_scope: bool,
    all_rows: u64,
    start_ms: u64,
) -> Result<Value, String> {
    if cards.len() < 2 {
        return Err("at least two distinct cards are required".into());
    }
    if cards.values().any(|c| c.last_turn_index.checked_add(1) != Some(c.turns as u64)) {
        return Err("a card has missing turn indices".into());
    }
    let firsts = cards
        .values()
        .map(|c| c.first.as_ref().ok_or("a card is missing its first turn"))
        .collect::<Result<Vec<_>, _>>()?;
    let base = &firsts[0].tokens;
    let common = single_scope.then(|| firsts.iter().map(|s| lcp(base, &s.tokens)).min().unwrap());
    let min_len = firsts.iter().map(|s| s.tokens.len()).min().unwrap();
    let depth = common.unwrap_or(0).min(min_len.saturating_sub(1)) / BLOCK * BLOCK;
    let (min_rows, max_rows) =
        firsts.iter().map(|s| eligible_rows(depth, s)).fold((0usize, 0usize), |(lo, hi), (a, b)| (lo + a, hi + b));
    // A generous ceiling on multiple packs: give each card its best prefix found in another card.
    // No pack creation, storage, holdout generalization or admission charge is included.
    let mut pair_depths = vec![0usize; firsts.len()];
    if single_scope {
        for (i, a) in firsts.iter().enumerate() {
            for (j, b) in firsts[..i].iter().enumerate() {
                let usable = a.tokens.len().min(b.tokens.len()).saturating_sub(1);
                let matched = lcp(&a.tokens, &b.tokens).min(usable) / BLOCK * BLOCK;
                pair_depths[i] = pair_depths[i].max(matched);
                pair_depths[j] = pair_depths[j].max(matched);
            }
        }
    }
    let best_pair_upper: usize = firsts.iter().zip(&pair_depths).map(|(s, &d)| eligible_rows(d, s).1).sum();
    let mut depth_counts = BTreeMap::new();
    for d in pair_depths {
        *depth_counts.entry(d).or_insert(0usize) += 1;
    }
    let end_ms = cards.values().map(|c| c.last_end_ms).max().unwrap();
    let latest: Vec<_> = cards
        .values()
        .filter(|c| c.last_end_ms == end_ms)
        .map(|c| {
            let s = c.first.as_ref().unwrap();
            json!({"turns": c.turns, "first_ttft_ms": s.ttft_ms, "first_prefill_ms": s.prefill_ms,
            "first_prefill_rows": s.rows, "first_eligible_rows": eligible_rows(depth, s)})
        })
        .collect();
    Ok(json!({
        "cards": cards.len(),
        "turns": cards.values().map(|c| c.turns).sum::<usize>(),
        "cache_scope": if single_scope { "operator-attested single scope" } else { "isolated" },
        "common_first_prompt_tokens": common,
        "exact_common_checkpoint_tokens": depth,
        "first_prefill_rows_observed": firsts.iter().map(|s| s.rows).sum::<usize>(),
        "all_prefill_rows_observed": all_rows,
        "best_cross_card_prefix_tokens_per_card_histogram": depth_counts,
        "multiple_pack_first_turn_row_ceiling_before_setup": best_pair_upper,
        "first_turn_rows_eligible_if_prewarmed": [min_rows, max_rows],
        "net_first_turn_rows_if_built_once_from_cold": [min_rows as i128 - depth as i128, max_rows as i128 - depth as i128],
        "recorded_request_envelope_ms": end_ms - start_ms,
        "last_finishing_cards": latest,
    }))
}

pub(crate) fn run(args: &[String]) -> Result<Value, String> {
    let [scope, model, records] = args else {
        return Err("usage: inky warm-prefix-audit (--isolated|--one-trusted-scope) MODEL.gguf cards.jsonl".into());
    };
    let single_scope = match scope.as_str() {
        "--isolated" => false,
        "--one-trusted-scope" => true,
        _ => return Err("specify --isolated or attest one trusted scope using --one-trusted-scope".into()),
    };
    let g = crate::gguf::Gguf::open(model).map_err(|e| format!("GGUF: {e}"))?;
    let tk = Tokenizer::try_load(&g).map_err(|e| format!("tokenizer: {e}"))?;
    let sp = Specials::try_from_tokenizer(&tk)?;
    let input = BufReader::new(File::open(records).map_err(|e| format!("records: {e}"))?);
    let mut cards = BTreeMap::<String, Card>::new();
    let mut start_ms = u64::MAX;
    let mut all_rows = 0;
    let mut seen = std::collections::HashSet::new();
    let mut model_name = None;
    for (idx, line) in input.lines().enumerate() {
        let line = line.map_err(|e| format!("reading record: {e}"))?;
        if line.trim().is_empty() {
            continue;
        }
        let row: Value = serde_json::from_str(&line).map_err(|_| format!("record {} is invalid JSON", idx + 1))?;
        if row["schema_version"] != 2
            || row["endpoint"] != "/v1/chat/completions"
            || row.get("adapter_id") != Some(&Value::Null)
        {
            return Err("requires native v2 base-model OpenAI chat records".into());
        }
        let req = &row["request"];
        let name = req["model"].as_str().ok_or("missing request model")?;
        if model_name.get_or_insert_with(|| name.to_owned()) != name {
            return Err("mixed request models".into());
        }
        let id = row["card_id"].as_str().filter(|v| !v.is_empty()).ok_or("missing card ID")?;
        let turn = number(&row, "turn_index")?;
        if !seen.insert((id.to_owned(), turn)) {
            return Err("duplicate card and turn".into());
        }
        let end = number(&row, "recorded_at_ms")?;
        let resp = &row["response"];
        if number(resp, "status_code")? != 200 {
            return Err("requires completed requests".into());
        }
        let duration = number(resp, "total_ms")?;
        start_ms = start_ms.min(end.checked_sub(duration).ok_or("invalid request clock")?);
        let rows = number(&resp["reuse"], "prefilled_rows")?;
        all_rows = u64::checked_add(all_rows, rows).ok_or("prefill row count overflow")?;
        let card = cards.entry(id.to_owned()).or_default();
        card.last_end_ms = card.last_end_ms.max(end);
        card.turns += 1;
        card.last_turn_index = card.last_turn_index.max(turn);
        if turn != 0 {
            continue;
        }
        let n = number(resp, "prompt_tokens")? as usize;
        if req.get("reasoning_effort").is_none_or(Value::is_null) {
            return Err("first turn lacks recorded explicit effort".into());
        }
        let toks = render_limited(&tk, &sp, req, "low", n, &[])
            .map_err(|_| format!("record {} failed exact-length rendering", idx + 1))?;
        if toks.len() != n {
            return Err(format!("record {} token length disagrees with native receipt", idx + 1));
        }
        let restore = number(&resp["reuse"], "restore_at")? as usize;
        let source = resp["reuse"]["source"].as_str().ok_or("missing cache source")?;
        if !matches!(source, "none" | "exact" | "spill") || restore > n || rows as usize > n - restore {
            return Err("first turn has an unsupported cache source or impossible prefill accounting".into());
        }
        card.first = Some(FirstTurn {
            tokens: toks,
            rows: rows as usize,
            restore,
            ttft_ms: number(resp, "ttft_ms")?,
            prefill_ms: number(resp, "prefill_ms")?,
        });
    }
    summarize(&cards, single_scope, all_rows, start_ms)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn card(tokens: Vec<u32>, restore: usize, end: u64) -> Card {
        Card {
            first: Some(FirstTurn { rows: tokens.len() - restore, tokens, restore, ttft_ms: 7, prefill_ms: 4 }),
            last_end_ms: end,
            turns: 1,
            last_turn_index: 0,
        }
    }
    #[test]
    fn warm_prefix_counts_only_whole_common_blocks_after_prior_reuse() {
        let base: Vec<u32> = (0..259).collect();
        let mut other = base.clone();
        other[142] += 1;
        let cards = BTreeMap::from([("a".into(), card(base, 64, 10)), ("b".into(), card(other, 0, 12))]);
        let a = summarize(&cards, true, 454, 2).unwrap();
        assert_eq!(a["common_first_prompt_tokens"], 142);
        assert_eq!(a["first_turn_rows_eligible_if_prewarmed"], json!([192, 192]));
        assert_eq!(a["net_first_turn_rows_if_built_once_from_cold"], json!([64, 64]));
        assert_eq!(a["last_finishing_cards"][0]["first_eligible_rows"], json!([128, 128]));
        assert_eq!(summarize(&cards, false, 454, 2).unwrap()["first_turn_rows_eligible_if_prewarmed"], json!([0, 0]));
    }
    #[test]
    fn warm_prefix_two_pack_ceiling_uses_other_cards_and_whole_blocks() {
        let base = vec![8; 512];
        let mut pair = base.clone();
        pair[325] = 3;
        let mut third = base.clone();
        third[99] = 6;
        let cards = BTreeMap::from([
            ("a".into(), card(base, 0, 10)),
            ("b".into(), card(pair, 0, 20)),
            ("c".into(), card(third, 0, 21)),
        ]);
        let report = summarize(&cards, true, 1536, 1).unwrap();
        assert_eq!(report["exact_common_checkpoint_tokens"], 64);
        assert_eq!(report["best_cross_card_prefix_tokens_per_card_histogram"], json!({"320":2, "64":1}));
        assert_eq!(report["multiple_pack_first_turn_row_ceiling_before_setup"], 704);
    }

    #[test]
    fn warm_prefix_bounds_noncontiguous_rows_and_keeps_scopes_separate() {
        let mut first = card(vec![8; 200], 32, 10).first.unwrap();
        first.rows = 128; // 32 restored, 40 more skipped at unknown positions.
        assert_eq!(eligible_rows(128, &first), (56, 96));
        assert_eq!(eligible_rows(16, &first), (0, 0));
        let cards = BTreeMap::from([("a".into(), card(vec![3; 100], 0, 22)), ("b".into(), card(vec![3; 100], 0, 44))]);
        assert!(summarize(&cards, false, 200, 20).unwrap()["common_first_prompt_tokens"].is_null());
    }

    #[test]
    fn warm_prefix_keeps_last_token_and_rejects_missing_first_turns() {
        let tokens = vec![14; 128];
        let mut cards =
            BTreeMap::from([("a".into(), card(tokens.clone(), 0, 100)), ("b".into(), card(tokens, 0, 100))]);
        let result = summarize(&cards, true, 256, 0).unwrap();
        assert_eq!(result["exact_common_checkpoint_tokens"], 64);
        assert_eq!(result["last_finishing_cards"].as_array().unwrap().len(), 2);
        let entry = cards.get_mut("b").unwrap();
        entry.last_turn_index = 2;
        assert!(summarize(&cards, true, 256, 0).is_err());
        cards.get_mut("b").unwrap().last_turn_index = 0;
        cards.insert("c".into(), Card::default());
        assert!(summarize(&cards, true, 256, 0).is_err());
    }
}
