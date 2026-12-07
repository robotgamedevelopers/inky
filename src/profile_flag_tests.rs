//! Exercise the actual serve parser and environment resolution in both preset/flag orders.
//! Runtime eligibility is checked separately with dispatch counters on mixed request streams.
use super::*;

#[derive(Clone, Copy)]
struct Feature {
    args: &'static [&'static str],
    active: fn(&serve::ServeOpts) -> bool,
}

const FEATURES: &[Feature] = &[
    Feature { args: &["--loopcd", "0.5"], active: |o| o.loopcd_omega == 0.5 },
    Feature { args: &["--loopcd-raw-top2"], active: |o| o.loopcd_experiment.raw_top2 },
    Feature { args: &["--loopcd-hidden", "0.3"], active: |o| o.loopcd_experiment.hidden == 0.3 },
    Feature { args: &["--q8-four-outputs"], active: |o| o.q8_four_outputs == Some(true) },
    Feature { args: &["--prompt-lookup", "--lookup-min3"], active: |o| o.prompt_lookup && o.lookup_min3 },
    Feature { args: &["--prompt-lookup", "--packed-verify-head"], active: |o| o.prompt_lookup && o.packed_verify_head },
    Feature { args: &["--dspark", "fixture.gguf", "--dspark-markov-shortlist", "32"], active: |o| o.dspark.is_some() && o.dspark_markov_shortlist == Some(32) },
    Feature { args: &["--mixed-short-prefill-first"], active: |o| o.mixed_experiments.short_prefill_first },
    Feature { args: &["--mixed-loopcd-prefill"], active: |o| o.mixed_experiments.loopcd_prefill },
];

fn check(features: &[Feature], tier: &str, preset_first: bool) {
    let mut words: Vec<_> = features.iter().flat_map(|f| f.args.iter().copied()).collect();
    if preset_first {
        words.insert(0, tier);
    } else {
        words.push(tier);
    }
    let args: Vec<_> = words.iter().map(|s| (*s).to_owned()).collect();
    let result = parse_serve(&args, 64, |_| Err(std::env::VarError::NotPresent)).and_then(|mut o| {
        apply_ink_switches(&mut o, |_| Err(std::env::VarError::NotPresent))?;
        Ok(o)
    });
    let opts = result.unwrap_or_else(|e| panic!("{words:?}: {e}"));
    assert_eq!(serve::validate_effort(&opts.effort).unwrap(), if tier == "--flash" { "0" } else { "0.99" });
    for f in FEATURES {
        let flash_disables = matches!(f.args[0], "--loopcd" | "--prompt-lookup");
        let preset_default = tier == "--flash" && !flash_disables && f.args[0] != "--dspark";
        let explicit = features.iter().any(|s| s.args == f.args);
        let requested = preset_default || (explicit && (tier != "--flash" || preset_first || !flash_disables));
        assert_eq!((f.active)(&opts), requested, "unexpected effective state for {:?} in {words:?}", f.args);
    }
}

#[test]
fn profile_flags_preserve_each_other_in_both_orders() {
    for tier in ["--flash", "--pro"] {
        for first in [true, false] {
            check(&[], tier, first);
            for (i, f) in FEATURES.iter().enumerate() {
                check(&[*f], tier, first);
                for g in &FEATURES[i+1..] {
                    check(&[*f, *g], tier, first);
                    check(&[*g, *f], tier, first);
                }
            }
            check(FEATURES, tier, first);
        }
    }
}

#[test]
fn flash_experiments_can_be_selected_together_and_removed_individually() {
    let parse = |flags: &[&str]| {
        let args = flags.iter().map(|&flag| flag.to_owned()).collect::<Vec<_>>();
        let mut o = parse_serve(&args, 64, |_| Err(std::env::VarError::NotPresent)).unwrap();
        apply_ink_switches(&mut o, |_| Err(std::env::VarError::NotPresent)).unwrap();
        (o.guided_lookup, o.loopcd_experiment.greedy_shortlist, o.cold_prefix, o.reasoning_loop)
    };
    let mut args = vec!["--flash", "--draft-k", "1"];
    assert_eq!(parse(&args), (false, false, serve::ColdPrefixMode::Off, serve::ReasoningLoopMode::Off));
    args.extend(["--prompt-lookup", "--guided-lookup", "--loopcd-greedy-shortlist", "--cold-prefix", "on", "--reasoning-loop", "close"]);
    assert_eq!(parse(&args), (true, true, serve::ColdPrefixMode::On, serve::ReasoningLoopMode::Close));
    args.extend(["--no-loopcd-greedy-shortlist", "--reasoning-loop", "observe"]);
    assert_eq!(parse(&args), (true, false, serve::ColdPrefixMode::On, serve::ReasoningLoopMode::Observe));
    args.extend(["--no-guided-lookup", "--cold-prefix", "shadow"]);
    assert_eq!(parse(&args), (false, false, serve::ColdPrefixMode::Shadow, serve::ReasoningLoopMode::Observe));
}
