//! Thinking-loop guard: close a turn's thinking when it has fallen into a degenerate repeat.
//!
//! Ported from djkz/erisinky `564a195` (`src/varloop_bench.rs`, `RepetitionGuard`), branch `turbo-varloop`,
//! GPL-3.0-or-later. Copyright (C) 2026 Eris; Copyright (C) 2026 Timur Kunayev. Itself ported there from
//! djkz/inkling-ikv `src/agent.rs`. Inky is GPL-3.0-or-later as well.
//!
//! What is taken: the two loop tests of `RepetitionGuard::is_looping`, unchanged in their numbers. Over the last
//! 192 thinking tokens, checked every 8 tokens once 48 are held:
//! - a period of 4 to 48 tokens repeated three times exactly at the end of the window, or
//! - fewer than 25% distinct 4-grams among the last 128 tokens.
//!
//! What is left out: the bigram-novelty counters (computed upstream but never read: `is_usefulness_dropped` returns
//! `is_looping`), and the upstream answer-side stop. Agents emit legitimately repetitive code and tool JSON, so the
//! guard only watches `<|content_thinking|>`. When it fires, serve closes thinking with the same forced sequence the
//! thinking cap uses (`think_cap`), so the model goes on to a tool call or an answer.
//!
//! Off by default. `INK_THINK_LOOP_GUARD=1` turns it on (internal developer setting, read once per process).

use std::collections::{HashSet, VecDeque};

/// Thinking tokens held for the tests (upstream `cap`).
const WINDOW: usize = 192;
/// No verdict before this many tokens.
const MIN_TOKENS: usize = 48;
/// Tokens between checks; the verdict of the last check stands in between.
const CHECK_EVERY: usize = 8;
/// Shortest and longest repeat period, in tokens.
const MIN_PERIOD: usize = 4;
const MAX_PERIOD: usize = 48;
/// Span and floor of the distinct-4-gram test.
const NGRAM_SPAN: usize = 128;
const MIN_DISTINCT_4GRAM: f32 = 0.25;

/// Reads `INK_THINK_LOOP_GUARD` once: `1`, `true` or `on` enables the guard.
pub(super) fn enabled_from_env() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("INK_THINK_LOOP_GUARD")
            .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on"))
            .unwrap_or(false)
    })
}

#[derive(Clone, Debug, Default)]
pub(super) struct LoopGuard {
    window: VecDeque<u32>,
    since_check: usize,
    last: bool,
}

impl LoopGuard {
    /// Forget everything: a new thinking span starts.
    pub(super) fn reset(&mut self) {
        self.window.clear();
        self.since_check = 0;
        self.last = false;
    }

    /// Adds one thinking token and says whether the span is now looping.
    pub(super) fn push(&mut self, tok: u32) -> bool {
        if self.window.len() == WINDOW {
            self.window.pop_front();
        }
        self.window.push_back(tok);
        self.since_check += 1;
        self.is_looping()
    }

    fn is_looping(&mut self) -> bool {
        if self.window.len() < MIN_TOKENS {
            return false;
        }
        if self.since_check < CHECK_EVERY {
            return self.last;
        }
        self.since_check = 0;
        self.window.make_contiguous();
        let s = self.window.as_slices().0;
        self.last = periodic_tail(s)
            || (s.len() >= NGRAM_SPAN && distinct_4gram_ratio(&s[s.len() - NGRAM_SPAN..]) < MIN_DISTINCT_4GRAM);
        self.last
    }
}

/// The last `3p` tokens are one `p`-token block written three times, for some `p` in `MIN_PERIOD..=MAX_PERIOD`.
fn periodic_tail(s: &[u32]) -> bool {
    let n = s.len();
    let max_p = (n / 3).min(MAX_PERIOD);
    (MIN_PERIOD..=max_p).any(|p| {
        let (a, b, c) = (&s[n - 3 * p..n - 2 * p], &s[n - 2 * p..n - p], &s[n - p..]);
        a == b && b == c
    })
}

fn distinct_4gram_ratio(toks: &[u32]) -> f32 {
    if toks.len() < 8 {
        return 1.0;
    }
    let total = toks.len() - 3;
    let uniq: HashSet<[u32; 4]> = toks.windows(4).map(|w| [w[0], w[1], w[2], w[3]]).collect();
    uniq.len() as f32 / total as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn first_fire(toks: &[u32]) -> Option<usize> {
        let mut g = LoopGuard::default();
        toks.iter().position(|&t| g.push(t))
    }

    /// Pseudo-random, non-repeating token stream (no 4-gram repeats in practice).
    fn fresh(n: usize, seed: u64) -> Vec<u32> {
        let mut x = seed | 1;
        (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                (x % 50_000) as u32
            })
            .collect()
    }

    #[test]
    fn novel_text_never_fires() {
        assert_eq!(first_fire(&fresh(5000, 7)), None);
    }

    #[test]
    fn period_repeated_three_times_fires() {
        let mut t = fresh(100, 3);
        let block = fresh(20, 99);
        for _ in 0..3 {
            t.extend_from_slice(&block);
        }
        let at = first_fire(&t).expect("a 20-token block written 3 times is a loop");
        assert!(at >= 100 + 40, "fires only once the third copy has started, at {at}");
        assert!(at < t.len() + CHECK_EVERY);
    }

    #[test]
    fn period_repeated_twice_does_not_fire() {
        let mut t = fresh(100, 5);
        let block = fresh(30, 11);
        t.extend_from_slice(&block);
        t.extend_from_slice(&block);
        t.extend(fresh(100, 13));
        assert_eq!(first_fire(&t), None);
    }

    #[test]
    fn periods_outside_4_to_48_do_not_fire() {
        // period 3, three times: 9 tokens, too short a period
        let mut t = fresh(100, 17);
        for _ in 0..3 {
            t.extend_from_slice(&[1, 2, 3]);
        }
        t.extend(fresh(50, 19));
        assert_eq!(first_fire(&t), None);
        // period 60, three times: too long a period, and 128 tokens of it keep 60 distinct 4-grams (48%)
        let mut t = fresh(20, 23);
        let block = fresh(60, 29);
        for _ in 0..3 {
            t.extend_from_slice(&block);
        }
        assert_eq!(first_fire(&t), None);
    }

    #[test]
    fn low_distinct_4grams_fire_without_an_exact_period() {
        // An 8-token phrase, each copy followed by one of three filler tokens in a non-repeating order: no
        // exact period, but 128 tokens hold only a handful of distinct 4-grams.
        let phrase = fresh(8, 31);
        let order = fresh(40, 53);
        let mut t = fresh(60, 37);
        for &o in &order {
            t.extend_from_slice(&phrase);
            t.push(1000 + o % 3);
        }
        let tail = &t[t.len() - NGRAM_SPAN..];
        assert!(distinct_4gram_ratio(tail) < MIN_DISTINCT_4GRAM, "{}", distinct_4gram_ratio(tail));
        assert!(first_fire(&t).is_some());
    }

    #[test]
    fn verdict_is_rechecked_every_8_tokens() {
        let mut g = LoopGuard::default();
        let block = fresh(10, 41);
        let mut fired_at = None;
        for (i, &x) in block.iter().cycle().take(200).enumerate() {
            if g.push(x) {
                fired_at = Some(i);
                break;
            }
        }
        let at = fired_at.expect("fires");
        assert!(at + 1 >= MIN_TOKENS && (at + 1) % CHECK_EVERY == 0, "checks land on multiples of 8, got {at}");
    }

    #[test]
    fn reset_forgets_the_span() {
        let mut g = LoopGuard::default();
        let block = fresh(10, 43);
        for &x in block.iter().cycle().take(64) {
            g.push(x);
        }
        g.reset();
        assert!(!fresh(40, 47).iter().any(|&x| g.push(x)));
    }
}
