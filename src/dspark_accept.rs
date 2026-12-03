//! Offline acceptance of a suffix draft against a token body.
//!
//! The proposer lives in this module. It does not read hidden states and does not claim a speed.

/// Longest suffix order scanned by [`suffix_draft`].
const MAX_ORDER: usize = 4;

/// Token ids below this value are in vocabulary. Nothing is banned.
const N_VOCAB: usize = u32::MAX as usize;

/// Count of equal leading tokens. An empty draft is 0.
pub fn acceptance_len(draft: &[u32], target: &[u32]) -> usize {
    draft.iter().zip(target).take_while(|(d, t)| d == t).count()
}

/// Mean of [`acceptance_len`] over `(draft, target)` samples. Empty input is 0.0.
pub fn mean_acceptance(samples: &[(Vec<u32>, Vec<u32>)]) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum: usize = samples.iter().map(|(draft, target)| acceptance_len(draft, target)).sum();
    sum as f64 / samples.len() as f64
}

fn in_vocab(tok: u32) -> bool {
    (tok as usize) < N_VOCAB
}

/// Draft up to `k` tokens from the most recent earlier suffix match in `history`.
///
/// Orders run from `min(4, history.len() - 1)` down to 1. The needle is the last `order` tokens.
/// Earlier history is scanned from the end, so the first hit is the most recent match other than
/// the needle itself. The draft is the in-vocab run immediately after that match, truncated to `k`,
/// with no padding. No match yields an empty draft.
pub fn suffix_draft(history: &[u32], k: usize) -> Vec<u32> {
    if k == 0 || history.len() < 2 {
        return Vec::new();
    }
    let max_n = MAX_ORDER.min(history.len() - 1);
    for order in (1..=max_n).rev() {
        let needle = &history[history.len() - order..];
        let search_end = history.len() - order;
        for start in (0..search_end).rev() {
            if &history[start..start + order] != needle {
                continue;
            }
            let first = history[start + order];
            if !in_vocab(first) {
                continue;
            }
            let mut toks = Vec::with_capacity(k);
            for &cand in history[start + order..].iter().take(k) {
                if !in_vocab(cand) {
                    break;
                }
                toks.push(cand);
            }
            return toks;
        }
    }
    Vec::new()
}

/// Offline acceptance length at each position of a token body.
///
/// For each `p` in `1..tokens.len()`, history is `tokens[..p]` and the target is `tokens[p..]`.
/// The score is [`acceptance_len`] of a [`suffix_draft`] of that history against the target.
pub fn suffix_acceptance(tokens: &[u32], k: usize) -> Vec<usize> {
    (1..tokens.len())
        .map(|p| acceptance_len(&suffix_draft(&tokens[..p], k), &tokens[p..]))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn acceptance_len_counts_equal_leading_tokens() {
        assert_eq!(acceptance_len(&[1, 2, 9], &[1, 2, 3]), 2);
        assert_eq!(acceptance_len(&[], &[1]), 0);
    }

    #[test]
    fn suffix_draft_repeated_pair_or_empty() {
        assert_eq!(suffix_draft(&[7, 8, 7, 8], 2), vec![7, 8]);
        assert_eq!(suffix_draft(&[1, 2, 3], 2), Vec::<u32>::new());
    }

    #[test]
    fn suffix_acceptance_on_repeating_body_has_positive_mean() {
        let tokens = [7u32, 8, 7, 8, 7];
        let lens = suffix_acceptance(&tokens, 2);
        assert_eq!(lens, vec![0, 0, 2, 1]);
        let mean = lens.iter().sum::<usize>() as f64 / lens.len() as f64;
        assert!(mean > 0.0);
        let samples: Vec<(Vec<u32>, Vec<u32>)> = (1..tokens.len())
            .map(|p| (suffix_draft(&tokens[..p], 2), tokens[p..].to_vec()))
            .collect();
        assert_eq!(mean_acceptance(&samples), mean);
        assert_eq!(mean_acceptance(&[]), 0.0);
    }
}
