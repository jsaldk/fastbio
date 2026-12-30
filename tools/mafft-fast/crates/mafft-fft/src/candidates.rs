/// Candidate lag selection from cross-correlation profiles.
///
/// Ports the C `getKouho()` function from fftFunctions.c.

/// A candidate lag position with its correlation score.
#[derive(Debug, Clone)]
pub struct Candidate {
    /// The lag (shift) between the two sequences.
    /// Positive = seq2 shifted right relative to seq1.
    pub lag: i32,
    /// The correlation score at this lag.
    pub score: f64,
}

/// Find the top `n` candidate lags from a correlation profile.
///
/// The correlation array has length `nlen2`. The lag is computed relative
/// to the midpoint (`nlen2 / 2`), matching the C convention where
/// `kouho[j] = ikouho - nlen4`.
///
/// This is a greedy selection: after picking the best, its score is
/// suppressed and the next-best is found, etc.
///
/// Ports the C `getKouho()` function.
pub fn get_top_candidates(correlation: &[f64], n: usize) -> Vec<Candidate> {
    let nlen2 = correlation.len();
    let nlen4 = nlen2 / 2;
    if n == 0 {
        return Vec::new();
    }

    // Single-pass bounded top-n selection (descending score, smallest index on
    // ties, matching C's `getKouho` / `getKouho_fast` in fftFunctions.c:
    // cutoff `> -9999.9`, and once eligible entries are exhausted repeat the
    // last selected index, or 0 if none).
    const KOUHO_FLOOR: f64 = -9999.9;
    let mut top: Vec<(usize, f64)> = Vec::with_capacity(n + 1);
    let mut min_score = KOUHO_FLOOR;
    for (i, &s) in correlation.iter().enumerate() {
        if !(s > KOUHO_FLOOR) {
            continue;
        }
        if top.len() == n && !(s > min_score) {
            continue;
        }
        // Insert keeping descending score, ascending index on equal score.
        let pos = top
            .iter()
            .position(|&(idx, sc)| s > sc || (s == sc && i < idx))
            .unwrap_or(top.len());
        if pos < n {
            if top.len() == n {
                top.pop();
            }
            top.insert(pos, (i, s));
            if top.len() == n {
                min_score = top[n - 1].1;
            }
        }
    }

    let last_idx = top.last().map(|&(idx, _)| idx).unwrap_or(0);
    let mut candidates = Vec::with_capacity(n);
    for (idx, score) in top {
        candidates.push(Candidate {
            lag: idx as i32 - nlen4 as i32,
            score,
        });
    }
    while candidates.len() < n {
        candidates.push(Candidate {
            lag: last_idx as i32 - nlen4 as i32,
            score: KOUHO_FLOOR,
        });
    }
    candidates
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_strongest_peak() {
        let mut corr = vec![0.0; 64];
        corr[20] = 5.0; // lag = 20 - 32 = -12
        corr[40] = 10.0; // lag = 40 - 32 = 8
        corr[50] = 3.0; // lag = 50 - 32 = 18

        let cands = get_top_candidates(&corr, 3);
        assert_eq!(cands.len(), 3);
        assert_eq!(cands[0].lag, 8); // strongest peak
        assert!((cands[0].score - 10.0).abs() < 1e-10);
        assert_eq!(cands[1].lag, -12); // second
        assert_eq!(cands[2].lag, 18); // third
    }

    #[test]
    fn lag_is_relative_to_midpoint() {
        let mut corr = vec![0.0; 128];
        corr[64] = 1.0; // exactly at midpoint → lag 0
        let cands = get_top_candidates(&corr, 1);
        assert_eq!(cands[0].lag, 0);
    }

    #[test]
    fn respects_c_floor_and_repeats_last_when_exhausted() {
        // C `getKouho` ignores entries <= -9999.9 and repeats the last chosen
        // index once all eligible entries have been emitted.
        let corr = vec![-20000.0, 5.0, -10000.0, 2.0];
        let cands = get_top_candidates(&corr, 4);
        let lags: Vec<i32> = cands.iter().map(|c| c.lag).collect();
        // nlen2 = 4, nlen4 = 2: idx 1 -> -1, idx 3 -> +1, then repeat idx 3 -> +1
        assert_eq!(lags, vec![-1, 1, 1, 1]);
    }
}
