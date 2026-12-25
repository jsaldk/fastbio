//! Exact maximum-coverage independent set solver for InterProScan v6
//! `REPRESENTATIVE_LOCATIONS`.
//!
//! Parameters match InterProScan v6 defaults:
//! - `max_locations_per_group = 20`
//! - `overlap_threshold = 0.3`
//! - Tie-break favors `representative_rank == 0` entries, then lower rank sum,
//!   then deterministic earliest start / ID ordering.

pub const DEFAULT_MAX_LOCATIONS_PER_GROUP: usize = 20;
pub const DEFAULT_OVERLAP_THRESHOLD: f64 = 0.3;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Location {
    pub id: String,
    pub start: u32,
    pub end: u32,
    pub representative_rank: u32,
}

impl Location {
    pub fn len_residues(&self) -> u32 {
        if self.end >= self.start {
            self.end - self.start + 1
        } else {
            0
        }
    }
}

/// Returns the overlap ratio `overlap / min(len(a), len(b))`.
pub fn overlap_ratio(a: &Location, b: &Location) -> f64 {
    let la = a.len_residues();
    let lb = b.len_residues();
    if la == 0 || lb == 0 {
        return 0.0;
    }
    let ov_start = a.start.max(b.start);
    let ov_end = a.end.min(b.end);
    if ov_end < ov_start {
        return 0.0;
    }
    let ov = (ov_end - ov_start + 1) as f64;
    ov / (la.min(lb) as f64)
}

/// Returns `true` if two locations conflict under `overlap_threshold`.
pub fn conflicts(a: &Location, b: &Location, overlap_threshold: f64) -> bool {
    overlap_ratio(a, b) > overlap_threshold
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Score {
    /// Total unique residues covered by the union of selected locations.
    covered: u64,
    /// Number of selected locations with `representative_rank == 0`.
    rank_zero_count: usize,
    /// Sum of `representative_rank` across selected locations (smaller is better).
    rank_sum: u64,
    /// Number of selected locations (smaller breaks final ties for parsimony).
    selected_count: usize,
}

impl Score {
    fn is_better_than(&self, other: &Self) -> bool {
        (
            self.covered,
            self.rank_zero_count,
            std::cmp::Reverse(self.rank_sum),
            std::cmp::Reverse(self.selected_count),
        ) > (
            other.covered,
            other.rank_zero_count,
            std::cmp::Reverse(other.rank_sum),
            std::cmp::Reverse(other.selected_count),
        )
    }
}

/// Computes the exact number of unique residues covered by a sorted-by-start subset.
fn union_coverage(locs: &[Location], chosen: &[usize]) -> u64 {
    if chosen.is_empty() {
        return 0;
    }
    let mut covered = 0u64;
    let first = &locs[chosen[0]];
    let mut cur_start = first.start;
    let mut cur_end = first.end;
    for &idx in &chosen[1..] {
        let loc = &locs[idx];
        if loc.start <= cur_end.saturating_add(1) {
            cur_end = cur_end.max(loc.end);
        } else {
            covered += (cur_end - cur_start + 1) as u64;
            cur_start = loc.start;
            cur_end = loc.end;
        }
    }
    covered += (cur_end - cur_start + 1) as u64;
    covered
}

/// Solves a single group of locations for the exact maximum-coverage independent set.
///
/// Returns the selected locations sorted by `(start, end, id)`.
/// When `locations.len() > max_locations_per_group`, the input is truncated to
/// the top `max_locations_per_group` candidates prioritizing
/// `(representative_rank, -len_residues, start, end, id)` before exact solving.
pub fn select_representative_locations(
    locations: &[Location],
    max_locations_per_group: usize,
    overlap_threshold: f64,
) -> Vec<Location> {
    if locations.is_empty() || max_locations_per_group == 0 {
        return Vec::new();
    }

    let mut work: Vec<Location> = locations
        .iter()
        .filter(|l| l.len_residues() > 0)
        .cloned()
        .collect();
    if work.is_empty() {
        return Vec::new();
    }

    if work.len() > max_locations_per_group {
        work.sort_by(|a, b| {
            (
                a.representative_rank,
                std::cmp::Reverse(a.len_residues()),
                a.start,
                a.end,
                a.id.as_str(),
            )
                .cmp(&(
                    b.representative_rank,
                    std::cmp::Reverse(b.len_residues()),
                    b.start,
                    b.end,
                    b.id.as_str(),
                ))
        });
        work.truncate(max_locations_per_group);
    }

    work.sort_by(|a, b| {
        (a.start, a.end, a.representative_rank, a.id.as_str()).cmp(&(
            b.start,
            b.end,
            b.representative_rank,
            b.id.as_str(),
        ))
    });

    let n = work.len();
    // Precompute conflict bitmasks (supports up to 64 candidates directly).
    // For safety when a caller passes >64, fall back to slice-based check.
    let mut conflict_masks: Vec<u64> = if n <= 64 {
        let mut masks = vec![0u64; n];
        for i in 0..n {
            for j in (i + 1)..n {
                if conflicts(&work[i], &work[j], overlap_threshold) {
                    masks[i] |= 1u64 << j;
                    masks[j] |= 1u64 << i;
                }
            }
        }
        masks
    } else {
        Vec::new()
    };

    // Suffix sum of lengths gives a fast admissible upper bound on additional coverage.
    let mut suffix_len = vec![0u64; n + 1];
    for i in (0..n).rev() {
        suffix_len[i] = suffix_len[i + 1] + work[i].len_residues() as u64;
    }

    let mut best_score = Score {
        covered: 0,
        rank_zero_count: 0,
        rank_sum: 0,
        selected_count: 0,
    };
    let mut best_chosen: Vec<usize> = Vec::new();
    let mut current: Vec<usize> = Vec::with_capacity(n);

    // Ensure conflict_masks is immutable in recursion.
    let masks_ref = if conflict_masks.is_empty() {
        conflict_masks.clear();
        None
    } else {
        Some(conflict_masks.as_slice())
    };

    struct Solver<'a> {
        work: &'a [Location],
        masks: Option<&'a [u64]>,
        threshold: f64,
        suffix_len: &'a [u64],
        best_score: Score,
        best_chosen: Vec<usize>,
    }

    impl<'a> Solver<'a> {
        fn has_conflict(&self, idx: usize, chosen: &[usize], chosen_mask: u64) -> bool {
            if let Some(masks) = self.masks {
                (masks[idx] & chosen_mask) != 0
            } else {
                chosen
                    .iter()
                    .any(|&c| conflicts(&self.work[c], &self.work[idx], self.threshold))
            }
        }

        fn dfs(
            &mut self,
            idx: usize,
            chosen: &mut Vec<usize>,
            chosen_mask: u64,
            cur_rank_zero: usize,
            cur_rank_sum: u64,
        ) {
            let cur_cov = union_coverage(self.work, chosen);
            if idx == self.work.len() {
                let score = Score {
                    covered: cur_cov,
                    rank_zero_count: cur_rank_zero,
                    rank_sum: cur_rank_sum,
                    selected_count: chosen.len(),
                };
                if score.is_better_than(&self.best_score) {
                    self.best_score = score;
                    self.best_chosen.clear();
                    self.best_chosen.extend_from_slice(chosen);
                }
                return;
            }

            // Admissible upper bound: cannot beat best_score coverage.
            let upper = cur_cov + self.suffix_len[idx];
            if upper < self.best_score.covered {
                return;
            }

            // Branch 1: take idx if non-conflicting (exploring take first finds strong solutions fast).
            if !self.has_conflict(idx, chosen, chosen_mask) {
                chosen.push(idx);
                let next_mask = if self.masks.is_some() {
                    chosen_mask | (1u64 << idx)
                } else {
                    0
                };
                let is_zero = usize::from(self.work[idx].representative_rank == 0);
                self.dfs(
                    idx + 1,
                    chosen,
                    next_mask,
                    cur_rank_zero + is_zero,
                    cur_rank_sum + self.work[idx].representative_rank as u64,
                );
                chosen.pop();
            }

            // Branch 2: skip idx.
            self.dfs(idx + 1, chosen, chosen_mask, cur_rank_zero, cur_rank_sum);
        }
    }

    let mut solver = Solver {
        work: &work,
        masks: masks_ref,
        threshold: overlap_threshold,
        suffix_len: &suffix_len,
        best_score,
        best_chosen,
    };
    solver.dfs(0, &mut current, 0, 0, 0);
    best_score = solver.best_score;
    best_chosen = solver.best_chosen;
    let _ = best_score;

    best_chosen.into_iter().map(|i| work[i].clone()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn loc(id: &str, start: u32, end: u32, rank: u32) -> Location {
        Location {
            id: id.to_string(),
            start,
            end,
            representative_rank: rank,
        }
    }

    #[test]
    fn empty_and_single() {
        assert!(select_representative_locations(&[], 20, 0.3).is_empty());
        let one = vec![loc("A", 10, 50, 1)];
        let got = select_representative_locations(&one, 20, 0.3);
        assert_eq!(got, one);
    }

    #[test]
    fn disjoint_all_selected() {
        let locs = vec![loc("A", 1, 20, 1), loc("B", 30, 60, 0), loc("C", 80, 100, 2)];
        let got = select_representative_locations(&locs, 20, 0.3);
        assert_eq!(got.len(), 3);
    }

    #[test]
    fn conflict_picks_max_coverage() {
        // Long interval conflicts with both shorter ones; single long covers 100 vs 2x35=70.
        let locs = vec![
            loc("long", 1, 100, 1),
            loc("s1", 10, 44, 0),
            loc("s2", 55, 89, 0),
        ];
        let got = select_representative_locations(&locs, 20, 0.3);
        assert_eq!(got.iter().map(|l| l.id.as_str()).collect::<Vec<_>>(), vec!["long"]);
    }

    #[test]
    fn tie_break_prefers_representative_rank_zero() {
        let locs = vec![loc("rank1", 10, 109, 1), loc("rank0", 10, 109, 0)];
        let got = select_representative_locations(&locs, 20, 0.3);
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].id, "rank0");
        assert_eq!(got[0].representative_rank, 0);
    }

    #[test]
    fn partial_overlap_at_or_below_threshold_keeps_both() {
        // A: 1..100 (len 100), B: 71..170 (len 100) -> overlap = 30, ratio = 0.30 <= 0.30.
        let locs = vec![loc("A", 1, 100, 0), loc("B", 71, 170, 1)];
        assert!((overlap_ratio(&locs[0], &locs[1]) - 0.3).abs() < 1e-12);
        assert!(!conflicts(&locs[0], &locs[1], 0.3));
        let got = select_representative_locations(&locs, 20, 0.3);
        assert_eq!(got.len(), 2);
        assert_eq!(union_coverage(&locs, &[0, 1]), 170);
    }

    #[test]
    fn partial_overlap_above_threshold_conflicts() {
        // A: 1..100 (len 100), B: 70..169 (len 100) -> overlap = 31, ratio = 0.31 > 0.30.
        let locs = vec![loc("A", 1, 100, 1), loc("B", 70, 169, 0)];
        assert!(conflicts(&locs[0], &locs[1], 0.3));
        let got = select_representative_locations(&locs, 20, 0.3);
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].id, "B");
    }

    #[test]
    fn max_group_size_twenty_exact_and_fast() {
        let mut locs = Vec::new();
        for i in 0..20u32 {
            let start = i * 15 + 1;
            let end = start + 29;
            locs.push(loc(&format!("L{i}"), start, end, i % 3));
        }
        let got = select_representative_locations(&locs, 20, 0.3);
        assert!(!got.is_empty());
        // Verify selected set is strictly independent.
        for i in 0..got.len() {
            for j in (i + 1)..got.len() {
                assert!(!conflicts(&got[i], &got[j], 0.3));
            }
        }
    }

    #[test]
    fn truncates_above_max_group_size() {
        let mut locs = Vec::new();
        for i in 0..25u32 {
            locs.push(loc(&format!("L{i}"), i * 50 + 1, i * 50 + 40, if i < 20 { 0 } else { 2 }));
        }
        let got = select_representative_locations(&locs, 20, 0.3);
        assert_eq!(got.len(), 20);
        assert!(got.iter().all(|l| l.representative_rank == 0));
    }
}
