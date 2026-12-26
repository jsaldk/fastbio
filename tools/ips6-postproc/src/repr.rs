//! Exact maximum-coverage independent set solver for InterProScan v6
//! `REPRESENTATIVE_LOCATIONS`, matching `ProcessReprLocations.groovy` and
//! `CandidateLocation.groovy`.
//!
//! Parameters match InterProScan v6 defaults:
//! - `max_locations_per_group = 20`
//! - `overlap_threshold = 0.3` (inclusive: `overlap / min_len >= threshold`)
//! - `representative_types = ["family", "domain"]`
//! - Within each overlapping group, candidates are sorted by
//!   `(-residue_count, representative_rank)` and capped at `max_locations_per_group`.
//! - Tie-break maximizes unique covered residues, then count of
//!   `representative_rank == 0` entries.

use crate::add_xrefs::{collect_json_files, write_json_file};
use crate::json::{parse_json, JsonValue};
use std::fs;
use std::path::Path;

pub const DEFAULT_MAX_LOCATIONS_PER_GROUP: usize = 20;
/// Matches stock `ProcessReprLocations.groovy:26` (`float locationOverlapThreshold = 0.3`),
/// which widens in IEEE 754 to `0.30000001192092895508` so exact `0.3` ratios (e.g. `15 / 50`)
/// do not conflict.
pub const DEFAULT_OVERLAP_THRESHOLD: f64 = 0.3_f32 as f64;
pub const REPRESENTATIVE_TYPES: [&str; 2] = ["family", "domain"];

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

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ReprStats {
    pub files: usize,
    pub sequences: usize,
    pub candidate_locations: usize,
    pub groups: usize,
    pub representative_locations: usize,
    pub skipped_interpro_n: usize,
}

impl ReprStats {
    fn add_assign(&mut self, other: Self) {
        self.files += other.files;
        self.sequences += other.sequences;
        self.candidate_locations += other.candidate_locations;
        self.groups += other.groups;
        self.representative_locations += other.representative_locations;
        self.skipped_interpro_n += other.skipped_interpro_n;
    }
}

/// Normalizes inclusive `(start, end)` intervals into sorted, disjoint, non-adjacent ranges.
fn normalize_ranges(mut raw: Vec<(u32, u32)>) -> Vec<(u32, u32)> {
    if raw.is_empty() {
        return raw;
    }
    for (s, e) in &mut raw {
        if *s > *e {
            std::mem::swap(s, e);
        }
    }
    raw.sort_unstable();
    let mut merged: Vec<(u32, u32)> = Vec::with_capacity(raw.len());
    let mut cur = raw[0];
    for &(s, e) in &raw[1..] {
        if s <= cur.1.saturating_add(1) {
            cur.1 = cur.1.max(e);
        } else {
            merged.push(cur);
            cur = (s, e);
        }
    }
    merged.push(cur);
    merged
}

#[inline]
fn ranges_len(ranges: &[(u32, u32)]) -> u64 {
    ranges.iter().map(|&(s, e)| (e - s + 1) as u64).sum()
}

/// Two-pointer overlap count between two sorted disjoint inclusive interval lists.
fn ranges_overlap(a: &[(u32, u32)], b: &[(u32, u32)]) -> u64 {
    let mut i = 0;
    let mut j = 0;
    let mut ov = 0u64;
    while i < a.len() && j < b.len() {
        let s = a[i].0.max(b[j].0);
        let e = a[i].1.min(b[j].1);
        if e >= s {
            ov += (e - s + 1) as u64;
        }
        if a[i].1 < b[j].1 {
            i += 1;
        } else {
            j += 1;
        }
    }
    ov
}

#[inline]
fn ranges_conflict(
    a: &[(u32, u32)],
    a_len: u64,
    b: &[(u32, u32)],
    b_len: u64,
    threshold: f64,
) -> bool {
    if a_len == 0 || b_len == 0 {
        return false;
    }
    let ov = ranges_overlap(a, b);
    ov > 0 && (ov as f64 / a_len.min(b_len) as f64) >= threshold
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

/// Returns `true` if two locations conflict under `overlap_threshold` (inclusive `>=`).
pub fn conflicts(a: &Location, b: &Location, overlap_threshold: f64) -> bool {
    let ov = overlap_ratio(a, b);
    ov > 0.0 && ov >= overlap_threshold
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Score {
    /// Total unique residues covered by the union of selected locations.
    covered: u64,
    /// Number of selected locations with `representative_rank == 0`.
    rank_zero_count: usize,
}

impl Score {
    #[inline]
    fn is_better_than(&self, other: &Self) -> bool {
        self.covered > other.covered
            || (self.covered == other.covered && self.rank_zero_count > other.rank_zero_count)
    }
}

struct CandidateItem<'a> {
    ranges: &'a [(u32, u32)],
    residue_count: u64,
    rank: u32,
}

/// Computes the exact number of unique residues covered by `chosen` candidate indices.
fn union_coverage_ranges(
    items: &[CandidateItem<'_>],
    chosen: &[usize],
    scratch: &mut Vec<(u32, u32)>,
) -> u64 {
    if chosen.is_empty() {
        return 0;
    }
    scratch.clear();
    for &idx in chosen {
        scratch.extend_from_slice(items[idx].ranges);
    }
    if scratch.len() == 1 {
        return (scratch[0].1 - scratch[0].0 + 1) as u64;
    }
    scratch.sort_unstable();
    let mut covered = 0u64;
    let mut cur = scratch[0];
    for &(s, e) in &scratch[1..] {
        if s <= cur.1.saturating_add(1) {
            cur.1 = cur.1.max(e);
        } else {
            covered += (cur.1 - cur.0 + 1) as u64;
            cur = (s, e);
        }
    }
    covered += (cur.1 - cur.0 + 1) as u64;
    covered
}

/// Solves a single already-truncated group (`items.len() <= max_locations_per_group` typically)
/// for the exact maximum-coverage independent set matching `ProcessReprLocations.groovy`.
/// Returns indices into `items`.
fn solve_group_indices(items: &[CandidateItem<'_>], overlap_threshold: f64) -> Vec<usize> {
    let n = items.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![0];
    }

    let conflict_masks: Option<Vec<u64>> = if n <= 64 {
        let mut masks = vec![0u64; n];
        for i in 0..n {
            for j in (i + 1)..n {
                if ranges_conflict(
                    items[i].ranges,
                    items[i].residue_count,
                    items[j].ranges,
                    items[j].residue_count,
                    overlap_threshold,
                ) {
                    masks[i] |= 1u64 << j;
                    masks[j] |= 1u64 << i;
                }
            }
        }
        Some(masks)
    } else {
        None
    };

    let mut suffix_len = vec![0u64; n + 1];
    for i in (0..n).rev() {
        suffix_len[i] = suffix_len[i + 1] + items[i].residue_count;
    }

    struct Solver<'a, 'b> {
        items: &'a [CandidateItem<'b>],
        masks: Option<&'a [u64]>,
        threshold: f64,
        suffix_len: &'a [u64],
        best_score: Score,
        best_chosen: Vec<usize>,
        scratch: Vec<(u32, u32)>,
    }

    impl<'a, 'b> Solver<'a, 'b> {
        #[inline]
        fn has_conflict(&self, idx: usize, chosen: &[usize], chosen_mask: u64) -> bool {
            if let Some(masks) = self.masks {
                (masks[idx] & chosen_mask) != 0
            } else {
                chosen.iter().any(|&c| {
                    ranges_conflict(
                        self.items[c].ranges,
                        self.items[c].residue_count,
                        self.items[idx].ranges,
                        self.items[idx].residue_count,
                        self.threshold,
                    )
                })
            }
        }

        fn dfs(
            &mut self,
            idx: usize,
            chosen: &mut Vec<usize>,
            chosen_mask: u64,
            cur_rank_zero: usize,
        ) {
            let cur_cov = union_coverage_ranges(self.items, chosen, &mut self.scratch);
            if idx == self.items.len() {
                let score = Score {
                    covered: cur_cov,
                    rank_zero_count: cur_rank_zero,
                };
                if score.is_better_than(&self.best_score) {
                    self.best_score = score;
                    self.best_chosen.clear();
                    self.best_chosen.extend_from_slice(chosen);
                }
                return;
            }

            // Strictly less cannot beat or tie best_score.covered (ties still need checking for pfams).
            if cur_cov + self.suffix_len[idx] < self.best_score.covered {
                return;
            }

            if !self.has_conflict(idx, chosen, chosen_mask) {
                chosen.push(idx);
                let next_mask = if self.masks.is_some() {
                    chosen_mask | (1u64 << idx)
                } else {
                    0
                };
                let is_zero = usize::from(self.items[idx].rank == 0);
                self.dfs(idx + 1, chosen, next_mask, cur_rank_zero + is_zero);
                chosen.pop();
            }

            self.dfs(idx + 1, chosen, chosen_mask, cur_rank_zero);
        }
    }

    let mut solver = Solver {
        items,
        masks: conflict_masks.as_deref(),
        threshold: overlap_threshold,
        suffix_len: &suffix_len,
        best_score: Score {
            covered: 0,
            rank_zero_count: 0,
        },
        best_chosen: Vec::new(),
        scratch: Vec::with_capacity(n * 2),
    };
    let mut current = Vec::with_capacity(n);
    solver.dfs(0, &mut current, 0, 0);
    solver.best_chosen
}

/// Solves a single group of continuous locations for the exact maximum-coverage independent set.
///
/// Matches stock `ProcessReprLocations.groovy`:
/// - Truncates to the top `max_locations_per_group` by `(-len_residues, representative_rank)`.
/// - Uses inclusive overlap `overlap / min_len >= overlap_threshold`.
/// - Maximizes `(covered_residues, count_of_rank_zero)`.
/// - Returns selected locations sorted by `(start, end, id)`.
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

    work.sort_by(|a, b| {
        (std::cmp::Reverse(a.len_residues()), a.representative_rank)
            .cmp(&(std::cmp::Reverse(b.len_residues()), b.representative_rank))
    });
    work.truncate(max_locations_per_group);

    let single_ranges: Vec<Vec<(u32, u32)>> =
        work.iter().map(|l| vec![(l.start, l.end)]).collect();
    let items: Vec<CandidateItem<'_>> = work
        .iter()
        .zip(single_ranges.iter())
        .map(|(l, r)| CandidateItem {
            ranges: r.as_slice(),
            residue_count: l.len_residues() as u64,
            rank: l.representative_rank,
        })
        .collect();

    let chosen = solve_group_indices(&items, overlap_threshold);
    let mut out: Vec<Location> = chosen.into_iter().map(|i| work[i].clone()).collect();
    out.sort_by(|a, b| (a.start, a.end, a.id.as_str()).cmp(&(b.start, b.end, b.id.as_str())));
    out
}

fn json_as_u32(val: &JsonValue) -> Result<u32, String> {
    match val {
        JsonValue::Number(raw) => raw
            .parse::<u32>()
            .map_err(|e| format!("invalid unsigned integer '{}': {}", raw, e)),
        other => Err(format!("expected JSON number for coordinate, got {:?}", other)),
    }
}

struct JsonCandidate {
    match_idx: usize,
    loc_idx: usize,
    start: u32,
    end: u32,
    rank: u32,
    ranges: Vec<(u32, u32)>,
    residue_count: u64,
}

/// Applies `REPRESENTATIVE_LOCATIONS` in-place to a parsed InterProScan v6 matches JSON object.
pub fn apply_repr_locations(matches_doc: &mut JsonValue) -> Result<ReprStats, String> {
    apply_repr_locations_with_params(
        matches_doc,
        DEFAULT_MAX_LOCATIONS_PER_GROUP,
        DEFAULT_OVERLAP_THRESHOLD,
    )
}

/// Applies `REPRESENTATIVE_LOCATIONS` with explicit `max_locations_per_group` and `overlap_threshold`.
pub fn apply_repr_locations_with_params(
    matches_doc: &mut JsonValue,
    max_locations_per_group: usize,
    overlap_threshold: f64,
) -> Result<ReprStats, String> {
    let seqs = matches_doc
        .as_object_mut()
        .ok_or_else(|| "top-level matches JSON must be an object".to_string())?;

    let mut stats = ReprStats::default();
    for (_seq_md5, seq_matches_val) in seqs.iter_mut() {
        let seq_matches = match seq_matches_val.as_object_mut() {
            Some(m) => m,
            None => continue,
        };
        stats.sequences += 1;

        for (_acc, match_val) in seq_matches.iter() {
            if match_val.get("source").and_then(JsonValue::as_str) == Some("InterPro-N") {
                stats.skipped_interpro_n += 1;
            }
        }

        for repr_type in REPRESENTATIVE_TYPES {
            let mut candidates: Vec<JsonCandidate> = Vec::new();
            for (match_idx, (_acc, match_val)) in seq_matches.iter_mut().enumerate() {
                if match_val.get("source").and_then(JsonValue::as_str) == Some("InterPro-N") {
                    continue;
                }
                let rank = match match_val.get("representativeInfo") {
                    Some(ri) if ri.get("type").and_then(JsonValue::as_str) == Some(repr_type) => {
                        match ri.get("rank") {
                            Some(r) => json_as_u32(r)?,
                            None => continue,
                        }
                    }
                    _ => continue,
                };
                let locs = match match_val.get_mut("locations").and_then(JsonValue::as_array_mut) {
                    Some(l) => l,
                    None => continue,
                };
                for (loc_idx, loc_val) in locs.iter_mut().enumerate() {
                    let start = match loc_val.get("start") {
                        Some(v) => json_as_u32(v)?,
                        None => continue,
                    };
                    let end = match loc_val.get("end") {
                        Some(v) => json_as_u32(v)?,
                        None => continue,
                    };
                    let raw_ranges = match loc_val
                        .get_mut("fragments")
                        .and_then(JsonValue::as_array_mut)
                    {
                        Some(frags) => {
                            let mut parsed: Vec<(u32, u32)> = Vec::with_capacity(frags.len());
                            for frag in frags.iter() {
                                let fs = frag.get("start").map(json_as_u32).transpose()?;
                                let fe = frag.get("end").map(json_as_u32).transpose()?;
                                if let (Some(fs), Some(fe)) = (fs, fe) {
                                    parsed.push((fs, fe));
                                }
                            }
                            if frags.len() > 1 {
                                // Match CandidateLocation.sortFragments() ascending by (start, end).
                                frags.sort_by(|a, b| {
                                    let ka = (
                                        a.get("start").and_then(|v| json_as_u32(v).ok()).unwrap_or(0),
                                        a.get("end").and_then(|v| json_as_u32(v).ok()).unwrap_or(0),
                                    );
                                    let kb = (
                                        b.get("start").and_then(|v| json_as_u32(v).ok()).unwrap_or(0),
                                        b.get("end").and_then(|v| json_as_u32(v).ok()).unwrap_or(0),
                                    );
                                    ka.cmp(&kb)
                                });
                            }
                            parsed
                        }
                        None => Vec::new(),
                    };
                    let ranges = normalize_ranges(raw_ranges);
                    let residue_count = ranges_len(&ranges);
                    candidates.push(JsonCandidate {
                        match_idx,
                        loc_idx,
                        start,
                        end,
                        rank,
                        ranges,
                        residue_count,
                    });
                }
            }

            if candidates.is_empty() {
                continue;
            }
            stats.candidate_locations += candidates.len();

            candidates.sort_by(|a, b| (a.start, a.end).cmp(&(b.start, b.end)));

            let mut groups: Vec<Vec<usize>> = Vec::new();
            let mut group: Vec<usize> = vec![0];
            let mut stop = candidates[0].end;
            for (idx, c) in candidates.iter().enumerate().skip(1) {
                if c.start <= stop {
                    group.push(idx);
                    stop = stop.max(c.end);
                } else {
                    groups.push(group);
                    group = vec![idx];
                    stop = c.end;
                }
            }
            groups.push(group);
            stats.groups += groups.len();

            let mut selected: Vec<(usize, usize)> = Vec::new();
            for mut grp in groups {
                grp.sort_by(|&a, &b| {
                    (std::cmp::Reverse(candidates[a].residue_count), candidates[a].rank)
                        .cmp(&(std::cmp::Reverse(candidates[b].residue_count), candidates[b].rank))
                });
                grp.truncate(max_locations_per_group);

                if grp.len() == 1 {
                    let c = &candidates[grp[0]];
                    selected.push((c.match_idx, c.loc_idx));
                } else {
                    let items: Vec<CandidateItem<'_>> = grp
                        .iter()
                        .map(|&ci| {
                            let c = &candidates[ci];
                            CandidateItem {
                                ranges: c.ranges.as_slice(),
                                residue_count: c.residue_count,
                                rank: c.rank,
                            }
                        })
                        .collect();
                    let best = solve_group_indices(&items, overlap_threshold);
                    for bi in best {
                        let c = &candidates[grp[bi]];
                        selected.push((c.match_idx, c.loc_idx));
                    }
                }
            }

            stats.representative_locations += selected.len();
            for (match_idx, loc_idx) in selected {
                if let Some(locs) = seq_matches[match_idx]
                    .1
                    .get_mut("locations")
                    .and_then(JsonValue::as_array_mut)
                {
                    if let Some(loc_val) = locs.get_mut(loc_idx) {
                        loc_val.set("representative", JsonValue::Bool(true));
                    }
                }
            }
        }
    }

    Ok(stats)
}

/// Runs `repr-locations` on a single matches JSON file using `BufWriter` output.
pub fn run_repr_locations(input_path: &Path, output_path: &Path) -> Result<ReprStats, String> {
    let raw = fs::read(input_path)
        .map_err(|e| format!("failed to read {}: {}", input_path.display(), e))?;
    let mut doc = parse_json(&raw)?;
    let mut stats = apply_repr_locations(&mut doc)?;
    stats.files = 1;
    write_json_file(output_path, &doc)?;
    Ok(stats)
}

/// Nextflow-compatible directory-walk mode matching `bin/select-repr-locations.groovy`:
/// recursively scans `input_dir` for `*.json` files in deterministic relative-path
/// order and writes outputs to `output_dir/1.json`, `2.json`, ...
pub fn run_repr_locations_dir(input_dir: &Path, output_dir: &Path) -> Result<ReprStats, String> {
    let input_files = collect_json_files(input_dir)?;
    fs::create_dir_all(output_dir)
        .map_err(|e| format!("failed to create {}: {}", output_dir.display(), e))?;

    let mut total = ReprStats::default();
    for (i, in_path) in input_files.iter().enumerate() {
        let out_path = output_dir.join(format!("{}.json", i + 1));
        let stats = run_repr_locations(in_path, &out_path)?;
        total.add_assign(stats);
    }
    Ok(total)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn loc(id: &str, start: u32, end: u32, rank: u32) -> Location {
        Location {
            id: id.to_string(),
            start,
            end,
            representative_rank: rank,
        }
    }

    fn temp_dir(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "ips6_postproc_repr_{}_{}",
            label,
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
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
    fn partial_overlap_at_threshold_conflicts() {
        // A: 1..100 (len 100), B: 71..170 (len 100) -> overlap = 30, ratio = 0.30 >= 0.30.
        let locs = vec![loc("A", 1, 100, 0), loc("B", 71, 170, 1)];
        assert!((overlap_ratio(&locs[0], &locs[1]) - 0.3).abs() < 1e-12);
        assert!(conflicts(&locs[0], &locs[1], 0.3));
        let got = select_representative_locations(&locs, 20, 0.3);
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].id, "A");
    }

    #[test]
    fn partial_overlap_below_threshold_keeps_both() {
        // A: 1..100 (len 100), B: 72..171 (len 100) -> overlap = 29, ratio = 0.29 < 0.30.
        let locs = vec![loc("A", 1, 100, 0), loc("B", 72, 171, 1)];
        assert!(!conflicts(&locs[0], &locs[1], 0.3));
        let got = select_representative_locations(&locs, 20, 0.3);
        assert_eq!(got.len(), 2);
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
        for i in 0..got.len() {
            for j in (i + 1)..got.len() {
                assert!(!conflicts(&got[i], &got[j], 0.3));
            }
        }
    }

    #[test]
    fn truncates_above_max_group_size_by_coverage_then_rank() {
        let mut locs = Vec::new();
        for i in 0..20u32 {
            locs.push(loc(&format!("short{i}"), i * 50 + 1, i * 50 + 30, 0));
        }
        for i in 0..5u32 {
            locs.push(loc(&format!("long{i}"), 1000 + i * 100, 1000 + i * 100 + 89, 2));
        }
        let got = select_representative_locations(&locs, 20, 0.3);
        assert_eq!(got.len(), 20);
        let long_count = got.iter().filter(|l| l.id.starts_with("long")).count();
        assert_eq!(long_count, 5);
    }

    #[test]
    fn json_overlapping_domains_families_discontinuous_and_no_match() {
        let raw = br#"{
            "seq1": {
                "PF00001": {
                    "modelAccession": "PF00001",
                    "source": "Pfam",
                    "representativeInfo": {"type": "domain", "rank": 0},
                    "locations": [
                        {
                            "start": 10,
                            "end": 109,
                            "fragments": [{"start": 10, "end": 109, "dc-status": "CONTINUOUS"}],
                            "representative": false
                        }
                    ]
                },
                "CD00001": {
                    "modelAccession": "CD00001",
                    "source": "CDD",
                    "representativeInfo": {"type": "domain", "rank": 1},
                    "locations": [
                        {
                            "start": 10,
                            "end": 109,
                            "fragments": [{"start": 10, "end": 109, "dc-status": "CONTINUOUS"}],
                            "representative": false
                        }
                    ]
                },
                "G3D_DC": {
                    "modelAccession": "G3D_DC",
                    "source": "CATH-Gene3D",
                    "representativeInfo": {"type": "domain", "rank": 5},
                    "locations": [
                        {
                            "start": 1,
                            "end": 150,
                            "fragments": [
                                {"start": 120, "end": 150, "dc-status": "C_TERMINAL_DISC"},
                                {"start": 1, "end": 9, "dc-status": "N_TERMINAL_DISC"}
                            ],
                            "representative": false
                        }
                    ]
                },
                "IPRN01": {
                    "modelAccession": "IPRN01",
                    "source": "InterPro-N",
                    "representativeInfo": {"type": "domain", "rank": 0},
                    "locations": [
                        {
                            "start": 1,
                            "end": 200,
                            "fragments": [{"start": 1, "end": 200, "dc-status": "CONTINUOUS"}],
                            "representative": false
                        }
                    ]
                },
                "FAM_A": {
                    "modelAccession": "FAM_A",
                    "source": "Pfam",
                    "representativeInfo": {"type": "family", "rank": 0},
                    "locations": [
                        {
                            "start": 5,
                            "end": 100,
                            "fragments": [{"start": 5, "end": 100, "dc-status": "CONTINUOUS"}],
                            "representative": false
                        }
                    ]
                },
                "FAM_B": {
                    "modelAccession": "FAM_B",
                    "source": "NCBIFAM",
                    "representativeInfo": {"type": "family", "rank": 4},
                    "locations": [
                        {
                            "start": 5,
                            "end": 100,
                            "fragments": [{"start": 5, "end": 100, "dc-status": "CONTINUOUS"}],
                            "representative": false
                        }
                    ]
                },
                "OTHER": {
                    "modelAccession": "OTHER",
                    "source": "COILS",
                    "representativeInfo": {"type": null, "rank": 0},
                    "locations": [
                        {
                            "start": 1,
                            "end": 50,
                            "fragments": [{"start": 1, "end": 50, "dc-status": "CONTINUOUS"}],
                            "representative": false
                        }
                    ]
                }
            },
            "empty_seq": {}
        }"#;
        let mut doc = parse_json(raw).unwrap();
        let stats = apply_repr_locations(&mut doc).unwrap();
        assert_eq!(stats.sequences, 2);
        assert_eq!(stats.skipped_interpro_n, 1);
        assert_eq!(stats.representative_locations, 3);

        let s1 = doc.get("seq1").unwrap();
        let rep = |acc: &str| {
            s1.get(acc).unwrap().get("locations").unwrap().as_array().unwrap()[0]
                .get("representative")
                .unwrap()
                .clone()
        };
        assert_eq!(rep("PF00001"), JsonValue::Bool(true));
        assert_eq!(rep("CD00001"), JsonValue::Bool(false));
        assert_eq!(rep("G3D_DC"), JsonValue::Bool(true));
        assert_eq!(rep("IPRN01"), JsonValue::Bool(false));
        assert_eq!(rep("FAM_A"), JsonValue::Bool(true));
        assert_eq!(rep("FAM_B"), JsonValue::Bool(false));
        assert_eq!(rep("OTHER"), JsonValue::Bool(false));

        let g3d_frags = s1
            .get("G3D_DC")
            .unwrap()
            .get("locations")
            .unwrap()
            .as_array()
            .unwrap()[0]
            .get("fragments")
            .unwrap()
            .as_array()
            .unwrap();
        assert_eq!(json_as_u32(g3d_frags[0].get("start").unwrap()).unwrap(), 1);
        assert_eq!(json_as_u32(g3d_frags[1].get("start").unwrap()).unwrap(), 120);

        assert_eq!(doc.get("empty_seq").unwrap().as_object().unwrap().len(), 0);
    }

    #[test]
    fn repr_locations_dir_writes_numbered_outputs() {
        let dir = temp_dir("dir_mode");
        let in_dir = dir.join("inputs");
        let out_dir = dir.join("outputs");
        fs::create_dir_all(in_dir.join("sub")).unwrap();
        let sample = br#"{"a":{"M1":{"source":"Pfam","representativeInfo":{"type":"domain","rank":0},"locations":[{"start":1,"end":10,"fragments":[{"start":1,"end":10}],"representative":false}]}}}"#;
        fs::write(in_dir.join("a.json"), sample).unwrap();
        fs::write(in_dir.join("sub/b.json"), br#"{"empty":{}}"#).unwrap();

        let stats = run_repr_locations_dir(&in_dir, &out_dir).unwrap();
        assert_eq!(stats.files, 2);
        assert_eq!(stats.sequences, 2);
        assert_eq!(stats.representative_locations, 1);
        assert!(out_dir.join("1.json").is_file());
        assert!(out_dir.join("2.json").is_file());

        let out1 = parse_json(&fs::read(out_dir.join("1.json")).unwrap()).unwrap();
        let rep = out1.get("a").unwrap().get("M1").unwrap().get("locations").unwrap().as_array().unwrap()[0]
            .get("representative")
            .unwrap();
        assert_eq!(*rep, JsonValue::Bool(true));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn default_f32_threshold_matches_groovy_prop_human_boundary() {
        // PROP_HUMAN (B4732C84566A025E076BFD87B5F746D0) Group 0:
        // 4hqnA01 (63-134, len 72, rank 5) vs PF18487 (28-77, len 50, rank 0)
        // overlap = 15 / 50 = 0.3 exact, which is < float32(0.3) (0.30000001192092895508).
        let locs = vec![
            loc("4hqnA01", 63, 134, 5),
            loc("PS50092", 77, 134, 2),
            loc("0040648", 77, 132, 6),
            loc("SM00209", 80, 134, 3),
            loc("PF00090", 81, 132, 0),
            loc("PF18487", 28, 77, 0),
        ];
        assert!(!conflicts(&locs[0], &locs[5], DEFAULT_OVERLAP_THRESHOLD));
        assert!(conflicts(&locs[0], &locs[5], 0.3_f64));
        let got = select_representative_locations(&locs, 20, DEFAULT_OVERLAP_THRESHOLD);
        let ids: Vec<&str> = got.iter().map(|l| l.id.as_str()).collect();
        assert_eq!(ids, vec!["PF18487", "4hqnA01"]);
    }
}
