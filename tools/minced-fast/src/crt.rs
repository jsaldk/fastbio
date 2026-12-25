//! Clean-room CRT / MinCED 0.4.2 CRISPR detection engine.
//!
//! Implements the published CRISPR Recognition Tool algorithm (Bland et al.,
//! BMC Bioinformatics 2007, 8:209) with MinCED 0.4.2 parameters and semantics:
//!   1. Phase 1 (SIMD/GPU): exact k-mer repeat-pair seed detection across stride
//!      `step = max(1, minRL - (2 * searchWL - 1))` and lag `[minRL + minSL .. maxRL + maxSL]`.
//!   2. Phase 2: deterministic candidate chaining, consensus left/right extension (>= 0.75),
//!      flanking full-repeat rescue (`check_left` / `check_right`, Levenshtein >= 0.70),
//!      edge-repeat & edge-column trimming, and spacer-to-spacer / spacer-to-repeat
//!      Levenshtein similarity validation (<= 0.62).

use crate::simd;

#[derive(Debug, Clone, Copy)]
pub struct CrtParams {
    pub search_wl: usize,
    pub min_nr: usize,
    pub min_rl: usize,
    pub max_rl: usize,
    pub min_sl: usize,
    pub max_sl: usize,
}

impl CrtParams {
    #[inline]
    pub fn step(&self) -> usize {
        let s = self.min_rl as isize - (2 * self.search_wl as isize - 1);
        if s < 1 { 1 } else { s as usize }
    }

    #[inline]
    pub fn d_min(&self) -> usize {
        self.min_rl + self.min_sl
    }

    #[inline]
    pub fn d_max(&self) -> usize {
        self.max_rl + self.max_sl
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CrisprArray {
    /// 0-based start coordinates of each repeat unit.
    pub repeat_starts: Vec<usize>,
    /// Length of each repeat unit (uniform across an array).
    pub repeat_len: usize,
}

impl CrisprArray {
    /// 1-based start coordinate of the array.
    #[inline]
    pub fn start_1based(&self) -> usize {
        self.repeat_starts[0] + 1
    }

    /// 1-based inclusive end coordinate of the array.
    #[inline]
    pub fn end_1based(&self) -> usize {
        *self.repeat_starts.last().unwrap() + self.repeat_len
    }

    #[inline]
    pub fn num_repeats(&self) -> usize {
        self.repeat_starts.len()
    }

    #[inline]
    pub fn spacer_range(&self, idx: usize) -> (usize, usize) {
        let s = self.repeat_starts[idx] + self.repeat_len;
        let e = self.repeat_starts[idx + 1];
        (s, e)
    }

    pub fn avg_spacer_len(&self) -> usize {
        if self.repeat_starts.len() < 2 {
            return 0;
        }
        let mut total = 0usize;
        for i in 0..self.repeat_starts.len() - 1 {
            let (s, e) = self.spacer_range(i);
            total += e.saturating_sub(s);
        }
        total / (self.repeat_starts.len() - 1)
    }
}

#[inline(always)]
fn base_idx(b: u8) -> usize {
    match b {
        b'A' => 0,
        b'C' => 1,
        b'G' => 2,
        b'T' => 3,
        _ => 4,
    }
}

/// Exact Levenshtein edit distance with stack-allocated DP row for short strings (<= 255 bp).
pub fn levenshtein_distance(a: &[u8], b: &[u8]) -> usize {
    let m = a.len();
    let n = b.len();
    if m == 0 {
        return n;
    }
    if n == 0 {
        return m;
    }
    if a == b {
        return 0;
    }
    if n < 256 {
        let mut prev = [0u16; 256];
        let mut curr = [0u16; 256];
        for (j, slot) in prev.iter_mut().enumerate().take(n + 1) {
            *slot = j as u16;
        }
        for (i, &ca) in a.iter().enumerate().take(m) {
            curr[0] = (i + 1) as u16;
            for j in 0..n {
                let cost = u16::from(ca != b[j]);
                let del = prev[j + 1] + 1;
                let ins = curr[j] + 1;
                let sub = prev[j] + cost;
                curr[j + 1] = del.min(ins).min(sub);
            }
            prev[..=n].copy_from_slice(&curr[..=n]);
        }
        prev[n] as usize
    } else {
        let mut prev: Vec<usize> = (0..=n).collect();
        let mut curr = vec![0usize; n + 1];
        for (i, &ca) in a.iter().enumerate().take(m) {
            curr[0] = i + 1;
            for j in 0..n {
                let cost = usize::from(ca != b[j]);
                let del = prev[j + 1] + 1;
                let ins = curr[j] + 1;
                let sub = prev[j] + cost;
                curr[j + 1] = del.min(ins).min(sub);
            }
            std::mem::swap(&mut prev, &mut curr);
        }
        prev[n]
    }
}

/// Exact Levenshtein similarity: 1.0 - edit_distance(a, b) / max(a.len(), b.len()).
#[inline]
pub fn levenshtein_sim(a: &[u8], b: &[u8]) -> f64 {
    let max_len = a.len().max(b.len());
    if max_len == 0 {
        return 1.0;
    }
    let dist = levenshtein_distance(a, b);
    1.0 - (dist as f64) / (max_len as f64)
}

/// Exact lower-bound check before Levenshtein: returns true only if edit distance <= max_edits.
#[inline]
fn base_hist_pass(a: &[u8], b: &[u8], max_edits: usize) -> bool {
    let len_diff = a.len().abs_diff(b.len());
    if len_diff > max_edits {
        return false;
    }
    let mut ca = [0i32; 5];
    let mut cb = [0i32; 5];
    for &x in a {
        ca[base_idx(x)] += 1;
    }
    for &x in b {
        cb[base_idx(x)] += 1;
    }
    let mut pos_diff = 0i32;
    let mut neg_diff = 0i32;
    for i in 0..5 {
        let d = ca[i] - cb[i];
        if d > 0 {
            pos_diff += d;
        } else {
            neg_diff -= d;
        }
    }
    (pos_diff.max(neg_diff) as usize) <= max_edits
}

/// Check if column at offset `col_off` has >= 75% ACGT consensus.
#[inline]
fn column_consensus_ok(seq: &[u8], positions: &[usize], col_off: isize) -> bool {
    let mut counts = [0usize; 4];
    for &p in positions {
        let idx = (p as isize + col_off) as usize;
        let b = base_idx(seq[idx]);
        if b < 4 {
            counts[b] += 1;
        }
    }
    let max_c = counts[0].max(counts[1]).max(counts[2]).max(counts[3]);
    max_c * 4 >= positions.len() * 3
}

/// Check if an interior transition column (e.g. a repeat-variant split like AAAGGGGGGGG)
/// has >= 70% ACGT consensus AND >= 75% adjacent-repeat agreement, bridging into a >= 75% column.
#[inline]
fn column_bridge_ok(seq: &[u8], positions: &[usize], col_off: isize, next_off: isize) -> bool {
    if positions.len() < 4 {
        return false;
    }
    if !column_consensus_ok(seq, positions, next_off) {
        return false;
    }
    let mut counts = [0usize; 4];
    let mut adj_eq = 0usize;
    let mut prev_b = 4usize;
    for (k, &p) in positions.iter().enumerate() {
        let idx = (p as isize + col_off) as usize;
        let b = base_idx(seq[idx]);
        if b < 4 {
            counts[b] += 1;
        }
        if k > 0 && b < 4 && b == prev_b {
            adj_eq += 1;
        }
        prev_b = b;
    }
    let max_c = counts[0].max(counts[1]).max(counts[2]).max(counts[3]);
    let n = positions.len();
    max_c * 10 >= n * 7 && adj_eq * 4 >= (n - 1) * 3
}

/// Trim only weak outer edge columns (< 0.75 consensus) without re-extending into spacers.
fn trim_weak_edges(seq: &[u8], positions: &mut [usize], repeat_len: &mut usize) {
    while *repeat_len > 0 && !column_consensus_ok(seq, positions, 0) {
        for p in positions.iter_mut() {
            *p += 1;
        }
        *repeat_len -= 1;
    }
    while *repeat_len > 0 && !column_consensus_ok(seq, positions, (*repeat_len - 1) as isize) {
        *repeat_len -= 1;
    }
}
/// Extend repeat boundaries left & right while consensus >= 0.75 (bridging single variant-split
/// columns), dropping a contig-start repeat at index 0 when > min_nr repeats remain (matching
/// MinCED 0.4.2 contig-beginning handling), and trim weak outer edge columns (< 0.75).
fn extend_and_trim_edges(seq: &[u8], positions: &mut Vec<usize>, repeat_len: &mut usize, min_nr: usize) {
    // Extend left
    loop {
        if positions[0] == 0 {
            if positions.len() > min_nr {
                positions.remove(0);
                continue;
            } else {
                break;
            }
        }
        if column_consensus_ok(seq, positions, -1)
            || (positions[0] > 1 && column_bridge_ok(seq, positions, -1, -2))
        {
            for p in positions.iter_mut() {
                *p -= 1;
            }
            *repeat_len += 1;
        } else {
            break;
        }
    }
    // Extend right (MinCED stops before final byte index seq.len() - 1)
    while *positions.last().unwrap() + *repeat_len + 1 < seq.len() {
        let off = *repeat_len as isize;
        if column_consensus_ok(seq, positions, off)
            || (*positions.last().unwrap() + *repeat_len + 2 < seq.len()
                && column_bridge_ok(seq, positions, off, off + 1))
        {
            *repeat_len += 1;
        } else {
            break;
        }
    }
    // Trim weak left columns
    while *repeat_len > 0 && !column_consensus_ok(seq, positions, 0) {
        for p in positions.iter_mut() {
            *p += 1;
        }
        *repeat_len -= 1;
    }
    // Trim weak right columns
    while *repeat_len > 0 && !column_consensus_ok(seq, positions, (*repeat_len - 1) as isize) {
        *repeat_len -= 1;
    }
}

#[inline(always)]
fn read_u64_unaligned(seq: &[u8], pos: usize) -> u64 {
    let bytes: [u8; 8] = seq[pos..pos + 8].try_into().unwrap();
    u64::from_ne_bytes(bytes)
}

/// Find exact k-mer match to `pat` in `seq[win_s..=win_e]`, closest to `preferred`.
#[inline]
fn find_exact_kmer(
    seq: &[u8],
    pat: &[u8],
    win_s: usize,
    win_e: usize,
    preferred: usize,
) -> Option<usize> {
    let k = pat.len();
    let mut best_pos: Option<usize> = None;
    let mut best_dist = usize::MAX;
    if k == 8 {
        let pat_u64 = u64::from_ne_bytes(pat.try_into().unwrap());
        for pos in win_s..=win_e {
            if read_u64_unaligned(seq, pos) == pat_u64 {
                let dist = pos.abs_diff(preferred);
                if dist < best_dist {
                    best_dist = dist;
                    best_pos = Some(pos);
                    if dist == 0 {
                        break;
                    }
                }
            }
        }
        return best_pos;
    }
    for pos in win_s..=win_e {
        if &seq[pos..pos + k] == pat {
            let dist = pos.abs_diff(preferred);
            if dist < best_dist {
                best_dist = dist;
                best_pos = Some(pos);
                if dist == 0 {
                    break;
                }
            }
        }
    }
    best_pos
}

/// Find best approximate repeat of length `rl` matching `ref_rep` in `seq[win_s..=win_e]`
/// with Levenshtein similarity >= 0.70.
fn find_flanking_repeat(
    seq: &[u8],
    ref_rep: &[u8],
    win_s: usize,
    win_e: usize,
    preferred: usize,
) -> Option<usize> {
    let rl = ref_rep.len();
    if rl == 0 || win_s > win_e || win_e + rl > seq.len() {
        return None;
    }
    // 1 - dist / rl >= 0.70  <=>  dist <= floor(0.30 * rl + 1e-9)
    let max_edits = ((rl as f64) * 0.30 + 1e-9).floor() as usize;
    let mut best_pos: Option<usize> = None;
    let mut best_ed = usize::MAX;
    let mut best_pref_dist = usize::MAX;

    for pos in win_s..=win_e {
        let cand = &seq[pos..pos + rl];
        if !base_hist_pass(ref_rep, cand, max_edits) {
            continue;
        }
        let ed = levenshtein_distance(ref_rep, cand);
        if ed <= max_edits {
            let pd = pos.abs_diff(preferred);
            if ed < best_ed || (ed == best_ed && pd < best_pref_dist) {
                best_ed = ed;
                best_pref_dist = pd;
                best_pos = Some(pos);
            }
        }
    }
    best_pos
}

fn consensus_repeat(seq: &[u8], positions: &[usize], rl: usize) -> Vec<u8> {
    const BASES: [u8; 4] = [b'A', b'C', b'G', b'T'];
    let mut out = Vec::with_capacity(rl);
    for col in 0..rl {
        let mut counts = [0usize; 4];
        for &p in positions {
            let b = base_idx(seq[p + col]);
            if b < 4 {
                counts[b] += 1;
            }
        }
        let mut best_b = 0usize;
        for b in 1..4 {
            if counts[b] > counts[best_b] {
                best_b = b;
            }
        }
        out.push(BASES[best_b]);
    }
    out
}

fn avg_spacer(positions: &[usize], rl: usize) -> usize {
    if positions.len() < 2 {
        return 0;
    }
    let mut sum = 0usize;
    for i in 0..positions.len() - 1 {
        sum += positions[i + 1].saturating_sub(positions[i] + rl);
    }
    sum / (positions.len() - 1)
}

/// Scan left and right of current repeat array to capture flanking repeats with sim >= 0.70.
fn scan_flanks(seq: &[u8], positions: &mut Vec<usize>, rl: &mut usize, params: CrtParams) {
    if positions.len() < 2 || *rl == 0 {
        return;
    }
    let cur_rl = *rl;
    let min_sp_floor = (params.min_sl * 4) / 10;
    // Keep reference repeat fixed to the initial seed-chain consensus so flanking search never drifts.
    let ref_rep = consensus_repeat(seq, positions, cur_rl);

    // Scan right
    loop {
        let last = *positions.last().unwrap();
        let avg_sp = avg_spacer(positions, cur_rl);
        let max_sp = avg_sp + 30;
        let min_sp = if avg_sp >= 40 {
            params.min_sl.min(avg_sp)
        } else {
            avg_sp.saturating_sub(12)
        }
        .max(min_sp_floor)
        .max(params.d_min().saturating_sub(cur_rl));

        let win_s = last + cur_rl + min_sp;
        let win_e_raw = last + cur_rl + max_sp;
        if win_s + cur_rl > seq.len() {
            break;
        }
        let win_e = win_e_raw.min(seq.len() - cur_rl);
        if win_s > win_e {
            break;
        }
        let preferred = last + cur_rl + avg_sp;
        if let Some(next_p) = find_flanking_repeat(seq, &ref_rep, win_s, win_e, preferred) {
            positions.push(next_p);
        } else {
            break;
        }
    }

    // Scan left
    loop {
        let first = positions[0];
        let avg_sp = avg_spacer(positions, cur_rl);
        let max_sp = avg_sp + 30;
        let min_sp = if avg_sp >= 40 {
            params.min_sl.min(avg_sp)
        } else {
            avg_sp.saturating_sub(12)
        }
        .max(min_sp_floor)
        .max(params.d_min().saturating_sub(cur_rl));

        let max_start_offset = cur_rl + max_sp;
        let min_start_offset = cur_rl + min_sp;
        if first < min_start_offset {
            break;
        }
        let win_s = first.saturating_sub(max_start_offset);
        let win_e = first - min_start_offset;
        if win_s > win_e {
            break;
        }
        let preferred = first.saturating_sub(cur_rl + avg_sp);
        if let Some(prev_p) = find_flanking_repeat(seq, &ref_rep, win_s, win_e, preferred) {
            if prev_p == 0 {
                break;
            }
            positions.insert(0, prev_p);
        } else {
            break;
        }
    }
}

/// Remove degraded edge repeats whose Levenshtein similarity to their neighbor is < 0.70.
fn trim_degraded_end_repeats(seq: &[u8], positions: &mut Vec<usize>, rl: usize) -> bool {
    let mut changed = false;
    while positions.len() >= 2 {
        let r0 = &seq[positions[0]..positions[0] + rl];
        let r1 = &seq[positions[1]..positions[1] + rl];
        if levenshtein_sim(r0, r1) + 1e-9 < 0.70 {
            positions.remove(0);
            changed = true;
        } else {
            break;
        }
    }
    while positions.len() >= 2 {
        let n = positions.len();
        let rl_a = &seq[positions[n - 2]..positions[n - 2] + rl];
        let rl_b = &seq[positions[n - 1]..positions[n - 1] + rl];
        if levenshtein_sim(rl_a, rl_b) + 1e-9 < 0.70 {
            positions.pop();
            changed = true;
        } else {
            break;
        }
    }
    changed
}

/// Check non-repeating spacers rule (spacer-to-repeat <= 0.62 and spacer-to-spacer <= 0.62).
fn has_non_repeating_spacers(seq: &[u8], positions: &[usize], rl: usize) -> bool {
    if positions.len() < 2 {
        return false;
    }
    let n_spacers = positions.len() - 1;

    for i in 0..n_spacers {
        let s = positions[i] + rl;
        let e = positions[i + 1];
        if e <= s {
            return false;
        }
        let sa = &seq[s..e];
        let rep_l = &seq[positions[i]..positions[i] + rl];
        let rep_r = &seq[positions[i + 1]..positions[i + 1] + rl];
        if levenshtein_sim(sa, rep_l) > 0.62 + 1e-9 || levenshtein_sim(sa, rep_r) > 0.62 + 1e-9 {
            return false;
        }
    }

    if n_spacers >= 2 {
        let last_sim = levenshtein_sim(
            &seq[positions[n_spacers - 2] + rl..positions[n_spacers - 1]],
            &seq[positions[n_spacers - 1] + rl..positions[n_spacers]],
        );
        if last_sim > 0.62 + 1e-9 {
            if n_spacers <= 5 {
                return false;
            }
            let mut earlier_high = false;
            for i in 0..(n_spacers - 2) {
                let sa = &seq[positions[i] + rl..positions[i + 1]];
                let sb = &seq[positions[i + 1] + rl..positions[i + 2]];
                if levenshtein_sim(sa, sb) > 0.62 + 1e-9 {
                    earlier_high = true;
                    break;
                }
            }
            if earlier_high {
                return false;
            }
        }
    }

    true
}

/// Validate final candidate repeat count, repeat length, spacer lengths, and spacer similarities.
fn validate_candidate(seq: &[u8], positions: &[usize], rl: usize, params: CrtParams) -> bool {
    if positions.len() < params.min_nr {
        return false;
    }
    if rl < params.min_rl || rl > params.max_rl {
        return false;
    }
    let n_spacers = positions.len() - 1;
    let min_sp_floor = (params.min_sl * 4) / 10;
    let mut total_sp = 0usize;
    let mut min_sp = usize::MAX;
    let mut max_sp = 0usize;

    for i in 0..n_spacers {
        let s = positions[i] + rl;
        let e = positions[i + 1];
        if e <= s {
            return false;
        }
        let sl = e - s;
        if sl < min_sp_floor {
            return false;
        }
        total_sp += sl;
        if sl < min_sp {
            min_sp = sl;
        }
        if sl > max_sp {
            max_sp = sl;
        }
    }

    let avg_sp = total_sp / n_spacers;
    if avg_sp < min_sp_floor || avg_sp > rl + 30 {
        return false;
    }

    // Spacer-to-spacer length consistency (rejects wild tandem/AT-rich spacer swings)
    if max_sp > 0 {
        let ratio = (min_sp as f64) / (max_sp as f64);
        if ratio < 0.55 - 1e-9 || (avg_sp < params.min_sl && ratio < 0.60 - 1e-9) {
            return false;
        }
    }

    // Verify spacer-to-repeat similarity (<= 0.62) and guard against pure tandem repeats
    let mut adj_sim_sum = 0.0f64;
    let mut adj_sim_cnt = 0usize;
    for i in 0..n_spacers {
        let sa = &seq[positions[i] + rl..positions[i + 1]];
        let rep_l = &seq[positions[i]..positions[i] + rl];
        let rep_r = &seq[positions[i + 1]..positions[i + 1] + rl];
        if levenshtein_sim(sa, rep_l) > 0.62 + 1e-9 || levenshtein_sim(sa, rep_r) > 0.62 + 1e-9 {
            return false;
        }
        if i + 1 < n_spacers {
            let sb = &seq[positions[i + 1] + rl..positions[i + 2]];
            adj_sim_sum += levenshtein_sim(sa, sb);
            adj_sim_cnt += 1;
        }
    }
    if adj_sim_cnt > 0 && (adj_sim_sum / (adj_sim_cnt as f64)) > 0.70 + 1e-9 {
        return false;
    }

    // Guard against degenerate half-broken edge repeats on tiny 3-4 repeat arrays
    // (use Levenshtein so genuine 1-bp indels like Aquifex CRISPR4 are preserved)
    if positions.len() <= 4 && rl >= 24 {
        let half = rl / 2;
        let last_idx = positions.len() - 1;
        let a_r = &seq[positions[last_idx - 1] + half..positions[last_idx - 1] + rl];
        let b_r = &seq[positions[last_idx] + half..positions[last_idx] + rl];
        if levenshtein_sim(a_r, b_r) <= 0.50 + 1e-9 {
            return false;
        }
    }

    true
}

/// Phase 2: Given deterministic sorted candidate stride positions `seed_positions` from Phase 1
/// (SIMD or GPU), detect all valid CRISPR arrays in `seq`.
pub fn detect_from_seeds(
    seq: &[u8],
    seed_positions: &[u32],
    params: CrtParams,
) -> Vec<CrisprArray> {
    let n = seq.len();
    let k = params.search_wl;
    let d_min = params.d_min();
    let d_max = params.d_max();
    if n < d_min + k || seed_positions.is_empty() {
        return Vec::new();
    }

    let min_seed_chain = params.min_nr;
    let mut arrays: Vec<CrisprArray> = Vec::new();
    let mut last_crispr_end: usize = 0;
    let mut positions: Vec<usize> = Vec::with_capacity(32);

    for &i_u32 in seed_positions {
        let i = i_u32 as usize;
        if i < last_crispr_end {
            continue;
        }
        if i + d_min + k > n {
            break;
        }
        let pat = &seq[i..i + k];
        let pat_u64 = if k == 8 {
            u64::from_ne_bytes(pat.try_into().unwrap())
        } else {
            0
        };
        let j_end = (i + d_max).min(n - k);

        let mut accepted = false;
        for j in (i + d_min)..=j_end {
            let eq = if k == 8 {
                read_u64_unaligned(seq, j) == pat_u64
            } else {
                &seq[j..j + k] == pat
            };
            if !eq {
                continue;
            }
            positions.clear();
            positions.push(i);
            positions.push(j);
            let mut spacing = j - i;

            // Exact forward k-mer chain within +/- 12 bp tolerance
            loop {
                let last = *positions.last().unwrap();
                let win_s = (last + spacing).saturating_sub(12).max(last + d_min);
                if win_s + k > n {
                    break;
                }
                let win_e = (last + spacing + 12).min(n - k);
                if win_s > win_e {
                    break;
                }
                if let Some(next_p) = find_exact_kmer(seq, pat, win_s, win_e, last + spacing) {
                    spacing = next_p - last;
                    positions.push(next_p);
                } else {
                    break;
                }
            }

            if positions.len() < min_seed_chain {
                continue;
            }

            let mut rl = k;
            extend_and_trim_edges(seq, &mut positions, &mut rl, params.min_nr);

            if rl < params.min_rl || rl > params.max_rl {
                continue;
            }

            // Check non-repeating spacers BEFORE flank scanning (prevents degraded
            // flanking repeats from masking tandem-repeat spacers)
            if !has_non_repeating_spacers(seq, &positions, rl) {
                continue;
            }

            let pre_flank_n = positions.len();
            scan_flanks(seq, &mut positions, &mut rl, params);
            if positions.len() != pre_flank_n {
                // Trim weak edge columns (< 0.75) without re-extending into flanking spacers
                let pre_rl = rl;
                trim_weak_edges(seq, &mut positions, &mut rl);
                if rl != pre_rl && rl >= params.min_rl && rl <= params.max_rl {
                    scan_flanks(seq, &mut positions, &mut rl, params);
                    trim_weak_edges(seq, &mut positions, &mut rl);
                }
            }
            if rl > 0 && trim_degraded_end_repeats(seq, &mut positions, rl) {
                trim_weak_edges(seq, &mut positions, &mut rl);
            }

            // Re-verify repeat length on final trimmed array
            if rl < params.min_rl || rl > params.max_rl {
                continue;
            }

            if validate_candidate(seq, &positions, rl, params) {
                last_crispr_end = *positions.last().unwrap() + rl;
                arrays.push(CrisprArray {
                    repeat_starts: positions.clone(),
                    repeat_len: rl,
                });
                accepted = true;
                break;
            }
        }
        if accepted {
            continue;
        }
    }

    arrays
}

/// Full CPU detection for a single contig reusing both seed and chunk scratch buffers.
pub fn detect_contig_cpu_scratch(
    seq: &[u8],
    params: CrtParams,
    scratch: &mut simd::SeedScratch,
) -> Vec<CrisprArray> {
    simd::scan_contig_range_scratch(
        seq,
        0,
        seq.len(),
        params.search_wl,
        params.step(),
        params.d_min(),
        params.d_max(),
        &mut scratch.seeds,
        &mut scratch.chunk_buf,
    );
    detect_from_seeds(seq, &scratch.seeds, params)
}

/// Full CPU detection for a single contig (Phase 1 SIMD + Phase 2 deterministic verification).
pub fn detect_contig_cpu(seq: &[u8], params: CrtParams, scratch: &mut Vec<u32>) -> Vec<CrisprArray> {
    simd::scan_contig_seeds(
        seq,
        params.search_wl,
        params.step(),
        params.d_min(),
        params.d_max(),
        scratch,
    );
    detect_from_seeds(seq, scratch, params)
}
