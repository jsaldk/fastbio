//! Clean-room local self-alignment, banded Smith-Waterman, Needleman-Wunsch,
//! semi-global flanking search, and iterative profile MSA for CRISPR repeats.

use crate::fasta::decode_base;
use crate::simd::find_lag_seeds;

#[derive(Clone, Debug)]
pub struct LocalHit {
    pub a_lo: usize,
    pub a_hi: usize,
    pub b_lo: usize,
    pub b_hi: usize,
    pub matches: usize,
    pub aln_len: usize,
}

/// Reverse complement of packed DNA slice (0=A,1=C,2=G,3=T,>=0x80=other).
pub fn revcomp_packed(seq: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(seq.len());
    for &b in seq.iter().rev() {
        out.push(match b {
            0 => 3,
            1 => 2,
            2 => 1,
            3 => 0,
            x => x,
        });
    }
    out
}

/// Reverse complement of ASCII DNA string (A/C/G/T/-).
pub fn revcomp_ascii(s: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(s.len());
    for &c in s.iter().rev() {
        out.push(match c {
            b'A' | b'a' => b'T',
            b'C' | b'c' => b'G',
            b'G' | b'g' => b'C',
            b'T' | b't' => b'A',
            b'-' => b'-',
            x => x,
        });
    }
    out
}

/// Reusable per-worker scratch buffers for seed scanning and DP alignments.
/// Eliminates per-region and per-hit heap allocations in Stage 2.
#[derive(Default)]
pub struct AlignScratch {
    pub seed_buf: Vec<u32>,
    pub used_end: Vec<usize>,
    pub sw_dp: Vec<i32>,
    pub sw_tb: Vec<u8>,
    pub nw_dp: Vec<i32>,
    pub nw_tb: Vec<u8>,
    pub sg_dp: Vec<i32>,
    pub sg_tb: Vec<u8>,
}

impl AlignScratch {
    pub fn new() -> Self {
        Self::default()
    }
}

/// Global Needleman-Wunsch alignment of two short sequences (ASCII or packed).
/// Returns (aligned_a, aligned_b, matches, aln_len).
/// Gap byte is `gap_char` (e.g. `b'-'`).
pub fn global_align_ascii(a: &[u8], b: &[u8]) -> (Vec<u8>, Vec<u8>, usize, usize) {
    let mut scratch = AlignScratch::default();
    global_align_ascii_with_scratch(a, b, &mut scratch)
}

pub fn global_align_ascii_with_scratch(
    a: &[u8],
    b: &[u8],
    scratch: &mut AlignScratch,
) -> (Vec<u8>, Vec<u8>, usize, usize) {
    let m = a.len();
    let n = b.len();
    const MATCH: i32 = 2;
    const MISMATCH: i32 = -2;
    const GAP: i32 = -3;

    let cols = n + 1;
    let cells = (m + 1) * cols;
    if scratch.nw_dp.len() < cells {
        scratch.nw_dp.resize(cells, 0);
        scratch.nw_tb.resize(cells, 0);
    }
    let dp = &mut scratch.nw_dp[..cells];
    let tb = &mut scratch.nw_tb[..cells];
    dp[0] = 0;
    tb[0] = 0;

    for i in 1..=m {
        dp[i * cols] = (i as i32) * GAP;
        tb[i * cols] = 1;
    }
    for j in 1..=n {
        dp[j] = (j as i32) * GAP;
        tb[j] = 2;
    }

    for i in 1..=m {
        let ai = a[i - 1];
        let row = i * cols;
        let prev = (i - 1) * cols;
        for j in 1..=n {
            let sub = if ai == b[j - 1] && ai != b'-' && ai != b'N' {
                MATCH
            } else {
                MISMATCH
            };
            let s_diag = dp[prev + j - 1] + sub;
            let s_up = dp[prev + j] + GAP;
            let s_left = dp[row + j - 1] + GAP;
            if s_diag >= s_up && s_diag >= s_left {
                dp[row + j] = s_diag;
                tb[row + j] = 0;
            } else if s_up >= s_left {
                dp[row + j] = s_up;
                tb[row + j] = 1;
            } else {
                dp[row + j] = s_left;
                tb[row + j] = 2;
            }
        }
    }

    let mut aln_a = Vec::with_capacity(m + n);
    let mut aln_b = Vec::with_capacity(m + n);
    let mut i = m;
    let mut j = n;
    while i > 0 || j > 0 {
        let dir = tb[i * cols + j];
        if i > 0 && j > 0 && dir == 0 {
            aln_a.push(a[i - 1]);
            aln_b.push(b[j - 1]);
            i -= 1;
            j -= 1;
        } else if i > 0 && (j == 0 || dir == 1) {
            aln_a.push(a[i - 1]);
            aln_b.push(b'-');
            i -= 1;
        } else {
            aln_a.push(b'-');
            aln_b.push(b[j - 1]);
            j -= 1;
        }
    }
    aln_a.reverse();
    aln_b.reverse();

    let mut matches = 0usize;
    for k in 0..aln_a.len() {
        if aln_a[k] == aln_b[k] && aln_a[k] != b'-' {
            matches += 1;
        }
    }
    let aln_len = aln_a.len();
    (aln_a, aln_b, matches, aln_len)
}

/// Pairwise identity of two packed sequences via global NW alignment.
pub fn pairwise_identity_packed(a: &[u8], b: &[u8]) -> f64 {
    let mut scratch = AlignScratch::default();
    pairwise_identity_packed_with_scratch(a, b, &mut scratch)
}

pub fn pairwise_identity_packed_with_scratch(
    a: &[u8],
    b: &[u8],
    scratch: &mut AlignScratch,
) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let aa: Vec<u8> = a.iter().map(|&x| decode_base(x)).collect();
    let bb: Vec<u8> = b.iter().map(|&x| decode_base(x)).collect();
    let (_, _, matches, aln_len) = global_align_ascii_with_scratch(&aa, &bb, scratch);
    if aln_len == 0 {
        0.0
    } else {
        matches as f64 / aln_len as f64
    }
}

/// Semi-global alignment: align full `query` (consensus) anywhere inside `target` window
/// with free leading/trailing gaps in `target`.
/// Returns `(target_start, target_end, matches, aln_len)`.
pub fn semi_global_find_packed(query: &[u8], target: &[u8]) -> Option<(usize, usize, usize, usize)> {
    let mut scratch = AlignScratch::default();
    semi_global_find_packed_with_scratch(query, target, &mut scratch)
}

pub fn semi_global_find_packed_with_scratch(
    query: &[u8],
    target: &[u8],
    scratch: &mut AlignScratch,
) -> Option<(usize, usize, usize, usize)> {
    let m = query.len();
    let n = target.len();
    if m == 0 || n == 0 {
        return None;
    }
    const MATCH: i32 = 2;
    const MISMATCH: i32 = -2;
    const GAP: i32 = -3;

    let cols = n + 1;
    let cells = (m + 1) * cols;
    if scratch.sg_dp.len() < cells {
        scratch.sg_dp.resize(cells, 0);
        scratch.sg_tb.resize(cells, 0);
    }
    let dp = &mut scratch.sg_dp[..cells];
    let tb = &mut scratch.sg_tb[..cells];
    dp[..cols].fill(0);
    tb[..cols].fill(0);

    // Free start gap in target (row 0 = 0), penalized gap in query (col 0 = i * GAP)
    for i in 1..=m {
        dp[i * cols] = (i as i32) * GAP;
        tb[i * cols] = 1;
    }

    for i in 1..=m {
        let qi = query[i - 1];
        let row = i * cols;
        let prev = (i - 1) * cols;
        for j in 1..=n {
            let tj = target[j - 1];
            let sub = if qi < 4 && qi == tj { MATCH } else { MISMATCH };
            let s_diag = dp[prev + j - 1] + sub;
            let s_up = dp[prev + j] + GAP;
            let s_left = dp[row + j - 1] + GAP;
            if s_diag >= s_up && s_diag >= s_left {
                dp[row + j] = s_diag;
                tb[row + j] = 0;
            } else if s_up >= s_left {
                dp[row + j] = s_up;
                tb[row + j] = 1;
            } else {
                dp[row + j] = s_left;
                tb[row + j] = 2;
            }
        }
    }

    // Best end position in row m
    let last_row = m * cols;
    let mut best_j = 0usize;
    let mut best_score = i32::MIN;
    for j in 1..=n {
        if dp[last_row + j] > best_score {
            best_score = dp[last_row + j];
            best_j = j;
        }
    }
    if best_j == 0 || best_score <= 0 {
        return None;
    }

    let mut i = m;
    let mut j = best_j;
    let mut matches = 0usize;
    let mut aln_len = 0usize;
    while i > 0 {
        let dir = tb[i * cols + j];
        if j > 0 && dir == 0 {
            if query[i - 1] < 4 && query[i - 1] == target[j - 1] {
                matches += 1;
            }
            aln_len += 1;
            i -= 1;
            j -= 1;
        } else if dir == 1 || j == 0 {
            aln_len += 1;
            i -= 1;
        } else {
            aln_len += 1;
            j -= 1;
        }
    }

    // Trim any leading/trailing gaps in target alignment isn't needed since we stopped at i==0
    if best_j <= j {
        return None;
    }
    Some((j, best_j, matches, aln_len))
}

/// Banded local self-alignment inside a candidate region `region` (length M)
/// across lags `d in [d_min, d_max]`.
/// Uses exact seed_k diagonal hits -> ungapped + banded Smith-Waterman extension.
#[allow(clippy::too_many_arguments)]
pub fn find_local_self_hits(
    region: &[u8],
    d_min: usize,
    d_max: usize,
    seed_k: usize,
    min_hit_len: usize,
    max_repeat: usize,
    min_id: f64,
) -> Vec<LocalHit> {
    let mut scratch = AlignScratch::default();
    find_local_self_hits_with_scratch(
        region,
        d_min,
        d_max,
        seed_k,
        min_hit_len,
        max_repeat,
        min_id,
        &mut scratch,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn find_local_self_hits_with_scratch(
    region: &[u8],
    d_min: usize,
    d_max: usize,
    seed_k: usize,
    min_hit_len: usize,
    max_repeat: usize,
    min_id: f64,
    scratch: &mut AlignScratch,
) -> Vec<LocalHit> {
    let m = region.len();
    if m <= d_min + min_hit_len {
        return Vec::new();
    }
    let eff_d_max = d_max.min(m.saturating_sub(min_hit_len));
    if eff_d_max < d_min {
        return Vec::new();
    }

    // Scoring tuned for high-identity CRISPR repeats without bleeding into AT-rich spacers
    const MATCH: i32 = 1;
    const MISMATCH: i32 = -4;
    const GAP: i32 = -5;
    const BAND: usize = 3; // diagonal shift ±3 handles up to 3-bp indels cleanly

    let mut hits: Vec<LocalHit> = Vec::new();
    let used_len = eff_d_max + 2;
    if scratch.used_end.len() < used_len {
        scratch.used_end.resize(used_len, 0);
    }
    scratch.used_end[..used_len].fill(0);
    let sw_gate_matches = (min_hit_len * 2 / 3).max(seed_k);
    let seed_cap = m.min(65536);
    if scratch.seed_buf.len() < seed_cap {
        scratch.seed_buf.resize(seed_cap, 0);
    }

    for d in d_min..=eff_d_max {
        let limit = m - d;
        if scratch.seed_buf.len() < limit && limit <= 65536 {
            scratch.seed_buf.resize(limit, 0);
        }
        let n_seeds = find_lag_seeds(region, limit, d as u32, seed_k as u32, &mut scratch.seed_buf);
        for si in 0..n_seeds {
            let seed_start = scratch.seed_buf[si] as usize;
            if seed_start < scratch.used_end[d] {
                continue;
            }
            let p_end = seed_start + seed_k;

            // Step 1: fast ungapped X-drop extension left & right
            let mut u_lo = seed_start;
            let mut best_lo = u_lo;
            let mut score = 0i32;
            let mut best_s = 0i32;
            let mut pos = u_lo;
            while pos > 0 && u_lo - pos < max_repeat + 8 {
                pos -= 1;
                let x = region[pos];
                if x < 4 && x == region[pos + d] {
                    score += MATCH;
                    if score >= best_s {
                        best_s = score;
                        best_lo = pos;
                    }
                } else {
                    score += MISMATCH;
                    if best_s - score > 9 {
                        break;
                    }
                }
            }
            u_lo = best_lo;

            let mut u_hi = p_end;
            let mut best_hi = u_hi;
            score = 0;
            best_s = 0;
            pos = u_hi;
            while pos < limit && pos - u_lo < max_repeat + 16 {
                let x = region[pos];
                if x < 4 && x == region[pos + d] {
                    score += MATCH;
                    if score >= best_s {
                        best_s = score;
                        best_hi = pos + 1;
                    }
                } else {
                    score += MISMATCH;
                    if best_s - score > 9 {
                        break;
                    }
                }
                pos += 1;
            }
            u_hi = best_hi;

            let u_len = u_hi - u_lo;
            let mut u_matches = 0usize;
            for q in u_lo..u_hi {
                if region[q] < 4 && region[q] == region[q + d] {
                    u_matches += 1;
                }
            }

            let mut chosen: Option<LocalHit> = None;
            if u_len >= min_hit_len
                && u_lo + u_len <= u_lo + d
                && (u_matches as f64 / u_len as f64) >= min_id
            {
                chosen = Some(LocalHit {
                    a_lo: u_lo,
                    a_hi: u_hi,
                    b_lo: u_lo + d,
                    b_hi: u_hi + d,
                    matches: u_matches,
                    aln_len: u_len,
                });
            }

            let try_gapped = u_matches >= sw_gate_matches
                && (chosen.is_none()
                    || (u_len < max_repeat
                        && ((u_lo > 0 && region[u_lo - 1] != region[u_lo - 1 + d])
                            || (u_hi < limit && region[u_hi] != region[u_hi + d]))));

            if try_gapped {
                let a_win_lo = u_lo.saturating_sub(10);
                let a_win_hi = (u_hi + 10).min(limit).min(a_win_lo + max_repeat + 20);
                let b_win_lo = (a_win_lo + d).saturating_sub(BAND);
                let b_win_hi = (a_win_hi + d + BAND).min(m);
                if a_win_hi > a_win_lo + 4 && b_win_hi > b_win_lo + 4 {
                    if let Some(gh) = local_sw_window(
                        region,
                        a_win_lo,
                        a_win_hi,
                        b_win_lo,
                        b_win_hi,
                        MATCH,
                        MISMATCH,
                        GAP,
                        &mut scratch.sw_dp,
                        &mut scratch.sw_tb,
                    ) {
                        let alen_a = gh.a_hi - gh.a_lo;
                        let alen_b = gh.b_hi - gh.b_lo;
                        let gid = gh.matches as f64 / gh.aln_len.max(1) as f64;
                        if alen_a >= min_hit_len
                            && alen_b >= min_hit_len
                            && gh.a_hi <= gh.b_lo
                            && gid >= min_id
                        {
                            let replace = match &chosen {
                                None => true,
                                Some(prev) => {
                                    gh.matches > prev.matches
                                        || (gh.matches == prev.matches
                                            && gh.aln_len < prev.aln_len)
                                }
                            };
                            if replace {
                                chosen = Some(gh);
                            }
                        }
                    }
                }
            }

            if let Some(h) = chosen {
                if h.a_hi > scratch.used_end[d] {
                    scratch.used_end[d] = h.a_hi;
                }
                hits.push(h);
            } else {
                scratch.used_end[d] = scratch.used_end[d].max(u_hi.max(p_end));
            }
        }
    }

    // Deduplicate near-identical hits deterministically
    hits.sort_by(|x, y| {
        x.a_lo
            .cmp(&y.a_lo)
            .then(x.b_lo.cmp(&y.b_lo))
            .then(y.matches.cmp(&x.matches))
    });
    let mut dedup: Vec<LocalHit> = Vec::with_capacity(hits.len());
    for h in hits {
        let mut redundant = false;
        for prev in dedup.iter().rev().take(16) {
            if h.a_lo.abs_diff(prev.a_lo) <= 3
                && h.a_hi.abs_diff(prev.a_hi) <= 3
                && h.b_lo.abs_diff(prev.b_lo) <= 3
                && h.b_hi.abs_diff(prev.b_hi) <= 3
            {
                redundant = true;
                break;
            }
            if h.a_lo > prev.a_lo + 4 {
                break;
            }
        }
        if !redundant {
            dedup.push(h);
        }
    }
    dedup
}

#[allow(clippy::too_many_arguments)]
fn local_sw_window(
    seq: &[u8],
    a_lo: usize,
    a_hi: usize,
    b_lo: usize,
    b_hi: usize,
    match_sc: i32,
    mismatch_sc: i32,
    gap_sc: i32,
    dp_buf: &mut Vec<i32>,
    tb_buf: &mut Vec<u8>,
) -> Option<LocalHit> {
    let m = a_hi - a_lo;
    let n = b_hi - b_lo;
    if m == 0 || n == 0 || m > 160 || n > 170 {
        return None;
    }
    let cols = n + 1;
    let cells = (m + 1) * cols;
    if dp_buf.len() < cells {
        dp_buf.resize(cells, 0);
        tb_buf.resize(cells, 0);
    }
    let dp = &mut dp_buf[..cells];
    let tb = &mut tb_buf[..cells];
    dp.fill(0);
    tb.fill(0);

    let mut best_score = 0i32;
    let mut best_i = 0usize;
    let mut best_j = 0usize;

    for i in 1..=m {
        let ai = seq[a_lo + i - 1];
        let row = i * cols;
        let prev = (i - 1) * cols;
        for j in 1..=n {
            let bj = seq[b_lo + j - 1];
            // Never align a base with itself or cross diagonal (a_pos >= b_pos)
            if a_lo + i > b_lo + j - 1 {
                continue;
            }
            let sub = if ai < 4 && ai == bj {
                match_sc
            } else {
                mismatch_sc
            };
            let s_diag = dp[prev + j - 1] + sub;
            let s_up = dp[prev + j] + gap_sc;
            let s_left = dp[row + j - 1] + gap_sc;
            let mut s = 0i32;
            let mut dir = 0u8;
            if s_diag > s {
                s = s_diag;
                dir = 1;
            }
            if s_up > s {
                s = s_up;
                dir = 2;
            }
            if s_left > s {
                s = s_left;
                dir = 3;
            }
            dp[row + j] = s;
            tb[row + j] = dir;
            if s > best_score {
                best_score = s;
                best_i = i;
                best_j = j;
            }
        }
    }

    if best_score <= 0 {
        return None;
    }

    let mut i = best_i;
    let mut j = best_j;
    let mut matches = 0usize;
    let mut aln_len = 0usize;
    while i > 0 && j > 0 && dp[i * cols + j] > 0 {
        match tb[i * cols + j] {
            1 => {
                if seq[a_lo + i - 1] < 4 && seq[a_lo + i - 1] == seq[b_lo + j - 1] {
                    matches += 1;
                }
                aln_len += 1;
                i -= 1;
                j -= 1;
            }
            2 => {
                aln_len += 1;
                i -= 1;
            }
            3 => {
                aln_len += 1;
                j -= 1;
            }
            _ => break,
        }
    }

    Some(LocalHit {
        a_lo: a_lo + i,
        a_hi: a_lo + best_i,
        b_lo: b_lo + j,
        b_hi: b_lo + best_j,
        matches,
        aln_len,
    })
}

/// Build an exact star/progressive Multiple Sequence Alignment for short ASCII DNA strings
/// (e.g. CRISPR repeats or consensus sequences).
/// Returns `(aligned_rows, consensus_with_gaps)`.
pub fn build_msa_ascii(seqs: &[Vec<u8>]) -> (Vec<Vec<u8>>, Vec<u8>) {
    let n = seqs.len();
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    if n == 1 {
        return (vec![seqs[0].clone()], seqs[0].clone());
    }

    // Pick center sequence: mode length first, then highest pairwise match count to sample
    let sample_cap = n.min(24);
    let mut best_center = 0usize;
    let mut best_total = -1i64;
    for i in 0..sample_cap {
        let mut tot = 0i64;
        for j in 0..sample_cap {
            if i == j {
                continue;
            }
            if seqs[i] == seqs[j] {
                tot += (seqs[i].len() as i64) * 2;
            } else {
                let (_, _, matches, aln_len) = global_align_ascii(&seqs[i], &seqs[j]);
                tot += (matches as i64) * 2 - (aln_len.saturating_sub(matches) as i64);
            }
        }
        if tot > best_total {
            best_total = tot;
            best_center = i;
        }
    }

    let center = &seqs[best_center];
    let c_len = center.len();

    // Align every sequence to center and record max gap insertions before each center position
    let mut pair_alns: Vec<(Vec<u8>, Vec<u8>)> = Vec::with_capacity(n);
    let mut max_ins = vec![0usize; c_len + 1];

    for (idx, s) in seqs.iter().enumerate() {
        let (ac, asq) = if idx == best_center || s == center {
            (center.clone(), s.clone())
        } else {
            let (x, y, _, _) = global_align_ascii(center, s);
            (x, y)
        };
        // Count gaps in `ac` (insertions in `asq`) before each center index
        let mut ci = 0usize;
        let mut ins = 0usize;
        for &ch in &ac {
            if ch == b'-' {
                ins += 1;
            } else {
                if ins > max_ins[ci] {
                    max_ins[ci] = ins;
                }
                ins = 0;
                ci += 1;
            }
        }
        if ins > max_ins[c_len] {
            max_ins[c_len] = ins;
        }
        pair_alns.push((ac, asq));
    }

    // Total MSA width = c_len + sum(max_ins)
    let width: usize = c_len + max_ins.iter().sum::<usize>();
    let mut rows: Vec<Vec<u8>> = Vec::with_capacity(n);

    for (ac, asq) in &pair_alns {
        let mut row = Vec::with_capacity(width);
        let mut ci = 0usize;
        let mut k = 0usize;
        while ci <= c_len {
            let mut ins_chars: Vec<u8> = Vec::new();
            while k < ac.len() && ac[k] == b'-' {
                ins_chars.push(asq[k]);
                k += 1;
            }
            let pad = max_ins[ci].saturating_sub(ins_chars.len());
            for &ch in &ins_chars {
                row.push(ch);
            }
            row.extend(std::iter::repeat_n(b'-', pad));
            if ci < c_len {
                if k < ac.len() {
                    row.push(asq[k]);
                    k += 1;
                } else {
                    row.push(b'-');
                }
            }
            ci += 1;
        }
        rows.push(row);
    }

    // Strip any all-gap columns (defensive)
    let mut keep = vec![false; width];
    for col in 0..width {
        for r in &rows {
            if r[col] != b'-' {
                keep[col] = true;
                break;
            }
        }
    }
    let clean_w = keep.iter().filter(|&&x| x).count();
    let mut clean_rows = vec![Vec::with_capacity(clean_w); n];
    for col in 0..width {
        if keep[col] {
            for (ri, r) in rows.iter().enumerate() {
                clean_rows[ri].push(r[col]);
            }
        }
    }

    // Compute majority-rule consensus per column
    let mut cons = Vec::with_capacity(clean_w);
    for col in 0..clean_w {
        let mut cnt = [0usize; 6]; // A, C, G, T, -, N
        for r in &clean_rows {
            let idx = match r[col] {
                b'A' => 0,
                b'C' => 1,
                b'G' => 2,
                b'T' => 3,
                b'-' => 4,
                _ => 5,
            };
            cnt[idx] += 1;
        }
        let mut best_k = 0usize;
        let mut best_v = cnt[0];
        for (k, &v) in cnt.iter().enumerate().skip(1) {
            if v > best_v {
                best_v = v;
                best_k = k;
            }
        }
        let ch = match best_k {
            0 => b'A',
            1 => b'C',
            2 => b'G',
            3 => b'T',
            4 => b'-',
            _ => b'N',
        };
        cons.push(ch);
    }

    (clean_rows, cons)
}
