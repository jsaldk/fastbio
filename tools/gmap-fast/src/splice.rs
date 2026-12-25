use crate::ffi::{prefix_matches, suffix_matches};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpliceChoice {
    pub split: usize,
    pub left_matches: u32,
    pub right_matches: u32,
    pub mismatches: u32,
    pub score: i32,
    pub xs_strand: char, // '+', '-', or '.'
    pub is_canonical: bool,
    pub donor_pos: u32,    // 0-based global start of intron
    pub acceptor_pos: u32, // 0-based global end (exclusive) of intron
}

#[inline]
pub fn splice_dinuc_bonus(d1: u8, d2: u8, a1: u8, a2: u8) -> (i32, char, bool) {
    match (d1, d2, a1, a2) {
        (b'G', b'T', b'A', b'G') => (14, '+', true),
        (b'C', b'T', b'A', b'C') => (14, '-', true),
        (b'G', b'C', b'A', b'G') => (8, '+', true),
        (b'C', b'T', b'G', b'C') => (8, '-', true),
        (b'A', b'T', b'A', b'C') => (6, '+', true),
        (b'G', b'T', b'A', b'T') => (6, '-', true),
        _ => (0, '.', false),
    }
}

#[inline]
pub fn matching_acceptors(d1: u8, d2: u8) -> &'static [(u8, u8, i32, char)] {
    match (d1, d2) {
        (b'G', b'T') => &[(b'A', b'G', 14, '+'), (b'A', b'T', 6, '-')],
        (b'G', b'C') => &[(b'A', b'G', 8, '+')],
        (b'C', b'T') => &[(b'A', b'C', 14, '-'), (b'G', b'C', 8, '-')],
        (b'A', b'T') => &[(b'A', b'C', 6, '+')],
        _ => &[],
    }
}

#[inline]
pub fn matching_donors(a1: u8, a2: u8) -> &'static [(u8, u8, i32, char)] {
    match (a1, a2) {
        (b'A', b'G') => &[(b'G', b'T', 14, '+'), (b'G', b'C', 8, '+')],
        (b'A', b'C') => &[(b'C', b'T', 14, '-'), (b'A', b'T', 6, '+')],
        (b'G', b'C') => &[(b'C', b'T', 8, '-')],
        (b'A', b'T') => &[(b'G', b'T', 6, '-')],
        _ => &[],
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OverhangRescue {
    pub split: usize,
    pub other_diag: usize,
    pub intron_len: usize,
    pub overhang_mm: u32,
    pub bonus: i32,
    pub xs_strand: char,
}

#[inline]
fn count_mm_capped_slice(a: &[u8], b: &[u8], cap: u32) -> u32 {
    let mut mm = 0u32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        if x != y || x == b'N' || y == b'N' {
            mm += 1;
            if mm > cap {
                return mm;
            }
        }
    }
    mm
}

/// Rescue a short canonical right terminal overhang on `q[q_start..q_end]` anchored
/// on diagonal `d` (where `q[i]` aligns to `genome[d + i]`).
pub fn rescue_right_overhang(
    genome: &[u8],
    c_off: usize,
    c_end: usize,
    q: &[u8],
    d: usize,
    q_start: usize,
    q_end: usize,
    min_intron: usize,
    max_intron: usize,
    min_ov: usize,
    max_ov: usize,
) -> Option<OverhangRescue> {
    if q_end <= q_start + 15 + min_ov {
        return None;
    }
    if d + q_start < c_off || d + q_end > c_end {
        return None;
    }
    let mut sc = 0i32;
    let mut best_sc = i32::MIN;
    let mut s_peak = q_start;
    for i in q_start..q_end {
        let qb = q[i];
        let rb = genome[d + i];
        if qb == rb && qb != b'N' {
            sc += 2;
        } else {
            sc -= 4;
        }
        if sc >= best_sc {
            best_sc = sc;
            s_peak = i + 1;
        }
    }
    if s_peak >= q_end || best_sc < ((s_peak - q_start) as i32) {
        return None;
    }
    let s_lo = s_peak
        .saturating_sub(2)
        .max(q_start + 15)
        .max(q_end.saturating_sub(max_ov));
    let s_hi = (s_peak + 3).min(q_end.saturating_sub(min_ov));
    if s_lo > s_hi {
        return None;
    }

    let max_scan = max_intron.min(50_000);
    let mut best: Option<(i32, u32, OverhangRescue)> = None;
    let mut ties = 0u32;

    for s in s_lo..=s_hi {
        let ov_len = q_end - s;
        let allowed_mm = if ov_len < 12 { 0u32 } else { 1u32 };
        let donor = d + s;
        if donor + 2 > c_end {
            continue;
        }
        let accs = matching_acceptors(genome[donor], genome[donor + 1]);
        if accs.is_empty() {
            continue;
        }
        let ov_q = &q[s..q_end];
        let q0 = ov_q[0];
        let lo = (donor + min_intron).max(c_off + 2);
        let hi = (donor + max_scan).min(c_end.saturating_sub(ov_len));
        if lo > hi {
            continue;
        }
        for acc_pos in lo..=hi {
            if allowed_mm == 0 && genome[acc_pos] != q0 {
                continue;
            }
            let a1 = genome[acc_pos - 2];
            let a2 = genome[acc_pos - 1];
            let mut matched_acc: Option<(i32, char)> = None;
            for &(ca1, ca2, bonus, xs) in accs {
                if a1 == ca1 && a2 == ca2 {
                    matched_acc = Some((bonus, xs));
                    break;
                }
            }
            let (bonus, xs) = match matched_acc {
                Some(v) => v,
                None => continue,
            };
            let mm = count_mm_capped_slice(ov_q, &genome[acc_pos..acc_pos + ov_len], allowed_mm);
            if mm > allowed_mm {
                continue;
            }
            // Prefer minimal anchor mismatches vs split position subtly through overhang mm + bonus
            let rank = (ov_len as i32 - mm as i32) * 2 - (mm as i32) * 4 + bonus;
            let cand = OverhangRescue {
                split: s,
                other_diag: acc_pos - s,
                intron_len: acc_pos - donor,
                overhang_mm: mm,
                bonus,
                xs_strand: xs,
            };
            match best {
                None => {
                    best = Some((rank, mm, cand));
                    ties = 1;
                }
                Some((br, bmm, bc)) => {
                    if rank > br || (rank == br && mm < bmm) {
                        best = Some((rank, mm, cand));
                        ties = 1;
                    } else if rank == br && mm == bmm && cand.intron_len != bc.intron_len {
                        ties += 1;
                    }
                }
            }
        }
    }

    match best {
        Some((_, _, cand)) => {
            let ov_len = q_end - cand.split;
            if ov_len < 12 && ties > 1 {
                None
            } else {
                Some(cand)
            }
        }
        None => None,
    }
}

/// Rescue a short canonical left terminal overhang on `q[q_start..q_end]` anchored
/// on diagonal `d` (where `q[i]` aligns to `genome[d + i]`).
pub fn rescue_left_overhang(
    genome: &[u8],
    c_off: usize,
    c_end: usize,
    q: &[u8],
    d: usize,
    q_start: usize,
    q_end: usize,
    min_intron: usize,
    max_intron: usize,
    min_ov: usize,
    max_ov: usize,
) -> Option<OverhangRescue> {
    if q_end <= q_start + 15 + min_ov {
        return None;
    }
    if d + q_start < c_off || d + q_end > c_end {
        return None;
    }
    let mut sc = 0i32;
    let mut best_sc = i32::MIN;
    let mut s_peak = q_end;
    for i in (q_start..q_end).rev() {
        let qb = q[i];
        let rb = genome[d + i];
        if qb == rb && qb != b'N' {
            sc += 2;
        } else {
            sc -= 4;
        }
        if sc >= best_sc {
            best_sc = sc;
            s_peak = i;
        }
    }
    if s_peak <= q_start || best_sc < ((q_end - s_peak) as i32) {
        return None;
    }
    let s_lo = s_peak.saturating_sub(3).max(q_start + min_ov);
    let s_hi = (s_peak + 2)
        .min(q_end.saturating_sub(15))
        .min(q_start + max_ov);
    if s_lo > s_hi {
        return None;
    }

    let max_scan = max_intron.min(50_000);
    let mut best: Option<(i32, u32, OverhangRescue)> = None;
    let mut ties = 0u32;

    for s in s_lo..=s_hi {
        let ov_len = s - q_start;
        let allowed_mm = if ov_len < 12 { 0u32 } else { 1u32 };
        let acc = d + s;
        if acc < c_off + 2 {
            continue;
        }
        let dons = matching_donors(genome[acc - 2], genome[acc - 1]);
        if dons.is_empty() {
            continue;
        }
        let ov_q = &q[q_start..s];
        let q_last = ov_q[ov_len - 1];
        let lo = acc.saturating_sub(max_scan).max(c_off + ov_len);
        let hi = acc.saturating_sub(min_intron);
        if lo > hi {
            continue;
        }
        for don_pos in lo..=hi {
            if allowed_mm == 0 && genome[don_pos - 1] != q_last {
                continue;
            }
            if don_pos + 2 > c_end {
                continue;
            }
            let d1 = genome[don_pos];
            let d2 = genome[don_pos + 1];
            let mut matched_don: Option<(i32, char)> = None;
            for &(cd1, cd2, bonus, xs) in dons {
                if d1 == cd1 && d2 == cd2 {
                    matched_don = Some((bonus, xs));
                    break;
                }
            }
            let (bonus, xs) = match matched_don {
                Some(v) => v,
                None => continue,
            };
            let g_start = don_pos - ov_len;
            let mm = count_mm_capped_slice(ov_q, &genome[g_start..don_pos], allowed_mm);
            if mm > allowed_mm {
                continue;
            }
            let rank = (ov_len as i32 - mm as i32) * 2 - (mm as i32) * 4 + bonus;
            let cand = OverhangRescue {
                split: s,
                other_diag: g_start.saturating_sub(q_start),
                intron_len: acc - don_pos,
                overhang_mm: mm,
                bonus,
                xs_strand: xs,
            };
            match best {
                None => {
                    best = Some((rank, mm, cand));
                    ties = 1;
                }
                Some((br, bmm, bc)) => {
                    if rank > br || (rank == br && mm < bmm) {
                        best = Some((rank, mm, cand));
                        ties = 1;
                    } else if rank == br && mm == bmm && cand.intron_len != bc.intron_len {
                        ties += 1;
                    }
                }
            }
        }
    }

    match best {
        Some((_, _, cand)) => {
            let ov_len = cand.split - q_start;
            if ov_len < 12 && ties > 1 {
                None
            } else {
                Some(cand)
            }
        }
        None => None,
    }
}

/// Find the optimal splice split point `s` in `min_left ..= q.len() - min_right`
/// where:
///   - `q[0..s]` aligns to `genome[left_start .. left_start + s]`
///   - `q[s..L]` aligns to `genome[right_start + s .. right_start + L]`
///   - Intron is `genome[left_start + s .. right_start + s]` (constant length).
pub fn find_best_splice_split(
    genome: &[u8],
    q: &[u8],
    left_start: usize,
    right_start: usize,
    min_left: usize,
    min_right: usize,
    pref_buf: &mut Vec<u32>,
    suff_buf: &mut Vec<u32>,
) -> Option<SpliceChoice> {
    let q_len = q.len();
    if q_len < min_left + min_right {
        return None;
    }
    if left_start + q_len > genome.len() || right_start + q_len > genome.len() {
        return None;
    }
    if right_start <= left_start {
        return None;
    }

    if pref_buf.len() < q_len + 1 {
        pref_buf.resize(q_len + 1, 0);
    }
    if suff_buf.len() < q_len + 1 {
        suff_buf.resize(q_len + 1, 0);
    }

    let left_ref = &genome[left_start..left_start + q_len];
    let right_ref = &genome[right_start..right_start + q_len];
    prefix_matches(q, left_ref, &mut pref_buf[..=q_len]);
    suffix_matches(q, right_ref, &mut suff_buf[..=q_len]);

    let s_lo = min_left;
    let s_hi = q_len - min_right;
    let mut best: Option<SpliceChoice> = None;

    for s in s_lo..=s_hi {
        let lm = pref_buf[s];
        let rm = suff_buf[s];
        let matches = lm + rm;
        let mm = q_len as u32 - matches;
        let donor = left_start + s;
        let acceptor = right_start + s;
        if donor + 2 > genome.len() || acceptor < 2 || acceptor > genome.len() {
            continue;
        }
        let (bonus, xs, canon) = splice_dinuc_bonus(
            genome[donor],
            genome[donor + 1],
            genome[acceptor - 2],
            genome[acceptor - 1],
        );
        let score = (matches as i32) * 2 - (mm as i32) * 4 + bonus;
        let better = match best {
            None => true,
            Some(b) => score > b.score || (score == b.score && canon && !b.is_canonical),
        };
        if better {
            best = Some(SpliceChoice {
                split: s,
                left_matches: lm,
                right_matches: rm,
                mismatches: mm,
                score,
                xs_strand: xs,
                is_canonical: canon,
                donor_pos: donor as u32,
                acceptor_pos: acceptor as u32,
            });
        }
    }

    best
}

/// Refine a junction between two exons represented by their genome diagonal offsets:
///   - left exon diagonal `d_left = r_pos - q_pos`
///   - right exon diagonal `d_right = r_pos - q_pos`
///     Searches query split coordinates `[q_lo, q_hi]` (inclusive).
pub fn refine_exon_junction_buf(
    genome: &[u8],
    q: &[u8],
    d_left: usize,
    d_right: usize,
    q_lo: usize,
    q_hi: usize,
    pref: &mut Vec<u32>,
    suff: &mut Vec<u32>,
) -> Option<SpliceChoice> {
    if q_lo >= q_hi || q_hi > q.len() || d_right <= d_left {
        return None;
    }
    let w_start = q_lo;
    let w_end = q_hi;
    let w_len = w_end - w_start;
    if d_left + w_end > genome.len() || d_right + w_end > genome.len() {
        return None;
    }
    if pref.len() < w_len + 1 {
        pref.resize(w_len + 1, 0);
    }
    if suff.len() < w_len + 1 {
        suff.resize(w_len + 1, 0);
    }
    let mut best: Option<SpliceChoice> = None;
    let qw = &q[w_start..w_end];
    let lw = &genome[d_left + w_start..d_left + w_end];
    let rw = &genome[d_right + w_start..d_right + w_end];
    prefix_matches(qw, lw, &mut pref[..=w_len]);
    suffix_matches(qw, rw, &mut suff[..=w_len]);

    for rel in 0..=w_len {
        let lm = pref[rel];
        let rm = suff[rel];
        let matches = lm + rm;
        let mm = w_len as u32 - matches;
        let q_split = w_start + rel;
        let donor = d_left + q_split;
        let acceptor = d_right + q_split;
        if donor + 2 > genome.len() || acceptor < 2 || acceptor > genome.len() {
            continue;
        }
        let (bonus, xs, canon) = splice_dinuc_bonus(
            genome[donor],
            genome[donor + 1],
            genome[acceptor - 2],
            genome[acceptor - 1],
        );
        let score = (matches as i32) * 2 - (mm as i32) * 4 + bonus;
        let better = match best {
            None => true,
            Some(b) => score > b.score || (score == b.score && canon && !b.is_canonical),
        };
        if better {
            best = Some(SpliceChoice {
                split: q_split,
                left_matches: lm,
                right_matches: rm,
                mismatches: mm,
                score,
                xs_strand: xs,
                is_canonical: canon,
                donor_pos: donor as u32,
                acceptor_pos: acceptor as u32,
            });
        }
    }
    best
}
