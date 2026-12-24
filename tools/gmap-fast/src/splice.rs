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
/// Searches query split coordinates `[q_lo, q_hi]` (inclusive).
pub fn refine_exon_junction(
    genome: &[u8],
    q: &[u8],
    d_left: usize,
    d_right: usize,
    q_lo: usize,
    q_hi: usize,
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
    let mut best: Option<SpliceChoice> = None;
    let mut pref = vec![0u32; w_len + 1];
    let mut suff = vec![0u32; w_len + 1];
    let qw = &q[w_start..w_end];
    let lw = &genome[d_left + w_start..d_left + w_end];
    let rw = &genome[d_right + w_start..d_right + w_end];
    prefix_matches(qw, lw, &mut pref);
    suffix_matches(qw, rw, &mut suff);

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
