//! Exact affine-gap X-drop Smith-Waterman alignment and traceback with zero-allocation
//! reusable thread-local scratch buffers.

use crate::alphabet::{aa_to_ascii, ALPHABET_SIZE};
use crate::matrix::ScoreMatrix;

const NEG_INF: i32 = -1_000_000_000;

/// Traceback edit operation (forward order along the alignment).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EditOp {
    Match,
    DelInSubj,
    DelInQuery,
}

#[derive(Clone, Debug)]
pub struct AlignmentResult {
    pub raw_score: i32,
    pub q_start: usize,
    pub q_end: usize,
    pub s_start: usize,
    pub s_end: usize,
    pub align_len: usize,
    pub nident: usize,
    pub mismatch: usize,
    pub gapopen: usize,
    pub gaps: usize,
    pub positive: usize,
    pub ops: Vec<EditOp>,
}

/// Reusable thread-local scratch buffers to avoid per-row heap allocations during traceback.
#[derive(Default)]
pub struct AlignScratch {
    h_prev: Vec<i32>,
    e_prev: Vec<i32>,
    h_cur: Vec<i32>,
    e_cur: Vec<i32>,
    tb_buf: Vec<u8>,
    row_jlo: Vec<usize>,
    row_off: Vec<usize>,
    left_ops: Vec<EditOp>,
    right_ops: Vec<EditOp>,
}

#[allow(clippy::too_many_arguments)]
fn half_traceback(
    q: &[u8],
    seed_q: usize,
    s: &[u8],
    seed_s: usize,
    dir: i32,
    matrix: &ScoreMatrix,
    x_drop: i32,
    sc: &mut AlignScratch,
    out_ops: &mut Vec<EditOp>,
) -> (i32, usize, usize) {
    out_ops.clear();
    let (q_len, s_len) = if dir > 0 {
        (q.len() - seed_q, s.len() - seed_s)
    } else {
        (seed_q, seed_s)
    };
    if q_len == 0 || s_len == 0 {
        return (0, 0, 0);
    }

    let gap_open = matrix.gap_open;
    let gap_ext = matrix.gap_extend;
    let g_oe = gap_open + gap_ext;

    sc.h_prev.clear();
    sc.e_prev.clear();
    sc.tb_buf.clear();
    sc.row_jlo.clear();
    sc.row_off.clear();

    let mut best = 0i32;
    let mut best_i = 0usize;
    let mut best_j = 0usize;

    // Row 0
    let mut j_lo = 0usize;
    let mut j_hi = 0usize;
    sc.row_jlo.push(0);
    sc.row_off.push(0);
    sc.h_prev.push(0);
    sc.e_prev.push(NEG_INF);
    sc.tb_buf.push(0);
    for j in 1..=s_len {
        let score = -(gap_open + (j as i32) * gap_ext);
        if score < -x_drop {
            break;
        }
        sc.h_prev.push(score);
        sc.e_prev.push(NEG_INF);
        sc.tb_buf.push(2 | if j > 1 { 8 } else { 0 });
        j_hi = j;
    }

    for i in 1..=q_len {
        let qa = if dir > 0 { q[seed_q + i - 1] } else { q[seed_q - i] };
        let mrow = &matrix.scores[(qa as usize) * ALPHABET_SIZE..];
        let prev_lo = j_lo;
        let prev_hi = j_hi;

        let mut f = NEG_INF;
        let mut f_from_ext = false;
        let mut first_ok = s_len + 1;
        let mut last_ok = 0usize;
        let mut any_ok = false;

        sc.h_cur.clear();
        sc.e_cur.clear();
        let tb_row_start = sc.tb_buf.len();

        let mut j = prev_lo;
        while j <= s_len {
            if j == 0 {
                let score = -(gap_open + (i as i32) * gap_ext);
                if score >= best - x_drop {
                    sc.h_cur.push(score);
                    sc.e_cur.push(score);
                    sc.tb_buf.push(1u8 | if i > 1 { 4 } else { 0 });
                    f = score - g_oe;
                    f_from_ext = false;
                    first_ok = 0;
                    last_ok = 0;
                    any_ok = true;
                } else {
                    sc.h_cur.push(NEG_INF);
                    sc.e_cur.push(NEG_INF);
                    sc.tb_buf.push(0);
                    f = NEG_INF;
                    f_from_ext = false;
                }
                j += 1;
                continue;
            }

            if j > prev_hi + 1 && f < best - x_drop {
                break;
            }

            let (old_h, old_e) = if j >= prev_lo && j <= prev_hi {
                let k = j - prev_lo;
                (sc.h_prev[k], sc.e_prev[k])
            } else {
                (NEG_INF, NEG_INF)
            };
            let e_open = old_h - g_oe;
            let e_ext = old_e - gap_ext;
            let (e_val, e_from_ext) = if e_ext > e_open {
                (e_ext, true)
            } else {
                (e_open, false)
            };

            let sa = if dir > 0 { s[seed_s + j - 1] } else { s[seed_s - j] };
            let diag_h = if j > prev_lo && j - 1 <= prev_hi {
                sc.h_prev[j - 1 - prev_lo]
            } else {
                NEG_INF
            };
            let d_val = if diag_h > NEG_INF / 2 {
                diag_h + (mrow[sa as usize] as i32)
            } else {
                NEG_INF
            };

            let (h_val, h_src) = if d_val >= e_val && d_val >= f {
                (d_val, 0u8)
            } else if e_val >= f {
                (e_val, 1u8)
            } else {
                (f, 2u8)
            };

            let code = h_src | if e_from_ext { 4 } else { 0 } | if f_from_ext { 8 } else { 0 };

            if h_val > best {
                best = h_val;
                best_i = i;
                best_j = j;
            }

            if h_val >= best - x_drop {
                sc.h_cur.push(h_val);
                sc.e_cur.push(e_val);
                sc.tb_buf.push(code);
                let f_open = h_val - g_oe;
                let f_ext = f - gap_ext;
                if f_ext > f_open {
                    f = f_ext;
                    f_from_ext = true;
                } else {
                    f = f_open;
                    f_from_ext = false;
                }
                if !any_ok {
                    first_ok = j;
                    any_ok = true;
                }
                last_ok = j;
            } else {
                sc.h_cur.push(NEG_INF);
                sc.e_cur.push(NEG_INF);
                sc.tb_buf.push(code);
                f = NEG_INF;
                f_from_ext = false;
                if j > prev_hi {
                    break;
                }
            }
            j += 1;
        }

        if !any_ok {
            sc.tb_buf.truncate(tb_row_start);
            break;
        }

        let trim_start = first_ok - prev_lo;
        let trim_len = last_ok - first_ok + 1;

        sc.h_prev.clear();
        sc.h_prev
            .extend_from_slice(&sc.h_cur[trim_start..trim_start + trim_len]);
        sc.e_prev.clear();
        sc.e_prev
            .extend_from_slice(&sc.e_cur[trim_start..trim_start + trim_len]);

        // Shift trimmed tb slice in-place inside tb_buf
        if trim_start > 0 {
            sc.tb_buf
                .copy_within(tb_row_start + trim_start..tb_row_start + trim_start + trim_len, tb_row_start);
        }
        sc.tb_buf.truncate(tb_row_start + trim_len);
        sc.row_jlo.push(first_ok);
        sc.row_off.push(tb_row_start);

        j_lo = first_ok;
        j_hi = last_ok;
    }

    let mut ci = best_i;
    let mut cj = best_j;
    let mut state = 0u8;
    while ci > 0 || cj > 0 {
        let code = sc.tb_buf[sc.row_off[ci] + (cj - sc.row_jlo[ci])];
        match state {
            0 => {
                let src = code & 3;
                if src == 0 {
                    out_ops.push(EditOp::Match);
                    ci -= 1;
                    cj -= 1;
                } else if src == 1 {
                    state = 1;
                } else {
                    state = 2;
                }
            }
            1 => {
                out_ops.push(EditOp::DelInSubj);
                let stay = (code & 4) != 0;
                ci -= 1;
                if !stay {
                    state = 0;
                }
            }
            _ => {
                out_ops.push(EditOp::DelInQuery);
                let stay = (code & 8) != 0;
                cj -= 1;
                if !stay {
                    state = 0;
                }
            }
        }
    }

    if dir > 0 {
        out_ops.reverse();
    }
    (best, best_i, best_j)
}

pub fn align_gapped_traceback_with_scratch(
    q: &[u8],
    s: &[u8],
    seed_q: usize,
    seed_s: usize,
    matrix: &ScoreMatrix,
    x_drop_final: i32,
    sc: &mut AlignScratch,
) -> AlignmentResult {
    let mut left_ops = std::mem::take(&mut sc.left_ops);
    let mut right_ops = std::mem::take(&mut sc.right_ops);
    let (l_score, l_q, l_s) =
        half_traceback(q, seed_q, s, seed_s, -1, matrix, x_drop_final, sc, &mut left_ops);
    let (r_score, r_q, r_s) =
        half_traceback(q, seed_q, s, seed_s, 1, matrix, x_drop_final, sc, &mut right_ops);

    let mut ops = Vec::with_capacity(left_ops.len() + right_ops.len());
    ops.extend_from_slice(&left_ops);
    ops.extend_from_slice(&right_ops);
    sc.left_ops = left_ops;
    sc.right_ops = right_ops;

    let q_start = seed_q - l_q;
    let q_end = seed_q + r_q;
    let s_start = seed_s - l_s;
    let s_end = seed_s + r_s;

    let mut qi = q_start;
    let mut si = s_start;
    let mut nident = 0usize;
    let mut mismatch = 0usize;
    let mut positive = 0usize;
    let mut gapopen = 0usize;
    let mut gaps = 0usize;
    let mut prev_op = EditOp::Match;

    for &op in &ops {
        match op {
            EditOp::Match => {
                let qa = q[qi];
                let sa = s[si];
                if qa == sa {
                    nident += 1;
                    positive += 1;
                } else {
                    mismatch += 1;
                    if matrix.score(qa, sa) > 0 {
                        positive += 1;
                    }
                }
                qi += 1;
                si += 1;
            }
            EditOp::DelInSubj => {
                gaps += 1;
                if prev_op != EditOp::DelInSubj {
                    gapopen += 1;
                }
                qi += 1;
            }
            EditOp::DelInQuery => {
                gaps += 1;
                if prev_op != EditOp::DelInQuery {
                    gapopen += 1;
                }
                si += 1;
            }
        }
        prev_op = op;
    }

    AlignmentResult {
        raw_score: l_score + r_score,
        q_start,
        q_end,
        s_start,
        s_end,
        align_len: ops.len(),
        nident,
        mismatch,
        gapopen,
        gaps,
        positive,
        ops,
    }
}

pub fn align_gapped_traceback(
    q: &[u8],
    s: &[u8],
    seed_q: usize,
    seed_s: usize,
    matrix: &ScoreMatrix,
    x_drop_final: i32,
) -> AlignmentResult {
    let mut sc = AlignScratch::default();
    align_gapped_traceback_with_scratch(q, s, seed_q, seed_s, matrix, x_drop_final, &mut sc)
}

pub fn format_btop_and_seqs(
    q: &[u8],
    s: &[u8],
    aln: &AlignmentResult,
    need_btop: bool,
    need_seqs: bool,
) -> (String, String, String) {
    let mut btop = String::new();
    let mut qseq = String::new();
    let mut sseq = String::new();
    let mut qi = aln.q_start;
    let mut si = aln.s_start;
    let mut match_run = 0usize;

    for &op in &aln.ops {
        match op {
            EditOp::Match => {
                let qc = aa_to_ascii(q[qi]) as char;
                let sc = aa_to_ascii(s[si]) as char;
                if need_seqs {
                    qseq.push(qc);
                    sseq.push(sc);
                }
                if need_btop {
                    if q[qi] == s[si] {
                        match_run += 1;
                    } else {
                        if match_run > 0 {
                            btop.push_str(&match_run.to_string());
                            match_run = 0;
                        }
                        btop.push(qc);
                        btop.push(sc);
                    }
                }
                qi += 1;
                si += 1;
            }
            EditOp::DelInSubj => {
                let qc = aa_to_ascii(q[qi]) as char;
                if need_seqs {
                    qseq.push(qc);
                    sseq.push('-');
                }
                if need_btop {
                    if match_run > 0 {
                        btop.push_str(&match_run.to_string());
                        match_run = 0;
                    }
                    btop.push(qc);
                    btop.push('-');
                }
                qi += 1;
            }
            EditOp::DelInQuery => {
                let sc = aa_to_ascii(s[si]) as char;
                if need_seqs {
                    qseq.push('-');
                    sseq.push(sc);
                }
                if need_btop {
                    if match_run > 0 {
                        btop.push_str(&match_run.to_string());
                        match_run = 0;
                    }
                    btop.push('-');
                    btop.push(sc);
                }
                si += 1;
            }
        }
    }
    if need_btop && match_run > 0 {
        btop.push_str(&match_run.to_string());
    }
    (btop, qseq, sseq)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::alphabet::ascii_to_aa;
    use crate::matrix::load_matrix;

    #[test]
    fn exact_identity_and_gap_alignment() {
        let m = load_matrix("BLOSUM62", Some(11), Some(1)).unwrap();
        let q: Vec<u8> = b"MKTLLIFVAGLVAAQAPQSTVGYWLNDRKPGHCFYWM"
            .iter()
            .map(|&c| ascii_to_aa(c))
            .collect();
        let aln = align_gapped_traceback(&q, &q, 18, 18, &m, 64);
        assert_eq!(aln.raw_score, 206);
        assert_eq!(aln.q_start, 0);
        assert_eq!(aln.q_end, 37);
        assert_eq!(aln.nident, 37);
        assert_eq!(aln.gaps, 0);
        let (btop, _, _) = format_btop_and_seqs(&q, &q, &aln, true, false);
        assert_eq!(btop, "37");

        let s: Vec<u8> = b"MKTLLIFVAGLVAAAAPQAPQSTVGYWLNDRKPGHCFYWM"
            .iter()
            .map(|&c| ascii_to_aa(c))
            .collect();
        let aln2 = align_gapped_traceback(&q, &s, 5, 5, &m, 64);
        assert_eq!(aln2.gapopen, 1);
        assert_eq!(aln2.gaps, 3);
        assert_eq!(aln2.raw_score, 206 - (11 + 3));
    }
}
