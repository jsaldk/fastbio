//! Exact position-specific (PSSM) affine-gap X-drop Smith-Waterman alignment and traceback
//! backed by zero-allocation C11 flat-buffer banded traceback.

use crate::alphabet::aa_to_ascii;
use crate::pssm::Pssm;
use crate::simd;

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

#[derive(Default)]
pub struct AlignScratch {
    left_raw: Vec<u8>,
    right_raw: Vec<u8>,
}

#[allow(clippy::too_many_arguments)]
pub fn align_pssm_traceback_with_scratch(
    pssm: &Pssm,
    s: &[u8],
    seed_q: usize,
    seed_s: usize,
    gap_open: i32,
    gap_extend: i32,
    x_drop_final: i32,
    sc: &mut AlignScratch,
) -> AlignmentResult {
    let (l_score, l_q, l_s) = simd::pssm_half_traceback_c(
        &pssm.scores,
        pssm.q_len,
        seed_q,
        s,
        seed_s,
        -1,
        gap_open,
        gap_extend,
        x_drop_final,
        &mut sc.left_raw,
    );
    let (r_score, r_q, r_s) = simd::pssm_half_traceback_c(
        &pssm.scores,
        pssm.q_len,
        seed_q,
        s,
        seed_s,
        1,
        gap_open,
        gap_extend,
        x_drop_final,
        &mut sc.right_raw,
    );

    let total_ops = sc.left_raw.len() + sc.right_raw.len();
    let mut left_ops = Vec::with_capacity(total_ops);
    for &b in sc.left_raw.iter().chain(sc.right_raw.iter()) {
        left_ops.push(match b {
            0 => EditOp::Match,
            1 => EditOp::DelInSubj,
            _ => EditOp::DelInQuery,
        });
    }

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

    for &op in &left_ops {
        match op {
            EditOp::Match => {
                let qa = pssm.query_seq[qi];
                let sa = s[si];
                if qa == sa {
                    nident += 1;
                    positive += 1;
                } else {
                    mismatch += 1;
                    if pssm.score(qi, sa) > 0 {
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
        align_len: left_ops.len(),
        nident,
        mismatch,
        gapopen,
        gaps,
        positive,
        ops: left_ops,
    }
}

pub fn format_pairwise_strings(
    pssm: &Pssm,
    s: &[u8],
    aln: &AlignmentResult,
) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let mut q_aln = Vec::with_capacity(aln.align_len);
    let mut mid = Vec::with_capacity(aln.align_len);
    let mut s_aln = Vec::with_capacity(aln.align_len);
    let mut qi = aln.q_start;
    let mut si = aln.s_start;
    for &op in &aln.ops {
        match op {
            EditOp::Match => {
                let qa = pssm.query_seq[qi];
                let sa = s[si];
                let qc = aa_to_ascii(qa);
                let sc = aa_to_ascii(sa);
                q_aln.push(qc);
                s_aln.push(sc);
                if qa == sa {
                    mid.push(qc);
                } else if pssm.score(qi, sa) > 0 {
                    mid.push(b'+');
                } else {
                    mid.push(b' ');
                }
                qi += 1;
                si += 1;
            }
            EditOp::DelInSubj => {
                q_aln.push(aa_to_ascii(pssm.query_seq[qi]));
                mid.push(b' ');
                s_aln.push(b'-');
                qi += 1;
            }
            EditOp::DelInQuery => {
                q_aln.push(b'-');
                mid.push(b' ');
                s_aln.push(aa_to_ascii(s[si]));
                si += 1;
            }
        }
    }
    (q_aln, mid, s_aln)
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
