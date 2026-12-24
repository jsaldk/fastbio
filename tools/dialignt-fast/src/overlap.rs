//! Parallel deterministic overlap-weight (consistency) rescoring (Morgenstern 1999; Subramanian et al. 2005).
//! Each fragment `f = (i, j, a, b, l)` receives bonus weight from overlapping fragments
//! `(i, k, ...)` and `(j, k, ...)` whose induced third-sequence alignment `(j, k)` / `(i, k)`
//! achieves positive fragment weight.

use crate::chain::PairFrag;
use crate::conf::{pair_log_f_q16, ProbTables, ScoreMatrix};

#[derive(Clone, Copy)]
struct SeqFragRef {
    start: u16,
    end: u16,
    other_seq: u32,
    other_start: u16,
}

pub fn compute_overlap_weights(
    frags: &mut [PairFrag],
    encoded_seqs: &[Vec<u8>],
    smat: &ScoreMatrix,
    probs: &ProbTables,
    threads: usize,
) {
    let n_seqs = encoded_seqs.len();
    if frags.is_empty() || n_seqs < 3 {
        return;
    }

    // Build per-sequence interval lists sorted by (start, end, other_seq, other_start)
    let mut per_seq: Vec<Vec<SeqFragRef>> = vec![Vec::new(); n_seqs];
    for f in frags.iter() {
        let len = f.len;
        per_seq[f.seq_i as usize].push(SeqFragRef {
            start: f.pos_i,
            end: f.pos_i + len,
            other_seq: f.seq_j,
            other_start: f.pos_j,
        });
        per_seq[f.seq_j as usize].push(SeqFragRef {
            start: f.pos_j,
            end: f.pos_j + len,
            other_seq: f.seq_i,
            other_start: f.pos_i,
        });
    }
    let mut max_end_prefix: Vec<Vec<u16>> = Vec::with_capacity(n_seqs);
    for list in &mut per_seq {
        list.sort_unstable_by_key(|r| (r.start, r.end, r.other_seq, r.other_start));
        let mut mx = Vec::with_capacity(list.len());
        let mut cur_max = 0u16;
        for r in list.iter() {
            if r.end > cur_max {
                cur_max = r.end;
            }
            mx.push(cur_max);
        }
        max_end_prefix.push(mx);
    }

    // Precompute log_f_q16 for every sequence pair
    let mut pair_log_f = vec![0i32; n_seqs * n_seqs];
    for i in 0..n_seqs {
        let li = encoded_seqs[i].len();
        for j in 0..n_seqs {
            pair_log_f[i * n_seqs + j] = pair_log_f_q16(li, encoded_seqs[j].len());
        }
    }

    let n_workers = threads.max(1).min(frags.len().max(1));
    let chunk_size = (frags.len() + n_workers - 1) / n_workers;

    let per_seq_ref = &per_seq;
    let max_end_ref = &max_end_prefix;
    let pair_log_f_ref = &pair_log_f;

    let score_chunk = |chunk: &mut [PairFrag]| {
        for f in chunk.iter_mut() {
            let mut bonus = 0i64;
            // Overlaps along seq_i inducing (seq_j, other_seq)
            bonus += accumulate_side_overlap(
                f.seq_i as usize,
                f.seq_j as usize,
                f.pos_i,
                f.pos_j,
                f.len,
                &per_seq_ref[f.seq_i as usize],
                &max_end_ref[f.seq_i as usize],
                encoded_seqs,
                smat,
                probs,
                pair_log_f_ref,
                n_seqs,
            );
            // Overlaps along seq_j inducing (seq_i, other_seq)
            bonus += accumulate_side_overlap(
                f.seq_j as usize,
                f.seq_i as usize,
                f.pos_j,
                f.pos_i,
                f.len,
                &per_seq_ref[f.seq_j as usize],
                &max_end_ref[f.seq_j as usize],
                encoded_seqs,
                smat,
                probs,
                pair_log_f_ref,
                n_seqs,
            );
            f.total_weight_q16 = (f.weight_q16 as i64) + bonus;
        }
    };

    if n_workers == 1 {
        score_chunk(frags);
    } else {
        std::thread::scope(|s| {
            for chunk in frags.chunks_mut(chunk_size) {
                s.spawn(move || score_chunk(chunk));
            }
        });
    }
}

#[allow(clippy::too_many_arguments)]
fn accumulate_side_overlap(
    _anchor_seq: usize,
    partner_seq: usize,
    anchor_start: u16,
    partner_start: u16,
    len: u16,
    list: &[SeqFragRef],
    max_end_pref: &[u16],
    encoded_seqs: &[Vec<u8>],
    smat: &ScoreMatrix,
    probs: &ProbTables,
    pair_log_f: &[i32],
    n_seqs: usize,
) -> i64 {
    if list.is_empty() || len == 0 {
        return 0;
    }
    let anchor_end = anchor_start + len;
    // Upper bound: first index with r.start >= anchor_end
    let hi = list.partition_point(|r| r.start < anchor_end);
    if hi == 0 {
        return 0;
    }
    // Lower bound: first index where max_end_pref[idx] > anchor_start
    let lo = max_end_pref[..hi].partition_point(|&me| me <= anchor_start);

    let seq_p = &encoded_seqs[partner_seq];
    let is_dna_id = smat.is_dna_identity;
    let mat = &smat.mat_32x32;
    let max_frag = probs.max_frag_len;
    let mut sum_bonus = 0i64;

    for r in &list[lo..hi] {
        if r.end <= anchor_start {
            continue;
        }
        let other = r.other_seq as usize;
        if other == partner_seq {
            continue;
        }
        let ov_lo = anchor_start.max(r.start);
        let ov_hi = anchor_end.min(r.end);
        if ov_hi <= ov_lo {
            continue;
        }
        let ov_len = (ov_hi - ov_lo) as usize;
        let p_off = (partner_start + (ov_lo - anchor_start)) as usize;
        let o_off = (r.other_start + (ov_lo - r.start)) as usize;
        let seq_o = &encoded_seqs[other];

        let mut raw_score = 0i32;
        if is_dna_id {
            for k in 0..ov_len {
                let ca = seq_p[p_off + k];
                let cb = seq_o[o_off + k];
                if ca == cb && ca < 4 {
                    raw_score += 1;
                }
            }
        } else {
            for k in 0..ov_len {
                let ca = seq_p[p_off + k] as usize;
                let cb = seq_o[o_off + k] as usize;
                raw_score += mat[(ca << 5) | cb] as i32;
            }
        }
        let log_f = pair_log_f[partner_seq * n_seqs + other];
        let eval_len = ov_len.min(max_frag);
        let w = probs.weight_q16(eval_len, raw_score, log_f);
        if w > 0 {
            sum_bonus += w as i64;
        }
    }

    sum_bonus
}
