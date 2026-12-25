//! Exact ungapped HSP deduplication and Karlin-Altschul sum-statistics (`-sum_stats true|false`)
//! matching NCBI BLAST+ 2.9.0 `tblastx`.

use crate::gencode::aa_to_strand_nt_span;
use crate::matrix::ScoreMatrix;

#[derive(Clone, Debug)]
pub struct ScoredHsp {
    pub q_frame: i8,
    pub s_frame: i8,
    /// 0-based aa range in translated query frame
    pub q_aa_start: u32,
    pub q_aa_end: u32,
    /// 0-based aa range in translated subject frame
    pub s_aa_start: u32,
    pub s_aa_end: u32,
    /// Exact raw ungapped score
    pub raw_score: i32,
    pub bitscore: f64,
    pub evalue: f64,
    pub num_linked: u32,
    pub nident: u32,
    pub positive: u32,
    pub mismatch: u32,
    pub qseq: Vec<u8>,
    pub sseq: Vec<u8>,
}

/// Remove exact duplicates and dominated overlapping HSPs on the same `(q_frame, s_frame)`.
pub fn deduplicate_hsps(hsps: &mut Vec<ScoredHsp>) {
    if hsps.len() <= 1 {
        return;
    }
    // Sort by (q_frame, s_frame, raw_score desc, length desc, q_aa_start asc, s_aa_start asc)
    hsps.sort_unstable_by(|a, b| {
        a.q_frame
            .cmp(&b.q_frame)
            .then_with(|| a.s_frame.cmp(&b.s_frame))
            .then_with(|| b.raw_score.cmp(&a.raw_score))
            .then_with(|| (b.q_aa_end - b.q_aa_start).cmp(&(a.q_aa_end - a.q_aa_start)))
            .then_with(|| a.q_aa_start.cmp(&b.q_aa_start))
            .then_with(|| a.s_aa_start.cmp(&b.s_aa_start))
    });

    let mut kept: Vec<ScoredHsp> = Vec::with_capacity(hsps.len());
    for h in hsps.drain(..) {
        let diag = (h.s_aa_start as i64) - (h.q_aa_start as i64);
        let dominated = kept.iter().any(|k| {
            if k.q_frame != h.q_frame || k.s_frame != h.s_frame {
                return false;
            }
            let k_diag = (k.s_aa_start as i64) - (k.q_aa_start as i64);
            // Same diagonal overlap -> keep higher-scoring HSP
            if k_diag == diag && h.q_aa_start < k.q_aa_end && k.q_aa_start < h.q_aa_end {
                return true;
            }
            // Common start or common end on same frame pair -> NCBI Blast_HSPListPurgeHSPsWithCommonEndpoints
            if (k.q_aa_start == h.q_aa_start && k.s_aa_start == h.s_aa_start)
                || (k.q_aa_end == h.q_aa_end && k.s_aa_end == h.s_aa_end)
            {
                return true;
            }
            false
        });
        if !dominated {
            kept.push(h);
        }
    }
    *hsps = kept;
}

#[inline]
fn ln_factorial(n: usize) -> f64 {
    let mut s = 0.0_f64;
    for k in 2..=n {
        s += (k as f64).ln();
    }
    s
}

/// Apply Karlin-Altschul single-HSP or ungapped sum-statistics E-values to all HSPs of a single
/// `(query, subject)` pair and filter by `evalue_thresh`.
#[allow(clippy::too_many_arguments)]
pub fn compute_evalues_and_filter(
    hsps: &mut Vec<ScoredHsp>,
    mat: &ScoreMatrix,
    l_eff: i64,
    m_eff: i64,
    n_eff: i64,
    search_space: f64,
    s_nt_len: usize,
    evalue_thresh: f64,
    sum_stats: bool,
    max_intron_length: usize,
) {
    if hsps.is_empty() {
        return;
    }

    if !sum_stats {
        for h in hsps.iter_mut() {
            h.bitscore = mat.bitscore(h.raw_score);
            h.evalue = mat.evalue_single(h.raw_score, search_space);
            h.num_linked = 1;
        }
        hsps.retain(|h| h.evalue <= evalue_thresh);
        return;
    }

    const GAP_DECAY: f64 = 0.5;
    let lambda = mat.ungapped.lambda;
    let k = mat.ungapped.k;
    let m_f = (m_eff.max(1)) as f64;
    let s_aa = (s_nt_len / 3) as i64;
    let s_eff = (s_aa - l_eff).max(1) as f64;
    let db_scale = (n_eff.max(1) as f64) / s_eff;

    // Initialize with single-HSP sum-stats E-values (1 / (1 - GAP_DECAY) = 2x single E)
    for h in hsps.iter_mut() {
        h.bitscore = mat.bitscore(h.raw_score);
        let e_pair = m_f * s_eff * k * (-lambda * (h.raw_score as f64)).exp();
        let p1 = if e_pair < 1e-5 { e_pair } else { -(-e_pair).exp_m1() };
        h.evalue = (db_scale * p1) / (1.0 - GAP_DECAY);
        h.num_linked = 1;
    }

    // Group indices by strand pair (q_frame > 0, s_frame > 0)
    let mut groups: [Vec<usize>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    for (i, h) in hsps.iter().enumerate() {
        let g = ((h.q_frame < 0) as usize) * 2 + ((h.s_frame < 0) as usize);
        groups[g].push(i);
    }

    let max_gap_nt: usize = if max_intron_length > 0 {
        max_intron_length
    } else {
        usize::MAX / 2
    };

    for g in &mut groups {
        if g.len() < 2 {
            continue;
        }
        // Sort by subject strand coordinate first so exons/HSPs of the same gene locus on
        // multi-Mbp chromosomes are adjacent in the array (O(N) local chaining, zero truncation!).
        g.sort_unstable_by(|&a, &b| {
            let (qa0, qa1) = aa_to_strand_nt_span(hsps[a].q_frame, hsps[a].q_aa_start as usize, hsps[a].q_aa_end as usize);
            let (qb0, qb1) = aa_to_strand_nt_span(hsps[b].q_frame, hsps[b].q_aa_start as usize, hsps[b].q_aa_end as usize);
            let (sa0, sa1) = aa_to_strand_nt_span(hsps[a].s_frame, hsps[a].s_aa_start as usize, hsps[a].s_aa_end as usize);
            let (sb0, sb1) = aa_to_strand_nt_span(hsps[b].s_frame, hsps[b].s_aa_start as usize, hsps[b].s_aa_end as usize);
            sa0.cmp(&sb0)
                .then_with(|| qa0.cmp(&qb0))
                .then_with(|| sa1.cmp(&sb1))
                .then_with(|| qa1.cmp(&qb1))
        });

        let ng = g.len();
        let spans: Vec<(usize, usize, usize, usize)> = g
            .iter()
            .map(|&idx| {
                let h = &hsps[idx];
                let (q0, q1) = aa_to_strand_nt_span(h.q_frame, h.q_aa_start as usize, h.q_aa_end as usize);
                let (s0, s1) = aa_to_strand_nt_span(h.s_frame, h.s_aa_start as usize, h.s_aa_end as usize);
                (q0, q1, s0, s1)
            })
            .collect();

        // Cluster HSPs by subject locus (split whenever consecutive subject gap > 12,000 nt)
        // so giant 6 Mbp chromosomes decompose into tiny independent gene-sized loci!
        let locus_split_nt: usize = if max_intron_length > 0 {
            max_intron_length.max(12000)
        } else {
            12000
        };
        let mut loci: Vec<(usize, usize)> = Vec::new();
        let mut l_start = 0usize;
        let mut max_s_end = spans[0].3;
        for (j, span) in spans.iter().enumerate().take(ng).skip(1) {
            if span.2 > max_s_end + locus_split_nt {
                if j - l_start >= 2 {
                    loci.push((l_start, j));
                }
                l_start = j;
                max_s_end = span.3;
            } else {
                max_s_end = max_s_end.max(span.3);
            }
        }
        if ng - l_start >= 2 {
            loci.push((l_start, ng));
        }

        for (ls, le) in loci {
            // Within each locus, keep up to 96 highest-scoring HSPs (preserves all real exons)
            let mut loc_idx: Vec<usize> = (ls..le).collect();
            if loc_idx.len() > 96 {
                loc_idx.sort_unstable_by(|&a, &b| hsps[g[b]].raw_score.cmp(&hsps[g[a]].raw_score));
                loc_idx.truncate(96);
            }
            // Re-sort locus by query strand start then subject strand start for co-linear DP
            loc_idx.sort_unstable_by(|&a, &b| {
                spans[a].0.cmp(&spans[b].0).then_with(|| spans[a].2.cmp(&spans[b].2))
            });
            let nl = loc_idx.len();
            let mut used = vec![false; nl];

            loop {
                let max_r = 12usize.min(nl);
                let mut dp_score = vec![vec![i32::MIN / 2; nl]; max_r];
                let mut dp_prev = vec![vec![usize::MAX; nl]; max_r];
                let mut dp_small = vec![vec![true; nl]; max_r];

                for i in 0..nl {
                    if !used[i] {
                        dp_score[0][i] = hsps[g[loc_idx[i]]].raw_score;
                    }
                }

                let mut best_e = f64::INFINITY;
                let mut best_r = 0usize;
                let mut best_end = usize::MAX;

                for r in 1..max_r {
                    let mut any = false;
                    for j in 0..nl {
                        if used[j] {
                            continue;
                        }
                        let (qj0, qj1, sj0, sj1) = spans[loc_idx[j]];
                        let sj_score = hsps[g[loc_idx[j]]].raw_score;
                        let len_j = qj1.saturating_sub(qj0);
                        for i in 0..j {
                            if used[i] || dp_score[r - 1][i] < 0 {
                                continue;
                            }
                            let (qi0, qi1, si0, si1) = spans[loc_idx[i]];
                            if qj0 <= qi0 || sj0 <= si0 || qj1 <= qi1 || sj1 <= si1 {
                                continue;
                            }
                            let len_i = qi1.saturating_sub(qi0);
                            let ov_allow = (len_i.min(len_j) / 2).min(60);
                            if qj0 + ov_allow < qi1 || sj0 + ov_allow < si1 {
                                continue;
                            }
                            let q_gap = qj0.saturating_sub(qi1);
                            let s_gap = sj0.saturating_sub(si1);
                            if q_gap > max_gap_nt || s_gap > max_gap_nt {
                                continue;
                            }
                            let cand = dp_score[r - 1][i] + sj_score;
                            if cand > dp_score[r][j] {
                                dp_score[r][j] = cand;
                                dp_prev[r][j] = i;
                                // Allow small-gap intron linking up to 120 nt (~40 aa) on query
                                // and 450 nt (~150 aa, typical fungal intron) on subject!
                                dp_small[r][j] = dp_small[r - 1][i] && q_gap <= 120 && s_gap <= 450;
                                any = true;
                            }
                        }
                        if dp_score[r][j] > 0 {
                            let e_chain = calc_chain_evalue(
                                r + 1,
                                dp_score[r][j],
                                dp_small[r][j],
                                lambda,
                                k,
                                m_f,
                                s_eff,
                                db_scale,
                            );
                            if e_chain < best_e {
                                best_e = e_chain;
                                best_r = r;
                                best_end = j;
                            }
                        }
                    }
                    if !any {
                        break;
                    }
                }

                if best_end == usize::MAX {
                    break;
                }

                let mut chain = Vec::with_capacity(best_r + 1);
                let mut cur = best_end;
                let mut r = best_r;
                loop {
                    chain.push(cur);
                    if r == 0 {
                        break;
                    }
                    cur = dp_prev[r][cur];
                    r -= 1;
                }
                let min_member_e = chain
                    .iter()
                    .map(|&li| hsps[g[loc_idx[li]]].evalue)
                    .fold(f64::INFINITY, f64::min);
                if best_e < min_member_e * 0.999 {
                    let n_link = chain.len() as u32;
                    for &li in &chain {
                        used[li] = true;
                        hsps[g[loc_idx[li]]].evalue = best_e;
                        hsps[g[loc_idx[li]]].num_linked = n_link;
                    }
                } else {
                    break;
                }
            }
        }
    }

    hsps.retain(|h| h.evalue <= evalue_thresh);
}

#[allow(clippy::too_many_arguments)]
fn calc_chain_evalue(
    r: usize,
    sum_raw: i32,
    small_gap: bool,
    lambda: f64,
    k: f64,
    m_f: f64,
    s_eff: f64,
    db_scale: f64,
) -> f64 {
    let area0 = (k * m_f * s_eff).max(1e-300);
    let gap_area = if small_gap {
        // Small-gap linking region (gap_size 40 aa + overlap tolerance -> ~55 aa effective side)
        let g = 55.0_f64;
        (k * g.min(m_f) * g.min(s_eff)).max(1e-300)
    } else {
        area0
    };
    let s_norm = lambda * (sum_raw as f64) - area0.ln() - ((r - 1) as f64) * gap_area.ln();
    if s_norm <= 0.0 {
        return f64::INFINITY;
    }
    let denom_ln = if small_gap {
        ln_factorial(r - 1)
    } else {
        ln_factorial(r) + ln_factorial(r - 1)
    };
    let corr = (1.0 + ((r - 1) as f64) / s_norm).ln();
    let ln_p = -s_norm + ((r - 1) as f64) * s_norm.ln() + corr - denom_ln;
    let p = if ln_p > 0.0 { 1.0 } else { ln_p.exp() };
    let decay = 0.5_f64.powi(r as i32);
    (db_scale * p) / decay
}
