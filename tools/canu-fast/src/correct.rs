use std::collections::HashMap;

use crate::cli::SimdMode;
use crate::overlap::{pairwise_anchors_from_minimizers, parallel_map, Overlap};
use crate::seq::{extract_minimizers, revcomp, Minimizer, Read};
use crate::simd;

pub struct CorrectionStats {
    pub input_reads: usize,
    pub corrected_reads: usize,
    pub total_input_bp: u64,
    pub total_output_bp: u64,
    pub avg_partners: f64,
}

/// Anchored pileup consensus error correction over raw long reads.
pub fn correct_reads(
    reads: &[Read],
    overlaps: &[Overlap],
    is_nanopore: bool,
    max_partners: usize,
    threads: usize,
    simd_mode: SimdMode,
) -> (Vec<Read>, CorrectionStats) {
    let n = reads.len();
    let k = if is_nanopore { 12 } else { 13 };
    let w = 4;
    let total_input_bp: u64 = reads.iter().map(|r| r.len() as u64).sum();
    let max_partners = max_partners.min(20);

    // Precompute minimizers once per read in parallel (avoids O(partners) recomputation).
    let all_mins: Vec<Vec<Minimizer>> = parallel_map(n, threads, |i| {
        extract_minimizers(&reads[i].seq, k, w)
    });

    // Build symmetric adjacency lists of best partner overlaps per read.
    let mut adj: Vec<Vec<Overlap>> = vec![Vec::new(); n];
    for ovl in overlaps {
        adj[ovl.a as usize].push(*ovl);
        adj[ovl.b as usize].push(ovl.flipped());
    }
    for list in &mut adj {
        list.sort_unstable_by(|x, y| {
            y.num_anchors
                .cmp(&x.num_anchors)
                .then_with(|| y.overlap_len().cmp(&x.overlap_len()))
        });
        if list.len() > max_partners {
            list.truncate(max_partners);
        }
    }

    let total_partners: usize = adj.iter().map(|v| v.len()).sum();

    let corrected: Vec<Read> = parallel_map(n, threads, |i| {
        let a = &reads[i];
        let partners = &adj[i];
        if partners.is_empty() {
            return a.clone();
        }
        correct_single_read(a, &all_mins[i], reads, &all_mins, partners, k, simd_mode)
    });

    let total_output_bp: u64 = corrected.iter().map(|r| r.len() as u64).sum();
    let stats = CorrectionStats {
        input_reads: n,
        corrected_reads: corrected.len(),
        total_input_bp,
        total_output_bp,
        avg_partners: if n > 0 { total_partners as f64 / n as f64 } else { 0.0 },
    };
    (corrected, stats)
}

fn correct_single_read(
    a: &Read,
    a_mins: &[Minimizer],
    reads: &[Read],
    all_mins: &[Vec<Minimizer>],
    partners: &[Overlap],
    k: usize,
    simd_mode: SimdMode,
) -> Read {
    let alen = a.seq.len();
    let mut votes: Vec<[u16; 5]> = vec![[0u16; 5]; alen];
    let mut cov: Vec<u16> = vec![0u16; alen];
    for (j, &c) in a.seq.iter().enumerate() {
        if c < 4 {
            votes[j][c as usize] = 1;
            cov[j] = 1;
        }
    }

    let mut ins_map: HashMap<usize, Vec<Vec<u8>>> = HashMap::new();
    let mut dp_buf: Vec<i16> = Vec::with_capacity(225 * 225);
    let mut bt_buf: Vec<u8> = Vec::with_capacity(225 * 225);
    let mut rc_buf: Vec<u8>;

    for ovl in partners {
        let b_idx = ovl.b as usize;
        let b = &reads[b_idx];
        let anchors = pairwise_anchors_from_minimizers(
            a_mins,
            &all_mins[b_idx],
            b.seq.len(),
            ovl.same_strand,
            k,
            7,
        );
        if anchors.len() < 3 {
            continue;
        }
        let b_ori: &[u8] = if ovl.same_strand {
            &b.seq
        } else {
            rc_buf = revcomp(simd_mode, &b.seq);
            &rc_buf
        };

        for idx in 0..anchors.len() {
            let (pa, pb) = anchors[idx];
            for o in 0..k {
                if pa + o < alen && pb + o < b_ori.len() {
                    let cb = b_ori[pb + o];
                    if cb < 4 {
                        votes[pa + o][cb as usize] = votes[pa + o][cb as usize].saturating_add(1);
                        cov[pa + o] = cov[pa + o].saturating_add(1);
                    }
                }
            }
            if idx + 1 == anchors.len() {
                break;
            }
            let (na, nb) = anchors[idx + 1];
            let a_gap_start = pa + k;
            let b_gap_start = pb + k;
            if a_gap_start > na || b_gap_start > nb {
                continue;
            }
            let a_gap = &a.seq[a_gap_start..na];
            let b_gap = &b_ori[b_gap_start..nb];
            if a_gap.is_empty() && b_gap.is_empty() {
                continue;
            }
            if a_gap.len() == b_gap.len() {
                let m = simd::count_matches_u8(simd_mode, a_gap, b_gap);
                if m * 10 >= a_gap.len() * 7 || a_gap.len() > 260 {
                    for (o, &cb) in b_gap.iter().enumerate() {
                        if cb < 4 {
                            votes[a_gap_start + o][cb as usize] =
                                votes[a_gap_start + o][cb as usize].saturating_add(1);
                            cov[a_gap_start + o] = cov[a_gap_start + o].saturating_add(1);
                        }
                    }
                    continue;
                }
            }
            if a_gap.len() > 220 || b_gap.len() > 220 {
                continue;
            }
            align_gap_and_vote(
                a_gap_start,
                a_gap,
                b_gap,
                &mut votes,
                &mut cov,
                &mut ins_map,
                &mut dp_buf,
                &mut bt_buf,
            );
        }
    }

    let mut out = Vec::with_capacity(alen);
    for j in 0..alen {
        let v = votes[j];
        let mut best_base = 0usize;
        let mut best_cnt = v[0];
        for b in 1..5 {
            if v[b] > best_cnt {
                best_cnt = v[b];
                best_base = b;
            }
        }
        if best_base == 4 && cov[j] >= 3 && best_cnt * 2 > cov[j] {
            // drop base
        } else if best_base < 4 {
            out.push(best_base as u8);
        } else {
            out.push(a.seq[j]);
        }

        if let Some(ins_list) = ins_map.get(&j) {
            let need = (cov[j] as usize / 2).max(2);
            if ins_list.len() > need {
                if let Some(cons_ins) = majority_insertion(ins_list, need) {
                    out.extend_from_slice(&cons_ins);
                }
            }
        }
    }

    Read {
        id: a.id.clone(),
        seq: out,
    }
}

/// Small exact Needleman-Wunsch alignment for inter-anchor gaps (<= 220 bp) using reused buffers.
#[allow(clippy::too_many_arguments)]
fn align_gap_and_vote(
    a_offset: usize,
    a_gap: &[u8],
    b_gap: &[u8],
    votes: &mut [[u16; 5]],
    cov: &mut [u16],
    ins_map: &mut HashMap<usize, Vec<Vec<u8>>>,
    dp: &mut Vec<i16>,
    bt: &mut Vec<u8>,
) {
    let n = a_gap.len();
    let m = b_gap.len();
    if n == 0 {
        if a_offset > 0 && m > 0 && m <= 20 {
            ins_map.entry(a_offset - 1).or_default().push(b_gap.to_vec());
        }
        return;
    }
    if m == 0 {
        for j in 0..n {
            votes[a_offset + j][4] = votes[a_offset + j][4].saturating_add(1);
            cov[a_offset + j] = cov[a_offset + j].saturating_add(1);
        }
        return;
    }

    let stride = m + 1;
    let total = (n + 1) * stride;
    let band = ((n as isize - m as isize).unsigned_abs() + 14).min(n.max(m) + 1);
    dp.resize(total, -10000);
    bt.resize(total, 0);
    dp[0] = 0;
    bt[0] = 0;

    const MATCH: i16 = 2;
    const MISMATCH: i16 = -2;
    const GAP: i16 = -2;
    const NEG_INF: i16 = -10000;

    for i in 1..=n {
        if i <= band {
            dp[i * stride] = (i as i16) * GAP;
            bt[i * stride] = 1;
        } else {
            dp[i * stride] = NEG_INF;
        }
    }
    for j in 1..=m {
        if j <= band {
            dp[j] = (j as i16) * GAP;
            bt[j] = 2;
        } else {
            dp[j] = NEG_INF;
        }
    }

    for i in 1..=n {
        let ai = a_gap[i - 1];
        let row = i * stride;
        let prev = (i - 1) * stride;
        let j_lo = i.saturating_sub(band).max(1);
        let j_hi = (i + band).min(m);
        if j_lo > 1 {
            dp[row + j_lo - 1] = NEG_INF;
        }
        if j_hi < m {
            dp[row + j_hi + 1] = NEG_INF;
        }
        for j in j_lo..=j_hi {
            let sub = if ai == b_gap[j - 1] { MATCH } else { MISMATCH };
            let d = if j > i.saturating_sub(band + 1) && j <= i + band {
                dp[prev + j - 1] + sub
            } else {
                NEG_INF
            };
            let u = if j <= (i - 1) + band {
                dp[prev + j] + GAP
            } else {
                NEG_INF
            };
            let l = if j > j_lo {
                dp[row + j - 1] + GAP
            } else if j == 1 && i <= band {
                dp[row] + GAP
            } else {
                NEG_INF
            };
            if d >= u && d >= l {
                dp[row + j] = d;
                bt[row + j] = 0;
            } else if u >= l {
                dp[row + j] = u;
                bt[row + j] = 1;
            } else {
                dp[row + j] = l;
                bt[row + j] = 2;
            }
        }
    }

    // Traceback
    let mut i = n;
    let mut j = m;
    let mut cur_ins: Vec<u8> = Vec::new();
    while i > 0 || j > 0 {
        let dir = bt[i * stride + j];
        match dir {
            0 => {
                if !cur_ins.is_empty() && i > 0 {
                    cur_ins.reverse();
                    if cur_ins.len() <= 20 {
                        ins_map
                            .entry(a_offset + i - 1)
                            .or_default()
                            .push(std::mem::take(&mut cur_ins));
                    } else {
                        cur_ins.clear();
                    }
                }
                let cb = b_gap[j - 1];
                if cb < 4 {
                    votes[a_offset + i - 1][cb as usize] =
                        votes[a_offset + i - 1][cb as usize].saturating_add(1);
                    cov[a_offset + i - 1] = cov[a_offset + i - 1].saturating_add(1);
                }
                i -= 1;
                j -= 1;
            }
            1 => {
                if !cur_ins.is_empty() && i > 0 {
                    cur_ins.reverse();
                    if cur_ins.len() <= 20 {
                        ins_map
                            .entry(a_offset + i - 1)
                            .or_default()
                            .push(std::mem::take(&mut cur_ins));
                    } else {
                        cur_ins.clear();
                    }
                }
                votes[a_offset + i - 1][4] = votes[a_offset + i - 1][4].saturating_add(1);
                cov[a_offset + i - 1] = cov[a_offset + i - 1].saturating_add(1);
                i -= 1;
            }
            _ => {
                cur_ins.push(b_gap[j - 1]);
                j -= 1;
            }
        }
    }
    if !cur_ins.is_empty() && a_offset > 0 && cur_ins.len() <= 20 {
        cur_ins.reverse();
        ins_map.entry(a_offset - 1).or_default().push(cur_ins);
    }
}

fn majority_insertion(ins_list: &[Vec<u8>], min_support: usize) -> Option<Vec<u8>> {
    let mut counts: HashMap<&[u8], usize> = HashMap::new();
    let mut best: Option<(&[u8], usize)> = None;
    for ins in ins_list {
        let c = counts.entry(ins.as_slice()).or_insert(0);
        *c += 1;
        if best.map_or(true, |(_, bc)| *c > bc) {
            best = Some((ins.as_slice(), *c));
        }
    }
    best.and_then(|(s, c)| {
        if c > min_support {
            Some(s.to_vec())
        } else {
            None
        }
    })
}
