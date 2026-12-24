use std::collections::{BTreeMap, HashMap};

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
    let k = if is_nanopore { 12 } else { 13 };
    let w = 4;
    let max_partners = max_partners.clamp(8, 32);
    polish_with_params(reads, reads, overlaps, k, w, 7, max_partners, 280, true, threads, simd_mode)
}

/// Second-pass refinement over already-corrected reads using tighter anchors.
pub fn refine_reads(
    reads: &[Read],
    overlaps: &[Overlap],
    max_partners: usize,
    threads: usize,
    simd_mode: SimdMode,
) -> (Vec<Read>, CorrectionStats) {
    let max_partners = max_partners.clamp(8, 32);
    polish_with_params(reads, reads, overlaps, 15, 5, 6, max_partners, 220, true, threads, simd_mode)
}

/// Polish assembled contigs by aligning reads (`ovl.b`) onto targets (`ovl.a`).
pub fn polish_contigs(
    contigs: &[Read],
    reads: &[Read],
    overlaps: &[Overlap],
    threads: usize,
    simd_mode: SimdMode,
) -> (Vec<Read>, CorrectionStats) {
    polish_with_params(contigs, reads, overlaps, 15, 5, 6, 400, 220, false, threads, simd_mode)
}

#[allow(clippy::too_many_arguments)]
fn polish_with_params(
    targets: &[Read],
    partners_pool: &[Read],
    overlaps: &[Overlap],
    k: usize,
    w: usize,
    diag_bin_shift: i32,
    max_partners: usize,
    max_gap: usize,
    symmetric: bool,
    threads: usize,
    simd_mode: SimdMode,
) -> (Vec<Read>, CorrectionStats) {
    let nt = targets.len();
    let np = partners_pool.len();
    let total_input_bp: u64 = targets.iter().map(|r| r.len() as u64).sum();

    let t_mins: Vec<Vec<Minimizer>> = parallel_map(nt, threads, |i| {
        extract_minimizers(&targets[i].seq, k, w)
    });
    let p_mins: Vec<Vec<Minimizer>> = if symmetric {
        Vec::new()
    } else {
        parallel_map(np, threads, |i| {
            extract_minimizers(&partners_pool[i].seq, k, w)
        })
    };
    let p_mins_ref = if symmetric { &t_mins } else { &p_mins };

    let mut adj: Vec<Vec<Overlap>> = vec![Vec::new(); nt];
    for ovl in overlaps {
        let a = ovl.a as usize;
        let b = ovl.b as usize;
        if a < nt && b < np {
            adj[a].push(*ovl);
        }
        if symmetric && b < nt && a < np {
            adj[b].push(ovl.flipped());
        }
    }
    for list in &mut adj {
        list.sort_unstable_by(|x, y| {
            y.num_anchors
                .cmp(&x.num_anchors)
                .then_with(|| y.overlap_len().cmp(&x.overlap_len()))
                .then_with(|| x.b.cmp(&y.b))
                .then_with(|| x.same_strand.cmp(&y.same_strand))
        });
        if list.len() > max_partners {
            list.truncate(max_partners);
        }
    }

    let total_partners: usize = adj.iter().map(|v| v.len()).sum();

    let corrected: Vec<Read> = parallel_map(nt, threads, |i| {
        let a = &targets[i];
        let partners = &adj[i];
        if partners.is_empty() {
            return a.clone();
        }
        polish_single_target(
            a,
            &t_mins[i],
            partners_pool,
            p_mins_ref,
            partners,
            k,
            diag_bin_shift,
            max_gap,
            simd_mode,
        )
    });

    let total_output_bp: u64 = corrected.iter().map(|r| r.len() as u64).sum();
    let stats = CorrectionStats {
        input_reads: nt,
        corrected_reads: corrected.len(),
        total_input_bp,
        total_output_bp,
        avg_partners: if nt > 0 {
            total_partners as f64 / nt as f64
        } else {
            0.0
        },
    };
    (corrected, stats)
}

#[allow(clippy::too_many_arguments)]
fn polish_single_target(
    a: &Read,
    a_mins: &[Minimizer],
    reads: &[Read],
    all_mins: &[Vec<Minimizer>],
    partners: &[Overlap],
    k: usize,
    diag_bin_shift: i32,
    max_gap: usize,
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
    let cap = (max_gap + 5) * (max_gap + 5);
    let mut dp_buf: Vec<i16> = Vec::with_capacity(cap.min(285 * 285));
    let mut bt_buf: Vec<u8> = Vec::with_capacity(cap.min(285 * 285));
    let mut ops_buf: Vec<(u8, usize, u8)> = Vec::with_capacity(max_gap * 2 + 32);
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
            diag_bin_shift,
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

        // Left end extension before first anchor (helps read starts).
        let (first_pa, first_pb) = anchors[0];
        if first_pa > 0 && first_pb > 0 {
            let ext = first_pa.min(first_pb).min(max_gap);
            if ext > 0 {
                let a_start = first_pa - ext;
                let b_start = first_pb - ext;
                align_gap_and_vote(
                    a_start,
                    &a.seq[a_start..first_pa],
                    &b_ori[b_start..first_pb],
                    &mut votes,
                    &mut cov,
                    &mut ins_map,
                    &mut dp_buf,
                    &mut bt_buf,
                    &mut ops_buf,
                );
            }
        }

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
                if m * 10 >= a_gap.len() * 9 || a_gap.len() > max_gap {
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
            if a_gap.len() > max_gap || b_gap.len() > max_gap {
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
                &mut ops_buf,
            );
        }

        // Right end extension after last anchor (helps read ends).
        let (last_pa, last_pb) = *anchors.last().unwrap();
        let a_tail = last_pa + k;
        let b_tail = last_pb + k;
        if a_tail < alen && b_tail < b_ori.len() {
            let ext = (alen - a_tail).min(b_ori.len() - b_tail).min(max_gap);
            if ext > 0 {
                align_gap_and_vote(
                    a_tail,
                    &a.seq[a_tail..a_tail + ext],
                    &b_ori[b_tail..b_tail + ext],
                    &mut votes,
                    &mut cov,
                    &mut ins_map,
                    &mut dp_buf,
                    &mut bt_buf,
                    &mut ops_buf,
                );
            }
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
        let drop_base = best_base == 4 && cov[j] >= 3 && best_cnt * 2 > cov[j];
        if !drop_base {
            if best_base < 4 {
                out.push(best_base as u8);
            } else {
                out.push(a.seq[j]);
            }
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

/// Banded Needleman-Wunsch alignment for inter-anchor gaps with exact
/// left-alignment normalization so homopolymer indels vote on the same column.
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
    ops: &mut Vec<(u8, usize, u8)>,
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
    let band = ((n as isize - m as isize).unsigned_abs() + 16).min(n.max(m) + 1);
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

    // Traceback into ops: (kind: 0=match/sub, 1=del, 2=ins, a_idx, b_base).
    ops.clear();
    let mut i = n;
    let mut j = m;
    while i > 0 || j > 0 {
        let dir = bt[i * stride + j];
        match dir {
            0 => {
                ops.push((0, i - 1, b_gap[j - 1]));
                i -= 1;
                j -= 1;
            }
            1 => {
                ops.push((1, i - 1, 4));
                i -= 1;
            }
            _ => {
                ops.push((2, i, b_gap[j - 1]));
                j -= 1;
            }
        }
    }
    ops.reverse();

    // Left-normalize single-base and homopolymer indel runs so every partner
    // read votes on the exact leftmost column of each homopolymer/repeat.
    let len = ops.len();
    let mut p = 0;
    while p < len {
        let kind = ops[p].0;
        if kind == 0 {
            p += 1;
            continue;
        }
        let mut q = p + 1;
        while q < len && ops[q].0 == kind {
            q += 1;
        }
        if kind == 2 {
            // Shift insertion run left while preceding match equals last inserted base.
            let mut s = p;
            let mut e = q;
            while s > 0 && ops[s - 1].0 == 0 {
                let prev_a = ops[s - 1].1;
                let prev_b = ops[s - 1].2;
                let last_ins_b = ops[e - 1].2;
                if prev_b == a_gap[prev_a] && prev_b == last_ins_b {
                    // Rotate: [M(prev_a, b), I(..., b)] -> [I(b, ...), M(prev_a, b)]
                    let new_a_pos = prev_a;
                    for t in (s..e).rev() {
                        ops[t].2 = ops[t - 1].2;
                        ops[t].1 = new_a_pos;
                    }
                    ops[s - 1] = (2, new_a_pos, last_ins_b);
                    ops[e - 1] = (0, new_a_pos, last_ins_b);
                    s -= 1;
                    e -= 1;
                } else {
                    break;
                }
            }
            p = q;
        } else {
            // Shift deletion run left while preceding match equals last deleted ref base.
            let mut s = p;
            let mut e = q;
            while s > 0 && ops[s - 1].0 == 0 {
                let prev_a = ops[s - 1].1;
                let prev_b = ops[s - 1].2;
                let last_del_a = ops[e - 1].1;
                let del_base = a_gap[last_del_a];
                if prev_b == a_gap[prev_a] && prev_b == del_base {
                    ops[s - 1] = (1, prev_a, 4);
                    ops[e - 1] = (0, last_del_a, del_base);
                    s -= 1;
                    e -= 1;
                } else {
                    break;
                }
            }
            p = q;
        }
    }

    // Emit votes from left-normalized ops.
    let mut cur_ins: Vec<u8> = Vec::new();
    let mut ins_anchor: Option<usize> = None;
    let flush_ins = |cur: &mut Vec<u8>, anchor: &mut Option<usize>, imap: &mut HashMap<usize, Vec<Vec<u8>>>| {
        if !cur.is_empty() {
            if cur.len() <= 20 {
                if let Some(pos) = *anchor {
                    imap.entry(pos).or_default().push(std::mem::take(cur));
                } else {
                    cur.clear();
                }
            } else {
                cur.clear();
            }
        }
        *anchor = None;
    };

    for &(kind, ai, bb) in ops.iter() {
        match kind {
            0 => {
                flush_ins(&mut cur_ins, &mut ins_anchor, ins_map);
                if bb < 4 {
                    votes[a_offset + ai][bb as usize] =
                        votes[a_offset + ai][bb as usize].saturating_add(1);
                    cov[a_offset + ai] = cov[a_offset + ai].saturating_add(1);
                }
            }
            1 => {
                flush_ins(&mut cur_ins, &mut ins_anchor, ins_map);
                votes[a_offset + ai][4] = votes[a_offset + ai][4].saturating_add(1);
                cov[a_offset + ai] = cov[a_offset + ai].saturating_add(1);
            }
            _ => {
                if cur_ins.is_empty() {
                    let abs_pos = a_offset + ai;
                    ins_anchor = if abs_pos > 0 { Some(abs_pos - 1) } else { None };
                }
                cur_ins.push(bb);
            }
        }
    }
    flush_ins(&mut cur_ins, &mut ins_anchor, ins_map);
}

/// Deterministic majority insertion vote using BTreeMap and canonical tie-break:
/// higher count wins; ties break by shorter length then A < C < G < T lexicographically.
fn majority_insertion(ins_list: &[Vec<u8>], min_support: usize) -> Option<Vec<u8>> {
    let mut counts: BTreeMap<&[u8], usize> = BTreeMap::new();
    for ins in ins_list {
        *counts.entry(ins.as_slice()).or_insert(0) += 1;
    }
    let mut best: Option<(&[u8], usize)> = None;
    for (seq, cnt) in counts {
        let better = match best {
            None => true,
            Some((bseq, bcnt)) => {
                cnt > bcnt
                    || (cnt == bcnt
                        && (seq.len() < bseq.len() || (seq.len() == bseq.len() && seq < bseq)))
            }
        };
        if better {
            best = Some((seq, cnt));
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
