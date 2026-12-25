//! Deterministic progressive label propagation, bin filtering, and lost/small contig recruitment.

use crate::graph::{abd_weight, CsrGraph};
use crate::io::effective_sample_var;
use crate::simd::mb2_score_pair_ref;
use crate::tnf::{clamped_inv_len, TNF_DIM, TNF_PAD, TNF_SCALE};
use std::collections::HashMap;

struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        let s = if seed != 0 {
            seed
        } else {
            0x4D42_3246_5354_0001u64
        };
        Self { state: s }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn shuffle(&mut self, slice: &mut [u32]) {
        let n = slice.len();
        if n <= 1 {
            return;
        }
        for i in (1..n).rev() {
            let j = (self.next_u64() as usize) % (i + 1);
            slice.swap(i, j);
        }
    }
}

/// Progressive thresholded label propagation on the symmetric weighted CSR graph.
/// Returns 1-based raw cluster label per large contig (0 if isolated).
pub fn run_progressive_lpa(
    graph: &CsrGraph,
    contig_lens: &[usize],
    min_s: f32,
    seed: u64,
) -> Vec<u32> {
    let n = graph.n_nodes;
    if n == 0 {
        return Vec::new();
    }

    let mut labels: Vec<u32> = (0..n).map(|i| (i as u32) + 1).collect();
    let node_weight: Vec<f64> = contig_lens
        .iter()
        .map(|&l| (l.max(1000) as f64).sqrt())
        .collect();

    // Precompute cubic-scaled edge weights (amplifies high-confidence intra-species cores over borderline bridges)
    let edge_vote_base: Vec<f64> = graph
        .weight_u32
        .iter()
        .map(|&w| {
            let p = (w as f64) * 1.0e-6;
            p * p * p
        })
        .collect();

    // Progressive threshold schedule from high-confidence cores down to min_s
    let min_u32 = (min_s * 10000.0 + 0.5) as u32;
    let mut thresholds: Vec<u32> = Vec::new();
    for pct in [96u32, 92, 88, 84, 80, 75, 70, 65] {
        let thr = pct * 10000;
        if thr > min_u32 {
            thresholds.push(thr);
        }
    }
    thresholds.push(min_u32);

    let mut rng = SplitMix64::new(seed);
    let mut order: Vec<u32> = (0..n as u32).collect();
    let mut votes: Vec<(u32, f64)> = Vec::with_capacity(256);

    for &thr in &thresholds {
        // Active nodes with >= 1 edge >= thr
        let max_iters = 40usize;
        for _iter in 0..max_iters {
            rng.shuffle(&mut order);
            let mut changed = 0usize;

            for &u_u32 in &order {
                let u = u_u32 as usize;
                let start = graph.row_ptr[u];
                let end = graph.row_ptr[u + 1];
                if start == end {
                    continue;
                }

                // Fast path: check if all neighbors with weight >= thr share one label.
                // When true (dominant state after iteration 0), skip pushing and sorting votes.
                let mut first_lbl = 0u32;
                let mut all_same = true;
                let mut saw_any = false;
                for idx in start..end {
                    if graph.weight_u32[idx] < thr {
                        continue;
                    }
                    let v = graph.col_idx[idx] as usize;
                    let lbl = labels[v];
                    if !saw_any {
                        first_lbl = lbl;
                        saw_any = true;
                    } else if lbl != first_lbl {
                        all_same = false;
                        break;
                    }
                }
                if !saw_any {
                    continue;
                }
                if all_same {
                    if first_lbl != labels[u] {
                        labels[u] = first_lbl;
                        changed += 1;
                    }
                    continue;
                }

                votes.clear();
                for (idx, &evb) in edge_vote_base.iter().enumerate().take(end).skip(start) {
                    if graph.weight_u32[idx] < thr {
                        continue;
                    }
                    let v = graph.col_idx[idx] as usize;
                    let lbl = labels[v];
                    let w = evb * node_weight[v];
                    votes.push((lbl, w));
                }

                // Deterministic aggregation: sort by label ID, sum weights per label
                votes.sort_unstable_by_key(|&(lbl, _)| lbl);

                let cur_lbl = labels[u];
                let mut best_lbl = cur_lbl;
                let mut best_vote = -1.0f64;

                let mut k = 0usize;
                while k < votes.len() {
                    let lbl = votes[k].0;
                    let mut sum = 0.0f64;
                    while k < votes.len() && votes[k].0 == lbl {
                        sum += votes[k].1;
                        k += 1;
                    }
                    if sum > best_vote + 1.0e-12
                        || ((sum - best_vote).abs() <= 1.0e-12
                            && (lbl == cur_lbl || (best_lbl != cur_lbl && lbl < best_lbl)))
                    {
                        best_vote = sum;
                        best_lbl = lbl;
                    }
                }

                if best_lbl != cur_lbl {
                    labels[u] = best_lbl;
                    changed += 1;
                }
            }

            if changed == 0 {
                break;
            }
        }
    }

    labels
}

#[derive(Debug, Clone)]
pub struct BinCentroid {
    pub tnf_q14: [i16; TNF_PAD],
    pub inv_len: f32,
    pub abd_mean: Vec<f32>,
    pub abd_var: Vec<f32>,
}

/// Filter bins by min_cls_size (bp), sort deterministically (descending by total bp, tie-break by smallest first contig),
/// and renumber surviving bins to 1..=K. Returns (large_bin_assignment, num_bins).
pub fn filter_and_number_bins(
    raw_labels: &[u32],
    large_lens: &[usize],
    min_cls_size: usize,
) -> (Vec<usize>, usize) {
    let mut by_lbl: HashMap<u32, (usize, usize, Vec<usize>)> = HashMap::new();
    for (i, &lbl) in raw_labels.iter().enumerate() {
        if lbl == 0 {
            continue;
        }
        let entry = by_lbl.entry(lbl).or_insert((0, i, Vec::new()));
        entry.0 += large_lens[i];
        entry.1 = entry.1.min(i);
        entry.2.push(i);
    }

    let mut survivors: Vec<(usize, usize, Vec<usize>)> = by_lbl
        .into_values()
        .filter(|(tot_bp, _, _)| *tot_bp >= min_cls_size)
        .collect();

    // Deterministic sort: descending total bp, tie-break ascending smallest contig index
    survivors.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));

    let mut bin_of = vec![0usize; raw_labels.len()];
    for (rank, (_, _, members)) in survivors.iter().enumerate() {
        let bin_id = rank + 1;
        for &i in members {
            bin_of[i] = bin_id;
        }
    }
    (bin_of, survivors.len())
}

fn build_bin_centroids(
    num_bins: usize,
    large_bin: &[usize],
    large_lens: &[usize],
    large_tnf_f32: &[f32],
    large_abd_mean: &[f32],
    large_abd_var: &[f32],
    n_samples: usize,
) -> Vec<BinCentroid> {
    let mut centroids = Vec::with_capacity(num_bins);

    for bin_id in 1..=num_bins {
        let mut tnf_acc = [0.0f64; TNF_DIM];
        let mut tot_len = 0.0f64;
        let mut mean_acc = vec![0.0f64; n_samples];
        let mut var_acc = vec![0.0f64; n_samples];
        let mut m2_acc = vec![0.0f64; n_samples];

        for (i, &b) in large_bin.iter().enumerate() {
            if b != bin_id {
                continue;
            }
            let w = large_lens[i] as f64;
            tot_len += w;
            let t_sl = &large_tnf_f32[i * TNF_DIM..(i + 1) * TNF_DIM];
            for k in 0..TNF_DIM {
                tnf_acc[k] += w * (t_sl[k] as f64);
            }
            if n_samples > 0 {
                let off = i * n_samples;
                for s in 0..n_samples {
                    let m = large_abd_mean[off + s] as f64;
                    let v = large_abd_var[off + s] as f64;
                    mean_acc[s] += w * m;
                    var_acc[s] += w * v;
                    m2_acc[s] += w * m * m;
                }
            }
        }

        let mut tnf_q14 = [0i16; TNF_PAD];
        let mut norm_sq = 0.0f64;
        for &ta in tnf_acc.iter().take(TNF_DIM) {
            norm_sq += ta * ta;
        }
        let inv_norm = if norm_sq > 0.0 { 1.0 / norm_sq.sqrt() } else { 0.0 };
        for k in 0..TNF_DIM {
            let v = (tnf_acc[k] * inv_norm) as f32;
            let q = (v * TNF_SCALE + 0.5).floor() as i32;
            tnf_q14[k] = q.clamp(-14000, 14000) as i16;
        }

        let mut abd_mean = vec![0.0f32; n_samples];
        let mut abd_var = vec![0.0f32; n_samples];
        if n_samples > 0 && tot_len > 0.0 {
            let inv_l = 1.0 / tot_len;
            for s in 0..n_samples {
                let mu = (mean_acc[s] * inv_l) as f32;
                let avg_v = (var_acc[s] * inv_l) as f32;
                let between_v = ((m2_acc[s] * inv_l) - (mu as f64) * (mu as f64)).max(0.0) as f32;
                abd_mean[s] = mu;
                abd_var[s] = effective_sample_var(mu, avg_v.max(between_v));
            }
        }

        centroids.push(BinCentroid {
            tnf_q14,
            inv_len: clamped_inv_len(50_000),
            abd_mean,
            abd_var,
        });
    }

    centroids
}

/// Recruit unbinned (lost) large contigs and small contigs (1000..minContig) into surviving bins.
#[allow(clippy::too_many_arguments)]
pub fn recruit_lost_and_small(
    num_bins: usize,
    large_bin: &mut [usize],
    large_lens: &[usize],
    large_tnf_q14: &[i16],
    large_tnf_f32: &[f32],
    large_abd_mean: &[f32],
    large_abd_var: &[f32],
    small_lens: &[usize],
    small_tnf_q14: &[i16],
    small_abd_mean: &[f32],
    small_abd_var: &[f32],
    n_samples: usize,
    min_s: f32,
    min_cv: f32,
) -> Vec<usize> {
    let mut small_bin = vec![0usize; small_lens.len()];
    if num_bins == 0 {
        return small_bin;
    }

    let centroids = build_bin_centroids(
        num_bins,
        large_bin,
        large_lens,
        large_tnf_f32,
        large_abd_mean,
        large_abd_var,
        n_samples,
    );

    let w_abd = abd_weight(n_samples);
    let lost_min_score = ((min_s.max(70.0)) * 10000.0 + 0.5) as u32;
    let small_min_score = ((min_s.max(78.0)) * 10000.0 + 0.5) as u32;

    let score_against_centroids = |tnf_q: &[i16],
                                   inv_l: f32,
                                   mean_sl: &[f32],
                                   var_sl: &[f32],
                                   min_thr: u32,
                                   margin: u32|
     -> usize {
        let mut best_bin = 0usize;
        let mut best_sc = 0u32;
        let mut second_sc = 0u32;

        let mp = if mean_sl.is_empty() {
            std::ptr::null()
        } else {
            mean_sl.as_ptr()
        };
        let vp = if var_sl.is_empty() {
            std::ptr::null()
        } else {
            var_sl.as_ptr()
        };

        for (b_idx, cen) in centroids.iter().enumerate() {
            let cmp = if cen.abd_mean.is_empty() {
                std::ptr::null()
            } else {
                cen.abd_mean.as_ptr()
            };
            let cvp = if cen.abd_var.is_empty() {
                std::ptr::null()
            } else {
                cen.abd_var.as_ptr()
            };
            let mut p_tnf = 0.0f32;
            let mut p_abd = 0.0f32;
            let mut sc = 0u32;
            unsafe {
                mb2_score_pair_ref(
                    tnf_q.as_ptr(),
                    cen.tnf_q14.as_ptr(),
                    inv_l,
                    cen.inv_len,
                    mp,
                    vp,
                    cmp,
                    cvp,
                    n_samples as u32,
                    min_cv,
                    w_abd,
                    &mut p_tnf,
                    &mut p_abd,
                    &mut sc,
                );
            }
            if sc > best_sc {
                second_sc = best_sc;
                best_sc = sc;
                best_bin = b_idx + 1;
            } else if sc > second_sc {
                second_sc = sc;
            }
        }

        if best_bin > 0 && best_sc >= min_thr && (second_sc == 0 || best_sc >= second_sc + margin) {
            best_bin
        } else {
            0
        }
    };

    // 1. Recruit lost large contigs
    for i in 0..large_bin.len() {
        if large_bin[i] != 0 {
            continue;
        }
        let tnf_sl = &large_tnf_q14[i * TNF_PAD..(i + 1) * TNF_PAD];
        let (m_sl, v_sl) = if n_samples > 0 {
            (
                &large_abd_mean[i * n_samples..(i + 1) * n_samples],
                &large_abd_var[i * n_samples..(i + 1) * n_samples],
            )
        } else {
            (&[][..], &[][..])
        };
        large_bin[i] = score_against_centroids(
            tnf_sl,
            clamped_inv_len(large_lens[i]),
            m_sl,
            v_sl,
            lost_min_score,
            40_000,
        );
    }

    // 2. Recruit small contigs (1000..minContig)
    for i in 0..small_lens.len() {
        let tnf_sl = &small_tnf_q14[i * TNF_PAD..(i + 1) * TNF_PAD];
        let (m_sl, v_sl) = if n_samples > 0 {
            (
                &small_abd_mean[i * n_samples..(i + 1) * n_samples],
                &small_abd_var[i * n_samples..(i + 1) * n_samples],
            )
        } else {
            (&[][..], &[][..])
        };
        small_bin[i] = score_against_centroids(
            tnf_sl,
            clamped_inv_len(small_lens[i]),
            m_sl,
            v_sl,
            small_min_score,
            60_000,
        );
    }

    small_bin
}
