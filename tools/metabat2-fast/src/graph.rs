//! Tiled CPU / GPU k-NN graph construction, adaptive pTNF calibration, and symmetric CSR graph.

use crate::gpu::GpuBackend;
use crate::simd::{run_knn_rows, ActiveSimd, Mb2GraphParams};

#[derive(Debug, Clone)]
pub struct CsrGraph {
    pub n_nodes: usize,
    pub row_ptr: Vec<usize>,
    pub col_idx: Vec<u32>,
    /// Edge score in [0, 1_000_000] (percent * 10000)
    pub weight_u32: Vec<u32>,
    /// Calibrated or user-specified pTNF in percent (0..100)
    pub p_tnf_pct: f32,
    pub n_undirected_edges: usize,
}

/// Adaptive abundance weight matching csrc/mb2_math.h::mb2_abd_weight.
#[inline]
pub fn abd_weight(n_samples: usize) -> f32 {
    if n_samples == 0 {
        0.0
    } else {
        let m = n_samples as f32;
        (m / (m + 1.5)).min(0.75)
    }
}

/// Compute tight safe TNF prefilter probability:
/// Since P_comp = P_TNF^(1-w) * P_ABD^w and P_ABD <= 1.0,
/// P_comp >= minS/100 implies P_TNF >= (minS/100)^(1/(1-w)).
fn compute_prefilter_p_tnf(min_s: f32, w_abd: f32, min_p_tnf_user: f32) -> f32 {
    let min_p = (min_s / 100.0).clamp(0.01, 0.99);
    let from_comp = if w_abd <= 0.0 {
        min_p
    } else {
        min_p.powf(1.0 / (1.0 - w_abd))
    };
    from_comp.max(min_p_tnf_user).clamp(0.001, 0.999)
}

#[allow(clippy::too_many_arguments)]
pub fn build_knn_csr(
    tnf_q14: &[i16],
    inv_len: &[f32],
    abd_mean: &[f32],
    abd_var: &[f32],
    n_contigs: usize,
    n_samples: usize,
    max_edges: usize,
    min_s: f32,
    max_p: f32,
    p_tnf_opt: f32,
    min_cv: f32,
    num_threads: usize,
    simd: ActiveSimd,
    gpu: Option<&GpuBackend>,
) -> Result<CsrGraph, String> {
    if n_contigs <= 1 {
        return Ok(CsrGraph {
            n_nodes: n_contigs,
            row_ptr: vec![0; n_contigs + 1],
            col_idx: Vec::new(),
            weight_u32: Vec::new(),
            p_tnf_pct: 0.0,
            n_undirected_edges: 0,
        });
    }

    let w_abd = abd_weight(n_samples);
    let min_p_tnf_user = if p_tnf_opt > 0.0 {
        if p_tnf_opt > 1.0 {
            (p_tnf_opt / 100.0).clamp(0.0, 0.9999)
        } else {
            p_tnf_opt.clamp(0.0, 0.9999)
        }
    } else {
        0.0
    };
    let min_score_u32 = (min_s * 10000.0 + 0.5) as u32;
    let min_p_tnf_prefilter = compute_prefilter_p_tnf(min_s, w_abd, min_p_tnf_user);

    let params = Mb2GraphParams {
        n_contigs: n_contigs as u32,
        n_samples: n_samples as u32,
        max_edges: max_edges as u32,
        min_score_u32,
        min_p_tnf_user,
        min_p_tnf_prefilter,
        min_cv,
        w_abd,
    };

    let mut out_nbr = vec![0u32; n_contigs * max_edges];
    let mut out_score = vec![0u32; n_contigs * max_edges];
    let mut out_ptnf = vec![0u16; n_contigs * max_edges];
    let mut out_deg = vec![0u32; n_contigs];
    let mut out_best_tnf = vec![0u16; n_contigs];

    if let Some(gpu_be) = gpu {
        gpu_be.build_knn(
            tnf_q14,
            inv_len,
            abd_mean,
            abd_var,
            &params,
            &mut out_nbr,
            &mut out_score,
            &mut out_ptnf,
            &mut out_deg,
            &mut out_best_tnf,
        )?;
    } else {
        let threads = num_threads.max(1).min(n_contigs);
        if threads <= 1 || n_contigs < 64 {
            run_knn_rows(
                simd,
                tnf_q14,
                inv_len,
                abd_mean,
                abd_var,
                &params,
                0,
                n_contigs as u32,
                &mut out_nbr,
                &mut out_score,
                &mut out_ptnf,
                &mut out_deg,
                &mut out_best_tnf,
            );
        } else {
            // Divide into modest row blocks (multiple of 4 for 4x4 SIMD tiling) so load balances smoothly
            // without any spin-barriers (uses std::sync::atomic work queue via std::thread::scope).
            let chunk = ((n_contigs + threads - 1) / threads).max(4);
            let chunk_aligned = (chunk + 3) & !3;

            std::thread::scope(|s| {
                let mut nbr_rem = out_nbr.as_mut_slice();
                let mut sc_rem = out_score.as_mut_slice();
                let mut pt_rem = out_ptnf.as_mut_slice();
                let mut deg_rem = out_deg.as_mut_slice();
                let mut best_rem = out_best_tnf.as_mut_slice();
                let mut row = 0usize;

                while row < n_contigs {
                    let take = (n_contigs - row).min(chunk_aligned);
                    let (nbr_sl, nbr_nx) = nbr_rem.split_at_mut(take * max_edges);
                    let (sc_sl, sc_nx) = sc_rem.split_at_mut(take * max_edges);
                    let (pt_sl, pt_nx) = pt_rem.split_at_mut(take * max_edges);
                    let (deg_sl, deg_nx) = deg_rem.split_at_mut(take);
                    let (best_sl, best_nx) = best_rem.split_at_mut(take);
                    nbr_rem = nbr_nx;
                    sc_rem = sc_nx;
                    pt_rem = pt_nx;
                    deg_rem = deg_nx;
                    best_rem = best_nx;

                    let r_start = row as u32;
                    let r_end = (row + take) as u32;
                    let p_copy = params;

                    s.spawn(move || {
                        run_knn_rows(
                            simd,
                            tnf_q14,
                            inv_len,
                            abd_mean,
                            abd_var,
                            &p_copy,
                            r_start,
                            r_end,
                            nbr_sl,
                            sc_sl,
                            pt_sl,
                            deg_sl,
                            best_sl,
                        );
                    });
                    row += take;
                }
            });
        }
    }

    // Calibrate pTNF from best_tnf_u16 percentile (for reporting & optional TNF-only gating)
    let mut best_sorted = out_best_tnf.clone();
    best_sorted.sort_unstable_by(|a, b| b.cmp(a));
    let target_idx = (((n_contigs as f64) * (max_p as f64 / 100.0)).ceil() as usize)
        .clamp(1, n_contigs)
        - 1;
    let p_tnf_auto = (best_sorted[target_idx] as f32) / 65535.0;
    let p_tnf_pct = if min_p_tnf_user > 0.0 {
        min_p_tnf_user * 100.0
    } else {
        p_tnf_auto * 100.0
    };

    // Determine effective TNF edge gate:
    // - If user supplied explicit --pTNF, it was already enforced in the kernel.
    // - If --pTNF == 0 and TNF-only mode (n_samples == 0), apply a mild adaptive floor so
    //   high-density TNF graphs retain clean species separation while keeping maxP% connected.
    // - In multi-sample abundance mode, geometric composite score already gates both TNF & ABD.
    let eff_ptnf_u16: u16 = if min_p_tnf_user > 0.0 {
        0
    } else if n_samples == 0 {
        let thr = (p_tnf_auto * 0.90).clamp(min_s / 100.0, 0.96);
        (thr * 65535.0 + 0.5) as u16
    } else {
        0
    };

    // Fast two-pass bucketed CSR symmetrization (parallel per-row sort + in-place dedup,
    // avoiding a giant single-threaded O(E log E) global sort and cutting peak RAM).
    let mut raw_deg = vec![0usize; n_contigs];
    for i in 0..n_contigs {
        let deg = out_deg[i] as usize;
        let base = i * max_edges;
        for k in 0..deg {
            if out_ptnf[base + k] < eff_ptnf_u16 {
                continue;
            }
            let j = out_nbr[base + k] as usize;
            raw_deg[i] += 1;
            raw_deg[j] += 1;
        }
    }

    let mut raw_ptr = vec![0usize; n_contigs + 1];
    for i in 0..n_contigs {
        raw_ptr[i + 1] = raw_ptr[i] + raw_deg[i];
    }
    let total_raw = raw_ptr[n_contigs];
    let mut raw_edges: Vec<(u32, u32)> = vec![(0u32, 0u32); total_raw];
    let mut write_pos = raw_ptr[..n_contigs].to_vec();

    for i in 0..n_contigs {
        let deg = out_deg[i] as usize;
        let base = i * max_edges;
        for k in 0..deg {
            if out_ptnf[base + k] < eff_ptnf_u16 {
                continue;
            }
            let j = out_nbr[base + k];
            let sc = out_score[base + k];
            let pi = write_pos[i];
            write_pos[i] = pi + 1;
            raw_edges[pi] = (j, sc);

            let pj = write_pos[j as usize];
            write_pos[j as usize] = pj + 1;
            raw_edges[pj] = (i as u32, sc);
        }
    }

    // Drop large directed k-NN buffers immediately to minimize peak RSS
    drop(out_nbr);
    drop(out_score);
    drop(out_ptnf);
    drop(out_deg);

    // Parallel per-row sort (nbr_asc, score_desc) and in-place dedup (keeping max score per nbr)
    let mut uniq_deg = vec![0usize; n_contigs];
    let csr_threads = num_threads.max(1).min(n_contigs);
    if csr_threads <= 1 || n_contigs < 256 {
        for i in 0..n_contigs {
            let s = raw_ptr[i];
            let e = raw_ptr[i + 1];
            let sl = &mut raw_edges[s..e];
            sl.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(b.1.cmp(&a.1)));
            let mut w = 0usize;
            for r in 0..sl.len() {
                if w == 0 || sl[r].0 != sl[w - 1].0 {
                    sl[w] = sl[r];
                    w += 1;
                }
            }
            uniq_deg[i] = w;
        }
    } else {
        let chunk = (n_contigs + csr_threads - 1) / csr_threads;
        std::thread::scope(|sc| {
            let mut rem_edges = raw_edges.as_mut_slice();
            let mut rem_deg = uniq_deg.as_mut_slice();
            let mut row = 0usize;
            while row < n_contigs {
                let take = (n_contigs - row).min(chunk);
                let byte_span = raw_ptr[row + take] - raw_ptr[row];
                let (e_sl, e_nx) = rem_edges.split_at_mut(byte_span);
                let (d_sl, d_nx) = rem_deg.split_at_mut(take);
                rem_edges = e_nx;
                rem_deg = d_nx;
                let ptr_base = raw_ptr[row];
                let ptr_slice = &raw_ptr[row..=row + take];
                sc.spawn(move || {
                    for local in 0..take {
                        let s = ptr_slice[local] - ptr_base;
                        let e = ptr_slice[local + 1] - ptr_base;
                        let sl = &mut e_sl[s..e];
                        sl.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(b.1.cmp(&a.1)));
                        let mut w = 0usize;
                        for r in 0..sl.len() {
                            if w == 0 || sl[r].0 != sl[w - 1].0 {
                                sl[w] = sl[r];
                                w += 1;
                            }
                        }
                        d_sl[local] = w;
                    }
                });
                row += take;
            }
        });
    }

    let mut row_ptr = vec![0usize; n_contigs + 1];
    for i in 0..n_contigs {
        row_ptr[i + 1] = row_ptr[i] + uniq_deg[i];
    }
    let nnz = row_ptr[n_contigs];
    let mut col_idx = vec![0u32; nnz];
    let mut weight_u32 = vec![0u32; nnz];
    let mut pos = 0usize;
    for i in 0..n_contigs {
        let s = raw_ptr[i];
        let cnt = uniq_deg[i];
        for k in 0..cnt {
            let (nbr, w) = raw_edges[s + k];
            col_idx[pos] = nbr;
            weight_u32[pos] = w;
            pos += 1;
        }
    }
    let n_undirected_edges = nnz / 2;

    Ok(CsrGraph {
        n_nodes: n_contigs,
        row_ptr,
        col_idx,
        weight_u32,
        p_tnf_pct,
        n_undirected_edges,
    })
}
