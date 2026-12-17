//! Multithreaded Rayon + runtime-CPUID SIMD (AVX-512 / AVX2 / scalar) CPU backend
//! for sequence reweighting, pairwise marginals, PLM objective/gradient, L-BFGS,
//! and PLMC `--fast` (k-consensus + Adam SGD).

use crate::lbfgs::{LbfgsBackend, NUM_SLOTS};
use crate::msa::{exact_reweight_cutoff, pair_idx, Alignment};
use crate::twister::Mt19937;
use anyhow::Result;
use rayon::prelude::*;
use std::time::Instant;

pub const CPU_CAP_AVX2: u32 = 1 << 0;
pub const CPU_CAP_AVX512: u32 = 1 << 1;

extern "C" {
    fn plmc_cpu_init() -> u32;
    fn plmc_cpu_reweight_rows_u8(
        seqs_pad: *const u8,
        n_seqs: i32,
        stride_bytes: i32,
        n_sites: i32,
        s_start: i32,
        s_end: i32,
        cutoff_int: i32,
        local_counts: *mut u32,
    );
    fn plmc_cpu_site_eval_f64(
        site_i: i32,
        n_sites: i32,
        n_seqs: i32,
        q: i32,
        q_pad: i32,
        gap_reduce: i32,
        seq_t: *const u8,
        weights: *const f64,
        h_i: *const f64,
        w_i: *const f64,
        d_i: *mut f64,
        dh_i: *mut f64,
        scratch_h: *mut f64,
    ) -> f64;
    fn plmc_cpu_site_eval_f32(
        site_i: i32,
        n_sites: i32,
        n_seqs: i32,
        q: i32,
        q_pad: i32,
        gap_reduce: i32,
        seq_t: *const u8,
        weights: *const f32,
        h_i: *const f32,
        w_i: *const f32,
        d_i: *mut f32,
        dh_i: *mut f32,
        scratch_h: *mut f32,
    ) -> f64;
    fn plmc_cpu_dot_f64(a: *const f64, b: *const f64, n: usize) -> f64;
    fn plmc_cpu_axpy_f64(y: *mut f64, x: *const f64, alpha: f64, n: usize);
    fn plmc_cpu_copy_axpy_f64(dst: *mut f64, xp: *const f64, d: *const f64, step: f64, n: usize);
    fn plmc_cpu_diff_dots_f64(
        s: *mut f64,
        x: *const f64,
        xp: *const f64,
        y: *mut f64,
        g: *const f64,
        gp: *const f64,
        n: usize,
        out_ys: *mut f64,
        out_yy: *mut f64,
    );
    fn plmc_cpu_dot_f32(a: *const f32, b: *const f32, n: usize) -> f64;
    fn plmc_cpu_axpy_f32(y: *mut f32, x: *const f32, alpha: f32, n: usize);
    fn plmc_cpu_copy_axpy_f32(dst: *mut f32, xp: *const f32, d: *const f32, step: f32, n: usize);
    fn plmc_cpu_diff_dots_f32(
        s: *mut f32,
        x: *const f32,
        xp: *const f32,
        y: *mut f32,
        g: *const f32,
        gp: *const f32,
        n: usize,
        out_ys: *mut f64,
        out_yy: *mut f64,
    );
}

pub fn cpu_caps() -> u32 {
    unsafe { plmc_cpu_init() }
}

pub fn cpu_isa_name() -> &'static str {
    let caps = cpu_caps();
    if caps & CPU_CAP_AVX512 != 0 {
        "AVX-512F+BW+FMA"
    } else if caps & CPU_CAP_AVX2 != 0 {
        "AVX2+FMA"
    } else {
        "Scalar x86_64"
    }
}

#[inline]
fn choose_q_pad(q: usize) -> usize {
    if q <= 8 {
        8
    } else if q <= 16 {
        16
    } else if q <= 24 {
        24
    } else {
        (q + 7) & !7
    }
}

/// Exact deterministic sequence neighbor counts (self included) on multithreaded SIMD CPU.
pub fn reweight_counts_cpu(ali: &Alignment, theta: f64) -> Vec<u32> {
    let n = ali.n_seqs;
    let l = ali.n_sites;
    if n <= 1 {
        return vec![1u32; n];
    }
    let cutoff = exact_reweight_cutoff(theta, l);
    let stride = ((l + 63) / 64) * 64;
    let mut seqs_pad = vec![0u8; n * stride];
    for s in 0..n {
        seqs_pad[s * stride..s * stride + l]
            .copy_from_slice(&ali.seq_row_major[s * l..(s + 1) * l]);
    }

    // Small 16-row blocks for clean dynamic load-balancing over the upper triangle
    const BLK: usize = 16;
    let n_blocks = (n + BLK - 1) / BLK;
    let mut total = (0..n_blocks)
        .into_par_iter()
        .fold(
            || vec![0u32; n],
            |mut local, b| {
                let s0 = b * BLK;
                let s1 = (s0 + BLK).min(n);
                unsafe {
                    plmc_cpu_reweight_rows_u8(
                        seqs_pad.as_ptr(),
                        n as i32,
                        stride as i32,
                        l as i32,
                        s0 as i32,
                        s1 as i32,
                        cutoff,
                        local.as_mut_ptr(),
                    );
                }
                local
            },
        )
        .reduce(
            || vec![0u32; n],
            |mut a, b| {
                for i in 0..n {
                    a[i] += b[i];
                }
                a
            },
        );

    for c in &mut total {
        *c += 1; // include self
    }
    total
}

/// Exact PLMC `--fast` k-consensus cluster sequence reweighting (MT19937 seed=42).
pub fn reweight_fast_cpu(ali: &Alignment, theta: f64, n_clusters: usize, rng: &mut Mt19937, quiet: bool) -> Vec<f64> {
    let n = ali.n_seqs;
    let l = ali.n_sites;
    let q = ali.full_n_codes;
    let n_iter = 10usize;

    let mut clusters: Vec<usize> = (0..n_clusters).collect();
    for i in n_clusters..n {
        let ix = (rng.genrand_int32() as usize) % i;
        if ix < n_clusters {
            clusters[ix] = i;
        }
    }

    let mut consensus = vec![0u8; n_clusters * l];
    for c in 0..n_clusters {
        let s = clusters[c];
        consensus[c * l..(c + 1) * l].copy_from_slice(&ali.seq_row_major[s * l..(s + 1) * l]);
    }

    let mut assignment = vec![0usize; n];
    if !quiet {
        eprint!("Clustering");
    }
    for t in 0..n_iter {
        if !quiet {
            eprint!(".");
        }
        assignment
            .par_iter_mut()
            .enumerate()
            .for_each(|(s, assign)| {
                let seq_s = &ali.seq_row_major[s * l..(s + 1) * l];
                let old = *assign;
                let mut best_d: usize = consensus[old * l..(old + 1) * l]
                    .iter()
                    .zip(seq_s)
                    .filter(|(a, b)| a != b)
                    .count();
                let mut best_c = old;
                for c in 0..n_clusters {
                    let d: usize = consensus[c * l..(c + 1) * l]
                        .iter()
                        .zip(seq_s)
                        .filter(|(a, b)| a != b)
                        .count();
                    if d < best_d {
                        best_d = d;
                        best_c = c;
                    }
                }
                *assign = best_c;
            });

        if t + 1 < n_iter {
            let mut counts = vec![0u32; n_clusters * l * q];
            for s in 0..n {
                let c = assignment[s];
                let row = &ali.seq_row_major[s * l..(s + 1) * l];
                let c_base = c * l * q;
                for j in 0..l {
                    counts[c_base + j * q + row[j] as usize] += 1;
                }
            }
            consensus
                .par_chunks_mut(l)
                .enumerate()
                .for_each(|(c, cons_row)| {
                    let c_base = c * l * q;
                    for j in 0..l {
                        let mut top_b = 0usize;
                        let mut top_cnt = counts[c_base + j * q];
                        for b in 1..q {
                            let cnt = counts[c_base + j * q + b];
                            if cnt > top_cnt {
                                top_cnt = cnt;
                                top_b = b;
                            }
                        }
                        cons_row[j] = top_b as u8;
                    }
                });
        }
    }
    if !quiet {
        eprintln!();
    }

    let mut cluster_id = vec![0usize; n_clusters * n_clusters];
    for pi in 0..n_clusters {
        for pj in 0..n_clusters {
            let id = consensus[pi * l..(pi + 1) * l]
                .iter()
                .zip(&consensus[pj * l..(pj + 1) * l])
                .filter(|(a, b)| a == b)
                .count();
            cluster_id[pi + pj * n_clusters] = id;
        }
    }

    let mut cluster_sizes = vec![0usize; n_clusters];
    for &a in &assignment {
        cluster_sizes[a] += 1;
    }
    let mut cluster_start = vec![0usize; n_clusters];
    let mut cluster_end = vec![0usize; n_clusters];
    let mut ix = 0usize;
    for c in 0..n_clusters {
        cluster_start[c] = ix;
        ix += cluster_sizes[c];
        cluster_end[c] = ix;
    }
    let mut permute_map = vec![0usize; n];
    let mut ali_perm = vec![0u8; n * l];
    ix = 0;
    for c in 0..n_clusters {
        for s in 0..n {
            if assignment[s] == c {
                ali_perm[ix * l..(ix + 1) * l]
                    .copy_from_slice(&ali.seq_row_major[s * l..(s + 1) * l]);
                permute_map[ix] = s;
                ix += 1;
            }
        }
    }

    let cutoff = (1.0 - theta) * (l as f64);
    let cutoff_int = exact_reweight_cutoff(theta, l);
    let mut weights_p = vec![1.0f64; n];
    let cluster_weights: Vec<(usize, f64)> = (0..n_clusters)
        .into_par_iter()
        .flat_map(|ci| {
            let mut out = Vec::with_capacity(cluster_end[ci] - cluster_start[ci]);
            for s in cluster_start[ci]..cluster_end[ci] {
                let mut w = 1.0f64;
                let row_s = &ali_perm[s * l..(s + 1) * l];
                for cj in 0..n_clusters {
                    if (cluster_id[ci * n_clusters + cj] as f64) >= 0.9 * cutoff {
                        for t in cluster_start[cj]..cluster_end[cj] {
                            if s != t {
                                let row_t = &ali_perm[t * l..(t + 1) * l];
                                let id: i32 = row_s
                                    .iter()
                                    .zip(row_t)
                                    .filter(|(a, b)| a == b)
                                    .count() as i32;
                                if id >= cutoff_int {
                                    w += 1.0;
                                }
                            }
                        }
                    }
                }
                out.push((s, w));
            }
            out
        })
        .collect();

    for (s, w) in cluster_weights {
        weights_p[s] = w;
    }
    let mut neighbor_counts = vec![1.0f64; n];
    for s in 0..n {
        neighbor_counts[permute_map[s]] = weights_p[s];
    }
    neighbor_counts
}

/// Parallel cache-friendly pairwise marginals `fij` on CPU (only called when `-o` is requested).
pub fn count_pair_marginals_cpu(
    seq_t: &[u8],
    weights: &[f64],
    n_eff: f64,
    n_sites: usize,
    n_seqs: usize,
    q: usize,
    gap_reduce: bool,
) -> Vec<f32> {
    let n_pairs = n_sites * (n_sites - 1) / 2;
    let qq = q * q;
    let mut pairs = Vec::with_capacity(n_pairs);
    for i in 0..(n_sites.saturating_sub(1)) {
        for j in (i + 1)..n_sites {
            pairs.push((i, j));
        }
    }

    let mut fij = vec![0.0f32; n_pairs * qq];
    fij.par_chunks_mut(qq)
        .enumerate()
        .for_each(|(p, dst)| {
            let (i, j) = pairs[p];
            let seq_i = &seq_t[i * n_seqs..(i + 1) * n_seqs];
            let seq_j = &seq_t[j * n_seqs..(j + 1) * n_seqs];
            let mut acc = vec![0.0f64; qq];
            if gap_reduce {
                for s in 0..n_seqs {
                    let ai = seq_i[s] as usize;
                    let aj = seq_j[s] as usize;
                    if ai < q && aj < q {
                        acc[ai * q + aj] += weights[s];
                    }
                }
                let fsum: f64 = acc.iter().sum();
                if fsum != 0.0 {
                    let inv = 1.0 / fsum;
                    for k in 0..qq {
                        dst[k] = (acc[k] * inv) as f32;
                    }
                } else {
                    let flat = (1.0 / (qq as f64)) as f32;
                    dst.fill(flat);
                }
            } else {
                let inv = 1.0 / n_eff;
                for s in 0..n_seqs {
                    let ai = seq_i[s] as usize;
                    let aj = seq_j[s] as usize;
                    acc[ai * q + aj] += weights[s];
                }
                for k in 0..qq {
                    dst[k] = (acc[k] * inv) as f32;
                }
            }
        });
    fij
}

const VEC_CHUNK: usize = 32768;

/// Multithreaded SIMD FP64 CPU backend implementing `LbfgsBackend`.
pub struct CpuBackendF64 {
    n_sites: usize,
    n_seqs: usize,
    q: usize,
    q_pad: usize,
    gap_reduce: bool,
    n_h: usize,
    seq_t: Vec<u8>,
    weights: Vec<f64>,
    pub lambda_h: Vec<f64>,
    pub lambda_e: Vec<f64>,
    lambda_group: f64,
    pub zero_apc_pass: i32,
    pairs: Vec<(usize, usize)>,
    w_all: Vec<f64>,
    d_all: Vec<f64>,
    dh_all: Vec<f64>,
    pub slots: Vec<Vec<f64>>,
}

impl CpuBackendF64 {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        n_sites: usize,
        n_seqs: usize,
        q: usize,
        gap_reduce: bool,
        seq_t: Vec<u8>,
        weights: Vec<f64>,
        lambda_h: Vec<f64>,
        lambda_e: Vec<f64>,
        lambda_group: f64,
        zero_apc_pass: i32,
        x_init: &[f64],
    ) -> Self {
        let q_pad = choose_q_pad(q);
        let n_h = n_sites * q;
        let n_pairs = n_sites * (n_sites - 1) / 2;
        let n_params = n_h + n_pairs * q * q;
        let mut pairs = Vec::with_capacity(n_pairs);
        for i in 0..(n_sites.saturating_sub(1)) {
            for j in (i + 1)..n_sites {
                pairs.push((i, j));
            }
        }
        let mut slots = vec![vec![0.0f64; n_params]; NUM_SLOTS];
        slots[0].copy_from_slice(x_init);
        let site_stride = n_sites * q * q_pad;
        Self {
            n_sites,
            n_seqs,
            q,
            q_pad,
            gap_reduce,
            n_h,
            seq_t,
            weights,
            lambda_h,
            lambda_e,
            lambda_group,
            zero_apc_pass,
            pairs,
            w_all: vec![0.0f64; n_sites * site_stride],
            d_all: vec![0.0f64; n_sites * site_stride],
            dh_all: vec![0.0f64; n_h],
            slots,
        }
    }

    pub fn eval_external(&mut self, x: &[f64], g: &mut [f64]) -> (f64, f64) {
        self.slots[0].copy_from_slice(x);
        let res = self.eval_obj_grad(0, 2).unwrap();
        g.copy_from_slice(&self.slots[2]);
        res
    }
}

impl LbfgsBackend for CpuBackendF64 {
    fn eval_obj_grad(&mut self, x_slot: usize, g_slot: usize) -> Result<(f64, f64)> {
        let l = self.n_sites;
        let n = self.n_seqs;
        let q = self.q;
        let q_pad = self.q_pad;
        let site_stride = l * q * q_pad;
        let j_stride = q * q_pad;
        let qq = q * q;
        let n_h = self.n_h;

        // 1. Unpack x into per-site W_i[j, b, a] in parallel over sites i
        {
            let x = &self.slots[x_slot];
            self.w_all
                .par_chunks_mut(site_stride)
                .enumerate()
                .for_each(|(i, w_i)| {
                    for j in 0..i {
                        let p = pair_idx(j, i, l);
                        let xp = &x[n_h + p * qq..n_h + (p + 1) * qq];
                        let dst = &mut w_i[j * j_stride..(j + 1) * j_stride];
                        for b in 0..q {
                            let row = &mut dst[b * q_pad..(b + 1) * q_pad];
                            for a in 0..q {
                                // pair is (j < i), so aj = b (at j), ai = a (at i) -> xp[b * q + a]
                                row[a] = xp[b * q + a];
                            }
                            for a in q..q_pad {
                                row[a] = 0.0;
                            }
                        }
                    }
                    // j == i zero
                    w_i[i * j_stride..(i + 1) * j_stride].fill(0.0);
                    for j in (i + 1)..l {
                        let p = pair_idx(i, j, l);
                        let xp = &x[n_h + p * qq..n_h + (p + 1) * qq];
                        let dst = &mut w_i[j * j_stride..(j + 1) * j_stride];
                        for b in 0..q {
                            let row = &mut dst[b * q_pad..(b + 1) * q_pad];
                            for a in 0..q {
                                // pair is (i < j), so ai = a (at i), aj = b (at j) -> xp[a * q + b]
                                row[a] = xp[a * q + b];
                            }
                            for a in q..q_pad {
                                row[a] = 0.0;
                            }
                        }
                    }
                });
        }

        // 2. Parallel per-site forward + softmax + backward (zero critical sections!)
        let seq_t = &self.seq_t;
        let weights = &self.weights;
        let gap_reduce = if self.gap_reduce { 1 } else { 0 };
        let h_slice = &self.slots[x_slot][..n_h];
        let w_all = &self.w_all;

        let neg_log_lk: f64 = self
            .d_all
            .par_chunks_mut(site_stride)
            .zip(self.dh_all.par_chunks_mut(q))
            .enumerate()
            .map_init(
                || vec![0.0f64; 256 * q_pad],
                |scratch_h, (i, (d_i, dh_i))| {
                    d_i.fill(0.0);
                    dh_i.fill(0.0);
                    let h_i = &h_slice[i * q..(i + 1) * q];
                    let w_i = &w_all[i * site_stride..(i + 1) * site_stride];
                    unsafe {
                        plmc_cpu_site_eval_f64(
                            i as i32,
                            l as i32,
                            n as i32,
                            q as i32,
                            q_pad as i32,
                            gap_reduce,
                            seq_t.as_ptr(),
                            weights.as_ptr(),
                            h_i.as_ptr(),
                            w_i.as_ptr(),
                            d_i.as_mut_ptr(),
                            dh_i.as_mut_ptr(),
                            scratch_h.as_mut_ptr(),
                        )
                    }
                },
            )
            .sum();

        // 3. Assemble global gradient + L2 + group-L1 regularization
        let (x_ptr, g_ptr) = {
            assert_ne!(x_slot, g_slot);
            let ptr = self.slots.as_mut_ptr();
            unsafe {
                (
                    (&*ptr.add(x_slot)).as_slice(),
                    (&mut *ptr.add(g_slot)).as_mut_slice(),
                )
            }
        };

        let (g_h, g_e) = g_ptr.split_at_mut(n_h);
        let x_h = &x_ptr[..n_h];
        let x_e = &x_ptr[n_h..];

        let mut reg_fx = 0.0f64;
        for i in 0..l {
            let lam = self.lambda_h[i];
            for a in 0..q {
                let idx = i * q + a;
                let xv = x_h[idx];
                reg_fx += lam * xv * xv;
                g_h[idx] = if self.zero_apc_pass == 1 {
                    0.0
                } else {
                    self.dh_all[idx] + 2.0 * lam * xv
                };
            }
        }

        let d_all = &self.d_all;
        let pairs = &self.pairs;
        let lambda_e = &self.lambda_e;
        let lambda_group = self.lambda_group;

        let pair_reg_fx: f64 = g_e
            .par_chunks_mut(qq)
            .enumerate()
            .map(|(p, gp)| {
                let (i, j) = pairs[p];
                let xp = &x_e[p * qq..(p + 1) * qq];
                let d_ij = &d_all[i * site_stride + j * j_stride..i * site_stride + (j + 1) * j_stride];
                let d_ji = &d_all[j * site_stride + i * j_stride..j * site_stride + (i + 1) * j_stride];
                let lam = lambda_e[p];
                let mut e2 = 0.0f64;
                for &e in xp {
                    e2 += e * e;
                }
                let mut pfx = lam * e2;
                let grp_coeff = if lambda_group > 0.0 {
                    let l1 = (0.001 + e2).sqrt();
                    pfx += lambda_group * l1;
                    lambda_group / l1
                } else {
                    0.0
                };
                let lin = 2.0 * lam + grp_coeff;
                for ai in 0..q {
                    for aj in 0..q {
                        let idx = ai * q + aj;
                        gp[idx] = d_ij[aj * q_pad + ai] + d_ji[ai * q_pad + aj] + lin * xp[idx];
                    }
                }
                pfx
            })
            .sum();

        Ok((neg_log_lk + reg_fx + pair_reg_fx, neg_log_lk))
    }

    fn vec_copy(&mut self, dst: usize, src: usize) -> Result<()> {
        if dst == src {
            return Ok(());
        }
        let ptr = self.slots.as_mut_ptr();
        unsafe {
            (&mut *ptr.add(dst)).copy_from_slice(&*ptr.add(src));
        }
        Ok(())
    }

    fn vec_ncopy(&mut self, dst: usize, src: usize) -> Result<()> {
        let ptr = self.slots.as_mut_ptr();
        unsafe {
            let d = (&mut *ptr.add(dst)).as_mut_slice();
            let s = (&*ptr.add(src)).as_slice();
            d.par_chunks_mut(VEC_CHUNK)
                .zip(s.par_chunks(VEC_CHUNK))
                .for_each(|(dc, sc)| {
                    for i in 0..dc.len() {
                        dc[i] = -sc[i];
                    }
                });
        }
        Ok(())
    }

    fn vec_scale(&mut self, slot: usize, alpha: f64) -> Result<()> {
        self.slots[slot]
            .par_chunks_mut(VEC_CHUNK)
            .for_each(|c| {
                for v in c.iter_mut() {
                    *v *= alpha;
                }
            });
        Ok(())
    }

    fn vec_axpy(&mut self, y: usize, x: usize, alpha: f64) -> Result<()> {
        let ptr = self.slots.as_mut_ptr();
        unsafe {
            let ys = (&mut *ptr.add(y)).as_mut_slice();
            let xs = (&*ptr.add(x)).as_slice();
            ys.par_chunks_mut(VEC_CHUNK)
                .zip(xs.par_chunks(VEC_CHUNK))
                .for_each(|(yc, xc)| {
                    plmc_cpu_axpy_f64(yc.as_mut_ptr(), xc.as_ptr(), alpha, yc.len());
                });
        }
        Ok(())
    }

    fn vec_copy_axpy(&mut self, dst: usize, xp: usize, d: usize, step: f64) -> Result<()> {
        let ptr = self.slots.as_mut_ptr();
        unsafe {
            let ds = (&mut *ptr.add(dst)).as_mut_slice();
            let xps = (&*ptr.add(xp)).as_slice();
            let dir = (&*ptr.add(d)).as_slice();
            ds.par_chunks_mut(VEC_CHUNK)
                .zip(xps.par_chunks(VEC_CHUNK))
                .zip(dir.par_chunks(VEC_CHUNK))
                .for_each(|((dc, xpc), dirc)| {
                    plmc_cpu_copy_axpy_f64(dc.as_mut_ptr(), xpc.as_ptr(), dirc.as_ptr(), step, dc.len());
                });
        }
        Ok(())
    }

    fn vec_dot(&mut self, a: usize, b: usize) -> Result<f64> {
        let sa = self.slots[a].as_slice();
        let sb = self.slots[b].as_slice();
        let dot: f64 = sa
            .par_chunks(VEC_CHUNK)
            .zip(sb.par_chunks(VEC_CHUNK))
            .map(|(ac, bc)| unsafe { plmc_cpu_dot_f64(ac.as_ptr(), bc.as_ptr(), ac.len()) })
            .sum();
        Ok(dot)
    }

    fn vec_diff_dots(
        &mut self,
        s: usize,
        x: usize,
        xp: usize,
        y: usize,
        g: usize,
        gp: usize,
    ) -> Result<(f64, f64)> {
        let ptr = self.slots.as_mut_ptr();
        unsafe {
            let ss = (&mut *ptr.add(s)).as_mut_slice();
            let xs = (&*ptr.add(x)).as_slice();
            let xps = (&*ptr.add(xp)).as_slice();
            let ys = (&mut *ptr.add(y)).as_mut_slice();
            let gs = (&*ptr.add(g)).as_slice();
            let gps = (&*ptr.add(gp)).as_slice();
            let (dot_ys, dot_yy) = ss
                .par_chunks_mut(VEC_CHUNK)
                .zip(xs.par_chunks(VEC_CHUNK))
                .zip(xps.par_chunks(VEC_CHUNK))
                .zip(ys.par_chunks_mut(VEC_CHUNK))
                .zip(gs.par_chunks(VEC_CHUNK))
                .zip(gps.par_chunks(VEC_CHUNK))
                .map(|(((((sc, xc), xpc), yc), gc), gpc)| {
                    let mut l_ys = 0.0f64;
                    let mut l_yy = 0.0f64;
                    plmc_cpu_diff_dots_f64(
                        sc.as_mut_ptr(),
                        xc.as_ptr(),
                        xpc.as_ptr(),
                        yc.as_mut_ptr(),
                        gc.as_ptr(),
                        gpc.as_ptr(),
                        sc.len(),
                        &mut l_ys,
                        &mut l_yy,
                    );
                    (l_ys, l_yy)
                })
                .reduce(|| (0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1));
            Ok((dot_ys, dot_yy))
        }
    }

    fn h_e_norms(&mut self, x: usize, g: usize) -> Result<(f64, f64, f64, f64)> {
        let n_h = self.n_h;
        let xs = self.slots[x].as_slice();
        let gs = self.slots[g].as_slice();
        let h2 = unsafe { plmc_cpu_dot_f64(xs.as_ptr(), xs.as_ptr(), n_h) };
        let e2: f64 = xs[n_h..]
            .par_chunks(VEC_CHUNK)
            .map(|c| unsafe { plmc_cpu_dot_f64(c.as_ptr(), c.as_ptr(), c.len()) })
            .sum();
        let g2: f64 = gs
            .par_chunks(VEC_CHUNK)
            .map(|c| unsafe { plmc_cpu_dot_f64(c.as_ptr(), c.as_ptr(), c.len()) })
            .sum();
        Ok((h2.sqrt(), e2.sqrt(), (h2 + e2).sqrt(), g2.sqrt()))
    }
}

/// Multithreaded SIMD FP32 CPU backend (FP32 potentials/gradients, FP64 loss & L-BFGS scalars).
pub struct CpuBackendF32 {
    n_sites: usize,
    n_seqs: usize,
    q: usize,
    q_pad: usize,
    gap_reduce: bool,
    n_h: usize,
    n_params: usize,
    seq_t: Vec<u8>,
    weights_f32: Vec<f32>,
    pub lambda_h: Vec<f64>,
    pub lambda_e: Vec<f64>,
    lambda_group: f64,
    pub zero_apc_pass: i32,
    pairs: Vec<(usize, usize)>,
    w_all: Vec<f32>,
    d_all: Vec<f32>,
    dh_all: Vec<f32>,
    pub slots: Vec<Vec<f32>>,
}

impl CpuBackendF32 {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        n_sites: usize,
        n_seqs: usize,
        q: usize,
        gap_reduce: bool,
        seq_t: Vec<u8>,
        weights: &[f64],
        lambda_h: Vec<f64>,
        lambda_e: Vec<f64>,
        lambda_group: f64,
        zero_apc_pass: i32,
        x_init: &[f64],
    ) -> Self {
        let q_pad = choose_q_pad(q);
        let n_h = n_sites * q;
        let n_pairs = n_sites * (n_sites - 1) / 2;
        let n_params = n_h + n_pairs * q * q;
        let mut pairs = Vec::with_capacity(n_pairs);
        for i in 0..(n_sites.saturating_sub(1)) {
            for j in (i + 1)..n_sites {
                pairs.push((i, j));
            }
        }
        let mut slots = vec![vec![0.0f32; n_params]; NUM_SLOTS];
        for i in 0..n_params {
            slots[0][i] = x_init[i] as f32;
        }
        let weights_f32: Vec<f32> = weights.iter().map(|&w| w as f32).collect();
        let site_stride = n_sites * q * q_pad;
        Self {
            n_sites,
            n_seqs,
            q,
            q_pad,
            gap_reduce,
            n_h,
            n_params,
            seq_t,
            weights_f32,
            lambda_h,
            lambda_e,
            lambda_group,
            zero_apc_pass,
            pairs,
            w_all: vec![0.0f32; n_sites * site_stride],
            d_all: vec![0.0f32; n_sites * site_stride],
            dh_all: vec![0.0f32; n_h],
            slots,
        }
    }

    pub fn download_x(&self) -> Vec<f64> {
        self.slots[0].iter().map(|&v| v as f64).collect()
    }

    pub fn upload_x(&mut self, x: &[f64]) {
        for i in 0..self.n_params {
            self.slots[0][i] = x[i] as f32;
        }
    }
}

impl LbfgsBackend for CpuBackendF32 {
    fn eval_obj_grad(&mut self, x_slot: usize, g_slot: usize) -> Result<(f64, f64)> {
        let l = self.n_sites;
        let n = self.n_seqs;
        let q = self.q;
        let q_pad = self.q_pad;
        let site_stride = l * q * q_pad;
        let j_stride = q * q_pad;
        let qq = q * q;
        let n_h = self.n_h;

        {
            let x = &self.slots[x_slot];
            self.w_all
                .par_chunks_mut(site_stride)
                .enumerate()
                .for_each(|(i, w_i)| {
                    for j in 0..i {
                        let p = pair_idx(j, i, l);
                        let xp = &x[n_h + p * qq..n_h + (p + 1) * qq];
                        let dst = &mut w_i[j * j_stride..(j + 1) * j_stride];
                        for b in 0..q {
                            let row = &mut dst[b * q_pad..(b + 1) * q_pad];
                            for a in 0..q {
                                row[a] = xp[b * q + a];
                            }
                            for a in q..q_pad {
                                row[a] = 0.0;
                            }
                        }
                    }
                    w_i[i * j_stride..(i + 1) * j_stride].fill(0.0);
                    for j in (i + 1)..l {
                        let p = pair_idx(i, j, l);
                        let xp = &x[n_h + p * qq..n_h + (p + 1) * qq];
                        let dst = &mut w_i[j * j_stride..(j + 1) * j_stride];
                        for b in 0..q {
                            let row = &mut dst[b * q_pad..(b + 1) * q_pad];
                            for a in 0..q {
                                row[a] = xp[a * q + b];
                            }
                            for a in q..q_pad {
                                row[a] = 0.0;
                            }
                        }
                    }
                });
        }

        let seq_t = &self.seq_t;
        let weights = &self.weights_f32;
        let gap_reduce = if self.gap_reduce { 1 } else { 0 };
        let h_slice = &self.slots[x_slot][..n_h];
        let w_all = &self.w_all;

        let neg_log_lk: f64 = self
            .d_all
            .par_chunks_mut(site_stride)
            .zip(self.dh_all.par_chunks_mut(q))
            .enumerate()
            .map_init(
                || vec![0.0f32; 256 * q_pad],
                |scratch_h, (i, (d_i, dh_i))| {
                    d_i.fill(0.0);
                    dh_i.fill(0.0);
                    let h_i = &h_slice[i * q..(i + 1) * q];
                    let w_i = &w_all[i * site_stride..(i + 1) * site_stride];
                    unsafe {
                        plmc_cpu_site_eval_f32(
                            i as i32,
                            l as i32,
                            n as i32,
                            q as i32,
                            q_pad as i32,
                            gap_reduce,
                            seq_t.as_ptr(),
                            weights.as_ptr(),
                            h_i.as_ptr(),
                            w_i.as_ptr(),
                            d_i.as_mut_ptr(),
                            dh_i.as_mut_ptr(),
                            scratch_h.as_mut_ptr(),
                        )
                    }
                },
            )
            .sum();

        let (x_ptr, g_ptr) = {
            assert_ne!(x_slot, g_slot);
            let ptr = self.slots.as_mut_ptr();
            unsafe {
                (
                    (&*ptr.add(x_slot)).as_slice(),
                    (&mut *ptr.add(g_slot)).as_mut_slice(),
                )
            }
        };
        let (g_h, g_e) = g_ptr.split_at_mut(n_h);
        let x_h = &x_ptr[..n_h];
        let x_e = &x_ptr[n_h..];

        let mut reg_fx = 0.0f64;
        for i in 0..l {
            let lam = self.lambda_h[i];
            for a in 0..q {
                let idx = i * q + a;
                let xv = x_h[idx] as f64;
                reg_fx += lam * xv * xv;
                g_h[idx] = if self.zero_apc_pass == 1 {
                    0.0
                } else {
                    (self.dh_all[idx] as f64 + 2.0 * lam * xv) as f32
                };
            }
        }

        let d_all = &self.d_all;
        let pairs = &self.pairs;
        let lambda_e = &self.lambda_e;
        let lambda_group = self.lambda_group;

        let pair_reg_fx: f64 = g_e
            .par_chunks_mut(qq)
            .enumerate()
            .map(|(p, gp)| {
                let (i, j) = pairs[p];
                let xp = &x_e[p * qq..(p + 1) * qq];
                let d_ij = &d_all[i * site_stride + j * j_stride..i * site_stride + (j + 1) * j_stride];
                let d_ji = &d_all[j * site_stride + i * j_stride..j * site_stride + (i + 1) * j_stride];
                let lam = lambda_e[p];
                let mut e2 = 0.0f64;
                for &e in xp {
                    let ed = e as f64;
                    e2 += ed * ed;
                }
                let mut pfx = lam * e2;
                let grp_coeff = if lambda_group > 0.0 {
                    let l1 = (0.001 + e2).sqrt();
                    pfx += lambda_group * l1;
                    lambda_group / l1
                } else {
                    0.0
                };
                let lin = 2.0 * lam + grp_coeff;
                for ai in 0..q {
                    for aj in 0..q {
                        let idx = ai * q + aj;
                        let sym = d_ij[aj * q_pad + ai] as f64 + d_ji[ai * q_pad + aj] as f64;
                        gp[idx] = (sym + lin * (xp[idx] as f64)) as f32;
                    }
                }
                pfx
            })
            .sum();

        Ok((neg_log_lk + reg_fx + pair_reg_fx, neg_log_lk))
    }

    fn vec_copy(&mut self, dst: usize, src: usize) -> Result<()> {
        if dst == src {
            return Ok(());
        }
        let ptr = self.slots.as_mut_ptr();
        unsafe {
            (&mut *ptr.add(dst)).copy_from_slice(&*ptr.add(src));
        }
        Ok(())
    }

    fn vec_ncopy(&mut self, dst: usize, src: usize) -> Result<()> {
        let ptr = self.slots.as_mut_ptr();
        unsafe {
            let d = (&mut *ptr.add(dst)).as_mut_slice();
            let s = (&*ptr.add(src)).as_slice();
            d.par_chunks_mut(VEC_CHUNK)
                .zip(s.par_chunks(VEC_CHUNK))
                .for_each(|(dc, sc)| {
                    for i in 0..dc.len() {
                        dc[i] = -sc[i];
                    }
                });
        }
        Ok(())
    }

    fn vec_scale(&mut self, slot: usize, alpha: f64) -> Result<()> {
        let a = alpha as f32;
        self.slots[slot]
            .par_chunks_mut(VEC_CHUNK)
            .for_each(|c| {
                for v in c.iter_mut() {
                    *v *= a;
                }
            });
        Ok(())
    }

    fn vec_axpy(&mut self, y: usize, x: usize, alpha: f64) -> Result<()> {
        let a = alpha as f32;
        let ptr = self.slots.as_mut_ptr();
        unsafe {
            let ys = (&mut *ptr.add(y)).as_mut_slice();
            let xs = (&*ptr.add(x)).as_slice();
            ys.par_chunks_mut(VEC_CHUNK)
                .zip(xs.par_chunks(VEC_CHUNK))
                .for_each(|(yc, xc)| {
                    plmc_cpu_axpy_f32(yc.as_mut_ptr(), xc.as_ptr(), a, yc.len());
                });
        }
        Ok(())
    }

    fn vec_copy_axpy(&mut self, dst: usize, xp: usize, d: usize, step: f64) -> Result<()> {
        let s = step as f32;
        let ptr = self.slots.as_mut_ptr();
        unsafe {
            let ds = (&mut *ptr.add(dst)).as_mut_slice();
            let xps = (&*ptr.add(xp)).as_slice();
            let dir = (&*ptr.add(d)).as_slice();
            ds.par_chunks_mut(VEC_CHUNK)
                .zip(xps.par_chunks(VEC_CHUNK))
                .zip(dir.par_chunks(VEC_CHUNK))
                .for_each(|((dc, xpc), dirc)| {
                    plmc_cpu_copy_axpy_f32(dc.as_mut_ptr(), xpc.as_ptr(), dirc.as_ptr(), s, dc.len());
                });
        }
        Ok(())
    }

    fn vec_dot(&mut self, a: usize, b: usize) -> Result<f64> {
        let sa = self.slots[a].as_slice();
        let sb = self.slots[b].as_slice();
        let dot: f64 = sa
            .par_chunks(VEC_CHUNK)
            .zip(sb.par_chunks(VEC_CHUNK))
            .map(|(ac, bc)| unsafe { plmc_cpu_dot_f32(ac.as_ptr(), bc.as_ptr(), ac.len()) })
            .sum();
        Ok(dot)
    }

    fn vec_diff_dots(
        &mut self,
        s: usize,
        x: usize,
        xp: usize,
        y: usize,
        g: usize,
        gp: usize,
    ) -> Result<(f64, f64)> {
        let ptr = self.slots.as_mut_ptr();
        unsafe {
            let ss = (&mut *ptr.add(s)).as_mut_slice();
            let xs = (&*ptr.add(x)).as_slice();
            let xps = (&*ptr.add(xp)).as_slice();
            let ys = (&mut *ptr.add(y)).as_mut_slice();
            let gs = (&*ptr.add(g)).as_slice();
            let gps = (&*ptr.add(gp)).as_slice();
            let (dot_ys, dot_yy) = ss
                .par_chunks_mut(VEC_CHUNK)
                .zip(xs.par_chunks(VEC_CHUNK))
                .zip(xps.par_chunks(VEC_CHUNK))
                .zip(ys.par_chunks_mut(VEC_CHUNK))
                .zip(gs.par_chunks(VEC_CHUNK))
                .zip(gps.par_chunks(VEC_CHUNK))
                .map(|(((((sc, xc), xpc), yc), gc), gpc)| {
                    let mut l_ys = 0.0f64;
                    let mut l_yy = 0.0f64;
                    plmc_cpu_diff_dots_f32(
                        sc.as_mut_ptr(),
                        xc.as_ptr(),
                        xpc.as_ptr(),
                        yc.as_mut_ptr(),
                        gc.as_ptr(),
                        gpc.as_ptr(),
                        sc.len(),
                        &mut l_ys,
                        &mut l_yy,
                    );
                    (l_ys, l_yy)
                })
                .reduce(|| (0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1));
            Ok((dot_ys, dot_yy))
        }
    }

    fn h_e_norms(&mut self, x: usize, g: usize) -> Result<(f64, f64, f64, f64)> {
        let n_h = self.n_h;
        let xs = self.slots[x].as_slice();
        let gs = self.slots[g].as_slice();
        let h2 = unsafe { plmc_cpu_dot_f32(xs.as_ptr(), xs.as_ptr(), n_h) };
        let e2: f64 = xs[n_h..]
            .par_chunks(VEC_CHUNK)
            .map(|c| unsafe { plmc_cpu_dot_f32(c.as_ptr(), c.as_ptr(), c.len()) })
            .sum();
        let g2: f64 = gs
            .par_chunks(VEC_CHUNK)
            .map(|c| unsafe { plmc_cpu_dot_f32(c.as_ptr(), c.as_ptr(), c.len()) })
            .sum();
        Ok((h2.sqrt(), e2.sqrt(), (h2 + e2).sqrt(), g2.sqrt()))
    }
}

/// Exact PLMC `--fast` Adam SGD optimizer matching `SGDOptimize` in `inference.c`.
#[allow(clippy::too_many_arguments)]
pub fn run_sgd_fast_cpu(
    ali: &Alignment,
    seq_t: &[u8],
    gap_reduce: bool,
    x: &mut [f64],
    lambda_h: &[f64],
    lambda_e: &[f64],
    lambda_group: f64,
    zero_apc_pass: i32,
    max_iter: usize,
    batch_size: usize,
    rng: &mut Mt19937,
    quiet: bool,
) -> (f64, usize) {
    let n = x.len();
    let l = ali.n_sites;
    let q = ali.n_codes;
    let beta1 = 0.9f64;
    let beta2 = 0.99f64;
    let eps = 1e-8f64;
    let crit = 0.01f64;

    let scale = (batch_size as f64) / ali.n_eff;
    let scaled_lh: Vec<f64> = lambda_h.iter().map(|&v| v * scale).collect();
    let scaled_le: Vec<f64> = lambda_e.iter().map(|&v| v * scale).collect();
    let scaled_lg = lambda_group * scale;

    let weight_sum: f64 = ali.weights.iter().sum();
    let mut cdf = vec![0.0f64; ali.n_seqs];
    cdf[0] = ali.weights[0] / weight_sum;
    for i in 1..ali.n_seqs {
        cdf[i] = cdf[i - 1] + ali.weights[i] / weight_sum;
    }

    let mut mean_x = vec![0.0f64; n];
    let mut mean_g = vec![0.0f64; n];
    let mut sq_g = vec![0.0f64; n];
    let mut g = vec![0.0f64; n];
    let batch_weights = vec![1.0f64; batch_size];
    let mut batch_seq_t = vec![0u8; l * batch_size];

    let start = Instant::now();
    let mut t = 1usize;
    let mut last_f: f64;

    loop {
        // Sample batch via CDF (exact PLMC SGDWrapperPLM logic)
        let mut indices = vec![-1isize; batch_size];
        let mut u = vec![0.0f64; batch_size];
        for ui in &mut u {
            *ui = rng.genrand_real3();
        }
        for s in 0..ali.n_seqs {
            let cs = cdf[s];
            for i in 0..batch_size {
                if indices[i] < 0 && u[i] <= cs {
                    indices[i] = s as isize;
                }
            }
        }
        for idx in &mut indices {
            if *idx < 0 {
                *idx = (batch_size - 1).min(ali.n_seqs - 1) as isize;
            }
        }
        for i in 0..l {
            let src = &seq_t[i * ali.n_seqs..(i + 1) * ali.n_seqs];
            let dst = &mut batch_seq_t[i * batch_size..(i + 1) * batch_size];
            for b in 0..batch_size {
                dst[b] = src[indices[b] as usize];
            }
        }

        let mut backend = CpuBackendF64::new(
            l,
            batch_size,
            q,
            gap_reduce,
            batch_seq_t.clone(),
            batch_weights.clone(),
            scaled_lh.clone(),
            scaled_le.clone(),
            scaled_lg,
            zero_apc_pass,
            x,
        );
        let (mut f, _) = backend.eval_external(x, &mut g);
        let inv_scale = weight_sum / (batch_size as f64);
        f *= inv_scale;
        for gi in &mut g {
            *gi *= inv_scale;
        }
        last_f = f;

        let schedule = 0.01 * 0.5f64.powi((t / 50) as i32);
        let alpha = schedule * (1.0 - beta2.powi(t as i32)).sqrt() / (1.0 - beta1.powi(t as i32));
        for i in 0..n {
            mean_g[i] = beta1 * mean_g[i] + (1.0 - beta1) * g[i];
            sq_g[i] = beta2 * sq_g[i] + (1.0 - beta2) * g[i] * g[i];
            x[i] -= mean_g[i] * alpha / (sq_g[i].sqrt() + eps);
            mean_x[i] = beta1 * mean_x[i] + (1.0 - beta1) * x[i];
        }

        let mut param_norm = 1e-6;
        let mut grad_norm = 1e-6;
        let nf = n as f64;
        for i in 0..n {
            param_norm += x[i].abs() / nf;
            grad_norm += mean_g[i].abs() / nf;
        }
        if !quiet {
            if t == 1 {
                eprintln!("iter\ttime\tobj\t|x|\t|g|\tcrit");
            }
            eprintln!(
                "{}\t{:.1}\t{:.1}\t{:.1}\t{:.1}\t{:.1}",
                t,
                start.elapsed().as_secs_f64(),
                f,
                param_norm,
                grad_norm,
                grad_norm
            );
        }
        t += 1;
        if (max_iter > 0 && t > max_iter) || grad_norm <= crit {
            break;
        }
    }

    x.copy_from_slice(&mean_x);
    (last_f, t - 1)
}
