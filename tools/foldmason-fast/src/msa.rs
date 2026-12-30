//! Core Multiple Structure Alignment engine for foldmason-fast.
//!
//! Pipeline:
//! 1. Parallel all-vs-all 3Di+AA Smith-Waterman Gotoh similarity matrix (AVX-512/AVX2 SIMD).
//! 2. Deterministic UPGMA guide tree (or user-provided Newick tree via `--guide-tree`).
//! 3. Progressive 3Di+AA profile-profile Gotoh global alignment with Henikoff sequence
//!    weighting and position-specific gap-open scaling.
//! 4. Optional iterative refinement (`--refine-iters`) maximizing average C-alpha MSA LDDT.

use crate::ffi::{profile_score_row, sw_batch_scores, sw_batch_scores_scratch, sw_single_score, SwScratch};
use crate::fsdb::StructDb;
use crate::gpu::{self, gpu_compute_msa_lddt, gpu_sw_allpairs};
use crate::matrix::{SubMatrix, ALPH, NUM2AA};
use crate::util::{par_map, SendPtr};
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

#[cfg(feature = "experimental-stock-guide")]
pub mod stock_guide;

pub const GAP: u8 = 255;
const PAD: usize = 24;
const NEG_INF: f32 = -1.0e30;
/// Minimum pairwise DP cells before `--device auto` activates GPU (~115 structures of ~250 aa).
const AUTO_GPU_SW_CELLS: u64 = 400_000_000;
/// Minimum LDDT work units (`aln_len * min(pairs, 4096)`) before `--device auto` activates GPU.
const AUTO_GPU_LDDT_WORK: u64 = 64_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceMode {
    Auto,
    Cpu,
    Gpu,
}

#[derive(Clone, Debug)]
pub struct MsaOpts {
    pub gap_open: f32,
    pub gap_extend: f32,
    pub sw_gap_open: i32,
    pub sw_gap_extend: i32,
    pub bitfactor_aa: f64,
    pub bitfactor_3di: f64,
    pub score_bias: f32,
    pub score_bias_pssm: f32,
    pub comp_bias_corr: bool,
    pub wg: bool,
    pub refine_iters: usize,
    pub refine_seed: u64,
    pub guide_tree: Option<String>,
    pub device: DeviceMode,
    pub threads: usize,
    pub fast: bool,
    pub verbosity: i32,
}

impl Default for MsaOpts {
    fn default() -> Self {
        Self {
            gap_open: 25.0,
            gap_extend: 2.0,
            sw_gap_open: 9,
            sw_gap_extend: 8,
            bitfactor_aa: 1.1,
            bitfactor_3di: 2.1,
            score_bias: 4.6,
            score_bias_pssm: -0.6,
            comp_bias_corr: true,
            wg: true,
            refine_iters: 0,
            refine_seed: 0,
            guide_tree: None,
            device: DeviceMode::Cpu,
            threads: 1,
            fast: false,
            verbosity: 3,
        }
    }
}

#[derive(Clone, Debug)]
pub enum GuideTree {
    Leaf(usize),
    Node(Box<GuideTree>, Box<GuideTree>),
}

impl GuideTree {
    pub fn to_newick(&self, names: &[String]) -> String {
        let mut out = String::new();
        self.fmt_newick(names, &mut out);
        out.push(';');
        out
    }

    fn fmt_newick(&self, names: &[String], out: &mut String) {
        match self {
            GuideTree::Leaf(idx) => out.push_str(&names[*idx]),
            GuideTree::Node(l, r) => {
                out.push('(');
                l.fmt_newick(names, out);
                out.push(',');
                r.fmt_newick(names, out);
                out.push(')');
            }
        }
    }
}

pub struct MsaResult {
    pub seq_ids: Vec<usize>,
    pub aa_rows: Vec<Vec<u8>>,
    pub s3di_rows: Vec<Vec<u8>>,
    pub newick: String,
    pub aln_len: usize,
    pub avg_lddt: Option<f64>,
}

struct Profile {
    seq_ids: Vec<usize>,
    aa_rows: Vec<Vec<u8>>,
    s3di_rows: Vec<Vec<u8>>,
    len: usize,
    aa_freq: Vec<[f32; PAD]>,
    s3di_freq: Vec<[f32; PAD]>,
    aa_pssm: Vec<[f32; PAD]>,
    s3di_pssm: Vec<[f32; PAD]>,
    occ: Vec<f32>,
}

struct SubF32 {
    aa: [[f32; ALPH]; ALPH],
    s3di: [[f32; ALPH]; ALPH],
}

impl SubF32 {
    fn from_opts(opts: &MsaOpts) -> Self {
        let m_aa = SubMatrix::blosum62(opts.bitfactor_aa);
        let m_3di = SubMatrix::mat3di(opts.bitfactor_3di);
        let mut aa = [[0f32; ALPH]; ALPH];
        let mut s3di = [[0f32; ALPH]; ALPH];
        for i in 0..ALPH {
            for j in 0..ALPH {
                aa[i][j] = m_aa.sub[i][j] as f32;
                s3di[i][j] = m_3di.sub[i][j] as f32;
            }
        }
        Self { aa, s3di }
    }
}

fn henikoff_weights(aa_rows: &[Vec<u8>], len: usize) -> Vec<f32> {
    let k = aa_rows.len();
    if k <= 1 {
        return vec![1.0; k];
    }
    let mut w = vec![0.0f64; k];
    let mut counts = [0u32; ALPH];
    let mut present_cols = 0u32;
    for c in 0..len {
        counts.fill(0);
        let mut r = 0u32;
        for row in aa_rows {
            let v = row[c];
            if v != GAP && (v as usize) < ALPH {
                let idx = v as usize;
                if counts[idx] == 0 {
                    r += 1;
                }
                counts[idx] += 1;
            }
        }
        if r <= 1 {
            continue;
        }
        present_cols += 1;
        let inv_r = 1.0 / r as f64;
        for (i, row) in aa_rows.iter().enumerate() {
            let v = row[c];
            if v != GAP && (v as usize) < ALPH {
                w[i] += inv_r / counts[v as usize] as f64;
            }
        }
    }
    if present_cols == 0 {
        return vec![1.0 / k as f32; k];
    }
    let sum: f64 = w.iter().sum();
    if sum <= 0.0 {
        return vec![1.0 / k as f32; k];
    }
    w.into_iter().map(|x| (x / sum) as f32).collect()
}

fn build_profile(
    seq_ids: Vec<usize>,
    aa_rows: Vec<Vec<u8>>,
    s3di_rows: Vec<Vec<u8>>,
    sub: &SubF32,
    use_wg: bool,
) -> Profile {
    let k = aa_rows.len();
    let len = if k == 0 { 0 } else { aa_rows[0].len() };
    let weights = if use_wg {
        henikoff_weights(&aa_rows, len)
    } else {
        vec![1.0 / k.max(1) as f32; k]
    };

    let mut aa_freq = vec![[0f32; PAD]; len];
    let mut s3di_freq = vec![[0f32; PAD]; len];
    let mut aa_pssm = vec![[0f32; PAD]; len];
    let mut s3di_pssm = vec![[0f32; PAD]; len];
    let mut occ = vec![0f32; len];

    for c in 0..len {
        let mut w_non_gap = 0f32;
        for i in 0..k {
            let va = aa_rows[i][c];
            if va != GAP && (va as usize) < ALPH {
                let wi = weights[i];
                aa_freq[c][va as usize] += wi;
                let v3 = s3di_rows[i][c];
                if v3 != GAP && (v3 as usize) < ALPH {
                    s3di_freq[c][v3 as usize] += wi;
                } else {
                    s3di_freq[c][ALPH - 1] += wi;
                }
                w_non_gap += wi;
            }
        }
        occ[c] = w_non_gap;
        if w_non_gap > 0.0 {
            let p_aa = &mut aa_pssm[c];
            let p_3d = &mut s3di_pssm[c];
            let f_aa = &aa_freq[c];
            let f_3d = &s3di_freq[c];
            for a in 0..ALPH {
                let fa = f_aa[a];
                if fa != 0.0 {
                    let row_a = &sub.aa[a];
                    for b in 0..ALPH {
                        p_aa[b] += fa * row_a[b];
                    }
                }
                let f3 = f_3d[a];
                if f3 != 0.0 {
                    let row_3 = &sub.s3di[a];
                    for b in 0..ALPH {
                        p_3d[b] += f3 * row_3[b];
                    }
                }
            }
        }
    }

    Profile {
        seq_ids,
        aa_rows,
        s3di_rows,
        len,
        aa_freq,
        s3di_freq,
        aa_pssm,
        s3di_pssm,
        occ,
    }
}

fn single_profile(db: &StructDb, idx: usize, sub: &SubF32) -> Profile {
    let aa = db.aa(idx).to_vec();
    let s3di = db.ss(idx).to_vec();
    build_profile(vec![idx], vec![aa], vec![s3di], sub, false)
}

/// Align two profiles globally with affine gap penalties (Gotoh 3-state DP)
/// and position-specific gap-open scaling so gapped columns absorb insertions cleanly.
fn align_profiles(a: &Profile, b: &Profile, opts: &MsaOpts, sub: &SubF32) -> Profile {
    let m = a.len;
    let n = b.len;
    if m == 0 {
        return build_profile(
            [a.seq_ids.clone(), b.seq_ids.clone()].concat(),
            [vec![vec![GAP; n]; a.seq_ids.len()], b.aa_rows.clone()].concat(),
            [vec![vec![GAP; n]; a.seq_ids.len()], b.s3di_rows.clone()].concat(),
            sub,
            opts.wg,
        );
    }
    if n == 0 {
        return build_profile(
            [a.seq_ids.clone(), b.seq_ids.clone()].concat(),
            [a.aa_rows.clone(), vec![vec![GAP; m]; b.seq_ids.len()]].concat(),
            [a.s3di_rows.clone(), vec![vec![GAP; m]; b.seq_ids.len()]].concat(),
            sub,
            opts.wg,
        );
    }

    let ge = opts.gap_extend;
    let go = opts.gap_open;
    let net_bias = opts.score_bias + opts.score_bias_pssm;
    let open_a: Vec<f32> = (0..m).map(|i| go * (0.5 + 0.5 * a.occ[i])).collect();
    let open_b: Vec<f32> = (0..n).map(|j| go * (0.5 + 0.5 * b.occ[j])).collect();

    let cols = n + 1;
    // Packed 1-byte traceback per cell:
    //   bits 0..2: M state predecessor  (0=M, 1=Ix, 2=Iy)
    //   bits 2..4: Ix state predecessor (0=M, 1=Ix)  -- gap in B (advance i)
    //   bits 4..6: Iy state predecessor (0=M, 2=Iy)  -- gap in A (advance j)
    let mut tb = vec![0u8; (m + 1) * cols];

    let mut m_prev = vec![NEG_INF; cols];
    let mut ix_prev = vec![NEG_INF; cols];
    let mut iy_prev = vec![NEG_INF; cols];
    let mut m_curr = vec![NEG_INF; cols];
    let mut ix_curr = vec![NEG_INF; cols];
    let mut iy_curr = vec![NEG_INF; cols];

    // End-gap-free (semi-global) initialization keeps N/C-terminal overhangs unpenalized.
    m_prev[0] = 0.0;
    for j in 1..=n {
        iy_prev[j] = if j == 1 { -ge * 0.1 } else { iy_prev[j - 1] - ge * 0.1 };
        tb[j] = 2u8 << 4;
    }

    let mut row_scores = vec![0f32; n];
    let term_ge = ge * 0.1;

    for i in 1..=m {
        profile_score_row(
            &a.s3di_freq[i - 1],
            &a.aa_freq[i - 1],
            &b.s3di_pssm,
            &b.aa_pssm,
            0.0,
            &mut row_scores,
        );
        let occ_ai = a.occ[i - 1];

        let go_a = open_a[i - 1];
        let row_tb = &mut tb[i * cols..(i + 1) * cols];

        m_curr[0] = NEG_INF;
        iy_curr[0] = NEG_INF;
        ix_curr[0] = if i == 1 { -term_ge } else { ix_prev[0] - term_ge };
        row_tb[0] = 1u8 << 2;

        let ext_y = if i == m { term_ge } else { ge };
        let op_y = if i == m { term_ge } else { go_a };

        for j in 1..n {
            let go_b = open_b[j - 1];
            let s = row_scores[j - 1] + net_bias * occ_ai * b.occ[j - 1];

            let pm = m_prev[j - 1];
            let pix = ix_prev[j - 1];
            let piy = iy_prev[j - 1];
            let (best_p, m_from) = if pm >= pix && pm >= piy {
                (pm, 0u8)
            } else if pix >= piy {
                (pix, 1u8)
            } else {
                (piy, 2u8)
            };
            m_curr[j] = best_p + s;

            let ix_from_m = m_prev[j] - go_b;
            let ix_from_ix = ix_prev[j] - ge;
            let (ix_val, ix_from) = if ix_from_m >= ix_from_ix {
                (ix_from_m, 0u8)
            } else {
                (ix_from_ix, 1u8)
            };
            ix_curr[j] = ix_val;

            let iy_from_m = m_curr[j - 1] - op_y;
            let iy_from_iy = iy_curr[j - 1] - ext_y;
            let (iy_val, iy_from) = if iy_from_m >= iy_from_iy {
                (iy_from_m, 0u8)
            } else {
                (iy_from_iy, 2u8)
            };
            iy_curr[j] = iy_val;

            row_tb[j] = m_from | (ix_from << 2) | (iy_from << 4);
        }

        // Terminal column j == n uses term_ge for gaps in B.
        {
            let j = n;
            let s = row_scores[j - 1] + net_bias * occ_ai * b.occ[j - 1];

            let pm = m_prev[j - 1];
            let pix = ix_prev[j - 1];
            let piy = iy_prev[j - 1];
            let (best_p, m_from) = if pm >= pix && pm >= piy {
                (pm, 0u8)
            } else if pix >= piy {
                (pix, 1u8)
            } else {
                (piy, 2u8)
            };
            m_curr[j] = best_p + s;

            let ix_from_m = m_prev[j] - term_ge;
            let ix_from_ix = ix_prev[j] - term_ge;
            let (ix_val, ix_from) = if ix_from_m >= ix_from_ix {
                (ix_from_m, 0u8)
            } else {
                (ix_from_ix, 1u8)
            };
            ix_curr[j] = ix_val;

            let iy_from_m = m_curr[j - 1] - op_y;
            let iy_from_iy = iy_curr[j - 1] - ext_y;
            let (iy_val, iy_from) = if iy_from_m >= iy_from_iy {
                (iy_from_m, 0u8)
            } else {
                (iy_from_iy, 2u8)
            };
            iy_curr[j] = iy_val;

            row_tb[j] = m_from | (ix_from << 2) | (iy_from << 4);
        }

        std::mem::swap(&mut m_prev, &mut m_curr);
        std::mem::swap(&mut ix_prev, &mut ix_curr);
        std::mem::swap(&mut iy_prev, &mut iy_curr);
    }

    let mut i = m;
    let mut j = n;
    let mut state: u8 = if m_prev[n] >= ix_prev[n] && m_prev[n] >= iy_prev[n] {
        0
    } else if ix_prev[n] >= iy_prev[n] {
        1
    } else {
        2
    };

    // Each op encodes: 0 = match (i-1, j-1), 1 = gap in B (i-1, -), 2 = gap in A (-, j-1).
    let mut ops: Vec<u8> = Vec::with_capacity(m + n);
    while i > 0 || j > 0 {
        let code = tb[i * cols + j];
        match state {
            0 => {
                ops.push(0);
                let prev = code & 0x3;
                i -= 1;
                j -= 1;
                state = prev;
            }
            1 => {
                ops.push(1);
                let prev = (code >> 2) & 0x3;
                i -= 1;
                state = prev;
            }
            _ => {
                ops.push(2);
                let prev = (code >> 4) & 0x3;
                j -= 1;
                state = prev;
            }
        }
    }
    ops.reverse();

    let new_len = ops.len();
    let na = a.seq_ids.len();
    let nb = b.seq_ids.len();
    let mut seq_ids = Vec::with_capacity(na + nb);
    seq_ids.extend_from_slice(&a.seq_ids);
    seq_ids.extend_from_slice(&b.seq_ids);

    let mut aa_rows = Vec::with_capacity(na + nb);
    let mut s3di_rows = Vec::with_capacity(na + nb);
    for r in 0..na {
        let src_aa = &a.aa_rows[r];
        let src_3d = &a.s3di_rows[r];
        let mut dst_aa = Vec::with_capacity(new_len);
        let mut dst_3d = Vec::with_capacity(new_len);
        let mut ai = 0usize;
        for &op in &ops {
            if op == 0 || op == 1 {
                dst_aa.push(src_aa[ai]);
                dst_3d.push(src_3d[ai]);
                ai += 1;
            } else {
                dst_aa.push(GAP);
                dst_3d.push(GAP);
            }
        }
        aa_rows.push(dst_aa);
        s3di_rows.push(dst_3d);
    }
    for r in 0..nb {
        let src_aa = &b.aa_rows[r];
        let src_3d = &b.s3di_rows[r];
        let mut dst_aa = Vec::with_capacity(new_len);
        let mut dst_3d = Vec::with_capacity(new_len);
        let mut bj = 0usize;
        for &op in &ops {
            if op == 0 || op == 2 {
                dst_aa.push(src_aa[bj]);
                dst_3d.push(src_3d[bj]);
                bj += 1;
            } else {
                dst_aa.push(GAP);
                dst_3d.push(GAP);
            }
        }
        aa_rows.push(dst_aa);
        s3di_rows.push(dst_3d);
    }

    build_profile(seq_ids, aa_rows, s3di_rows, sub, opts.wg)
}

fn compute_flat_comp_bias(
    db: &StructDb,
    sub_aa_m: &SubMatrix,
    sub_3di_m: &SubMatrix,
    threads: usize,
) -> Vec<i16> {
    let n = db.n();
    let total = db.total_residues();
    let mut flat = vec![0i16; total];
    if n == 0 || total == 0 {
        return flat;
    }
    let flat_ptr = SendPtr(flat.as_mut_ptr());
    let workers = threads.max(1).min(n);
    let next = AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..workers {
            let next = &next;
            let flat_ptr = &flat_ptr;
            s.spawn(move || {
                let mut b3 = Vec::new();
                let mut ba = Vec::new();
                loop {
                    let start = next.fetch_add(4, Ordering::Relaxed);
                    if start >= n {
                        break;
                    }
                    let end = (start + 4).min(n);
                    for i in start..end {
                        let q_aa = db.aa(i);
                        let q_3di = db.ss(i);
                        let len = q_aa.len();
                        if len == 0 {
                            continue;
                        }
                        sub_3di_m.local_bias_correction(q_3di, &mut b3, 1.0);
                        sub_aa_m.local_bias_correction(q_aa, &mut ba, 1.0);
                        let o = db.off[i];
                        // SAFETY: [db.off[i], db.off[i] + len) ranges are disjoint across i.
                        let dst = unsafe { std::slice::from_raw_parts_mut(flat_ptr.0.add(o), len) };
                        for ((d, &x), &y) in dst.iter_mut().zip(b3.iter()).zip(ba.iter()) {
                            *d = (x + y).round() as i16;
                        }
                    }
                }
            });
        }
    });
    flat
}

struct SyncConstPtrs(Vec<*const u8>);
unsafe impl Sync for SyncConstPtrs {}

fn pairwise_distance_matrix_cpu(
    db: &StructDb,
    flat_bias: Option<&[i16]>,
    sub_aa: &[i16; ALPH * ALPH],
    sub_3di: &[i16; ALPH * ALPH],
    gap_open: i32,
    gap_extend: i32,
    threads: usize,
) -> UpperDistances {
    let n = db.n();
    if n == 0 {
        return UpperDistances(Vec::new());
    }
    let workers = threads.max(1).min(n);

    // Step 1: compute diagonal self-scores SW(i, i) directly without allocating an N*(N+1)/2 i32 matrix.
    let mut self_scores = vec![1.0f64; n];
    {
        let self_ptr = SendPtr(self_scores.as_mut_ptr());
        let next = AtomicUsize::new(0);
        std::thread::scope(|s| {
            for _ in 0..workers {
                let next = &next;
                let self_ptr = &self_ptr;
                s.spawn(move || {
                    let mut h_buf = Vec::new();
                    let mut e_buf = Vec::new();
                    loop {
                        let start = next.fetch_add(4, Ordering::Relaxed);
                        if start >= n {
                            break;
                        }
                        let end = (start + 4).min(n);
                        for i in start..end {
                            let q_aa = db.aa(i);
                            let q_3di = db.ss(i);
                            let q_bias = flat_bias.map(|fb| {
                                let o = db.off[i];
                                &fb[o..o + q_aa.len()]
                            });
                            let sc = sw_single_score(
                                q_aa,
                                q_3di,
                                q_bias,
                                q_aa,
                                q_3di,
                                sub_aa,
                                sub_3di,
                                gap_open,
                                gap_extend,
                                &mut h_buf,
                                &mut e_buf,
                            );
                            // SAFETY: each index i is written by at most one worker.
                            unsafe { *self_ptr.0.add(i) = sc.max(1) as f64 };
                        }
                    }
                });
            }
        });
    }

    // Step 2: compute strict upper triangle (j > i) directly into UpperDistances rows.
    // Pre-sort targets once by length so each SIMD block of W=16/32 targets has minimal length
    // spread (mostly unmasked 0..min_t), while NEVER swapping (i, j) -> (j, i) since q_bias is query-only.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_unstable_by_key(|&j| (db.len[j], j));
    let sorted_aa = SyncConstPtrs(order.iter().map(|&j| db.aa(j).as_ptr()).collect());
    let sorted_3di = SyncConstPtrs(order.iter().map(|&j| db.ss(j).as_ptr()).collect());
    let sorted_lens: Vec<i32> = order.iter().map(|&j| db.len[j] as i32).collect();

    let mut dist: Vec<Vec<f64>> = (0..n).map(|_| Vec::new()).collect();
    if n > 1 {
        let dist_ptr = SendPtr(dist.as_mut_ptr());
        let next = AtomicUsize::new(0);
        let row_workers = threads.max(1).min(n - 1);
        std::thread::scope(|s| {
            for _ in 0..row_workers {
                let next = &next;
                let dist_ptr = &dist_ptr;
                let order = &order;
                let sorted_aa = &sorted_aa;
                let sorted_3di = &sorted_3di;
                let sorted_lens = &sorted_lens;
                let self_scores = &self_scores;
                s.spawn(move || {
                    let mut t_aa: Vec<*const u8> = Vec::with_capacity(n);
                    let mut t_3di: Vec<*const u8> = Vec::with_capacity(n);
                    let mut t_lens: Vec<i32> = Vec::with_capacity(n);
                    let mut t_orig: Vec<usize> = Vec::with_capacity(n);
                    let mut scores: Vec<i32> = Vec::with_capacity(n);
                    let mut scratch = SwScratch::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i + 1 >= n {
                            break;
                        }
                        let t_cnt = n - 1 - i;
                        t_aa.clear();
                        t_3di.clear();
                        t_lens.clear();
                        t_orig.clear();
                        for (pos, &j) in order.iter().enumerate() {
                            if j > i {
                                t_aa.push(sorted_aa.0[pos]);
                                t_3di.push(sorted_3di.0[pos]);
                                t_lens.push(sorted_lens[pos]);
                                t_orig.push(j);
                            }
                        }
                        debug_assert_eq!(t_orig.len(), t_cnt);
                        scores.resize(t_cnt, 0);
                        let q_aa = db.aa(i);
                        let q_3di = db.ss(i);
                        let q_bias = flat_bias.map(|fb| {
                            let o = db.off[i];
                            &fb[o..o + q_aa.len()]
                        });
                        sw_batch_scores_scratch(
                            q_aa,
                            q_3di,
                            q_bias,
                            &t_aa,
                            &t_3di,
                            &t_lens,
                            sub_aa,
                            sub_3di,
                            gap_open,
                            gap_extend,
                            &mut scores[..t_cnt],
                            &mut scratch,
                        );
                        let self_i = self_scores[i];
                        let mut upper = vec![0.0f64; t_cnt];
                        for (&j, &sc) in t_orig.iter().zip(scores[..t_cnt].iter()) {
                            let raw = sc.max(0) as f64;
                            let denom = self_i.min(self_scores[j]).max(1.0);
                            let sim = (raw / denom).clamp(0.0, 1.0);
                            upper[j - i - 1] = 1.0 - sim;
                        }
                        // SAFETY: each row i is written by at most one worker.
                        unsafe { *dist_ptr.0.add(i) = upper };
                    }
                });
            }
        });
    }
    UpperDistances(dist)
}

pub fn pairwise_sw_scores_cpu(
    db: &StructDb,
    flat_bias: Option<&[i16]>,
    sub_aa: &[i16; ALPH * ALPH],
    sub_3di: &[i16; ALPH * ALPH],
    gap_open: i32,
    gap_extend: i32,
    threads: usize,
) -> Vec<Vec<i32>> {
    let n = db.n();
    let all_ptrs_aa: Vec<usize> = (0..n).map(|i| db.aa(i).as_ptr() as usize).collect();
    let all_ptrs_3di: Vec<usize> = (0..n).map(|i| db.ss(i).as_ptr() as usize).collect();
    let all_lens: Vec<i32> = (0..n).map(|i| db.aa(i).len() as i32).collect();

    par_map(n, threads, 1, |_tid, i| {
        let q_aa = db.aa(i);
        let q_3di = db.ss(i);
        let q_bias = flat_bias.map(|fb| {
            let o = db.off[i];
            &fb[o..o + q_aa.len()]
        });
        let t_cnt = n - i;
        let t_aa: Vec<*const u8> = all_ptrs_aa[i..n].iter().map(|&a| a as *const u8).collect();
        let t_3di: Vec<*const u8> = all_ptrs_3di[i..n].iter().map(|&a| a as *const u8).collect();
        let t_lens = &all_lens[i..n];
        let mut scores = vec![0i32; t_cnt];
        sw_batch_scores(
            q_aa,
            q_3di,
            q_bias,
            &t_aa,
            &t_3di,
            t_lens,
            sub_aa,
            sub_3di,
            gap_open,
            gap_extend,
            &mut scores,
        );
        scores
    })
}

fn total_upper_dp_cells(db: &StructDb) -> u64 {
    let n = db.n();
    let mut sum_l = 0u64;
    let mut sum_l2 = 0u64;
    for i in 0..n {
        let l = db.len[i] as u64;
        sum_l += l;
        sum_l2 += l * l;
    }
    (sum_l * sum_l + sum_l2) / 2
}

fn pairwise_distance_matrix(db: &StructDb, opts: &MsaOpts) -> Result<UpperDistances, String> {
    let sub_aa_m = SubMatrix::blosum62(opts.bitfactor_aa);
    let sub_3di_m = SubMatrix::mat3di(opts.bitfactor_3di);
    let sub_aa = sub_aa_m.flat_i16();
    let sub_3di = sub_3di_m.flat_i16();

    let flat_bias = if opts.comp_bias_corr {
        Some(compute_flat_comp_bias(db, &sub_aa_m, &sub_3di_m, opts.threads))
    } else {
        None
    };

    match opts.device {
        DeviceMode::Cpu => Ok(pairwise_distance_matrix_cpu(
            db,
            flat_bias.as_deref(),
            &sub_aa,
            &sub_3di,
            opts.sw_gap_open,
            opts.sw_gap_extend,
            opts.threads,
        )),
        DeviceMode::Gpu => {
            let (r, info) = gpu_sw_allpairs(
                db,
                flat_bias.as_deref(),
                &sub_aa,
                &sub_3di,
                opts.sw_gap_open,
                opts.sw_gap_extend,
            )?;
            if opts.verbosity >= 3 {
                eprintln!(
                    "foldmason-fast: GPU pairwise SW on {} ({}, sm_{}{})",
                    info.name, info.flavor, info.cc_major, info.cc_minor
                );
            }
            Ok(normalize_scores(r))
        }
        DeviceMode::Auto => {
            let cells = total_upper_dp_cells(db);
            if cells >= AUTO_GPU_SW_CELLS && gpu::gpu_available().is_some() {
                match gpu_sw_allpairs(
                    db,
                    flat_bias.as_deref(),
                    &sub_aa,
                    &sub_3di,
                    opts.sw_gap_open,
                    opts.sw_gap_extend,
                ) {
                    Ok((r, info)) => {
                        if opts.verbosity >= 3 {
                            eprintln!(
                                "foldmason-fast: GPU pairwise SW on {} ({}, sm_{}{})",
                                info.name, info.flavor, info.cc_major, info.cc_minor
                            );
                        }
                        Ok(normalize_scores(r))
                    }
                    Err(e) => {
                        if opts.verbosity >= 2 {
                            eprintln!("foldmason-fast: GPU SW fallback to CPU ({})", e);
                        }
                        Ok(pairwise_distance_matrix_cpu(
                            db,
                            flat_bias.as_deref(),
                            &sub_aa,
                            &sub_3di,
                            opts.sw_gap_open,
                            opts.sw_gap_extend,
                            opts.threads,
                        ))
                    }
                }
            } else {
                Ok(pairwise_distance_matrix_cpu(
                    db,
                    flat_bias.as_deref(),
                    &sub_aa,
                    &sub_3di,
                    opts.sw_gap_open,
                    opts.sw_gap_extend,
                    opts.threads,
                ))
            }
        }
    }
}

// Row i stores d(i, i+1)..d(i, n-1). The diagonal is never read by
// UPGMA. Consume each integer row as soon as its normalized row is ready.
struct UpperDistances(Vec<Vec<f64>>);

impl UpperDistances {
    #[cfg(test)]
    #[inline]
    fn get(&self, a: usize, b: usize) -> f64 {
        debug_assert_ne!(a, b);
        let (i, j) = if a < b { (a, b) } else { (b, a) };
        self.0[i][j - i - 1]
    }
}

fn normalize_scores(rows: Vec<Vec<i32>>) -> UpperDistances {
    let self_scores: Vec<_> = rows.iter().map(|r| r[0].max(1) as f64).collect();
    let mut dist = Vec::with_capacity(rows.len());
    for (i, row) in rows.into_iter().enumerate() {
        let mut upper = Vec::with_capacity(self_scores.len() - i - 1);
        for j in (i + 1)..self_scores.len() {
            let raw = row[j - i].max(0) as f64;
            let denom = self_scores[i].min(self_scores[j]).max(1.0);
            let sim = (raw / denom).clamp(0.0, 1.0);
            upper.push(1.0 - sim);
        }
        dist.push(upper);
    }
    UpperDistances(dist)
}

#[inline]
fn recompute_upgma_row(i: usize, row: &[f64], active_after: &[usize]) -> (f64, usize) {
    let mut bd = f64::INFINITY;
    let mut bj = 0usize;
    let base = i + 1;
    for &j in active_after {
        let d = row[j - base];
        if d < bd {
            bd = d;
            bj = j;
        }
    }
    (bd, bj)
}

fn build_upgma_tree(mut dist: UpperDistances) -> GuideTree {
    let n = dist.0.len();
    if n <= 1 {
        return GuideTree::Leaf(0);
    }
    let mut active_list: Vec<usize> = (0..n).collect();
    let mut sizes = vec![1usize; n];
    let mut nodes: Vec<Option<GuideTree>> = (0..n).map(|i| Some(GuideTree::Leaf(i))).collect();

    // Per-row cached minimum over active j > i, preserving exact (d asc, i asc, j asc) tie-breaking.
    let mut row_min_d = vec![f64::INFINITY; n];
    let mut row_min_j = vec![0usize; n];
    for i in 0..n {
        let mut bd = f64::INFINITY;
        let mut bj = 0usize;
        for (offset, &d) in dist.0[i].iter().enumerate() {
            if d < bd {
                bd = d;
                bj = i + 1 + offset;
            }
        }
        row_min_d[i] = bd;
        row_min_j[i] = bj;
    }

    for _step in 0..(n - 1) {
        let mut best_pos_i = 0usize;
        let mut best_i = active_list[0];
        let mut best_j = active_list[1];
        let mut best_d = f64::INFINITY;
        for (pos, &i) in active_list.iter().enumerate() {
            let d = row_min_d[i];
            if d < best_d {
                best_d = d;
                best_pos_i = pos;
                best_i = i;
                best_j = row_min_j[i];
            }
        }
        let pos_j = best_pos_i
            + 1
            + active_list[best_pos_i + 1..]
                .binary_search(&best_j)
                .expect("best_j must remain active");
        let li = nodes[best_i].take().unwrap();
        let lj = nodes[best_j].take().unwrap();
        let si = sizes[best_i] as f64;
        let sj = sizes[best_j] as f64;
        let ssum = si + sj;
        active_list.remove(pos_j);

        // Active k < best_i: update dist(k, best_i) and refresh row_min[k].
        // When row_min_j[k] was best_i or best_j, every active m < best_i had old_d(k, m) > old_min_d
        // (and for m > best_i, old_d(k, m) >= old_min_d), so dk <= old_min_d proves (dk, best_i) is
        // the exact new minimum without rescanning row k.
        for idx_k in 0..best_pos_i {
            let k = active_list[idx_k];
            let dk = (si * dist.0[k][best_i - k - 1] + sj * dist.0[k][best_j - k - 1]) / ssum;
            dist.0[k][best_i - k - 1] = dk;
            let rj = row_min_j[k];
            if rj == best_i || rj == best_j {
                if dk <= row_min_d[k] {
                    row_min_d[k] = dk;
                    row_min_j[k] = best_i;
                } else {
                    let (kd, kj) = recompute_upgma_row(k, &dist.0[k], &active_list[idx_k + 1..]);
                    row_min_d[k] = kd;
                    row_min_j[k] = kj;
                }
            } else if dk < row_min_d[k] || (dk == row_min_d[k] && best_i < rj) {
                row_min_d[k] = dk;
                row_min_j[k] = best_i;
            }
        }

        // Active k > best_i: update dist(best_i, k) while finding row_min[best_i] in one pass,
        // and rescan any k in (best_i, best_j) whose cached argmin was best_j.
        let mut bd = f64::INFINITY;
        let mut bj = 0usize;
        for idx_k in (best_pos_i + 1)..active_list.len() {
            let k = active_list[idx_k];
            let d_jk = if idx_k < pos_j {
                dist.0[k][best_j - k - 1]
            } else {
                dist.0[best_j][k - best_j - 1]
            };
            let dk = (si * dist.0[best_i][k - best_i - 1] + sj * d_jk) / ssum;
            dist.0[best_i][k - best_i - 1] = dk;
            if dk < bd {
                bd = dk;
                bj = k;
            }
            if idx_k < pos_j && row_min_j[k] == best_j {
                let (kd, kj) = recompute_upgma_row(k, &dist.0[k], &active_list[idx_k + 1..]);
                row_min_d[k] = kd;
                row_min_j[k] = kj;
            }
        }
        row_min_d[best_i] = bd;
        row_min_j[best_i] = bj;

        nodes[best_i] = Some(GuideTree::Node(Box::new(li), Box::new(lj)));
        sizes[best_i] += sizes[best_j];
    }

    if let Some(node) = nodes.into_iter().flatten().next() {
        return node;
    }
    GuideTree::Leaf(0)
}

fn parse_newick(s: &str, names: &[String]) -> Result<GuideTree, String> {
    let name_to_idx: HashMap<&str, usize> = names
        .iter()
        .enumerate()
        .map(|(i, nm)| (nm.as_str(), i))
        .collect();
    let bytes = s.trim().as_bytes();
    let mut pos = 0usize;

    fn parse_node(
        bytes: &[u8],
        pos: &mut usize,
        name_to_idx: &HashMap<&str, usize>,
    ) -> Result<GuideTree, String> {
        while *pos < bytes.len() && bytes[*pos].is_ascii_whitespace() {
            *pos += 1;
        }
        if *pos >= bytes.len() {
            return Err("unexpected end of Newick tree".to_string());
        }
        if bytes[*pos] == b'(' {
            *pos += 1;
            let mut children = Vec::new();
            loop {
                children.push(parse_node(bytes, pos, name_to_idx)?);
                while *pos < bytes.len() && bytes[*pos].is_ascii_whitespace() {
                    *pos += 1;
                }
                if *pos < bytes.len() && bytes[*pos] == b',' {
                    *pos += 1;
                    continue;
                }
                if *pos < bytes.len() && bytes[*pos] == b')' {
                    *pos += 1;
                    break;
                }
                return Err(format!("expected ',' or ')' in Newick at byte {}", *pos));
            }
            // Skip optional internal label and branch length.
            while *pos < bytes.len() && !matches!(bytes[*pos], b',' | b')' | b';') {
                *pos += 1;
            }
            if children.is_empty() {
                return Err("empty internal node in Newick tree".to_string());
            }
            let mut iter = children.into_iter();
            let mut acc = iter.next().unwrap();
            for c in iter {
                acc = GuideTree::Node(Box::new(acc), Box::new(c));
            }
            Ok(acc)
        } else {
            let start = *pos;
            while *pos < bytes.len() && !matches!(bytes[*pos], b':' | b',' | b')' | b';') {
                *pos += 1;
            }
            let raw = std::str::from_utf8(&bytes[start..*pos])
                .map_err(|_| "invalid UTF-8 in Newick leaf label".to_string())?
                .trim();
            // Skip optional branch length.
            if *pos < bytes.len() && bytes[*pos] == b':' {
                while *pos < bytes.len() && !matches!(bytes[*pos], b',' | b')' | b';') {
                    *pos += 1;
                }
            }
            let &idx = name_to_idx
                .get(raw)
                .ok_or_else(|| format!("Newick leaf '{}' not found in input structures", raw))?;
            Ok(GuideTree::Leaf(idx))
        }
    }

    parse_node(bytes, &mut pos, &name_to_idx)
}

fn tree_leaves(tree: &GuideTree) -> usize {
    match tree {
        GuideTree::Leaf(_) => 1,
        GuideTree::Node(l, r) => tree_leaves(l) + tree_leaves(r),
    }
}

fn progressive_align_par(
    tree: &GuideTree,
    db: &StructDb,
    opts: &MsaOpts,
    sub: &SubF32,
    threads: usize,
) -> Profile {
    match tree {
        GuideTree::Leaf(idx) => single_profile(db, *idx, sub),
        GuideTree::Node(left, right) => {
            let (pa, pb) = if threads > 1 {
                let nl = tree_leaves(left);
                let nr = tree_leaves(right);
                if nl >= 2 && nr >= 2 {
                    let tl = ((threads * nl) / (nl + nr)).clamp(1, threads - 1);
                    let tr = threads - tl;
                    std::thread::scope(|s| {
                        let h = s.spawn(|| progressive_align_par(left, db, opts, sub, tl));
                        let pb = progressive_align_par(right, db, opts, sub, tr);
                        let pa = h.join().expect("progressive_align worker panicked");
                        (pa, pb)
                    })
                } else {
                    let pa = progressive_align_par(left, db, opts, sub, threads);
                    let pb = progressive_align_par(right, db, opts, sub, threads);
                    (pa, pb)
                }
            } else {
                let pa = progressive_align_par(left, db, opts, sub, 1);
                let pb = progressive_align_par(right, db, opts, sub, 1);
                (pa, pb)
            };
            align_profiles(&pa, &pb, opts, sub)
        }
    }
}

fn progressive_align(tree: &GuideTree, db: &StructDb, opts: &MsaOpts, sub: &SubF32) -> Profile {
    progressive_align_par(tree, db, opts, sub, opts.threads)
}

/// Fast average pairwise C-alpha LDDT (thresholds 0.5, 1.0, 2.0, 4.0 Å; radius 15 Å)
/// across all aligned columns.
pub fn compute_msa_lddt(db: &StructDb, seq_ids: &[usize], aa_rows: &[Vec<u8>]) -> f64 {
    compute_msa_lddt_cpu(db, seq_ids, aa_rows, 1)
}

fn compute_msa_lddt_cpu(
    db: &StructDb,
    seq_ids: &[usize],
    aa_rows: &[Vec<u8>],
    threads: usize,
) -> f64 {
    let k = seq_ids.len();
    if k < 2 || aa_rows.is_empty() {
        return 0.0;
    }
    let aln_len = aa_rows[0].len();
    if aln_len == 0 {
        return 0.0;
    }
    // Map (row, col) -> residue index in that structure's C-alpha array (flat layout).
    let mut col_res = vec![-1i32; k * aln_len];
    for (r, row) in aa_rows.iter().enumerate().take(k) {
        let mut idx = 0i32;
        let out_row = &mut col_res[r * aln_len..(r + 1) * aln_len];
        for (c, &aa) in row.iter().enumerate().take(aln_len) {
            if aa != GAP {
                out_row[c] = idx;
                idx += 1;
            }
        }
    }

    const R_CUT2: f32 = 15.0 * 15.0;
    let max_pairs = 4096usize;
    let total_pairs = k * (k - 1) / 2;
    let stride = if total_pairs > max_pairs {
        total_pairs.div_ceil(max_pairs)
    } else {
        1
    };

    let per_col: Vec<(u64, u64, bool)> = par_map(aln_len, threads, 4, |_tid, c| {
        let mut occupied: Vec<(usize, usize)> = Vec::with_capacity(k);
        for r in 0..k {
            let ri = col_res[r * aln_len + c];
            if ri >= 0 {
                occupied.push((r, ri as usize));
            }
        }
        if occupied.len() < 2 {
            return (0, 0, false);
        }
        let mut preserved = 0u64;
        let mut total = 0u64;
        let mut pair_idx = 0usize;
        let mut neighbors: Vec<(usize, f32)> = Vec::with_capacity(64);
        for (a, &(ra, ia)) in occupied.iter().enumerate() {
            let ca_a = db.ca_coords(seq_ids[ra]);
            if ia >= ca_a.len() {
                continue;
            }
            let pa = ca_a[ia];
            let res_a = &col_res[ra * aln_len..(ra + 1) * aln_len];
            // Hoist a-side 15A neighbor filter and sqrt outside partner loop b.
            neighbors.clear();
            for (c2, &ia2) in res_a.iter().enumerate() {
                if c2 == c || ia2 < 0 {
                    continue;
                }
                let ia2u = ia2 as usize;
                if ia2u >= ca_a.len() {
                    continue;
                }
                let qa = ca_a[ia2u];
                let dx_a = pa[0] - qa[0];
                let dy_a = pa[1] - qa[1];
                let dz_a = pa[2] - qa[2];
                let d2_a = dx_a * dx_a + dy_a * dy_a + dz_a * dz_a;
                if d2_a < R_CUT2 {
                    neighbors.push((c2, d2_a.sqrt()));
                }
            }
            for &(rb, ib) in occupied.iter().skip(a + 1) {
                pair_idx += 1;
                if stride > 1 && !pair_idx.is_multiple_of(stride) {
                    continue;
                }
                let ca_b = db.ca_coords(seq_ids[rb]);
                if ib >= ca_b.len() {
                    continue;
                }
                let pb = ca_b[ib];
                let res_b = &col_res[rb * aln_len..(rb + 1) * aln_len];
                for &(c2, d_a) in &neighbors {
                    let ib2 = res_b[c2];
                    if ib2 < 0 {
                        continue;
                    }
                    let ib2u = ib2 as usize;
                    if ib2u >= ca_b.len() {
                        continue;
                    }
                    let qb = ca_b[ib2u];
                    let dx_b = pb[0] - qb[0];
                    let dy_b = pb[1] - qb[1];
                    let dz_b = pb[2] - qb[2];
                    let d_b = (dx_b * dx_b + dy_b * dy_b + dz_b * dz_b).sqrt();
                    let diff = (d_a - d_b).abs();
                    total += 4;
                    if diff < 0.5 {
                        preserved += 4;
                    } else if diff < 1.0 {
                        preserved += 3;
                    } else if diff < 2.0 {
                        preserved += 2;
                    } else if diff < 4.0 {
                        preserved += 1;
                    }
                }
            }
        }
        (preserved, total, true)
    });

    let mut col_sum = 0.0f64;
    let mut cols_used = 0usize;
    for (preserved, total, used) in per_col {
        if used {
            cols_used += 1;
            if total > 0 {
                col_sum += preserved as f64 / total as f64;
            }
        }
    }
    if cols_used == 0 {
        0.0
    } else {
        col_sum / cols_used as f64
    }
}

fn compute_msa_lddt_opts(
    db: &StructDb,
    seq_ids: &[usize],
    aa_rows: &[Vec<u8>],
    opts: &MsaOpts,
) -> Result<f64, String> {
    let k = seq_ids.len();
    let aln_len = aa_rows.first().map_or(0, Vec::len);
    match opts.device {
        DeviceMode::Cpu => Ok(compute_msa_lddt_cpu(db, seq_ids, aa_rows, opts.threads)),
        DeviceMode::Gpu => gpu_compute_msa_lddt(db, seq_ids, aa_rows, GAP),
        DeviceMode::Auto => {
            let pairs = (k * k.saturating_sub(1) / 2).min(4096) as u64;
            let work = (aln_len as u64).saturating_mul(pairs);
            if work >= AUTO_GPU_LDDT_WORK && gpu::gpu_available().is_some() {
                match gpu_compute_msa_lddt(db, seq_ids, aa_rows, GAP) {
                    Ok(v) => Ok(v),
                    Err(_) => Ok(compute_msa_lddt_cpu(db, seq_ids, aa_rows, opts.threads)),
                }
            } else {
                Ok(compute_msa_lddt_cpu(db, seq_ids, aa_rows, opts.threads))
            }
        }
    }
}

fn strip_all_gap_cols(aa_rows: &mut [Vec<u8>], s3di_rows: &mut [Vec<u8>]) {
    if aa_rows.is_empty() {
        return;
    }
    let len = aa_rows[0].len();
    let mut keep = vec![false; len];
    let mut kept = 0usize;
    for c in 0..len {
        if aa_rows.iter().any(|r| r[c] != GAP) {
            keep[c] = true;
            kept += 1;
        }
    }
    if kept == len {
        return;
    }
    for row in aa_rows.iter_mut() {
        let mut nr = Vec::with_capacity(kept);
        for (c, &v) in row.iter().enumerate() {
            if keep[c] {
                nr.push(v);
            }
        }
        *row = nr;
    }
    for row in s3di_rows.iter_mut() {
        let mut nr = Vec::with_capacity(kept);
        for (c, &v) in row.iter().enumerate() {
            if keep[c] {
                nr.push(v);
            }
        }
        *row = nr;
    }
}

fn refine_profile(
    db: &StructDb,
    mut prof: Profile,
    opts: &MsaOpts,
    sub: &SubF32,
) -> Result<(Profile, f64), String> {
    let k = prof.seq_ids.len();
    let mut best_lddt = compute_msa_lddt_opts(db, &prof.seq_ids, &prof.aa_rows, opts)?;
    if k < 3 || opts.refine_iters == 0 {
        return Ok((prof, best_lddt));
    }
    let mut rng = if opts.refine_seed == 0 {
        0x9e37_79b9_7f4a_7c15u64
    } else {
        opts.refine_seed
    };
    let mut next_rand = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };

    for _iter in 0..opts.refine_iters {
        let mut mask = vec![false; k];
        let mut na = 0usize;
        for m in &mut mask {
            if next_rand() & 1 == 0 {
                *m = true;
                na += 1;
            }
        }
        if na == 0 || na == k {
            mask[0] = true;
            mask[k - 1] = false;
        }
        let mut a_ids = Vec::new();
        let mut a_aa = Vec::new();
        let mut a_3di = Vec::new();
        let mut b_ids = Vec::new();
        let mut b_aa = Vec::new();
        let mut b_3di = Vec::new();
        for (r, &is_a) in mask.iter().enumerate().take(k) {
            if is_a {
                a_ids.push(prof.seq_ids[r]);
                a_aa.push(prof.aa_rows[r].clone());
                a_3di.push(prof.s3di_rows[r].clone());
            } else {
                b_ids.push(prof.seq_ids[r]);
                b_aa.push(prof.aa_rows[r].clone());
                b_3di.push(prof.s3di_rows[r].clone());
            }
        }
        strip_all_gap_cols(&mut a_aa, &mut a_3di);
        strip_all_gap_cols(&mut b_aa, &mut b_3di);
        let pa = build_profile(a_ids, a_aa, a_3di, sub, opts.wg);
        let pb = build_profile(b_ids, b_aa, b_3di, sub, opts.wg);
        let cand = align_profiles(&pa, &pb, opts, sub);
        let lddt = compute_msa_lddt_opts(db, &cand.seq_ids, &cand.aa_rows, opts)?;
        if lddt > best_lddt + 1e-6 {
            best_lddt = lddt;
            prof = cand;
        }
    }
    Ok((prof, best_lddt))
}

fn experimental_or_standard_tree(db: &StructDb, opts: &MsaOpts) -> Result<GuideTree, String> {
    #[cfg(feature = "experimental-stock-guide")]
    if opts.guide_tree.is_none() {
        if opts.device == DeviceMode::Gpu {
            return Err("experimental stock guide requires CPU".into());
        }
        let (_, _, scores) = stock_guide::scores(db, opts)?;
        return Ok(stock_guide::tree(&scores));
    }
    let dist = pairwise_distance_matrix(db, opts)?;
    if opts.verbosity >= 3 {
        eprintln!("Generating guide tree");
    }
    Ok(build_upgma_tree(dist))
}

pub fn run_structuremsa(db: &StructDb, opts: &MsaOpts) -> Result<MsaResult, String> {
    let n = db.n();
    if n == 0 {
        return Err("no valid protein structures provided".to_string());
    }
    if opts.device == DeviceMode::Gpu && gpu::gpu_available().is_none() {
        return Err(format!(
            "--device gpu requested but no usable CUDA GPU/shim is available: {}",
            gpu::gpu_probe_error()
        ));
    }
    let names: Vec<String> = (0..n).map(|i| db.names[i].clone()).collect();
    let sub = SubF32::from_opts(opts);

    if n == 1 {
        let p = single_profile(db, 0, &sub);
        let nw = GuideTree::Leaf(0).to_newick(&names);
        return Ok(MsaResult {
            aln_len: p.len,
            seq_ids: p.seq_ids,
            aa_rows: p.aa_rows,
            s3di_rows: p.s3di_rows,
            newick: nw,
            avg_lddt: None,
        });
    }

    let tree = if let Some(ref gt_path) = opts.guide_tree {
        let text = std::fs::read_to_string(gt_path)
            .map_err(|e| format!("failed to read guide tree '{}': {}", gt_path, e))?;
        parse_newick(&text, &names)?
    } else {
        if opts.verbosity >= 3 {
            eprintln!("Performing initial all vs all alignments");
        }
        experimental_or_standard_tree(db, opts)?
    };

    let newick = tree.to_newick(&names);
    if opts.verbosity >= 3 {
        eprintln!("Begin progressive alignment");
    }
    let prof = progressive_align(&tree, db, opts, &sub);
    let (prof, avg_lddt) = if opts.refine_iters > 0 {
        let (p, score) = refine_profile(db, prof, opts, &sub)?;
        (p, Some(score))
    } else {
        (prof, None)
    };

    #[cfg(feature = "experimental-stock-guide")]
    let prof = {
        let mut p = prof;
        stock_guide::order_rows(&tree, &mut p, n);
        p
    };

    let aln_len = if prof.aa_rows.is_empty() {
        0
    } else {
        prof.aa_rows[0].len()
    };

    Ok(MsaResult {
        seq_ids: prof.seq_ids,
        aa_rows: prof.aa_rows,
        s3di_rows: prof.s3di_rows,
        newick,
        aln_len,
        avg_lddt,
    })
}

fn write_fasta(path: &Path, db: &StructDb, seq_ids: &[usize], rows: &[Vec<u8>]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create dir '{}': {}", parent.display(), e))?;
        }
    }
    let f = File::create(path)
        .map_err(|e| format!("failed to create '{}': {}", path.display(), e))?;
    let mut w = BufWriter::new(f);
    let mut line = Vec::with_capacity(rows.first().map_or(0, |r| r.len()) + 2);
    for (&id, row) in seq_ids.iter().zip(rows.iter()) {
        w.write_all(b">")
            .and_then(|_| w.write_all(db.names[id].as_bytes()))
            .and_then(|_| w.write_all(b"\n"))
            .map_err(|e| format!("write failed '{}': {}", path.display(), e))?;
        line.clear();
        for &v in row {
            if v == GAP {
                line.push(b'-');
            } else if (v as usize) < ALPH {
                line.push(NUM2AA[v as usize]);
            } else {
                line.push(b'X');
            }
        }
        line.push(b'\n');
        w.write_all(&line)
            .map_err(|e| format!("write failed '{}': {}", path.display(), e))?;
    }
    w.flush()
        .map_err(|e| format!("flush failed '{}': {}", path.display(), e))
}

pub fn write_msa_outputs(out_prefix: &str, db: &StructDb, res: &MsaResult) -> Result<(), String> {
    let aa_path = format!("{}_aa.fa", out_prefix);
    let s3di_path = format!("{}_3di.fa", out_prefix);
    let nw_path = format!("{}.nw", out_prefix);

    write_fasta(Path::new(&aa_path), db, &res.seq_ids, &res.aa_rows)?;
    write_fasta(Path::new(&s3di_path), db, &res.seq_ids, &res.s3di_rows)?;
    let mut nw_file = File::create(&nw_path)
        .map_err(|e| format!("failed to create '{}': {}", nw_path, e))?;
    nw_file
        .write_all(res.newick.as_bytes())
        .and_then(|_| {
            if cfg!(feature = "experimental-stock-guide") {
                Ok(())
            } else {
                nw_file.write_all(b"\n")
            }
        })
        .map_err(|e| format!("write failed '{}': {}", nw_path, e))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matrix::build_aa2num;
    use crate::structure::EncodedChain;

    fn make_synthetic_db(lens: &[usize]) -> StructDb {
        let aa2num = build_aa2num();
        let mut db = StructDb::empty();
        let mut rng = 0x1234_5678_9abc_def0u64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        for (idx, &l) in lens.iter().enumerate() {
            let mut aa = Vec::with_capacity(l);
            let mut ss = Vec::with_capacity(l);
            let mut ca = Vec::with_capacity(l);
            for p in 0..l {
                aa.push(NUM2AA[(next() % 20) as usize]);
                ss.push(NUM2AA[(next() % 20) as usize]);
                let t = p as f32 * 0.5 + idx as f32 * 0.13;
                ca.push([t.cos() * 8.0 + (idx as f32) * 0.2, t.sin() * 8.0, p as f32 * 1.5]);
            }
            db.push_chain(
                idx as u32,
                EncodedChain {
                    name: format!("s{}", idx),
                    header: format!("s{}", idx),
                    aa,
                    ss,
                    ca,
                },
                idx as u32,
                &aa2num,
            );
        }
        db
    }

    fn naive_upgma(n: usize, dist_in: &[f64]) -> GuideTree {
        if n == 1 {
            return GuideTree::Leaf(0);
        }
        let mut dist = dist_in.to_vec();
        let mut active = vec![true; n];
        let mut sizes = vec![1usize; n];
        let mut nodes: Vec<Option<GuideTree>> = (0..n).map(|i| Some(GuideTree::Leaf(i))).collect();
        for _ in 0..(n - 1) {
            let (mut bi, mut bj, mut bd) = (0, 1, f64::INFINITY);
            for i in 0..n {
                if !active[i] {
                    continue;
                }
                for j in (i + 1)..n {
                    if active[j] && dist[i * n + j] < bd {
                        bd = dist[i * n + j];
                        bi = i;
                        bj = j;
                    }
                }
            }
            let li = nodes[bi].take().unwrap();
            let lj = nodes[bj].take().unwrap();
            let si = sizes[bi] as f64;
            let sj = sizes[bj] as f64;
            for k in 0..n {
                if !active[k] || k == bi || k == bj {
                    continue;
                }
                let dk = (si * dist[bi * n + k] + sj * dist[bj * n + k]) / (si + sj);
                dist[bi * n + k] = dk;
                dist[k * n + bi] = dk;
            }
            nodes[bi] = Some(GuideTree::Node(Box::new(li), Box::new(lj)));
            sizes[bi] += sizes[bj];
            active[bj] = false;
        }
        nodes.into_iter().flatten().next().unwrap()
    }

    fn pack(n: usize, square: &[f64]) -> UpperDistances {
        UpperDistances((0..n).map(|i| square[i*n+i+1..(i+1)*n].to_vec()).collect())
    }

    #[test]
    fn consuming_triangle_matches_dense_normalization_and_tree() {
        for n in [1usize, 2, 3, 7, 16, 31, 64] {
            let names: Vec<_> = (0..n).map(|i| format!("n{i}")).collect();
            for seed in 0..8 {
                let rows: Vec<Vec<i32>> = (0..n).map(|i| {
                    (i..n).map(|j| ((17*i + 31*j + i*j) * seed % 23) as i32 - 4).collect()
                }).collect();
                let mut square = vec![0.0; n*n];
                for i in 0..n {
                    for j in i+1..n {
                        let denom = rows[i][0].min(rows[j][0]).max(1) as f64;
                        let raw = rows[i][j-i].max(0) as f64;
                        let d = 1.0 - (raw / denom).clamp(0.0, 1.0);
                        square[i*n+j] = d;
                        square[j*n+i] = d;
                    }
                }
                let upper = normalize_scores(rows);
                assert_eq!(upper.0.iter().map(Vec::len).sum::<usize>(), n*(n-1)/2);
                for i in 0..n {
                    for j in i+1..n {
                        assert_eq!(upper.get(i, j).to_bits(), square[i*n+j].to_bits());
                        assert_eq!(upper.get(j, i).to_bits(), square[i*n+j].to_bits());
                    }
                }
                assert_eq!(
                    build_upgma_tree(upper).to_newick(&names),
                    naive_upgma(n, &square).to_newick(&names),
                    "n={n} seed={seed}"
                );
            }
        }
    }

    #[test]
    fn newick_round_trip() {
        let names = vec!["a".to_string(), "b".to_string(), "c".to_string(), "d".to_string()];
        let dist = [
            0.0, 0.1, 0.8, 0.9, //
            0.1, 0.0, 0.85, 0.92, //
            0.8, 0.85, 0.0, 0.2, //
            0.9, 0.92, 0.2, 0.0, //
        ];
        let tree = build_upgma_tree(pack(4, &dist));
        let nw = tree.to_newick(&names);
        assert_eq!(nw, "((a,b),(c,d));");
        let parsed = parse_newick(&nw, &names).expect("parse newick");
        assert_eq!(parsed.to_newick(&names), nw);
    }

    #[test]
    fn newick_malformed_fails_closed() {
        let names = vec!["a".to_string(), "b".to_string()];
        assert!(parse_newick("((a,b)", &names).is_err());
        assert!(parse_newick("(a,unknown);", &names).is_err());
        assert!(parse_newick("", &names).is_err());
    }

    #[test]
    fn upgma_fast_matches_naive_with_ties() {
        for &(n, buckets) in &[(4usize, 2u64), (17, 1), (32, 3), (40, 16), (64, 4), (96, 8)] {
            let names: Vec<String> = (0..n).map(|i| format!("n{}", i)).collect();
            for seed in 1..=6u64 {
                let mut rng = 0xfeed_face_cafe_beefu64 ^ seed.wrapping_mul(0x9e37_79b9_7f4a_7c15);
                let mut dist = vec![0.0f64; n * n];
                for i in 0..n {
                    for j in (i + 1)..n {
                        rng ^= rng << 13;
                        rng ^= rng >> 7;
                        rng ^= rng << 17;
                        let d = if buckets == 1 {
                            0.25
                        } else {
                            (rng % buckets) as f64 * (1.0 / buckets as f64)
                        };
                        dist[i * n + j] = d;
                        dist[j * n + i] = d;
                    }
                }
                let fast = build_upgma_tree(pack(n, &dist)).to_newick(&names);
                let naive = naive_upgma(n, &dist).to_newick(&names);
                assert_eq!(fast, naive, "n={n} buckets={buckets} seed={seed}");
            }
        }
    }

    #[test]
    fn direct_upper_distance_matches_batch_normalization() {
        let db = make_synthetic_db(&[1, 7, 16, 17, 31, 32, 33, 64, 95, 128]);
        let sub_aa_m = SubMatrix::blosum62(1.1);
        let sub_3di_m = SubMatrix::mat3di(2.1);
        let sub_aa = sub_aa_m.flat_i16();
        let sub_3di = sub_3di_m.flat_i16();
        let flat_bias = compute_flat_comp_bias(&db, &sub_aa_m, &sub_3di_m, 4);

        for use_bias in [false, true] {
            let b = if use_bias { Some(flat_bias.as_slice()) } else { None };
            let legacy = normalize_scores(pairwise_sw_scores_cpu(&db, b, &sub_aa, &sub_3di, 9, 8, 2));
            let direct1 = pairwise_distance_matrix_cpu(&db, b, &sub_aa, &sub_3di, 9, 8, 1);
            let direct4 = pairwise_distance_matrix_cpu(&db, b, &sub_aa, &sub_3di, 9, 8, 4);
            assert_eq!(direct1.0.len(), legacy.0.len());
            for i in 0..legacy.0.len() {
                let l_bits: Vec<u64> = legacy.0[i].iter().map(|x| x.to_bits()).collect();
                let d1_bits: Vec<u64> = direct1.0[i].iter().map(|x| x.to_bits()).collect();
                let d4_bits: Vec<u64> = direct4.0[i].iter().map(|x| x.to_bits()).collect();
                assert_eq!(d1_bits, l_bits, "1t mismatch row {i} use_bias={use_bias}");
                assert_eq!(d4_bits, l_bits, "4t mismatch row {i} use_bias={use_bias}");
            }
        }
    }

    #[test]
    fn msa_cpu_1t_matches_4t_and_lddt_par() {
        let db = make_synthetic_db(&[18, 25, 33, 41, 29, 37, 22, 31]);
        let o1 = MsaOpts {
            device: DeviceMode::Cpu,
            threads: 1,
            refine_iters: 3,
            verbosity: 0,
            ..Default::default()
        };

        let mut o4 = o1.clone();
        o4.threads = 4;

        let r1 = run_structuremsa(&db, &o1).expect("1t msa");
        let r4 = run_structuremsa(&db, &o4).expect("4t msa");
        assert_eq!(r1.newick, r4.newick);
        assert_eq!(r1.aa_rows, r4.aa_rows);
        assert_eq!(r1.s3di_rows, r4.s3di_rows);
        assert_eq!(r1.avg_lddt.map(f64::to_bits), r4.avg_lddt.map(f64::to_bits));

        let l1 = compute_msa_lddt_cpu(&db, &r1.seq_ids, &r1.aa_rows, 1);
        let l4 = compute_msa_lddt_cpu(&db, &r1.seq_ids, &r1.aa_rows, 4);
        assert_eq!(l1.to_bits(), l4.to_bits());
    }

    #[test]
    fn gpu_sw_and_lddt_match_cpu_exact_when_available() {
        if gpu::gpu_available().is_none() {
            return;
        }
        // Cover strip boundaries (1, 31, 32, 33, 127, 128, 129, 260) and variable lengths.
        let db = make_synthetic_db(&[1, 17, 31, 32, 33, 64, 127, 128, 129, 260]);
        let sub_aa_m = SubMatrix::blosum62(1.1);
        let sub_3di_m = SubMatrix::mat3di(2.1);
        let sub_aa = sub_aa_m.flat_i16();
        let sub_3di = sub_3di_m.flat_i16();
        let flat_bias = compute_flat_comp_bias(&db, &sub_aa_m, &sub_3di_m, 2);

        for (use_bias, go, ge) in [(true, 9, 8), (false, 9, 8), (true, 11, 1)] {
            let b = if use_bias { Some(flat_bias.as_slice()) } else { None };
            let cpu = pairwise_sw_scores_cpu(&db, b, &sub_aa, &sub_3di, go, ge, 2);
            let (gpu_res, _) = gpu_sw_allpairs(&db, b, &sub_aa, &sub_3di, go, ge)
                .expect("gpu_sw_allpairs");
            assert_eq!(cpu, gpu_res, "SW mismatch for use_bias={use_bias} go={go} ge={ge}");
        }

        let o_cpu = MsaOpts {
            device: DeviceMode::Cpu,
            threads: 2,
            refine_iters: 3,
            verbosity: 0,
            ..Default::default()
        };

        let mut o_gpu = o_cpu.clone();
        o_gpu.device = DeviceMode::Gpu;

        let rc = run_structuremsa(&db, &o_cpu).expect("cpu msa");
        let rg = run_structuremsa(&db, &o_gpu).expect("gpu msa");
        assert_eq!(rc.newick, rg.newick);
        assert_eq!(rc.aa_rows, rg.aa_rows);
        assert_eq!(rc.s3di_rows, rg.s3di_rows);
        assert_eq!(rc.avg_lddt.map(f64::to_bits), rg.avg_lddt.map(f64::to_bits));
    }
}
