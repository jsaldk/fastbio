//! Core GEMME prediction engine: AVX-512 / AVX2 SIMD + multi-threaded (`std::thread::scope`) with
//! scalar fallback, split into column statistics (CPU or CUDA) and a shared `O(20 * npos)` finish.
//! Implements exact mathematical parity with `computePred.R` and `pred.R`.

use std::sync::atomic::{AtomicU8, Ordering};
use std::thread;

use crate::io::{Alignment, MutationSpec};
use crate::tables::{blosum62_sorted, ReducedAlphabet, GAP_IDX};

/// Output of `computePSSM(mat, N, npos)`.
#[derive(Clone, Debug)]
pub struct PssmResult {
    pub valid: bool,
    pub se: Vec<f64>,
    pub kl: Vec<f64>,
    /// Row-major `20 x npos` matrix.
    pub pssm: Vec<f64>,
}

/// Complete prediction outputs for a GEMME run.
#[derive(Clone, Debug)]
pub struct GemmeResult {
    pub npos: usize,
    pub trace: Vec<f64>,
    pub gap_frac: Vec<f64>,
    pub pssm_all: PssmResult,
    pub pssm_60: PssmResult,
    pub pssm_80: PssmResult,
    /// `20 x npos` raw independent log-odds (`pred_evolInd.txt`).
    pub pred_ind: Vec<f64>,
    /// `20 x npos` evolutionary distance (`pred_evolEpi.txt`).
    pub evol_dist: Vec<f64>,
    /// Full single-mutant `20 x npos` matrices (when `mutations.is_none()`).
    pub norm_pred_ind_mat: Option<Vec<f64>>,
    pub norm_pred_epi_mat: Option<Vec<f64>>,
    pub norm_pred_combi_mat: Option<Vec<f64>>,
    /// Selected mutations vectors (when `mutations.is_some()`).
    pub norm_pred_ind_vec: Option<Vec<f64>>,
    pub norm_pred_epi_vec: Option<Vec<f64>>,
    pub norm_pred_combi_vec: Option<Vec<f64>>,
}

/// Scalar fallback: compute `(mismatches, dist_trace)` for one sequence against query.
#[inline]
fn seq_diff_scalar(seq: &[u8], query: &[u8], t2: &[f64]) -> (u32, f64) {
    let mut mis = 0u32;
    let mut dist = 0.0f64;
    for j in 0..seq.len() {
        if seq[j] != query[j] {
            mis += 1;
            dist += t2[j];
        }
    }
    (mis, dist)
}

/// Runtime-dispatched AVX2 SIMD version: compare 32 bytes/cycle, extract mismatch bits with `tzcnt`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn seq_diff_avx2(seq: &[u8], query: &[u8], t2: &[f64]) -> (u32, f64) {
    use std::arch::x86_64::*;

    let n = seq.len();
    let mut j = 0usize;
    let mut mis = 0u32;
    let mut dist = 0.0f64;

    let s_ptr = seq.as_ptr();
    let q_ptr = query.as_ptr();

    while j + 32 <= n {
        let vs = _mm256_loadu_si256(s_ptr.add(j) as *const __m256i);
        let vq = _mm256_loadu_si256(q_ptr.add(j) as *const __m256i);
        let eq = _mm256_cmpeq_epi8(vs, vq);
        let mut mask = (!_mm256_movemask_epi8(eq)) as u32;
        if mask != 0 {
            mis += mask.count_ones();
            while mask != 0 {
                let tz = mask.trailing_zeros() as usize;
                dist += *t2.get_unchecked(j + tz);
                mask &= mask - 1;
            }
        }
        j += 32;
    }

    while j < n {
        if *s_ptr.add(j) != *q_ptr.add(j) {
            mis += 1;
            dist += *t2.get_unchecked(j);
        }
        j += 1;
    }

    (mis, dist)
}

/// AVX-512BW version: 64 bytes per compare. Mismatch positions are visited in increasing `j`,
/// so `dist` is summed in exactly the same order as the scalar and AVX2 paths.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn seq_diff_avx512(seq: &[u8], query: &[u8], t2: &[f64]) -> (u32, f64) {
    use std::arch::x86_64::*;

    let n = seq.len();
    let mut j = 0usize;
    let mut mis = 0u32;
    let mut dist = 0.0f64;
    let s_ptr = seq.as_ptr();
    let q_ptr = query.as_ptr();

    while j + 64 <= n {
        let vs = _mm512_loadu_si512(s_ptr.add(j) as *const _);
        let vq = _mm512_loadu_si512(q_ptr.add(j) as *const _);
        let mut mask = _mm512_cmpneq_epi8_mask(vs, vq);
        if mask != 0 {
            mis += mask.count_ones();
            while mask != 0 {
                let tz = mask.trailing_zeros() as usize;
                dist += *t2.get_unchecked(j + tz);
                mask &= mask - 1;
            }
        }
        j += 64;
    }
    while j < n {
        if *s_ptr.add(j) != *q_ptr.add(j) {
            mis += 1;
            dist += *t2.get_unchecked(j);
        }
        j += 1;
    }
    (mis, dist)
}

/// CPU SIMD level picked once at run time (CPUID); never compiled with `-march=native`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CpuSimd {
    Avx512,
    Avx2,
    Scalar,
}

static CACHED_SIMD: AtomicU8 = AtomicU8::new(0);

impl CpuSimd {
    pub fn detect() -> CpuSimd {
        match CACHED_SIMD.load(Ordering::Relaxed) {
            1 => return CpuSimd::Scalar,
            2 => return CpuSimd::Avx2,
            3 => return CpuSimd::Avx512,
            _ => {}
        }
        let mut level = CpuSimd::Scalar;
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx512f") && std::arch::is_x86_feature_detected!("avx512bw") {
                level = CpuSimd::Avx512;
            } else if std::arch::is_x86_feature_detected!("avx2") {
                level = CpuSimd::Avx2;
            }
        }
        let code = match level {
            CpuSimd::Scalar => 1,
            CpuSimd::Avx2 => 2,
            CpuSimd::Avx512 => 3,
        };
        CACHED_SIMD.store(code, Ordering::Relaxed);
        level
    }

    pub fn name(self) -> &'static str {
        match self {
            CpuSimd::Avx512 => "avx512",
            CpuSimd::Avx2 => "avx2",
            CpuSimd::Scalar => "scalar",
        }
    }

    #[inline]
    fn seq_diff(self, seq: &[u8], query: &[u8], t2: &[f64]) -> (u32, f64) {
        match self {
            #[cfg(target_arch = "x86_64")]
            CpuSimd::Avx512 => unsafe { seq_diff_avx512(seq, query, t2) },
            #[cfg(target_arch = "x86_64")]
            CpuSimd::Avx2 => unsafe { seq_diff_avx2(seq, query, t2) },
            _ => seq_diff_scalar(seq, query, t2),
        }
    }
}

/// Thread-local accumulator for the fused single-pass CPU column statistics.
/// Uses 21-slot `min1`/`min2` arrays with `min2[j][20] = -inf` so gap symbols (`20`)
/// fail `d < min2[j][sym]` without a branch. `cnt` is derived at merge time from `occ_all`.
struct LocalStats {
    n_cons: usize,
    n_very_cons: usize,
    occ_all: Vec<[u32; 21]>,
    occ_cons: Vec<[u32; 21]>,
    occ_very_cons: Vec<[u32; 21]>,
    min1: Vec<[f64; 21]>,
    min2: Vec<[f64; 21]>,
}

impl LocalStats {
    fn new(npos: usize) -> Self {
        let mut m1 = [f64::INFINITY; 21];
        let mut m2 = [f64::INFINITY; 21];
        m1[GAP_IDX as usize] = f64::NEG_INFINITY;
        m2[GAP_IDX as usize] = f64::NEG_INFINITY;
        Self {
            n_cons: 0,
            n_very_cons: 0,
            occ_all: vec![[0u32; 21]; npos],
            occ_cons: vec![[0u32; 21]; npos],
            occ_very_cons: vec![[0u32; 21]; npos],
            min1: vec![m1; npos],
            min2: vec![m2; npos],
        }
    }

    #[inline(always)]
    fn update_min2(&mut self, j: usize, sym: usize, d: f64) {
        if d < self.min2[j][sym] {
            let cur1 = self.min1[j][sym];
            if d < cur1 {
                self.min2[j][sym] = cur1;
                self.min1[j][sym] = d;
            } else {
                self.min2[j][sym] = d;
            }
        }
    }

    #[inline]
    fn process_rows(&mut self, rows: &[u8], query: &[u8], t2: &[f64], inv_npos: f64, simd: CpuSimd) {
        let npos = query.len();
        for row in rows.chunks_exact(npos) {
            let (mis, d) = simd.seq_diff(row, query, t2);
            let pid = 1.0 - (mis as f64) * inv_npos;
            if pid > 0.8 {
                self.n_cons += 1;
                self.n_very_cons += 1;
                for (j, &b) in row.iter().enumerate() {
                    let sym = b as usize;
                    self.occ_all[j][sym] += 1;
                    self.occ_cons[j][sym] += 1;
                    self.occ_very_cons[j][sym] += 1;
                    self.update_min2(j, sym, d);
                }
            } else if pid > 0.6 {
                self.n_cons += 1;
                for (j, &b) in row.iter().enumerate() {
                    let sym = b as usize;
                    self.occ_all[j][sym] += 1;
                    self.occ_cons[j][sym] += 1;
                    self.update_min2(j, sym, d);
                }
            } else {
                for (j, &b) in row.iter().enumerate() {
                    let sym = b as usize;
                    self.occ_all[j][sym] += 1;
                    self.update_min2(j, sym, d);
                }
            }
        }
    }

    fn merge_into(&mut self, dst: &mut ColumnStats) {
        dst.n_cons += self.n_cons;
        dst.n_very_cons += self.n_very_cons;
        let npos = dst.occ_all.len();
        for j in 0..npos {
            for c in 0..21 {
                dst.occ_all[j][c] += self.occ_all[j][c];
                dst.occ_cons[j][c] += self.occ_cons[j][c];
                dst.occ_very_cons[j][c] += self.occ_very_cons[j][c];
            }
            for a in 0..20 {
                let lm1 = self.min1[j][a];
                if lm1 < f64::INFINITY {
                    let dm1 = dst.min1[j][a];
                    let dm2 = dst.min2[j][a];
                    if lm1 < dm1 {
                        let lm2 = self.min2[j][a];
                        dst.min1[j][a] = lm1;
                        dst.min2[j][a] = if lm2 < dm1 { lm2 } else { dm1 };
                    } else if lm1 < dm2 {
                        dst.min2[j][a] = lm1;
                    }
                }
            }
        }
    }
}

/// Per-column sufficient statistics of the alignment: everything the rest of GEMME needs from
/// the `n_seqs x npos` matrix. The CPU and the CUDA backend both produce this struct; all later
/// steps are shared, so equal statistics give bit-identical outputs.
#[derive(Clone, Debug, PartialEq)]
pub struct ColumnStats {
    /// Sequences with `pId > 0.6` / `pId > 0.8` (query included).
    pub n_cons: usize,
    pub n_very_cons: usize,
    /// Symbol counts (20 amino acids + gap) over all / >60% / >80% identity sequences.
    pub occ_all: Vec<[u32; 21]>,
    pub occ_cons: Vec<[u32; 21]>,
    pub occ_very_cons: Vec<[u32; 21]>,
    /// Over sequences `1..n_seqs` (query excluded): count, smallest and second smallest
    /// `distTrace` of the sequences carrying amino acid `a` at the column (`+inf` if absent).
    pub cnt: Vec<[u32; 20]>,
    pub min1: Vec<[f64; 20]>,
    pub min2: Vec<[f64; 20]>,
}

impl ColumnStats {
    pub fn zeroed(npos: usize) -> ColumnStats {
        ColumnStats {
            n_cons: 0,
            n_very_cons: 0,
            occ_all: vec![[0u32; 21]; npos],
            occ_cons: vec![[0u32; 21]; npos],
            occ_very_cons: vec![[0u32; 21]; npos],
            cnt: vec![[0u32; 20]; npos],
            min1: vec![[f64::INFINITY; 20]; npos],
            min2: vec![[f64::INFINITY; 20]; npos],
        }
    }
}

/// Fused single-pass CPU (SIMD + threads) column statistics.
/// Each worker processes a contiguous row chunk once, keeping each sequence hot in L1/L2 cache
/// across `seq_diff` and count/top-2-min accumulation, with zero `pid`/`dist_trace`/`is_cons`
/// allocations.
pub fn column_stats_cpu(ali: &Alignment, t2: &[f64], num_threads: usize, simd: CpuSimd) -> ColumnStats {
    let n_seqs = ali.n_seqs;
    let npos = ali.npos;
    let mut st = ColumnStats::zeroed(npos);

    if n_seqs == 0 {
        return st;
    }

    // Query sequence (`s == 0`) always has `pId == 1.0` (> 0.6 and > 0.8), excluded from `cnt`/`min`.
    let query = &ali.data[..npos];
    st.n_cons = 1;
    st.n_very_cons = 1;
    for (j, &b) in query.iter().enumerate() {
        let sym = b as usize;
        st.occ_all[j][sym] += 1;
        st.occ_cons[j][sym] += 1;
        st.occ_very_cons[j][sym] += 1;
    }

    if n_seqs > 1 {
        let inv_npos = 1.0 / (npos as f64);
        let n_other = n_seqs - 1;
        let threads = num_threads.max(1).min(n_other.max(1));
        let rest = &ali.data[npos..];

        if threads == 1 || n_other < 256 {
            let mut local = LocalStats::new(npos);
            local.process_rows(rest, query, t2, inv_npos, simd);
            local.merge_into(&mut st);
        } else {
            let chunk = n_other.div_ceil(threads);
            let locals: Vec<LocalStats> = thread::scope(|sc| {
                let mut handles = Vec::with_capacity(threads);
                for rows in rest.chunks(chunk * npos) {
                    handles.push(sc.spawn(move || {
                        let mut local = LocalStats::new(npos);
                        local.process_rows(rows, query, t2, inv_npos, simd);
                        local
                    }));
                }
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
            for mut local in locals {
                local.merge_into(&mut st);
            }
        }
    }

    // Derive `cnt` (query excluded) from `occ_all` once in O(20 * npos).
    for (j, &b) in query.iter().enumerate() {
        let wt_aa = b as usize;
        for a in 0..20 {
            st.cnt[j][a] = st.occ_all[j][a] - u32::from(a == wt_aa);
        }
    }

    st
}

/// Exact algebraic equivalent of `computeSeqWeights` + `computePSSM` in `pred.R`.
/// Because `weightMat[k, j] = 1 / (occ[sym, j] * r[j])`, summing weights over all sequences
/// having symbol `c` in column `j` equals `1 / r[j]` whenever `occ[c, j] > 0`, and `0` otherwise.
fn compute_pssm_from_occ(
    occ_cols: &[[u32; 21]],
    n_sub: usize,
    npos: usize,
    bgp: &[[f64; 20]; 20],
    bg: &[f64; 20],
) -> PssmResult {
    // Match R `if (is.null(dim(mat))) return(list(0, 0, 0))` when subsetting yields <= 1 row.
    if n_sub <= 1 {
        return PssmResult {
            valid: false,
            se: vec![0.0; npos],
            kl: vec![0.0; npos],
            pssm: vec![0.0; 20 * npos],
        };
    }

    let mut r_vec = vec![0u32; npos];
    let mut r_sum = 0u64;
    for j in 0..npos {
        let r = occ_cols[j].iter().filter(|&&v| v > 0).count() as u32;
        r_vec[j] = r;
        r_sum += r as u64;
    }
    let ind_obs = (r_sum as f64) / (npos as f64);

    let mut se = vec![0.0f64; npos];
    let mut kl = vec![0.0f64; npos];
    let mut pssm = vec![0.0f64; 20 * npos];

    for j in 0..npos {
        let inv_r = 1.0 / (r_vec[j] as f64);
        let gap_w = if occ_cols[j][GAP_IDX as usize] > 0 {
            inv_r
        } else {
            0.0
        };

        // Distribute gaps: occMat[a, j] = w[a] + gap_w * bg[a]
        let mut w_aa = [0.0f64; 20];
        let mut ratio_bg = [0.0f64; 20];
        for a in 0..20 {
            let base = if occ_cols[j][a] > 0 { inv_r } else { 0.0 };
            let v = base + gap_w * bg[a];
            w_aa[a] = v;
            ratio_bg[a] = v / bg[a];
        }

        // Pseudo-counts: PC[a, j] = sum_b (occMat[b, j] / bg[b]) * bgp[a, b]
        let mut combined = [0.0f64; 20];
        let mut col_sum = 0.0f64;
        for a in 0..20 {
            let mut pc = 0.0f64;
            for b in 0..20 {
                pc += ratio_bg[b] * bgp[a][b];
            }
            let c_val = (w_aa[a] * (ind_obs - 1.0) + pc) / ind_obs;
            combined[a] = c_val;
            col_sum += c_val;
        }

        let inv_col_sum = 1.0 / col_sum;
        let mut se_j = 0.0f64;
        let mut kl_j = 0.0f64;
        for a in 0..20 {
            let f = combined[a] * inv_col_sum;
            let log2_f = f.log2();
            let log2_ratio = (f / bg[a]).log2();
            se_j -= f * log2_f;
            kl_j += f * log2_ratio;
            pssm[a * npos + j] = 2.0 * log2_ratio;
        }
        se[j] = se_j;
        kl[j] = kl_j;
    }

    PssmResult {
        valid: true,
        se,
        kl,
        pssm,
    }
}

/// Check inputs and return `trace^2` (the per-column distance weights).
pub fn trace_squared(ali: &Alignment, trace: &[f64]) -> Result<Vec<f64>, String> {
    if trace.len() != ali.npos {
        return Err(format!(
            "trace length ({}) does not match alignment width ({})",
            trace.len(),
            ali.npos
        ));
    }
    Ok(trace.iter().map(|&t| t * t).collect())
}

/// Run the full GEMME prediction pipeline on the CPU (exact parity with `computePred.R` + `pred.R`).
pub fn run_gemme(
    ali: &Alignment,
    trace: &[f64],
    mutations: Option<&[MutationSpec]>,
    alpha: f64,
    alphabet: &ReducedAlphabet,
    thresh: f64,
    num_threads: usize,
) -> Result<GemmeResult, String> {
    let t2 = trace_squared(ali, trace)?;
    let stats = column_stats_cpu(ali, &t2, num_threads, CpuSimd::detect());
    finish_gemme(ali, trace, &stats, mutations, alpha, alphabet, thresh)
}

/// Everything after the column statistics: PSSMs, independent, epistatic and combined models.
/// Cost is `O(20 * npos)`, independent of the number of sequences.
pub fn finish_gemme(
    ali: &Alignment,
    trace: &[f64],
    stats: &ColumnStats,
    mutations: Option<&[MutationSpec]>,
    alpha: f64,
    alphabet: &ReducedAlphabet,
    thresh: f64,
) -> Result<GemmeResult, String> {
    let n_seqs = ali.n_seqs;
    let npos = ali.npos;
    let t2 = trace_squared(ali, trace)?;
    let sum_t2: f64 = t2.iter().sum();
    let (bgp, bg) = blosum62_sorted();
    let wt = &ali.wt;
    let occ_all = &stats.occ_all;
    let n_cons = stats.n_cons;
    let n_very_cons = stats.n_very_cons;

    // findMinDist(sortedDist, thresh) per column; NaN = NA
    let mut pred_epi_cols = vec![[f64::NAN; 20]; npos];
    for j in 0..npos {
        let wt_aa = wt[j] as usize;
        for (a, slot) in pred_epi_cols[j].iter_mut().enumerate() {
            *slot = if a == wt_aa {
                0.0
            } else if stats.cnt[j][a] < 2 {
                f64::NAN
            } else {
                let m1 = stats.min1[j][a];
                let m2 = stats.min2[j][a];
                if m1 == 0.0 {
                    0.0
                } else if (m2 - m1) <= thresh {
                    m1
                } else {
                    m2
                }
            };
        }
    }

    // Step 3: PSSMs (all, 60%, 80%) and gap fractions
    let pssm_all = compute_pssm_from_occ(occ_all, n_seqs, npos, &bgp, &bg);
    let pssm_60 = compute_pssm_from_occ(&stats.occ_cons, n_cons, npos, &bgp, &bg);
    let pssm_80 = compute_pssm_from_occ(&stats.occ_very_cons, n_very_cons, npos, &bgp, &bg);

    let mut gap_frac = vec![0.0f64; npos];
    for j in 0..npos {
        let aa_sum: u32 = occ_all[j][..20].iter().sum();
        gap_frac[j] = ((n_seqs as u32 - aa_sum) as f64) / (n_seqs as f64);
    }

    // Step 4: Independent model (`pred_ind`, `normPred_evolInd`)
    let mut pred_ind = vec![0.0f64; 20 * npos];
    for j in 0..npos {
        let wt_aa = wt[j] as usize;
        let wt_cnt = occ_all[j][wt_aa] as f64;
        for a in 0..20 {
            if a == wt_aa {
                pred_ind[a * npos + j] = 0.0;
            } else {
                let c = occ_all[j][a].max(1) as f64;
                pred_ind[a * npos + j] = (c / wt_cnt).ln();
            }
        }
    }

    // Step 5: Global epistatic `evolDist` and global `max_pred`
    let mut evol_dist = vec![0.0f64; 20 * npos];
    let mut max_pred = f64::NEG_INFINITY;
    for j in 0..npos {
        for a in 0..20 {
            let v = pred_epi_cols[j][a];
            if !v.is_nan() {
                if v > max_pred {
                    max_pred = v;
                }
                evol_dist[a * npos + j] = v / sum_t2;
            } else {
                evol_dist[a * npos + j] = 1.0;
            }
        }
    }

    // Step 6: Reduced-alphabet counts for Combined model (`nbseqs = computeNbSeqsAlph`)
    let n_cls = alphabet.num_classes;
    let mut nbseqs_alph = vec![0u32; n_cls * npos];
    let mut max_ref_val = 0u32;
    for j in 0..npos {
        let mut col_sum = 0u32;
        for (a, &c) in occ_all[j][..20].iter().enumerate() {
            let cid = alphabet.aa_class[a];
            nbseqs_alph[cid * npos + j] += c;
            col_sum += c;
        }
        if col_sum > max_ref_val {
            max_ref_val = col_sum;
        }
    }
    let neg_log_inv_max = -((1.0 / (max_ref_val as f64)).ln());

    // Step 7: Final normalized predictions (`simple == true` vs `mutations`)
    if let Some(muts) = mutations {
        let m_len = muts.len();
        let mut norm_ind = vec![0.0f64; m_len];
        let mut norm_epi = vec![0.0f64; m_len];
        let mut norm_combi = vec![0.0f64; m_len];

        for (i, spec) in muts.iter().enumerate() {
            let mut s_ind = 0.0f64;
            let mut s_epi = 0.0f64;
            let mut s_combi = 0.0f64;

            for (&pos, &target_aa) in spec.positions.iter().zip(spec.target_aas.iter()) {
                let a = target_aa as usize;
                let t = trace[pos];

                // Independent
                s_ind += pred_ind[a * npos + pos] * t;

                // Epistatic
                let raw_epi = pred_epi_cols[pos][a];
                let val_epi = if raw_epi.is_nan() {
                    1.0
                } else {
                    raw_epi / max_pred
                };
                s_epi += val_epi * t;

                // Combined
                let val_c = if raw_epi.is_nan() {
                    neg_log_inv_max
                } else {
                    (raw_epi / max_pred) * neg_log_inv_max
                };
                let cls_wt = alphabet.aa_class[wt[pos] as usize];
                let cls_mut = alphabet.aa_class[a];
                let cnt_wt = nbseqs_alph[cls_wt * npos + pos] as f64;
                let cnt_mut = nbseqs_alph[cls_mut * npos + pos].max(1) as f64;
                let ratio = (cnt_mut / cnt_wt).ln();
                s_combi += (alpha * val_c - (1.0 - alpha) * ratio) * t;
            }

            norm_ind[i] = s_ind;
            norm_epi[i] = -s_epi;
            norm_combi[i] = -s_combi;
        }

        Ok(GemmeResult {
            npos,
            trace: trace.to_vec(),
            gap_frac,
            pssm_all,
            pssm_60,
            pssm_80,
            pred_ind,
            evol_dist,
            norm_pred_ind_mat: None,
            norm_pred_epi_mat: None,
            norm_pred_combi_mat: None,
            norm_pred_ind_vec: Some(norm_ind),
            norm_pred_epi_vec: Some(norm_epi),
            norm_pred_combi_vec: Some(norm_combi),
        })
    } else {
        let mut norm_ind = vec![0.0f64; 20 * npos];
        let mut norm_epi = vec![0.0f64; 20 * npos];
        let mut norm_combi = vec![0.0f64; 20 * npos];

        for j in 0..npos {
            let wt_aa = wt[j] as usize;
            let t = trace[j];
            let cls_wt = alphabet.aa_class[wt_aa];
            let cnt_wt = nbseqs_alph[cls_wt * npos + j] as f64;

            for (a, &raw_epi) in pred_epi_cols[j].iter().enumerate() {
                let idx = a * npos + j;
                if a == wt_aa {
                    norm_ind[idx] = f64::NAN;
                    norm_epi[idx] = f64::NAN;
                    norm_combi[idx] = f64::NAN;
                } else {
                    // Independent
                    norm_ind[idx] = pred_ind[idx] * t;

                    // Epistatic
                    let val_epi = if raw_epi.is_nan() {
                        1.0
                    } else {
                        raw_epi / max_pred
                    };
                    norm_epi[idx] = -(val_epi * t);

                    // Combined
                    let val_c = if raw_epi.is_nan() {
                        neg_log_inv_max
                    } else {
                        (raw_epi / max_pred) * neg_log_inv_max
                    };
                    let cls_mut = alphabet.aa_class[a];
                    let cnt_mut = nbseqs_alph[cls_mut * npos + j].max(1) as f64;
                    let ratio = (cnt_mut / cnt_wt).ln();
                    norm_combi[idx] = -((alpha * val_c - (1.0 - alpha) * ratio) * t);
                }
            }
        }

        Ok(GemmeResult {
            npos,
            trace: trace.to_vec(),
            gap_frac,
            pssm_all,
            pssm_60,
            pssm_80,
            pred_ind,
            evol_dist,
            norm_pred_ind_mat: Some(norm_ind),
            norm_pred_epi_mat: Some(norm_epi),
            norm_pred_combi_mat: Some(norm_combi),
            norm_pred_ind_vec: None,
            norm_pred_epi_vec: None,
            norm_pred_combi_vec: None,
        })
    }
}
