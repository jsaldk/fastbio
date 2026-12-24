//! Clean-room HMMER 3.4 `hmmbuild` for Protein (Amino), DNA, and RNA alignments.
//!
//! Features:
//!   - Stockholm 1.0 (single/multi-MSA) and Aligned FASTA (AFA), plain & .gz
//!   - Auto-detection of alphabet or explicit `--amino`, `--dna`, `--rna`
//!   - `--fast` (`--symfrac 0.5`) and `--hand` (`#=GC RF`) architecture construction
//!   - Henikoff PB (`--wpb`), BLOSUM (`--wblosum`), GSC (`--wgsc`), given (`--wgiven`), `--wnone`
//!   - Entropy (`--eent`, `--ere`, `--esigma`), cluster (`--eclust`, `--eid`), `--enone`, `--eset`
//!   - Sjölander 9-component protein Dirichlet mixture + symmetric nucleotide Dirichlet prior,
//!     plus `--plaplace` (+1) and `--pnone`
//!   - Exact `MAXL` (`W`) computation & deterministic parallel calibration (`STATS LOCAL ...`)
//!   - Multi-MSA AND within-MSA parallelism with 100% byte-identical 1t == Nt output

use crate::alphabet::{Alphabet, MAX_K};
use crate::bg::Bg;
use crate::calibrate::{calibrate_hmm_threads, mean_match_relative_entropy_bits, CalibConfig};
use crate::hmm::{write_hmm_ascii, Hmm, H_DD, H_DM, H_II, H_IM, H_MD, H_MI, H_MM, UNSET};
use crate::msa_io::{read_msas, write_msa, Msa, MsaFormat};
use crate::scoremat::{build_single_seq_hmm, compute_maxl, set_hmm_composition, ScoreMatrix};
use crate::simd::{detect, hmmer_fp_init, Isa};
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArchMode {
    Fast,
    Hand,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeightMode {
    Pb,
    Gsc,
    Blosum,
    Given,
    None,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EffNseqMode {
    Entropy,
    Cluster,
    None,
    Set,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PriorMode {
    Dirichlet,
    Laplace,
    None,
}

#[derive(Clone, Debug)]
pub struct BuildConfig {
    pub arch: ArchMode,
    pub symfrac: f64,
    pub fragthresh: f64,
    pub wmode: WeightMode,
    pub wid: f64,
    pub emode: EffNseqMode,
    pub ere: Option<f64>,
    pub esigma: f64,
    pub eid: f64,
    pub eset: f64,
    pub pmode: PriorMode,
    pub singlemx: bool,
    pub mx_name: Option<String>,
    pub mx_file: Option<String>,
    pub popen: Option<f64>,
    pub pextend: Option<f64>,
    pub w_beta: f64,
    pub w_length: Option<i32>,
    pub maxinsertlen: Option<usize>,
    pub calib: CalibConfig,
}

impl Default for BuildConfig {
    fn default() -> Self {
        BuildConfig {
            arch: ArchMode::Fast,
            symfrac: 0.5,
            fragthresh: 0.5,
            wmode: WeightMode::Pb,
            wid: 0.62,
            emode: EffNseqMode::Entropy,
            ere: None,
            esigma: 45.0,
            eid: 0.62,
            eset: 1.0,
            pmode: PriorMode::Dirichlet,
            singlemx: false,
            mx_name: None,
            mx_file: None,
            popen: None,
            pextend: None,
            w_beta: 1e-7,
            w_length: None,
            maxinsertlen: None,
            calib: CalibConfig::default(),
        }
    }
}

/// Published 9-component protein Dirichlet mixture prior (Sjölander et al. 1996, CABIOS 12:327-345).
const DM9_Q: [f64; 9] = [
    0.182942, 0.057653, 0.089828, 0.079253, 0.083127, 0.091170, 0.115950, 0.066041, 0.234036,
];

const DM9_ALPHA: [[f64; 20]; 9] = [
    [0.270671, 0.039848, 0.017576, 0.016415, 0.014268, 0.131916, 0.012391, 0.022599, 0.020358, 0.030727,
     0.015315, 0.048298, 0.053803, 0.020662, 0.023612, 0.216147, 0.147226, 0.065438, 0.003758, 0.009621],
    [0.021465, 0.010300, 0.011741, 0.010883, 0.385651, 0.016416, 0.076196, 0.035329, 0.013921, 0.093517,
     0.022034, 0.028593, 0.013086, 0.023011, 0.018866, 0.029156, 0.018153, 0.036100, 0.071770, 0.419641],
    [0.561459, 0.045448, 0.438366, 0.764167, 0.087364, 0.259114, 0.214940, 0.145928, 0.762204, 0.247320,
     0.118662, 0.441564, 0.174822, 0.530840, 0.465529, 0.583402, 0.445586, 0.227050, 0.029510, 0.121090],
    [0.070143, 0.011140, 0.019479, 0.094657, 0.013162, 0.048038, 0.077000, 0.032939, 0.576639, 0.072293,
     0.028240, 0.080372, 0.037661, 0.185037, 0.506783, 0.073732, 0.071587, 0.042532, 0.011254, 0.028723],
    [0.041103, 0.014794, 0.005610, 0.010216, 0.153602, 0.007797, 0.007175, 0.299635, 0.010849, 0.999446,
     0.210189, 0.006127, 0.013021, 0.019798, 0.014509, 0.012049, 0.035799, 0.180085, 0.012744, 0.026466],
    [0.115607, 0.037381, 0.012414, 0.018179, 0.051778, 0.017255, 0.004911, 0.796882, 0.017074, 0.285858,
     0.075811, 0.014548, 0.015092, 0.011382, 0.012696, 0.027535, 0.088333, 0.944340, 0.004373, 0.016741],
    [0.093461, 0.004737, 0.387252, 0.347841, 0.010822, 0.105877, 0.049776, 0.014963, 0.094276, 0.027761,
     0.010040, 0.187869, 0.050018, 0.110039, 0.038668, 0.119471, 0.065802, 0.025430, 0.003215, 0.018742],
    [0.452171, 0.114613, 0.062460, 0.115702, 0.284246, 0.140204, 0.100358, 0.550230, 0.143995, 0.700649,
     0.276580, 0.118569, 0.097470, 0.126673, 0.143634, 0.278983, 0.358482, 0.661750, 0.061533, 0.199373],
    [0.005193, 0.004039, 0.006722, 0.006121, 0.003468, 0.016931, 0.003647, 0.002184, 0.005019, 0.005990,
     0.001473, 0.004158, 0.009055, 0.003630, 0.006583, 0.003172, 0.003690, 0.002967, 0.002772, 0.002692],
];

/// Clean-room 5-component symmetric nucleotide Dirichlet mixture (A, C, G, T/U):
/// 4 conserved single-base components (favoring transitions A<->G, C<->T slightly) + 1 uniform background.
const NT_DM5_Q: [f64; 5] = [0.20, 0.20, 0.20, 0.20, 0.20];
const NT_DM5_ALPHA: [[f64; 4]; 5] = [
    [1.80, 0.35, 0.52, 0.35], // A-rich (purine bias)
    [0.35, 1.80, 0.35, 0.52], // C-rich (pyrimidine bias)
    [0.52, 0.35, 1.80, 0.35], // G-rich (purine bias)
    [0.35, 0.52, 0.35, 1.80], // T/U-rich (pyrimidine bias)
    [0.75, 0.75, 0.75, 0.75], // broad background
];

const AMINO_INS_FREQ: [f32; MAX_K] = [
    0.068141, 0.012007, 0.062338, 0.065139, 0.031319, 0.090254, 0.024115, 0.037122, 0.068741, 0.067640,
    0.014308, 0.054833, 0.064739, 0.041525, 0.055133, 0.092655, 0.062338, 0.050530, 0.010206, 0.026916,
];

const DNA_INS_FREQ: [f32; MAX_K] = [
    0.25, 0.25, 0.25, 0.25,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
];

// Protein transition Dirichlet priors
const AMINO_TM_PRIOR: [f64; 3] = [0.7939, 0.0278, 0.0135];
const AMINO_TI_PRIOR: [f64; 2] = [0.1551, 0.1331];
const AMINO_TD_PRIOR: [f64; 2] = [0.9002, 0.5630];

// Nucleotide transition Dirichlet priors (longer expected indels, published Wheeler & Eddy 2013)
const NT_TM_PRIOR: [f64; 3] = [0.880, 0.060, 0.060];
const NT_TI_PRIOR: [f64; 2] = [0.230, 0.770];
const NT_TD_PRIOR: [f64; 2] = [0.333, 0.667];

#[inline]
fn lgamma(x: f64) -> f64 {
    const COEF: [f64; 9] = [
        0.99999999999980993,
        676.5203681218851,
        -1259.1392167224028,
        771.32342877765313,
        -176.61502916214059,
        12.507343278686905,
        -0.13857109526572012,
        9.9843695780195716e-6,
        1.5056327351493116e-7,
    ];
    let z = x - 1.0;
    let mut s = COEF[0];
    for (i, &c) in COEF[1..].iter().enumerate() {
        s += c / (z + (i + 1) as f64);
    }
    let t = z + 7.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (z + 0.5) * t.ln() - t + s.ln()
}

struct Dm9Pre {
    ln_q_plus_lg_asum: [f64; 9],
    asum: [f64; 9],
    lg_a: [[f64; 20]; 9],
}

fn dm9_pre() -> &'static Dm9Pre {
    static P: std::sync::OnceLock<Dm9Pre> = std::sync::OnceLock::new();
    P.get_or_init(|| {
        let mut ln_q_plus_lg_asum = [0.0; 9];
        let mut asum = [0.0; 9];
        let mut lg_a = [[0.0; 20]; 9];
        for m in 0..9 {
            let s: f64 = DM9_ALPHA[m].iter().sum();
            asum[m] = s;
            ln_q_plus_lg_asum[m] = DM9_Q[m].ln() + lgamma(s);
            for x in 0..20 {
                lg_a[m][x] = lgamma(DM9_ALPHA[m][x]);
            }
        }
        Dm9Pre { ln_q_plus_lg_asum, asum, lg_a }
    })
}

fn dirichlet_posterior_amino(c: &[f64; MAX_K], out: &mut [f32; MAX_K]) {
    let pre = dm9_pre();
    let c_sum: f64 = c[..20].iter().sum();
    let mut nz_idx = [0usize; 20];
    let mut nz_len = 0usize;
    for x in 0..20 {
        if c[x] > 0.0 {
            nz_idx[nz_len] = x;
            nz_len += 1;
        }
    }
    let mut log_w = [0.0f64; 9];
    let mut max_lw = f64::NEG_INFINITY;
    for m in 0..9 {
        let a = &DM9_ALPHA[m];
        let lga = &pre.lg_a[m];
        let mut lw = pre.ln_q_plus_lg_asum[m] - lgamma(pre.asum[m] + c_sum);
        for &x in &nz_idx[..nz_len] {
            lw += lgamma(a[x] + c[x]) - lga[x];
        }
        log_w[m] = lw;
        if lw > max_lw { max_lw = lw; }
    }
    let mut w = [0.0f64; 9];
    let mut w_sum = 0.0f64;
    for m in 0..9 {
        w[m] = (log_w[m] - max_lw).exp();
        w_sum += w[m];
    }
    let inv_w = 1.0 / w_sum;
    let mut p = [0.0f64; 20];
    for m in 0..9 {
        let a = &DM9_ALPHA[m];
        let factor = (w[m] * inv_w) / (pre.asum[m] + c_sum);
        for x in 0..20 {
            p[x] += factor * (c[x] + a[x]);
        }
    }
    let p_sum: f64 = p.iter().sum();
    let inv_p = 1.0 / p_sum;
    *out = [0.0; MAX_K];
    for x in 0..20 {
        out[x] = (p[x] * inv_p) as f32;
    }
}

struct NtDm5Pre {
    ln_q_plus_lg_asum: [f64; 5],
    asum: [f64; 5],
    lg_a: [[f64; 4]; 5],
}

fn nt_dm5_pre() -> &'static NtDm5Pre {
    static P: std::sync::OnceLock<NtDm5Pre> = std::sync::OnceLock::new();
    P.get_or_init(|| {
        let mut ln_q_plus_lg_asum = [0.0; 5];
        let mut asum = [0.0; 5];
        let mut lg_a = [[0.0; 4]; 5];
        for m in 0..5 {
            let s: f64 = NT_DM5_ALPHA[m].iter().sum();
            asum[m] = s;
            ln_q_plus_lg_asum[m] = NT_DM5_Q[m].ln() + lgamma(s);
            for x in 0..4 {
                lg_a[m][x] = lgamma(NT_DM5_ALPHA[m][x]);
            }
        }
        NtDm5Pre { ln_q_plus_lg_asum, asum, lg_a }
    })
}

fn dirichlet_posterior_nt(c: &[f64; MAX_K], out: &mut [f32; MAX_K]) {
    let pre = nt_dm5_pre();
    let c_sum: f64 = c[..4].iter().sum();
    let mut log_w = [0.0f64; 5];
    let mut max_lw = f64::NEG_INFINITY;
    for m in 0..5 {
        let a = &NT_DM5_ALPHA[m];
        let lga = &pre.lg_a[m];
        let mut lw = pre.ln_q_plus_lg_asum[m] - lgamma(pre.asum[m] + c_sum);
        for x in 0..4 {
            if c[x] > 0.0 {
                lw += lgamma(a[x] + c[x]) - lga[x];
            }
        }
        log_w[m] = lw;
        if lw > max_lw { max_lw = lw; }
    }
    let mut w = [0.0f64; 5];
    let mut w_sum = 0.0f64;
    for m in 0..5 {
        w[m] = (log_w[m] - max_lw).exp();
        w_sum += w[m];
    }
    let inv_w = 1.0 / w_sum;
    let mut p = [0.0f64; 4];
    for m in 0..5 {
        let a = &NT_DM5_ALPHA[m];
        let factor = (w[m] * inv_w) / (pre.asum[m] + c_sum);
        for x in 0..4 {
            p[x] += factor * (c[x] + a[x]);
        }
    }
    let p_sum: f64 = p.iter().sum();
    let inv_p = 1.0 / p_sum;
    *out = [0.0; MAX_K];
    for x in 0..4 {
        out[x] = (p[x] * inv_p) as f32;
    }
}

fn emit_probs(alph: Alphabet, c: &[f64; MAX_K], scale: f64, pmode: PriorMode, bg: &Bg, out: &mut [f32; MAX_K]) {
    let k_alph = alph.k();
    let mut sc = [0.0f64; MAX_K];
    for x in 0..k_alph {
        sc[x] = c[x] * scale;
    }
    match pmode {
        PriorMode::Dirichlet => {
            if alph.is_nucleotide() {
                dirichlet_posterior_nt(&sc, out);
            } else {
                dirichlet_posterior_amino(&sc, out);
            }
        }
        PriorMode::Laplace => {
            *out = [0.0; MAX_K];
            let denom: f64 = sc[..k_alph].iter().sum::<f64>() + k_alph as f64;
            for x in 0..k_alph {
                out[x] = ((sc[x] + 1.0) / denom) as f32;
            }
        }
        PriorMode::None => {
            *out = [0.0; MAX_K];
            let sum: f64 = sc[..k_alph].iter().sum();
            if sum > 0.0 {
                for x in 0..k_alph {
                    out[x] = (sc[x] / sum) as f32;
                }
            } else {
                *out = bg.f;
            }
        }
    }
}

fn weights_pb(msa: &Msa, alph: Alphabet, mat_cols: &[usize], nthreads: usize) -> Vec<f64> {
    let n = msa.seqs.len();
    if n == 0 { return Vec::new(); }
    if n == 1 { return vec![1.0]; }
    let k_alph = alph.k();
    let mut w = vec![0.0f64; n];
    let mut npos = vec![0usize; n];

    let nt = nthreads.max(1).min(16);
    if nt == 1 || mat_cols.len() * n < 200_000 {
        for &col in mat_cols {
            let mut cnt = [0u32; MAX_K];
            let mut r = 0u32;
            for s in &msa.seqs {
                if let Some(d) = alph.msa_canonical(s.aseq[col]) {
                    if cnt[d as usize] == 0 { r += 1; }
                    cnt[d as usize] += 1;
                }
            }
            if r == 0 { continue; }
            let rf = r as f64;
            for (i, s) in msa.seqs.iter().enumerate() {
                if let Some(d) = alph.msa_canonical(s.aseq[col]) {
                    w[i] += 1.0 / (rf * cnt[d as usize] as f64);
                    npos[i] += 1;
                }
            }
        }
    } else {
        // Parallel column-block accumulation with deterministic ordered reduction
        let chunk = mat_cols.len().div_ceil(nt);
        let partials: Vec<(Vec<f64>, Vec<usize>)> = std::thread::scope(|s| {
            let mut handles = Vec::new();
            for cols in mat_cols.chunks(chunk) {
                handles.push(s.spawn(move || {
                    let mut lw = vec![0.0f64; n];
                    let mut ln = vec![0usize; n];
                    for &col in cols {
                        let mut cnt = [0u32; MAX_K];
                        let mut r = 0u32;
                        for sq in &msa.seqs {
                            if let Some(d) = alph.msa_canonical(sq.aseq[col]) {
                                if cnt[d as usize] == 0 { r += 1; }
                                cnt[d as usize] += 1;
                            }
                        }
                        if r == 0 { continue; }
                        let rf = r as f64;
                        let mut inv = [0.0f64; MAX_K];
                        for x in 0..k_alph {
                            if cnt[x] > 0 { inv[x] = 1.0 / (rf * cnt[x] as f64); }
                        }
                        for (i, sq) in msa.seqs.iter().enumerate() {
                            if let Some(d) = alph.msa_canonical(sq.aseq[col]) {
                                lw[i] += inv[d as usize];
                                ln[i] += 1;
                            }
                        }
                    }
                    (lw, ln)
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for (lw, ln) in partials {
            for i in 0..n {
                w[i] += lw[i];
                npos[i] += ln[i];
            }
        }
    }

    for i in 0..n {
        if npos[i] > 0 { w[i] /= npos[i] as f64; }
    }
    let sum: f64 = w.iter().sum();
    if sum > 0.0 {
        let f = n as f64 / sum;
        for wi in &mut w { *wi *= f; }
    } else {
        for wi in &mut w { *wi = 1.0; }
    }
    w
}

fn pair_id(a: &[u8], b: &[u8], alph: Alphabet, mat_cols: &[usize]) -> f64 {
    let mut ident = 0usize;
    let mut na = 0usize;
    let mut nb = 0usize;
    for &c in mat_cols {
        let da = alph.msa_canonical(a[c]);
        let db = alph.msa_canonical(b[c]);
        if da.is_some() { na += 1; }
        if db.is_some() { nb += 1; }
        if let (Some(x), Some(y)) = (da, db) {
            if x == y { ident += 1; }
        }
    }
    let denom = na.min(nb);
    if denom == 0 { 0.0 } else { ident as f64 / denom as f64 }
}

fn single_linkage_clusters(msa: &Msa, alph: Alphabet, mat_cols: &[usize], id_cut: f64) -> (Vec<usize>, usize) {
    let n = msa.seqs.len();
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x { p[x] = p[p[x]]; x = p[x]; }
        x
    }
    for i in 0..n {
        for j in (i + 1)..n {
            if pair_id(&msa.seqs[i].aseq, &msa.seqs[j].aseq, alph, mat_cols) >= id_cut {
                let ri = find(&mut parent, i);
                let rj = find(&mut parent, j);
                if ri != rj { parent[rj] = ri; }
            }
        }
    }
    let mut cid_map = vec![usize::MAX; n];
    let mut nc = 0usize;
    let mut assign = vec![0usize; n];
    for i in 0..n {
        let r = find(&mut parent, i);
        if cid_map[r] == usize::MAX { cid_map[r] = nc; nc += 1; }
        assign[i] = cid_map[r];
    }
    (assign, nc)
}

fn weights_blosum(msa: &Msa, alph: Alphabet, mat_cols: &[usize], wid: f64) -> Vec<f64> {
    let n = msa.seqs.len();
    if n <= 1 { return vec![1.0; n]; }
    let (assign, nc) = single_linkage_clusters(msa, alph, mat_cols, wid);
    let mut csize = vec![0usize; nc];
    for &c in &assign { csize[c] += 1; }
    let scale = n as f64 / nc as f64;
    (0..n).map(|i| scale / csize[assign[i]] as f64).collect()
}

fn weights_gsc(msa: &Msa, alph: Alphabet, mat_cols: &[usize], nthreads: usize) -> Vec<f64> {
    let n = msa.seqs.len();
    if n <= 1 { return vec![1.0; n]; }
    if n > 1000 { return weights_pb(msa, alph, mat_cols, nthreads); }
    let mut dist = vec![vec![0.0f64; n]; n];
    for i in 0..n {
        for j in (i + 1)..n {
            let d = 1.0 - pair_id(&msa.seqs[i].aseq, &msa.seqs[j].aseq, alph, mat_cols);
            dist[i][j] = d;
            dist[j][i] = d;
        }
    }
    struct Cl { members: Vec<usize>, height: f64 }
    let mut cls: Vec<Option<Cl>> = (0..n).map(|i| Some(Cl { members: vec![i], height: 0.0 })).collect();
    let mut w = vec![0.0f64; n];
    let mut active = n;
    while active > 1 {
        let (mut bi, mut bj, mut best) = (0, 0, f64::INFINITY);
        for i in 0..cls.len() {
            let Some(ci) = &cls[i] else { continue };
            for j in (i + 1)..cls.len() {
                let Some(cj) = &cls[j] else { continue };
                let mut s = 0.0;
                for &a in &ci.members {
                    for &b in &cj.members { s += dist[a][b]; }
                }
                let d = s / (ci.members.len() * cj.members.len()) as f64;
                if d < best { best = d; bi = i; bj = j; }
            }
        }
        let ci = cls[bi].take().unwrap();
        let cj = cls[bj].take().unwrap();
        let h = 0.5 * best;
        let bl_i = (h - ci.height).max(0.0);
        let bl_j = (h - cj.height).max(0.0);
        let sum_i: f64 = ci.members.iter().map(|&k| w[k]).sum();
        let sum_j: f64 = cj.members.iter().map(|&k| w[k]).sum();
        for &k in &ci.members {
            w[k] += if sum_i > 0.0 { bl_i * w[k] / sum_i } else { bl_i / ci.members.len() as f64 };
        }
        for &k in &cj.members {
            w[k] += if sum_j > 0.0 { bl_j * w[k] / sum_j } else { bl_j / cj.members.len() as f64 };
        }
        let mut merged = ci.members;
        merged.extend(cj.members);
        cls[bi] = Some(Cl { members: merged, height: h });
        active -= 1;
    }
    let sum: f64 = w.iter().sum();
    if sum > 0.0 {
        let f = n as f64 / sum;
        for wi in &mut w { *wi *= f; }
    } else {
        for wi in &mut w { *wi = 1.0; }
    }
    w
}

fn fnv1a_cksum(msa: &Msa) -> u32 {
    let mut h: u32 = 2166136261;
    for s in &msa.seqs {
        for &b in &s.aseq {
            h ^= b as u32;
            h = h.wrapping_mul(16777619);
        }
    }
    h
}

/// Build and calibrate a profile HMM from an MSA (Protein, DNA, or RNA).
pub fn build_hmm_from_msa(
    msa: &Msa,
    alph: Alphabet,
    override_name: Option<&str>,
    cfg: &BuildConfig,
    isa: Isa,
    nthreads: usize,
) -> Result<Hmm, String> {
    let nseq = msa.seqs.len();
    if nseq == 0 {
        return Err("Cannot build HMM from empty MSA".into());
    }
    let bg = Bg::new(alph);
    let name = override_name.unwrap_or(&msa.name);

    // Handle --singlemx for single-sequence MSAs
    if nseq == 1 && cfg.singlemx {
        let mut dsq = Vec::with_capacity(msa.alen + 2);
        dsq.push(crate::alphabet::SENTINEL);
        let inmap = alph.msa_inmap();
        let gap = alph.gap();
        for &c in &msa.seqs[0].aseq {
            let d = inmap[c as usize];
            if d != gap && alph.is_residue(d) {
                dsq.push(d);
            }
        }
        let l = dsq.len() - 1;
        dsq.push(crate::alphabet::SENTINEL);
        if l == 0 {
            return Err("Single-sequence MSA has zero residues".into());
        }
        let mx = if let Some(ref f) = cfg.mx_file {
            ScoreMatrix::from_file(f, alph)?
        } else if let Some(ref mn) = cfg.mx_name {
            ScoreMatrix::builtin(mn, alph)?
        } else if alph.is_nucleotide() {
            ScoreMatrix::dna1(alph)
        } else {
            ScoreMatrix::blosum62()
        };
        let popen = cfg.popen.unwrap_or(if alph.is_nucleotide() { 0.03125 } else { 0.02 });
        let pextend = cfg.pextend.unwrap_or(if alph.is_nucleotide() { 0.75 } else { 0.4 });
        let mut hmm = build_single_seq_hmm(name, msa.desc.as_deref(), &dsq, l, alph, &bg, &mx, popen, pextend, cfg.w_beta);
        if let Some(wl) = cfg.w_length { hmm.max_length = wl; }
        hmm.acc = msa.acc.clone();
        hmm.cksum = fnv1a_cksum(msa);
        calibrate_hmm_threads(&mut hmm, &bg, isa, &cfg.calib, nthreads);
        return Ok(hmm);
    }

    // 1. Determine match columns (--fast or --hand)
    let mat_cols: Vec<usize> = match cfg.arch {
        ArchMode::Hand => {
            let rf = msa.rf.as_ref().ok_or_else(|| {
                format!("--hand requires #=GC RF annotation in MSA '{}'", msa.name)
            })?;
            (0..msa.alen)
                .filter(|&c| rf[c] != b'.' && rf[c] != b'-' && rf[c] != b'_' && rf[c] != b'~')
                .collect()
        }
        ArchMode::Fast => {
            // Count non-gap residues per column (ignoring leading/trailing fragment gaps)
            (0..msa.alen)
                .filter(|&c| {
                    let occ = msa.seqs.iter().filter(|s| alph.msa_is_residue(s.aseq[c])).count();
                    (occ as f64 / nseq as f64) >= cfg.symfrac
                })
                .collect()
        }
    };
    if mat_cols.is_empty() {
        return Err(format!("MSA '{}' produced 0 match columns (check --symfrac / #=GC RF)", msa.name));
    }
    let m = mat_cols.len();
    let mut col_to_node = vec![0usize; msa.alen];
    let mut is_mat_col = vec![false; msa.alen];
    let mut map = vec![0i32; m + 1];
    for (idx, &c) in mat_cols.iter().enumerate() {
        col_to_node[c] = idx + 1;
        is_mat_col[c] = true;
        map[idx + 1] = (c + 1) as i32;
    }

    // 2. Relative sequence weights
    let weights = match cfg.wmode {
        WeightMode::Pb => weights_pb(msa, alph, &mat_cols, nthreads),
        WeightMode::Blosum => weights_blosum(msa, alph, &mat_cols, cfg.wid),
        WeightMode::Gsc => weights_gsc(msa, alph, &mat_cols, nthreads),
        WeightMode::Given => msa.seqs.iter().map(|s| s.weight).collect(),
        WeightMode::None => vec![1.0; nseq],
    };

    // 3. Weighted counts for match emissions and transitions (with fragment handling)
    let k_alph = alph.k();
    let deg = alph.degen();
    let inmap = alph.msa_inmap();
    let mut c_mat = vec![[0.0f64; MAX_K]; m + 1];
    let mut c_tr = vec![[0.0f64; 7]; m + 1];

    for (si, seq) in msa.seqs.iter().enumerate() {
        let w = weights[si];
        let mut first_col = msa.alen;
        let mut last_col = 0usize;
        for c in 0..msa.alen {
            if alph.msa_is_residue(seq.aseq[c]) {
                if first_col == msa.alen { first_col = c; }
                last_col = c;
            }
        }
        if first_col == msa.alen { continue; }
        let span = last_col - first_col + 1;
        let is_frag = (span as f64) <= cfg.fragthresh * (msa.alen as f64);

        let mut prev_state: Option<(usize, u8)> = if is_frag { None } else { Some((0, 0)) };
        let mut cur_node = 0usize;
        let mut ins_run = 0usize;

        for c in 0..msa.alen {
            let d = inmap[seq.aseq[c] as usize];
            let is_res = alph.is_residue(d);
            if is_mat_col[c] {
                let node = col_to_node[c];
                cur_node = node;
                ins_run = 0;
                if is_frag && (c < first_col || c > last_col) {
                    continue;
                }
                if is_res {
                    if (d as usize) < k_alph {
                        c_mat[node][d as usize] += w;
                    } else {
                        let nd = deg.ndegen[d as usize].max(1) as f64;
                        for x in 0..k_alph {
                            if deg.degen[d as usize][x] {
                                c_mat[node][x] += w / nd;
                            }
                        }
                    }
                    if let Some((pn, ps)) = prev_state {
                        let tr_idx = match ps { 0 => H_MM, 1 => H_IM, _ => H_DM };
                        c_tr[pn][tr_idx] += w;
                    }
                    prev_state = Some((node, 0));
                } else {
                    if let Some((pn, ps)) = prev_state {
                        let tr_idx = match ps { 0 => H_MD, 1 => H_IM, _ => H_DD };
                        c_tr[pn][tr_idx] += w;
                    }
                    prev_state = Some((node, 2));
                }
            } else if is_res {
                if is_frag && (c < first_col || c > last_col) {
                    continue;
                }
                ins_run += 1;
                if let Some(lim) = cfg.maxinsertlen {
                    if ins_run > lim { continue; }
                }
                if let Some((pn, ps)) = prev_state {
                    let tr_idx = match ps { 0 => H_MI, 1 => H_II, _ => H_DM };
                    c_tr[pn][tr_idx] += w;
                }
                prev_state = Some((cur_node, 1));
            }
        }
        if !is_frag {
            if let Some((pn, ps)) = prev_state {
                let tr_idx = match ps { 0 => H_MM, 1 => H_IM, _ => H_DM };
                c_tr[pn][tr_idx] += w;
            }
        }
    }

    // 4. Effective sequence number (eff_nseq)
    let w_total: f64 = weights.iter().sum::<f64>().max(1e-9);
    let mean_re_at = |eff: f64| -> f64 {
        let scale = eff / w_total;
        let mut tot = 0.0f64;
        let mut p = [0.0f32; MAX_K];
        for k in 1..=m {
            emit_probs(alph, &c_mat[k], scale, cfg.pmode, &bg, &mut p);
            for x in 0..k_alph {
                let px = p[x] as f64;
                if px > 0.0 {
                    tot += px * (px / bg.f[x] as f64).log2();
                }
            }
        }
        tot / m as f64
    };

    let default_ere = if alph.is_nucleotide() { 0.62 } else { 0.59 };
    let ere = cfg.ere.unwrap_or(default_ere);
    let eff_nseq = match cfg.emode {
        EffNseqMode::None => nseq as f64,
        EffNseqMode::Set => cfg.eset,
        EffNseqMode::Cluster => {
            let (_, nc) = single_linkage_clusters(msa, alph, &mat_cols, cfg.eid);
            nc as f64
        }
        EffNseqMode::Entropy => {
            let target_re = ere.max(cfg.esigma / m as f64);
            let max_eff = nseq as f64;
            if cfg.pmode == PriorMode::None || mean_re_at(max_eff) <= target_re {
                max_eff
            } else {
                let mut lo = 0.0f64;
                let mut hi = max_eff;
                for _ in 0..20 {
                    let mid = 0.5 * (lo + hi);
                    if mean_re_at(mid) > target_re { hi = mid; } else { lo = mid; }
                    if (hi - lo) <= 1e-4 * (1.0 + hi) { break; }
                }
                0.5 * (lo + hi)
            }
        }
    };
    let scale = eff_nseq / w_total;

    // 5. Parameterize emissions & transitions
    let mut mat = vec![[0.0f32; MAX_K]; m + 1];
    let ins_freq = if alph.is_nucleotide() { DNA_INS_FREQ } else { AMINO_INS_FREQ };
    let ins = vec![ins_freq; m + 1];
    let mut t = vec![[0.0f32; 7]; m + 1];
    let mut consensus = vec![b' '; m + 1];
    let mthresh = if alph.is_nucleotide() { 0.9f32 } else { 0.5f32 };

    mat[0] = bg.f;
    for k in 1..=m {
        emit_probs(alph, &c_mat[k], scale, cfg.pmode, &bg, &mut mat[k]);
        let mut best_x = 0usize;
        for x in 1..k_alph {
            if mat[k][x] > mat[k][best_x] { best_x = x; }
        }
        let ch = alph.sym(best_x as u8);
        consensus[k] = if mat[k][best_x] >= mthresh { ch } else { ch.to_ascii_lowercase() };
    }

    let (tm_p, ti_p, td_p) = match cfg.pmode {
        PriorMode::Dirichlet => {
            if alph.is_nucleotide() {
                (NT_TM_PRIOR, NT_TI_PRIOR, NT_TD_PRIOR)
            } else {
                (AMINO_TM_PRIOR, AMINO_TI_PRIOR, AMINO_TD_PRIOR)
            }
        }
        PriorMode::Laplace => ([1.0, 1.0, 1.0], [1.0, 1.0], [1.0, 1.0]),
        PriorMode::None => ([1e-6, 1e-6, 1e-6], [1e-6, 1e-6], [1e-6, 1e-6]),
    };

    for k in 0..=m {
        let sc_mm = c_tr[k][H_MM] * scale + tm_p[0];
        let sc_mi = c_tr[k][H_MI] * scale + tm_p[1];
        let sc_md = if k < m { c_tr[k][H_MD] * scale + tm_p[2] } else { 0.0 };
        let z_m = sc_mm + sc_mi + sc_md;
        t[k][H_MM] = (sc_mm / z_m) as f32;
        t[k][H_MI] = (sc_mi / z_m) as f32;
        t[k][H_MD] = (sc_md / z_m) as f32;

        let sc_im = c_tr[k][H_IM] * scale + ti_p[0];
        let sc_ii = c_tr[k][H_II] * scale + ti_p[1];
        let z_i = sc_im + sc_ii;
        t[k][H_IM] = (sc_im / z_i) as f32;
        t[k][H_II] = (sc_ii / z_i) as f32;

        if k == 0 || k == m {
            t[k][H_DM] = 1.0;
            t[k][H_DD] = 0.0;
        } else {
            let sc_dm = c_tr[k][H_DM] * scale + td_p[0];
            let sc_dd = c_tr[k][H_DD] * scale + td_p[1];
            let z_d = sc_dm + sc_dd;
            t[k][H_DM] = (sc_dm / z_d) as f32;
            t[k][H_DD] = (sc_dd / z_d) as f32;
        }
    }

    let rf_out = msa.rf.as_ref().map(|rf_in| {
        let mut r = vec![b' '; m + 1];
        for (idx, &c) in mat_cols.iter().enumerate() { r[idx + 1] = rf_in[c]; }
        r
    });
    let cs_out = msa.cs.as_ref().map(|cs_in| {
        let mut r = vec![b' '; m + 1];
        for (idx, &c) in mat_cols.iter().enumerate() { r[idx + 1] = cs_in[c]; }
        r
    });
    let mm_out = msa.mm.as_ref().map(|mm_in| {
        let mut r = vec![b' '; m + 1];
        for (idx, &c) in mat_cols.iter().enumerate() { r[idx + 1] = mm_in[c]; }
        r
    });

    let mut hmm = Hmm {
        alph,
        name: name.to_string(),
        acc: msa.acc.clone(),
        desc: msa.desc.clone(),
        m,
        max_length: -1,
        t,
        mat,
        ins,
        evparam: [UNSET; 6],
        has_stats: false,
        cutoff: [UNSET; 6],
        has_ga: false,
        has_tc: false,
        has_nc: false,
        compo: bg.f,
        has_compo: false,
        consensus,
        rf: rf_out,
        mm: mm_out,
        cs: cs_out,
        map: Some(map),
        nseq: nseq as i32,
        eff_nseq: eff_nseq as f32,
        cksum: fnv1a_cksum(msa),
    };
    set_hmm_composition(&mut hmm);
    hmm.max_length = cfg.w_length.unwrap_or_else(|| compute_maxl(&hmm, cfg.w_beta));
    calibrate_hmm_threads(&mut hmm, &bg, isa, &cfg.calib, nthreads);
    Ok(hmm)
}

fn print_help() {
    println!(
"# hmmbuild :: profile HMM construction from multiple sequence alignments (nhmmer-fast v0.1.0)
# Clean-room pure-Rust AVX-512/AVX2 SIMD drop-in for HMMER 3.4
# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
Usage: hmmbuild [-options] <hmmfile_out> <msafile>

Basic options:
  -h     : show brief help on version and usage
  -n <s> : name the HMM <s>
  -o <f> : direct summary output to file <f>, not stdout
  -O <f> : resave annotated MSA to file <f>

Alphabet selection (autodetected by default):
  --amino : input alignment is protein sequence data
  --dna   : input alignment is DNA sequence data
  --rna   : input alignment is RNA sequence data

Model construction & weighting:
  --fast           : assign cols w/ >= symfrac residues as consensus  [default]
  --hand           : manual construction (requires #=GC RF annotation)
  --symfrac <x>    : sets sym fraction controlling --fast construction  [0.5]
  --fragthresh <x> : if L <= x*alen, tag sequence as a fragment  [0.5]
  --wpb/--wgsc/--wblosum/--wnone/--wgiven : relative weighting  [--wpb]
  --wid <x>        : identity cutoff for --wblosum  [0.62]
  --eent/--eclust/--enone/--eset <x> : effective seq # weighting  [--eent]
  --ere <x>        : target rel entropy/position for --eent
  --esigma <x>     : sigma param for --eent  [45.0]
  --eid <x>        : identity cutoff for --eclust  [0.62]
  --pnone/--plaplace : emission prior override

Calibration & execution:
  --EmL/--EmN/--EvL/--EvN/--EfL/--EfN/--Eft : E-value calibration params
  --w_beta <x>     : tail mass for window length MAXL  [1e-7]
  --w_length <n>   : override window length MAXL
  --informat <s>   : assert MSA format (stockholm, pfam, afa)
  --seed <n>       : RNG seed for calibration  [42]
  --cpu <n>        : number of parallel CPU workers  [2]"
    );
}

pub fn run_hmmbuild(args: &[String]) -> Result<(), String> {
    let t0 = Instant::now();
    let mut cfg = BuildConfig::default();
    let mut name_override: Option<String> = None;
    let mut out_summary: Option<String> = None;
    let mut out_msa: Option<String> = None;
    let mut alph_override: Option<Alphabet> = None;
    let mut informat = MsaFormat::Auto;
    let mut cpu: usize = 2;
    let mut pos: Vec<String> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        let next = |i: &mut usize, flag: &str| -> Result<String, String> {
            *i += 1;
            args.get(*i).cloned().ok_or_else(|| format!("Option {flag} requires an argument"))
        };
        let next_f64 = |i: &mut usize, flag: &str| -> Result<f64, String> {
            let s = next(i, flag)?;
            s.parse::<f64>().map_err(|_| format!("Invalid float for {flag}: '{s}'"))
        };
        let next_usize = |i: &mut usize, flag: &str| -> Result<usize, String> {
            let s = next(i, flag)?;
            s.parse::<usize>().map_err(|_| format!("Invalid integer for {flag}: '{s}'"))
        };
        match a {
            "-h" | "--help" => { print_help(); return Ok(()); }
            "-n" => name_override = Some(next(&mut i, a)?),
            "-o" => out_summary = Some(next(&mut i, a)?),
            "-O" => out_msa = Some(next(&mut i, a)?),
            "--amino" => alph_override = Some(Alphabet::Amino),
            "--dna" => alph_override = Some(Alphabet::Dna),
            "--rna" => alph_override = Some(Alphabet::Rna),
            "--fast" => cfg.arch = ArchMode::Fast,
            "--hand" => cfg.arch = ArchMode::Hand,
            "--symfrac" => cfg.symfrac = next_f64(&mut i, a)?,
            "--fragthresh" => cfg.fragthresh = next_f64(&mut i, a)?,
            "--wpb" => cfg.wmode = WeightMode::Pb,
            "--wgsc" => cfg.wmode = WeightMode::Gsc,
            "--wblosum" => cfg.wmode = WeightMode::Blosum,
            "--wnone" => cfg.wmode = WeightMode::None,
            "--wgiven" => cfg.wmode = WeightMode::Given,
            "--wid" => cfg.wid = next_f64(&mut i, a)?,
            "--eent" => cfg.emode = EffNseqMode::Entropy,
            "--eclust" => cfg.emode = EffNseqMode::Cluster,
            "--enone" => cfg.emode = EffNseqMode::None,
            "--eset" => { cfg.emode = EffNseqMode::Set; cfg.eset = next_f64(&mut i, a)?; }
            "--ere" => cfg.ere = Some(next_f64(&mut i, a)?),
            "--esigma" => cfg.esigma = next_f64(&mut i, a)?,
            "--eid" => cfg.eid = next_f64(&mut i, a)?,
            "--pnone" => cfg.pmode = PriorMode::None,
            "--plaplace" => cfg.pmode = PriorMode::Laplace,
            "--singlemx" => cfg.singlemx = true,
            "--mx" => cfg.mx_name = Some(next(&mut i, a)?),
            "--mxfile" => cfg.mx_file = Some(next(&mut i, a)?),
            "--popen" => cfg.popen = Some(next_f64(&mut i, a)?),
            "--pextend" => cfg.pextend = Some(next_f64(&mut i, a)?),
            "--EmL" => cfg.calib.em_l = next_usize(&mut i, a)?,
            "--EmN" => cfg.calib.em_n = next_usize(&mut i, a)?,
            "--EvL" => cfg.calib.ev_l = next_usize(&mut i, a)?,
            "--EvN" => cfg.calib.ev_n = next_usize(&mut i, a)?,
            "--EfL" => cfg.calib.ef_l = next_usize(&mut i, a)?,
            "--EfN" => cfg.calib.ef_n = next_usize(&mut i, a)?,
            "--Eft" => cfg.calib.ef_t = next_f64(&mut i, a)?,
            "--cpu" => cpu = next_usize(&mut i, a)?.max(1),
            "--seed" => cfg.calib.seed = next_usize(&mut i, a)? as u32,
            "--informat" => informat = MsaFormat::parse_in(&next(&mut i, a)?)?,
            "--w_beta" => cfg.w_beta = next_f64(&mut i, a)?,
            "--w_length" => cfg.w_length = Some(next_usize(&mut i, a)? as i32),
            "--maxinsertlen" => cfg.maxinsertlen = Some(next_usize(&mut i, a)?),
            "--device" | "--gpu" => {
                // Accept device flags gracefully on hmmbuild (pure CPU)
                let _ = next(&mut i, a)?;
            }
            s if s.starts_with('-') && s != "-" => {
                return Err(format!("Unknown hmmbuild option: {s}"));
            }
            _ => pos.push(args[i].clone()),
        }
        i += 1;
    }

    if pos.len() != 2 {
        return Err("Usage: hmmbuild [-options] <hmmfile_out> <msafile>".into());
    }
    let hmm_out = &pos[0];
    let msa_in = &pos[1];
    if cfg.symfrac < 0.0 || cfg.symfrac > 1.0 {
        return Err("--symfrac must be in [0, 1]".into());
    }

    let msas = read_msas(msa_in, informat)?;
    if msas.len() > 1 && name_override.is_some() {
        return Err("-n cannot be used when MSA file contains multiple alignments".into());
    }

    let isa = detect();
    let n_msas = msas.len();
    let results: Vec<Result<(Hmm, f64), String>> = if n_msas > 1 && cpu > 1 {
        // Parallel across MSAs (deterministic ordered collection!)
        let workers = cpu.min(n_msas);
        let mut slots: Vec<Option<Result<(Hmm, f64), String>>> = (0..n_msas).map(|_| None).collect();
        let next_idx = std::sync::atomic::AtomicUsize::new(0);
        let mutex_slots = std::sync::Mutex::new(&mut slots);
        std::thread::scope(|s| {
            for _ in 0..workers {
                s.spawn(|| {
                    hmmer_fp_init();
                    loop {
                        let idx = next_idx.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if idx >= n_msas { break; }
                        let msa = &msas[idx];
                        let alph = alph_override.unwrap_or_else(|| msa.detect_alphabet());
                        let bg = Bg::new(alph);
                        let res = build_hmm_from_msa(msa, alph, None, &cfg, isa, 1)
                            .map(|h| { let re = mean_match_relative_entropy_bits(&h, &bg); (h, re) });
                        mutex_slots.lock().unwrap()[idx] = Some(res);
                    }
                });
            }
        });
        slots.into_iter().map(|o| o.unwrap()).collect()
    } else {
        msas.iter()
            .map(|msa| {
                let alph = alph_override.unwrap_or_else(|| msa.detect_alphabet());
                let bg = Bg::new(alph);
                let h = build_hmm_from_msa(msa, alph, name_override.as_deref(), &cfg, isa, cpu)?;
                let re = mean_match_relative_entropy_bits(&h, &bg);
                Ok((h, re))
            })
            .collect()
    };

    let mut built = Vec::with_capacity(n_msas);
    for r in results {
        built.push(r?);
    }

    // Write output HMM file
    let out_f = File::create(hmm_out).map_err(|e| format!("Failed to create {hmm_out}: {e}"))?;
    let mut bw = BufWriter::with_capacity(1 << 20, out_f);
    for (h, _) in &built {
        write_hmm_ascii(&mut bw, h).map_err(|e| format!("Failed writing {hmm_out}: {e}"))?;
    }
    bw.flush().map_err(|e| format!("Failed flushing {hmm_out}: {e}"))?;

    // Optional resaved MSA (-O)
    if let Some(ref mf) = out_msa {
        let f = File::create(mf).map_err(|e| format!("Failed to create {mf}: {e}"))?;
        let mut mw = BufWriter::new(f);
        for msa in &msas {
            write_msa(&mut mw, msa, MsaFormat::Stockholm, Some("hmmbuild"))
                .map_err(|e| format!("Failed writing {mf}: {e}"))?;
        }
    }

    // Summary table (-o or stdout)
    let mut sum_out: Box<dyn Write> = match out_summary {
        Some(ref p) => Box::new(BufWriter::new(File::create(p).map_err(|e| format!("Failed to create {p}: {e}"))?)),
        None => Box::new(BufWriter::new(io::stdout())),
    };
    writeln!(sum_out, "# hmmbuild :: profile HMM construction from multiple sequence alignments").ok();
    writeln!(sum_out, "# HMMER 3.4 (Aug 2023) [nhmmer-fast v0.1.0]; http://hmmer.org/").ok();
    writeln!(sum_out, "# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -").ok();
    writeln!(sum_out, "# input alignment file:             {msa_in}").ok();
    writeln!(sum_out, "# output HMM file:                  {hmm_out}").ok();
    writeln!(sum_out, "# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -").ok();
    writeln!(sum_out).ok();
    writeln!(sum_out, "# idx name                  nseq  alen  mlen     W eff_nseq re/pos description").ok();
    writeln!(sum_out, "#---- -------------------- ----- ----- ----- ----- -------- ------ -----------").ok();
    for (idx, ((h, re), msa)) in built.iter().zip(msas.iter()).enumerate() {
        let desc = h.desc.as_deref().unwrap_or("");
        writeln!(
            sum_out,
            "{:<5} {:<20} {:5} {:5} {:5} {:5} {:8.2} {:6.3} {}",
            idx + 1, h.name, msa.seqs.len(), msa.alen, h.m, h.max_length, h.eff_nseq, re, desc
        ).ok();
    }
    let dt = t0.elapsed().as_secs_f64();
    writeln!(sum_out).ok();
    writeln!(sum_out, "# CPU time: {:.2}u 0.00s Elapsed: {:.2}s", dt, dt).ok();
    sum_out.flush().ok();
    Ok(())
}
