//! Clean-room HMMER3 profile HMM construction from MSA (jackhmmer rounds 2..N)
//! and HMMER3/f ASCII checkpoint writer (--chkhmm).
//!
//! Implements published HMMER3 construction pipeline:
//!   - RF-anchored (or optional --symfrac) match/insert architecture
//!   - Fragment detection (--fragthresh)
//!   - Relative sequence weighting: --wpb (Henikoff 1994), --wblosum (--wid), --wgsc, --wnone
//!   - Effective sequence number: --eent / --eentexp (--ere 0.59, --esigma 45.0), --eclust (--eid), --enone, --eset
//!   - Priors: published Sjölander et al. (1996, CABIOS 12:327-345) 9-component protein Dirichlet mixture
//!     (`blocks9`), plus --plaplace (+1) and --pnone (raw frequencies)
//!   - HMMER3/f ASCII file export

use crate::alphabet::{K, SYM};
use crate::bg::Bg;
use crate::calibrate::{calibrate_hmm_mt, CalibConfig};
use crate::hmm::{Hmm, FLAMBDA, FTAU, H_DD, H_DM, H_II, H_IM, H_MD, H_MI, H_MM, MLAMBDA, MMU, UNSET, VLAMBDA, VMU};
use crate::msa::{msa_digit, Msa};
use crate::scoremat::set_hmm_composition;
use crate::simd::Isa;
use std::io::{self, Write};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeightMode {
    Pb,
    Gsc,
    Blosum,
    None,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EffNseqMode {
    Entropy,
    EntropyExp,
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
    pub fragthresh: f64,
    pub symfrac: Option<f64>,
    pub wmode: WeightMode,
    pub wid: f64,
    pub emode: EffNseqMode,
    pub ere: f64,
    pub esigma: f64,
    pub eid: f64,
    pub eset: f64,
    pub pmode: PriorMode,
    pub calib: CalibConfig,
}

impl Default for BuildConfig {
    fn default() -> Self {
        BuildConfig {
            fragthresh: 0.5,
            symfrac: None,
            wmode: WeightMode::Pb,
            wid: 0.62,
            emode: EffNseqMode::Entropy,
            ere: 0.59,
            esigma: 45.0,
            eid: 0.62,
            eset: 1.0,
            pmode: PriorMode::Dirichlet,
            calib: CalibConfig::default(),
        }
    }
}

/// Published 9-component protein Dirichlet mixture prior (Sjölander et al. 1996, CABIOS 12:327-345,
/// `blocks9`, alphabet order ACDEFGHIKLMNPQRSTVWY).
const DM9_Q: [f64; 9] = [
    0.182942, 0.057653, 0.089828, 0.079253, 0.083127, 0.091170, 0.115950, 0.066041, 0.234036,
];

const DM9_ALPHA: [[f64; K]; 9] = [
    // 0: small/aliphatic/neutral (A, S, T, V, G)
    [0.270671, 0.039848, 0.017576, 0.016415, 0.014268, 0.131916, 0.012391, 0.022599, 0.020358, 0.030727,
     0.015315, 0.048298, 0.053803, 0.020662, 0.023612, 0.216147, 0.147226, 0.065438, 0.003758, 0.009621],
    // 1: acidic/polar (D, E, N, Q, K, S)
    [0.021465, 0.010300, 0.011741, 0.010883, 0.385651, 0.016416, 0.076196, 0.035329, 0.013921, 0.093517,
     0.022034, 0.028593, 0.013086, 0.023011, 0.018866, 0.029156, 0.018153, 0.036100, 0.071770, 0.419641],
    // 2: glycine-rich / loop
    [0.561459, 0.045448, 0.438366, 0.764167, 0.087364, 0.259114, 0.214940, 0.145928, 0.762204, 0.247320,
     0.118662, 0.441564, 0.174822, 0.530840, 0.465529, 0.583402, 0.445586, 0.227050, 0.029510, 0.121090],
    // 3: hydrophobic/aliphatic core (I, L, V, M)
    [0.070143, 0.011140, 0.019479, 0.094657, 0.013162, 0.048038, 0.077000, 0.032939, 0.576639, 0.072293,
     0.028240, 0.080372, 0.037661, 0.185037, 0.506783, 0.073732, 0.071587, 0.042532, 0.011254, 0.028723],
    // 4: hydrophobic (L, I, V, F, M)
    [0.041103, 0.014794, 0.005610, 0.010216, 0.153602, 0.007797, 0.007175, 0.299635, 0.010849, 0.999446,
     0.210189, 0.006127, 0.013021, 0.019798, 0.014509, 0.012049, 0.035799, 0.180085, 0.012744, 0.026466],
    // 5: negatively charged (D, E, N, Q)
    [0.115607, 0.037381, 0.012414, 0.018179, 0.051778, 0.017255, 0.004911, 0.796882, 0.017074, 0.285858,
     0.075811, 0.014548, 0.015092, 0.011382, 0.012696, 0.027535, 0.088333, 0.944340, 0.004373, 0.016741],
    // 6: polar/charged (D, E, K, N, Q, R, S, T)
    [0.093461, 0.004737, 0.387252, 0.347841, 0.010822, 0.105877, 0.049776, 0.014963, 0.094276, 0.027761,
     0.010040, 0.187869, 0.050018, 0.110039, 0.038668, 0.119471, 0.065802, 0.025430, 0.003215, 0.018742],
    // 7: conserved/Pro/Gly/Cys/Trp
    [0.452171, 0.114613, 0.062460, 0.115702, 0.284246, 0.140204, 0.100358, 0.550230, 0.143995, 0.700649,
     0.276580, 0.118569, 0.097470, 0.126673, 0.143634, 0.278983, 0.358482, 0.661750, 0.061533, 0.199373],
    // 8: broad background-like component
    [0.005193, 0.004039, 0.006722, 0.006121, 0.003468, 0.016931, 0.003647, 0.002184, 0.005019, 0.005990,
     0.001473, 0.004158, 0.009055, 0.003630, 0.006583, 0.003172, 0.003690, 0.002967, 0.002772, 0.002692],
];

/// Fixed protein insert emission distribution (HMMER3 background insert frequencies).
const INS_FREQ: [f32; K] = [
    0.068141, 0.012007, 0.062338, 0.065139, 0.031319, 0.090254, 0.024115, 0.037122, 0.068741, 0.067640,
    0.014308, 0.054833, 0.064739, 0.041525, 0.055133, 0.092655, 0.062338, 0.050530, 0.010206, 0.026916,
];

/// Standard HMMER3 transition Dirichlet prior pseudocounts:
/// tm = (M->M, M->I, M->D), ti = (I->M, I->I), td = (D->M, D->D).
const TM_PRIOR: [f64; 3] = [0.7939, 0.0278, 0.0135];
const TI_PRIOR: [f64; 2] = [0.1551, 0.1331];
const TD_PRIOR: [f64; 2] = [0.9002, 0.5630];

/// Lanczos approximation to ln(Gamma(x)) for x > 0 (accurate to ~1e-13).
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

/// Apply 9-component Dirichlet mixture prior to observed residue counts `c[0..20]`.
fn dirichlet_posterior(c: &[f64; K], out: &mut [f32; K]) {
    let c_sum: f64 = c.iter().sum();
    let mut log_w = [0.0f64; 9];
    let mut max_lw = f64::NEG_INFINITY;
    for m in 0..9 {
        let a = &DM9_ALPHA[m];
        let a_sum: f64 = a.iter().sum();
        let mut lw = DM9_Q[m].ln() + lgamma(a_sum) - lgamma(a_sum + c_sum);
        for x in 0..K {
            if c[x] > 0.0 {
                lw += lgamma(a[x] + c[x]) - lgamma(a[x]);
            }
        }
        log_w[m] = lw;
        if lw > max_lw {
            max_lw = lw;
        }
    }
    let mut w = [0.0f64; 9];
    let mut w_sum = 0.0f64;
    for m in 0..9 {
        w[m] = (log_w[m] - max_lw).exp();
        w_sum += w[m];
    }
    for m in 0..9 {
        w[m] /= w_sum;
    }

    let mut p = [0.0f64; K];
    let mut p_sum = 0.0f64;
    for m in 0..9 {
        let a = &DM9_ALPHA[m];
        let denom = a.iter().sum::<f64>() + c_sum;
        let wm = w[m];
        for x in 0..K {
            p[x] += wm * (c[x] + a[x]) / denom;
        }
    }
    for x in 0..K {
        p_sum += p[x];
    }
    for x in 0..K {
        out[x] = (p[x] / p_sum) as f32;
    }
}

/// Apply chosen emission prior to scaled counts `c * scale`.
fn emit_probs(c: &[f64; K], scale: f64, pmode: PriorMode, bg: &Bg, out: &mut [f32; K]) {
    let mut sc = [0.0f64; K];
    for x in 0..K {
        sc[x] = c[x] * scale;
    }
    match pmode {
        PriorMode::Dirichlet => dirichlet_posterior(&sc, out),
        PriorMode::Laplace => {
            let denom: f64 = sc.iter().sum::<f64>() + K as f64;
            for x in 0..K {
                out[x] = ((sc[x] + 1.0) / denom) as f32;
            }
        }
        PriorMode::None => {
            let sum: f64 = sc.iter().sum();
            if sum > 0.0 {
                for x in 0..K {
                    out[x] = (sc[x] / sum) as f32;
                }
            } else {
                *out = bg.f;
            }
        }
    }
}

/// Henikoff & Henikoff (1994) position-based sequence weights over match columns.
fn weights_pb(msa: &Msa, mat_cols: &[usize]) -> Vec<f64> {
    let n = msa.seqs.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![1.0];
    }
    let mut w = vec![0.0f64; n];
    let mut npos = vec![0usize; n];
    for &col in mat_cols {
        let mut cnt = [0u32; K];
        let mut r = 0u32;
        for s in &msa.seqs {
            if let Some(d) = msa_digit(s.aseq[col]) {
                if cnt[d as usize] == 0 {
                    r += 1;
                }
                cnt[d as usize] += 1;
            }
        }
        if r == 0 {
            continue;
        }
        let rf = r as f64;
        for (i, s) in msa.seqs.iter().enumerate() {
            if let Some(d) = msa_digit(s.aseq[col]) {
                w[i] += 1.0 / (rf * cnt[d as usize] as f64);
                npos[i] += 1;
            }
        }
    }
    for i in 0..n {
        if npos[i] > 0 {
            w[i] /= npos[i] as f64;
        }
    }
    let sum: f64 = w.iter().sum();
    if sum > 0.0 {
        let f = n as f64 / sum;
        for wi in &mut w {
            *wi *= f;
        }
    } else {
        for wi in &mut w {
            *wi = 1.0;
        }
    }
    w
}

/// Pairwise fractional identity across aligned columns (denominator = min non-gap length).
fn pair_id(a: &[u8], b: &[u8], mat_cols: &[usize]) -> f64 {
    let mut ident = 0usize;
    let mut na = 0usize;
    let mut nb = 0usize;
    for &c in mat_cols {
        let da = msa_digit(a[c]);
        let db = msa_digit(b[c]);
        if da.is_some() { na += 1; }
        if db.is_some() { nb += 1; }
        if let (Some(x), Some(y)) = (da, db) {
            if x == y { ident += 1; }
        }
    }
    let denom = na.min(nb);
    if denom == 0 { 0.0 } else { ident as f64 / denom as f64 }
}

/// Single-linkage clustering of MSA sequences at fractional identity cutoff `id_cut`.
fn single_linkage_clusters(msa: &Msa, mat_cols: &[usize], id_cut: f64) -> (Vec<usize>, usize) {
    let n = msa.seqs.len();
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    for i in 0..n {
        for j in (i + 1)..n {
            if pair_id(&msa.seqs[i].aseq, &msa.seqs[j].aseq, mat_cols) >= id_cut {
                let ri = find(&mut parent, i);
                let rj = find(&mut parent, j);
                if ri != rj {
                    parent[rj] = ri;
                }
            }
        }
    }
    let mut cid_map = vec![usize::MAX; n];
    let mut nc = 0usize;
    let mut assign = vec![0usize; n];
    for i in 0..n {
        let r = find(&mut parent, i);
        if cid_map[r] == usize::MAX {
            cid_map[r] = nc;
            nc += 1;
        }
        assign[i] = cid_map[r];
    }
    (assign, nc)
}

/// Henikoff simple filter weights (--wblosum).
fn weights_blosum(msa: &Msa, mat_cols: &[usize], wid: f64) -> Vec<f64> {
    let n = msa.seqs.len();
    if n <= 1 {
        return vec![1.0; n];
    }
    let (assign, nc) = single_linkage_clusters(msa, mat_cols, wid);
    let mut csize = vec![0usize; nc];
    for &c in &assign {
        csize[c] += 1;
    }
    let mut w = vec![0.0f64; n];
    let scale = n as f64 / nc as f64;
    for i in 0..n {
        w[i] = scale / csize[assign[i]] as f64;
    }
    w
}

/// Gerstein-Sonnhammer-Chothia (1994) tree weights via simple UPGMA (--wgsc).
fn weights_gsc(msa: &Msa, mat_cols: &[usize]) -> Vec<f64> {
    let n = msa.seqs.len();
    if n <= 1 {
        return vec![1.0; n];
    }
    if n > 1000 {
        // Fallback to PB for huge alignments to avoid O(N^3) UPGMA stall
        return weights_pb(msa, mat_cols);
    }
    let mut dist = vec![vec![0.0f64; n]; n];
    for i in 0..n {
        for j in (i + 1)..n {
            let d = 1.0 - pair_id(&msa.seqs[i].aseq, &msa.seqs[j].aseq, mat_cols);
            dist[i][j] = d;
            dist[j][i] = d;
        }
    }
    // Simple UPGMA clusters
    struct Cl {
        members: Vec<usize>,
        height: f64,
    }
    let mut cls: Vec<Option<Cl>> = (0..n).map(|i| Some(Cl { members: vec![i], height: 0.0 })).collect();
    let mut w = vec![0.0f64; n];
    let mut active = n;
    while active > 1 {
        let mut bi = 0;
        let mut bj = 0;
        let mut best = f64::INFINITY;
        for i in 0..cls.len() {
            if cls[i].is_none() { continue; }
            for j in (i + 1)..cls.len() {
                if cls[j].is_none() { continue; }
                let mi = &cls[i].as_ref().unwrap().members;
                let mj = &cls[j].as_ref().unwrap().members;
                let mut s = 0.0;
                for &a in mi {
                    for &b in mj {
                        s += dist[a][b];
                    }
                }
                let d = s / (mi.len() * mj.len()) as f64;
                if d < best {
                    best = d;
                    bi = i;
                    bj = j;
                }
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

/// Build and calibrate a profile HMM from an MSA (for `jackhmmer` rounds 2..N).
pub fn build_hmm_from_msa(
    msa: &Msa,
    name: &str,
    desc: Option<&str>,
    cfg: &BuildConfig,
    bg: &Bg,
    isa: Isa,
) -> Hmm {
    build_hmm_from_msa_mt(msa, name, desc, cfg, bg, isa, 1)
}

/// Multi-threaded deterministic variant of `build_hmm_from_msa` (parallelizes E-value calibration
/// across `threads` when active queries < worker threads).
pub fn build_hmm_from_msa_mt(
    msa: &Msa,
    name: &str,
    desc: Option<&str>,
    cfg: &BuildConfig,
    bg: &Bg,
    isa: Isa,
    threads: usize,
) -> Hmm {
    let nseq = msa.seqs.len();
    assert!(nseq > 0, "cannot build HMM from empty MSA");

    // 1. Determine match columns: RF-anchored by default, or --symfrac if explicitly set
    let mat_cols: Vec<usize> = if let Some(sf) = cfg.symfrac {
        (0..msa.alen)
            .filter(|&c| {
                let occ = msa.seqs.iter().filter(|s| msa_digit(s.aseq[c]).is_some()).count();
                (occ as f64 / nseq as f64) >= sf
            })
            .collect()
    } else {
        (0..msa.alen).filter(|&c| msa.rf[c] == b'x' || msa.rf[c] == b'X').collect()
    };
    let m = mat_cols.len().max(1);

    // Map each alignment column -> Some(1..=m) if match column, else None
    let mut col_to_node = vec![0usize; msa.alen];
    let mut is_mat_col = vec![false; msa.alen];
    for (idx, &c) in mat_cols.iter().enumerate() {
        col_to_node[c] = idx + 1;
        is_mat_col[c] = true;
    }

    // 2. Sequence weights
    let weights = match cfg.wmode {
        WeightMode::Pb => weights_pb(msa, &mat_cols),
        WeightMode::Blosum => weights_blosum(msa, &mat_cols, cfg.wid),
        WeightMode::Gsc => weights_gsc(msa, &mat_cols),
        WeightMode::None => vec![1.0; nseq],
    };

    // 3. Weighted counts for match emissions and transitions (with fragment handling)
    let mut c_mat = vec![[0.0f64; K]; m + 1];
    let mut c_tr = vec![[0.0f64; 7]; m + 1];

    // State codes: 0 = B/M, 1 = I, 2 = D
    for (si, seq) in msa.seqs.iter().enumerate() {
        let w = weights[si];
        let mut first_col = msa.alen;
        let mut last_col = 0usize;
        for c in 0..msa.alen {
            if msa_digit(seq.aseq[c]).is_some() {
                if first_col == msa.alen {
                    first_col = c;
                }
                last_col = c;
            }
        }
        if first_col == msa.alen {
            continue;
        }
        let span = last_col - first_col + 1;
        let is_frag = (span as f64) <= cfg.fragthresh * (msa.alen as f64);

        let mut prev_state: Option<(usize, u8)> = if is_frag { None } else { Some((0, 0)) };
        let mut cur_node = 0usize;

        for c in 0..msa.alen {
            let dig = msa_digit(seq.aseq[c]);
            if is_mat_col[c] {
                let node = col_to_node[c];
                cur_node = node;
                if is_frag && (c < first_col || c > last_col) {
                    continue;
                }
                if let Some(d) = dig {
                    c_mat[node][d as usize] += w;
                    if let Some((pn, ps)) = prev_state {
                        let tr_idx = match ps {
                            0 => H_MM,
                            1 => H_IM,
                            _ => H_DM,
                        };
                        c_tr[pn][tr_idx] += w;
                    }
                    prev_state = Some((node, 0));
                } else {
                    if let Some((pn, ps)) = prev_state {
                        let tr_idx = match ps {
                            0 => H_MD,
                            1 => H_IM, // I->D rare, fold into I->M
                            _ => H_DD,
                        };
                        c_tr[pn][tr_idx] += w;
                    }
                    prev_state = Some((node, 2));
                }
            } else if let Some(_) = dig {
                if is_frag && (c < first_col || c > last_col) {
                    continue;
                }
                if let Some((pn, ps)) = prev_state {
                    let tr_idx = match ps {
                        0 => H_MI,
                        1 => H_II,
                        _ => H_DM, // D->I rare, fold into D->M
                    };
                    c_tr[pn][tr_idx] += w;
                }
                prev_state = Some((cur_node, 1));
            }
        }
        if !is_frag {
            if let Some((pn, ps)) = prev_state {
                let tr_idx = match ps {
                    0 => H_MM,
                    1 => H_IM,
                    _ => H_DM,
                };
                c_tr[pn][tr_idx] += w;
            }
        }
    }

    // 4. Effective sequence number (eff_nseq)
    let w_total: f64 = weights.iter().sum::<f64>().max(1e-9);
    let mean_re_at = |eff: f64| -> f64 {
        let scale = eff / w_total;
        let mut tot = 0.0f64;
        let mut p = [0.0f32; K];
        for k in 1..=m {
            emit_probs(&c_mat[k], scale, cfg.pmode, bg, &mut p);
            for x in 0..K {
                let px = p[x] as f64;
                if px > 0.0 {
                    tot += px * (px / bg.f[x] as f64).log2();
                }
            }
        }
        tot / m as f64
    };

    let eff_nseq = match cfg.emode {
        EffNseqMode::None => nseq as f64,
        EffNseqMode::Set => cfg.eset,
        EffNseqMode::Cluster => {
            let (_, nc) = single_linkage_clusters(msa, &mat_cols, cfg.eid);
            nc as f64
        }
        EffNseqMode::Entropy | EffNseqMode::EntropyExp => {
            let target_re = cfg.ere.max(cfg.esigma / m as f64);
            let max_eff = nseq as f64;
            if cfg.pmode == PriorMode::None {
                max_eff
            } else if mean_re_at(max_eff) <= target_re {
                max_eff
            } else {
                let mut lo = 0.0f64;
                let mut hi = max_eff;
                for _ in 0..32 {
                    let mid = 0.5 * (lo + hi);
                    if mean_re_at(mid) > target_re {
                        hi = mid;
                    } else {
                        lo = mid;
                    }
                }
                0.5 * (lo + hi)
            }
        }
    };
    let scale = eff_nseq / w_total;

    // 5. Parameterize HMM emissions & transitions
    let mut mat = vec![[0.0f32; K]; m + 1];
    let ins = vec![INS_FREQ; m + 1];
    let mut t = vec![[0.0f32; 7]; m + 1];
    let mut consensus = vec![b' '; m + 1];

    mat[0] = bg.f;
    for k in 1..=m {
        emit_probs(&c_mat[k], scale, cfg.pmode, bg, &mut mat[k]);
        let mut best_x = 0usize;
        for x in 1..K {
            if mat[k][x] > mat[k][best_x] {
                best_x = x;
            }
        }
        let ch = SYM[best_x];
        consensus[k] = if mat[k][best_x] >= 0.5 { ch } else { ch.to_ascii_lowercase() };
    }

    let (tm_p, ti_p, td_p) = match cfg.pmode {
        PriorMode::Dirichlet => (TM_PRIOR, TI_PRIOR, TD_PRIOR),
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

    let mut rf = vec![b' '; m + 1];
    for k in 1..=m {
        rf[k] = b'x';
    }

    let mut hmm = Hmm {
        name: name.to_string(),
        acc: None,
        desc: desc.filter(|s| !s.is_empty()).map(|s| s.to_string()),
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
        rf: Some(rf),
        mm: None,
        cs: None,
        nseq: nseq as i32,
        eff_nseq: eff_nseq as f32,
    };
    set_hmm_composition(&mut hmm);
    calibrate_hmm_mt(&mut hmm, bg, isa, &cfg.calib, threads);
    hmm
}

fn fmt_nlog(p: f32) -> String {
    if p <= 0.0 {
        "      *".to_string()
    } else {
        format!("{:7.5}", -(p as f64).ln())
    }
}

/// Write an HMM in standard HMMER3/f ASCII save format (for `--chkhmm`).
pub fn write_hmm_ascii<W: Write>(w: &mut W, hmm: &Hmm) -> io::Result<()> {
    writeln!(w, "HMMER3/f [3.4 | Aug 2023]")?;
    writeln!(w, "NAME  {}", hmm.name)?;
    if let Some(a) = &hmm.acc {
        writeln!(w, "ACC   {a}")?;
    }
    if let Some(d) = &hmm.desc {
        writeln!(w, "DESC  {d}")?;
    }
    writeln!(w, "LENG  {}", hmm.m)?;
    writeln!(w, "ALPH  amino")?;
    writeln!(w, "RF    {}", if hmm.rf.is_some() { "yes" } else { "no" })?;
    writeln!(w, "MM    no")?;
    writeln!(w, "CONS  yes")?;
    writeln!(w, "CS    no")?;
    writeln!(w, "MAP   no")?;
    if hmm.nseq > 0 {
        writeln!(w, "NSEQ  {}", hmm.nseq)?;
    }
    if hmm.eff_nseq > 0.0 {
        writeln!(w, "EFFN  {:.6}", hmm.eff_nseq)?;
    }
    if hmm.has_stats {
        writeln!(w, "STATS LOCAL MSV      {:8.4}  {:.5}", hmm.evparam[MMU], hmm.evparam[MLAMBDA])?;
        writeln!(w, "STATS LOCAL VITERBI  {:8.4}  {:.5}", hmm.evparam[VMU], hmm.evparam[VLAMBDA])?;
        writeln!(w, "STATS LOCAL FORWARD  {:8.4}  {:.5}", hmm.evparam[FTAU], hmm.evparam[FLAMBDA])?;
    }
    write!(w, "HMM        ")?;
    for x in 0..K {
        write!(w, "  {}      ", SYM[x] as char)?;
    }
    writeln!(w)?;
    writeln!(w, "            m->m     m->i     m->d     i->m     i->i     d->m     d->d")?;
    write!(w, "  COMPO  ")?;
    for x in 0..K {
        write!(w, "  {}", fmt_nlog(hmm.compo[x]))?;
    }
    writeln!(w)?;
    write!(w, "         ")?;
    for x in 0..K {
        write!(w, "  {}", fmt_nlog(hmm.ins[0][x]))?;
    }
    writeln!(w)?;
    write!(w, "         ")?;
    for s in 0..7 {
        write!(w, "  {}", fmt_nlog(hmm.t[0][s]))?;
    }
    writeln!(w)?;

    for k in 1..=hmm.m {
        write!(w, "{:7}  ", k)?;
        for x in 0..K {
            write!(w, "  {}", fmt_nlog(hmm.mat[k][x]))?;
        }
        let cons_c = hmm.consensus[k] as char;
        let rf_c = hmm.rf.as_ref().map(|r| r[k] as char).unwrap_or('-');
        writeln!(w, "      - {} {} - -", cons_c, rf_c)?;
        write!(w, "         ")?;
        for x in 0..K {
            write!(w, "  {}", fmt_nlog(hmm.ins[k][x]))?;
        }
        writeln!(w)?;
        write!(w, "         ")?;
        for s in 0..7 {
            write!(w, "  {}", fmt_nlog(hmm.t[k][s]))?;
        }
        writeln!(w)?;
    }
    writeln!(w, "//")?;
    Ok(())
}
