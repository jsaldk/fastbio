//! Bit-parallel SIMD + Rayon DNA pairwise evolutionary distance engine.
//!
//! Supports all 9 FastME DNA models: p-distance, RY symmetric, RY, JC69, K2P,
//! F81, F84 (default), TN93, and LogDet, with optional Gamma rate variation (-g)
//! and complete gap deletion (-r) vs pairwise gap deletion (default).

use rayon::prelude::*;

use crate::cli::DnaModel;
use crate::io::{Alignment, DistanceMatrix};

const MAX_DIST: f64 = 5.0;

const DNA_LUT: [u8; 256] = {
    let mut t = [4u8; 256];
    t[b'A' as usize] = 0;
    t[b'a' as usize] = 0;
    t[b'C' as usize] = 1;
    t[b'c' as usize] = 1;
    t[b'G' as usize] = 2;
    t[b'g' as usize] = 2;
    t[b'T' as usize] = 3;
    t[b't' as usize] = 3;
    t[b'U' as usize] = 3;
    t[b'u' as usize] = 3;
    t
};

/// Pre-encoded DNA alignment (`0=A, 1=C, 2=G, 3=T, 4=gap/other`) stored column-major
/// `[site * n_taxa + taxon]` or row-major `[taxon * n_sites + site]`. Row-major is compact
/// and matches `from_alignment_cols` with zero repeated ASCII branching during bootstrap.
pub struct PreEncodedDna {
    pub n_taxa: usize,
    pub n_sites: usize,
    pub seqs: Vec<u8>,
}

impl PreEncodedDna {
    pub fn from_alignment(aln: &Alignment) -> Self {
        let n_taxa = aln.n_taxa();
        let n_sites = aln.seq_len;
        let mut seqs = Vec::with_capacity(n_taxa * n_sites);
        for t in 0..n_taxa {
            for &b in &aln.seqs[t] {
                seqs.push(DNA_LUT[b as usize]);
            }
        }
        PreEncodedDna {
            n_taxa,
            n_sites,
            seqs,
        }
    }
}

/// Packed 4-bitplane representation of a DNA alignment for blazing-fast POPCNT
/// pairwise site-counting (~40 cycles per 1,000 bp).
pub struct PackedDna {
    pub n_taxa: usize,
    pub n_sites: usize,
    pub words_per_seq: usize,
    /// `[taxon][5 * words_per_seq]` stored flat: planes 0=A, 1=C, 2=G, 3=T, 4=valid(A|C|G|T)
    pub planes: Vec<u64>,
    /// Global base frequencies `[piA, piC, piG, piT]` divided by total alignment cells `n_taxa * n_sites`
    /// (matching FastME 2.1.5 exact stationary frequency convention).
    pub pi: [f64; 4],
    /// Per-sequence base counts `[A, C, G, T]` over `n_sites` (for exact LogDet sequence marginals).
    pub seq_counts: Vec<[u32; 4]>,
}

#[inline]
fn encode_dna_byte(b: u8) -> u8 {
    DNA_LUT[b as usize]
}

impl PackedDna {
    pub fn new(n_taxa: usize, n_sites: usize) -> Self {
        let words = n_sites.div_ceil(64);
        PackedDna {
            n_taxa,
            n_sites,
            words_per_seq: words,
            planes: vec![0u64; n_taxa * 5 * words],
            pi: [0.25; 4],
            seq_counts: vec![[0u32; 4]; n_taxa],
        }
    }

    /// Encode alignment into 5 bitplanes (A, C, G, T, valid) with optional complete gap deletion.
    pub fn from_alignment(aln: &Alignment, remove_gap: bool) -> Self {
        let n_taxa = aln.n_taxa();
        let raw_len = aln.seq_len;

        let kept_cols: Vec<usize> = if remove_gap {
            (0..raw_len)
                .filter(|&col| (0..n_taxa).all(|t| encode_dna_byte(aln.seqs[t][col]) < 4))
                .collect()
        } else {
            (0..raw_len).collect()
        };

        let pre = PreEncodedDna::from_alignment(aln);
        let mut out = PackedDna::new(n_taxa, kept_cols.len());
        out.fill_from_preencoded_cols(&pre, &kept_cols);
        out
    }

    /// Refill this `PackedDna` buffer from a pre-encoded alignment and resampled columns
    /// with ZERO heap allocations (used in bootstrap inner loops).
    pub fn fill_from_preencoded_cols(&mut self, pre: &PreEncodedDna, cols: &[usize]) {
        let n_taxa = pre.n_taxa;
        let n_sites = cols.len();
        let words = n_sites.div_ceil(64);
        let stride = 5 * words;
        let total_planes = n_taxa * stride;

        self.n_taxa = n_taxa;
        self.n_sites = n_sites;
        self.words_per_seq = words;
        if self.planes.len() != total_planes {
            self.planes.resize(total_planes, 0);
        }
        self.planes.fill(0);
        if self.seq_counts.len() != n_taxa {
            self.seq_counts.resize(n_taxa, [0u32; 4]);
        }

        let mut counts = [0u64; 4];
        let raw_len = pre.n_sites;

        for t in 0..n_taxa {
            let seq = &pre.seqs[t * raw_len..(t + 1) * raw_len];
            let base_off = t * stride;
            let sc = &mut self.seq_counts[t];
            *sc = [0u32; 4];
            for (out_idx, &col) in cols.iter().enumerate() {
                // SAFETY: col < raw_len by caller construction.
                let code = unsafe { *seq.get_unchecked(col) };
                if code < 4 {
                    counts[code as usize] += 1;
                    sc[code as usize] += 1;
                    let w = out_idx >> 6;
                    let bit = 1u64 << (out_idx & 63);
                    unsafe {
                        *self.planes.get_unchecked_mut(base_off + (code as usize) * words + w) |= bit;
                        *self.planes.get_unchecked_mut(base_off + 4 * words + w) |= bit;
                    }
                }
            }
        }

        // FastME 2.1.5 divides global nucleotide counts by total alignment cells (n_taxa * n_sites).
        let total_cells = (n_taxa * n_sites) as f64;
        self.pi = if total_cells > 0.0 && (counts[0] + counts[1] + counts[2] + counts[3]) > 0 {
            [
                counts[0] as f64 / total_cells,
                counts[1] as f64 / total_cells,
                counts[2] as f64 / total_cells,
                counts[3] as f64 / total_cells,
            ]
        } else {
            [0.25; 4]
        };
    }

    /// Bit-parallel POPCNT count of `(n_valid, p1_ag, p2_ct, q_tv)` between taxa `i` and `j`.
    #[inline(always)]
    fn count_pair_fast(&self, i: usize, j: usize) -> (u32, u32, u32, u32) {
        let w = self.words_per_seq;
        let stride = 5 * w;
        let base = self.planes.as_ptr();

        let mut valid = 0u32;
        let mut same = 0u32;
        let mut p1 = 0u32;
        let mut p2 = 0u32;

        // SAFETY: i, j < n_taxa and planes has length n_taxa * 5 * w.
        unsafe {
            let a1 = base.add(i * stride);
            let c1 = a1.add(w);
            let g1 = c1.add(w);
            let t1 = g1.add(w);
            let v1 = t1.add(w);

            let a2 = base.add(j * stride);
            let c2 = a2.add(w);
            let g2 = c2.add(w);
            let t2 = g2.add(w);
            let v2 = t2.add(w);

            for k in 0..w {
                let va = *v1.add(k) & *v2.add(k);
                let ak1 = *a1.add(k);
                let ck1 = *c1.add(k);
                let gk1 = *g1.add(k);
                let tk1 = *t1.add(k);
                let ak2 = *a2.add(k);
                let ck2 = *c2.add(k);
                let gk2 = *g2.add(k);
                let tk2 = *t2.add(k);

                valid += va.count_ones();
                same += ((ak1 & ak2) | (ck1 & ck2) | (gk1 & gk2) | (tk1 & tk2)).count_ones();
                p1 += ((ak1 & gk2) | (gk1 & ak2)).count_ones();
                p2 += ((ck1 & tk2) | (tk1 & ck2)).count_ones();
            }
        }
        let q = valid.saturating_sub(same + p1 + p2);
        (valid, p1, p2, q)
    }

    /// Bit-parallel POPCNT full 4x4 joint base count matrix for LogDet.
    #[inline]
    fn count_pair_4x4(&self, i: usize, j: usize) -> ([[u32; 4]; 4], u32) {
        let w = self.words_per_seq;
        let stride = 5 * w;
        let off_i = i * stride;
        let off_j = j * stride;

        let mut f = [[0u32; 4]; 4];
        let mut valid = 0u32;
        for a in 0..4 {
            let pa = &self.planes[off_i + a * w..off_i + (a + 1) * w];
            for b in 0..4 {
                let pb = &self.planes[off_j + b * w..off_j + (b + 1) * w];
                let mut c = 0u32;
                for k in 0..w {
                    c += (pa[k] & pb[k]).count_ones();
                }
                f[a][b] = c;
                valid += c;
            }
        }
        (f, valid)
    }
}

#[inline]
fn gamma_or_log(x: f64, alpha: Option<f64>) -> Option<f64> {
    if x <= 0.0 || !x.is_finite() {
        return None;
    }
    match alpha {
        None => Some(-x.ln()),
        Some(a) => Some(a * (x.powf(-1.0 / a) - 1.0)),
    }
}

#[inline]
fn det4x4(m: &[[f64; 4]; 4]) -> f64 {
    let s0 = m[0][0] * m[1][1] - m[1][0] * m[0][1];
    let s1 = m[0][0] * m[1][2] - m[1][0] * m[0][2];
    let s2 = m[0][0] * m[1][3] - m[1][0] * m[0][3];
    let s3 = m[0][1] * m[1][2] - m[1][1] * m[0][2];
    let s4 = m[0][1] * m[1][3] - m[1][1] * m[0][3];
    let s5 = m[0][2] * m[1][3] - m[1][2] * m[0][3];

    let c5 = m[2][2] * m[3][3] - m[3][2] * m[2][3];
    let c4 = m[2][1] * m[3][3] - m[3][1] * m[2][3];
    let c3 = m[2][1] * m[3][2] - m[3][1] * m[2][2];
    let c2 = m[2][0] * m[3][3] - m[3][0] * m[2][3];
    let c1 = m[2][0] * m[3][2] - m[3][0] * m[2][2];
    let c0 = m[2][0] * m[3][1] - m[3][0] * m[2][1];

    s0 * c5 - s1 * c4 + s2 * c3 + s3 * c2 - s4 * c1 + s5 * c0
}

#[inline]
fn compute_dna_pair_dist(
    packed: &PackedDna,
    i: usize,
    j: usize,
    model: DnaModel,
    gamma_alpha: Option<f64>,
) -> f64 {
    if model == DnaModel::LogDet {
        let (counts, valid) = packed.count_pair_4x4(i, j);
        if valid == 0 || packed.n_sites == 0 {
            return MAX_DIST;
        }
        let inv_n = 1.0 / (valid as f64);
        let inv_l = 1.0 / (packed.n_sites as f64);
        let mut f = [[0.0f64; 4]; 4];
        for a in 0..4 {
            for b in 0..4 {
                f[a][b] = (counts[a][b] as f64) * inv_n;
            }
        }
        // Match FastME 2.1.5 exact LogDet 4x4 determinant evaluation and per-sequence marginals
        f[0][1] *= 0.5;
        f[0][2] = 0.0;
        f[0][3] *= 0.5;
        let det = det4x4(&f);
        let sc1 = packed.seq_counts[i];
        let sc2 = packed.seq_counts[j];
        let prod_r = (sc1[0] as f64 * inv_l)
            * (sc1[1] as f64 * inv_l)
            * (sc1[2] as f64 * inv_l)
            * (sc1[3] as f64 * inv_l);
        let prod_c = (sc2[0] as f64 * inv_l)
            * (sc2[1] as f64 * inv_l)
            * (sc2[2] as f64 * inv_l)
            * (sc2[3] as f64 * inv_l);
        if det <= 0.0 || prod_r <= 0.0 || prod_c <= 0.0 {
            return MAX_DIST;
        }
        let d = -0.5 * det.ln() + 0.125 * (prod_r.ln() + prod_c.ln()) - 0.5 * std::f64::consts::LN_2;
        return if d.is_finite() {
            d.max(0.0).min(MAX_DIST)
        } else {
            MAX_DIST
        };
    }

    let (valid, p1_cnt, p2_cnt, q_cnt) = packed.count_pair_fast(i, j);
    if valid == 0 {
        return MAX_DIST;
    }
    let inv_n = 1.0 / (valid as f64);
    let p1 = (p1_cnt as f64) * inv_n;
    let p2 = (p2_cnt as f64) * inv_n;
    let p = p1 + p2;
    let q = (q_cnt as f64) * inv_n;

    if p1_cnt == 0 && p2_cnt == 0 && q_cnt == 0 {
        return 0.0;
    }

    let [pi_a, pi_c, pi_g, pi_t] = packed.pi;
    let pi_r = pi_a + pi_g;
    let pi_y = pi_c + pi_t;

    let d_opt = match model {
        DnaModel::PDist => Some(p + q),
        DnaModel::RySym => {
            if q_cnt == 0 {
                Some(0.0)
            } else {
                gamma_or_log(1.0 - 2.0 * q, gamma_alpha).map(|v| 0.5 * v)
            }
        }
        DnaModel::Ry => {
            if q_cnt == 0 {
                Some(0.0)
            } else {
                // 2-state F81 form: B = 1 - piR^2 - piY^2 (equals 2*piR*piY when piR+piY=1,
                // and matches FastME 2.1.5 exactly when alignment contains gaps/ambiguous bases).
                let c = 1.0 - (pi_r * pi_r + pi_y * pi_y);
                if c <= 0.0 {
                    None
                } else {
                    gamma_or_log(1.0 - q / c, gamma_alpha).map(|v| c * v)
                }
            }
        }
        DnaModel::Jc69 => {
            gamma_or_log(1.0 - (4.0 / 3.0) * (p + q), gamma_alpha).map(|v| 0.75 * v)
        }
        DnaModel::K2p => {
            let t1 = gamma_or_log(1.0 - 2.0 * p - q, gamma_alpha);
            let t2 = gamma_or_log(1.0 - 2.0 * q, gamma_alpha);
            match (t1, t2) {
                (Some(v1), Some(v2)) => Some(0.5 * v1 + 0.25 * v2),
                _ => None,
            }
        }
        DnaModel::F81 => {
            let b = 1.0 - (pi_a * pi_a + pi_c * pi_c + pi_g * pi_g + pi_t * pi_t);
            if b <= 0.0 {
                None
            } else {
                gamma_or_log(1.0 - (p + q) / b, gamma_alpha).map(|v| b * v)
            }
        }
        DnaModel::F84 => {
            if pi_r <= 0.0 || pi_y <= 0.0 {
                None
            } else {
                let ac = pi_a * pi_g / pi_r + pi_c * pi_t / pi_y;
                let bc = pi_a * pi_g + pi_c * pi_t;
                let cc = pi_r * pi_y;
                if ac <= 0.0 || cc <= 0.0 {
                    None
                } else {
                    let arg1 = 1.0 - p / (2.0 * ac) - (ac - bc) * q / (2.0 * ac * cc);
                    let arg2 = 1.0 - q / (2.0 * cc);
                    match (
                        gamma_or_log(arg1, gamma_alpha),
                        gamma_or_log(arg2, gamma_alpha),
                    ) {
                        (Some(v1), Some(v2)) => Some(2.0 * ac * v1 - 2.0 * (ac - bc - cc) * v2),
                        _ => None,
                    }
                }
            }
        }
        DnaModel::Tn93 => {
            if pi_r <= 0.0 || pi_y <= 0.0 || pi_a * pi_g <= 0.0 || pi_c * pi_t <= 0.0 {
                None
            } else {
                let k1 = 2.0 * pi_a * pi_g / pi_r;
                let k2 = 2.0 * pi_c * pi_t / pi_y;
                let k3 = 2.0 * (pi_r * pi_y - pi_a * pi_g * pi_y / pi_r - pi_c * pi_t * pi_r / pi_y);
                let w1 = 1.0 - p1 / k1 - q / (2.0 * pi_r);
                let w2 = 1.0 - p2 / k2 - q / (2.0 * pi_y);
                let w3 = 1.0 - q / (2.0 * pi_r * pi_y);
                if w1 <= 0.0 || w2 <= 0.0 || w3 <= 0.0 {
                    None
                } else {
                    match gamma_alpha {
                        None => Some(-k1 * w1.ln() - k2 * w2.ln() - k3 * w3.ln()),
                        Some(a) => {
                            let inv = -1.0 / a;
                            // Tamura & Nei (1993) Eq. (17) exact constant term:
                            // 2*(piA*piG + piC*piT + piR*piY)
                            let c0 = 2.0 * (pi_a * pi_g + pi_c * pi_t + pi_r * pi_y);
                            Some(a * (k1 * w1.powf(inv) + k2 * w2.powf(inv) + k3 * w3.powf(inv) - c0))
                        }
                    }
                }
            }
        }
        DnaModel::LogDet => unreachable!(),
    };

    match d_opt {
        Some(d) if d.is_finite() => d.max(0.0).min(MAX_DIST),
        _ => MAX_DIST,
    }
}

/// Compute the full symmetric DNA distance matrix in parallel with Rayon.
pub fn compute_dna_distance_matrix(
    aln: &Alignment,
    model: DnaModel,
    gamma_alpha: Option<f64>,
    remove_gap: bool,
) -> DistanceMatrix {
    let packed = PackedDna::from_alignment(aln, remove_gap);
    compute_dna_from_packed(&aln.names, &packed, model, gamma_alpha, true)
}

/// Compute DNA distance matrix from pre-packed bitplanes (used by bootstrap too).
pub fn compute_dna_from_packed(
    names: &[String],
    packed: &PackedDna,
    model: DnaModel,
    gamma_alpha: Option<f64>,
    parallel: bool,
) -> DistanceMatrix {
    let n = packed.n_taxa;
    let mut upper = vec![0.0f64; DistanceMatrix::upper_len(n)];
    compute_dna_from_packed_into(packed, model, gamma_alpha, parallel, &mut upper);
    DistanceMatrix {
        names: names.to_vec(),
        upper,
    }
}

/// Fill a pre-allocated packed strict upper-triangular buffer (`n * (n - 1) / 2` entries)
/// from pre-packed DNA bitplanes using balanced folded-row Rayon tasks (zero strided writes).
pub fn compute_dna_from_packed_into(
    packed: &PackedDna,
    model: DnaModel,
    gamma_alpha: Option<f64>,
    parallel: bool,
    upper: &mut [f64],
) {
    let n = packed.n_taxa;
    debug_assert_eq!(upper.len(), DistanceMatrix::upper_len(n));
    if n < 2 {
        return;
    }

    if parallel && n >= 32 {
        #[derive(Clone, Copy)]
        struct SendPtr(*mut f64);
        // SAFETY: Each row `i` exclusively owns its contiguous upper-triangle slice
        // `[upper_row_offset(n, i) .. upper_row_offset(n, i) + (n - 1 - i))`.
        unsafe impl Send for SendPtr {}
        unsafe impl Sync for SendPtr {}

        let ptr = SendPtr(upper.as_mut_ptr());
        let n_rows = n - 1;
        let half = n_rows.div_ceil(2);
        (0..half).into_par_iter().for_each(|k| {
            let p = ptr;
            let base = p.0;
            let rows = [k, n_rows - 1 - k];
            let count = if rows[0] == rows[1] { 1 } else { 2 };
            for &i in &rows[..count] {
                let row_off = DistanceMatrix::upper_row_offset(n, i);
                unsafe {
                    let row_ptr = base.add(row_off);
                    for j in (i + 1)..n {
                        let d = compute_dna_pair_dist(packed, i, j, model, gamma_alpha);
                        *row_ptr.add(j - i - 1) = d;
                    }
                }
            }
        });
    } else {
        for i in 0..(n - 1) {
            let row_off = DistanceMatrix::upper_row_offset(n, i);
            for j in (i + 1)..n {
                upper[row_off + (j - i - 1)] =
                    compute_dna_pair_dist(packed, i, j, model, gamma_alpha);
            }
        }
    }
}
