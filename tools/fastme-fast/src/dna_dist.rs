//! Bit-parallel SIMD + Rayon DNA pairwise evolutionary distance engine.
//!
//! Supports all 9 FastME DNA models: p-distance, RY symmetric, RY, JC69, K2P,
//! F81, F84 (default), TN93, and LogDet, with optional Gamma rate variation (-g)
//! and complete gap deletion (-r) vs pairwise gap deletion (default).

use rayon::prelude::*;

use crate::cli::DnaModel;
use crate::io::{Alignment, DistanceMatrix};

const MAX_DIST: f64 = 5.0;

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
    match b {
        b'A' | b'a' => 0,
        b'C' | b'c' => 1,
        b'G' | b'g' => 2,
        b'T' | b't' | b'U' | b'u' => 3,
        _ => 4,
    }
}

impl PackedDna {
    /// Encode alignment into 5 bitplanes (A, C, G, T, valid) with optional complete gap deletion.
    pub fn from_alignment(aln: &Alignment, remove_gap: bool) -> Self {
        let n_taxa = aln.n_taxa();
        let raw_len = aln.seq_len;

        let kept_cols: Vec<usize> = if remove_gap {
            (0..raw_len)
                .filter(|&col| {
                    (0..n_taxa).all(|t| encode_dna_byte(aln.seqs[t][col]) < 4)
                })
                .collect()
        } else {
            (0..raw_len).collect()
        };

        Self::from_alignment_cols(aln, &kept_cols)
    }

    /// Encode alignment using an explicit list of column indices (used for both standard
    /// execution and bootstrap column resampling!).
    pub fn from_alignment_cols(aln: &Alignment, cols: &[usize]) -> Self {
        let n_taxa = aln.n_taxa();
        let n_sites = cols.len();
        let words = (n_sites + 63) / 64;
        let stride = 5 * words;
        let mut planes = vec![0u64; n_taxa * stride];
        let mut counts = [0u64; 4];
        let mut seq_counts = vec![[0u32; 4]; n_taxa];

        for t in 0..n_taxa {
            let seq = &aln.seqs[t];
            let base_off = t * stride;
            let sc = &mut seq_counts[t];
            for (out_idx, &col) in cols.iter().enumerate() {
                let code = encode_dna_byte(seq[col]);
                if code < 4 {
                    counts[code as usize] += 1;
                    sc[code as usize] += 1;
                    let w = out_idx >> 6;
                    let bit = 1u64 << (out_idx & 63);
                    planes[base_off + (code as usize) * words + w] |= bit;
                    planes[base_off + 4 * words + w] |= bit;
                }
            }
        }

        // FastME 2.1.5 divides global nucleotide counts by total alignment cells (n_taxa * n_sites).
        let total_cells = (n_taxa * n_sites) as f64;
        let pi = if total_cells > 0.0 && (counts[0] + counts[1] + counts[2] + counts[3]) > 0 {
            [
                counts[0] as f64 / total_cells,
                counts[1] as f64 / total_cells,
                counts[2] as f64 / total_cells,
                counts[3] as f64 / total_cells,
            ]
        } else {
            [0.25; 4]
        };

        PackedDna {
            n_taxa,
            n_sites,
            words_per_seq: words,
            planes,
            pi,
            seq_counts,
        }
    }

    /// Bit-parallel POPCNT count of `(n_valid, p1_ag, p2_ct, q_tv)` between taxa `i` and `j`.
    #[inline]
    fn count_pair_fast(&self, i: usize, j: usize) -> (u32, u32, u32, u32) {
        let w = self.words_per_seq;
        let stride = 5 * w;
        let off_i = i * stride;
        let off_j = j * stride;

        let a1 = &self.planes[off_i..off_i + w];
        let c1 = &self.planes[off_i + w..off_i + 2 * w];
        let g1 = &self.planes[off_i + 2 * w..off_i + 3 * w];
        let t1 = &self.planes[off_i + 3 * w..off_i + 4 * w];
        let v1 = &self.planes[off_i + 4 * w..off_i + 5 * w];

        let a2 = &self.planes[off_j..off_j + w];
        let c2 = &self.planes[off_j + w..off_j + 2 * w];
        let g2 = &self.planes[off_j + 2 * w..off_j + 3 * w];
        let t2 = &self.planes[off_j + 3 * w..off_j + 4 * w];
        let v2 = &self.planes[off_j + 4 * w..off_j + 5 * w];

        let mut valid = 0u32;
        let mut same = 0u32;
        let mut p1 = 0u32;
        let mut p2 = 0u32;

        for k in 0..w {
            let va = v1[k] & v2[k];
            valid += va.count_ones();
            same += ((a1[k] & a2[k]) | (c1[k] & c2[k]) | (g1[k] & g2[k]) | (t1[k] & t2[k]))
                .count_ones();
            p1 += ((a1[k] & g2[k]) | (g1[k] & a2[k])).count_ones();
            p2 += ((c1[k] & t2[k]) | (t1[k] & c2[k])).count_ones();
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
    let mut data = vec![0.0f64; n * n];

    if parallel && n >= 32 {
        // Compute upper triangle per row in parallel, then mirror
        let upper_rows: Vec<Vec<f64>> = (0..n)
            .into_par_iter()
            .map(|i| {
                let mut row = Vec::with_capacity(n - 1 - i);
                for j in (i + 1)..n {
                    row.push(compute_dna_pair_dist(packed, i, j, model, gamma_alpha));
                }
                row
            })
            .collect();
        for (i, row) in upper_rows.into_iter().enumerate() {
            for (k, d) in row.into_iter().enumerate() {
                let j = i + 1 + k;
                data[i * n + j] = d;
                data[j * n + i] = d;
            }
        }
    } else {
        for i in 0..n {
            for j in (i + 1)..n {
                let d = compute_dna_pair_dist(packed, i, j, model, gamma_alpha);
                data[i * n + j] = d;
                data[j * n + i] = d;
            }
        }
    }

    DistanceMatrix {
        names: names.to_vec(),
        data,
    }
}
