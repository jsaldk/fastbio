//! Substitution models, symmetric Jacobi eigendecomposition, Yang (1994) 4-category
//! discrete Gamma mean rates, +I invariant sites, and precomputed spectral/tip tables.

use crate::aa_models::{self, AaModelParams};
use crate::alignment::{tip_code_mask_u32, DataType};
use crate::simd::{exact_exp, exact_log};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AaMatrix {
    Lg,
    Wag,
    Jtt,
    Dayhoff,
    Blosum62,
    Gtr,
}

impl AaMatrix {
    pub fn name(self) -> &'static str {
        match self {
            AaMatrix::Lg => "LG",
            AaMatrix::Wag => "WAG",
            AaMatrix::Jtt => "JTT",
            AaMatrix::Dayhoff => "DAYHOFF",
            AaMatrix::Blosum62 => "BLOSUM62",
            AaMatrix::Gtr => "GTR",
        }
    }

    pub fn params(self) -> Option<&'static AaModelParams> {
        match self {
            AaMatrix::Lg => Some(&aa_models::LG),
            AaMatrix::Wag => Some(&aa_models::WAG),
            AaMatrix::Jtt => Some(&aa_models::JTT),
            AaMatrix::Dayhoff => Some(&aa_models::DAYHOFF),
            AaMatrix::Blosum62 => Some(&aa_models::BLOSUM62),
            AaMatrix::Gtr => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RateHet {
    Gamma, // 4-category discrete Gamma (mean rates, Yang 1994)
    Cat,   // RAxML CAT search, final GAMMA evaluation (or uniform if -V)
    Uniform,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelSpec {
    pub raw_name: String,
    pub data_type: DataType,
    pub rate_het: RateHet,
    pub invar: bool,
    pub empirical_freqs: bool,
    pub aa_matrix: Option<AaMatrix>,
    pub dna_constraint: Option<String>, // JC69 / K80 / HKY85
}

impl ModelSpec {
    pub fn parse(model_str: &str, disable_rate_het: bool, dna_override: Option<&str>) -> Result<Self, String> {
        let up = model_str.trim().to_ascii_uppercase();
        let dna_constraint = dna_override.map(|s| s.to_string());

        // DNA models
        match up.as_str() {
            "GTRGAMMA" | "GTRGAMMAX" => {
                return Ok(Self {
                    raw_name: model_str.to_string(),
                    data_type: DataType::Dna,
                    rate_het: if disable_rate_het {
                        RateHet::Uniform
                    } else {
                        RateHet::Gamma
                    },
                    invar: false,
                    empirical_freqs: true,
                    aa_matrix: None,
                    dna_constraint,
                });
            }
            "GTRGAMMAI" | "GTRGAMMAIX" => {
                return Ok(Self {
                    raw_name: model_str.to_string(),
                    data_type: DataType::Dna,
                    rate_het: if disable_rate_het {
                        RateHet::Uniform
                    } else {
                        RateHet::Gamma
                    },
                    invar: true,
                    empirical_freqs: true,
                    aa_matrix: None,
                    dna_constraint,
                });
            }
            "GTRCAT" | "GTRCATX" => {
                return Ok(Self {
                    raw_name: model_str.to_string(),
                    data_type: DataType::Dna,
                    rate_het: if disable_rate_het {
                        RateHet::Uniform
                    } else {
                        RateHet::Cat
                    },
                    invar: false,
                    empirical_freqs: true,
                    aa_matrix: None,
                    dna_constraint,
                });
            }
            "GTRCATI" | "GTRCATIX" => {
                return Ok(Self {
                    raw_name: model_str.to_string(),
                    data_type: DataType::Dna,
                    rate_het: if disable_rate_het {
                        RateHet::Uniform
                    } else {
                        RateHet::Cat
                    },
                    invar: true,
                    empirical_freqs: true,
                    aa_matrix: None,
                    dna_constraint,
                });
            }
            _ => {}
        }

        // Protein models:
        // Accept RAxML canonical: PROTGAMMA[I]<MAT>[F|X], PROTCAT[I]<MAT>[F|X]
        // AND suffix-I aliases:  PROTGAMMA<MAT>I[F|X], PROTCAT<MAT>I[F|X]
        if let Some(rest) = up.strip_prefix("PROT") {
            let (base_rate, after_rate) = if let Some(r) = rest.strip_prefix("GAMMA") {
                (RateHet::Gamma, r)
            } else if let Some(r) = rest.strip_prefix("CAT") {
                (RateHet::Cat, r)
            } else {
                return Err(format!("Model {model_str} does not exist"));
            };

            let mut s = after_rate;
            let mut invar = false;
            let mut emp_f = false;

            // Prefix 'I' (RAxML standard: PROTGAMMAILG, PROTGAMMAILGF)
            if let Some(r) = s.strip_prefix('I') {
                invar = true;
                s = r;
            }
            // Suffix 'F' or 'X' (careful: "DAYHOFF" ends in 'F', so only strip F if not exact "DAYHOFF"!)
            if s != "DAYHOFF" {
                if let Some(r) = s.strip_suffix('F') {
                    emp_f = true;
                    s = r;
                } else if let Some(r) = s.strip_suffix('X') {
                    emp_f = true;
                    s = r;
                }
            }
            // Suffix 'I' (convenience alias: PROTGAMMALGI, PROTGAMMALGIF)
            if !invar {
                if let Some(r) = s.strip_suffix('I') {
                    invar = true;
                    s = r;
                }
            }

            let mat = match s {
                "LG" => AaMatrix::Lg,
                "WAG" => AaMatrix::Wag,
                "JTT" => AaMatrix::Jtt,
                "DAYHOFF" | "DCMUT" => AaMatrix::Dayhoff,
                "BLOSUM62" => AaMatrix::Blosum62,
                "GTR" => AaMatrix::Gtr,
                _ => return Err(format!("Model {model_str} does not exist")),
            };

            return Ok(Self {
                raw_name: model_str.to_string(),
                data_type: DataType::Protein,
                rate_het: if disable_rate_het {
                    RateHet::Uniform
                } else {
                    base_rate
                },
                invar,
                empirical_freqs: emp_f || mat == AaMatrix::Gtr,
                aa_matrix: Some(mat),
                dna_constraint: None,
            });
        }

        Err(format!("Model {model_str} does not exist"))
    }

    pub fn n_rates(&self) -> usize {
        match self.rate_het {
            RateHet::Uniform => 1,
            RateHet::Gamma | RateHet::Cat => 4,
        }
    }

    pub fn matrix_label(&self) -> &'static str {
        match self.data_type {
            DataType::Dna => match self.dna_constraint.as_deref() {
                Some("JC69") => "JC69",
                Some("K80") => "K80",
                Some("HKY85") => "HKY85",
                _ => "GTR",
            },
            DataType::Protein => self.aa_matrix.unwrap_or(AaMatrix::Lg).name(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct SubstModel {
    pub spec: ModelSpec,
    pub n_states: usize,
    pub n_rates: usize,
    /// Equilibrium frequencies pi[0..S]
    pub pi: Vec<f64>,
    /// Free DNA GTR rates [AC, AG, AT, CG, CT, GT=1.0] (or AA lower-tri 190 rates)
    pub gtr_rates: [f64; 6],
    pub aa_exchange: Vec<f64>, // length 190 if Protein
    /// Gamma shape parameter alpha
    pub alpha: f64,
    /// Proportion of invariant sites (0.0 if !spec.invar)
    pub pinv: f64,
    /// Discrete rate category multipliers (length n_rates)
    pub rates: Vec<f64>,
    /// Eigenvalues lambda[0..S] of normalized Q (lambda <= 0)
    pub eigenvals: Vec<f64>,
    /// U[i * S + m] = V[i, m] / sqrt(pi_i)
    pub u_mat: Vec<f64>,
    /// U_inv[m * S + j] = V[j, m] * sqrt(pi_j)
    pub u_inv: Vec<f64>,
    /// W^T[m * S + j] = sqrt(pi_j) * V[j, m]  (identical to u_inv! Used in symmetric spectral dot!)
    pub w_mat: Vec<f64>,
    /// W_tip[code * S + m] = sum_{j in mask(code)} W^T[m, j]
    pub w_tip: Vec<f64>,
}

impl SubstModel {
    pub fn new(spec: ModelSpec, emp_freqs: &[f64]) -> Self {
        let n_states = spec.data_type.n_states();
        let n_rates = spec.n_rates();
        let mut pi = vec![1.0 / (n_states as f64); n_states];
        let mut aa_exchange = Vec::new();

        match spec.data_type {
            DataType::Dna => {
                if matches!(spec.dna_constraint.as_deref(), Some("JC69") | Some("K80")) {
                    pi = vec![0.25; 4];
                } else {
                    pi.copy_from_slice(&emp_freqs[..4]);
                }
            }
            DataType::Protein => {
                let mat = spec.aa_matrix.unwrap_or(AaMatrix::Lg);
                if let Some(p) = mat.params() {
                    aa_exchange = p.exchange_lower.to_vec();
                    if spec.empirical_freqs {
                        pi.copy_from_slice(&emp_freqs[..20]);
                    } else {
                        pi.copy_from_slice(p.freqs);
                    }
                } else {
                    // PROTGAMMAGTR: start from LG exchangeabilities
                    aa_exchange = aa_models::LG_EXCHANGE.to_vec();
                    pi.copy_from_slice(&emp_freqs[..20]);
                }
            }
        }
        // Normalize pi
        let psum: f64 = pi.iter().sum();
        for x in &mut pi {
            *x /= psum;
        }

        let mut m = Self {
            spec: spec.clone(),
            n_states,
            n_rates,
            pi,
            gtr_rates: [1.0; 6],
            aa_exchange,
            alpha: 1.0,
            pinv: if spec.invar { 0.05 } else { 0.0 },
            rates: vec![1.0; n_rates],
            eigenvals: vec![0.0; n_states],
            u_mat: vec![0.0; n_states * n_states],
            u_inv: vec![0.0; n_states * n_states],
            w_mat: vec![0.0; n_states * n_states],
            w_tip: vec![0.0; spec.data_type.n_tip_codes() * n_states],
        };
        m.update_rates();
        m.update_eigen();
        m
    }

    /// Build a fast 1-rate rapid-search projection keeping the exact optimized `Q` & `pi`
    /// (used for rapid bootstrap replicates and initial rapid topology search before final GAMMA polish).
    pub fn to_rapid_1rate(&self) -> Self {
        let mut m = self.clone();
        m.n_rates = 1;
        m.rates = vec![1.0];
        m.pinv = 0.0;
        m.spec.invar = false;
        m.spec.rate_het = RateHet::Uniform;
        m
    }

    pub fn update_rates(&mut self) {
        if self.n_rates == 1 {
            self.rates = vec![1.0];
        } else {
            let mut r = discrete_gamma_mean_rates(self.alpha, self.n_rates);
            // Note: RAxML rescales variable Gamma category rates by 1/(1 - pinv) when +I is active,
            // so expected tree length across all sites equals the sum of branch lengths.
            if self.spec.invar && self.pinv > 0.0 && self.pinv < 0.9999 {
                let scale = 1.0 / (1.0 - self.pinv);
                for x in &mut r {
                    *x *= scale;
                }
            }
            self.rates = r;
        }
    }

    pub fn update_eigen(&mut self) {
        let s = self.n_states;
        let mut r_sym = vec![0.0f64; s * s];
        match self.spec.data_type {
            DataType::Dna => {
                // Order: 0=A, 1=C, 2=G, 3=T
                // gtr_rates: [AC, AG, AT, CG, CT, GT]
                let pairs = [(0, 1, 0), (0, 2, 1), (0, 3, 2), (1, 2, 3), (1, 3, 4), (2, 3, 5)];
                for (i, j, k) in pairs {
                    let v = self.gtr_rates[k];
                    r_sym[i * s + j] = v;
                    r_sym[j * s + i] = v;
                }
            }
            DataType::Protein => {
                let mut idx = 0usize;
                for i in 1..20 {
                    for j in 0..i {
                        let v = self.aa_exchange[idx];
                        idx += 1;
                        r_sym[i * s + j] = v;
                        r_sym[j * s + i] = v;
                    }
                }
            }
        }

        // Build Q_{ij} = R_{ij} * pi_j, Q_{ii} = -sum_{j!=i} Q_{ij}, normalize mean rate = 1
        let mut q = vec![0.0f64; s * s];
        let mut mean_rate = 0.0;
        for i in 0..s {
            let mut row_sum = 0.0;
            for j in 0..s {
                if i != j {
                    let v = r_sym[i * s + j] * self.pi[j];
                    q[i * s + j] = v;
                    row_sum += v;
                }
            }
            q[i * s + i] = -row_sum;
            mean_rate += self.pi[i] * row_sum;
        }
        let inv_mr = if mean_rate > 0.0 {
            1.0 / mean_rate
        } else {
            1.0
        };
        for x in &mut q {
            *x *= inv_mr;
        }

        // Symmetrize: B = Pi^(1/2) Q Pi^(-1/2)
        let mut sqrt_pi = vec![0.0f64; s];
        let mut inv_sqrt_pi = vec![0.0f64; s];
        for i in 0..s {
            sqrt_pi[i] = self.pi[i].sqrt();
            inv_sqrt_pi[i] = 1.0 / sqrt_pi[i];
        }
        let mut b = vec![0.0f64; s * s];
        for i in 0..s {
            b[i * s + i] = q[i * s + i];
            for j in (i + 1)..s {
                let sym = sqrt_pi[i] * q[i * s + j] * inv_sqrt_pi[j];
                b[i * s + j] = sym;
                b[j * s + i] = sym;
            }
        }

        let (mut vals, mut vecs) = jacobi_eigen_symmetric(&b, s);

        // Sort eigenvalues descending (so lambda_0 = 0 is deterministic first)
        let mut order: Vec<usize> = (0..s).collect();
        order.sort_by(|&a, &b_idx| vals[b_idx].total_cmp(&vals[a]));
        let mut sorted_vals = vec![0.0f64; s];
        let mut sorted_vecs = vec![0.0f64; s * s];
        for (new_m, &old_m) in order.iter().enumerate() {
            let ev = if new_m == 0 && vals[old_m].abs() < 1e-10 {
                0.0
            } else {
                vals[old_m].min(0.0)
            };
            sorted_vals[new_m] = ev;
            // Canonicalize eigenvector sign for 100% determinism
            let mut max_abs = 0.0;
            let mut max_sign = 1.0;
            for i in 0..s {
                let v = vecs[i * s + old_m];
                if v.abs() > max_abs {
                    max_abs = v.abs();
                    max_sign = if v >= 0.0 { 1.0 } else { -1.0 };
                }
            }
            for i in 0..s {
                sorted_vecs[i * s + new_m] = vecs[i * s + old_m] * max_sign;
            }
        }
        vals = sorted_vals;
        vecs = sorted_vecs;

        self.eigenvals = vals;
        for i in 0..s {
            for m in 0..s {
                let v_im = vecs[i * s + m];
                self.u_mat[i * s + m] = inv_sqrt_pi[i] * v_im;
                self.u_inv[m * s + i] = sqrt_pi[i] * v_im;
                self.w_mat[m * s + i] = sqrt_pi[i] * v_im;
            }
        }

        // Precompute W_tip[code * S + m] = sum_{j in mask(code)} W^T[m, j]
        let n_codes = self.spec.data_type.n_tip_codes();
        self.w_tip.fill(0.0);
        for code in 0..n_codes {
            let mask = tip_code_mask_u32(self.spec.data_type, code as u8);
            for m in 0..s {
                let mut acc = 0.0;
                for j in 0..s {
                    if (mask & (1u32 << j)) != 0 {
                        acc += self.w_mat[m * s + j];
                    }
                }
                self.w_tip[code * s + m] = acc;
            }
        }
    }

    /// Compute transition matrices P(r_k * t) for all rates r = 0..R (layout [r * S * S + i * S + j])
    /// using bit-exact `exact_exp`.
    pub fn transition_matrices(&self, t: f64, out_p: &mut [f64]) {
        let s = self.n_states;
        let ss = s * s;
        let mut exps = [0.0f64; 20];
        for r in 0..self.n_rates {
            let rt = self.rates[r] * t;
            for m in 0..s {
                exps[m] = exact_exp(self.eigenvals[m] * rt);
            }
            let pm = &mut out_p[r * ss..(r + 1) * ss];
            for i in 0..s {
                let u_row = &self.u_mat[i * s..(i + 1) * s];
                for j in 0..s {
                    let mut acc = 0.0;
                    for m in 0..s {
                        acc += (u_row[m] * exps[m]) * self.u_inv[m * s + j];
                    }
                    pm[i * s + j] = if acc > 0.0 { acc } else { 0.0 };
                }
            }
        }
    }

    /// Build tip lookup table `tbl[code * R * S + r * S + i] = sum_{j in mask(code)} P[r][i][j]`
    pub fn build_tip_table(&self, p_mats: &[f64], out_tbl: &mut [f64]) {
        let s = self.n_states;
        let r_cnt = self.n_rates;
        let rs = r_cnt * s;
        let ss = s * s;
        let n_codes = self.spec.data_type.n_tip_codes();
        for code in 0..n_codes {
            let mask = tip_code_mask_u32(self.spec.data_type, code as u8);
            let dst = &mut out_tbl[code * rs..(code + 1) * rs];
            if mask.count_ones() == 1 {
                let j = mask.trailing_zeros() as usize;
                for r in 0..r_cnt {
                    let pm = &p_mats[r * ss..(r + 1) * ss];
                    for i in 0..s {
                        dst[r * s + i] = pm[i * s + j];
                    }
                }
            } else {
                for r in 0..r_cnt {
                    let pm = &p_mats[r * ss..(r + 1) * ss];
                    for i in 0..s {
                        let mut acc = 0.0;
                        for j in 0..s {
                            if (mask & (1u32 << j)) != 0 {
                                acc += pm[i * s + j];
                            }
                        }
                        dst[r * s + i] = acc;
                    }
                }
            }
        }
    }

    /// Compute spectral exponential vectors e0, e1, e2 (each length R * S) at branch length `t`
    #[inline]
    pub fn spectral_exps(&self, t: f64, e0: &mut [f64], e1: &mut [f64], e2: &mut [f64]) {
        let s = self.n_states;
        for r in 0..self.n_rates {
            let rk = self.rates[r];
            for m in 0..s {
                let lr = self.eigenvals[m] * rk;
                let v0 = exact_exp(lr * t);
                let idx = r * s + m;
                e0[idx] = v0;
                e1[idx] = lr * v0;
                e2[idx] = (lr * lr) * v0;
            }
        }
    }
}

/// Deterministic cyclic Jacobi eigendecomposition of an `n x n` real symmetric matrix.
/// Returns `(eigenvalues, eigenvectors_col_major_in_row_major_buf)` where `vecs[i*n + m]` is component `i` of eigenvector `m`.
fn jacobi_eigen_symmetric(a_in: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a = a_in.to_vec();
    let mut v = vec![0.0f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }

    for _sweep in 0..100 {
        let mut max_off = 0.0f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q].abs();
                if apq > max_off {
                    max_off = apq;
                }
            }
        }
        if max_off < 1e-15 {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                if apq.abs() < 1e-16 {
                    continue;
                }
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                a[p * n + p] = app - t * apq;
                a[q * n + q] = aqq + t * apq;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;

                for k in 0..n {
                    if k != p && k != q {
                        let akp = a[k * n + p];
                        let akq = a[k * n + q];
                        let np = c * akp - s * akq;
                        let nq = s * akp + c * akq;
                        a[k * n + p] = np;
                        a[p * n + k] = np;
                        a[k * n + q] = nq;
                        a[q * n + k] = nq;
                    }
                }
                for k in 0..n {
                    let vkp = v[k * n + p];
                    let vkq = v[k * n + q];
                    v[k * n + p] = c * vkp - s * vkq;
                    v[k * n + q] = s * vkp + c * vkq;
                }
            }
        }
    }

    let mut vals = vec![0.0f64; n];
    for i in 0..n {
        vals[i] = a[i * n + i];
    }
    (vals, v)
}

/// Lanczos approximation to `ln(Gamma(z))` (accurate to ~1e-15 for z > 0).
fn lgamma(z: f64) -> f64 {
    const COEFFS: [f64; 9] = [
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
    let z = z - 1.0;
    let mut x = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        x += c / (z + i as f64);
    }
    let t = z + 7.5;
    0.5 * exact_log(2.0 * std::f64::consts::PI) + (z + 0.5) * exact_log(t) - t + exact_log(x)
}

/// Regularized lower incomplete gamma function P(a, x) = (1/Gamma(a)) \int_0^x t^{a-1} e^{-t} dt
fn regularized_gamma_p(a: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    let lga = lgamma(a);
    if x < a + 1.0 {
        // Series expansion
        let mut ap = a;
        let mut term = 1.0 / a;
        let mut sum = term;
        for _ in 0..400 {
            ap += 1.0;
            term *= x / ap;
            sum += term;
            if term.abs() < sum.abs() * 1e-15 {
                break;
            }
        }
        (sum * exact_exp(-x + a * exact_log(x) - lga)).clamp(0.0, 1.0)
    } else {
        // Continued fraction for Q(a, x) = 1 - P(a, x) (Lentz's method)
        let mut b = x + 1.0 - a;
        let mut c = 1.0e30;
        let mut d = 1.0 / b;
        let mut h = d;
        for i in 1..400 {
            let an = -(i as f64) * ((i as f64) - a);
            b += 2.0;
            d = an * d + b;
            if d.abs() < 1e-30 {
                d = 1e-30;
            }
            c = b + an / c;
            if c.abs() < 1e-30 {
                c = 1e-30;
            }
            d = 1.0 / d;
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() < 1e-15 {
                break;
            }
        }
        let q = exact_exp(-x + a * exact_log(x) - lga) * h;
        (1.0 - q).clamp(0.0, 1.0)
    }
}

/// Invert `P(a, x) = p` for `x > 0` using Wilson-Hilferty init + safeguarded Newton-bisection.
fn inv_regularized_gamma_p(a: f64, p: f64) -> f64 {
    if p <= 0.0 {
        return 0.0;
    }
    if p >= 1.0 {
        return f64::INFINITY;
    }
    // Bracket [lo, hi]
    let mut lo = 0.0f64;
    let mut hi = (a + 1.0).max(2.0);
    while regularized_gamma_p(a, hi) < p {
        hi *= 2.0;
        if hi > 1e12 {
            break;
        }
    }
    // Initial guess via midpoint or Wilson-Hilferty
    let mut x = if a > 0.5 {
        // Rough normal quantile approximation via bisection start
        0.5 * (lo + hi)
    } else {
        (p * a * exact_exp(lgamma(a))).powf(1.0 / a).clamp(lo, hi)
    };
    let lga = lgamma(a);
    for _ in 0..80 {
        let fx = regularized_gamma_p(a, x) - p;
        if fx.abs() < 1e-14 {
            break;
        }
        if fx < 0.0 {
            lo = x;
        } else {
            hi = x;
        }
        // Derivative dP/dx = x^{a-1} e^{-x} / Gamma(a)
        let log_df = (a - 1.0) * exact_log(x.max(1e-300)) - x - lga;
        let mut x_next = if log_df > -650.0 {
            let df = exact_exp(log_df);
            x - fx / df
        } else {
            0.5 * (lo + hi)
        };
        if !(x_next > lo && x_next < hi) {
            x_next = 0.5 * (lo + hi);
        }
        if (x_next - x).abs() <= 1e-13 * x.max(1e-15) {
            x = x_next;
            break;
        }
        x = x_next;
    }
    x
}

/// Yang (1994) discrete Gamma category MEAN rates for `k` equal-probability bins.
pub fn discrete_gamma_mean_rates(alpha: f64, k: usize) -> Vec<f64> {
    if k <= 1 {
        return vec![1.0];
    }
    let a = alpha.clamp(0.005, 1000.0);
    if a >= 999.0 {
        return vec![1.0; k];
    }
    // Quantiles x_i = alpha * q_i satisfy P(a, x_i) = i / k
    // Mean rate in bin i = k * (P(a + 1, x_{i+1}) - P(a + 1, x_i))
    let mut cdf_plus1 = vec![0.0f64; k + 1];
    cdf_plus1[0] = 0.0;
    cdf_plus1[k] = 1.0;
    for i in 1..k {
        let p = (i as f64) / (k as f64);
        let x = inv_regularized_gamma_p(a, p);
        cdf_plus1[i] = regularized_gamma_p(a + 1.0, x);
    }
    let mut rates = vec![0.0f64; k];
    let mut sum = 0.0;
    for i in 0..k {
        let r = ((k as f64) * (cdf_plus1[i + 1] - cdf_plus1[i])).max(1e-8);
        rates[i] = r;
        sum += r;
    }
    let scale = (k as f64) / sum;
    for r in &mut rates {
        *r *= scale;
    }
    rates
}
