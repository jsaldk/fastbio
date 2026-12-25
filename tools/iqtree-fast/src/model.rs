use crate::aa_models;
use crate::alignment::{Alignment, SeqType};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BaseModel {
    // DNA
    Jc,
    K2p,
    F81,
    Hky,
    Tn,
    Gtr,
    // Protein
    Lg,
    Wag,
    Jtt,
    Dayhoff,
    Blosum62,
    Poisson,
}

impl BaseModel {
    pub fn name(self) -> &'static str {
        match self {
            BaseModel::Jc => "JC",
            BaseModel::K2p => "K2P",
            BaseModel::F81 => "F81",
            BaseModel::Hky => "HKY",
            BaseModel::Tn => "TN",
            BaseModel::Gtr => "GTR",
            BaseModel::Lg => "LG",
            BaseModel::Wag => "WAG",
            BaseModel::Jtt => "JTT",
            BaseModel::Dayhoff => "Dayhoff",
            BaseModel::Blosum62 => "Blosum62",
            BaseModel::Poisson => "Poisson",
        }
    }

    pub fn seq_type(self) -> SeqType {
        match self {
            BaseModel::Jc
            | BaseModel::K2p
            | BaseModel::F81
            | BaseModel::Hky
            | BaseModel::Tn
            | BaseModel::Gtr => SeqType::Dna,
            _ => SeqType::Aa,
        }
    }

    pub fn default_freq_mode(self) -> FreqMode {
        match self {
            BaseModel::Jc | BaseModel::K2p | BaseModel::Poisson => FreqMode::Equal,
            BaseModel::F81 | BaseModel::Hky | BaseModel::Tn | BaseModel::Gtr => FreqMode::Empirical,
            BaseModel::Lg
            | BaseModel::Wag
            | BaseModel::Jtt
            | BaseModel::Dayhoff
            | BaseModel::Blosum62 => FreqMode::ModelBuiltIn,
        }
    }

    pub fn free_rate_params(self) -> usize {
        match self {
            BaseModel::Jc | BaseModel::F81 => 0,
            BaseModel::K2p | BaseModel::Hky => 1,
            BaseModel::Tn => 2,
            BaseModel::Gtr => 5,
            _ => 0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FreqMode {
    Equal,        // +FQ
    Empirical,    // +F
    Optimized,    // +FO
    ModelBuiltIn, // +FU (AA empirical models)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelRequest {
    Single(ModelSpec),
    ModelFinder { infer_tree: bool },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelSpec {
    pub base: BaseModel,
    pub freq_mode: FreqMode,
    pub has_invar: bool,
    pub gamma_cats: usize, // 1 = no Gamma, >= 2 = +Gk (default +G = 4)
}

impl ModelSpec {
    pub fn display_name(&self) -> String {
        let mut s = self.base.name().to_string();
        match self.freq_mode {
            FreqMode::Empirical => {
                s.push_str("+F");
            }
            FreqMode::Optimized => {
                s.push_str("+FO");
            }
            FreqMode::Equal => {
                if !matches!(self.base, BaseModel::Jc | BaseModel::K2p | BaseModel::Poisson) {
                    s.push_str("+FQ");
                }
            }
            FreqMode::ModelBuiltIn => {}
        }
        if self.has_invar {
            s.push_str("+I");
        }
        if self.gamma_cats > 1 {
            s.push_str(&format!("+G{}", self.gamma_cats));
        }
        s
    }

    pub fn num_free_params(&self) -> usize {
        let m = self.base.seq_type().num_states();
        let mut p = self.base.free_rate_params();
        if matches!(self.freq_mode, FreqMode::Empirical | FreqMode::Optimized) {
            p += m - 1;
        }
        if self.has_invar {
            p += 1;
        }
        if self.gamma_cats > 1 {
            p += 1;
        }
        p
    }
}

pub fn parse_model_request(spec: &str, seq_type: SeqType) -> Result<ModelRequest, String> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Err("Empty model string".to_string());
    }
    let up = trimmed.to_ascii_uppercase();
    match up.as_str() {
        "MFP" | "TEST" => return Ok(ModelRequest::ModelFinder { infer_tree: true }),
        "MF" | "TESTONLY" => return Ok(ModelRequest::ModelFinder { infer_tree: false }),
        _ => {}
    }
    if up.contains('{') || up.contains('}') || up.starts_with("MIX") || up.starts_with("FMIX") {
        return Err(format!(
            "Unsupported mixture or parameterized model '{}' in iqtree-fast v0.2.0",
            spec
        ));
    }

    let parts: Vec<&str> = trimmed.split('+').collect();
    let base_up = parts[0].trim().to_ascii_uppercase();
    let base = match base_up.as_str() {
        "JC" | "JC69" => BaseModel::Jc,
        "K2P" | "K80" => BaseModel::K2p,
        "F81" => BaseModel::F81,
        "HKY" | "HKY85" => BaseModel::Hky,
        "TN" | "TN93" | "TRN" => BaseModel::Tn,
        "GTR" => BaseModel::Gtr,
        "LG" => BaseModel::Lg,
        "WAG" => BaseModel::Wag,
        "JTT" => BaseModel::Jtt,
        "DAYHOFF" => BaseModel::Dayhoff,
        "BLOSUM62" => BaseModel::Blosum62,
        "POISSON" => BaseModel::Poisson,
        other => {
            return Err(format!(
                "Unsupported substitution model '{}' (supported DNA: JC, K2P/K80, F81, HKY, TN/TN93, GTR; AA: LG, WAG, JTT, Dayhoff, Blosum62, Poisson; ModelFinder: MFP)",
                other
            ));
        }
    };

    if base.seq_type() != seq_type {
        return Err(format!(
            "Model '{}' expects {:?} data, but alignment is {:?}",
            base.name(),
            base.seq_type(),
            seq_type
        ));
    }

    let mut freq_mode = base.default_freq_mode();
    let mut has_invar = false;
    let mut gamma_cats = 1usize;

    for raw_mod in &parts[1..] {
        let m = raw_mod.trim().to_ascii_uppercase();
        if m == "I" {
            has_invar = true;
        } else if m == "G" {
            gamma_cats = 4;
        } else if let Some(rest) = m.strip_prefix('G') {
            let k: usize = rest
                .parse()
                .map_err(|_| format!("Invalid Gamma category count '+{}'", raw_mod))?;
            if !(2..=16).contains(&k) {
                return Err(format!(
                    "Gamma category count must be in 2..=16 (got {})",
                    k
                ));
            }
            gamma_cats = k;
        } else if m == "F" {
            freq_mode = FreqMode::Empirical;
        } else if m == "FO" {
            freq_mode = FreqMode::Optimized;
        } else if m == "FQ" {
            freq_mode = FreqMode::Equal;
        } else if m == "FU" {
            if seq_type != SeqType::Aa {
                return Err("+FU is only valid for empirical protein models".to_string());
            }
            freq_mode = FreqMode::ModelBuiltIn;
        } else if m.starts_with('R') {
            return Err(format!(
                "Unsupported FreeRate modifier '+{}' in iqtree-fast v0.2.0 (use +G4 or +I+G4)",
                raw_mod
            ));
        } else {
            return Err(format!(
                "Unsupported model modifier '+{}' in '{}'",
                raw_mod, spec
            ));
        }
    }

    Ok(ModelRequest::Single(ModelSpec {
        base,
        freq_mode,
        has_invar,
        gamma_cats,
    }))
}

#[derive(Debug, Clone)]
pub struct SubstModel {
    pub spec: ModelSpec,
    pub m: usize,
    pub k: usize,
    /// DNA rate params:
    ///   K2P/HKY: rates[0] = kappa (ts/tv)
    ///   TN:      rates[0] = kappa_R (A<->G), rates[1] = kappa_Y (C<->T)
    ///   GTR:     rates[0..5] = [rAC, rAG, rAT, rCG, rCT] with rGT = 1.0
    pub rates: [f64; 6],
    pub pi: Vec<f64>,
    pub alpha: f64,
    pub p_inv: f64,
    // Derived rate heterogeneity & eigensystem
    pub cat_rates: Vec<f64>,
    pub cat_weights: Vec<f64>,
    pub q_mat: Vec<f64>,
    pub u: Vec<f64>,
    pub uinv: Vec<f64>,
    pub pi_u: Vec<f64>,
    pub uinv_t: Vec<f64>,
    pub eval: Vec<f64>,
}

impl SubstModel {
    pub fn new(spec: ModelSpec, aln: &Alignment) -> Self {
        let m = spec.base.seq_type().num_states();
        let k = spec.gamma_cats;
        let pi = match spec.freq_mode {
            FreqMode::Equal => vec![1.0 / (m as f64); m],
            FreqMode::Empirical | FreqMode::Optimized => aln.empirical_freqs.clone(),
            FreqMode::ModelBuiltIn => {
                let raw = match spec.base {
                    BaseModel::Lg => &aa_models::LG.freqs[..],
                    BaseModel::Wag => &aa_models::WAG.freqs[..],
                    BaseModel::Jtt => &aa_models::JTT.freqs[..],
                    BaseModel::Dayhoff => &aa_models::DAYHOFF.freqs[..],
                    BaseModel::Blosum62 => &aa_models::BLOSUM62.freqs[..],
                    _ => &aa_models::POISSON.freqs[..],
                };
                let s: f64 = raw.iter().sum();
                raw.iter().map(|&x| x / s).collect()
            }
        };

        let rates = match spec.base {
            BaseModel::K2p | BaseModel::Hky => [2.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            BaseModel::Tn => [2.0, 2.0, 1.0, 1.0, 1.0, 1.0],
            BaseModel::Gtr => [1.0, 2.0, 1.0, 1.0, 2.0, 1.0],
            _ => [1.0; 6],
        };

        let p_inv = if spec.has_invar {
            let f_invar = (aln.n_invar_sites as f64) / (aln.n_sites.max(1) as f64);
            (0.5 * f_invar).clamp(0.01, 0.90)
        } else {
            0.0
        };
        let alpha = 1.0;

        let mut model = Self {
            spec,
            m,
            k,
            rates,
            pi,
            alpha,
            p_inv,
            cat_rates: vec![1.0; k],
            cat_weights: vec![1.0 / (k as f64); k],
            q_mat: vec![0.0; m * m],
            u: vec![0.0; m * m],
            uinv: vec![0.0; m * m],
            pi_u: vec![0.0; m * m],
            uinv_t: vec![0.0; m * m],
            eval: vec![0.0; m],
        };
        model.rebuild();
        model
    }

    pub fn rebuild(&mut self) {
        self.rebuild_rates();
        self.rebuild_q_and_eigen();
    }

    pub fn rebuild_rates(&mut self) {
        let p_inv = if self.spec.has_invar {
            self.p_inv.clamp(0.0, 0.9999)
        } else {
            0.0
        };
        self.p_inv = p_inv;
        let var_prop = (1.0 - p_inv).max(1e-8);
        if self.k == 1 {
            self.cat_rates[0] = 1.0 / var_prop;
            self.cat_weights[0] = var_prop;
        } else {
            let raw = discrete_gamma_mean(self.alpha.clamp(0.02, 1000.0), self.k);
            let w = var_prop / (self.k as f64);
            for c in 0..self.k {
                self.cat_rates[c] = raw[c] / var_prop;
                self.cat_weights[c] = w;
            }
        }
    }

    pub fn rebuild_q_and_eigen(&mut self) {
        let m = self.m;
        // Ensure frequencies sum to 1 and stay positive
        let mut pi_sum = 0.0;
        for f in &mut self.pi {
            if *f < 1e-6 {
                *f = 1e-6;
            }
            pi_sum += *f;
        }
        for f in &mut self.pi {
            *f /= pi_sum;
        }

        // Build symmetric exchangeability matrix R_ij (i != j)
        let mut r_mat = vec![0.0f64; m * m];
        match self.spec.base {
            BaseModel::Jc | BaseModel::F81 | BaseModel::Poisson => {
                for i in 0..m {
                    for j in 0..m {
                        if i != j {
                            r_mat[i * m + j] = 1.0;
                        }
                    }
                }
            }
            BaseModel::K2p | BaseModel::Hky => {
                let kappa = self.rates[0].clamp(1e-4, 1e4);
                // Order A(0), C(1), G(2), T(3): transitions are A<->G (0,2) and C<->T (1,3)
                for i in 0..4 {
                    for j in 0..4 {
                        if i != j {
                            let is_ts = (i == 0 && j == 2)
                                || (i == 2 && j == 0)
                                || (i == 1 && j == 3)
                                || (i == 3 && j == 1);
                            r_mat[i * 4 + j] = if is_ts { kappa } else { 1.0 };
                        }
                    }
                }
            }
            BaseModel::Tn => {
                let kr = self.rates[0].clamp(1e-4, 1e4);
                let ky = self.rates[1].clamp(1e-4, 1e4);
                for i in 0..4 {
                    for j in 0..4 {
                        if i != j {
                            r_mat[i * 4 + j] = if (i == 0 && j == 2) || (i == 2 && j == 0) {
                                kr
                            } else if (i == 1 && j == 3) || (i == 3 && j == 1) {
                                ky
                            } else {
                                1.0
                            };
                        }
                    }
                }
            }
            BaseModel::Gtr => {
                let r_ac = self.rates[0].clamp(1e-4, 1e4);
                let r_ag = self.rates[1].clamp(1e-4, 1e4);
                let r_at = self.rates[2].clamp(1e-4, 1e4);
                let r_cg = self.rates[3].clamp(1e-4, 1e4);
                let r_ct = self.rates[4].clamp(1e-4, 1e4);
                let r_gt = 1.0;
                let pairs = [
                    (0, 1, r_ac),
                    (0, 2, r_ag),
                    (0, 3, r_at),
                    (1, 2, r_cg),
                    (1, 3, r_ct),
                    (2, 3, r_gt),
                ];
                for &(i, j, v) in &pairs {
                    r_mat[i * 4 + j] = v;
                    r_mat[j * 4 + i] = v;
                }
            }
            BaseModel::Lg
            | BaseModel::Wag
            | BaseModel::Jtt
            | BaseModel::Dayhoff
            | BaseModel::Blosum62 => {
                let lower = match self.spec.base {
                    BaseModel::Lg => aa_models::LG.exchange_lower,
                    BaseModel::Wag => aa_models::WAG.exchange_lower,
                    BaseModel::Jtt => aa_models::JTT.exchange_lower,
                    BaseModel::Dayhoff => aa_models::DAYHOFF.exchange_lower,
                    BaseModel::Blosum62 => aa_models::BLOSUM62.exchange_lower,
                    _ => unreachable!(),
                };
                let mut idx = 0usize;
                for i in 1..20 {
                    for j in 0..i {
                        let v = lower[idx];
                        r_mat[i * 20 + j] = v;
                        r_mat[j * 20 + i] = v;
                        idx += 1;
                    }
                }
            }
        }

        // Build Q_ij = R_ij * pi_j, Q_ii = -sum_{j!=i} Q_ij, normalize -sum_i pi_i Q_ii = 1
        let mut q = vec![0.0f64; m * m];
        let mut mu = 0.0;
        for i in 0..m {
            let mut row_sum = 0.0;
            for j in 0..m {
                if i != j {
                    let v = r_mat[i * m + j] * self.pi[j];
                    q[i * m + j] = v;
                    row_sum += v;
                }
            }
            q[i * m + i] = -row_sum;
            mu += self.pi[i] * row_sum;
        }
        let inv_mu = if mu > 0.0 { 1.0 / mu } else { 1.0 };
        for v in &mut q {
            *v *= inv_mu;
        }
        self.q_mat = q.clone();

        // Symmetrize: S_ij = sqrt(pi_i) * Q_ij / sqrt(pi_j)
        let sq_pi: Vec<f64> = self.pi.iter().map(|&p| p.sqrt()).collect();
        let inv_sq_pi: Vec<f64> = sq_pi.iter().map(|&s| 1.0 / s).collect();
        let mut sym = vec![0.0f64; m * m];
        for i in 0..m {
            sym[i * m + i] = q[i * m + i];
            for j in (i + 1)..m {
                let v = 0.5
                    * (sq_pi[i] * q[i * m + j] * inv_sq_pi[j]
                        + sq_pi[j] * q[j * m + i] * inv_sq_pi[i]);
                sym[i * m + j] = v;
                sym[j * m + i] = v;
            }
        }

        // Exact symmetric Jacobi eigendecomposition: sym = V diag(eval) V^T
        let (eval, v) = jacobi_eigen_symmetric(m, &sym);
        self.eval = eval;
        // Clamp largest eigenvalue (stationary 0) cleanly to <= 0
        for e in &mut self.eval {
            if *e > -1e-12 && *e < 1e-10 {
                *e = 0.0;
            } else if *e > 0.0 {
                *e = 0.0;
            }
        }

        // U = D^{-1/2} V, U^{-1} = V^T D^{1/2}
        for i in 0..m {
            for l in 0..m {
                let u_il = inv_sq_pi[i] * v[i * m + l];
                let uinv_li = v[i * m + l] * sq_pi[i];
                self.u[i * m + l] = u_il;
                self.uinv[l * m + i] = uinv_li;
                self.pi_u[i * m + l] = self.pi[i] * u_il;
                self.uinv_t[i * m + l] = uinv_li;
            }
        }
    }

    /// Build transposed transition matrix `pt[c * m * m + j * m + i] = P_c(i -> j)`.
    pub fn build_pt(&self, t: f64, out_pt: &mut [f64]) {
        let m = self.m;
        let mm = m * m;
        let mut ex = [0.0f64; 20];
        for c in 0..self.k {
            let rt = self.cat_rates[c] * t;
            for l in 0..m {
                ex[l] = (self.eval[l] * rt).exp();
            }
            let base = c * mm;
            for j in 0..m {
                for i in 0..m {
                    let mut s = 0.0;
                    for l in 0..m {
                        s = (self.u[i * m + l] * ex[l]).mul_add(self.uinv[l * m + j], s);
                    }
                    out_pt[base + j * m + i] = if s < 0.0 { 0.0 } else { s };
                }
            }
        }
    }

    /// Build transposed `P(t)`, `P'(t)`, `P''(t)` for all categories.
    pub fn build_pt012(
        &self,
        t: f64,
        compute_derivs: bool,
        pt0: &mut [f64],
        pt1: &mut [f64],
        pt2: &mut [f64],
    ) {
        let m = self.m;
        let mm = m * m;
        let mut ex = [0.0f64; 20];
        let mut lam = [0.0f64; 20];
        for c in 0..self.k {
            let r = self.cat_rates[c];
            for l in 0..m {
                lam[l] = self.eval[l] * r;
                ex[l] = (lam[l] * t).exp();
            }
            let base = c * mm;
            for j in 0..m {
                for i in 0..m {
                    let mut s0 = 0.0;
                    let mut s1 = 0.0;
                    let mut s2 = 0.0;
                    for l in 0..m {
                        let w = self.u[i * m + l] * self.uinv[l * m + j] * ex[l];
                        s0 += w;
                        if compute_derivs {
                            let w1 = w * lam[l];
                            s1 += w1;
                            s2 += w1 * lam[l];
                        }
                    }
                    pt0[base + j * m + i] = if s0 < 0.0 { 0.0 } else { s0 };
                    if compute_derivs {
                        pt1[base + j * m + i] = s1;
                        pt2[base + j * m + i] = s2;
                    }
                }
            }
        }
    }
}

/// Classical cyclic Jacobi eigendecomposition of a real symmetric `n x n` matrix.
/// Returns `(eigenvalues, eigenvectors_row_major)` with `A = V diag(eval) V^T`.
pub fn jacobi_eigen_symmetric(n: usize, a_in: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let mut a = a_in.to_vec();
    let mut v = vec![0.0f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }

    for _sweep in 0..64 {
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

                for r in 0..n {
                    if r != p && r != q {
                        let arp = a[r * n + p];
                        let arq = a[r * n + q];
                        let np = c * arp - s * arq;
                        let nq = s * arp + c * arq;
                        a[r * n + p] = np;
                        a[p * n + r] = np;
                        a[r * n + q] = nq;
                        a[q * n + r] = nq;
                    }
                    let vrp = v[r * n + p];
                    let vrq = v[r * n + q];
                    v[r * n + p] = c * vrp - s * vrq;
                    v[r * n + q] = s * vrp + c * vrq;
                }
            }
        }
    }

    let eval = (0..n).map(|i| a[i * n + i]).collect();
    (eval, v)
}

/// High-precision Lanczos log-gamma `ln Gamma(z)` for `z > 0`.
pub fn lgamma(z: f64) -> f64 {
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
    for (i, &c) in COEFFS[1..].iter().enumerate() {
        x += c / (z + (i as f64) + 1.0);
    }
    let t = z + 7.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (z + 0.5) * t.ln() - t + x.ln()
}

/// Regularized lower incomplete gamma function `P(a, x) = gamma(a, x) / Gamma(a)`.
pub fn reg_gamma_p(a: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    let gln = lgamma(a);
    if x < a + 1.0 {
        // Series representation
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
        (sum * (-x + a * x.ln() - gln).exp()).clamp(0.0, 1.0)
    } else {
        // Modified Lentz continued fraction for Q(a, x) = 1 - P(a, x)
        let mut b = x + 1.0 - a;
        let mut c = 1.0 / 1e-30;
        let mut d = 1.0 / b;
        let mut h = d;
        for i in 1..=400 {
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
        let q = ((-x + a * x.ln() - gln).exp() * h).clamp(0.0, 1.0);
        (1.0 - q).clamp(0.0, 1.0)
    }
}

/// Inverse of regularized lower incomplete gamma: finds `x > 0` such that `P(a, x) = p`.
pub fn inv_reg_gamma_p(a: f64, p: f64) -> f64 {
    if p <= 0.0 {
        return 0.0;
    }
    if p >= 1.0 {
        return f64::INFINITY;
    }
    // Bracket the root safely
    let mut lo = 0.0f64;
    let mut hi = a.max(1.0);
    while reg_gamma_p(a, hi) < p {
        lo = hi;
        hi *= 2.0;
        if hi > 1e12 {
            break;
        }
    }
    // Initial guess via Wilson-Hilferty approximation if inside bracket
    let gln = lgamma(a);
    let mut x = if a > 0.5 {
        let z = approx_inv_normal(p);
        let t = 1.0 - 1.0 / (9.0 * a) + z / (9.0 * a).sqrt();
        let g = if t > 0.0 { a * t * t * t } else { 0.5 * (lo + hi) };
        if g > lo && g < hi { g } else { 0.5 * (lo + hi) }
    } else {
        (p * a * gln.exp()).powf(1.0 / a).clamp(lo + 1e-15, hi)
    };

    // Safeguarded Newton-Raphson + bisection
    for _ in 0..80 {
        let fx = reg_gamma_p(a, x) - p;
        if fx.abs() < 1e-14 {
            break;
        }
        if fx < 0.0 {
            lo = x;
        } else {
            hi = x;
        }
        let pdf = ((a - 1.0) * x.ln() - x - gln).exp();
        let next = if pdf > 1e-300 {
            x - fx / pdf
        } else {
            0.5 * (lo + hi)
        };
        if next > lo && next < hi {
            x = next;
        } else {
            x = 0.5 * (lo + hi);
        }
        if (hi - lo) <= 1e-14 * x.max(1.0) {
            break;
        }
    }
    x
}

fn approx_inv_normal(p: f64) -> f64 {
    // Acklam rational approximation for standard normal quantile
    const A: [f64; 6] = [
        -3.969683028665376e+01,
        2.209460984245205e+02,
        -2.759285104469687e+02,
        1.383577518672690e+02,
        -3.066479806614716e+01,
        2.506628277459239e+00,
    ];
    const B: [f64; 5] = [
        -5.447609879822406e+01,
        1.615858368580409e+02,
        -1.556989798598866e+02,
        6.680131188771972e+01,
        -1.328068155288572e+01,
    ];
    const C: [f64; 6] = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e+00,
        -2.549732539343734e+00,
        4.374664141464968e+00,
        2.938163982698783e+00,
    ];
    const D: [f64; 4] = [
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e+00,
        3.754408661907416e+00,
    ];
    let p_low = 0.02425;
    let p_high = 1.0 - p_low;
    if p < p_low {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= p_high {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    }
}

/// Yang (1994) exact mean discrete Gamma category rates (`mean = 1.0`).
pub fn discrete_gamma_mean(alpha: f64, k: usize) -> Vec<f64> {
    if k <= 1 {
        return vec![1.0];
    }
    let mut cdf_plus1 = vec![0.0f64; k + 1];
    cdf_plus1[0] = 0.0;
    cdf_plus1[k] = 1.0;
    for i in 1..k {
        let p = (i as f64) / (k as f64);
        let x = inv_reg_gamma_p(alpha, p); // x = alpha * cutpoint_i
        cdf_plus1[i] = reg_gamma_p(alpha + 1.0, x);
    }
    let mut rates = vec![0.0f64; k];
    let mut mean = 0.0;
    for i in 0..k {
        rates[i] = ((cdf_plus1[i + 1] - cdf_plus1[i]) * (k as f64)).max(1e-12);
        mean += rates[i];
    }
    mean /= k as f64;
    for r in &mut rates {
        *r /= mean;
    }
    rates
}
