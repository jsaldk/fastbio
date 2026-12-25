//! E-values and bit scores: MMseqs2 `EvalueComputation` with the ALP
//! (`Sls::AlignmentEvaluer`) finite-size-corrected area, using upstream's precomputed Gumbel
//! parameters. Only the parameter sets upstream ships precomputed are supported (BLOSUM62 with
//! gap open 11 / extend 1); anything else panics, because upstream would run the ALP simulation.
//!
//! The upstream x86-64 AVX2 build is compiled with `-mfma`, so GCC contracts `a*b+c` into a
//! fused multiply-add. The `mul_add` calls below reproduce that contraction.

#[derive(Clone, Debug)]
pub struct Evaluer {
    lambda: f64,
    k: f64,
    log_k: f64,
    a_i: f64,
    b_i: f64,
    alpha_i: f64,
    beta_i: f64,
    a_j: f64,
    b_j: f64,
    alpha_j: f64,
    beta_j: f64,
    sigma: f64,
    tau: f64,
    vi_thr: f64,
    vj_thr: f64,
    c_thr: f64,
    db_res: f64,
}

const PI: f64 = std::f64::consts::PI;

extern "C" {
    fn erfc(x: f64) -> f64;
}

/// ALP `nat_cut_off_in_max`.
const NAT_CUT_OFF_IN_MAX: f64 = 2.0;

impl Evaluer {
    /// `EvalueComputation(dbResCount, subMat, gapOpen, gapExtend)` for the gapped case.
    pub fn new(matrix_name: &str, gap_open: i32, gap_extend: i32, db_res: u64) -> Evaluer {
        if matrix_name != "blosum62.out" || gap_open != 11 || gap_extend != 1 {
            panic!(
                "E-value parameters are only precomputed for blosum62.out with --gap-open 11 --gap-extend 1 \
                 (got {matrix_name} {gap_open}/{gap_extend}); ALP simulation is not ported"
            );
        }
        // {lambda, K, a1, b1, a2, b2, alpha1, beta1, alpha2, beta2, sigma, tau}
        #[allow(clippy::excessive_precision)]
        let p = [
            0.27359865037097330642,
            0.044620920658722244834,
            1.5938724404943873658,
            -19.959867650284412122,
            1.5938724404943873658,
            -19.959867650284412122,
            30.455610143099914211,
            -622.28684628915891608,
            30.455610143099914211,
            -622.28684628915891608,
            29.602444874818868215,
            -601.81087985041381216,
        ];
        let (lambda, k) = (p[0], p[1]);
        let (a_j, b_j, a_i, b_i) = (p[2], p[3], p[4], p[5]);
        let (alpha_j, beta_j, alpha_i, beta_i) = (p[6], p[7], p[8], p[9]);
        let (sigma, tau) = (p[10], p[11]);
        Evaluer {
            lambda,
            k,
            log_k: k.ln(),
            a_i,
            b_i,
            alpha_i,
            beta_i,
            a_j,
            b_j,
            alpha_j,
            beta_j,
            sigma,
            tau,
            vi_thr: (NAT_CUT_OFF_IN_MAX * alpha_i / lambda).max(0.0),
            vj_thr: (NAT_CUT_OFF_IN_MAX * alpha_j / lambda).max(0.0),
            c_thr: (NAT_CUT_OFF_IN_MAX * sigma / lambda).max(0.0),
            db_res: db_res as f64,
        }
    }

    pub fn lambda(&self) -> f64 {
        self.lambda
    }

    #[inline]
    pub fn bit_score(&self, score: f64) -> f64 {
        self.lambda.mul_add(score, -self.log_k) / 2f64.ln()
    }

    #[inline]
    pub fn raw_from_bits(&self, bits: f64) -> f64 {
        bits.mul_add(2f64.ln(), self.log_k) / self.lambda
    }

    /// ALP `pvalues::get_appr_tail_prob_with_cov_without_errors` (area only), m = db residues, n = query length.
    fn area(&self, y: f64, n: f64) -> f64 {
        let m = self.db_res;
        let const_val = 1.0 / (2.0 * PI).sqrt();
        let m_li_y = m - self.a_i.mul_add(y, self.b_i);
        let vi_y = self.vi_thr.max(self.alpha_i.mul_add(y, self.beta_i));
        let sqrt_vi_y = vi_y.sqrt();
        let m_f = if sqrt_vi_y == 0.0 { 1e100 } else { m_li_y / sqrt_vi_y };
        let p_m_f = 0.5 * unsafe { erfc(-(0.5f64).sqrt() * m_f) };
        let e_m_f = -const_val * (-0.5 * m_f * m_f).exp();
        let p1 = m_li_y.mul_add(p_m_f, -(sqrt_vi_y * e_m_f));

        let n_lj_y = n - self.a_j.mul_add(y, self.b_j);
        let vj_y = self.vj_thr.max(self.alpha_j.mul_add(y, self.beta_j));
        let sqrt_vj_y = vj_y.sqrt();
        let n_f = if sqrt_vj_y == 0.0 { 1e100 } else { n_lj_y / sqrt_vj_y };
        let p_n_f = 0.5 * unsafe { erfc(-(0.5f64).sqrt() * n_f) };
        let e_n_f = -const_val * (-0.5 * n_f * n_f).exp();
        let p2 = n_lj_y.mul_add(p_n_f, -(sqrt_vj_y * e_n_f));

        let c_y = self.c_thr.max(self.sigma.mul_add(y, self.tau));
        let p_m_f_p_n_f = p_m_f * p_n_f;
        p1.mul_add(p2, c_y * p_m_f_p_n_f)
    }

    /// `EvalueComputation::computeEvalue(score, queryLength)`.
    #[inline]
    pub fn evalue(&self, score: f64, qlen: f64) -> f64 {
        let epa = self.k * (-self.lambda * score).exp();
        epa * self.area(score, qlen)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bits_roundtrip() {
        let e = Evaluer::new("blosum62.out", 11, 1, 1_000_000);
        let b = e.bit_score(100.0);
        assert!((e.raw_from_bits(b) - 100.0).abs() < 1e-9);
        assert!(e.evalue(100.0, 300.0) < e.evalue(50.0, 300.0));
    }
}
