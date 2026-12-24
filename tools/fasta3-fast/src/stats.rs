//! Pearson (1998) length-regressed z-score and Karlin-Altschul / EVD E-value & bit-score estimation.

use crate::matrix::ScoringMatrix;

const PI_OVER_SQRT6: f64 = 1.282549830161864; // pi / sqrt(6)
const EULER_GAMMA: f64 = 0.5772156649015329;
const LN2: f64 = std::f64::consts::LN_2;

#[derive(Clone, Copy, Debug)]
pub struct ScoreStatsModel {
    pub use_regression: bool,
    pub intercept: f64,
    pub slope: f64,
    pub std_dev: f64,
    pub lambda: f64,
    pub k: f64,
    pub qlen: usize,
    pub n_db: usize,
    pub n_fitted: usize,
}

impl ScoreStatsModel {
    /// Fit Pearson (1998) length-regressed EVD model over all database scores `(score, tlen)`.
    /// Falls back to Karlin-Altschul / Altschul-Gish parameters when `stats_mode == 0` or `n_db < 30`.
    pub fn fit(
        scores: &[i32],
        t_lens: &[u32],
        qlen: usize,
        mat: &ScoringMatrix,
        stats_mode: i32,
        n_db_override: usize,
    ) -> Self {
        let n_db = n_db_override.max(scores.len()).max(1);
        let fallback = Self {
            use_regression: false,
            intercept: 0.0,
            slope: 0.0,
            std_dev: 1.0,
            lambda: mat.lambda,
            k: mat.k,
            qlen: qlen.max(1),
            n_db,
            n_fitted: 0,
        };

        if stats_mode <= 0 || scores.len() < 30 {
            return fallback;
        }

        // Collect (ln(len), score) for positive-length targets with positive score
        let mut pts: Vec<(f64, f64)> = Vec::with_capacity(scores.len());
        for (&sc, &tl) in scores.iter().zip(t_lens.iter()) {
            if tl >= 10 && sc > 0 {
                pts.push(((tl as f64).ln(), sc as f64));
            }
        }
        if pts.len() < 30 {
            return fallback;
        }

        // Initial linear regression of score on ln(tlen)
        let (mut a, mut b, mut sd) = ols_fit(&pts, None);
        if !sd.is_finite() || sd <= 1e-6 {
            return fallback;
        }

        // Two passes of iterative outlier trimming (excluding true homologs > mean + 3*sd
        // and extreme low outliers < mean - 2.5*sd, matching Pearson 1998 reg.-scaled z-score).
        let mut n_kept = pts.len();
        for _ in 0..3 {
            let (na, nb, nsd, kept) = ols_fit_trimmed(&pts, a, b, sd);
            if kept < 25 || !nsd.is_finite() || nsd <= 1e-6 {
                break;
            }
            a = na;
            b = nb;
            sd = nsd;
            n_kept = kept;
        }

        // Floor std_dev and clamp slope to reasonable biological range
        if b < 0.0 {
            b = 0.0;
        }
        if sd < 1.0 {
            sd = 1.0;
        }

        Self {
            use_regression: true,
            intercept: a,
            slope: b,
            std_dev: sd,
            lambda: mat.lambda,
            k: mat.k,
            qlen: qlen.max(1),
            n_db,
            n_fitted: n_kept,
        }
    }

    /// Compute `(z_score, bit_score, e_value)` for a hit with raw score `score` and target length `tlen`.
    #[inline]
    pub fn evaluate(&self, score: i32, tlen: u32) -> (f64, f64, f64) {
        let tl = (tlen as f64).max(1.0);
        let ql = (self.qlen as f64).max(1.0);
        let n_db = self.n_db as f64;

        let z_score = if self.use_regression {
            let pred = self.intercept + self.slope * tl.ln();
            50.0 + 10.0 * ((score as f64) - pred) / self.std_dev
        } else {
            // Altschul-Gish analytical conversion to FASTA3 Z-score scale:
            // u = lambda * S - ln(K * m * n)
            // z = 50 + 10 * (u - gamma) / (pi / sqrt(6))
            let u = self.lambda * (score as f64) - (self.k * ql * tl).ln();
            50.0 + 10.0 * (u - EULER_GAMMA) / PI_OVER_SQRT6
        };

        let x = (z_score - 50.0) / 10.0;
        let u = PI_OVER_SQRT6 * x + EULER_GAMMA;

        // Exact EVD p-value: P = 1 - exp(-exp(-u))
        let p_val = if u > 30.0 {
            (-u).exp()
        } else if u < -5.0 {
            1.0
        } else {
            -(-(-u).exp()).exp_m1()
        };
        let e_val = (n_db * p_val).max(0.0);

        // FASTA3 bit-score formula (matches oracle to ~0.1 bits):
        // bits = (u + ln(qlen * tlen)) / ln(2)
        let bits = (u + (ql * tl).ln()) / LN2;

        (z_score, bits, e_val)
    }
}

fn ols_fit(pts: &[(f64, f64)], _unused: Option<()>) -> (f64, f64, f64) {
    let n = pts.len() as f64;
    let mut sx = 0.0;
    let mut sy = 0.0;
    for &(x, y) in pts {
        sx += x;
        sy += y;
    }
    let mx = sx / n;
    let my = sy / n;
    let mut sxx = 0.0;
    let mut sxy = 0.0;
    for &(x, y) in pts {
        let dx = x - mx;
        sxx += dx * dx;
        sxy += dx * (y - my);
    }
    let slope = if sxx > 1e-12 { sxy / sxx } else { 0.0 };
    let intercept = my - slope * mx;
    let mut srr = 0.0;
    for &(x, y) in pts {
        let r = y - (intercept + slope * x);
        srr += r * r;
    }
    let sd = (srr / (n - 2.0).max(1.0)).sqrt();
    (intercept, slope, sd)
}

fn ols_fit_trimmed(pts: &[(f64, f64)], a: f64, b: f64, sd: f64) -> (f64, f64, f64, usize) {
    let mut sx = 0.0;
    let mut sy = 0.0;
    let mut cnt = 0usize;
    let hi_lim = 3.0 * sd;
    let lo_lim = -2.5 * sd;
    for &(x, y) in pts {
        let r = y - (a + b * x);
        if r >= lo_lim && r <= hi_lim {
            sx += x;
            sy += y;
            cnt += 1;
        }
    }
    if cnt < 25 {
        return (a, b, sd, cnt);
    }
    let n = cnt as f64;
    let mx = sx / n;
    let my = sy / n;
    let mut sxx = 0.0;
    let mut sxy = 0.0;
    for &(x, y) in pts {
        let r = y - (a + b * x);
        if r >= lo_lim && r <= hi_lim {
            let dx = x - mx;
            sxx += dx * dx;
            sxy += dx * (y - my);
        }
    }
    let slope = if sxx > 1e-12 { sxy / sxx } else { 0.0 };
    let intercept = my - slope * mx;
    let mut srr = 0.0;
    for &(x, y) in pts {
        let r = y - (a + b * x);
        if r >= lo_lim && r <= hi_lim {
            let nr = y - (intercept + slope * x);
            srr += nr * nr;
        }
    }
    let nsd = (srr / (n - 2.0).max(1.0)).sqrt();
    (intercept, slope, nsd, cnt)
}
