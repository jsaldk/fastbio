//! Coverage / sequence-identity helpers (`Util::canBeCovered`, `hasCoverage`, `computeSeqId`)
//! and the gapless BLOSUM62 E-value used by `rescorediagonal`.

pub fn can_be_covered(cov: f32, mode: u8, q: f32, t: f32) -> bool {
    match mode {
        0 => q / t >= cov && t / q >= cov,
        2 => t / q >= cov,
        1 => q / t >= cov,
        3 => t / q >= cov && t / q <= 1.0,
        4 => q / t >= cov && q / t <= 1.0,
        5 => t.min(q) / t.max(q) >= cov,
        _ => true,
    }
}

pub fn has_coverage(cov: f32, mode: u8, qcov: f32, tcov: f32) -> bool {
    match mode {
        0 => qcov >= cov && tcov >= cov,
        2 => qcov >= cov,
        1 => tcov >= cov,
        _ => true,
    }
}

pub fn compute_seq_id(mode: u8, ids: i32, qlen: i32, tlen: i32, aln_len: i32) -> f32 {
    match mode {
        1 => ids as f32 / qlen.min(tlen) as f32,
        2 => ids as f32 / qlen.max(tlen) as f32,
        0 => ids as f32 / aln_len as f32,
        _ => 0.0,
    }
}

extern "C" {
    fn erfc(x: f64) -> f64;
}

/// ALP evaluer with the precomputed gapless BLOSUM62 parameters (`EvalueComputation(db, subMat)`).
pub struct GaplessEvalue {
    db_res: f64,
    log_k: f64,
}

#[allow(clippy::excessive_precision)]
const LAMBDA: f64 = 0.3207378152604042354;
#[allow(clippy::excessive_precision)]
const K: f64 = 0.13904657125294345166;
#[allow(clippy::excessive_precision)]
const A: f64 = 0.76221128839920349041;
#[allow(clippy::excessive_precision)]
const ALPHA: f64 = 4.5269915477182944841;
#[allow(clippy::excessive_precision)]
const SIGMA: f64 = 4.5269915477182944841;

impl GaplessEvalue {
    pub fn new(db_res: usize) -> GaplessEvalue {
        GaplessEvalue { db_res: db_res as f64, log_k: K.ln() }
    }

    pub fn bit_score(&self, score: f64) -> f64 {
        (LAMBDA * score - self.log_k) / 2.0f64.ln()
    }

    /// `get_appr_tail_prob_with_cov_without_errors` area for (y, m = db size, n = query length).
    fn area(&self, y: f64, n: f64) -> f64 {
        let thr_v = (2.0 * ALPHA / LAMBDA).max(0.0);
        let thr_c = (2.0 * SIGMA / LAMBDA).max(0.0);
        let const_val = 1.0 / (2.0 * std::f64::consts::PI).sqrt();
        let side = |len: f64| -> (f64, f64) {
            let l_y = len - (A * y + 0.0);
            let v = thr_v.max(ALPHA * y + 0.0);
            let sv = v.sqrt();
            let f = if sv == 0.0 { 1e100 } else { l_y / sv };
            let p = 0.5 * unsafe { erfc(-(0.5f64).sqrt() * f) };
            let e = -const_val * (-0.5 * f * f).exp();
            (l_y * p - sv * e, p)
        };
        let (p1, pm) = side(self.db_res);
        let (p2, pn) = side(n);
        let c_y = thr_c.max(SIGMA * y + 0.0);
        p1 * p2 + c_y * (pm * pn)
    }

    pub fn evalue(&self, score: f64, qlen: f64) -> f64 {
        let epa = K * (-LAMBDA * score).exp();
        epa * self.area(score, qlen)
    }
}
