//! Scoring matrices (BLOSUM62/80/45), Karlin-Altschul statistics, Robinson-Robinson
//! background frequencies, and implicit target frequency tables for PSI-BLAST pseudocounts.

use crate::alphabet::{AA_B, AA_SENTINEL, AA_STOP, AA_U, AA_X, AA_Z, ALPHABET_SIZE, NUM_STD_AA};

/// Robinson & Robinson (1991) standard amino acid background frequencies (ARNDCQEGHILKMFPSTWYV).
pub const STD_BG_FREQ: [f64; NUM_STD_AA] = [
    0.078047, 0.051295, 0.044873, 0.053640, 0.019246,
    0.042644, 0.062949, 0.073772, 0.021992, 0.051420,
    0.090191, 0.057438, 0.022425, 0.038556, 0.052028,
    0.071198, 0.058413, 0.013298, 0.032165, 0.064409,
];

#[derive(Clone, Copy, Debug)]
pub struct KaParams {
    pub lambda: f64,
    pub k: f64,
    pub h: f64,
    pub alpha: f64,
    pub beta: f64,
}

#[derive(Clone, Debug)]
pub struct ScoreMatrix {
    pub name: &'static str,
    pub scores: [i8; ALPHABET_SIZE * ALPHABET_SIZE],
    /// Conditional target probabilities `T(b | a) = q_{a,b} / p_a` normalized so `sum_b T(b | a) = 1`.
    pub cond_target: [[f64; NUM_STD_AA]; NUM_STD_AA],
    pub ungapped: KaParams,
    pub gapped: KaParams,
    pub gap_open: i32,
    pub gap_extend: i32,
}

impl ScoreMatrix {
    #[inline]
    pub fn score(&self, a: u8, b: u8) -> i32 {
        self.scores[(a as usize) * ALPHABET_SIZE + (b as usize)] as i32
    }

    #[inline]
    pub fn bitscore(&self, raw: i32) -> f64 {
        (self.gapped.lambda * (raw as f64) - self.gapped.k.ln()) / std::f64::consts::LN_2
    }

    #[inline]
    pub fn bitscore_with(&self, raw: i32, lambda: f64, k: f64) -> f64 {
        (lambda * (raw as f64) - k.ln()) / std::f64::consts::LN_2
    }

    #[inline]
    pub fn evalue(&self, raw: i32, search_space: f64) -> f64 {
        search_space * self.gapped.k * (-self.gapped.lambda * (raw as f64)).exp()
    }

    #[inline]
    pub fn evalue_with(&self, raw: i32, search_space: f64, lambda: f64, k: f64) -> f64 {
        search_space * k * (-lambda * (raw as f64)).exp()
    }

    /// Altschul-Gish / BLAST+ effective length adjustment and search space `(m_eff, n_eff, searchsp)`.
    pub fn effective_search_space(&self, m: i64, n: i64, n_seqs: i64) -> (i64, i64, f64) {
        if m <= 0 || n <= 0 {
            return (1, 1, 1.0);
        }
        let k = self.gapped.k;
        let alpha_d_lambda = self.gapped.alpha / self.gapped.lambda;
        let beta = self.gapped.beta;
        let mut l_eff = 0.0_f64;
        let m_f = m as f64;
        let n_f = n as f64;
        let nseq_f = n_seqs.max(1) as f64;
        for _ in 0..20 {
            let m_bar = (m_f - l_eff).max(1.0);
            let n_bar = (n_f - nseq_f * l_eff).max(1.0);
            let prod = k * m_bar * n_bar;
            if prod <= 1.0 {
                l_eff = 0.0;
                break;
            }
            let next = (alpha_d_lambda * prod.ln() + beta).max(0.0);
            let max_l = (m_f - 1.0).min((n_f - nseq_f) / nseq_f).max(0.0);
            let clamped = next.min(max_l);
            if (clamped - l_eff).abs() < 0.5 {
                l_eff = clamped;
                break;
            }
            l_eff = clamped;
        }
        let l_int = l_eff.floor() as i64;
        let m_eff = (m - l_int).max(1);
        let n_eff = (n - n_seqs.max(1) * l_int).max(1);
        let sp = (m_eff as f64) * (n_eff as f64);
        (m_eff, n_eff, sp.max(1.0))
    }

    /// Ungapped score cutoff matching NCBI `gap_trigger` (default 22 bits) bounded by E-value.
    pub fn ungapped_cutoff(
        &self,
        query_len: usize,
        db_len: i64,
        evalue_thresh: f64,
        gap_trigger_bits: f64,
    ) -> i32 {
        let m = (query_len as f64).max(1.0);
        let n = (db_len as f64).max(1.0);
        let trigger_raw = ((gap_trigger_bits * std::f64::consts::LN_2 + self.ungapped.k.ln())
            / self.ungapped.lambda)
            .floor() as i32;
        let gapped_min = ((m * n * self.gapped.k / evalue_thresh.max(1e-300)).ln()
            / self.gapped.lambda)
            .floor() as i32;
        let s_u = ((m * 3000.0 * self.ungapped.k / 0.1).ln() / self.ungapped.lambda).floor() as i32;
        trigger_raw.min(s_u).min(gapped_min.saturating_sub(10)).clamp(22, 42)
    }

    /// Preliminary gapped score cutoff for Stage 2 filtering.
    pub fn gapped_cutoff(&self, search_space: f64, evalue_thresh: f64) -> i32 {
        let target_e = (evalue_thresh * 2.0).max(1e-300);
        let raw = ((search_space * self.gapped.k / target_e).ln() / self.gapped.lambda).floor()
            as i32;
        (raw - 4).max(18)
    }
}

fn build_matrix(
    name: &'static str,
    m24: &[[i8; 24]; 24],
    ungapped: KaParams,
    gapped: KaParams,
    gap_open: i32,
    gap_extend: i32,
) -> ScoreMatrix {
    let mut scores = [-128i8; ALPHABET_SIZE * ALPHABET_SIZE];
    let to_24 = |c: usize| -> Option<usize> {
        match c {
            0..=19 => Some(c),
            x if x == AA_X as usize => Some(22),
            x if x == AA_B as usize => Some(20),
            x if x == AA_Z as usize => Some(21),
            x if x == AA_U as usize => Some(22),
            x if x == AA_STOP as usize => Some(23),
            x if x == AA_SENTINEL as usize => None,
            _ => Some(22),
        }
    };
    for i in 0..ALPHABET_SIZE {
        for j in 0..ALPHABET_SIZE {
            if let (Some(ri), Some(rj)) = (to_24(i), to_24(j)) {
                scores[i * ALPHABET_SIZE + j] = m24[ri][rj];
            } else {
                scores[i * ALPHABET_SIZE + j] = -128;
            }
        }
    }

    // Compute exact conditional target frequencies T(b | a) = p_b * exp(lambda_u * M_{a,b}) / Z_a
    let mut cond_target = [[0.0_f64; NUM_STD_AA]; NUM_STD_AA];
    for a in 0..NUM_STD_AA {
        let mut sum = 0.0_f64;
        for b in 0..NUM_STD_AA {
            let v = STD_BG_FREQ[b] * (ungapped.lambda * (m24[a][b] as f64)).exp();
            cond_target[a][b] = v;
            sum += v;
        }
        let inv = 1.0 / sum;
        for slot in cond_target[a].iter_mut().take(NUM_STD_AA) {
            *slot *= inv;
        }
    }

    ScoreMatrix {
        name,
        scores,
        cond_target,
        ungapped,
        gapped,
        gap_open,
        gap_extend,
    }
}

#[rustfmt::skip]
const BLOSUM62_24: [[i8; 24]; 24] = [
    [ 4, -1, -2, -2,  0, -1, -1,  0, -2, -1, -1, -1, -1, -2, -1,  1,  0, -3, -2,  0, -2, -1,  0, -4],
    [-1,  5,  0, -2, -3,  1,  0, -2,  0, -3, -2,  2, -1, -3, -2, -1, -1, -3, -2, -3, -1,  0, -1, -4],
    [-2,  0,  6,  1, -3,  0,  0,  0,  1, -3, -3,  0, -2, -3, -2,  1,  0, -4, -2, -3,  3,  0, -1, -4],
    [-2, -2,  1,  6, -3,  0,  2, -1, -1, -3, -4, -1, -3, -3, -1,  0, -1, -4, -3, -3,  4,  1, -1, -4],
    [ 0, -3, -3, -3,  9, -3, -4, -3, -3, -1, -1, -3, -1, -2, -3, -1, -1, -2, -2, -1, -3, -3, -2, -4],
    [-1,  1,  0,  0, -3,  5,  2, -2,  0, -3, -2,  1,  0, -3, -1,  0, -1, -2, -1, -2,  0,  3, -1, -4],
    [-1,  0,  0,  2, -4,  2,  5, -2,  0, -3, -3,  1, -2, -3, -1,  0, -1, -3, -2, -2,  1,  4, -1, -4],
    [ 0, -2,  0, -1, -3, -2, -2,  6, -2, -4, -4, -2, -3, -3, -2,  0, -2, -2, -3, -3, -1, -2, -1, -4],
    [-2,  0,  1, -1, -3,  0,  0, -2,  8, -3, -3, -1, -2, -1, -2, -1, -2, -2,  2, -3,  0,  0, -1, -4],
    [-1, -3, -3, -3, -1, -3, -3, -4, -3,  4,  2, -3,  1,  0, -3, -2, -1, -3, -1,  3, -3, -3, -1, -4],
    [-1, -2, -3, -4, -1, -2, -3, -4, -3,  2,  4, -2,  2,  0, -3, -2, -1, -2, -1,  1, -4, -3, -1, -4],
    [-1,  2,  0, -1, -3,  1,  1, -2, -1, -3, -2,  5, -1, -3, -1,  0, -1, -3, -2, -2,  0,  1, -1, -4],
    [-1, -1, -2, -3, -1,  0, -2, -3, -2,  1,  2, -1,  5,  0, -2, -1, -1, -1, -1,  1, -3, -1, -1, -4],
    [-2, -3, -3, -3, -2, -3, -3, -3, -1,  0,  0, -3,  0,  6, -4, -2, -2,  1,  3, -1, -3, -3, -1, -4],
    [-1, -2, -2, -1, -3, -1, -1, -2, -2, -3, -3, -1, -2, -4,  7, -1, -1, -4, -3, -2, -2, -1, -2, -4],
    [ 1, -1,  1,  0, -1,  0,  0,  0, -1, -2, -2,  0, -1, -2, -1,  4,  1, -3, -2, -2,  0,  0,  0, -4],
    [ 0, -1,  0, -1, -1, -1, -1, -2, -2, -1, -1, -1, -1, -2, -1,  1,  5, -2, -2,  0, -1, -1,  0, -4],
    [-3, -3, -4, -4, -2, -2, -3, -2, -2, -3, -2, -3, -1,  1, -4, -3, -2, 11,  2, -3, -4, -3, -2, -4],
    [-2, -2, -2, -3, -2, -1, -2, -3,  2, -1, -1, -2, -1,  3, -3, -2, -2,  2,  7, -1, -3, -2, -1, -4],
    [ 0, -3, -3, -3, -1, -2, -2, -3, -3,  3,  1, -2,  1, -1, -2, -2,  0, -3, -1,  4, -3, -2, -1, -4],
    [-2, -1,  3,  4, -3,  0,  1, -1,  0, -3, -4,  0, -3, -3, -2,  0, -1, -4, -3, -3,  4,  1, -1, -4],
    [-1,  0,  0,  1, -3,  3,  4, -2,  0, -3, -3,  1, -1, -3, -1,  0, -1, -3, -2, -2,  1,  4, -1, -4],
    [ 0, -1, -1, -1, -2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -2,  0,  0, -2, -1, -1, -1, -1, -1, -4],
    [-4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4,  1],
];

#[rustfmt::skip]
const BLOSUM80_24: [[i8; 24]; 24] = [
    [ 5, -2, -2, -2, -1, -1, -1,  0, -2, -2, -2, -1, -1, -3, -1,  1,  0, -3, -2,  0, -2, -1, -1, -6],
    [-2,  6, -1, -2, -4,  1, -1, -3,  0, -3, -3,  2, -2, -4, -2, -1, -1, -4, -3, -3, -1,  0, -1, -6],
    [-2, -1,  6,  1, -3,  0, -1, -1,  0, -4, -4,  0, -3, -4, -3,  0,  0, -4, -3, -4,  5,  0, -1, -6],
    [-2, -2,  1,  6, -4, -1,  1, -2, -2, -4, -5, -1, -4, -4, -2, -1, -1, -6, -4, -4,  5,  1, -1, -6],
    [-1, -4, -3, -4,  9, -4, -5, -4, -4, -2, -2, -4, -2, -3, -4, -2, -1, -3, -3, -1, -4, -4, -1, -6],
    [-1,  1,  0, -1, -4,  6,  2, -2,  1, -3, -3,  1,  0, -4, -2,  0, -1, -3, -2, -3,  0,  4, -1, -6],
    [-1, -1, -1,  1, -5,  2,  6, -3,  0, -4, -4,  1, -2, -4, -2,  0, -1, -4, -3, -3,  1,  5, -1, -6],
    [ 0, -3, -1, -2, -4, -2, -3,  6, -3, -5, -4, -2, -4, -4, -3, -1, -2, -4, -4, -4, -1, -3, -1, -6],
    [-2,  0,  0, -2, -4,  1,  0, -3,  8, -4, -3, -1, -2, -2, -3, -1, -2, -3,  2, -4, -1,  0, -1, -6],
    [-2, -3, -4, -4, -2, -3, -4, -5, -4,  5,  1, -3,  1, -1, -4, -3, -1, -3, -2,  3, -4, -4, -1, -6],
    [-2, -3, -4, -5, -2, -3, -4, -4, -3,  1,  4, -3,  2,  0, -3, -3, -2, -2, -2,  1, -4, -3, -1, -6],
    [-1,  2,  0, -1, -4,  1,  1, -2, -1, -3, -3,  5, -2, -4, -1, -1, -1, -4, -3, -3, -1,  1, -1, -6],
    [-1, -2, -3, -4, -2,  0, -2, -4, -2,  1,  2, -2,  6,  0, -3, -2, -1, -2, -2,  1, -3, -2, -1, -6],
    [-3, -4, -4, -4, -3, -4, -4, -4, -2, -1,  0, -4,  0,  6, -4, -3, -2,  0,  3, -1, -4, -4, -1, -6],
    [-1, -2, -3, -2, -4, -2, -2, -3, -3, -4, -3, -1, -3, -4,  8, -1, -2, -5, -4, -3, -2, -2, -1, -6],
    [ 1, -1,  0, -1, -2,  0,  0, -1, -1, -3, -3, -1, -2, -3, -1,  5,  1, -4, -2, -2,  0,  0, -1, -6],
    [ 0, -1,  0, -1, -1, -1, -1, -2, -2, -1, -2, -1, -1, -2, -2,  1,  5, -4, -2,  0, -1, -1, -1, -6],
    [-3, -4, -4, -6, -3, -3, -4, -4, -3, -3, -2, -4, -2,  0, -5, -4, -4, 11,  2, -3, -5, -4, -1, -6],
    [-2, -3, -3, -4, -3, -2, -3, -4,  2, -2, -2, -3, -2,  3, -4, -2, -2,  2,  7, -2, -3, -3, -1, -6],
    [ 0, -3, -4, -4, -1, -3, -3, -4, -4,  3,  1, -3,  1, -1, -3, -2,  0, -3, -2,  4, -4, -3, -1, -6],
    [-2, -1,  5,  5, -4,  0,  1, -1, -1, -4, -4, -1, -3, -4, -2,  0, -1, -5, -3, -4,  5,  0, -1, -6],
    [-1,  0,  0,  1, -4,  4,  5, -3,  0, -4, -3,  1, -2, -4, -2,  0, -1, -4, -3, -3,  0,  5, -1, -6],
    [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -6],
    [-6, -6, -6, -6, -6, -6, -6, -6, -6, -6, -6, -6, -6, -6, -6, -6, -6, -6, -6, -6, -6, -6, -6,  1],
];

#[rustfmt::skip]
const BLOSUM45_24: [[i8; 24]; 24] = [
    [ 5, -2, -1, -2, -1, -1, -1,  0, -2, -1, -1, -1, -1, -2, -1,  1,  0, -2, -2,  0, -1, -1,  0, -5],
    [-2,  7,  0, -1, -3,  1,  0, -2,  0, -3, -2,  3, -1, -2, -2, -1, -1, -2, -1, -2, -1,  0, -1, -5],
    [-1,  0,  6,  2, -2,  0,  0,  0,  1, -2, -3,  0, -2, -2, -2,  1,  0, -4, -2, -3,  4,  0, -1, -5],
    [-2, -1,  2,  7, -3,  0,  2, -1,  0, -4, -3,  0, -3, -4, -1,  0, -1, -4, -2, -3,  5,  1, -1, -5],
    [-1, -3, -2, -3, 12, -3, -3, -3, -3, -3, -2, -3, -2, -2, -4, -1, -1, -5, -3, -1, -2, -3, -2, -5],
    [-1,  1,  0,  0, -3,  6,  2, -2,  1, -2, -2,  1,  0, -4, -1,  0, -1, -2, -1, -3,  0,  4, -1, -5],
    [-1,  0,  0,  2, -3,  2,  6, -2,  0, -3, -2,  1, -2, -3,  0,  0, -1, -3, -2, -3,  1,  4, -1, -5],
    [ 0, -2,  0, -1, -3, -2, -2,  7, -2, -4, -3, -2, -2, -3, -2,  0, -2, -2, -3, -3, -1, -2, -1, -5],
    [-2,  0,  1,  0, -3,  1,  0, -2, 10, -3, -2, -1,  0, -2, -2, -1, -2, -3,  2, -3,  0,  0, -1, -5],
    [-1, -3, -2, -4, -3, -2, -3, -4, -3,  5,  2, -3,  2,  0, -2, -2, -1, -2,  0,  3, -3, -3, -1, -5],
    [-1, -2, -3, -3, -2, -2, -2, -3, -2,  2,  5, -3,  2,  1, -3, -3, -1, -2,  0,  1, -3, -2, -1, -5],
    [-1,  3,  0,  0, -3,  1,  1, -2, -1, -3, -3,  5, -1, -3, -1, -1, -1, -2, -1, -2,  0,  1, -1, -5],
    [-1, -1, -2, -3, -2,  0, -2, -2,  0,  2,  2, -1,  6,  0, -2, -2, -1, -2,  0,  1, -2, -1, -1, -5],
    [-2, -2, -2, -4, -2, -4, -3, -3, -2,  0,  1, -3,  0,  8, -3, -2, -1,  1,  3,  0, -3, -3, -1, -5],
    [-1, -2, -2, -1, -4, -1,  0, -2, -2, -2, -3, -1, -2, -3,  9, -1, -1, -3, -3, -3, -2, -1, -1, -5],
    [ 1, -1,  1,  0, -1,  0,  0,  0, -1, -2, -3, -1, -2, -2, -1,  4,  2, -4, -2, -1,  0,  0,  0, -5],
    [ 0, -1,  0, -1, -1, -1, -1, -2, -2, -1, -1, -1, -1, -1, -1,  2,  5, -3, -1,  0,  0, -1,  0, -5],
    [-2, -2, -4, -4, -5, -2, -3, -2, -3, -2, -2, -2, -2,  1, -3, -4, -3, 15,  3, -3, -4, -2, -2, -5],
    [-2, -1, -2, -2, -3, -1, -2, -3,  2,  0,  0, -1,  0,  3, -3, -2, -1,  3,  8, -1, -2, -2, -1, -5],
    [ 0, -2, -3, -3, -1, -3, -3, -3, -3,  3,  1, -2,  1,  0, -3, -1,  0, -3, -1,  5, -3, -3, -1, -5],
    [-1, -1,  4,  5, -2,  0,  1, -1,  0, -3, -3,  0, -2, -3, -2,  0,  0, -4, -2, -3,  4,  1, -1, -5],
    [-1,  0,  0,  1, -3,  4,  4, -2,  0, -3, -2,  1, -1, -3, -1,  0, -1, -2, -2, -3,  1,  4, -1, -5],
    [ 0, -1, -1, -1, -2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,  0,  0, -2, -1, -1, -1, -1, -1, -5],
    [-5, -5, -5, -5, -5, -5, -5, -5, -5, -5, -5, -5, -5, -5, -5, -5, -5, -5, -5, -5, -5, -5, -5,  1],
];

pub fn load_matrix(
    name: &str,
    gap_open: Option<i32>,
    gap_extend: Option<i32>,
) -> Result<ScoreMatrix, String> {
    match name.to_ascii_uppercase().as_str() {
        "BLOSUM62" => {
            let go = gap_open.unwrap_or(11);
            let ge = gap_extend.unwrap_or(1);
            let ungapped = KaParams {
                lambda: 0.3176,
                k: 0.134,
                h: 0.4012,
                alpha: 0.7916,
                beta: -3.2,
            };
            let gapped = match (go, ge) {
                (11, 1) => KaParams { lambda: 0.267, k: 0.0410, h: 0.140, alpha: 1.9, beta: -30.0 },
                (11, 2) => KaParams { lambda: 0.297, k: 0.0820, h: 0.270, alpha: 1.1, beta: -10.0 },
                (10, 1) => KaParams { lambda: 0.243, k: 0.0240, h: 0.100, alpha: 2.5, beta: -45.0 },
                (12, 1) => KaParams { lambda: 0.281, k: 0.0570, h: 0.180, alpha: 1.6, beta: -23.0 },
                (9, 2) => KaParams { lambda: 0.279, k: 0.0580, h: 0.190, alpha: 1.5, beta: -19.0 },
                (10, 2) => KaParams { lambda: 0.291, k: 0.0750, h: 0.230, alpha: 1.3, beta: -15.0 },
                (8, 2) => KaParams { lambda: 0.264, k: 0.0450, h: 0.150, alpha: 1.8, beta: -26.0 },
                (7, 2) => KaParams { lambda: 0.239, k: 0.0270, h: 0.100, alpha: 2.5, beta: -46.0 },
                _ => return Err(format!("Unsupported gap penalties ({go}, {ge}) for BLOSUM62.")),
            };
            Ok(build_matrix("BLOSUM62", &BLOSUM62_24, ungapped, gapped, go, ge))
        }
        "BLOSUM80" => {
            let go = gap_open.unwrap_or(10);
            let ge = gap_extend.unwrap_or(1);
            let ungapped = KaParams { lambda: 0.3430, k: 0.177, h: 0.6568, alpha: 0.52, beta: -1.6 };
            let gapped = match (go, ge) {
                (10, 1) => KaParams { lambda: 0.299, k: 0.071, h: 0.36, alpha: 0.83, beta: -11.0 },
                (11, 1) => KaParams { lambda: 0.314, k: 0.095, h: 0.44, alpha: 0.72, beta: -8.0 },
                _ => return Err(format!("Unsupported gap penalties ({go}, {ge}) for BLOSUM80.")),
            };
            Ok(build_matrix("BLOSUM80", &BLOSUM80_24, ungapped, gapped, go, ge))
        }
        "BLOSUM45" => {
            let go = gap_open.unwrap_or(14);
            let ge = gap_extend.unwrap_or(2);
            let ungapped = KaParams { lambda: 0.2291, k: 0.0924, h: 0.2514, alpha: 0.91, beta: -3.3 };
            let gapped = match (go, ge) {
                (14, 2) => KaParams { lambda: 0.195, k: 0.032, h: 0.10, alpha: 2.0, beta: -32.0 },
                (15, 2) => KaParams { lambda: 0.199, k: 0.039, h: 0.11, alpha: 1.8, beta: -27.0 },
                _ => return Err(format!("Unsupported gap penalties ({go}, {ge}) for BLOSUM45.")),
            };
            Ok(build_matrix("BLOSUM45", &BLOSUM45_24, ungapped, gapped, go, ge))
        }
        _ => Err(format!(
            "Unsupported scoring matrix '{}'. Supported matrices: BLOSUM62, BLOSUM80, BLOSUM45.",
            name
        )),
    }
}
