//! Exact MUSCLE 5.3 Pair-HMM parameters, Marsaglia MWC RNG, and perturbation.

#[repr(C)]
#[derive(Clone)]
pub struct MfHmm {
    pub start: [f32; 5],
    pub trans: [[f32; 5]; 5],
    pub ins: [f32; 256],
    pub match_score: [f32; 256 * 256],
}

pub const LOG_ZERO: f32 = -2e20_f32;
pub const AMINO_ALPHA: &[u8] = b"ACDEFGHIKLMNPQRSTVWY";
pub const NT_ALPHA: &[u8] = b"ACGT";

/// Exact Marsaglia MWC RNG + Microsoft SLCG seeder from MUSCLE 5.3 `myutils.cpp`.
pub struct MuscleRng {
    slcg: u32,
    x: [u32; 5],
    inited: bool,
}

impl Default for MuscleRng {
    fn default() -> Self {
        Self::new()
    }
}

impl MuscleRng {
    pub fn new() -> Self {
        Self { slcg: 1, x: [0; 5], inited: false }
    }

    fn slcg_rand(&mut self) -> u32 {
        self.slcg = self.slcg.wrapping_mul(214013).wrapping_add(2531011);
        self.slcg
    }

    fn slcg_srand(&mut self, seed: u32) {
        self.slcg = seed;
        for _ in 0..10 {
            self.slcg_rand();
        }
    }

    fn increment(&mut self) {
        let sum: u64 = 2111111111u64 * (self.x[3] as u64)
            + 1492u64 * (self.x[2] as u64)
            + 1776u64 * (self.x[1] as u64)
            + 5115u64 * (self.x[0] as u64)
            + (self.x[4] as u64);
        self.x[3] = self.x[2];
        self.x[2] = self.x[1];
        self.x[1] = self.x[0];
        self.x[4] = (sum >> 32) as u32;
        self.x[0] = sum as u32;
    }

    pub fn reset(&mut self, seed: u32) {
        self.inited = true;
        self.slcg_srand(seed);
        for i in 0..5 {
            self.x[i] = self.slcg_rand();
        }
        for _ in 0..100 {
            self.increment();
        }
    }

    pub fn randu32(&mut self) -> u32 {
        if !self.inited {
            self.reset(1);
        }
        self.increment();
        self.x[0]
    }
}

const DEFAULT_TRANS: [f32; 10] = [
    0.6,   // START_M
    0.02,  // START_IS
    0.18,  // START_IL
    0.96,  // M_M
    0.012, // M_IS
    0.008, // M_IL
    0.35,  // IS_IS
    0.65,  // IS_M
    0.90,  // IL_IL
    0.10,  // IL_M
];

// Lower-triangle emission probabilities for ACDEFGHIKLMNPQRSTVWY (210 entries).
const DEFAULT_AMINO_EMITS: [f32; 210] = [
    0.023731,
    0.0014551, 0.010135,
    0.0022355, 0.00036798, 0.019112,
    0.0033222, 0.00037956, 0.004968, 0.016766,
    0.00165, 0.00052274, 0.00069041, 0.00078814, 0.01661,
    0.005979, 0.00071206, 0.0023525, 0.0021486, 0.001152, 0.040629,
    0.0011435, 0.00026421, 0.00097077, 0.0013177, 0.00072545, 0.001037, 0.00868,
    0.0031885, 0.0009404, 0.0010536, 0.0012421, 0.0027995, 0.0014252, 0.00059716, 0.017783,
    0.0033169, 0.00046951, 0.0025252, 0.0042842, 0.00087222, 0.0025931, 0.0012138, 0.0015785, 0.016122,
    0.0044958, 0.0013849, 0.0016197, 0.0022206, 0.0053337, 0.0021285, 0.0011175, 0.010718, 0.0025963, 0.035839,
    0.0014888, 0.00037421, 0.00047808, 0.00076105, 0.0011611, 0.00066504, 0.00042237, 0.002241, 0.0009612, 0.0046194, 0.0040952,
    0.0021023, 0.00042479, 0.0035354, 0.0022474, 0.00084658, 0.0028888, 0.001412, 0.0010427, 0.0025731, 0.0016028, 0.00063401, 0.012819,
    0.0023062, 0.00034766, 0.0012538, 0.0015155, 0.00060701, 0.001556, 0.00049078, 0.0010377, 0.0015484, 0.0015731, 0.00046718, 0.0010028, 0.018461,
    0.002191, 0.00032102, 0.0017678, 0.0034513, 0.00059248, 0.0014243, 0.001139, 0.0010088, 0.0031231, 0.0018055, 0.00075546, 0.0015822, 0.00090111, 0.007566,
    0.002445, 0.00044701, 0.0016166, 0.0026887, 0.00090768, 0.0019486, 0.001321, 0.0013814, 0.0059565, 0.0024681, 0.00076734, 0.0020778, 0.0010627, 0.0025353, 0.017751,
    0.0063175, 0.00094867, 0.0028523, 0.002939, 0.0011904, 0.0038196, 0.0011642, 0.0017357, 0.0031263, 0.0025096, 0.00087787, 0.003014, 0.0018004, 0.0019115, 0.0022454, 0.013466,
    0.0039, 0.00073798, 0.0018049, 0.0021676, 0.0010759, 0.0021484, 0.00077747, 0.0024897, 0.0025086, 0.0030227, 0.00093371, 0.0022014, 0.0014798, 0.0015453, 0.0018605, 0.0048729, 0.012994,
    0.0053324, 0.0011915, 0.0012792, 0.001787, 0.0025616, 0.0019458, 0.00071553, 0.01118, 0.002109, 0.0091446, 0.0019746, 0.0013661, 0.0013578, 0.0013284, 0.0016936, 0.002416, 0.0034345, 0.020752,
    0.00039119, 0.00010666, 0.00016015, 0.00023815, 0.00085751, 0.00038786, 0.00019097, 0.00039549, 0.00028448, 0.00076736, 0.00016253, 0.00021006, 0.00015674, 0.00020592, 0.00029139, 0.00026525, 0.00024961, 0.00038538, 0.0056363,
    0.0013184, 0.00036626, 0.00066005, 0.00092548, 0.0036874, 0.00089301, 0.0013104, 0.0012786, 0.0010082, 0.0021971, 0.00054105, 0.0007496, 0.00047608, 0.00070192, 0.0009943, 0.0010265, 0.00094759, 0.00148, 0.00069226, 0.0099931,
];

const DEFAULT_NT_EMITS: [f32; 10] = [
    0.12,
    0.044, 0.12,
    0.044, 0.044, 0.12,
    0.044, 0.044, 0.044, 0.12,
];

pub struct HmmParams {
    pub alpha: &'static [u8],
    pub trans: [f32; 10],
    pub emits: Vec<Vec<f32>>,
    pub var: f32,
}

impl HmmParams {
    pub fn from_defaults(nucleo: bool) -> Self {
        let alpha = if nucleo { NT_ALPHA } else { AMINO_ALPHA };
        let n = alpha.len();
        let mut emits = vec![vec![0.0f32; n]; n];
        let src: &[f32] = if nucleo { &DEFAULT_NT_EMITS } else { &DEFAULT_AMINO_EMITS };
        let mut idx = 0;
        for (i, row) in emits.iter_mut().enumerate().take(n) {
            for cell in row.iter_mut().take(i + 1) {
                *cell = src[idx];
                idx += 1;
            }
        }
        #[allow(clippy::needless_range_loop)]
        for i in 0..n {
            for j in 0..i {
                emits[j][i] = emits[i][j];
            }
        }
        let mut hp = Self { alpha, trans: DEFAULT_TRANS, emits, var: 0.25 };
        hp.normalize();
        hp
    }

    pub fn normalize(&mut self) {
        // NormalizeStart
        let sum_start = self.trans[0] + 2.0 * self.trans[1] + 2.0 * self.trans[2];
        self.trans[0] /= sum_start;
        self.trans[1] /= sum_start;
        self.trans[2] /= sum_start;
        // NormalizeShortGap
        let sum_m = self.trans[3] + 2.0 * self.trans[4] + 2.0 * self.trans[5];
        self.trans[3] /= sum_m;
        self.trans[4] /= sum_m;
        self.trans[5] /= sum_m;
        let sum_is = self.trans[6] + self.trans[7];
        self.trans[6] /= sum_is;
        self.trans[7] /= sum_is;
        // NormalizeLongGap
        let sum_m2 = self.trans[3] + 2.0 * self.trans[4] + 2.0 * self.trans[5];
        self.trans[3] /= sum_m2;
        self.trans[4] /= sum_m2;
        self.trans[5] /= sum_m2;
        let sum_il = self.trans[8] + self.trans[9];
        self.trans[8] /= sum_il;
        self.trans[9] /= sum_il;
        // NormalizeEmit
        let n = self.alpha.len();
        let mut sum_e = 0.0f32;
        for i in 0..n {
            for j in 0..=i {
                let p = self.emits[i][j];
                self.emits[j][i] = p;
                sum_e += p;
                if i != j {
                    sum_e += p;
                }
            }
        }
        for i in 0..n {
            for j in 0..n {
                self.emits[i][j] /= sum_e;
            }
        }
    }

    pub fn perturb(&mut self, seed: u32, rng: &mut MuscleRng) {
        if seed == 0 {
            return;
        }
        rng.reset(seed);
        let lo = 1.0f32 - self.var;
        let hi = 1.0f32 + self.var;
        for t in self.trans.iter_mut() {
            let pct = rng.randu32() % 100;
            let fract = (pct as f32) / 100.0f32;
            *t *= lo + (hi - lo) * fract;
        }
        let n = self.alpha.len();
        for i in 0..n {
            for j in 0..=i {
                let pct = rng.randu32() % 100;
                let fract = (pct as f32) / 100.0f32;
                let p = self.emits[i][j] * (lo + (hi - lo) * fract);
                self.emits[i][j] = p;
                self.emits[j][i] = p;
            }
        }
        self.normalize();
    }

    pub fn to_pair_hmm(&self) -> MfHmm {
        let n = self.alpha.len();
        let mut trans_log = [0.0f32; 10];
        for (dst, &src) in trans_log.iter_mut().zip(self.trans.iter()) {
            *dst = src.ln();
        }
        let mut ins_scores = Vec::with_capacity(n);
        for i in 0..n {
            let mut marg = 0.0f32;
            for j in 0..n {
                marg += self.emits[i][j];
            }
            ins_scores.push(marg.ln());
        }
        let mut h = MfHmm {
            start: [
                trans_log[0],
                trans_log[1],
                trans_log[1],
                trans_log[2],
                trans_log[2],
            ],
            trans: [[LOG_ZERO; 5]; 5],
            ins: [0.0; 256],
            match_score: [0.0; 256 * 256],
        };
        h.trans[0][0] = trans_log[3];
        h.trans[0][1] = trans_log[4];
        h.trans[0][2] = trans_log[4];
        h.trans[0][3] = trans_log[5];
        h.trans[0][4] = trans_log[5];
        h.trans[1][1] = trans_log[6];
        h.trans[2][2] = trans_log[6];
        h.trans[3][3] = trans_log[8];
        h.trans[4][4] = trans_log[8];
        h.trans[1][0] = trans_log[7];
        h.trans[2][0] = trans_log[7];
        h.trans[3][0] = trans_log[9];
        h.trans[4][0] = trans_log[9];

        let wild = 1.0f32 / (n as f32);
        let wild_ins = wild.ln();
        let wild_match = (wild * wild).ln();
        h.ins.fill(wild_ins);
        h.match_score.fill(wild_match);

        for (&a, &ins_score) in self.alpha.iter().zip(ins_scores.iter()) {
            let lo = a.to_ascii_lowercase() as usize;
            let up = a.to_ascii_uppercase() as usize;
            h.ins[lo] = ins_score;
            h.ins[up] = ins_score;
        }
        for i in 0..n {
            let a = self.alpha[i];
            let ia = a.to_ascii_lowercase() as usize;
            let i_a = a.to_ascii_uppercase() as usize;
            for j in 0..n {
                let p = self.emits[i][j].ln();
                let b = self.alpha[j];
                let ib = b.to_ascii_lowercase() as usize;
                let i_b = b.to_ascii_uppercase() as usize;
                h.match_score[ia * 256 + ib] = p;
                h.match_score[ia * 256 + i_b] = p;
                h.match_score[i_a * 256 + ib] = p;
                h.match_score[i_a * 256 + i_b] = p;
            }
        }
        if n == 4 {
            // FixUT
            h.ins[b'U' as usize] = h.ins[b'T' as usize];
            h.ins[b'u' as usize] = h.ins[b't' as usize];
            for i in 0..256 {
                let p = h.match_score[(b'T' as usize) * 256 + i];
                h.match_score[(b'U' as usize) * 256 + i] = p;
                h.match_score[(b'u' as usize) * 256 + i] = p;
                h.match_score[i * 256 + (b'U' as usize)] = p;
                h.match_score[i * 256 + (b'u' as usize)] = p;
            }
        }
        h
    }
}
