//! Null model (P7_BG) and 2-state biased-composition filter HMM for Amino, DNA, and RNA.

use crate::alphabet::{Alphabet, MAX_K, MAX_KP};

pub const AMINO_F: [f32; MAX_K] = [
    0.0787945, 0.0151600, 0.0535222, 0.0668298, 0.0397062, 0.0695071, 0.0229198, 0.0590092,
    0.0594422, 0.0963728, 0.0237718, 0.0414386, 0.0482904, 0.0395639, 0.0540978, 0.0683364,
    0.0540687, 0.0673417, 0.0114135, 0.0304133,
];

pub const DNA_F: [f32; MAX_K] = [
    0.25, 0.25, 0.25, 0.25,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
];

#[derive(Clone, Debug)]
pub struct Bg {
    pub alph: Alphabet,
    pub f: [f32; MAX_K],
    pub p1: f32,
    pub omega: f32,
    /// filter HMM transitions t[from][to], to in {0,1,E}
    pub ft: [[f32; 3]; 2],
    pub fpi: [f32; 2],
    /// emission odds eo[x][state]
    pub eo: [[f32; 2]; MAX_KP],
    pub filter_m: i32,
}

impl Bg {
    pub fn new(alph: Alphabet) -> Self {
        let f = match alph {
            Alphabet::Amino => AMINO_F,
            Alphabet::Dna | Alphabet::Rna => DNA_F,
        };
        let p1 = match alph {
            Alphabet::Amino => (350.0f64 / 351.0f64) as f32,
            Alphabet::Dna | Alphabet::Rna => (350.0f64 / 351.0f64) as f32,
        };
        Bg {
            alph,
            f,
            p1,
            omega: (1.0f64 / 256.0f64) as f32,
            ft: [[0.0; 3]; 2],
            fpi: [0.0; 2],
            eo: [[1.0; 2]; MAX_KP],
            filter_m: -1,
        }
    }

    #[inline]
    pub fn set_length(&mut self, l: usize) {
        self.p1 = l as f32 / (l as f32 + 1.0);
        self.ft[0][0] = self.p1;
        self.ft[0][1] = 1.0f32 - self.p1;
    }

    #[inline]
    pub fn null_one(&self, l: usize) -> f32 {
        let p1 = self.p1 as f64;
        ((l as f32) as f64 * p1.ln() + (1.0f64 - p1).ln()) as f32
    }

    pub fn set_filter(&mut self, m: usize, compo: &[f32; MAX_K]) {
        let k = self.alph.k();
        let kp = self.alph.kp();
        let deg = self.alph.degen();
        let l0: f32 = 400.0;
        let l1: f32 = (m as f32 / 8.0f32).max(1.0);
        self.ft[0][0] = l0 / (l0 + 1.0f32);
        self.ft[0][1] = 1.0f32 / (l0 + 1.0f32);
        self.ft[0][2] = 1.0;
        self.ft[1][0] = 1.0f32 / (l1 + 1.0f32);
        self.ft[1][1] = l1 / (l1 + 1.0f32);
        self.ft[1][2] = 1.0;
        let e: [[f32; MAX_K]; 2] = [self.f, *compo];
        self.fpi = [0.999f64 as f32, 0.001f64 as f32];
        for x in 0..k {
            for s in 0..2 {
                self.eo[x][s] = if self.f[x] > 0.0 { e[s][x] / self.f[x] } else { 1.0 };
            }
        }
        for s in 0..2 {
            self.eo[k][s] = 1.0;
            self.eo[kp - 2][s] = 1.0;
            self.eo[kp - 1][s] = 1.0;
        }
        for x in (k + 1)..=(kp - 3) {
            for s in 0..2 {
                let mut v = 0.0f32;
                let mut denom = 0.0f32;
                for y in 0..k {
                    if deg.degen[x][y] {
                        v += e[s][y];
                        denom += self.f[y];
                    }
                }
                self.eo[x][s] = if denom > 0.0 { v / denom } else { 1.0 };
            }
        }
        self.filter_m = m as i32;
    }

    pub fn filter_score(&self, dsq: &[u8], l: usize) -> f32 {
        let nullsc = self.hmm_forward(dsq, l);
        nullsc + (l as f32) * self.p1.ln() + ((1.0f64 - self.p1 as f64) as f32).ln()
    }

    pub fn filter_score_fast(&self, dsq: &[u8], l: usize) -> f32 {
        assert!(l > 0, "filter_score_fast on empty sequence");
        let t00 = self.ft[0][0] as f64;
        let t01 = self.ft[0][1] as f64;
        let t02 = self.ft[0][2] as f64;
        let t10 = self.ft[1][0] as f64;
        let t11 = self.ft[1][1] as f64;
        let t12 = self.ft[1][2] as f64;
        let x1 = unsafe { *dsq.get_unchecked(1) as usize };
        let mut dp0 = self.eo[x1][0] as f64 * self.fpi[0] as f64;
        let mut dp1 = self.eo[x1][1] as f64 * self.fpi[1] as f64;
        let mut logsc = 0.0f64;
        let mut cnt = 1u32;
        for i in 2..=l {
            let x = unsafe { *dsq.get_unchecked(i) as usize };
            let e = unsafe { self.eo.get_unchecked(x) };
            let n0 = (dp0 * t00 + dp1 * t10) * (e[0] as f64);
            let n1 = (dp0 * t01 + dp1 * t11) * (e[1] as f64);
            dp0 = n0;
            dp1 = n1;
            cnt += 1;
            if cnt == 16 || dp0 > 1e100 || dp1 > 1e100 || (dp0 < 1e-100 && dp1 < 1e-100) {
                let mx = if dp0 > dp1 { dp0 } else { dp1 };
                if !(mx > 0.0 && mx.is_finite()) {
                    return f32::NAN;
                }
                let inv = 1.0 / mx;
                dp0 *= inv;
                dp1 *= inv;
                logsc += mx.ln();
                cnt = 0;
            }
        }
        let s = dp0 * t02 + dp1 * t12;
        if !(s > 0.0 && s.is_finite()) {
            return f32::NAN;
        }
        logsc += s.ln();
        (logsc as f32) + (l as f32) * self.p1.ln() + ((1.0f64 - self.p1 as f64) as f32).ln()
    }

    fn hmm_forward(&self, dsq: &[u8], l: usize) -> f32 {
        assert!(l > 0, "filter_score on empty sequence");
        let t = &self.ft;
        let mut dp = [0.0f32; 2];
        let mut max = 0.0f32;
        for s in 0..2 {
            dp[s] = self.eo[dsq[1] as usize][s] * self.fpi[s];
            max = if dp[s] > max { dp[s] } else { max };
        }
        for s in 0..2 {
            dp[s] /= max;
        }
        let mut logsc = (max as f64).ln() as f32;
        for i in 2..=l {
            let x = dsq[i] as usize;
            let mut nd = [0.0f32; 2];
            let mut mx = 0.0f32;
            for s in 0..2 {
                let mut v = 0.0f32;
                for m in 0..2 {
                    v += dp[m] * t[m][s];
                }
                v *= self.eo[x][s];
                nd[s] = v;
                mx = if v > mx { v } else { mx };
            }
            for s in 0..2 {
                nd[s] /= mx;
            }
            dp = nd;
            logsc += (mx as f64).ln() as f32;
        }
        let mut s = 0.0f32;
        for m in 0..2 {
            s += dp[m] * t[m][2];
        }
        logsc += (s as f64).ln() as f32;
        logsc
    }
}
