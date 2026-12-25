//! 3Di (mat3di) and amino-acid (BLOSUM62) substitution matrices, dual-alphabet scaling,
//! and local composition-bias correction.

pub const ALPH: usize = 21;
pub const X: u8 = 20;

/// Alphabet order shared by both 3Di and AA encodings: A C D E F G H I K L M N P Q R S T V W Y X.
pub const NUM2AA: [u8; ALPH] = *b"ACDEFGHIKLMNPQRSTVWYX";

pub const BLOSUM62_OUT: &str = include_str!("../data/blosum62.out");

/// 3Di substitution matrix (van Kempen et al., Nature Biotechnology 2023; alphabet ACDEFGHIKLMNPQRSTVWY).
pub const MAT3DI_RAW: [[i16; 20]; 20] = [
    [10, -1, 1, 7, 6, 2, 2, -4, 1, -1, -6, -2, -1, 4, -1, -5, -1, -5, 3, 2],
    [-1, 7, -4, -5, -3, -2, -1, -10, -10, 1, -11, 1, -2, 2, 1, 1, -6, 1, -5, -5],
    [1, -4, 0, -3, -1, 0, 1, -4, -5, -6, -5, -4, -3, -3, -2, -6, -2, -6, -2, -2],
    [7, -5, -3, 15, 3, -2, 1, -8, -5, -4, -12, -5, -5, 1, -3, -7, -5, -10, -2, 3],
    [6, -3, -1, 3, 10, 1, 1, -2, 4, -1, -5, -3, -2, 4, -2, -6, 0, -6, 7, 0],
    [2, -2, 0, -2, 1, 10, 7, 3, -3, -5, 3, 1, -2, -1, 5, -1, 7, -5, -1, 3],
    [2, -1, 1, 1, 1, 7, 10, 0, -4, -4, -1, 3, -1, 0, 4, -1, 3, -4, -1, 8],
    [-4, -10, -4, -8, -2, 3, 0, 11, -1, -10, 11, -5, -6, -3, 0, -7, 9, -11, -2, -3],
    [1, -10, -5, -5, 4, -3, -4, -1, 13, -9, -4, -9, -7, -2, -6, -12, -2, -13, 9, -3],
    [-1, 1, -6, -4, -1, -5, -4, -10, -9, 6, -13, -2, -3, 3, -2, -3, -7, 0, -6, -6],
    [-6, -11, -5, -12, -5, 3, -1, 11, -4, -13, 15, -6, -8, -7, -1, -8, 7, -14, -2, -4],
    [-2, 1, -4, -5, -3, 1, 3, -5, -9, -2, -6, 8, -1, -1, 4, 4, -2, 0, -6, -1],
    [-1, -2, -3, -5, -2, -2, -1, -6, -7, -3, -8, -1, 1, -1, -1, -3, -4, -2, -5, -5],
    [4, 2, -3, 1, 4, -1, 0, -3, -2, 3, -7, -1, -1, 7, 0, -2, -3, -1, 1, -1],
    [-1, 1, -2, -3, -2, 5, 4, 0, -6, -2, -1, 4, -1, 0, 8, 4, 3, -1, -3, 1],
    [-5, 1, -6, -7, -6, -1, -1, -7, -12, -3, -8, 4, -3, -2, 4, 6, -4, 0, -9, -5],
    [-1, -6, -2, -5, 0, 7, 3, 9, -2, -7, 7, -2, -4, -3, 3, -4, 11, -8, -2, 0],
    [-5, 1, -6, -10, -6, -5, -4, -11, -13, 0, -14, 0, -2, -1, -1, 0, -8, 2, -9, -9],
    [3, -5, -2, -2, 7, -1, -1, -2, 9, -6, -2, -6, -5, 1, -3, -9, -2, -9, 11, -2],
    [2, -5, -2, 3, 0, 3, 8, -3, -3, -6, -4, -1, -5, -1, 1, -5, 0, -9, -2, 14],
];

/// Empirical stationary background probabilities for the 20 3Di states (plus X).
pub const PBACK_3DI: [f64; ALPH] = [
    0.0439, 0.0419, 0.0680, 0.0955, 0.0365, 0.0355, 0.0357, 0.0332, 0.0252, 0.0566,
    0.0493, 0.0525, 0.0273, 0.0537, 0.0470, 0.0887, 0.0331, 0.1237, 0.0243, 0.0284,
    0.00001,
];

#[derive(Clone)]
pub struct SubMatrix {
    pub sub: [[i16; ALPH]; ALPH],
    pub p_back: [f64; ALPH],
    pub aa2num: [u8; 256],
}

pub fn build_aa2num() -> [u8; 256] {
    let mut m = [X; 256];
    for (i, &c) in NUM2AA.iter().enumerate() {
        m[c as usize] = i as u8;
        m[c.to_ascii_lowercase() as usize] = i as u8;
    }
    m[b'J' as usize] = m[b'L' as usize];
    m[b'j' as usize] = m[b'L' as usize];
    m[b'B' as usize] = m[b'D' as usize];
    m[b'b' as usize] = m[b'D' as usize];
    m[b'Z' as usize] = m[b'E' as usize];
    m[b'z' as usize] = m[b'E' as usize];
    m
}

impl SubMatrix {
    /// 3Di substitution matrix scaled by `scale` (1.0 for 3Di-only / prefilter, 2.1 for 3Di+AA combined).
    pub fn mat3di(scale: f64) -> SubMatrix {
        let mut sub = [[0i16; ALPH]; ALPH];
        for i in 0..20 {
            for j in 0..20 {
                let v = MAT3DI_RAW[i][j] as f64 * scale;
                sub[i][j] = v.round() as i16;
            }
            sub[i][X as usize] = (-scale).round() as i16;
            sub[X as usize][i] = (-scale).round() as i16;
        }
        sub[X as usize][X as usize] = 0;
        SubMatrix {
            sub,
            p_back: PBACK_3DI,
            aa2num: build_aa2num(),
        }
    }

    /// Standard BLOSUM62 parsed from `data/blosum62.out`, scaled by `scale` (1.0 = half-bits, 1.4 = 3Di+AA weight).
    pub fn blosum62(scale: f64) -> SubMatrix {
        let mut p_back = [0.0f64; ALPH];
        let mut raw = [[0.0f64; ALPH]; ALPH];
        let mut seen_hdr = false;
        let aa2num = build_aa2num();
        for line in BLOSUM62_OUT.lines() {
            if line.starts_with('#') {
                if let Some(rest) = line.strip_prefix("# Background (precomputed optional):") {
                    for (i, w) in rest.split_whitespace().take(ALPH).enumerate() {
                        p_back[i] = w.parse().unwrap_or(0.0);
                    }
                }
                continue;
            }
            let words: Vec<&str> = line.split_whitespace().collect();
            if words.len() <= 1 {
                continue;
            }
            if !seen_hdr {
                seen_hdr = true;
                continue;
            }
            let r = aa2num[words[0].as_bytes()[0] as usize] as usize;
            for (j, w) in words[1..].iter().take(ALPH).enumerate() {
                raw[r][j] = w.parse().unwrap_or(0.0);
            }
        }
        let mut sub = [[0i16; ALPH]; ALPH];
        for i in 0..ALPH {
            for j in 0..ALPH {
                // blosum62.out values are in half-bit units (matching MAT3DI scale)
                let v = raw[i][j].round() * scale;
                sub[i][j] = v.round() as i16;
            }
        }
        SubMatrix { sub, p_back, aa2num }
    }

    /// 40-residue sliding-window local composition-bias correction.
    pub fn local_bias_correction(&self, seq: &[u8], out: &mut Vec<f32>, scale: f32) {
        let n = seq.len() as i32;
        out.clear();
        out.reserve(seq.len());
        const W: i32 = 40;
        // Precompute expected background score per alphabet letter: E_a = sum_b p_back[b] * sub[a][b]
        let mut exp_bg = [0.0f64; ALPH];
        for (a, slot) in exp_bg.iter_mut().enumerate() {
            let mut s = 0.0f64;
            for b in 0..ALPH {
                s += self.p_back[b] * self.sub[a][b] as f64;
            }
            *slot = s;
        }
        for i in 0..n {
            let lo = (i - W / 2).max(0);
            let hi = (i + W / 2).min(n);
            let wlen = (hi - lo).max(1) as f64;
            let qi = seq[i as usize] as usize;
            let row = &self.sub[qi];
            let mut sum = 0i32;
            for j in lo..hi {
                sum += row[seq[j as usize] as usize] as i32;
            }
            sum -= row[qi] as i32;
            let d = (sum as f64 / (-wlen)) + exp_bg[qi];
            out.push(scale * d as f32);
        }
    }

    pub fn flat_i16(&self) -> [i16; ALPH * ALPH] {
        let mut out = [0i16; ALPH * ALPH];
        for i in 0..ALPH {
            for j in 0..ALPH {
                out[i * ALPH + j] = self.sub[i][j];
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mat3di_and_blosum_sanity() {
        let m3 = SubMatrix::mat3di(1.0);
        assert_eq!(m3.sub[0][0], 10);
        assert_eq!(m3.sub[3][3], 15);
        assert_eq!(m3.sub[10][10], 15);
        let b62 = SubMatrix::blosum62(1.0);
        let a = b62.aa2num[b'A' as usize] as usize;
        let w = b62.aa2num[b'W' as usize] as usize;
        assert_eq!(b62.sub[a][a], 4);
        assert_eq!(b62.sub[w][w], 11);
        let m3s = SubMatrix::mat3di(2.1);
        assert_eq!(m3s.sub[3][3], 32);
        let b62s = SubMatrix::blosum62(1.4);
        assert_eq!(b62s.sub[w][w], 15);
    }
}
