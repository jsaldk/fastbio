//! Substitution matrices, ported from MMseqs2 `SubstitutionMatrix` / `BaseMatrix`.
//!
//! The `.out` files store log-odds scores in half bits plus precomputed background
//! frequencies and lambda. MMseqs2 reconstructs the joint probability matrix, recomputes
//! the background from its row sums and rescales to an integer matrix at `bit_factor`
//! with an additive `score_bias`. We reproduce that arithmetic in f64 so integer scores
//! and the background used by the composition-bias correction match upstream.

pub const ALPH: usize = 21;
pub const X: u8 = 20;

pub const BLOSUM62_OUT: &str = include_str!("../data/blosum62.out");
pub const VTML80_OUT: &str = include_str!("../data/VTML80.out");

/// Letter order shared by all bundled matrices: A C D E F G H I K L M N P Q R S T V W Y X.
pub const NUM2AA: [u8; ALPH] = *b"ACDEFGHIKLMNPQRSTVWYX";

const ANY_BACK: f64 = 1e-5;

#[derive(Clone)]
pub struct SubMatrix {
    pub name: &'static str,
    pub bit_factor: f64,
    pub score_bias: f64,
    /// Integer scores, `sub[a][b]`.
    pub sub: [[i16; ALPH]; ALPH],
    /// Background frequencies as used by MMseqs2 `BaseMatrix::pBack` (file values, rescaled by 1-p(X)).
    pub p_back: [f64; ALPH],
    pub lambda: f64,
    pub aa2num: [u8; 256],
}

fn build_aa2num(header: &[u8]) -> [u8; 256] {
    let mut base = [u8::MAX; 256];
    for (i, &c) in header.iter().enumerate() {
        base[c as usize] = i as u8;
    }
    let xi = base[b'X' as usize];
    let mut m = [xi; 256];
    for (letter, slot) in m.iter_mut().enumerate().take(255) {
        let up = (letter as u8).to_ascii_uppercase();
        *slot = match up {
            b'A' | b'T' | b'G' | b'C' | b'D' | b'E' | b'F' | b'H' | b'I' | b'K' | b'L' | b'M' | b'N'
            | b'P' | b'Q' | b'R' | b'S' | b'V' | b'W' | b'Y' | b'X' => base[up as usize],
            b'J' => base[b'L' as usize],
            b'U' | b'O' => xi,
            b'Z' => base[b'E' as usize],
            b'B' => base[b'D' as usize],
            _ => xi,
        };
    }
    m
}

impl SubMatrix {
    pub fn parse(name: &'static str, text: &str, bit_factor: f64, score_bias: f64) -> SubMatrix {
        let mut header: Vec<u8> = Vec::new();
        let mut p_back = [0f64; ALPH];
        let mut lambda = None;
        let mut has_back = false;
        let mut raw = [[0f64; ALPH]; ALPH];
        let mut rows_seen = 0usize;
        for line in text.lines() {
            if line.starts_with('#') {
                if let Some(rest) = line.strip_prefix("# Background (precomputed optional):") {
                    for (i, w) in rest.split_whitespace().enumerate() {
                        p_back[i] = w.parse().expect("background value");
                    }
                    has_back = true;
                }
                if let Some(rest) = line.strip_prefix("# Lambda     (precomputed optional):") {
                    lambda = Some(rest.split_whitespace().next().unwrap().parse::<f64>().unwrap());
                }
                continue;
            }
            let words: Vec<&str> = line.split_whitespace().collect();
            if words.len() <= 1 {
                continue;
            }
            if header.is_empty() {
                header = words.iter().map(|w| w.as_bytes()[0].to_ascii_uppercase()).collect();
                assert_eq!(header.as_slice(), &NUM2AA[..], "unexpected matrix alphabet order in {name}");
                continue;
            }
            let aa = header.iter().position(|&c| c == words[0].as_bytes()[0].to_ascii_uppercase()).unwrap();
            for i in 0..ALPH {
                raw[aa][i] = words[i + 1].parse().expect("matrix value");
            }
            rows_seen += 1;
        }
        assert_eq!(rows_seen, ALPH, "matrix {name} incomplete");
        assert!(has_back, "matrix {name} lacks precomputed background");
        let lambda = lambda.expect("matrix lacks precomputed lambda");
        let xi = ALPH - 1;
        let x_positive = (0..ALPH).any(|j| raw[xi][j] > 0.0 || raw[j][xi] > 0.0);
        assert!(!x_positive, "positive X scores are not supported");
        for i in 0..ALPH - 1 {
            p_back[i] *= 1.0 - p_back[xi];
        }
        let mut prob = [[0f64; ALPH]; ALPH];
        for i in 0..ALPH {
            for j in 0..ALPH {
                prob[i][j] = (lambda * raw[i][j]).exp() * p_back[i] * p_back[j];
            }
        }
        let mut pb = [0f64; ALPH];
        for i in 0..ALPH {
            pb[i] = prob[i].iter().sum();
        }
        pb[xi] = ANY_BACK;
        // upstream passes bitFactor/scoreBias as float; GCC contracts bitFactor*sm+bias into an FMA
        let bf = bit_factor as f32 as f64;
        let bias = score_bias as f32 as f64;
        let mut sub = [[0i16; ALPH]; ALPH];
        for i in 0..ALPH {
            for j in 0..ALPH {
                let sm = (prob[i][j] / (pb[i] * pb[j])).log2();
                let v = bf.mul_add(sm, bias);
                sub[i][j] = (if v < 0.0 { v - 0.5 } else { v + 0.5 }) as i16;
            }
        }
        SubMatrix { name, bit_factor, score_bias, sub, p_back, lambda, aa2num: build_aa2num(&header) }
    }

    pub fn blosum62(bit_factor: f64, score_bias: f64) -> SubMatrix {
        Self::parse("blosum62.out", BLOSUM62_OUT, bit_factor, score_bias)
    }

    pub fn vtml80(bit_factor: f64, score_bias: f64) -> SubMatrix {
        Self::parse("VTML80.out", VTML80_OUT, bit_factor, score_bias)
    }

    /// MMseqs2 `SubstitutionMatrix::calcLocalAaBiasCorrection` (window 40).
    pub fn local_bias_correction(&self, seq: &[u8], out: &mut Vec<f32>, scale: f32) {
        let n = seq.len() as i32;
        out.clear();
        out.reserve(seq.len());
        const W: i32 = 40;
        for i in 0..n {
            let min_pos = (i - W / 2).max(0);
            let max_pos = (i + W / 2).min(n);
            let wlen = max_pos - min_pos;
            let row = &self.sub[seq[i as usize] as usize];
            let mut sum: i32 = 0;
            for j in min_pos..max_pos {
                sum += row[seq[j as usize] as usize] as i32;
            }
            sum -= row[seq[i as usize] as usize] as i32;
            // C++: float d = sum; d /= -1.0 * (float)wlen;  (division promoted to double)
            let mut d = ((sum as f32) as f64 / -(wlen as f64)) as f32;
            for (a, &p) in self.p_back.iter().enumerate() {
                // float += double * float: evaluated in double; upstream build contracts it to an FMA
                d = p.mul_add(row[a] as f64, d as f64) as f32;
            }
            out.push(scale * d);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blosum62_half_bit_is_standard_blosum62() {
        let m = SubMatrix::blosum62(2.0, 0.0);
        let a = m.aa2num[b'A' as usize] as usize;
        let w = m.aa2num[b'W' as usize] as usize;
        let c = m.aa2num[b'C' as usize] as usize;
        assert_eq!(m.sub[a][a], 4);
        assert_eq!(m.sub[w][w], 11);
        assert_eq!(m.sub[c][c], 9);
        assert_eq!(m.sub[a][w], -3);
        assert_eq!(m.aa2num[b'a' as usize], 0);
        assert_eq!(m.aa2num[b'B' as usize], m.aa2num[b'D' as usize]);
        assert_eq!(m.aa2num[b'*' as usize], X);
    }
}
