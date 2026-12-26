//! Reduced amino-acid alphabet (port of MMseqs2 `ReducedMatrix`, alphabet mapping only).
//!
//! Starting from the BLOSUM62 joint probabilities, the two letters whose merge keeps the
//! highest mutual information are merged until `reduced_size` letters (incl. X) remain.
//! Linear search can also reuse the coupled probabilities for repeat masking.

use crate::matrix::{SubMatrix, ALPH, BLOSUM62_OUT, NUM2AA};

/// Maps a full-alphabet code (0..21, matrix order) to its reduced code, and raw bytes to reduced codes.
pub struct ReducedAlphabet {
    pub size: usize,
    /// full code -> reduced code
    pub full2red: [u8; ALPH],
    /// raw byte -> reduced code
    pub aa2num: [u8; 256],
    /// reduced code -> representative letter
    pub num2aa: Vec<u8>,
    pub x_code: u8,
}

/// BLOSUM62 joint probability matrix exactly as `SubstitutionMatrix::readProbMatrix` builds it.
fn blosum62_prob() -> [[f64; ALPH]; ALPH] {
    let mut p_back = [0f64; ALPH];
    let mut lambda = 0f64;
    let mut raw = [[0f64; ALPH]; ALPH];
    let mut header_seen = false;
    for line in BLOSUM62_OUT.lines() {
        if line.starts_with('#') {
            if let Some(rest) = line.strip_prefix("# Background (precomputed optional):") {
                for (i, w) in rest.split_whitespace().enumerate() {
                    p_back[i] = w.parse().expect("background value");
                }
            }
            if let Some(rest) = line.strip_prefix("# Lambda     (precomputed optional):") {
                lambda = rest.split_whitespace().next().unwrap().parse().unwrap();
            }
            continue;
        }
        let words: Vec<&str> = line.split_whitespace().collect();
        if words.len() <= 1 {
            continue;
        }
        if !header_seen {
            header_seen = true;
            continue;
        }
        let aa = NUM2AA.iter().position(|&c| c == words[0].as_bytes()[0].to_ascii_uppercase()).unwrap();
        for i in 0..ALPH {
            raw[aa][i] = words[i + 1].parse().expect("matrix value");
        }
    }
    assert!(lambda > 0.0, "blosum62 lacks lambda");
    let xi = ALPH - 1;
    for i in 0..ALPH - 1 {
        p_back[i] *= 1.0 - p_back[xi];
    }
    let mut prob = [[0f64; ALPH]; ALPH];
    for i in 0..ALPH {
        for j in 0..ALPH {
            prob[i][j] = (lambda * raw[i][j]).exp() * p_back[i] * p_back[j];
        }
    }
    prob
}

pub(crate) type Mat = [[f64; ALPH]; ALPH];

/// Keep the SIMD stride of the original matrix. X and padding have zero odds.
fn reduced_ratios(prob: &Mat, letters: usize) -> Mat {
    let mut background = [0.0; ALPH];
    for (b, row) in background.iter_mut().zip(prob).take(letters) {
        *b = row[..letters].iter().sum::<f64>();
    }
    let mut ratios = [[0.0; ALPH]; ALPH];
    for i in 0..letters {
        for j in 0..letters {
            ratios[i][j] = prob[i][j] / (background[i] * background[j]);
        }
    }
    ratios
}

/// `BaseMatrix::generateSubMatrix` (double, containsX = false) followed by mutual information.
fn mutual_information(p: &Mat, size: usize) -> f64 {
    let mut back = [0f64; ALPH];
    for i in 0..size {
        let mut s = 0f64;
        for &pv in &p[i][..size] {
            s += pv;
        }
        back[i] = s;
    }
    let mut mi = 0f64;
    for i in 0..size {
        for j in 0..size {
            let sub = (p[i][j] / (back[i] * back[j])).log2();
            mi += p[i][j] * sub;
        }
    }
    mi
}

fn couple_bases(input: &Mat, size: usize, b1: usize, b2: usize) -> Mat {
    // addTwoColumns
    let mut temp = [[0f64; ALPH]; ALPH];
    for i in 0..size {
        for j in 0..b2 {
            temp[i][j] = input[i][j];
        }
        temp[i][b1] = input[i][b1] + input[i][b2];
        for j in b2..size - 1 {
            temp[i][j] = input[i][j + 1];
        }
        temp[i][size - 1] = 0.0;
    }
    // addTwoRows
    let mut out = [[0f64; ALPH]; ALPH];
    for i in 0..b2 {
        out[i][..size].copy_from_slice(&temp[i][..size]);
    }
    for j in 0..size {
        out[b1][j] = temp[b1][j] + temp[b2][j];
    }
    for i in b2..size - 1 {
        for j in 0..size {
            out[i][j] = temp[i + 1][j];
        }
    }
    out[size - 1][..size].fill(0.0);
    out
}

impl ReducedAlphabet {
    /// `reduced_size` counts X (upstream `--alph-size`). 21 means the full alphabet.
    pub fn blosum62(reduced_size: usize) -> ReducedAlphabet {
        Self::build(reduced_size, None)
    }

    pub(crate) fn build(reduced_size: usize, ratios: Option<&mut Mat>) -> ReducedAlphabet {
        let full = SubMatrix::blosum62(2.0, 0.0);
        assert!((2..=ALPH).contains(&reduced_size), "--alph-size must be in 2..=21 for amino acids (got {reduced_size})");
        let mut full2red = [0u8; ALPH];
        let num2aa: Vec<u8>;
        if reduced_size == ALPH {
            if let Some(out) = ratios {
                *out = crate::prefilter::tantan::likelihood_ratios(&full, BLOSUM62_OUT);
            }
            for (i, v) in full2red.iter_mut().enumerate() {
                *v = i as u8;
            }
            num2aa = NUM2AA.to_vec();
        } else {
            let mut prob = blosum62_prob();
            // letters still present, in order; group[c] = current representative index into NUM2AA
            let mut letters: Vec<usize> = (0..ALPH).collect();
            let mut group: [usize; ALPH] = core::array::from_fn(|i| i);
            for step in 0..ALPH - reduced_size {
                let size = ALPH - 1 - step;
                let mut best = 0f64;
                let (mut bi, mut bj) = (0usize, 0usize);
                for i in 0..size {
                    for j in i + 1..size {
                        let t = couple_bases(&prob, size, i, j);
                        let mi = mutual_information(&t, size - 1);
                        if mi > best {
                            best = mi;
                            bi = i;
                            bj = j;
                        }
                    }
                }
                let coupled = couple_bases(&prob, size, bi, bj);
                let reduced = letters[bi];
                let lost = letters[bj];
                letters.remove(bj);
                let lost_group = group[lost];
                for g in group.iter_mut() {
                    if *g == lost_group {
                        *g = reduced;
                    }
                }
                for i in 0..ALPH - 1 {
                    for j in 0..ALPH - 1 {
                        prob[i][j] = coupled[i][j];
                    }
                }
            }
            if let Some(out) = ratios {
                *out = reduced_ratios(&prob, reduced_size - 1);
            }
            for c in 0..ALPH {
                let rep = group[c];
                full2red[c] = letters.iter().position(|&l| group[l] == group[rep]).unwrap() as u8;
            }
            num2aa = letters.iter().map(|&l| NUM2AA[l]).collect();
        }
        let mut aa2num = [0u8; 256];
        for b in 0..256 {
            aa2num[b] = full2red[full.aa2num[b] as usize];
        }
        let x_code = full2red[ALPH - 1];
        ReducedAlphabet { size: reduced_size, full2red, aa2num, num2aa, x_code }
    }

    /// Groups as upstream prints them, e.g. "(A S T) (C) ...", listing upper-case letters A..Z.
    pub fn describe(&self) -> String {
        let full = SubMatrix::blosum62(2.0, 0.0);
        let mut out = String::new();
        for (i, &rep) in self.num2aa.iter().enumerate() {
            out.push('(');
            out.push(rep as char);
            for c in b'A'..=b'Z' {
                if c != rep && rep != b'X' && self.full2red[full.aa2num[c as usize] as usize] as usize == i {
                    out.push(' ');
                    out.push(c as char);
                }
            }
            out.push_str(") ");
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn blosum62_13_letters_match_upstream() {
        let r = ReducedAlphabet::blosum62(13);
        assert_eq!(r.describe(), "(A S T) (C) (D B N) (E Q Z) (F Y) (G) (H) (I V) (K R) (L J M) (P) (W) (X) ");
        assert_eq!(r.x_code, 12);
        assert_eq!(r.aa2num[b'S' as usize], 0);
        assert_eq!(r.aa2num[b'w' as usize], 11);
    }
}
