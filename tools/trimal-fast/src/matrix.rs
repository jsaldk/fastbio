use std::fs;
use std::path::Path;

const AA_SYMBOLS: &[u8; 20] = b"ARNDCQEGHILKMFPSTWYV";
const NT_SYMBOLS: &[u8; 5] = b"ACGTU";

#[rustfmt::skip]
const BLOSUM62: [[f32; 20]; 20] = [
    [  4., -1., -2., -2.,  0., -1., -1.,  0., -2., -1., -1., -1., -1., -2., -1.,  1.,  0., -3., -2.,  0.],
    [ -1.,  5.,  0., -2., -3.,  1.,  0., -2.,  0., -3., -2.,  2., -1., -3., -2., -1., -1., -3., -2., -3.],
    [ -2.,  0.,  6.,  1., -3.,  0.,  0.,  0.,  1., -3., -3.,  0., -2., -3., -2.,  1.,  0., -4., -2., -3.],
    [ -2., -2.,  1.,  6., -3.,  0.,  2., -1., -1., -3., -4., -1., -3., -3., -1.,  0., -1., -4., -3., -3.],
    [  0., -3., -3., -3.,  9., -3., -4., -3., -3., -1., -1., -3., -1., -2., -3., -1., -1., -2., -2., -1.],
    [ -1.,  1.,  0.,  0., -3.,  5.,  2., -2.,  0., -3., -2.,  1.,  0., -3., -1.,  0., -1., -2., -1., -2.],
    [ -1.,  0.,  0.,  2., -4.,  2.,  5., -2.,  0., -3., -3.,  1., -2., -3., -1.,  0., -1., -3., -2., -2.],
    [  0., -2.,  0., -1., -3., -2., -2.,  6., -2., -4., -4., -2., -3., -3., -2.,  0., -2., -2., -3., -3.],
    [ -2.,  0.,  1., -1., -3.,  0.,  0., -2.,  8., -3., -3., -1., -2., -1., -2., -1., -2., -2.,  2., -3.],
    [ -1., -3., -3., -3., -1., -3., -3., -4., -3.,  4.,  2., -3.,  1.,  0., -3., -2., -1., -3., -1.,  3.],
    [ -1., -2., -3., -4., -1., -2., -3., -4., -3.,  2.,  4., -2.,  2.,  0., -3., -2., -1., -2., -1.,  1.],
    [ -1.,  2.,  0., -1., -3.,  1.,  1., -2., -1., -3., -2.,  5., -1., -3., -1.,  0., -1., -3., -2., -2.],
    [ -1., -1., -2., -3., -1.,  0., -2., -3., -2.,  1.,  2., -1.,  5.,  0., -2., -1., -1., -1., -1.,  1.],
    [ -2., -3., -3., -3., -2., -3., -3., -3., -1.,  0.,  0., -3.,  0.,  6., -4., -2., -2.,  1.,  3., -1.],
    [ -1., -2., -2., -1., -3., -1., -1., -2., -2., -3., -3., -1., -2., -4.,  7., -1., -1., -4., -3., -2.],
    [  1., -1.,  1.,  0., -1.,  0.,  0.,  0., -1., -2., -2.,  0., -1., -2., -1.,  4.,  1., -3., -2., -2.],
    [  0., -1.,  0., -1., -1., -1., -1., -2., -2., -1., -1., -1., -1., -2., -1.,  1.,  5., -2., -2.,  0.],
    [ -3., -3., -4., -4., -2., -2., -3., -2., -2., -3., -2., -3., -1.,  1., -4., -3., -2., 11.,  2., -3.],
    [ -2., -2., -2., -3., -2., -1., -2., -3.,  2., -1., -1., -2., -1.,  3., -3., -2., -2.,  2.,  7., -1.],
    [  0., -3., -3., -3., -1., -2., -2., -3., -3.,  3.,  1., -2.,  1., -1., -2., -2.,  0., -3., -1.,  4.],
];

#[derive(Debug, Clone)]
pub struct SimilarityMatrix {
    pub num_syms: usize,
    /// Maps ASCII byte (`0..256`) to symbol index `0..num_syms`, or `-1` if undefined.
    pub byte_to_idx: [i8; 256],
    /// `(num_syms + 1) x (num_syms + 1)` row-major Euclidean distance matrix.
    /// Index `num_syms` represents an undefined valid residue and yields `-1.0`,
    /// matching trimAl v1.4.rev15's `getDistance` behavior.
    pub dist_mat: Vec<f32>,
    pub stride: usize,
}

impl SimilarityMatrix {
    pub fn default_aa() -> Self {
        let mut flat = Vec::with_capacity(400);
        for row in &BLOSUM62 {
            flat.extend_from_slice(row);
        }
        Self::from_table(AA_SYMBOLS, &flat)
    }

    pub fn default_nt() -> Self {
        let mut flat = vec![0.0f32; 25];
        for i in 0..5 {
            flat[i * 5 + i] = 1.0;
        }
        Self::from_table(NT_SYMBOLS, &flat)
    }

    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let text = fs::read_to_string(path.as_ref())
            .map_err(|e| format!("cannot read similarity matrix: {e}"))?;
        let mut lines = text.lines().map(str::trim).filter(|l| !l.is_empty());
        let header = lines
            .next()
            .ok_or_else(|| "empty similarity matrix file".to_string())?;
        let mut syms = Vec::new();
        for ch in header.bytes() {
            if ch.is_ascii_whitespace() {
                continue;
            }
            let up = ch.to_ascii_uppercase();
            if !up.is_ascii_uppercase() {
                return Err(format!("invalid symbol '{}' in similarity matrix header", ch as char));
            }
            if syms.contains(&up) {
                return Err(format!("duplicate symbol '{}' in similarity matrix header", up as char));
            }
            syms.push(up);
        }
        let n = syms.len();
        if n == 0 {
            return Err("no symbols in similarity matrix header".to_string());
        }

        let mut sym_pos = [None; 26];
        for (i, &s) in syms.iter().enumerate() {
            sym_pos[(s - b'A') as usize] = Some(i);
        }

        let mut sim = vec![0.0f32; n * n];
        let mut has_row_label: Option<bool> = None;

        for row_idx in 0..n {
            let line = lines
                .next()
                .ok_or_else(|| format!("similarity matrix ended early at row {row_idx}"))?;
            let toks: Vec<&str> = line.split_whitespace().collect();
            if toks.is_empty() {
                return Err(format!("empty row {row_idx} in similarity matrix"));
            }
            let first = toks[0];
            let starts_with_alpha = first.len() == 1 && first.as_bytes()[0].is_ascii_alphabetic();
            let labelled = match has_row_label {
                None => {
                    has_row_label = Some(starts_with_alpha);
                    starts_with_alpha
                }
                Some(prev) => {
                    if prev != starts_with_alpha {
                        return Err(format!("inconsistent row labels in similarity matrix at row {row_idx}"));
                    }
                    prev
                }
            };

            let (target_row, val_toks) = if labelled {
                let c = first.as_bytes()[0].to_ascii_uppercase();
                let r = sym_pos[(c - b'A') as usize]
                    .ok_or_else(|| format!("row symbol '{}' not in header", c as char))?;
                (r, &toks[1..])
            } else {
                (row_idx, &toks[..])
            };

            if val_toks.len() < n {
                return Err(format!(
                    "row {row_idx} has {} values, expected {n}",
                    val_toks.len()
                ));
            }
            for col in 0..n {
                let v: f32 = val_toks[col]
                    .parse()
                    .map_err(|_| format!("invalid float '{}' in matrix", val_toks[col]))?;
                sim[target_row * n + col] = v;
            }
        }

        Ok(Self::from_table(&syms, &sim))
    }

    fn from_table(syms: &[u8], sim: &[f32]) -> Self {
        let n = syms.len();
        let mut byte_to_idx = [-1i8; 256];
        for (i, &s) in syms.iter().enumerate() {
            let up = s.to_ascii_uppercase();
            let lo = s.to_ascii_lowercase();
            byte_to_idx[up as usize] = i as i8;
            byte_to_idx[lo as usize] = i as i8;
        }

        let stride = n + 1;
        let mut dist_mat = vec![0.0f32; stride * stride];
        for j in 0..n {
            for i in 0..n {
                if i != j && dist_mat[i * stride + j] == 0.0 {
                    let mut sum = 0.0f32;
                    for k in 0..n {
                        let d = sim[k * n + j] - sim[k * n + i];
                        sum += d * d;
                    }
                    let dist = sum.sqrt();
                    dist_mat[i * stride + j] = dist;
                    dist_mat[j * stride + i] = dist;
                }
            }
        }
        // Undefined valid residue slot returns -1.0 against any residue, matching upstream.
        for i in 0..stride {
            dist_mat[i * stride + n] = -1.0;
            dist_mat[n * stride + i] = -1.0;
        }

        Self {
            num_syms: n,
            byte_to_idx,
            dist_mat,
            stride,
        }
    }

    #[inline]
    pub fn dist(&self, a: usize, b: usize) -> f32 {
        self.dist_mat[a * self.stride + b]
    }
}
