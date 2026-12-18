//! EMBOSS float substitution matrices (`AjPMatrixf`).
//!
//! Parsing follows `ajMatrixfNewFile` (ajmatrices.c): the first non-comment
//! line holds the column labels, every following line is `label v1 v2 ...`.
//! Residue codes are 1-based column indices; any character that is not a
//! label (gaps, unknown letters) has code 0 and scores 0 against everything.

use std::path::Path;

include!(concat!(env!("OUT_DIR"), "/builtin_matrices.rs"));

#[derive(Clone, Debug)]
pub struct Matrix {
    /// Name exactly as it will be reported in `# Matrix:`.
    pub name: String,
    /// Number of codes including the 0 code.
    pub size: usize,
    /// `size * size` scores, row-major, indexed by code.
    pub sub: Vec<f32>,
    /// Character -> code table (both cases), 0 = unknown.
    pub cvt: [u8; 256],
}

impl Matrix {
    #[inline]
    pub fn code(&self, ch: u8) -> u8 {
        self.cvt[ch as usize]
    }

    #[inline]
    pub fn score_codes(&self, a: u8, b: u8) -> f32 {
        self.sub[a as usize * self.size + b as usize]
    }

    pub fn builtin_names() -> Vec<&'static str> {
        BUILTIN_MATRICES.iter().map(|(n, _)| *n).collect()
    }

    /// Resolve `-datafile` the way EMBOSS users experience it: an existing
    /// file path wins, otherwise the compiled-in EMBOSS data file of that name.
    pub fn load(name: &str) -> Result<Matrix, String> {
        if Path::new(name).is_file() {
            let text = std::fs::read_to_string(name)
                .map_err(|e| format!("cannot read matrix file '{}': {}", name, e))?;
            return Matrix::parse(name, &text);
        }
        let base = Path::new(name)
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        for (n, text) in BUILTIN_MATRICES {
            if *n == name || *n == base {
                return Matrix::parse(name, text);
            }
        }
        Err(format!("Matrix file '{}' not found", name))
    }

    pub fn parse(name: &str, text: &str) -> Result<Matrix, String> {
        const DELIM: &[char] = &[' ', ':', '\t', '\n', '\r'];
        let mut labels: Vec<u8> = Vec::new();
        let mut rows: Vec<(u8, Vec<f32>)> = Vec::new();
        for raw in text.lines() {
            let line = raw.trim_matches(|c| c == ' ' || c == '\t' || c == '\r' || c == '\n');
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let toks: Vec<&str> = line.split(DELIM).filter(|t| !t.is_empty()).collect();
            if labels.is_empty() {
                labels = toks.iter().map(|t| t.as_bytes()[0]).collect();
                continue;
            }
            let lab = toks[0].as_bytes()[0];
            let vals: Result<Vec<f32>, _> = toks[1..].iter().map(|t| t.parse::<f32>()).collect();
            let vals = vals.map_err(|e| format!("bad matrix value in '{}': {}", name, e))?;
            if vals.len() < labels.len() {
                return Err(format!("matrix '{}' row '{}' has {} values, expected {}", name, lab as char, vals.len(), labels.len()));
            }
            rows.push((lab, vals));
        }
        if labels.is_empty() {
            return Err(format!("matrix '{}' has no column labels", name));
        }
        let n = labels.len();
        let size = n + 1;
        let mut cvt = [0u8; 256];
        for (i, &c) in labels.iter().enumerate() {
            cvt[c.to_ascii_uppercase() as usize] = (i + 1) as u8;
            cvt[c.to_ascii_lowercase() as usize] = (i + 1) as u8;
        }
        let mut sub = vec![0f32; size * size];
        for (lab, vals) in rows {
            let k = cvt[lab as usize] as usize;
            for (i, &c) in labels.iter().enumerate() {
                let col = cvt[c as usize] as usize;
                sub[k * size + col] = vals[i];
            }
        }
        if size > 64 {
            return Err(format!("matrix '{}' has {} symbols; at most 63 supported", name, n));
        }
        Ok(Matrix { name: name.to_string(), size, sub, cvt })
    }

    /// Smallest power-of-two scale (<= 64) that makes every score an integer.
    pub fn dyadic_scale(&self) -> Option<u32> {
        let mut s = 1u32;
        while s <= 64 {
            if self.sub.iter().all(|&v| is_multiple(v as f64, s)) {
                return Some(s);
            }
            s *= 2;
        }
        None
    }

    pub fn max_abs(&self) -> f32 {
        self.sub.iter().fold(0f32, |m, &v| m.max(v.abs()))
    }
}

pub fn is_multiple(v: f64, scale: u32) -> bool {
    let x = v * scale as f64;
    x == x.trunc() && x.abs() < 1e9
}
