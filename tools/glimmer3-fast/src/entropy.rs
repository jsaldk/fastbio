//! 20-amino-acid normalized entropy profile and distance scorer matching Glimmer 3.02.

use std::fs::File;
use std::io::{self, BufRead, BufReader};
use std::path::Path;

use crate::dna::{revcomp_codon_6bit, CODON_TO_AA};

#[derive(Clone, Debug)]
pub struct EntropyProfile {
    pub pos: [f64; 20],
    pub neg: [f64; 20],
}

impl Default for EntropyProfile {
    fn default() -> Self {
        // Calibrated bacterial positive/negative normalized AA entropy profiles
        // in alphabetical AA order: A C D E F G H I K L M N P Q R S T V W Y.
        Self {
            pos: [
                0.083886, 0.015834, 0.056404, 0.055191, 0.043299, 0.069438, 0.031235, 0.055856,
                0.044726, 0.056560, 0.030894, 0.038780, 0.051562, 0.039666, 0.061538, 0.083575,
                0.056396, 0.069105, 0.020994, 0.035061,
            ],
            neg: [
                0.073524, 0.030192, 0.058465, 0.044754, 0.056476, 0.076010, 0.059573, 0.052901,
                0.034130, 0.056133, 0.015336, 0.036253, 0.046289, 0.058219, 0.086443, 0.061379,
                0.049621, 0.071361, 0.011063, 0.021878,
            ],
        }
    }
}

impl EntropyProfile {
    /// Load a custom `-E` entropy profile file (1 header line + 20 lines of `AA pos neg`).
    pub fn from_file<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let f = File::open(path)?;
        let reader = BufReader::new(f);
        let mut lines = reader.lines();
        // Skip header line.
        let _hdr = lines.next().ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "Empty entropy profile file")
        })??;
        let mut pos = [0.0f64; 20];
        let mut neg = [0.0f64; 20];
        let mut idx = 0usize;
        for line in lines {
            let line = line?;
            let t = line.trim();
            if t.is_empty() {
                continue;
            }
            if idx >= 20 {
                break;
            }
            let parts: Vec<&str> = t.split_ascii_whitespace().collect();
            if parts.len() < 3 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("Malformed entropy profile line: {}", t),
                ));
            }
            pos[idx] = parts[1].parse::<f64>().map_err(|e| {
                io::Error::new(io::ErrorKind::InvalidData, format!("Bad pos float: {}", e))
            })?;
            neg[idx] = parts[2].parse::<f64>().map_err(|e| {
                io::Error::new(io::ErrorKind::InvalidData, format!("Bad neg float: {}", e))
            })?;
            idx += 1;
        }
        if idx != 20 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Expected 20 AA rows in entropy profile, got {}", idx),
            ));
        }
        Ok(Self { pos, neg })
    }

    /// Compute Glimmer3 entropy distance ratio `||e - pos|| / ||e - neg||` from 20 AA counts.
    #[inline]
    pub fn distance_from_counts(&self, counts: &[u32; 20]) -> f64 {
        let total: u32 = counts.iter().sum();
        if total == 0 {
            return f64::NAN;
        }
        let inv_tot = 1.0 / (total as f64);
        let mut ent = [0.0f64; 20];
        let mut h = 0.0f64;
        for (i, &c) in counts.iter().enumerate() {
            if c > 0 {
                let p = (c as f64) * inv_tot;
                let e = -p * p.ln();
                ent[i] = e;
                h += e;
            }
        }
        if h <= 0.0 {
            return f64::NAN;
        }
        let inv_h = 1.0 / h;
        let mut dp2 = 0.0f64;
        let mut dn2 = 0.0f64;
        for (i, &ent_i) in ent.iter().enumerate() {
            let ei = ent_i * inv_h;
            let dp = ei - self.pos[i];
            let dn = ei - self.neg[i];
            dp2 += dp * dp;
            dn2 += dn * dn;
        }
        if dn2 <= 0.0 {
            return f64::INFINITY;
        }
        (dp2 / dn2).sqrt()
    }

    /// Score a coding region in 2-bit `bases` (`start_0` inclusive, `coding_len` divisible by 3).
    /// When `is_forward == true`, reads codons `[start_0, start_0 + coding_len)` forward;
    /// when `is_forward == false`, reads codons in `[start_0, start_0 + coding_len)` reverse-complemented.
    /// `bases` must be padded for wrap-around if `start_0 + coding_len > seq_len`.
    pub fn score_orf(&self, bases: &[u8], low_0: usize, coding_len: usize, is_forward: bool) -> f64 {
        let mut counts = [0u32; 20];
        let n_codons = coding_len / 3;
        let mut p = low_0;
        if is_forward {
            for _ in 0..n_codons {
                let c = ((bases[p] as usize) << 4)
                    | ((bases[p + 1] as usize) << 2)
                    | (bases[p + 2] as usize);
                let aa = CODON_TO_AA[c];
                if aa < 20 {
                    counts[aa as usize] += 1;
                }
                p += 3;
            }
        } else {
            for _ in 0..n_codons {
                let c = (bases[p] << 4) | (bases[p + 1] << 2) | bases[p + 2];
                let rc = revcomp_codon_6bit(c) as usize;
                let aa = CODON_TO_AA[rc];
                if aa < 20 {
                    counts[aa as usize] += 1;
                }
                p += 3;
            }
        }
        self.distance_from_counts(&counts)
    }
}
