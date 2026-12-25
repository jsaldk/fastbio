//! Clean-room Wootton & Federhen (1993) SEG low-complexity region masking.

use crate::alphabet::{AA_X, NUM_STD_AA};

/// SEG parameters matching NCBI BLAST+ default `-seg "12 2.2 2.5"`.
#[derive(Clone, Copy, Debug)]
pub struct SegParams {
    pub window: usize,
    pub locut: f64,
    pub hicut: f64,
}

impl Default for SegParams {
    fn default() -> Self {
        Self {
            window: 12,
            locut: 2.2,
            hicut: 2.5,
        }
    }
}

/// Compute Shannon entropy (bits) of standard amino acid counts in a window of length `w`.
#[inline]
fn window_entropy(counts: &[u32; NUM_STD_AA], total: u32) -> f64 {
    if total == 0 {
        return 0.0;
    }
    let inv = 1.0 / (total as f64);
    let mut h = 0.0_f64;
    for &c in counts {
        if c > 0 {
            let p = (c as f64) * inv;
            h -= p * p.log2();
        }
    }
    h
}

/// Return a masked copy of `seq` where low-complexity segments are replaced with `AA_X`.
pub fn seg_mask(seq: &[u8], params: SegParams) -> Vec<u8> {
    let n = seq.len();
    let mut masked = seq.to_vec();
    let w = params.window;
    if n < w || w == 0 {
        return masked;
    }

    let n_win = n - w + 1;
    let mut ent = vec![0.0_f64; n_win];
    let mut counts = [0u32; NUM_STD_AA];
    let mut valid = 0u32;

    for &res in seq.iter().take(w) {
        let a = res as usize;
        if a < NUM_STD_AA {
            counts[a] += 1;
            valid += 1;
        }
    }
    ent[0] = if valid * 2 >= w as u32 {
        window_entropy(&counts, valid)
    } else {
        0.0
    };

    for i in 1..n_win {
        let out_a = seq[i - 1] as usize;
        if out_a < NUM_STD_AA {
            counts[out_a] -= 1;
            valid -= 1;
        }
        let in_a = seq[i + w - 1] as usize;
        if in_a < NUM_STD_AA {
            counts[in_a] += 1;
            valid += 1;
        }
        ent[i] = if valid * 2 >= w as u32 {
            window_entropy(&counts, valid)
        } else {
            0.0
        };
    }

    // Trigger on windows with entropy <= locut, extend left/right while <= hicut
    let mut i = 0usize;
    while i < n_win {
        if ent[i] <= params.locut {
            let mut left = i;
            while left > 0 && ent[left - 1] <= params.hicut {
                left -= 1;
            }
            let mut right = i;
            while right + 1 < n_win && ent[right + 1] <= params.hicut {
                right += 1;
            }
            let mask_start = left;
            let mask_end = (right + w).min(n);
            for x in &mut masked[mask_start..mask_end] {
                *x = AA_X;
            }
            i = right + 1;
        } else {
            i += 1;
        }
    }
    masked
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::alphabet::ascii_to_aa;

    #[test]
    fn masks_homopolymer_preserves_complex() {
        let poly_a: Vec<u8> = b"AAAAAAAAAAAAAAAAAAAA".iter().map(|&c| ascii_to_aa(c)).collect();
        let m = seg_mask(&poly_a, SegParams::default());
        assert!(m.iter().all(|&b| b == AA_X));

        let complex: Vec<u8> = b"MKTLLIFVAGLVAAQAPQSTVGYWLNDRKPGHCFYWM"
            .iter()
            .map(|&c| ascii_to_aa(c))
            .collect();
        let m2 = seg_mask(&complex, SegParams::default());
        assert_eq!(m2, complex);
    }
}
