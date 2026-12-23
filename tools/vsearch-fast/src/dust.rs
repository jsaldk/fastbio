//! Fast DUST low-complexity masking (Morgulis et al. 2006) for --qmask/--dbmask dust.

use crate::cli::MaskMethod;
use crate::simd::DNA_2BIT_ANY;

const WINDOW_SIZE: usize = 64;
const SCORE_THRESHOLD: usize = 20; // scaled by 10 -> 2.0 * 10

/// Mask a normalized uppercase DNA sequence according to `method` (`none`, `soft`, `dust`).
/// - `none`: returns uppercase normalized sequence (unmasked)
/// - `soft`: preserves lowercase from raw input (uppercase non-masked)
/// - `dust`: applies DUST low-complexity masking (lowercase, or `'N'` if `hardmask`)
pub fn apply_mask(raw_seq: &[u8], method: MaskMethod, hardmask: bool) -> Vec<u8> {
    let n = raw_seq.len();
    match method {
        MaskMethod::None => {
            let mut out = Vec::with_capacity(n);
            crate::simd::normalize_dna_into(raw_seq, &mut out);
            out
        }
        MaskMethod::Soft => {
            let mut out = Vec::with_capacity(n);
            for &b in raw_seq {
                if b >= b'a' && b <= b'z' {
                    if hardmask {
                        out.push(b'N');
                    } else if b == b'u' {
                        out.push(b't');
                    } else {
                        out.push(b);
                    }
                } else if b == b'U' {
                    out.push(b'T');
                } else {
                    out.push(b);
                }
            }
            out
        }
        MaskMethod::Dust => {
            let mut out = Vec::with_capacity(n);
            crate::simd::normalize_dna_into(raw_seq, &mut out);
            dust_mask_inplace(&mut out, hardmask);
            out
        }
    }
}

/// Standard symmetric DUST masking over 64bp sliding windows with 3-mer triplet scoring.
pub fn dust_mask_inplace(seq: &mut [u8], hardmask: bool) {
    let n = seq.len();
    if n < 6 {
        return;
    }

    // Encode triplets (0..63) or 64 if invalid
    let n_triplets = n - 2;
    let mut triplets = vec![64u8; n_triplets];
    for i in 0..n_triplets {
        let a = DNA_2BIT_ANY[seq[i] as usize];
        let b = DNA_2BIT_ANY[seq[i + 1] as usize];
        let c = DNA_2BIT_ANY[seq[i + 2] as usize];
        if (a | b | c) < 4 {
            triplets[i] = (a << 4) | (b << 2) | c;
        }
    }

    let mut mask = vec![false; n];
    let step = WINDOW_SIZE / 2;
    let mut w_start = 0usize;
    let mut counts = [0u16; 64];

    while w_start < n {
        let w_end = (w_start + WINDOW_SIZE).min(n);
        let w_len = w_end - w_start;
        if w_len < 6 {
            break;
        }
        let max_t = w_end - 2;

        // Forward and reverse prefix scoring inside window (classic DUST wo1)
        let mut best_score_10 = 0usize;
        let mut best_start = 0usize;
        let mut best_end = 0usize;

        for s in w_start..max_t {
            counts.fill(0);
            let mut sum_pairs = 0usize;
            for t in s..max_t {
                let code = triplets[t] as usize;
                if code < 64 {
                    let c = counts[code] as usize;
                    sum_pairs += c;
                    counts[code] = (c + 1) as u16;
                }
                let l = t - s + 1;
                if l >= 4 {
                    // score = sum_pairs / l; scaled by 10 -> sum_pairs * 10 / l
                    let sc = (sum_pairs * 10) / l;
                    if sc > best_score_10 {
                        best_score_10 = sc;
                        best_start = s;
                        best_end = t + 3;
                    }
                }
            }
        }

        if best_score_10 > SCORE_THRESHOLD {
            for m in &mut mask[best_start..best_end.min(n)] {
                *m = true;
            }
        }

        if w_end == n {
            break;
        }
        w_start += step;
    }

    for (b, &m) in seq.iter_mut().zip(mask.iter()) {
        if m {
            if hardmask {
                *b = b'N';
            } else if *b >= b'A' && *b <= b'Z' {
                *b += 32;
            }
        }
    }
}
