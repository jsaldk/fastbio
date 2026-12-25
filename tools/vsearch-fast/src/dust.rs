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
                if b.is_ascii_lowercase() {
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

/// Reusable scratch buffers for DUST masking to avoid per-sequence heap allocations.
pub struct DustWorkspace {
    triplets: Vec<u8>,
    mask: Vec<bool>,
}

impl DustWorkspace {
    pub fn new() -> Self {
        Self {
            triplets: Vec::with_capacity(512),
            mask: Vec::with_capacity(512),
        }
    }

    /// Mask an already-normalized uppercase DNA sequence in place.
    pub fn mask_normalized_inplace(&mut self, seq: &mut [u8], hardmask: bool) {
        dust_mask_inplace_with_ws(seq, hardmask, &mut self.triplets, &mut self.mask);
    }

    /// Mask a raw DNA sequence into `out`, reusing `out`'s allocation.
    pub fn apply_mask_into(
        &mut self,
        raw_seq: &[u8],
        method: MaskMethod,
        hardmask: bool,
        out: &mut Vec<u8>,
    ) {
        match method {
            MaskMethod::None => {
                crate::simd::normalize_dna_into(raw_seq, out);
            }
            MaskMethod::Soft => {
                out.clear();
                out.reserve(raw_seq.len());
                for &b in raw_seq {
                    if b.is_ascii_lowercase() {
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
            }
            MaskMethod::Dust => {
                crate::simd::normalize_dna_into(raw_seq, out);
                dust_mask_inplace_with_ws(out, hardmask, &mut self.triplets, &mut self.mask);
            }
        }
    }
}

/// Standard symmetric DUST masking over 64bp sliding windows with 3-mer triplet scoring.
pub fn dust_mask_inplace(seq: &mut [u8], hardmask: bool) {
    let mut triplets = Vec::with_capacity(seq.len());
    let mut mask = Vec::with_capacity(seq.len());
    dust_mask_inplace_with_ws(seq, hardmask, &mut triplets, &mut mask);
}

fn dust_mask_inplace_with_ws(
    seq: &mut [u8],
    hardmask: bool,
    triplets: &mut Vec<u8>,
    mask: &mut Vec<bool>,
) {
    let n = seq.len();
    if n < 6 {
        return;
    }

    // Encode triplets (0..63) or 64 if invalid
    let n_triplets = n - 2;
    triplets.clear();
    triplets.reserve(n_triplets);
    for i in 0..n_triplets {
        let a = DNA_2BIT_ANY[seq[i] as usize];
        let b = DNA_2BIT_ANY[seq[i + 1] as usize];
        let c = DNA_2BIT_ANY[seq[i + 2] as usize];
        triplets.push(if (a | b | c) < 4 {
            (a << 4) | (b << 2) | c
        } else {
            64u8
        });
    }

    mask.clear();
    mask.resize(n, false);
    let step = WINDOW_SIZE / 2;
    let mut w_start = 0usize;
    let mut counts = [0u16; 64];
    let mut win_counts = [0u16; 64];

    while w_start < n {
        let w_end = (w_start + WINDOW_SIZE).min(n);
        let w_len = w_end - w_start;
        if w_len < 6 {
            break;
        }
        let max_t = w_end - 2;

        // O(w_len) exact upper bound: count triplet frequencies and total duplicate pairs in window.
        win_counts.fill(0);
        let mut rem_pairs = 0usize;
        for &raw_code in &triplets[w_start..max_t] {
            let code = raw_code as usize;
            if code < 64 {
                let c = win_counts[code] as usize;
                rem_pairs += c;
                win_counts[code] = (c + 1) as u16;
            }
        }

        // Forward prefix scoring inside window (classic DUST wo1) with exact rem_pairs pruning:
        // Since l=4 has max score 15 <= 20 and l=5 has max score 20 <= 20, any winning sub-interval
        // requires l >= 6 and sum_pairs * 10 >= (best_score_10 + 1) * l.
        // Thus l <= (rem_pairs * 10) / best_step, and if l_max < 6 no s' >= s can ever win.
        let mut best_score_10 = SCORE_THRESHOLD;
        let mut best_step = best_score_10 + 1;
        let mut best_start = 0usize;
        let mut best_end = 0usize;

        for s in w_start..max_t {
            let max_l = (rem_pairs * 10) / best_step;
            if max_l < 6 {
                break;
            }
            let slice_full = &triplets[s..max_t];
            let end_lim = slice_full.len().min(max_l);
            if end_lim < 6 {
                break;
            }
            let slice = &slice_full[..end_lim];

            let mut sum_pairs_10 = 0usize;
            let mut thresh = best_step * 6;
            for (offset, &raw_code) in slice.iter().enumerate() {
                let code = raw_code as usize;
                if code < 64 {
                    let c = counts[code] as usize;
                    sum_pairs_10 += c * 10;
                    counts[code] = (c + 1) as u16;
                }
                let l = offset + 1;
                if l >= 6 {
                    if sum_pairs_10 >= thresh {
                        let new_score = sum_pairs_10 / l;
                        best_score_10 = new_score;
                        best_step = new_score + 1;
                        best_start = s;
                        best_end = s + offset + 3;
                        thresh = best_step * l;
                    }
                    thresh += best_step;
                }
            }

            // Sparse-reset only touched entries in `counts`.
            for &raw_code in slice {
                let code = raw_code as usize;
                if code < 64 {
                    counts[code] = 0;
                }
            }

            // Update exact remaining pair count for s + 1..max_t.
            let leaving = triplets[s] as usize;
            if leaving < 64 {
                let c = win_counts[leaving] as usize - 1;
                win_counts[leaving] = c as u16;
                rem_pairs -= c;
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
