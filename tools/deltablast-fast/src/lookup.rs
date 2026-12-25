//! Compact L1-resident W=3 PSSM neighborhood word lookup table (`20^3 = 8,000` buckets,
//! 1 KB `pv` bitset, compact `u32` offsets + `u16`/`u32` entries).
//!
//! Shared identically across CPU (scalar/AVX2/AVX-512) and GPU (CUDA 13/12).

use crate::alphabet::{AA_X, NUM_STD_AA, PSSM_STRIDE};
use crate::pssm::Pssm;

pub const NUM_KMER_BUCKETS: usize = 20 * 20 * 20; // 8,000
pub const PV_WORDS: usize = 250; // 8,000 / 32 = 1 KB

#[derive(Clone, Debug)]
pub struct PssmLookup {
    pub pv: [u32; PV_WORDS],
    pub offsets: Vec<u32>, // length 8,001
    pub entries: Vec<u32>, // query positions q_pos in ascending order per bucket
    /// Compact 32 KB L1-resident direct cell table (`8,000` u32s) for single-load lookup:
    /// - `0`: empty
    /// - `1..=32768` (`bit 31 == 0`): 1 inline hit `q0 = c - 1`
    /// - `0x8000_0000 | (q1 << 15) | q0`: 2 inline hits `q0, q1`
    /// - `0xC000_0000 | (cnt << 16) | beg`: `cnt` hits in `overflow_u16[beg..beg+cnt]`
    pub cell_8000: Vec<u32>,
    pub overflow_u16: Vec<u16>,
    pub can_use_fast_cell: bool,
    /// Per query position validity flag.
    pub q_valid: Vec<u8>,
}

impl PssmLookup {
    /// Build compact W=3 neighborhood lookup table from a PSSM and optional masked query.
    pub fn build(pssm: &Pssm, masked_query: Option<&[u8]>, threshold: i32) -> Self {
        let q_len = pssm.q_len;
        let mut q_valid = vec![0u8; q_len];
        if q_len < 3 {
            return Self {
                pv: [0u32; PV_WORDS],
                offsets: vec![0u32; NUM_KMER_BUCKETS + 1],
                entries: Vec::new(),
                cell_8000: vec![0u32; NUM_KMER_BUCKETS],
                overflow_u16: Vec::new(),
                can_use_fast_cell: false,
                q_valid,
            };
        }

        let mut row_max = vec![-128i32; q_len];
        for (p, slot) in row_max.iter_mut().enumerate().take(q_len) {
            let row = &pssm.scores[p * PSSM_STRIDE..];
            let mut mx = -128i32;
            for &rv in row.iter().take(NUM_STD_AA) {
                let v = rv as i32;
                if v > mx {
                    mx = v;
                }
            }
            *slot = mx;
        }

        for p in 0..=(q_len - 3) {
            if let Some(mq) = masked_query {
                if mq[p] == AA_X || mq[p + 1] == AA_X || mq[p + 2] == AA_X {
                    continue;
                }
            }
            q_valid[p] = 1;
        }

        let mut pairs: Vec<(u16, u32)> = Vec::with_capacity(q_len * 24);
        let mut counts = vec![0u32; NUM_KMER_BUCKETS];

        for p in 0..=(q_len - 3) {
            if q_valid[p] == 0 {
                continue;
            }
            let r0 = &pssm.scores[p * PSSM_STRIDE..];
            let r1 = &pssm.scores[(p + 1) * PSSM_STRIDE..];
            let r2 = &pssm.scores[(p + 2) * PSSM_STRIDE..];
            let max12 = row_max[p + 1] + row_max[p + 2];
            let max2 = row_max[p + 2];

            if row_max[p] + max12 < threshold {
                continue;
            }
            for (a0, &r0a) in r0.iter().enumerate().take(NUM_STD_AA) {
                let s0 = r0a as i32;
                if s0 + max12 < threshold {
                    continue;
                }
                let base0 = a0 * 400;
                for (a1, &r1a) in r1.iter().enumerate().take(NUM_STD_AA) {
                    let s01 = s0 + (r1a as i32);
                    if s01 + max2 < threshold {
                        continue;
                    }
                    let base01 = base0 + a1 * 20;
                    for (a2, &r2a) in r2.iter().enumerate().take(NUM_STD_AA) {
                        if s01 + (r2a as i32) >= threshold {
                            let code = base01 + a2;
                            pairs.push((code as u16, p as u32));
                            counts[code] += 1;
                        }
                    }
                }
            }
        }

        let mut offsets = vec![0u32; NUM_KMER_BUCKETS + 1];
        let mut pv = [0u32; PV_WORDS];
        let mut acc = 0u32;
        for c in 0..NUM_KMER_BUCKETS {
            offsets[c] = acc;
            let cnt = counts[c];
            if cnt > 0 {
                pv[c >> 5] |= 1u32 << (c & 31);
                acc += cnt;
            }
        }
        offsets[NUM_KMER_BUCKETS] = acc;

        let mut entries = vec![0u32; acc as usize];
        let mut cursor = offsets[..NUM_KMER_BUCKETS].to_vec();
        for (code, q_pos) in pairs {
            let c = code as usize;
            let idx = cursor[c] as usize;
            entries[idx] = q_pos;
            cursor[c] += 1;
        }
        // Build 32 KB direct-cell table (inlines 0, 1, or 2 hits directly inside u32!)
        let mut cell_8000 = vec![0u32; NUM_KMER_BUCKETS];
        let mut overflow_u16: Vec<u16> = Vec::new();
        let mut can_use_fast_cell = q_len < 32768;
        if can_use_fast_cell {
            for c in 0..NUM_KMER_BUCKETS {
                let beg = offsets[c] as usize;
                let end = offsets[c + 1] as usize;
                let cnt = end - beg;
                match cnt {
                    0 => {}
                    1 => {
                        cell_8000[c] = entries[beg] + 1;
                    }
                    2 => {
                        let q0 = entries[beg];
                        let q1 = entries[beg + 1];
                        cell_8000[c] = 0x8000_0000u32 | (q1 << 15) | q0;
                    }
                    _ => {
                        let ov_beg = overflow_u16.len();
                        if ov_beg > 65535 || cnt > 16383 {
                            can_use_fast_cell = false;
                            break;
                        }
                        cell_8000[c] = 0xC000_0000u32 | ((cnt as u32) << 16) | (ov_beg as u32);
                        for &qp in &entries[beg..end] {
                            overflow_u16.push(qp as u16);
                        }
                    }
                }
            }
        }

        Self {
            pv,
            offsets,
            entries,
            cell_8000,
            overflow_u16,
            can_use_fast_cell,
            q_valid,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::alphabet::ascii_to_aa;
    use crate::matrix::load_matrix;

    #[test]
    fn lookup_contains_self_3mers_and_respects_threshold() {
        let mat = load_matrix("BLOSUM62", Some(11), Some(1)).unwrap();
        let q: Vec<u8> = b"WWWHHHDDD".iter().map(|&c| ascii_to_aa(c)).collect();
        let pssm = Pssm::from_matrix(&q, &mat);
        let lut = PssmLookup::build(&pssm, None, 11);
        let code_www = 17 * 400 + 17 * 20 + 17;
        assert!((lut.pv[code_www >> 5] >> (code_www & 31)) & 1 == 1);
        let slice = &lut.entries[lut.offsets[code_www] as usize..lut.offsets[code_www + 1] as usize];
        assert!(slice.contains(&0));
    }
}
