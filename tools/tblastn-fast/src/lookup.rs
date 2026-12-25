//! Reduced-alphabet 10-letter (`A10`) weight-6 spaced-seed CSR index with 125 KB presence bitset.
//!
//! Indexes all queries in one flat pool (`q_pool`) across 4 complementary spaced seeds
//! (`111111`, `1110111`, `11011011`, `11010111`), enabling single-pass, stateless,
//! 100% deterministic CPU SIMD and GPU seeding with >= 99.5% recall at E <= 1e-5.

use crate::alphabet::{AA_SENTINEL, ALPHABET_SIZE};

/// Number of buckets for weight-6 seeds in the 10-letter reduced alphabet (`10^6`).
pub const SEED_BUCKETS: usize = 1_000_000;
/// Number of `u32` words in the 1,000,000-bit presence bitset (125 KB).
pub const BITSET_WORDS: usize = SEED_BUCKETS.div_ceil(32);
/// Sentinel code for non-standard / masked / stop residues in the reduced alphabet.
pub const A10_INVALID: u8 = 10;

/// Compact 26-symbol AA (`ARNDCQEGHILKMFPSTWYVXBZU*-`) -> 10-letter Murphy/BLOSUM62 reduced alphabet:
///   0: A
///   1: C
///   2: D, E
///   3: F, Y, W
///   4: G
///   5: H
///   6: I, L, V, M
///   7: K, R, N, Q
///   8: P
///   9: S, T
///  10: X, B, Z, U, *, sentinel (skipped)
pub const COMPACT_TO_A10: [u8; ALPHABET_SIZE] = [
    0,           // A
    7,           // R
    7,           // N
    2,           // D
    1,           // C
    7,           // Q
    2,           // E
    4,           // G
    5,           // H
    6,           // I
    6,           // L
    7,           // K
    6,           // M
    3,           // F
    8,           // P
    9,           // S
    9,           // T
    3,           // W
    3,           // Y
    6,           // V
    A10_INVALID, // X
    A10_INVALID, // B
    A10_INVALID, // Z
    A10_INVALID, // U
    A10_INVALID, // *
    A10_INVALID, // sentinel
];

/// Four weight-6 spaced seeds (and two optional extra shapes for ultra-sensitive `-threshold < 12`).
pub const SPACED_SEEDS_4: [[u8; 6]; 4] = [
    [0, 1, 2, 3, 4, 5], // span 6: 111111
    [0, 1, 2, 4, 5, 6], // span 7: 1110111
    [0, 1, 3, 4, 6, 7], // span 8: 11011011
    [0, 1, 2, 4, 6, 8], // span 9: 111010101
];

pub const SPACED_SEEDS_6: [[u8; 6]; 6] = [
    [0, 1, 2, 3, 4, 5],
    [0, 1, 2, 4, 5, 6],
    [0, 1, 3, 4, 6, 7],
    [0, 1, 2, 4, 6, 8],
    [0, 2, 3, 5, 6, 7],
    [0, 1, 3, 5, 6, 8],
];

/// One spaced-seed CSR index over the entire query pool.
pub struct SeedTable {
    pub mask: [u8; 6],
    pub span: u32,
    /// `SEED_BUCKETS + 1` CSR offsets into `entries`.
    pub offsets: Vec<u32>,
    /// Flat query positions inside `QueryPool::concat_seq` (with leading/trailing sentinels).
    pub entries: Vec<u32>,
    /// 125 KB presence bitset (`1` iff `offsets[k] < offsets[k+1]`).
    pub bitset: Vec<u32>,
}

/// Flat packed query pool shared across CPU and GPU Stage 1 & Stage 2.
pub struct QueryPool {
    /// Concatenated unmasked query sequences bounded on both ends by `AA_SENTINEL`.
    pub concat_seq: Vec<u8>,
    /// Start offset in `concat_seq` for each `q_unit`.
    pub unit_offsets: Vec<u32>,
    /// Length of each `q_unit`.
    pub unit_lens: Vec<u32>,
    /// Maps each byte position in `concat_seq` -> `q_unit` index (or `u32::MAX` for sentinels).
    pub pos_to_unit: Vec<u32>,
    /// Per-`q_unit` ungapped raw score cutoff.
    pub unit_cutoffs: Vec<i32>,
    /// Built spaced-seed tables.
    pub seeds: Vec<SeedTable>,
}

impl QueryPool {
    pub fn build(
        unmasked: &[Vec<u8>],
        masked: &[Vec<u8>],
        unit_cutoffs: &[i32],
        masks: &[[u8; 6]],
    ) -> Self {
        let total_len: usize = unmasked.iter().map(|s| s.len() + 1).sum::<usize>() + 1;
        let mut concat_seq = Vec::with_capacity(total_len);
        let mut concat_masked = Vec::with_capacity(total_len);
        let mut pos_to_unit = Vec::with_capacity(total_len);
        let mut unit_offsets = Vec::with_capacity(unmasked.len());
        let mut unit_lens = Vec::with_capacity(unmasked.len());

        concat_seq.push(AA_SENTINEL);
        concat_masked.push(AA_SENTINEL);
        pos_to_unit.push(u32::MAX);

        for (qid, (u_seq, m_seq)) in unmasked.iter().zip(masked.iter()).enumerate() {
            unit_offsets.push(concat_seq.len() as u32);
            unit_lens.push(u_seq.len() as u32);
            concat_seq.extend_from_slice(u_seq);
            concat_seq.push(AA_SENTINEL);
            concat_masked.extend_from_slice(m_seq);
            concat_masked.push(AA_SENTINEL);
            pos_to_unit.resize(pos_to_unit.len() + u_seq.len(), qid as u32);
            pos_to_unit.push(u32::MAX);
        }

        // Convert masked query pool to 10-letter reduced alphabet once
        let q_a10: Vec<u8> = concat_masked
            .iter()
            .map(|&b| {
                if (b as usize) < ALPHABET_SIZE {
                    COMPACT_TO_A10[b as usize]
                } else {
                    A10_INVALID
                }
            })
            .collect();

        let mut counts = vec![0u32; SEED_BUCKETS];
        let mut write_ptr = vec![0u32; SEED_BUCKETS];
        let seeds = masks
            .iter()
            .map(|&mask| build_seed_table(&q_a10, mask, &mut counts, &mut write_ptr))
            .collect();

        Self {
            concat_seq,
            unit_offsets,
            unit_lens,
            pos_to_unit,
            unit_cutoffs: unit_cutoffs.to_vec(),
            seeds,
        }
    }
}

fn build_seed_table(
    q_a10: &[u8],
    mask: [u8; 6],
    counts: &mut [u32],
    write_ptr: &mut [u32],
) -> SeedTable {
    let span = (mask[5] as usize) + 1;
    let m0 = mask[0] as usize;
    let m1 = mask[1] as usize;
    let m2 = mask[2] as usize;
    let m3 = mask[3] as usize;
    let m4 = mask[4] as usize;
    let m5 = mask[5] as usize;

    counts.fill(0);
    let n = q_a10.len();
    if n >= span {
        for pos in 0..=(n - span) {
            let a0 = q_a10[pos + m0];
            let a1 = q_a10[pos + m1];
            let a2 = q_a10[pos + m2];
            let a3 = q_a10[pos + m3];
            let a4 = q_a10[pos + m4];
            let a5 = q_a10[pos + m5];
            if a0 < 10 && a1 < 10 && a2 < 10 && a3 < 10 && a4 < 10 && a5 < 10 {
                let k = (a0 as usize * 10 + a1 as usize) * 10000
                    + (a2 as usize * 10 + a3 as usize) * 100
                    + (a4 as usize * 10 + a5 as usize);
                counts[k] += 1;
            }
        }
    }

    let mut offsets = vec![0u32; SEED_BUCKETS + 1];
    let mut bitset = vec![0u32; BITSET_WORDS];
    let mut acc = 0u32;
    for k in 0..SEED_BUCKETS {
        offsets[k] = acc;
        write_ptr[k] = acc;
        let c = counts[k];
        if c > 0 {
            bitset[k >> 5] |= 1u32 << (k & 31);
            acc += c;
        }
    }
    offsets[SEED_BUCKETS] = acc;

    let mut entries = vec![0u32; acc as usize];
    if n >= span {
        for pos in 0..=(n - span) {
            let a0 = q_a10[pos + m0];
            let a1 = q_a10[pos + m1];
            let a2 = q_a10[pos + m2];
            let a3 = q_a10[pos + m3];
            let a4 = q_a10[pos + m4];
            let a5 = q_a10[pos + m5];
            if a0 < 10 && a1 < 10 && a2 < 10 && a3 < 10 && a4 < 10 && a5 < 10 {
                let k = (a0 as usize * 10 + a1 as usize) * 10000
                    + (a2 as usize * 10 + a3 as usize) * 100
                    + (a4 as usize * 10 + a5 as usize);
                let wp = &mut write_ptr[k];
                entries[*wp as usize] = pos as u32;
                *wp += 1;
            }
        }
    }

    SeedTable {
        mask,
        span: span as u32,
        offsets,
        entries,
        bitset,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::alphabet::ascii_to_aa;

    #[test]
    fn spaced_seed_table_indexes_and_sets_bitset() {
        let seq: Vec<u8> = b"MKTLLIFVAGLVAAQAPQSTVGYWLNDRKPGHCFYWM"
            .iter()
            .map(|&c| ascii_to_aa(c))
            .collect();
        let pool = QueryPool::build(std::slice::from_ref(&seq), std::slice::from_ref(&seq), &[30], &SPACED_SEEDS_4);
        assert_eq!(pool.seeds.len(), 4);
        for st in &pool.seeds {
            assert!(st.entries.len() >= 25);
            let set_bits: u32 = st.bitset.iter().map(|w| w.count_ones()).sum();
            assert!(set_bits >= 20);
        }
    }
}
