//! Parallel radix-sorted Query Spaced-Seed Index with Blocked 3-Bit Bloom Filter + CSR Table.
//!
//! Layout is flat and C-ABI compatible so both CPU C11 SIMD (`csrc/`) and GPU CUDA (`cuda/`)
//! scan target databases against the exact same deterministic query seed tables.

use crate::fasta::SeqSet;
use crate::scoring::{compute_query_bias, SeedShape, AA_CODE_MASK, AA_MASK_BIT, AA_RED_INVALID, AA_TO_RED13};

/// Exact SplitMix64 mixer shared bit-for-bit by Rust, C11, and CUDA.
#[inline]
pub fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58476d1ce4e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d049bb133111eb);
    x ^= x >> 31;
    x
}

/// C-ABI descriptor of one spaced seed shape + its bloom filter and CSR hash table offsets.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct ShapeDesc {
    pub offsets: [u8; 16],
    pub weight: u32,
    pub span: u32,
    pub bloom_off: u64,   // word offset in `bloom_words`
    pub bloom_mask: u32,  // (num_words - 1), power of 2 - 1
    pub bucket_mask: u32, // (num_buckets - 1), power of 2 - 1
    pub bucket_off: u64,  // element offset in `bucket_starts` (length = num_buckets + 1)
    pub entry_off: u64,   // element offset in `entry_keys` / `entry_vals`
    pub num_entries: u32,
    pub pad: u32,
}

/// Flattened multi-shape query seed index for a batch of queries `[q_start, q_end)`.
pub struct QuerySeedIndex {
    pub q_start: usize,
    pub q_end: usize,
    pub shapes: Vec<ShapeDesc>,
    pub bloom_words: Vec<u64>,
    pub bucket_starts: Vec<u32>,
    pub entry_keys: Vec<u64>,
    /// Packed `(local_qid: u32) << 32 | (qpos: u32)`.
    pub entry_vals: Vec<u64>,
    /// Flat query sequences for this batch (offsets are local to this slice).
    pub q_seqs: Vec<u8>,
    /// Precomputed RED13 codes aligned 1:1 with `q_seqs` (used for left-maximal filter on CPU/GPU).
    pub q_red: Vec<u8>,
    /// Per-residue Hauser 2016 composition bias aligned 1:1 with `q_seqs`.
    pub q_bias: Vec<i8>,
    pub q_offsets: Vec<u64>,
    pub q_lengths: Vec<u32>,
}

/// Cap on identical query seed postings to prevent low-complexity stalls.
const MAX_POSTINGS_PER_SEED: usize = 64;

impl QuerySeedIndex {
    /// Build a deterministic multi-shape spaced-seed index for queries `[q_start, q_end)`.
    pub fn build(
        queries: &SeqSet,
        q_start: usize,
        q_end: usize,
        shapes: &[SeedShape],
        mat32: &[i8; 32 * 32],
        comp_based_stats: bool,
        threads: usize,
    ) -> Self {
        let nq = q_end - q_start;
        // Pack local query slice contiguously (starts with sentinel byte)
        let mut q_seqs = Vec::new();
        let mut q_bias = Vec::new();
        let mut q_offsets = Vec::with_capacity(nq);
        let mut q_lengths = Vec::with_capacity(nq);
        let mut batch_letters = 0usize;
        for q in q_start..q_end {
            batch_letters += queries.lengths[q] as usize;
        }
        q_seqs.reserve(batch_letters + nq + 2);
        q_bias.reserve(batch_letters + nq + 2);
        q_seqs.push(crate::scoring::AA_SENTINEL);
        q_bias.push(0i8);
        for q in q_start..q_end {
            q_offsets.push(q_seqs.len() as u64);
            let s = queries.seq_slice(q);
            // Soft-mask seeding only (AA_MASK_BIT preserved for q_red -> 13); alignment uses
            // full residues with smooth Hauser 2016 composition bias so TM helices are preserved.
            q_seqs.extend_from_slice(s);
            let b = compute_query_bias(s, mat32, comp_based_stats);
            q_bias.extend_from_slice(&b);
            q_lengths.push(s.len() as u32);
            q_seqs.push(crate::scoring::AA_SENTINEL);
            q_bias.push(0i8);
        }

        // Precompute balanced 13-letter reduced alphabet for all batch queries once (masked -> 13).
        let mut q_red = vec![AA_RED_INVALID; q_seqs.len()];
        for (i, &b) in q_seqs.iter().enumerate() {
            if (b & AA_MASK_BIT) != 0 {
                q_red[i] = AA_RED_INVALID;
            } else {
                let aa = (b & AA_CODE_MASK) as usize;
                q_red[i] = if aa < 24 { AA_TO_RED13[aa] } else { AA_RED_INVALID };
            }
        }

        // Pick bloom word count (power of 2, ~22 bits/key -> 0.2% FP) so all shapes stay L3-resident.
        let bloom_words_per_shape = (batch_letters / 4)
            .max(2048)
            .next_power_of_two()
            .clamp(2048, 1 << 17);
        let bloom_mask = (bloom_words_per_shape - 1) as u32;
        // Pick CSR bucket count (power of 2) ~1x batch_letters (<= 4 MB/shape).
        let buckets_per_shape = (batch_letters.max(4096))
            .next_power_of_two()
            .clamp(4096, 1 << 20);
        let bucket_mask = (buckets_per_shape - 1) as u32;

        // Build each shape in parallel (completely deterministic: shapes are independent!).
        let num_shapes = shapes.len();
        let n_workers = threads.max(1).min(num_shapes.max(1));
        let built: Vec<BuiltShape> = if n_workers <= 1 {
            shapes
                .iter()
                .map(|sh| {
                    build_one_shape(
                        sh,
                        &q_red,
                        &q_offsets,
                        &q_lengths,
                        bloom_words_per_shape,
                        bloom_mask,
                        buckets_per_shape,
                        bucket_mask,
                    )
                })
                .collect()
        } else {
            std::thread::scope(|sc| {
                let handles: Vec<_> = shapes
                    .iter()
                    .map(|sh| {
                        let q_red = &q_red;
                        let q_offsets = &q_offsets;
                        let q_lengths = &q_lengths;
                        sc.spawn(move || {
                            build_one_shape(
                                sh,
                                q_red,
                                q_offsets,
                                q_lengths,
                                bloom_words_per_shape,
                                bloom_mask,
                                buckets_per_shape,
                                bucket_mask,
                            )
                        })
                    })
                    .collect();
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            })
        };

        // Concatenate all shapes into flat C-ABI buffers.
        let mut desc_out = Vec::with_capacity(num_shapes);
        let mut bloom_words = Vec::with_capacity(num_shapes * bloom_words_per_shape);
        let mut bucket_starts = Vec::with_capacity(num_shapes * (buckets_per_shape + 1));
        let total_entries: usize = built.iter().map(|x| x.3.len()).sum();
        let mut entry_keys = Vec::with_capacity(total_entries);
        let mut entry_vals = Vec::with_capacity(total_entries);

        for (mut d, bw, bs, ek, ev) in built {
            d.bloom_off = bloom_words.len() as u64;
            d.bucket_off = bucket_starts.len() as u64;
            d.entry_off = entry_keys.len() as u64;
            d.num_entries = ek.len() as u32;
            bloom_words.extend_from_slice(&bw);
            bucket_starts.extend_from_slice(&bs);
            entry_keys.extend_from_slice(&ek);
            entry_vals.extend_from_slice(&ev);
            desc_out.push(d);
        }

        QuerySeedIndex {
            q_start,
            q_end,
            shapes: desc_out,
            bloom_words,
            bucket_starts,
            entry_keys,
            entry_vals,
            q_seqs,
            q_red,
            q_bias,
            q_offsets,
            q_lengths,
        }
    }
}

type BuiltShape = (ShapeDesc, Vec<u64>, Vec<u32>, Vec<u64>, Vec<u64>);

#[allow(clippy::too_many_arguments)]
fn build_one_shape(
    sh: &SeedShape,
    q_red: &[u8],
    q_offsets: &[u64],
    q_lengths: &[u32],
    bloom_words_len: usize,
    bloom_mask: u32,
    buckets_len: usize,
    bucket_mask: u32,
) -> BuiltShape {
    let span = sh.span as usize;
    let weight = sh.weight as usize;

    // Pass 1: Extract (seed48, packed_val) pairs and count bucket occupancies.
    let mut raw_pairs: Vec<(u64, u64)> = Vec::new();
    let est: usize = q_lengths
        .iter()
        .map(|&l| (l as usize).saturating_sub(span))
        .sum();
    raw_pairs.reserve(est);

    let mut counts = vec![0u32; buckets_len];
    let mut bloom = vec![0u64; bloom_words_len];

    for (lqid, (&qoff, &qlen)) in q_offsets.iter().zip(q_lengths.iter()).enumerate() {
        let len = qlen as usize;
        if len < span {
            continue;
        }
        let base = qoff as usize;
        let lim = len - span + 1;
        for pos in 0..lim {
            let p = base + pos;
            let mut key = 0u64;
            let mut valid = true;
            let mut sym_mask = 0u32;
            for w in 0..weight {
                let c = q_red[p + sh.offsets[w] as usize];
                if c >= AA_RED_INVALID {
                    valid = false;
                    break;
                }
                sym_mask |= 1u32 << c;
                key = (key << 4) | (c as u64);
            }
            // Skip extreme low-entropy seeds (<= 2 distinct reduced letters across the whole seed)
            if !valid || sym_mask.count_ones() <= 2 {
                continue;
            }
            let h = mix64(key);
            let b = ((h >> 18) as u32 & bucket_mask) as usize;
            counts[b] += 1;
            let val = ((lqid as u64) << 32) | (pos as u64);
            raw_pairs.push((key, val));
        }
    }

    // Prefix sum bucket counts -> CSR offsets.
    let mut bucket_starts = vec![0u32; buckets_len + 1];
    let mut acc = 0u32;
    for b in 0..buckets_len {
        bucket_starts[b] = acc;
        acc += counts[b];
    }
    bucket_starts[buckets_len] = acc;

    // Pass 2: Counting-scatter into CSR arrays (single O(N) radix pass!).
    let mut cursor = bucket_starts[..buckets_len].to_vec();
    let total = raw_pairs.len();
    let mut tmp_keys = vec![0u64; total];
    let mut tmp_vals = vec![0u64; total];
    for &(key, val) in &raw_pairs {
        let h = mix64(key);
        let b = ((h >> 18) as u32 & bucket_mask) as usize;
        let dst = cursor[b] as usize;
        cursor[b] += 1;
        tmp_keys[dst] = key;
        tmp_vals[dst] = val;
    }

    // Pass 3: Cap over-abundant identical seeds per bucket (deterministic) and populate bloom.
    let mut final_starts = vec![0u32; buckets_len + 1];
    let mut final_keys = Vec::with_capacity(total);
    let mut final_vals = Vec::with_capacity(total);

    for b in 0..buckets_len {
        final_starts[b] = final_keys.len() as u32;
        let lo = bucket_starts[b] as usize;
        let hi = bucket_starts[b + 1] as usize;
        if lo == hi {
            continue;
        }
        let len = hi - lo;
        if len <= 1 {
            let key = tmp_keys[lo];
            let h = mix64(key);
            let w = ((h >> 39) as u32 & bloom_mask) as usize;
            let mask = (1u64 << (h & 63))
                | (1u64 << ((h >> 6) & 63))
                | (1u64 << ((h >> 12) & 63));
            bloom[w] |= mask;
            final_keys.push(key);
            final_vals.push(tmp_vals[lo]);
        } else {
            // Sort small bucket by (key, val) so identical keys are contiguous & canonical.
            let mut items: Vec<(u64, u64)> = (lo..hi).map(|i| (tmp_keys[i], tmp_vals[i])).collect();
            items.sort_unstable();
            let mut i = 0;
            while i < items.len() {
                let k = items[i].0;
                let mut j = i + 1;
                while j < items.len() && items[j].0 == k {
                    j += 1;
                }
                let run = j - i;
                if run <= MAX_POSTINGS_PER_SEED {
                    let h = mix64(k);
                    let w = ((h >> 39) as u32 & bloom_mask) as usize;
                    let mask = (1u64 << (h & 63))
                        | (1u64 << ((h >> 6) & 63))
                        | (1u64 << ((h >> 12) & 63));
                    bloom[w] |= mask;
                    for &(kk, vv) in &items[i..j] {
                        final_keys.push(kk);
                        final_vals.push(vv);
                    }
                }
                i = j;
            }
        }
    }
    final_starts[buckets_len] = final_keys.len() as u32;

    let desc = ShapeDesc {
        offsets: sh.offsets,
        weight: sh.weight as u32,
        span: sh.span as u32,
        bloom_off: 0,
        bloom_mask,
        bucket_mask,
        bucket_off: 0,
        entry_off: 0,
        num_entries: final_keys.len() as u32,
        pad: 0,
    };
    (desc, bloom, final_starts, final_keys, final_vals)
}
