//! Fast k-mer inverted index (CSR static index for `--usearch_global` and dynamic index for clustering).
//! Supports `wordlength` 3..=15 (default 8 -> 65,536 slots, L2-resident) with per-sequence deduplication.

use crate::simd::DNA_2BIT_UPPER;
use rayon::prelude::*;

/// Extract unique k-mers from a (possibly soft-masked) DNA sequence into `out`.
/// Uses a fast stack/reusable bitset for `k <= 9` (up to 32 KB) to avoid sorting overhead!
pub struct KmerExtractor {
    k: usize,
    mask: usize,
    bitset: Vec<u64>,
    touched_words: Vec<usize>,
}

impl KmerExtractor {
    pub fn new(k: usize) -> Self {
        let num_kmers = 1usize << (2 * k);
        let bitset_len = if k <= 10 { num_kmers.div_ceil(64) } else { 0 };
        Self {
            k,
            mask: num_kmers - 1,
            bitset: vec![0u64; bitset_len],
            touched_words: Vec::with_capacity(512),
        }
    }

    #[inline]
    pub fn extract_unique(&mut self, masked_seq: &[u8], out: &mut Vec<u32>) {
        out.clear();
        let k = self.k;
        if masked_seq.len() < k {
            return;
        }
        let mask = self.mask;

        if !self.bitset.is_empty() {
            // Fast bitset deduplication (zero sort, sparse reset!)
            let mut kmer = 0usize;
            let mut valid = 0usize;
            for &b in masked_seq {
                let code = DNA_2BIT_UPPER[b as usize];
                if code < 4 {
                    kmer = ((kmer << 2) | (code as usize)) & mask;
                    valid += 1;
                    if valid >= k {
                        let w = kmer >> 6;
                        let bit = 1u64 << (kmer & 63);
                        let prev = self.bitset[w];
                        if (prev & bit) == 0 {
                            if prev == 0 {
                                self.touched_words.push(w);
                            }
                            self.bitset[w] = prev | bit;
                            out.push(kmer as u32);
                        }
                    }
                } else {
                    valid = 0;
                    kmer = 0;
                }
            }
            for &w in &self.touched_words {
                self.bitset[w] = 0;
            }
            self.touched_words.clear();
        } else {
            // Fallback for k = 11..15: collect + sort + dedup
            let mut kmer = 0usize;
            let mut valid = 0usize;
            for &b in masked_seq {
                let code = DNA_2BIT_UPPER[b as usize];
                if code < 4 {
                    kmer = ((kmer << 2) | (code as usize)) & mask;
                    valid += 1;
                    if valid >= k {
                        out.push(kmer as u32);
                    }
                } else {
                    valid = 0;
                    kmer = 0;
                }
            }
            out.sort_unstable();
            out.dedup();
        }
    }
}

/// Static Compressed Sparse Row (CSR) k-mer index built in parallel over a reference database.
pub struct CsrKmerIndex {
    pub num_targets: usize,
    pub offsets: Vec<u32>,
    pub postings: Vec<u32>,
}

impl CsrKmerIndex {
    pub fn build(masked_targets: &[Vec<u8>], k: usize) -> Self {
        let num_targets = masked_targets.len();
        let num_kmers = 1usize << (2 * k);

        // Extract unique k-mers per target in parallel
        let per_target_kmers: Vec<Vec<u32>> = masked_targets
            .par_iter()
            .map_init(
                || KmerExtractor::new(k),
                |ext, seq| {
                    let mut v = Vec::with_capacity(seq.len());
                    ext.extract_unique(seq, &mut v);
                    v
                },
            )
            .collect();

        // Count postings per k-mer
        let mut counts = vec![0u32; num_kmers];
        let mut total_postings = 0usize;
        for kmers in &per_target_kmers {
            total_postings += kmers.len();
            for &km in kmers {
                counts[km as usize] += 1;
            }
        }

        // Prefix sum for CSR offsets
        let mut offsets = vec![0u32; num_kmers + 1];
        let mut acc = 0u32;
        for i in 0..num_kmers {
            offsets[i] = acc;
            acc = acc.wrapping_add(counts[i]);
        }
        offsets[num_kmers] = acc;

        // Fill CSR postings in target_id order (preserving deterministic order!)
        let mut cursor = offsets[..num_kmers].to_vec();
        let mut postings = vec![0u32; total_postings];
        for (tid, kmers) in per_target_kmers.iter().enumerate() {
            let tid_u32 = tid as u32;
            for &km in kmers {
                let pos = cursor[km as usize] as usize;
                postings[pos] = tid_u32;
                cursor[km as usize] = (pos + 1) as u32;
            }
        }

        Self {
            num_targets,
            offsets,
            postings,
        }
    }

    #[inline]
    pub fn postings_for(&self, kmer: u32) -> &[u32] {
        let i = kmer as usize;
        let s = self.offsets[i] as usize;
        let e = self.offsets[i + 1] as usize;
        &self.postings[s..e]
    }
}

/// Reusable per-thread sparse counter scratchpad for fast k-mer voting.
pub struct VoteScratch {
    counts: Vec<u16>,
    touched: Vec<u32>,
}

impl VoteScratch {
    pub fn new(num_targets: usize) -> Self {
        Self {
            counts: vec![0u16; num_targets],
            touched: Vec::with_capacity(4096),
        }
    }

    pub fn ensure_len(&mut self, num_targets: usize) {
        if self.counts.len() < num_targets {
            self.counts.resize(num_targets, 0);
        }
    }

    /// Count shared unique k-mers against a static `CsrKmerIndex` and return candidate `(target_id, shared_count)`
    /// sorted by `(Reverse(shared_count), target_id)`, keeping up to `top_k` candidates meeting `min_matches`.
    pub fn query_csr(
        &mut self,
        index: &CsrKmerIndex,
        query_kmers: &[u32],
        min_matches: usize,
        top_k: usize,
        out_cands: &mut Vec<(u32, u16)>,
    ) {
        out_cands.clear();
        self.ensure_len(index.num_targets);
        if query_kmers.is_empty() {
            return;
        }
        let eff_min = min_matches.min(query_kmers.len()).max(1) as u16;

        for &km in query_kmers {
            let post = index.postings_for(km);
            for &tid in post {
                let c = self.counts[tid as usize];
                if c == 0 {
                    self.touched.push(tid);
                }
                self.counts[tid as usize] = c.saturating_add(1);
            }
        }

        for &tid in &self.touched {
            let c = self.counts[tid as usize];
            self.counts[tid as usize] = 0;
            if c >= eff_min {
                out_cands.push((tid, c));
            }
        }
        self.touched.clear();

        if out_cands.len() > top_k && top_k > 0 {
            out_cands.select_nth_unstable_by(top_k, |a, b| {
                b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0))
            });
            out_cands.truncate(top_k);
        }
        out_cands.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    }

    /// Count shared unique k-mers against a dynamic centroid index (for greedy clustering).
    pub fn query_dynamic(
        &mut self,
        postings: &[Vec<u32>],
        num_centroids: usize,
        query_kmers: &[u32],
        min_matches: usize,
        top_k: usize,
        out_cands: &mut Vec<(u32, u16)>,
    ) {
        out_cands.clear();
        self.ensure_len(num_centroids);
        if query_kmers.is_empty() || num_centroids == 0 {
            return;
        }
        let eff_min = min_matches.min(query_kmers.len()).max(1) as u16;

        for &km in query_kmers {
            let post = &postings[km as usize];
            for &cid in post {
                let c = self.counts[cid as usize];
                if c == 0 {
                    self.touched.push(cid);
                }
                self.counts[cid as usize] = c.saturating_add(1);
            }
        }

        for &cid in &self.touched {
            let c = self.counts[cid as usize];
            self.counts[cid as usize] = 0;
            if c >= eff_min {
                out_cands.push((cid, c));
            }
        }
        self.touched.clear();

        if out_cands.len() > top_k && top_k > 0 {
            out_cands.select_nth_unstable_by(top_k, |a, b| {
                b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0))
            });
            out_cands.truncate(top_k);
        }
        out_cands.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    }
}
