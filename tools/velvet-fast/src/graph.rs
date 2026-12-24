//! Lock-free partitioned canonical k-mer + saturating (k+1)-mer edge table.

use crate::fast_hash::FxHashMap;
use crate::kmer::{canonicalize, comp_base, kmer_mask, splitmix64};
use crate::seqio::ReadSet;
use std::thread;

pub const NUM_SHARDS: usize = 64;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KmerEntry {
    pub count: u32,
    /// `edge_cov[0..4]`: forward outgoing A,C,G,T counts from canonical k-mer.
    /// `edge_cov[4..8]`: reverse outgoing A,C,G,T counts from revcomp(canonical k-mer).
    pub edge_cov: [u8; 8],
}

impl KmerEntry {
    #[inline(always)]
    pub fn merge_from(&mut self, other: &KmerEntry) {
        self.count = self.count.saturating_add(other.count);
        for i in 0..8 {
            self.edge_cov[i] = self.edge_cov[i].saturating_add(other.edge_cov[i]);
        }
    }

    #[inline(always)]
    pub fn out_mask(&self, is_fwd: bool) -> u8 {
        let off = if is_fwd { 0 } else { 4 };
        let mut m = 0u8;
        for b in 0..4 {
            if self.edge_cov[off + b] > 0 {
                m |= 1u8 << b;
            }
        }
        m
    }

    #[inline(always)]
    pub fn edge_count(&self, is_fwd: bool, b: u8) -> u8 {
        let off = if is_fwd { 0 } else { 4 };
        self.edge_cov[off + (b as usize & 3)]
    }

    #[inline(always)]
    pub fn set_edge_count(&mut self, is_fwd: bool, b: u8, val: u8) {
        let off = if is_fwd { 0 } else { 4 };
        self.edge_cov[off + (b as usize & 3)] = val;
    }
}

#[derive(Clone, Debug)]
pub struct KmerTable {
    pub k: u32,
    pub strand_specific: bool,
    pub entries: FxHashMap<u64, KmerEntry>,
}

/// Fast deterministic sorted flat record used for `.vidx` persistence and GPU parity.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FlatKmer {
    pub key: u64,
    pub entry: KmerEntry,
}

impl KmerTable {
    pub fn new(k: u32, strand_specific: bool) -> Self {
        Self {
            k,
            strand_specific,
            entries: FxHashMap::default(),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn to_sorted_vec(&self) -> Vec<FlatKmer> {
        let mut v: Vec<FlatKmer> = self
            .entries
            .iter()
            .map(|(&key, &entry)| FlatKmer { key, entry })
            .collect();
        v.sort_unstable_by_key(|r| r.key);
        v
    }

    pub fn from_flat(k: u32, strand_specific: bool, recs: &[FlatKmer]) -> Self {
        let mut entries = FxHashMap::with_capacity_and_hasher(recs.len(), Default::default());
        for r in recs {
            entries.insert(r.key, r.entry);
        }
        Self {
            k,
            strand_specific,
            entries,
        }
    }

    /// Drops k-mers with `count < min_cov` and clears any incident edges pointing to them.
    pub fn drop_low_cov_kmers(&mut self, min_cov: u32) -> usize {
        if min_cov <= 1 {
            return 0;
        }
        let k = self.k;
        let mask = kmer_mask(k);
        let to_drop: Vec<u64> = self
            .entries
            .iter()
            .filter(|(_, e)| e.count < min_cov)
            .map(|(&key, _)| key)
            .collect();
        if to_drop.is_empty() {
            return 0;
        }
        for &key in &to_drop {
            if let Some(entry) = self.entries.remove(&key) {
                for is_fwd in [true, false] {
                    let off = if is_fwd { 0 } else { 4 };
                    for b in 0..4u8 {
                        if entry.edge_cov[off + b as usize] > 0 {
                            let (nkey, nfwd, back_b) =
                                crate::kmer::step_fwd(key, is_fwd, b, k, mask);
                            if let Some(ne) = self.entries.get_mut(&nkey) {
                                ne.set_edge_count(!nfwd, back_b, 0);
                            }
                        }
                    }
                }
            }
        }
        to_drop.len()
    }

    /// Removes low-count singleton/noise edges when parent node has strong support.
    pub fn prune_error_edges(&mut self, min_edge_cov: u8) {
        if min_edge_cov <= 1 {
            return;
        }
        let k = self.k;
        let mask = kmer_mask(k);
        let mut to_clear: Vec<(u64, bool, u8)> = Vec::new();
        for (&key, entry) in &self.entries {
            for is_fwd in [true, false] {
                let mut max_e = 0u8;
                let mut deg = 0u8;
                for b in 0..4u8 {
                    let c = entry.edge_count(is_fwd, b);
                    if c > 0 {
                        deg += 1;
                        if c > max_e {
                            max_e = c;
                        }
                    }
                }
                if deg >= 2 && max_e >= min_edge_cov.saturating_mul(2) {
                    for b in 0..4u8 {
                        let c = entry.edge_count(is_fwd, b);
                        if c > 0 && c < min_edge_cov {
                            to_clear.push((key, is_fwd, b));
                        }
                    }
                }
            }
        }
        for (key, is_fwd, b) in to_clear {
            if let Some(e) = self.entries.get_mut(&key) {
                e.set_edge_count(is_fwd, b, 0);
            }
            let (nkey, nfwd, back_b) = crate::kmer::step_fwd(key, is_fwd, b, k, mask);
            if let Some(ne) = self.entries.get_mut(&nkey) {
                ne.set_edge_count(!nfwd, back_b, 0);
            }
        }
    }
}

/// Thread-local hash builder using commutative saturating addition so 1t == Nt bit-for-bit.
fn build_chunk_events(
    codes: &[u8],
    offsets: &[u64],
    r_start: usize,
    r_end: usize,
    k: u32,
    strand_specific: bool,
) -> Vec<FxHashMap<u64, KmerEntry>> {
    let ku = k as usize;
    let mask = kmer_mask(k);
    let shift = 2 * (k - 1);
    let mut shards: Vec<FxHashMap<u64, KmerEntry>> =
        (0..NUM_SHARDS).map(|_| FxHashMap::default()).collect();

    for ridx in r_start..r_end {
        let s = offsets[ridx] as usize;
        let e = offsets[ridx + 1] as usize;
        let seq = &codes[s..e];
        if seq.len() < ku {
            continue;
        }
        let mut fwd = 0u64;
        let mut rc = 0u64;
        let mut valid_run = 0usize;
        let mut prev_key = 0u64;
        let mut prev_fwd = true;
        let mut prev_first = 0u8;

        for &b in seq {
            if b > 3 {
                valid_run = 0;
                fwd = 0;
                rc = 0;
                continue;
            }
            fwd = ((fwd << 2) | (b as u64)) & mask;
            rc = (rc >> 2) | ((3u64 - b as u64) << shift);
            valid_run += 1;
            if valid_run < ku {
                continue;
            }
            let (key, is_fwd) = if strand_specific {
                (fwd, true)
            } else {
                canonicalize(fwd, rc)
            };
            let shard_idx = (splitmix64(key) as usize) & (NUM_SHARDS - 1);

            if valid_run > ku {
                // Single lookup on current k-mer: increment count + reverse edge together.
                let entry = shards[shard_idx].entry(key).or_default();
                entry.count = entry.count.saturating_add(1);
                let c_off = if is_fwd { 4 } else { 0 };
                let c_idx = c_off + (comp_base(prev_first) as usize);
                entry.edge_cov[c_idx] = entry.edge_cov[c_idx].saturating_add(1);

                // Record outgoing edge from previous k-mer -> current k-mer.
                let p_shard = (splitmix64(prev_key) as usize) & (NUM_SHARDS - 1);
                let pe = shards[p_shard].entry(prev_key).or_default();
                let p_off = if prev_fwd { 0 } else { 4 };
                let p_idx = p_off + (b as usize);
                pe.edge_cov[p_idx] = pe.edge_cov[p_idx].saturating_add(1);
            } else {
                let entry = shards[shard_idx].entry(key).or_default();
                entry.count = entry.count.saturating_add(1);
            }

            prev_key = key;
            prev_fwd = is_fwd;
            prev_first = (fwd >> shift) as u8 & 3;
        }
    }
    shards
}

/// Deterministic parallel canonical k-mer + (k+1)-mer edge builder on CPU.
pub fn build_kmer_table_cpu(
    reads: &ReadSet,
    k: u32,
    strand_specific: bool,
    threads: usize,
) -> KmerTable {
    let n_reads = reads.len();
    let n_threads = threads.max(1).min(n_reads.max(1));

    if n_threads == 1 || n_reads < 1024 {
        let local_shards = build_chunk_events(&reads.codes, &reads.offsets, 0, n_reads, k, strand_specific);
        let total: usize = local_shards.iter().map(|m| m.len()).sum();
        let mut entries = FxHashMap::with_capacity_and_hasher(total, Default::default());
        for m in local_shards {
            entries.extend(m);
        }
        return KmerTable {
            k,
            strand_specific,
            entries,
        };
    }

    let chunk = (n_reads + n_threads - 1) / n_threads;
    let codes = &reads.codes;
    let offsets = &reads.offsets;

    let partial: Vec<Vec<FxHashMap<u64, KmerEntry>>> = thread::scope(|scope| {
        let mut handles = Vec::with_capacity(n_threads);
        for t in 0..n_threads {
            let s = t * chunk;
            if s >= n_reads {
                break;
            }
            let e = (s + chunk).min(n_reads);
            handles.push(scope.spawn(move || {
                build_chunk_events(codes, offsets, s, e, k, strand_specific)
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    // Merge shards deterministically in parallel by shard index.
    let mut merged_shards: Vec<FxHashMap<u64, KmerEntry>> =
        (0..NUM_SHARDS).map(|_| FxHashMap::default()).collect();
    for worker in partial {
        for (si, m) in worker.into_iter().enumerate() {
            let dst = &mut merged_shards[si];
            for (key, ent) in m {
                dst.entry(key)
                    .and_modify(|e| e.merge_from(&ent))
                    .or_insert(ent);
            }
        }
    }

    let total: usize = merged_shards.iter().map(|m| m.len()).sum();
    let mut entries = FxHashMap::with_capacity_and_hasher(total, Default::default());
    for m in merged_shards {
        entries.extend(m);
    }
    KmerTable {
        k,
        strand_specific,
        entries,
    }
}
