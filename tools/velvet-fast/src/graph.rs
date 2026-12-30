//! Partitioned SoA open-addressing canonical k-mer + saturating (k+1)-mer edge table.

use crate::fast_hash::FxHashMap;
use crate::kmer::{canonicalize, comp_base, kmer_mask, splitmix64};
use crate::seqio::ReadSet;
use std::sync::Mutex;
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

/// Compact SoA open-addressing shard (`counts[i] == 0 && edges[i] == 0` marks empty slot).
/// Uses 20 bytes/slot with zero struct padding, cutting RSS by >2.5x vs per-thread HashMaps.
struct FlatShard {
    keys: Vec<u64>,
    counts: Vec<u32>,
    edges: Vec<u64>,
    len: usize,
    mask: usize,
}

impl FlatShard {
    fn with_capacity(cap_pow2: usize) -> Self {
        let cap = cap_pow2.next_power_of_two().max(64);
        Self {
            keys: vec![0u64; cap],
            counts: vec![0u32; cap],
            edges: vec![0u64; cap],
            len: 0,
            mask: cap - 1,
        }
    }

    fn grow(&mut self) {
        let new_cap = (self.keys.len() << 1).max(64);
        let new_mask = new_cap - 1;
        let mut new_keys = vec![0u64; new_cap];
        let mut new_counts = vec![0u32; new_cap];
        let mut new_edges = vec![0u64; new_cap];
        for i in 0..self.keys.len() {
            if self.counts[i] == 0 && self.edges[i] == 0 {
                continue;
            }
            let k = self.keys[i];
            // Low 6 bits select the shard (`& (NUM_SHARDS - 1)`); shift right by 6
            // so bucket indices inside a shard use independent hash bits.
            let mut slot = ((splitmix64(k) >> 6) as usize) & new_mask;
            while new_counts[slot] != 0 || new_edges[slot] != 0 {
                slot = (slot + 1) & new_mask;
            }
            new_keys[slot] = k;
            new_counts[slot] = self.counts[i];
            new_edges[slot] = self.edges[i];
        }
        self.keys = new_keys;
        self.counts = new_counts;
        self.edges = new_edges;
        self.mask = new_mask;
    }

    /// `op`:
    /// - `0xFF`: `+1 count` only
    /// - `0..8`: `+1 count` and `+1 edge_cov[op]`
    /// - `0x80 | (0..8)`: `+1 edge_cov[op & 7]` only
    #[inline(always)]
    fn apply(&mut self, key: u64, op: u8) {
        if self.len * 10 >= self.keys.len() * 6 {
            self.grow();
        }
        let mut slot = ((splitmix64(key) >> 6) as usize) & self.mask;
        loop {
            let empty = self.counts[slot] == 0 && self.edges[slot] == 0;
            if empty {
                self.keys[slot] = key;
                if (op & 0x80) == 0 || op == 0xFF {
                    self.counts[slot] = 1;
                }
                if op != 0xFF {
                    let shift = ((op & 7) as usize) << 3;
                    self.edges[slot] = 1u64 << shift;
                }
                self.len += 1;
                return;
            }
            if self.keys[slot] == key {
                if (op & 0x80) == 0 || op == 0xFF {
                    self.counts[slot] = self.counts[slot].saturating_add(1);
                }
                if op != 0xFF {
                    let shift = ((op & 7) as usize) << 3;
                    let cur = ((self.edges[slot] >> shift) & 0xFF) as u8;
                    if cur < 255 {
                        self.edges[slot] += 1u64 << shift;
                    }
                }
                return;
            }
            slot = (slot + 1) & self.mask;
        }
    }

    fn drain_sorted(self) -> Vec<FlatKmer> {
        let mut out = Vec::with_capacity(self.len);
        for i in 0..self.keys.len() {
            if self.counts[i] == 0 && self.edges[i] == 0 {
                continue;
            }
            out.push(FlatKmer {
                key: self.keys[i],
                entry: KmerEntry {
                    count: self.counts[i],
                    edge_cov: self.edges[i].to_le_bytes(),
                },
            });
        }
        out.sort_unstable_by_key(|r| r.key);
        out
    }
}

#[inline(always)]
fn flush_buf(shard: &Mutex<FlatShard>, keys: &mut Vec<u64>, ops: &mut Vec<u8>) {
    let mut s = shard.lock().unwrap();
    for (&k, &op) in keys.iter().zip(ops.iter()) {
        s.apply(k, op);
    }
    keys.clear();
    ops.clear();
}

/// Deterministic parallel canonical k-mer + (k+1)-mer edge builder returning per-shard sorted Vecs.
/// Avoids a single-threaded global merge/sort and halves peak RSS in `velveth`.
pub fn build_flat_kmer_shards_cpu(
    reads: &ReadSet,
    k: u32,
    strand_specific: bool,
    threads: usize,
) -> Vec<Vec<FlatKmer>> {
    let n_reads = reads.len();
    let n_threads = threads.clamp(1, 64).min(n_reads.max(1));
    let ku = k as usize;
    let mask = kmer_mask(k);
    let shift = 2 * (k - 1);

    let est_per_shard = ((reads.valid_bases as usize / 20) / NUM_SHARDS)
        .next_power_of_two()
        .clamp(64, 1 << 18);

    if n_threads == 1 || n_reads < 1024 {
        let mut shards: Vec<FlatShard> = (0..NUM_SHARDS)
            .map(|_| FlatShard::with_capacity(est_per_shard))
            .collect();
        let mut key_bufs: Vec<Vec<u64>> = (0..NUM_SHARDS)
            .map(|_| Vec::with_capacity(1024))
            .collect();
        let mut op_bufs: Vec<Vec<u8>> = (0..NUM_SHARDS)
            .map(|_| Vec::with_capacity(1024))
            .collect();
        for ridx in 0..n_reads {
            let seq = reads.read_codes(ridx);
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
                let si = (splitmix64(key) as usize) & (NUM_SHARDS - 1);
                if valid_run > ku {
                    let c_idx = (if is_fwd { 4 } else { 0 }) + comp_base(prev_first);
                    key_bufs[si].push(key);
                    op_bufs[si].push(c_idx);
                    if key_bufs[si].len() >= 1024 {
                        let sh = &mut shards[si];
                        for (&k2, &o2) in key_bufs[si].iter().zip(op_bufs[si].iter()) {
                            sh.apply(k2, o2);
                        }
                        key_bufs[si].clear();
                        op_bufs[si].clear();
                    }
                    let p_si = (splitmix64(prev_key) as usize) & (NUM_SHARDS - 1);
                    let p_idx = (if prev_fwd { 0 } else { 4 }) + b;
                    key_bufs[p_si].push(prev_key);
                    op_bufs[p_si].push(0x80 | p_idx);
                    if key_bufs[p_si].len() >= 1024 {
                        let sh = &mut shards[p_si];
                        for (&k2, &o2) in key_bufs[p_si].iter().zip(op_bufs[p_si].iter()) {
                            sh.apply(k2, o2);
                        }
                        key_bufs[p_si].clear();
                        op_bufs[p_si].clear();
                    }
                } else {
                    key_bufs[si].push(key);
                    op_bufs[si].push(0xFF);
                    if key_bufs[si].len() >= 1024 {
                        let sh = &mut shards[si];
                        for (&k2, &o2) in key_bufs[si].iter().zip(op_bufs[si].iter()) {
                            sh.apply(k2, o2);
                        }
                        key_bufs[si].clear();
                        op_bufs[si].clear();
                    }
                }
                prev_key = key;
                prev_fwd = is_fwd;
                prev_first = (fwd >> shift) as u8 & 3;
            }
        }
        for si in 0..NUM_SHARDS {
            if !key_bufs[si].is_empty() {
                let sh = &mut shards[si];
                for (&k2, &o2) in key_bufs[si].iter().zip(op_bufs[si].iter()) {
                    sh.apply(k2, o2);
                }
            }
        }
        return shards.into_iter().map(|s| s.drain_sorted()).collect();
    }

    let shards: Vec<Mutex<FlatShard>> = (0..NUM_SHARDS)
        .map(|_| Mutex::new(FlatShard::with_capacity(est_per_shard)))
        .collect();
    let chunk = (n_reads + n_threads - 1) / n_threads;
    let codes = &reads.codes;
    let offsets = &reads.offsets;

    thread::scope(|scope| {
        for t in 0..n_threads {
            let s = t * chunk;
            if s >= n_reads {
                break;
            }
            let e = (s + chunk).min(n_reads);
            let shards_ref = &shards;
            scope.spawn(move || {
                let mut key_bufs: Vec<Vec<u64>> = (0..NUM_SHARDS)
                    .map(|_| Vec::with_capacity(1024))
                    .collect();
                let mut op_bufs: Vec<Vec<u8>> = (0..NUM_SHARDS)
                    .map(|_| Vec::with_capacity(1024))
                    .collect();

                for ridx in s..e {
                    let rs = offsets[ridx] as usize;
                    let re = offsets[ridx + 1] as usize;
                    let seq = &codes[rs..re];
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
                        let si = (splitmix64(key) as usize) & (NUM_SHARDS - 1);
                        if valid_run > ku {
                            let c_idx = (if is_fwd { 4 } else { 0 }) + comp_base(prev_first);
                            key_bufs[si].push(key);
                            op_bufs[si].push(c_idx);
                            if key_bufs[si].len() == key_bufs[si].capacity() {
                                flush_buf(&shards_ref[si], &mut key_bufs[si], &mut op_bufs[si]);
                            }
                            let p_si = (splitmix64(prev_key) as usize) & (NUM_SHARDS - 1);
                            let p_idx = (if prev_fwd { 0 } else { 4 }) + b;
                            key_bufs[p_si].push(prev_key);
                            op_bufs[p_si].push(0x80 | p_idx);
                            if key_bufs[p_si].len() == key_bufs[p_si].capacity() {
                                flush_buf(&shards_ref[p_si], &mut key_bufs[p_si], &mut op_bufs[p_si]);
                            }
                        } else {
                            key_bufs[si].push(key);
                            op_bufs[si].push(0xFF);
                            if key_bufs[si].len() == key_bufs[si].capacity() {
                                flush_buf(&shards_ref[si], &mut key_bufs[si], &mut op_bufs[si]);
                            }
                        }
                        prev_key = key;
                        prev_fwd = is_fwd;
                        prev_first = (fwd >> shift) as u8 & 3;
                    }
                }
                for si in 0..NUM_SHARDS {
                    if !key_bufs[si].is_empty() {
                        flush_buf(&shards_ref[si], &mut key_bufs[si], &mut op_bufs[si]);
                    }
                }
            });
        }
    });

    let owned: Vec<FlatShard> = shards.into_iter().map(|m| m.into_inner().unwrap()).collect();
    let mut iter = owned.into_iter();
    let n_groups = n_threads.min(NUM_SHARDS);
    let per = (NUM_SHARDS + n_groups - 1) / n_groups;
    let mut groups: Vec<Vec<FlatShard>> = Vec::with_capacity(n_groups);
    for _ in 0..n_groups {
        let g: Vec<FlatShard> = iter.by_ref().take(per).collect();
        if !g.is_empty() {
            groups.push(g);
        }
    }
    let nested: Vec<Vec<Vec<FlatKmer>>> = thread::scope(|sc| {
        let mut hs = Vec::with_capacity(groups.len());
        for g in groups {
            hs.push(sc.spawn(move || {
                g.into_iter().map(|s| s.drain_sorted()).collect::<Vec<_>>()
            }));
        }
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    nested.into_iter().flatten().collect()
}

/// Deterministic parallel canonical k-mer + (k+1)-mer edge builder returning sorted `Vec<FlatKmer>`.
pub fn build_flat_kmers_cpu(
    reads: &ReadSet,
    k: u32,
    strand_specific: bool,
    threads: usize,
) -> Vec<FlatKmer> {
    let shards = build_flat_kmer_shards_cpu(reads, k, strand_specific, threads);
    let total: usize = shards.iter().map(|v| v.len()).sum();
    let mut out = Vec::with_capacity(total);
    for mut s in shards {
        out.append(&mut s);
    }
    out.sort_unstable_by_key(|r| r.key);
    out
}

/// Deterministic parallel canonical k-mer + (k+1)-mer edge builder on CPU.
pub fn build_kmer_table_cpu(
    reads: &ReadSet,
    k: u32,
    strand_specific: bool,
    threads: usize,
) -> KmerTable {
    let flat = build_flat_kmers_cpu(reads, k, strand_specific, threads);
    KmerTable::from_flat(k, strand_specific, &flat)
}
