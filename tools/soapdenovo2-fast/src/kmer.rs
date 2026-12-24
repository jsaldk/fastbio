use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::Path;
use std::thread;

use crate::reads::ReadStore;
use crate::simd;

const EMPTY_KEY: u64 = u64::MAX;

#[inline]
pub fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58476d1ce4e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d049bb133111eb);
    x ^= x >> 31;
    x
}

#[inline]
pub fn base_to_2bit(b: u8) -> Option<u64> {
    match b | 0x20 {
        b'a' => Some(0),
        b'c' => Some(1),
        b'g' => Some(2),
        b't' | b'u' => Some(3),
        _ => None,
    }
}

#[inline]
pub fn bit_to_base(v: u64) -> u8 {
    match v & 3 {
        0 => b'A',
        1 => b'C',
        2 => b'G',
        _ => b'T',
    }
}

#[inline]
pub fn revcomp_u64(mut x: u64, len: usize) -> u64 {
    // Fast bitwise reverse-complement of `len` 2-bit bases
    x = !x;
    x = ((x & 0x3333_3333_3333_3333) << 2) | ((x >> 2) & 0x3333_3333_3333_3333);
    x = ((x & 0x0f0f_0f0f_0f0f_0f0f) << 4) | ((x >> 4) & 0x0f0f_0f0f_0f0f_0f0f);
    x = ((x & 0x00ff_00ff_00ff_00ff) << 8) | ((x >> 8) & 0x00ff_00ff_00ff_00ff);
    x = ((x & 0x0000_ffff_0000_ffff) << 16) | ((x >> 16) & 0x0000_ffff_0000_ffff);
    x = (x << 32) | (x >> 32);
    x >> (64 - 2 * len)
}

#[inline]
pub fn canonical_u64(x: u64, len: usize) -> u64 {
    let rc = revcomp_u64(x, len);
    x.min(rc)
}

#[inline]
pub fn kmer_mask(len: usize) -> u64 {
    if len == 32 {
        u64::MAX
    } else {
        (1u64 << (2 * len)) - 1
    }
}

pub fn revcomp_seq(seq: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(seq.len());
    for &b in seq.iter().rev() {
        let rc = match b {
            b'A' | b'a' => b'T',
            b'C' | b'c' => b'G',
            b'G' | b'g' => b'C',
            b'T' | b't' | b'U' | b'u' => b'A',
            _ => b'N',
        };
        out.push(rc);
    }
    out
}

/// Flat open-addressing hash map from canonical u64 key -> u32 value.
pub struct FlatEdgeMap {
    keys: Vec<u64>,
    vals: Vec<u32>,
    mask: usize,
    len: usize,
}

impl FlatEdgeMap {
    pub fn with_capacity(expected: usize) -> Self {
        let cap = (expected.saturating_mul(2)).max(64).next_power_of_two();
        Self {
            keys: vec![EMPTY_KEY; cap],
            vals: vec![0u32; cap],
            mask: cap - 1,
            len: 0,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    fn grow(&mut self) {
        let new_cap = self.keys.len() * 2;
        let mut new_keys = vec![EMPTY_KEY; new_cap];
        let mut new_vals = vec![0u32; new_cap];
        let new_mask = new_cap - 1;
        for i in 0..self.keys.len() {
            let k = self.keys[i];
            if k != EMPTY_KEY {
                let mut idx = (mix64(k) as usize) & new_mask;
                while new_keys[idx] != EMPTY_KEY {
                    idx = (idx + 1) & new_mask;
                }
                new_keys[idx] = k;
                new_vals[idx] = self.vals[i];
            }
        }
        self.keys = new_keys;
        self.vals = new_vals;
        self.mask = new_mask;
    }

    #[inline]
    pub fn add_count(&mut self, key: u64, delta: u32) {
        if self.len * 10 >= self.keys.len() * 7 {
            self.grow();
        }
        let mut idx = (mix64(key) as usize) & self.mask;
        loop {
            let cur = self.keys[idx];
            if cur == key {
                self.vals[idx] = self.vals[idx].saturating_add(delta);
                return;
            }
            if cur == EMPTY_KEY {
                self.keys[idx] = key;
                self.vals[idx] = delta;
                self.len += 1;
                return;
            }
            idx = (idx + 1) & self.mask;
        }
    }

    #[inline]
    pub fn insert(&mut self, key: u64, val: u32) {
        if self.len * 10 >= self.keys.len() * 7 {
            self.grow();
        }
        let mut idx = (mix64(key) as usize) & self.mask;
        loop {
            let cur = self.keys[idx];
            if cur == key {
                self.vals[idx] = val;
                return;
            }
            if cur == EMPTY_KEY {
                self.keys[idx] = key;
                self.vals[idx] = val;
                self.len += 1;
                return;
            }
            idx = (idx + 1) & self.mask;
        }
    }

    #[inline]
    pub fn get(&self, key: u64) -> Option<u32> {
        let mut idx = (mix64(key) as usize) & self.mask;
        loop {
            let cur = self.keys[idx];
            if cur == key {
                return Some(self.vals[idx]);
            }
            if cur == EMPTY_KEY {
                return None;
            }
            idx = (idx + 1) & self.mask;
        }
    }

    pub fn into_sorted_vec(self, min_count: u32) -> Vec<(u64, u32)> {
        let mut out = Vec::with_capacity(self.len);
        for i in 0..self.keys.len() {
            let k = self.keys[i];
            let v = self.vals[i];
            if k != EMPTY_KEY && v >= min_count {
                out.push((k, v));
            }
        }
        out.sort_unstable_by_key(|e| e.0);
        out
    }

    pub fn from_sorted_slice(edges: &[(u64, u32)]) -> Self {
        let mut m = Self::with_capacity(edges.len());
        for &(e, c) in edges {
            m.insert(e, c);
        }
        m
    }
}

/// Deterministic parallel CPU SIMD counting of canonical (k+1)-mers (k in 13..=31).
/// Uses partitioned sharded flat open-addressing hash tables -> zero lock contention
/// and 100% deterministic sorted (canon_edge, count) output across any thread count.
pub fn count_edges_cpu_k31(
    reads: &ReadStore,
    k: usize,
    n_threads: usize,
    min_count: u32,
) -> Vec<(u64, u32)> {
    const NUM_SHARDS: usize = 64;
    let n_reads = reads.n_reads();
    if n_reads == 0 {
        return Vec::new();
    }
    let nt = n_threads.max(1).min(n_reads);
    let chunk = (n_reads + nt - 1) / nt;

    // Phase 1: parallel SIMD extraction into thread-local shard buckets.
    // Note: if nt == 1, count directly in a single FlatEdgeMap without bucket copy.
    if nt == 1 {
        let est = (reads.bytes.len() / 2).max(1024);
        let mut map = FlatEdgeMap::with_capacity(est);
        let mut scratch = Vec::with_capacity(256);
        let mut edges = Vec::with_capacity(256);
        for i in 0..n_reads {
            edges.clear();
            simd::extract_canon_edges_u64(reads.seq(i), k, &mut scratch, &mut edges);
            for &e in &edges {
                map.add_count(e, 1);
            }
        }
        return map.into_sorted_vec(min_count);
    }

    let thread_shards: Vec<Vec<Vec<u64>>> = thread::scope(|s| {
        let mut handles = Vec::with_capacity(nt);
        for t in 0..nt {
            let start = t * chunk;
            let end = (start + chunk).min(n_reads);
            handles.push(s.spawn(move || {
                let mut shards: Vec<Vec<u64>> = (0..NUM_SHARDS)
                    .map(|_| Vec::new())
                    .collect();
                let mut scratch = Vec::with_capacity(256);
                let mut edges = Vec::with_capacity(256);
                for i in start..end {
                    edges.clear();
                    simd::extract_canon_edges_u64(reads.seq(i), k, &mut scratch, &mut edges);
                    for &e in &edges {
                        let sh = ((mix64(e)) >> 58) as usize;
                        shards[sh].push(e);
                    }
                }
                shards
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    // Phase 2: parallel shard reduction into sorted (edge, count) slices.
    let shard_results: Vec<Vec<(u64, u32)>> = thread::scope(|s| {
        let mut handles = Vec::with_capacity(nt);
        let sh_per_t = (NUM_SHARDS + nt - 1) / nt;
        let ts_ref = &thread_shards;
        for t in 0..nt {
            let sh_start = t * sh_per_t;
            let sh_end = (sh_start + sh_per_t).min(NUM_SHARDS);
            if sh_start >= sh_end {
                continue;
            }
            handles.push(s.spawn(move || {
                let mut out = Vec::new();
                for sh in sh_start..sh_end {
                    let mut total = 0usize;
                    for ts in ts_ref {
                        total += ts[sh].len();
                    }
                    if total == 0 {
                        continue;
                    }
                    let mut map = FlatEdgeMap::with_capacity((total / 3).max(64));
                    for ts in ts_ref {
                        for &e in &ts[sh] {
                            map.add_count(e, 1);
                        }
                    }
                    let part = map.into_sorted_vec(min_count);
                    out.extend_from_slice(&part);
                }
                out
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let total_edges: usize = shard_results.iter().map(|v| v.len()).sum();
    let mut all = Vec::with_capacity(total_edges);
    for v in shard_results {
        all.extend_from_slice(&v);
    }
    all.sort_unstable_by_key(|e| e.0);
    all
}

pub fn save_graph(path: &Path, k: usize, edges: &[(u64, u32)]) -> Result<(), String> {
    let f = File::create(path)
        .map_err(|e| format!("failed to create graph file '{}': {e}", path.display()))?;
    let mut w = BufWriter::new(f);
    w.write_all(b"SD2G").map_err(|e| e.to_string())?;
    w.write_all(&(k as u32).to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(&(edges.len() as u64).to_le_bytes()).map_err(|e| e.to_string())?;
    for &(e, c) in edges {
        w.write_all(&e.to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&c.to_le_bytes()).map_err(|e| e.to_string())?;
    }
    w.flush().map_err(|e| e.to_string())
}

pub fn load_graph(path: &Path) -> Result<(usize, Vec<(u64, u32)>), String> {
    let mut f = File::open(path)
        .map_err(|e| format!("failed to open graph file '{}': {e}", path.display()))?;
    let mut hdr = [0u8; 16];
    f.read_exact(&mut hdr).map_err(|e| e.to_string())?;
    if &hdr[0..4] != b"SD2G" {
        return Err(format!("invalid graph magic in '{}'", path.display()));
    }
    let k = u32::from_le_bytes(hdr[4..8].try_into().unwrap()) as usize;
    let n = u64::from_le_bytes(hdr[8..16].try_into().unwrap()) as usize;
    let mut raw = vec![0u8; n * 12];
    f.read_exact(&mut raw).map_err(|e| e.to_string())?;
    let mut edges = Vec::with_capacity(n);
    for i in 0..n {
        let off = i * 12;
        let e = u64::from_le_bytes(raw[off..off + 8].try_into().unwrap());
        let c = u32::from_le_bytes(raw[off + 8..off + 12].try_into().unwrap());
        edges.push((e, c));
    }
    Ok((k, edges))
}
