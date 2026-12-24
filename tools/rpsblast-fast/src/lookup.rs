//! Parallel chunked 3-mer neighborhood lookup table over all concatenated RPS profiles.
//!
//! Chunks profiles into disjoint slices of <= 4000 columns whenever possible so a
//! 4096-entry diagonal ring buffer fits entirely in CPU L1d (16 KB) and GPU L2
//! with mathematically zero diagonal collisions for any query length (window_size <= 95).

use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use crate::alphabet::{AA_SIZE, STD_AA};
use crate::rpsdb::RpsDb;

pub const LUT_SIZE: usize = 32768; // 32^3 (5 bits per NCBIstdaa residue)
pub const MAX_CHUNK_COLS: usize = 4000; // <= 4096 - 96 -> zero collisions in 4096-entry ring
pub const DIAG_RING_SIZE: usize = 4096;

#[derive(Clone, Debug)]
pub struct ChunkLookup {
    pub col_start: u32,
    pub col_end: u32,
    pub prof_start_idx: usize,
    pub prof_end_idx: usize,
    pub ring_safe: bool, // true iff (col_end - col_start) <= 4000
    /// CSR offsets `[LUT_SIZE + 1]` into `hits` / `hits_local_u16`.
    pub offsets: Vec<u32>,
    /// Global concatenated column offsets (3-mer end position `c + 2`), sorted ascending per k-mer.
    pub hits: Vec<u32>,
    /// Compact chunk-local column offsets (`db_pos - col_start`) when `ring_safe` (half L2 bandwidth!).
    pub hits_local_u16: Vec<u16>,
}

#[derive(Clone, Debug)]
pub struct RpsLookupIndex {
    pub threshold_raw: i32,
    pub chunks: Vec<ChunkLookup>,
    /// Flattened GPU-ready arrays (built on demand if GPU is used).
    pub all_ring_safe: bool,
}

impl RpsLookupIndex {
    /// Build chunked 3-mer neighborhood lookup tables in parallel across chunks.
    pub fn build(db: &RpsDb, threshold_bits: f64, num_threads: usize) -> Self {
        let threshold_raw = (threshold_bits * db.scale_factor).floor() as i32;
        let n_profs = db.profiles.len();

        // Partition profiles into contiguous chunks of <= MAX_CHUNK_COLS columns.
        let mut ranges: Vec<(usize, usize, u32, u32, bool)> = Vec::new();
        let mut p = 0usize;
        while p < n_profs {
            let c_start = db.prof_offsets[p];
            let mut p_end = p + 1;
            while p_end < n_profs {
                let next_end = db.prof_offsets[p_end + 1];
                if (next_end - c_start) as usize <= MAX_CHUNK_COLS {
                    p_end += 1;
                } else {
                    break;
                }
            }
            let c_end = db.prof_offsets[p_end];
            let ring_safe = (c_end - c_start) as usize <= MAX_CHUNK_COLS;
            ranges.push((p, p_end, c_start, c_end, ring_safe));
            p = p_end;
        }

        let n_chunks = ranges.len();
        let workers = num_threads.max(1).min(n_chunks.max(1));
        let slots: Vec<std::sync::Mutex<Option<ChunkLookup>>> =
            (0..n_chunks).map(|_| std::sync::Mutex::new(None)).collect();
        let next_idx = AtomicUsize::new(0);

        thread::scope(|s| {
            for _ in 0..workers {
                let ranges_ref = &ranges;
                let slots_ref = &slots;
                let counter = &next_idx;
                s.spawn(move || loop {
                    let ci = counter.fetch_add(1, Ordering::Relaxed);
                    if ci >= ranges_ref.len() {
                        break;
                    }
                    let (ps, pe, cs, ce, ring_safe) = ranges_ref[ci];
                    let chunk = build_one_chunk(db, ps, pe, cs, ce, ring_safe, threshold_raw);
                    *slots_ref[ci].lock().unwrap() = Some(chunk);
                });
            }
        });

        let mut chunks = Vec::with_capacity(n_chunks);
        let mut all_ring_safe = true;
        for slot in slots {
            let c = slot.into_inner().unwrap().unwrap();
            if !c.ring_safe {
                all_ring_safe = false;
            }
            chunks.push(c);
        }

        Self {
            threshold_raw,
            chunks,
            all_ring_safe,
        }
    }

    /// Flatten all chunk CSRs into contiguous arrays for GPU upload (`uint16_t` chunk-local hits!).
    pub fn flatten_for_gpu(&self) -> (Vec<u32>, Vec<u32>, Vec<u32>, Vec<u16>) {
        let nc = self.chunks.len();
        let mut col_starts = Vec::with_capacity(nc);
        let mut col_ends = Vec::with_capacity(nc);
        let mut flat_offsets = Vec::with_capacity(nc * (LUT_SIZE + 1));
        let total_hits: usize = self.chunks.iter().map(|c| c.hits_local_u16.len()).sum();
        let mut flat_hits = Vec::with_capacity(total_hits);

        let mut hit_base = 0u32;
        for c in &self.chunks {
            col_starts.push(c.col_start);
            col_ends.push(c.col_end);
            for &o in &c.offsets {
                flat_offsets.push(hit_base + o);
            }
            flat_hits.extend_from_slice(&c.hits_local_u16);
            hit_base += c.hits_local_u16.len() as u32;
        }
        (col_starts, col_ends, flat_offsets, flat_hits)
    }
}

fn build_one_chunk(
    db: &RpsDb,
    prof_start_idx: usize,
    prof_end_idx: usize,
    col_start: u32,
    col_end: u32,
    ring_safe: bool,
    thresh: i32,
) -> ChunkLookup {
    // Pass 1: collect (kmer_key, db_pos) pairs in ascending db_pos order -> deterministic!
    let mut counts = vec![0u32; LUT_SIZE];
    let mut pairs: Vec<(u16, u32)> = Vec::with_capacity(((col_end - col_start) as usize) * 32);

    for pid in prof_start_idx..prof_end_idx {
        let base = db.prof_offsets[pid] as usize;
        let len = db.profiles[pid].len;
        if len < 3 {
            continue;
        }
        for c in 0..=len - 3 {
            let col0 = &db.pssm[(base + c) * AA_SIZE..(base + c + 1) * AA_SIZE];
            let col1 = &db.pssm[(base + c + 1) * AA_SIZE..(base + c + 2) * AA_SIZE];
            let col2 = &db.pssm[(base + c + 2) * AA_SIZE..(base + c + 3) * AA_SIZE];

            let mut max1 = i32::MIN / 4;
            let mut max2 = i32::MIN / 4;
            for &a in &STD_AA {
                max1 = max1.max(col1[a as usize]);
                max2 = max2.max(col2[a as usize]);
            }
            let min_s0 = thresh - max1 - max2;
            let db_pos = (base + c + 2) as u32;

            for &a0 in &STD_AA {
                let s0 = col0[a0 as usize];
                if s0 < min_s0 {
                    continue;
                }
                let min_s1 = thresh - s0 - max2;
                let k0 = (a0 as u16) << 10;
                for &a1 in &STD_AA {
                    let s1 = col1[a1 as usize];
                    if s1 < min_s1 {
                        continue;
                    }
                    let need2 = thresh - s0 - s1;
                    let k01 = k0 | ((a1 as u16) << 5);
                    for &a2 in &STD_AA {
                        if col2[a2 as usize] >= need2 {
                            let key = k01 | (a2 as u16);
                            counts[key as usize] += 1;
                            pairs.push((key, db_pos));
                        }
                    }
                }
            }
        }
    }

    // Pass 2: scatter into CSR (preserves ascending db_pos order per k-mer!)
    let mut offsets = vec![0u32; LUT_SIZE + 1];
    let mut sum = 0u32;
    for k in 0..LUT_SIZE {
        offsets[k] = sum;
        sum += counts[k];
    }
    offsets[LUT_SIZE] = sum;

    let mut cursor = offsets[..LUT_SIZE].to_vec();
    let mut hits = vec![0u32; sum as usize];
    for (key, db_pos) in pairs {
        let idx = cursor[key as usize] as usize;
        hits[idx] = db_pos;
        cursor[key as usize] += 1;
    }
    let hits_local_u16 = if ring_safe {
        hits.iter().map(|&p| (p - col_start) as u16).collect()
    } else {
        Vec::new()
    };

    ChunkLookup {
        col_start,
        col_end,
        prof_start_idx,
        prof_end_idx,
        ring_safe,
        offsets,
        hits,
        hits_local_u16,
    }
}
