//! Pass 1 (`-mk_counts`) canonical n-mer frequency table generator, exact percentile
//! threshold calculator, and interoperable NCBI BLAST+ `ascii` / `binary` counts I/O.
//!
//! Reference: A. Morgulis, E.M. Gertz, A.A. Schaffer & R. Agarwala,
//! "WindowMasker: window-based masker for sequenced genomes",
//! Bioinformatics 22(2):134-141 (2006).

use crate::cli::SFormat;
use crate::fasta::FastaArena;
use crate::simd::{self, SimdLevel};
use std::io::{self, Write};

/// Complete in-memory representation of a WindowMasker unit counts table.
#[derive(Clone, Debug)]
pub struct UnitCounts {
    pub unit_len: u32,
    pub t_low: u32,
    pub t_extend: u32,
    pub t_threshold: u32,
    pub t_high: u32,
    pub meta: Option<String>,
    /// Sorted ascending `(canonical_code, clamped_count)` pairs.
    pub entries: Vec<(u32, u32)>,
    /// Optional 501-bin ecode histogram (`hist[1..=500]`) and total distinct ecodes
    /// (populated by `-mk_counts` for exact NCBI BLAST+ `ascii` comment trailer).
    pub ecodes: Option<u64>,
    pub hist_501: Option<[u64; 501]>,
    pub store_low: u32,
}

/// Select genome unit length `L` in `1..=16` such that `G / 4^L < 5` (equivalently `G < 5 * 4^L`).
#[inline]
pub fn select_unit_len(genome_size: u64) -> u32 {
    let mut l = 1u32;
    while l < 16 {
        let cap = 5u64.saturating_mul(1u64 << (2 * l));
        if genome_size < cap {
            return l;
        }
        l += 1;
    }
    16
}

/// O(1) reverse-complement of a 2-bit packed DNA unit of length `unit_len` (`1..=16`).
#[inline(always)]
pub fn revcomp_code(mut x: u32, unit_len: u32) -> u32 {
    x = ((x & 0x3333_3333) << 2) | ((x >> 2) & 0x3333_3333);
    x = ((x & 0x0F0F_0F0F) << 4) | ((x >> 4) & 0x0F0F_0F0F);
    x = ((x & 0x00FF_00FF) << 8) | ((x >> 8) & 0x00FF_00FF);
    x = x.rotate_right(16);
    (!x) >> (32 - 2 * unit_len)
}

/// Compute exact 90%, 99%, 99.5%, and 99.8% ecode percentile thresholds from `hist[1..=500]`.
pub fn compute_thresholds_from_hist(hist: &[u64; 501], ecodes: u64) -> (u32, u32, u32, u32) {
    if ecodes == 0 {
        return (1, 1, 1, 1);
    }
    let mut t_low = 0u32;
    let mut t_extend = 0u32;
    let mut t_threshold = 0u32;
    let mut t_high = 0u32;
    let mut cum = 0u64;
    let inv = 100.0f64 / (ecodes as f64);
    for (i, &h_val) in hist.iter().enumerate().skip(1) {
        cum += h_val;
        let pct = (cum as f64) * inv;
        if t_low == 0 && pct >= 90.0 {
            t_low = i as u32;
        }
        if t_extend == 0 && pct >= 99.0 {
            t_extend = i as u32;
        }
        if t_threshold == 0 && pct >= 99.5 {
            t_threshold = i as u32;
        }
        if t_high == 0 && pct >= 99.8 {
            t_high = i as u32;
            break;
        }
    }
    if t_low == 0 {
        t_low = 500;
    }
    if t_extend == 0 {
        t_extend = 500;
    }
    if t_threshold == 0 {
        t_threshold = 500;
    }
    if t_high == 0 {
        t_high = 500;
    }
    (t_low, t_extend, t_threshold, t_high)
}

/// Build `UnitCounts` on CPU using C11 SIMD canonical n-mer extraction + L2-resident
/// radix-partitioned parallel counting.
pub fn mk_counts_cpu(
    arena: &FastaArena,
    unit_len: u32,
    user_t_low: Option<u32>,
    user_t_high: Option<u32>,
    meta: Option<String>,
    threads: usize,
    simd_level: SimdLevel,
) -> UnitCounts {
    let eff_threads = threads.max(1);
    if unit_len <= 10 && user_t_high.unwrap_or(500) <= 60_000 {
        mk_counts_direct_small(
            arena,
            unit_len,
            user_t_low,
            user_t_high,
            meta,
            eff_threads,
            simd_level,
        )
    } else if unit_len <= 13 && user_t_high.unwrap_or(500) <= 60_000 {
        mk_counts_radix_u16_offsets(
            arena,
            unit_len,
            user_t_low,
            user_t_high,
            meta,
            eff_threads,
            simd_level,
        )
    } else if unit_len == 14 && user_t_high.unwrap_or(500) <= 60_000 {
        mk_counts_radix_u16(
            arena,
            unit_len,
            user_t_low,
            user_t_high,
            meta,
            eff_threads,
            simd_level,
        )
    } else {
        mk_counts_radix_sort(
            arena,
            unit_len,
            user_t_low,
            user_t_high,
            meta,
            eff_threads,
            simd_level,
        )
    }
}

/// Partition sequences into balanced `(seq_idx, sub_start, sub_end)` slices (each slice
/// has overlap `unit_len - 1` so no n-mer is dropped or double-counted).
fn build_sequence_chunks(arena: &FastaArena, unit_len: u32, n_parts: usize) -> Vec<(usize, usize, usize)> {
    let total_bp = arena.total_residues();
    if total_bp == 0 || arena.is_empty() {
        return Vec::new();
    }
    let ul = unit_len as usize;
    let target = (total_bp / n_parts.max(1)).max(65_536);
    let mut chunks = Vec::new();
    for idx in 0..arena.len() {
        let len = arena.seq_lens[idx] as usize;
        if len < ul {
            continue;
        }
        if len <= target {
            chunks.push((idx, 0, len));
        } else {
            // Split into non-overlapping start positions [pos, end_pos) with `ul - 1` right halo.
            let mut pos = 0usize;
            while pos + ul <= len {
                let end_start = (pos + target).min(len - ul + 1);
                let slice_end = (end_start - 1 + ul).min(len);
                chunks.push((idx, pos, slice_end));
                pos = end_start;
            }
        }
    }
    chunks
}

/// Direct flat `[u16; 4^L]` path for `L <= 10` (<= 2 MiB table — fits in L2/L3 cache).
fn mk_counts_direct_small(
    arena: &FastaArena,
    unit_len: u32,
    user_t_low: Option<u32>,
    user_t_high: Option<u32>,
    meta: Option<String>,
    threads: usize,
    simd_level: SimdLevel,
) -> UnitCounts {
    let table_size = 1usize << (2 * unit_len);
    let total_bp = arena.total_residues();
    let n_workers = threads.min((total_bp / 1_000_000).max(1));
    let chunks = build_sequence_chunks(arena, unit_len, n_workers * 4);

    let counts: Vec<u16> = if n_workers <= 1 || chunks.len() <= 1 {
        let mut cnt = vec![0u16; table_size];
        let mut dna_buf = Vec::new();
        let mut canon_buf = Vec::new();
        for &(sidx, st, en) in &chunks {
            count_slice_direct(
                &arena.seq(sidx)[st..en],
                unit_len,
                simd_level,
                &mut dna_buf,
                &mut canon_buf,
                &mut cnt,
            );
        }
        cnt
    } else {
        let next_chunk = std::sync::atomic::AtomicUsize::new(0);
        let mut per_worker: Vec<Vec<u16>> = vec![Vec::new(); n_workers];
        std::thread::scope(|s| {
            for slot in &mut per_worker {
                let nc = &next_chunk;
                let ch = &chunks;
                s.spawn(move || {
                    let mut cnt = vec![0u16; table_size];
                    let mut dna_buf = Vec::new();
                    let mut canon_buf = Vec::new();
                    loop {
                        let cid = nc.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if cid >= ch.len() {
                            break;
                        }
                        let (sidx, st, en) = ch[cid];
                        count_slice_direct(
                            &arena.seq(sidx)[st..en],
                            unit_len,
                            simd_level,
                            &mut dna_buf,
                            &mut canon_buf,
                            &mut cnt,
                        );
                    }
                    *slot = cnt;
                });
            }
        });
        let mut merged = per_worker.swap_remove(0);
        for other in &per_worker {
            for (dst, &src) in merged.iter_mut().zip(other.iter()) {
                *dst = dst.saturating_add(src);
            }
        }
        merged
    };

    let mut hist = [0u64; 501];
    let mut ecodes = 0u64;
    for (code, &raw) in counts.iter().enumerate() {
        if raw == 0 {
            continue;
        }
        let c = code as u32;
        let is_pal = c == revcomp_code(c, unit_len);
        let cnt = if is_pal { (raw as u32) * 2 } else { raw as u32 };
        let w = if is_pal { 1u64 } else { 2u64 };
        ecodes += w;
        let bin = (cnt as usize).min(500);
        hist[bin] += w;
    }

    let (t_low, t_extend, t_threshold, t_high) = compute_thresholds_from_hist(&hist, ecodes);
    let store_low = user_t_low.unwrap_or(t_low);
    let store_high = user_t_high.unwrap_or(t_high);

    let mut entries = Vec::new();
    for (code, &raw) in counts.iter().enumerate() {
        if raw == 0 {
            continue;
        }
        let c = code as u32;
        let cnt = if c == revcomp_code(c, unit_len) {
            (raw as u32) * 2
        } else {
            raw as u32
        };
        if cnt >= store_low {
            entries.push((c, cnt.min(store_high)));
        }
    }

    UnitCounts {
        unit_len,
        t_low,
        t_extend,
        t_threshold,
        t_high,
        meta,
        entries,
        ecodes: Some(ecodes),
        hist_501: Some(hist),
        store_low,
    }
}

fn rolling_canon_direct(run: &[u8], unit_len: u32, cnt: &mut [u16]) {
    let ul = unit_len as usize;
    if run.len() < ul {
        return;
    }
    let mask = if unit_len == 16 {
        u32::MAX
    } else {
        (1u32 << (2 * unit_len)) - 1
    };
    let shift = 2 * (unit_len - 1);
    let mut u = 0u32;
    let mut rc = 0u32;
    for i in 0..(ul - 1) {
        let b = unsafe { *run.get_unchecked(i) } as u32;
        u = ((u << 2) | b) & mask;
        rc = (rc >> 2) | ((b ^ 3) << shift);
    }
    for i in (ul - 1)..run.len() {
        let b = unsafe { *run.get_unchecked(i) } as u32;
        u = ((u << 2) | b) & mask;
        rc = (rc >> 2) | ((b ^ 3) << shift);
        let c = if u < rc { u } else { rc };
        let slot = unsafe { cnt.get_unchecked_mut(c as usize) };
        *slot = slot.saturating_add(1);
    }
}

fn count_slice_direct(
    seq: &[u8],
    unit_len: u32,
    simd_level: SimdLevel,
    dna_buf: &mut Vec<u8>,
    _canon_buf: &mut Vec<u32>,
    cnt: &mut [u16],
) {
    let ul = unit_len as usize;
    if seq.len() < ul {
        return;
    }
    const STEP: usize = 32_768;
    let mut pos = 0usize;
    while pos + ul <= seq.len() {
        let end = (pos + STEP + ul - 1).min(seq.len());
        let sub = &seq[pos..end];
        dna_buf.resize(sub.len(), 0);
        let has_bad = simd::encode_dna_strict(sub, dna_buf, simd_level);
        if !has_bad {
            rolling_canon_direct(dna_buf, unit_len, cnt);
        } else {
            let mut i = 0usize;
            while i < dna_buf.len() {
                while i < dna_buf.len() && dna_buf[i] == 4 {
                    i += 1;
                }
                let rs = i;
                while i < dna_buf.len() && dna_buf[i] != 4 {
                    i += 1;
                }
                if i - rs >= ul {
                    rolling_canon_direct(&dna_buf[rs..i], unit_len, cnt);
                }
            }
        }
        if end == seq.len() {
            break;
        }
        pos += STEP;
    }
}

#[inline]
fn rolling_canon_scatter_u16(
    run: &[u8],
    unit_len: u32,
    low_bits: u32,
    low_mask: u32,
    buckets: &mut [Vec<u16>],
) {
    let ul = unit_len as usize;
    if run.len() < ul {
        return;
    }
    let mask = if unit_len == 16 {
        u32::MAX
    } else {
        (1u32 << (2 * unit_len)) - 1
    };
    let shift = 2 * (unit_len - 1);
    let mut u = 0u32;
    let mut rc = 0u32;
    for i in 0..(ul - 1) {
        let b = unsafe { *run.get_unchecked(i) } as u32;
        u = ((u << 2) | b) & mask;
        rc = (rc >> 2) | ((b ^ 3) << shift);
    }
    for i in (ul - 1)..run.len() {
        let b = unsafe { *run.get_unchecked(i) } as u32;
        u = ((u << 2) | b) & mask;
        rc = (rc >> 2) | ((b ^ 3) << shift);
        let c = if u < rc { u } else { rc };
        let bkt = (c >> low_bits) as usize;
        unsafe { buckets.get_unchecked_mut(bkt).push((c & low_mask) as u16) };
    }
}

fn scatter_slice_radix_u16(
    seq: &[u8],
    unit_len: u32,
    low_bits: u32,
    low_mask: u32,
    simd_level: SimdLevel,
    dna_buf: &mut Vec<u8>,
    buckets: &mut [Vec<u16>],
) {
    let ul = unit_len as usize;
    if seq.len() < ul {
        return;
    }
    const STEP: usize = 32_768;
    let mut pos = 0usize;
    while pos + ul <= seq.len() {
        let end = (pos + STEP + ul - 1).min(seq.len());
        let sub = &seq[pos..end];
        dna_buf.resize(sub.len(), 0);
        let has_bad = simd::encode_dna_strict(sub, dna_buf, simd_level);
        if !has_bad {
            rolling_canon_scatter_u16(dna_buf, unit_len, low_bits, low_mask, buckets);
        } else {
            let mut i = 0usize;
            while i < dna_buf.len() {
                while i < dna_buf.len() && dna_buf[i] == 4 {
                    i += 1;
                }
                let rs = i;
                while i < dna_buf.len() && dna_buf[i] != 4 {
                    i += 1;
                }
                if i - rs >= ul {
                    rolling_canon_scatter_u16(&dna_buf[rs..i], unit_len, low_bits, low_mask, buckets);
                }
            }
        }
        if end == seq.len() {
            break;
        }
        pos += STEP;
    }
}

/// Compact `u16`-offset radix-partitioned counter for `11 <= L <= 13`.
/// Every bucket has `low_bits = 16` (`64K` `u16` slots = `128 KiB` L2-resident) and stores
/// 2-byte offsets instead of 4-byte, halving transient RAM and memory bandwidth.
fn mk_counts_radix_u16_offsets(
    arena: &FastaArena,
    unit_len: u32,
    user_t_low: Option<u32>,
    user_t_high: Option<u32>,
    meta: Option<String>,
    threads: usize,
    simd_level: SimdLevel,
) -> UnitCounts {
    let total_bits = 2 * unit_len;
    let low_bits: u32 = 16;
    let bucket_bits: u32 = total_bits - low_bits; // L=11 -> 6 (64), L=12 -> 8 (256), L=13 -> 10 (1024)
    let n_buckets = 1usize << bucket_bits;
    let bucket_size = 1usize << low_bits; // 65536
    let low_mask = (bucket_size as u32) - 1;

    let total_bp = arena.total_residues();
    let n_workers = threads.min((total_bp / 250_000).max(1));
    let chunks = build_sequence_chunks(arena, unit_len, n_workers * 4);

    let next_chunk = std::sync::atomic::AtomicUsize::new(0);
    let mut worker_buckets: Vec<Vec<Vec<u16>>> = vec![Vec::new(); n_workers];
    std::thread::scope(|s| {
        for slot in &mut worker_buckets {
            let nc = &next_chunk;
            let ch = &chunks;
            s.spawn(move || {
                let est_per_b = (total_bp / (n_workers * n_buckets) + 16).min(1 << 16);
                let mut local_b: Vec<Vec<u16>> =
                    (0..n_buckets).map(|_| Vec::with_capacity(est_per_b)).collect();
                let mut dna_buf = Vec::with_capacity(32_768 + unit_len as usize);
                loop {
                    let cid = nc.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if cid >= ch.len() {
                        break;
                    }
                    let (sidx, st, en) = ch[cid];
                    scatter_slice_radix_u16(
                        &arena.seq(sidx)[st..en],
                        unit_len,
                        low_bits,
                        low_mask,
                        simd_level,
                        &mut dna_buf,
                        &mut local_b,
                    );
                }
                *slot = local_b;
            });
        }
    });

    let min_keep: u32 = match user_t_low {
        Some(1) => 1,
        Some(v) => v,
        None => 2,
    };
    let next_bucket = std::sync::atomic::AtomicUsize::new(0);
    let mut bucket_hists: Vec<[u64; 501]> = vec![[0u64; 501]; n_buckets];
    let mut bucket_ecodes: Vec<u64> = vec![0u64; n_buckets];
    let mut bucket_entries: Vec<Vec<(u32, u32)>> = vec![Vec::new(); n_buckets];

    let wb_ref = &worker_buckets;
    let bh_ptr = bucket_hists.as_mut_ptr() as usize;
    let be_ptr = bucket_ecodes.as_mut_ptr() as usize;
    let bent_ptr = bucket_entries.as_mut_ptr() as usize;

    std::thread::scope(|s| {
        for _ in 0..threads.min(n_buckets) {
            let nb = &next_bucket;
            s.spawn(move || {
                let mut cnt = vec![0u16; bucket_size];
                loop {
                    let b = nb.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if b >= n_buckets {
                        break;
                    }
                    cnt.fill(0);
                    for w in wb_ref {
                        for &lo in &w[b] {
                            let slot = unsafe { cnt.get_unchecked_mut(lo as usize) };
                            *slot = slot.saturating_add(1);
                        }
                    }
                    let base = (b as u32) << low_bits;
                    let mut h = [0u64; 501];
                    let mut ec = 0u64;
                    let mut ents = Vec::new();
                    for (lo, &raw) in cnt.iter().enumerate() {
                        if raw == 0 {
                            continue;
                        }
                        let c = base | (lo as u32);
                        let is_pal = c == revcomp_code(c, unit_len);
                        let count = if is_pal { (raw as u32) * 2 } else { raw as u32 };
                        let w = if is_pal { 1u64 } else { 2u64 };
                        ec += w;
                        h[(count as usize).min(500)] += w;
                        if count >= min_keep {
                            ents.push((c, count));
                        }
                    }
                    unsafe {
                        *((bh_ptr as *mut [u64; 501]).add(b)) = h;
                        *((be_ptr as *mut u64).add(b)) = ec;
                        *((bent_ptr as *mut Vec<(u32, u32)>).add(b)) = ents;
                    }
                }
            });
        }
    });

    let mut hist = [0u64; 501];
    let mut ecodes = 0u64;
    for b in 0..n_buckets {
        ecodes += bucket_ecodes[b];
        for i in 1..=500 {
            hist[i] += bucket_hists[b][i];
        }
    }

    let (t_low, t_extend, t_threshold, t_high) = compute_thresholds_from_hist(&hist, ecodes);
    let store_low = user_t_low.unwrap_or(t_low);
    let store_high = user_t_high.unwrap_or(t_high);

    if store_low < min_keep {
        for b in 0..n_buckets {
            let mut cnt = vec![0u16; bucket_size];
            for w in &worker_buckets {
                for &lo in &w[b] {
                    cnt[lo as usize] = cnt[lo as usize].saturating_add(1);
                }
            }
            let base = (b as u32) << low_bits;
            let mut ents = Vec::new();
            for (lo, &raw) in cnt.iter().enumerate() {
                if raw == 0 {
                    continue;
                }
                let c = base | (lo as u32);
                let count = if c == revcomp_code(c, unit_len) {
                    (raw as u32) * 2
                } else {
                    raw as u32
                };
                if count >= store_low {
                    ents.push((c, count.min(store_high)));
                }
            }
            bucket_entries[b] = ents;
        }
    } else {
        for ents in &mut bucket_entries {
            ents.retain_mut(|e| {
                if e.1 >= store_low {
                    if e.1 > store_high {
                        e.1 = store_high;
                    }
                    true
                } else {
                    false
                }
            });
        }
    }

    let total_entries: usize = bucket_entries.iter().map(|v| v.len()).sum();
    let mut entries = Vec::with_capacity(total_entries);
    for v in bucket_entries {
        entries.extend_from_slice(&v);
    }

    UnitCounts {
        unit_len,
        t_low,
        t_extend,
        t_threshold,
        t_high,
        meta,
        entries,
        ecodes: Some(ecodes),
        hist_501: Some(hist),
        store_low,
    }
}

/// L2-cache-resident radix-partitioned parallel counter for `11 <= L <= 14`.
/// Each bucket covers `<= 262,144` entries (`<= 512 KiB` as `u16`), staying 100% in L2 cache!
fn mk_counts_radix_u16(
    arena: &FastaArena,
    unit_len: u32,
    user_t_low: Option<u32>,
    user_t_high: Option<u32>,
    meta: Option<String>,
    threads: usize,
    simd_level: SimdLevel,
) -> UnitCounts {
    let total_bits = 2 * unit_len;
    let bucket_bits: u32 = match unit_len {
        11 => 6,  // 64 buckets x 64K u16 (128 KiB)
        12 => 6,  // 64 buckets x 256K u16 (512 KiB)
        13 => 8,  // 256 buckets x 256K u16 (512 KiB)
        _ => 10,  // 1024 buckets x 256K u16 (512 KiB)
    };
    let n_buckets = 1usize << bucket_bits;
    let low_bits = total_bits - bucket_bits;
    let bucket_size = 1usize << low_bits;
    let low_mask = (bucket_size as u32) - 1;

    let total_bp = arena.total_residues();
    let n_workers = threads.min((total_bp / 250_000).max(1));
    let chunks = build_sequence_chunks(arena, unit_len, n_workers * 4);

    // Phase A: parallel SIMD canonical extraction + radix scatter into per-worker buckets.
    // Note: since `low_bits <= 18` for L=11..14, storing `u32` (or `u16` if low_bits<=16)
    // per hit uses 4 bytes/bp transiently, or split into 2 passes if huge; for <= 250 Mbp
    // storing `u32` is ~400 MB transiently and blazing fast. Even better: store `u32` low offset!
    let next_chunk = std::sync::atomic::AtomicUsize::new(0);
    let mut worker_buckets: Vec<Vec<Vec<u32>>> = vec![Vec::new(); n_workers];
    std::thread::scope(|s| {
        for slot in &mut worker_buckets {
            let nc = &next_chunk;
            let ch = &chunks;
            s.spawn(move || {
                let est_per_b = (total_bp / (n_workers * n_buckets) + 64).min(1 << 20);
                let mut local_b: Vec<Vec<u32>> =
                    (0..n_buckets).map(|_| Vec::with_capacity(est_per_b)).collect();
                let mut dna_buf = Vec::new();
                let mut canon_buf = Vec::new();
                loop {
                    let cid = nc.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if cid >= ch.len() {
                        break;
                    }
                    let (sidx, st, en) = ch[cid];
                    scatter_slice_radix(
                        &arena.seq(sidx)[st..en],
                        unit_len,
                        low_bits,
                        low_mask,
                        simd_level,
                        &mut dna_buf,
                        &mut canon_buf,
                        &mut local_b,
                    );
                }
                *slot = local_b;
            });
        }
    });

    // Phase B: parallel L2-resident bucket reduction!
    let min_keep: u32 = match user_t_low {
        Some(1) => 1,
        Some(v) => v,
        None => 2,
    };
    let next_bucket = std::sync::atomic::AtomicUsize::new(0);
    let mut bucket_hists: Vec<[u64; 501]> = vec![[0u64; 501]; n_buckets];
    let mut bucket_ecodes: Vec<u64> = vec![0u64; n_buckets];
    let mut bucket_entries: Vec<Vec<(u32, u32)>> = vec![Vec::new(); n_buckets];

    let wb_ref = &worker_buckets;
    let bh_ptr = bucket_hists.as_mut_ptr() as usize;
    let be_ptr = bucket_ecodes.as_mut_ptr() as usize;
    let bent_ptr = bucket_entries.as_mut_ptr() as usize;

    std::thread::scope(|s| {
        for _ in 0..threads.min(n_buckets) {
            let nb = &next_bucket;
            s.spawn(move || {
                let mut cnt = vec![0u16; bucket_size];
                loop {
                    let b = nb.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if b >= n_buckets {
                        break;
                    }
                    cnt.fill(0);
                    for w in wb_ref {
                        for &lo in &w[b] {
                            let slot = unsafe { cnt.get_unchecked_mut(lo as usize) };
                            *slot = slot.saturating_add(1);
                        }
                    }
                    let base = (b as u32) << low_bits;
                    let mut h = [0u64; 501];
                    let mut ec = 0u64;
                    let mut ents = Vec::new();
                    for (lo, &raw) in cnt.iter().enumerate() {
                        if raw == 0 {
                            continue;
                        }
                        let c = base | (lo as u32);
                        let is_pal = c == revcomp_code(c, unit_len);
                        let count = if is_pal { (raw as u32) * 2 } else { raw as u32 };
                        let w = if is_pal { 1u64 } else { 2u64 };
                        ec += w;
                        h[(count as usize).min(500)] += w;
                        if count >= min_keep {
                            ents.push((c, count));
                        }
                    }
                    unsafe {
                        *((bh_ptr as *mut [u64; 501]).add(b)) = h;
                        *((be_ptr as *mut u64).add(b)) = ec;
                        *((bent_ptr as *mut Vec<(u32, u32)>).add(b)) = ents;
                    }
                }
            });
        }
    });

    let mut hist = [0u64; 501];
    let mut ecodes = 0u64;
    for b in 0..n_buckets {
        ecodes += bucket_ecodes[b];
        for i in 1..=500 {
            hist[i] += bucket_hists[b][i];
        }
    }

    let (t_low, t_extend, t_threshold, t_high) = compute_thresholds_from_hist(&hist, ecodes);
    let store_low = user_t_low.unwrap_or(t_low);
    let store_high = user_t_high.unwrap_or(t_high);

    // Rare fallback: if computed `store_low < min_keep` (i.e. store_low == 1 on tiny genome),
    // re-collect with `min_keep = 1`.
    if store_low < min_keep {
        for b in 0..n_buckets {
            let mut cnt = vec![0u16; bucket_size];
            for w in &worker_buckets {
                for &lo in &w[b] {
                    cnt[lo as usize] = cnt[lo as usize].saturating_add(1);
                }
            }
            let base = (b as u32) << low_bits;
            let mut ents = Vec::new();
            for (lo, &raw) in cnt.iter().enumerate() {
                if raw == 0 {
                    continue;
                }
                let c = base | (lo as u32);
                let count = if c == revcomp_code(c, unit_len) {
                    (raw as u32) * 2
                } else {
                    raw as u32
                };
                if count >= store_low {
                    ents.push((c, count.min(store_high)));
                }
            }
            bucket_entries[b] = ents;
        }
    } else {
        for ents in &mut bucket_entries {
            ents.retain_mut(|e| {
                if e.1 >= store_low {
                    if e.1 > store_high {
                        e.1 = store_high;
                    }
                    true
                } else {
                    false
                }
            });
        }
    }

    let total_entries: usize = bucket_entries.iter().map(|v| v.len()).sum();
    let mut entries = Vec::with_capacity(total_entries);
    for v in bucket_entries {
        entries.extend_from_slice(&v);
    }

    UnitCounts {
        unit_len,
        t_low,
        t_extend,
        t_threshold,
        t_high,
        meta,
        entries,
        ecodes: Some(ecodes),
        hist_501: Some(hist),
        store_low,
    }
}

#[inline]
fn rolling_canon_scatter_u32(
    run: &[u8],
    unit_len: u32,
    low_bits: u32,
    low_mask: u32,
    buckets: &mut [Vec<u32>],
) {
    let ul = unit_len as usize;
    if run.len() < ul {
        return;
    }
    let mask = if unit_len == 16 {
        u32::MAX
    } else {
        (1u32 << (2 * unit_len)) - 1
    };
    let shift = 2 * (unit_len - 1);
    let mut u = 0u32;
    let mut rc = 0u32;
    for i in 0..(ul - 1) {
        let b = unsafe { *run.get_unchecked(i) } as u32;
        u = ((u << 2) | b) & mask;
        rc = (rc >> 2) | ((b ^ 3) << shift);
    }
    for i in (ul - 1)..run.len() {
        let b = unsafe { *run.get_unchecked(i) } as u32;
        u = ((u << 2) | b) & mask;
        rc = (rc >> 2) | ((b ^ 3) << shift);
        let c = if u < rc { u } else { rc };
        let bkt = (c >> low_bits) as usize;
        unsafe { buckets.get_unchecked_mut(bkt).push(c & low_mask) };
    }
}

#[allow(clippy::too_many_arguments)]
fn scatter_slice_radix(
    seq: &[u8],
    unit_len: u32,
    low_bits: u32,
    low_mask: u32,
    simd_level: SimdLevel,
    dna_buf: &mut Vec<u8>,
    _canon_buf: &mut Vec<u32>,
    buckets: &mut [Vec<u32>],
) {
    let ul = unit_len as usize;
    if seq.len() < ul {
        return;
    }
    const STEP: usize = 32_768;
    let mut pos = 0usize;
    while pos + ul <= seq.len() {
        let end = (pos + STEP + ul - 1).min(seq.len());
        let sub = &seq[pos..end];
        dna_buf.resize(sub.len(), 0);
        let has_bad = simd::encode_dna_strict(sub, dna_buf, simd_level);
        if !has_bad {
            rolling_canon_scatter_u32(dna_buf, unit_len, low_bits, low_mask, buckets);
        } else {
            let mut i = 0usize;
            while i < dna_buf.len() {
                while i < dna_buf.len() && dna_buf[i] == 4 {
                    i += 1;
                }
                let rs = i;
                while i < dna_buf.len() && dna_buf[i] != 4 {
                    i += 1;
                }
                if i - rs >= ul {
                    rolling_canon_scatter_u32(&dna_buf[rs..i], unit_len, low_bits, low_mask, buckets);
                }
            }
        }
        if end == seq.len() {
            break;
        }
        pos += STEP;
    }
}

/// Radix-sort parallel counter for `L >= 15` (or huge `user_t_high > 60000`).
/// Uses O(G) memory instead of O(4^L).
fn mk_counts_radix_sort(
    arena: &FastaArena,
    unit_len: u32,
    user_t_low: Option<u32>,
    user_t_high: Option<u32>,
    meta: Option<String>,
    threads: usize,
    simd_level: SimdLevel,
) -> UnitCounts {
    let bucket_bits: u32 = 8; // 256 buckets
    let n_buckets = 1usize << bucket_bits;
    let shift = 2 * unit_len - bucket_bits;

    let total_bp = arena.total_residues();
    let n_workers = threads.min((total_bp / 250_000).max(1));
    let chunks = build_sequence_chunks(arena, unit_len, n_workers * 4);
    let next_chunk = std::sync::atomic::AtomicUsize::new(0);
    let mut worker_buckets: Vec<Vec<Vec<u32>>> = vec![Vec::new(); n_workers];

    std::thread::scope(|s| {
        for slot in &mut worker_buckets {
            let nc = &next_chunk;
            let ch = &chunks;
            s.spawn(move || {
                let mut local_b: Vec<Vec<u32>> = (0..n_buckets).map(|_| Vec::new()).collect();
                let mut dna_buf = Vec::new();
                let mut canon_buf = Vec::new();
                loop {
                    let cid = nc.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if cid >= ch.len() {
                        break;
                    }
                    let (sidx, st, en) = ch[cid];
                    scatter_slice_radix(
                        &arena.seq(sidx)[st..en],
                        unit_len,
                        shift,
                        u32::MAX,
                        simd_level,
                        &mut dna_buf,
                        &mut canon_buf,
                        &mut local_b,
                    );
                }
                *slot = local_b;
            });
        }
    });

    let next_bucket = std::sync::atomic::AtomicUsize::new(0);
    let mut bucket_hists: Vec<[u64; 501]> = vec![[0u64; 501]; n_buckets];
    let mut bucket_ecodes: Vec<u64> = vec![0u64; n_buckets];
    let mut bucket_entries: Vec<Vec<(u32, u32)>> = vec![Vec::new(); n_buckets];

    let wb_ref = &worker_buckets;
    let bh_ptr = bucket_hists.as_mut_ptr() as usize;
    let be_ptr = bucket_ecodes.as_mut_ptr() as usize;
    let bent_ptr = bucket_entries.as_mut_ptr() as usize;

    std::thread::scope(|s| {
        for _ in 0..threads.min(n_buckets) {
            let nb = &next_bucket;
            s.spawn(move || {
                let mut merged = Vec::new();
                loop {
                    let b = nb.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if b >= n_buckets {
                        break;
                    }
                    merged.clear();
                    for w in wb_ref {
                        merged.extend_from_slice(&w[b]);
                    }
                    merged.sort_unstable();
                    let mut h = [0u64; 501];
                    let mut ec = 0u64;
                    let mut ents = Vec::new();
                    let mut i = 0usize;
                    while i < merged.len() {
                        let c = merged[i];
                        let mut j = i + 1;
                        while j < merged.len() && merged[j] == c {
                            j += 1;
                        }
                        let raw = (j - i) as u32;
                        let is_pal = c == revcomp_code(c, unit_len);
                        let count = if is_pal { raw.saturating_mul(2) } else { raw };
                        let w = if is_pal { 1u64 } else { 2u64 };
                        ec += w;
                        h[(count as usize).min(500)] += w;
                        ents.push((c, count));
                        i = j;
                    }
                    unsafe {
                        *((bh_ptr as *mut [u64; 501]).add(b)) = h;
                        *((be_ptr as *mut u64).add(b)) = ec;
                        *((bent_ptr as *mut Vec<(u32, u32)>).add(b)) = ents;
                    }
                }
            });
        }
    });

    let mut hist = [0u64; 501];
    let mut ecodes = 0u64;
    for b in 0..n_buckets {
        ecodes += bucket_ecodes[b];
        for i in 1..=500 {
            hist[i] += bucket_hists[b][i];
        }
    }
    let (t_low, t_extend, t_threshold, t_high) = compute_thresholds_from_hist(&hist, ecodes);
    let store_low = user_t_low.unwrap_or(t_low);
    let store_high = user_t_high.unwrap_or(t_high);

    let mut entries = Vec::new();
    for v in bucket_entries {
        for (c, cnt) in v {
            if cnt >= store_low {
                entries.push((c, cnt.min(store_high)));
            }
        }
    }

    UnitCounts {
        unit_len,
        t_low,
        t_extend,
        t_threshold,
        t_high,
        meta,
        entries,
        ecodes: Some(ecodes),
        hist_501: Some(hist),
        store_low,
    }
}

/// Format float matching C++ `std::ostream` default 6-significant-digit `%.6g` output.
fn format_g6(v: f64) -> String {
    if v == 0.0 {
        return "0".to_string();
    }
    if v >= 99.99995 {
        return "100".to_string();
    }
    let exp = v.abs().log10().floor() as i32;
    if (-4..6).contains(&exp) {
        let decimals = (5 - exp).max(0) as usize;
        let mut s = format!("{v:.decimals$}");
        if s.contains('.') {
            while s.ends_with('0') {
                s.pop();
            }
            if s.ends_with('.') {
                s.pop();
            }
        }
        s
    } else {
        format!("{v:.5e}")
    }
}

/// Write `UnitCounts` in NCBI BLAST+ 2.9.0 compatible `ascii` or `binary` format.
/// (`oascii` / `obinary` emit standard `ascii` / `binary` headers which stock
/// `windowmasker -ustat` auto-detects and loads seamlessly.)
pub fn write_counts<W: Write>(w: &mut W, uc: &UnitCounts, sformat: SFormat) -> io::Result<()> {
    match sformat {
        SFormat::Ascii | SFormat::OAscii => write_counts_ascii(w, uc),
        SFormat::Binary | SFormat::OBinary => write_counts_binary(w, uc),
    }
}

fn write_counts_ascii<W: Write>(w: &mut W, uc: &UnitCounts) -> io::Result<()> {
    let mut buf = Vec::with_capacity(1 << 20);
    buf.extend_from_slice(b"##windowmasker-statistics-format-version:ascii 1.0.0\n");
    buf.extend_from_slice(b"##windowmasker-statistics-algorithm-version:1.0.0\n");
    let _ = writeln!(
        buf,
        "##parameters:unit={} t_low={} t_high={}",
        uc.unit_len, uc.t_low, uc.t_high
    );
    if let Some(ref m) = uc.meta {
        let _ = writeln!(buf, "##note:{m}");
    }
    let _ = writeln!(buf, "{}", uc.unit_len);

    for &(code, cnt) in &uc.entries {
        push_hex_lower(&mut buf, code);
        buf.push(b' ');
        push_u32(&mut buf, cnt);
        buf.push(b'\n');
        if buf.len() >= (1 << 19) {
            w.write_all(&buf)?;
            buf.clear();
        }
    }
    buf.push(b'\n');

    if let (Some(ecodes), Some(hist)) = (uc.ecodes, uc.hist_501) {
        let _ = writeln!(buf, "# {ecodes} ecodes");
        // Match stock windowmasker Pass 2 histogram output: counts < store_low are accumulated
        // into the base count shown for bins 1..store_low-1.
        let mut base_below = 0u64;
        let sl = (uc.store_low as usize).clamp(1, 501);
        for &h_val in hist.iter().take(sl).skip(1) {
            base_below += h_val;
        }
        let mut cum = base_below;
        for (i, &h_val) in hist.iter().enumerate().skip(1) {
            if i >= sl {
                cum += h_val;
            }
            let pct = if ecodes > 0 {
                100.0 * (cum as f64) / (ecodes as f64)
            } else {
                0.0
            };
            let _ = writeln!(buf, "# {i}\t{cum}\t{}", format_g6(pct));
        }
        buf.extend_from_slice(b"#\n");
        let _ = writeln!(buf, "# 90%% threshold at {}", uc.t_low);
        let _ = writeln!(buf, "# 99%% threshold at {}", uc.t_extend);
        let _ = writeln!(buf, "# 99.5%% threshold at {}", uc.t_threshold);
        let _ = writeln!(buf, "# 99.8%% threshold at {}", uc.t_high);
        buf.push(b'\n');
    } else {
        buf.push(b'\n');
    }

    let _ = writeln!(buf, ">t_low {}", uc.t_low);
    let _ = writeln!(buf, ">t_extend {}", uc.t_extend);
    let _ = writeln!(buf, ">t_threshold {}", uc.t_threshold);
    let _ = writeln!(buf, ">t_high {}", uc.t_high);
    buf.push(b'\n');

    w.write_all(&buf)
}

fn write_counts_binary<W: Write>(w: &mut W, uc: &UnitCounts) -> io::Result<()> {
    let mut headers: Vec<String> = vec![
        "##windowmasker-statistics-format-version:binary 1.0.0".to_string(),
        "##windowmasker-statistics-algorithm-version:1.0.0".to_string(),
        format!(
            "##parameters:unit={} t_low={} t_high={}",
            uc.unit_len, uc.t_low, uc.t_high
        ),
    ];
    if let Some(ref m) = uc.meta {
        headers.push(format!("##note:{m}"));
    }
    let mut hdr_blob = Vec::new();
    for h in &headers {
        hdr_blob.extend_from_slice(h.as_bytes());
        hdr_blob.push(0u8);
    }

    let mut buf = Vec::with_capacity((1 << 20).min(hdr_blob.len() + uc.entries.len() * 8 + 64));
    buf.extend_from_slice(&(headers.len() as u32).to_le_bytes());
    buf.extend_from_slice(&(hdr_blob.len() as u32).to_le_bytes());
    buf.extend_from_slice(&hdr_blob);
    buf.extend_from_slice(&0u32.to_le_bytes()); // format sub-tag 0
    buf.extend_from_slice(&uc.unit_len.to_le_bytes());
    w.write_all(&buf)?;
    buf.clear();

    for &(code, cnt) in &uc.entries {
        buf.extend_from_slice(&code.to_le_bytes());
        buf.extend_from_slice(&cnt.to_le_bytes());
        if buf.len() >= (1 << 19) {
            w.write_all(&buf)?;
            buf.clear();
        }
    }
    buf.extend_from_slice(&uc.t_low.to_le_bytes());
    buf.extend_from_slice(&uc.t_extend.to_le_bytes());
    buf.extend_from_slice(&uc.t_threshold.to_le_bytes());
    buf.extend_from_slice(&uc.t_high.to_le_bytes());
    w.write_all(&buf)
}

/// Auto-detect and parse an NCBI BLAST+ `windowmasker` unit-counts file (`ascii` or `binary`).
pub fn read_counts_bytes(data: &[u8]) -> Result<UnitCounts, String> {
    if data.is_empty() {
        return Err("empty counts file".to_string());
    }
    // Check for binary format: first 4 bytes = header count (small u32 <= 64),
    // followed by byte length and "##windowmasker-statistics-format-version:"
    if data.len() >= 16 {
        let n_hdr = u32::from_le_bytes([data[0], data[1], data[2], data[3]]);
        let hdr_len = u32::from_le_bytes([data[4], data[5], data[6], data[7]]) as usize;
        if n_hdr <= 64 && 8 + hdr_len <= data.len() && data[8..].starts_with(b"##") {
            return parse_counts_binary(data, n_hdr as usize, hdr_len);
        }
    }
    parse_counts_ascii(data)
}

fn parse_counts_binary(data: &[u8], n_hdr: usize, hdr_len: usize) -> Result<UnitCounts, String> {
    let hdr_slice = &data[8..8 + hdr_len];
    let mut is_obinary = false;
    let mut meta = None;
    let mut p = 0usize;
    for _ in 0..n_hdr {
        let start = p;
        while p < hdr_slice.len() && hdr_slice[p] != 0 {
            p += 1;
        }
        let s = std::str::from_utf8(&hdr_slice[start..p]).unwrap_or("");
        if s.contains("obinary") {
            is_obinary = true;
        }
        if let Some(rest) = s.strip_prefix("##note:") {
            meta = Some(rest.to_string());
        }
        if p < hdr_slice.len() {
            p += 1;
        }
    }
    if is_obinary {
        return Err(
            "obinary hash-table counts format is not supported directly; convert via 'windowmasker -convert -sformat binary' or generate with '-sformat ascii|binary'"
                .to_string(),
        );
    }
    let mut off = 8 + hdr_len;
    if off + 8 + 16 > data.len() {
        return Err("truncated binary counts file".to_string());
    }
    let _tag = u32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]]);
    off += 4;
    let unit_len = u32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]]);
    off += 4;
    if !(1..=16).contains(&unit_len) {
        return Err(format!("invalid unit_len {unit_len} in binary counts file"));
    }
    let trailer_off = data.len() - 16;
    if !(trailer_off - off).is_multiple_of(8) {
        return Err("misaligned entry table in binary counts file".to_string());
    }
    let n_entries = (trailer_off - off) / 8;
    let mut entries = Vec::with_capacity(n_entries);
    while off < trailer_off {
        let code = u32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]]);
        let cnt = u32::from_le_bytes([data[off + 4], data[off + 5], data[off + 6], data[off + 7]]);
        entries.push((code, cnt));
        off += 8;
    }
    let t_low = u32::from_le_bytes([
        data[trailer_off],
        data[trailer_off + 1],
        data[trailer_off + 2],
        data[trailer_off + 3],
    ]);
    let t_extend = u32::from_le_bytes([
        data[trailer_off + 4],
        data[trailer_off + 5],
        data[trailer_off + 6],
        data[trailer_off + 7],
    ]);
    let t_threshold = u32::from_le_bytes([
        data[trailer_off + 8],
        data[trailer_off + 9],
        data[trailer_off + 10],
        data[trailer_off + 11],
    ]);
    let t_high = u32::from_le_bytes([
        data[trailer_off + 12],
        data[trailer_off + 13],
        data[trailer_off + 14],
        data[trailer_off + 15],
    ]);
    Ok(UnitCounts {
        unit_len,
        t_low,
        t_extend,
        t_threshold,
        t_high,
        meta,
        entries,
        ecodes: None,
        hist_501: None,
        store_low: t_low,
    })
}

fn parse_counts_ascii(data: &[u8]) -> Result<UnitCounts, String> {
    let mut unit_len = 0u32;
    let mut t_low = 0u32;
    let mut t_extend = 0u32;
    let mut t_threshold = 0u32;
    let mut t_high = 0u32;
    let mut meta: Option<String> = None;
    let mut entries: Vec<(u32, u32)> = Vec::with_capacity(data.len() / 10);

    let mut pos = 0usize;
    let n = data.len();
    while pos < n {
        let ls = pos;
        while pos < n && data[pos] != b'\n' {
            pos += 1;
        }
        let mut le = pos;
        if pos < n {
            pos += 1;
        }
        if le > ls && data[le - 1] == b'\r' {
            le -= 1;
        }
        let line = &data[ls..le];
        if line.is_empty() {
            continue;
        }
        if line[0] == b'#' {
            if line.starts_with(b"##windowmasker-statistics-format-version:oascii") {
                return Err(
                    "oascii hash-table counts format is not supported directly; convert via 'windowmasker -convert -sformat ascii' or generate with '-sformat ascii|binary'"
                        .to_string(),
                );
            }
            if let Some(rest) = line.strip_prefix(b"##note:") {
                if let Ok(s) = std::str::from_utf8(rest) {
                    meta = Some(s.to_string());
                }
            }
            continue;
        }
        if line[0] == b'>' {
            if let Ok(s) = std::str::from_utf8(line) {
                let mut it = s.split_whitespace();
                if let (Some(k), Some(v)) = (it.next(), it.next()) {
                    let val: u32 = v
                        .parse()
                        .map_err(|_| format!("invalid threshold value in counts file: '{s}'"))?;
                    match k {
                        ">t_low" => t_low = val,
                        ">t_extend" => t_extend = val,
                        ">t_threshold" => t_threshold = val,
                        ">t_high" => t_high = val,
                        _ => {}
                    }
                }
            }
            continue;
        }
        if unit_len == 0 {
            let s = std::str::from_utf8(line)
                .map_err(|_| "non-UTF8 unit length in counts file".to_string())?
                .trim();
            unit_len = s
                .parse()
                .map_err(|_| format!("invalid unit length '{s}' in counts file"))?;
            if !(1..=16).contains(&unit_len) {
                return Err(format!("invalid unit length {unit_len} in counts file"));
            }
            continue;
        }
        // Fast hand-rolled hex + dec parser: `<hex_code> <dec_count>`
        if let Some((code, cnt)) = parse_hex_dec_line(line) {
            entries.push((code, cnt));
        } else {
            let s = std::str::from_utf8(line).unwrap_or("<non-utf8>");
            return Err(format!("malformed counts line: '{s}'"));
        }
    }

    if unit_len == 0 {
        return Err("missing unit length in counts file".to_string());
    }
    if t_low == 0 {
        t_low = 1;
    }
    if t_high == 0 {
        t_high = 500;
    }
    if t_threshold == 0 {
        t_threshold = t_high;
    }
    if t_extend == 0 {
        t_extend = t_threshold;
    }

    Ok(UnitCounts {
        unit_len,
        t_low,
        t_extend,
        t_threshold,
        t_high,
        meta,
        entries,
        ecodes: None,
        hist_501: None,
        store_low: t_low,
    })
}

#[inline(always)]
fn parse_hex_dec_line(line: &[u8]) -> Option<(u32, u32)> {
    let mut i = 0usize;
    let n = line.len();
    while i < n && (line[i] == b' ' || line[i] == b'\t') {
        i += 1;
    }
    let hex_start = i;
    let mut code = 0u32;
    while i < n && line[i] != b' ' && line[i] != b'\t' {
        let d = match line[i] {
            b'0'..=b'9' => (line[i] - b'0') as u32,
            b'a'..=b'f' => (line[i] - b'a' + 10) as u32,
            b'A'..=b'F' => (line[i] - b'A' + 10) as u32,
            _ => return None,
        };
        code = (code << 4) | d;
        i += 1;
    }
    if i == hex_start {
        return None;
    }
    while i < n && (line[i] == b' ' || line[i] == b'\t') {
        i += 1;
    }
    let dec_start = i;
    let mut cnt = 0u32;
    while i < n && line[i] >= b'0' && line[i] <= b'9' {
        cnt = cnt.wrapping_mul(10).wrapping_add((line[i] - b'0') as u32);
        i += 1;
    }
    if i == dec_start {
        return None;
    }
    Some((code, cnt))
}

#[inline]
fn push_hex_lower(buf: &mut Vec<u8>, mut v: u32) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    if v == 0 {
        buf.push(b'0');
        return;
    }
    let mut tmp = [0u8; 8];
    let mut n = 0usize;
    while v > 0 {
        tmp[n] = HEX[(v & 0xF) as usize];
        v >>= 4;
        n += 1;
    }
    while n > 0 {
        n -= 1;
        buf.push(tmp[n]);
    }
}

#[cfg(not(feature = "blood-backport"))]
#[inline]
fn push_u32(buf: &mut Vec<u8>, mut v: u32) {
    if v == 0 {
        buf.push(b'0');
        return;
    }
    let mut tmp = [0u8; 10];
    let mut n = 0usize;
    while v > 0 {
        tmp[n] = b'0' + (v % 10) as u8;
        v /= 10;
        n += 1;
    }
    while n > 0 {
        n -= 1;
        buf.push(tmp[n]);
    }
}

#[cfg(feature = "blood-backport")]
mod packed_decimal {
    include!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../shared/packed_decimal.rs"));
}

#[cfg(feature = "blood-backport")]
#[inline]
fn push_u32(buf: &mut Vec<u8>, v: u32) {
    packed_decimal::push_u64(buf, v as u64);
}

#[cfg(all(test, feature = "blood-backport"))]
#[test]
fn packed_output_matches_display() {
    let mut bytes = vec![b'#'];
    for n in [0, 9, 10, 99, 100, 99_999_999, 100_000_000, u32::MAX] {
        bytes.truncate(1);
        push_u32(&mut bytes, n);
        assert_eq!(bytes, format!("#{n}").as_bytes());
    }
}
