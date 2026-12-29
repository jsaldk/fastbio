//! Port of MMseqs2 `kmermatcher` (linclust step 1) for amino acids, single in-memory split.
//!
//! Optimized with:
//! - Runtime-dispatched AVX-512 / AVX2 ASCII->reduced-alphabet translation (`csrc/kmer_*.c`)
//! - O(1)-per-residue backwards rolling polynomial k-mer encoding for contiguous k-mers
//! - Zero-256KB-memset max-heap exact top-`m` k-mer selection
//! - Compact 16-byte `KmerPos16` (for `max_len <= 65535`) and 12-byte `Edge`
//! - Direct super-bucketed extraction (eliminating full-size `thread_bufs` + `a` overlap)
//!   -> per-super-bucket L2-resident LSD radix sort + in-place fused `assign_group`
//!   -> parallel `rep`-bucketed counting sort & exact-capacity diagonal-mode reduction.

use super::cov::can_be_covered;
use super::hash::{seq_hash, xxh64_u64};
use super::reduced::ReducedAlphabet;
use crate::params::Params;
use crate::prefilter::PrefHit;
use crate::seqdb::SeqDb;
use crate::util::{effective_threads, par_for, SendPtr};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

extern "C" {
    fn mmsf_aa2num_avx2(src: *const u8, dst: *mut u8, n: usize, lut27: *const u8, lut256: *const u8);
    fn mmsf_aa2num_avx512(src: *const u8, dst: *mut u8, n: usize, lut27: *const u8, lut256: *const u8);
}

#[derive(Clone, Copy)]
enum SimdIsa {
    Scalar,
    Avx2,
    Avx512,
}

fn detect_isa() -> SimdIsa {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512vl")
        {
            return SimdIsa::Avx512;
        }
        if is_x86_feature_detected!("avx2") {
            return SimdIsa::Avx2;
        }
    }
    SimdIsa::Scalar
}

#[inline]
pub(crate) fn translate_aa_simd(src: &[u8], dst: &mut [u8], lut27: &[u8; 27], lut256: &[u8; 256]) {
    debug_assert_eq!(src.len(), dst.len());
    static ISA: std::sync::OnceLock<SimdIsa> = std::sync::OnceLock::new();
    match *ISA.get_or_init(detect_isa) {
        SimdIsa::Avx512 => unsafe { mmsf_aa2num_avx512(src.as_ptr(), dst.as_mut_ptr(), src.len(), lut27.as_ptr(), lut256.as_ptr()) },
        SimdIsa::Avx2 => unsafe { mmsf_aa2num_avx2(src.as_ptr(), dst.as_mut_ptr(), src.len(), lut27.as_ptr(), lut256.as_ptr()) },
        SimdIsa::Scalar => {
            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                *d = lut256[s as usize];
            }
        }
    }
}

pub(crate) fn build_lut27(aa2num: &[u8; 256], x_code: u8) -> [u8; 27] {
    let mut lut = [x_code; 27];
    for i in 0..26 {
        lut[i] = aa2num[(b'A' as usize) + i];
    }
    lut[26] = x_code;
    lut
}

/// Spaced seed patterns (`spaced_seed_k` in upstream `Sequence.h`); positions of the 1s plus span.
pub(crate) fn spaced_pattern(k: usize, spaced: bool) -> Vec<usize> {
    let ones = vec![1u8; k];
    let pat: &[u8] = if !spaced || k > 30 {
        &ones
    } else {
        match k {
            4 => &[1, 1, 1, 0, 1],
            5 => &[1, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1],
            6 => &[1, 1, 0, 1, 0, 1, 0, 0, 1, 1],
            7 => &[1, 1, 0, 1, 0, 1, 1, 0, 0, 1, 1],
            8 => &[1, 1, 0, 1, 0, 1, 1, 1, 0, 0, 1, 1],
            9 => &[1, 1, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1, 1],
            10 => &[1, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 1],
            11 => &[1, 1, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1, 1, 0, 1, 1],
            12 => &[1, 1, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1, 1, 0, 1, 0, 1, 1],
            13 => &[1, 1, 0, 1, 0, 1, 1, 1, 0, 0, 1, 1, 0, 1, 1, 0, 1, 0, 1, 1],
            14 => &[1, 1, 0, 1, 0, 1, 1, 1, 0, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1],
            15 => &[1, 1, 1, 0, 1, 0, 1, 1, 1, 1, 0, 1, 1, 0, 0, 0, 1, 0, 1, 1, 0, 1, 1],
            16 => &[1, 1, 1, 0, 1, 1, 1, 0, 0, 1, 0, 1, 0, 0, 1, 0, 1, 1, 0, 0, 1, 1, 1, 1, 1],
            17 => &[1, 1, 1, 0, 1, 1, 1, 0, 0, 1, 0, 1, 0, 0, 1, 0, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1],
            18 => &[1, 1, 1, 0, 1, 0, 0, 1, 1, 1, 0, 1, 1, 0, 0, 1, 0, 1, 0, 0, 1, 1, 1, 0, 1, 1, 1, 1],
            19 => &[1, 1, 1, 0, 1, 0, 0, 1, 1, 1, 0, 1, 1, 0, 0, 1, 0, 1, 0, 0, 1, 1, 1, 0, 1, 1, 1, 1, 1],
            20 => &[1, 1, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0, 1, 0, 1, 1, 1, 1, 1],
            21 => &[1, 1, 1, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 1, 0, 1, 1, 1, 0, 1, 0, 1, 0, 0, 1, 1, 0, 0, 1, 1, 1, 1],
            22 => &[1, 1, 1, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 1, 0, 1, 1, 1, 0, 1, 0, 1, 0, 0, 1, 1, 0, 0, 1, 1, 1, 1, 1],
            23 => &[1, 1, 1, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 1, 0, 1, 1, 1, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 1, 1, 1],
            24 => &[1, 1, 1, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 1, 0, 1, 1, 1, 0, 1, 0, 1, 0, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1],
            25 => &[1, 1, 1, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 1, 0, 1, 1, 1, 0, 1, 0, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1],
            26 => &[1, 1, 1, 1, 1, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 1, 0, 1, 1, 1, 0, 1, 0, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1],
            27 => &[1, 1, 1, 1, 1, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 1, 0, 1, 1, 1, 0, 1, 0, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1],
            28 => &[1, 1, 1, 1, 1, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 1, 0, 1, 1, 1, 0, 1, 0, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1],
            29 => &[1, 1, 1, 1, 1, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 1, 0, 1, 1, 1, 0, 1, 0, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1],
            30 => &[1, 1, 1, 1, 1, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 1, 0, 1, 1, 1, 0, 1, 0, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1],
            _ => panic!("kmermatcher: no spaced k-mer pattern for k={k}"),
        }
    };
    let mut pos: Vec<usize> = pat.iter().enumerate().filter(|(_, &b)| b == 1).map(|(i, _)| i).collect();
    pos.push(pat.len());
    pos
}

/// Compact 16-byte k-mer occurrence (when `max_len <= 65535`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct KmerPos16 {
    pub kmer: u64,
    pub id: u32,
    pub seq_len: u16,
    pub pos: u16,
}

/// Compact 12-byte group edge `(rep, member, diagonal)`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct Edge {
    rep: u32,
    id: u32,
    diag: i32,
}

pub struct KmerParams {
    pub kmer_size: usize,
    pub alph_size: usize,
    pub spaced: bool,
    pub kmers_per_seq: usize,
    pub kmers_per_seq_scale: f32,
    pub hash_shift: u64,
    pub cov: f32,
    pub cov_mode: u8,
    pub include_only_extendable: bool,
}

impl KmerParams {
    /// `setKmerLengthAndAlphabet` for amino acids: k = 0 means automatic.
    pub fn resolve(p: &Params, alph_size: usize, aa_db_size: usize) -> KmerParams {
        let (mut k, mut alph, spaced) = (p.kmer_size, alph_size, p.spaced_kmer);
        if k == 0 {
            let s = p.min_seq_id as f64 + 0.001;
            if s >= 0.99 {
                k = 14;
                alph = 21;
            } else if s >= 0.9 {
                k = 14;
                alph = 13;
            } else {
                let v = ((aa_db_size as f32).ln() as f64 / 8.7f64.ln()) as i32;
                k = v.max(10) as usize;
                alph = 13;
            }
        }
        let kps = if p.kmer_per_seq == 0 { 20 } else { p.kmer_per_seq };
        KmerParams {
            kmer_size: k,
            alph_size: alph,
            spaced,
            kmers_per_seq: kps,
            kmers_per_seq_scale: p.kmer_per_seq_scale,
            hash_shift: p.hash_shift as u64,
            cov: p.cov,
            cov_mode: p.cov_mode,
            include_only_extendable: false,
        }
    }
}

pub(crate) struct ExtractScratch {
    num: Vec<u8>,
    /// Valid k-mers collected for current sequence: `(idx, pos, hash16)`.
    /// Stored in descending `pos` order for contiguous k-mers (iterated `.rev()`),
    /// or ascending `pos` order for spaced k-mers.
    kmers: Vec<(u64, u32, u16)>,
    heap: Vec<u16>,
}

impl ExtractScratch {
    pub(crate) fn new() -> Self {
        Self { num: Vec::with_capacity(1024), kmers: Vec::with_capacity(1024), heap: Vec::with_capacity(64) }
    }
}

/// Find the `m`-th smallest value (1-indexed, `1 <= m <= vals.len()`) in `vals` using a tiny
/// binary max-heap in `heap` (no 256 KB histogram memset!).
#[inline]
fn nth_smallest_u16(kmers: &[(u64, u32, u16)], m: usize, heap: &mut Vec<u16>) -> u16 {
    heap.clear();
    heap.reserve(m);
    for &(_, _, h) in &kmers[..m] {
        heap.push(h);
    }
    // Floyd bottom-up heapify (max-heap).
    let mut i = m / 2;
    while i > 0 {
        i -= 1;
        sift_down_max(heap, i, m);
    }
    let mut top = heap[0];
    for &(_, _, h) in &kmers[m..] {
        if h < top {
            heap[0] = h;
            sift_down_max(heap, 0, m);
            top = heap[0];
        }
    }
    top
}

#[inline]
fn sift_down_max(h: &mut [u16], mut i: usize, n: usize) {
    let val = h[i];
    loop {
        let mut child = (i << 1) + 1;
        if child >= n {
            break;
        }
        if child + 1 < n && h[child + 1] > h[child] {
            child += 1;
        }
        if h[child] <= val {
            break;
        }
        h[i] = h[child];
        i = child;
    }
    h[i] = val;
}

/// Exact one-based order statistic and inclusive population via 2-pass byte histogram.
/// Only the two byte buckets containing the cutoff are scanned; does not reorder `kmers`.
fn byte_cutoff(kmers: &[(u64, u32, u16)], rank: usize) -> (u16, usize) {
    debug_assert!((1..=kmers.len()).contains(&rank));
    let mut hi = [0usize; 256];
    for &(_, _, h) in kmers {
        hi[(h >> 8) as usize] += 1;
    }
    let mut skipped = 0usize;
    let mut prefix = 0usize;
    while skipped + hi[prefix] < rank {
        skipped += hi[prefix];
        prefix += 1;
    }
    let mut lo = [0usize; 256];
    for &(_, _, h) in kmers {
        if (h >> 8) as usize == prefix {
            lo[(h & 255) as usize] += 1;
        }
    }
    let mut suffix = 0usize;
    while skipped + lo[suffix] < rank {
        skipped += lo[suffix];
        suffix += 1;
    }
    (((prefix << 8) | suffix) as u16, skipped + lo[suffix])
}

#[cfg(test)]
#[test]
fn byte_cutoff_keeps_threshold_ties() {
    let mut seed = 42u32;
    for mask in [0u16, 7, 0xff00, u16::MAX] {
        let v: Vec<_> = (0..4096u32)
            .map(|pos| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (1u64, pos, (seed >> 16) as u16 & mask)
            })
            .collect();
        for m in [1, 2, 19, 63, 512, v.len()] {
            let t = nth_smallest_u16(&v, m, &mut Vec::new());
            assert_eq!(byte_cutoff(&v, m), (t, v.iter().filter(|x| x.2 <= t).count()));
        }
    }
}

/// Extract selected k-mers for one sequence into `emit(kmer, pos)`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn sequence_kmers_fast<F: FnMut(u64, u32)>(
    raw: &[u8],
    red: &ReducedAlphabet,
    lut27: &[u8; 27],
    pat: &[usize],
    contiguous: bool,
    base: u64,
    mul_top: &[u64; 32],
    kp: &KmerParams,
    scratch: &mut ExtractScratch,
    mut emit: F,
) {
    let l = raw.len();
    scratch.num.resize(l, 0);
    translate_aa_simd(raw, &mut scratch.num, lut27, &red.aa2num);
    let num = &scratch.num;
    let seq_hash_v = xxh64_u64(seq_hash(num), kp.hash_shift);
    emit(seq_hash_v, 0);

    let k = kp.kmer_size;
    let span = *pat.last().unwrap();
    if l < span {
        return;
    }
    let kmers = &mut scratch.kmers;
    kmers.clear();
    let x_code = red.x_code;
    let shift = kp.hash_shift;

    if contiguous {
        // Backwards rolling polynomial:
        // idx(pos) = num[pos] + base * (idx(pos+1) - num[pos+k] * base^(k-1))
        let last_start = l - k;
        let mut idx = 0u64;
        let mut pw = 1u64;
        let mut bad = 0usize;
        for o in 0..k {
            let c = num[last_start + o];
            if c == x_code && bad == 0 {
                bad = k - o;
            }
            idx = idx.wrapping_add((c as u64).wrapping_mul(pw));
            pw = pw.wrapping_mul(base);
        }
        if bad == 0 {
            let h = xxh64_u64(idx, shift) as u16;
            kmers.push((idx, last_start as u32, h));
        }
        let mut pos = last_start;
        while pos > 0 {
            pos -= 1;
            let c_in = num[pos];
            let c_out = num[pos + k];
            idx = idx
                .wrapping_sub(mul_top[c_out as usize])
                .wrapping_mul(base)
                .wrapping_add(c_in as u64);
            if c_in == x_code {
                bad = k;
            } else {
                bad = bad.saturating_sub(1);
            }
            if bad == 0 {
                let h = xxh64_u64(idx, shift) as u16;
                kmers.push((idx, pos as u32, h));
            }
        }
    } else {
        for pos in 0..=(l - span) {
            let mut idx = 0u64;
            let mut pw = 1u64;
            let mut has_x = false;
            for &o in &pat[..k] {
                let c = num[pos + o];
                has_x |= c == x_code;
                idx = idx.wrapping_add((c as u64).wrapping_mul(pw));
                pw = pw.wrapping_mul(base);
            }
            if has_x {
                continue;
            }
            let h = xxh64_u64(idx, shift) as u16;
            kmers.push((idx, pos as u32, h));
        }
    }

    let seq_kmer_count = kmers.len();
    if seq_kmer_count == 0 {
        return;
    }
    let considered = ((kp.kmers_per_seq as i64 - 1) as f32 + kp.kmers_per_seq_scale * l as f32) as usize;
    let kmer_considered = considered.min(seq_kmer_count);
    if kmer_considered == 0 {
        return;
    }
    if kmer_considered == seq_kmer_count {
        if contiguous {
            for &(idx, pos, _) in kmers.iter().rev() {
                emit(idx, pos);
            }
        } else {
            for &(idx, pos, _) in kmers.iter() {
                emit(idx, pos);
            }
        }
        return;
    }

    let (t, in_bins) = if seq_kmer_count >= 256 && kmer_considered >= 16 {
        byte_cutoff(kmers, kmer_considered)
    } else {
        let t = nth_smallest_u16(kmers, kmer_considered, &mut scratch.heap);
        let mut cnt = 0usize;
        for &(_, _, h) in kmers.iter() {
            cnt += (h <= t) as usize;
        }
        (t, cnt)
    };
    let mut threshold = t as u32 + 1;
    let mut too_much = in_bins.wrapping_sub(kmer_considered) as i32;
    let mut selected = 0usize;
    if contiguous {
        for &(idx, pos, h) in kmers.iter().rev() {
            if selected >= kmer_considered {
                break;
            }
            if (h as u32) < threshold {
                if h as u32 == threshold - 1 && too_much != 0 {
                    too_much -= 1;
                    if too_much == 0 {
                        threshold -= 1;
                    }
                }
                selected += 1;
                emit(idx, pos);
            }
        }
    } else {
        for &(idx, pos, h) in kmers.iter() {
            if selected >= kmer_considered {
                break;
            }
            if (h as u32) < threshold {
                if h as u32 == threshold - 1 && too_much != 0 {
                    too_much -= 1;
                    if too_much == 0 {
                        threshold -= 1;
                    }
                }
                selected += 1;
                emit(idx, pos);
            }
        }
    }
}

/// 11-bit LSD radix sort of `KmerPos16` by `kmer` over `0..bits` bits (in-place using `tmp`).
fn radix_sort_kmer16(a: &mut [KmerPos16], tmp: &mut Vec<KmerPos16>, bits: u32) {
    let n = a.len();
    if n <= 64 {
        a.sort_unstable_by_key(|e| e.kmer);
        return;
    }
    let passes = bits.div_ceil(11).max(1) as usize;
    // Keep even number of passes if we want final result in `a`, or copy back once.
    tmp.resize(n, KmerPos16 { kmer: 0, id: 0, seq_len: 0, pos: 0 });
    let mut counts = [0u32; 2048];
    let mut in_a = true;
    for p in 0..passes {
        let shift = (p * 11) as u32;
        counts.fill(0);
        let (src, dst): (&[KmerPos16], &mut [KmerPos16]) = if in_a { (a, &mut tmp[..n]) } else { (&tmp[..n], a) };
        for e in src {
            counts[((e.kmer >> shift) & 2047) as usize] += 1;
        }
        let mut sum = 0u32;
        let mut non_trivial = false;
        for c in counts.iter_mut() {
            let v = *c;
            if v == n as u32 {
                // All elements share the same digit in this pass; skip scatter.
                non_trivial = false;
                break;
            }
            if v > 0 {
                non_trivial = true;
            }
            *c = sum;
            sum += v;
        }
        if !non_trivial {
            continue;
        }
        for &e in src {
            let b = ((e.kmer >> shift) & 2047) as usize;
            let idx = counts[b] as usize;
            counts[b] = (idx + 1) as u32;
            // SAFETY: counts[b] < n by prefix sum construction.
            unsafe { *dst.get_unchecked_mut(idx) = e };
        }
        in_a = !in_a;
    }
    if !in_a {
        a.copy_from_slice(&tmp[..n]);
    }
}

#[inline]
fn mix_kmer(kmer: u64) -> u64 {
    (kmer ^ (kmer >> 33)).wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

#[inline]
fn fine_bucket(kmer: u64) -> usize {
    ((mix_kmer(kmer) >> 50) & 63) as usize
}

#[inline]
fn pack_edge(rep: u32, id: u32, diag: i32) -> KmerPos16 {
    KmerPos16 { kmer: ((rep as u64) << 32) | (id as u64), id: diag as u32, seq_len: 0, pos: 0 }
}

#[inline]
fn unpack_edge(p: KmerPos16) -> Edge {
    Edge { rep: (p.kmer >> 32) as u32, id: p.kmer as u32, diag: p.id as i32 }
}

/// Run the k-mer matcher over `db` (keys = indices). `threads` parallelises all phases.
pub fn kmermatcher(db: &SeqDb, kp: &KmerParams, threads: usize) -> Vec<Vec<PrefHit>> {
    kmermatcher_device(db, kp, threads, "cpu")
}

/// Run the k-mer matcher with optional GPU extraction (`device`: `"auto"`, `"gpu"`, `"cpu"`).
#[allow(clippy::uninit_vec, clippy::needless_range_loop)]
pub fn kmermatcher_device(db: &SeqDb, kp: &KmerParams, threads: usize, device: &str) -> Vec<Vec<PrefHit>> {
    let n = db.n();
    if n == 0 {
        return Vec::new();
    }
    let max_len = db.max_len();
    if max_len > u16::MAX as usize {
        return kmermatcher_wide(db, kp, threads);
    }

    let prof = crate::util::prof_enabled();
    let t0 = std::time::Instant::now();
    let red = ReducedAlphabet::blosum62(kp.alph_size);
    let lut27 = build_lut27(&red.aa2num, red.x_code);
    let pat = spaced_pattern(kp.kmer_size, kp.spaced);
    let span = *pat.last().unwrap();
    let contiguous = !kp.spaced;
    let base = (red.size - 1) as u64;
    let pow_km1 = base.wrapping_pow((kp.kmer_size.saturating_sub(1)) as u32);
    let mut mul_top = [0u64; 32];
    for (c, mt) in mul_top.iter_mut().enumerate() {
        *mt = (c as u64).wrapping_mul(pow_km1);
    }

    let threads = effective_threads(threads);
    const NS: usize = 16;
    const NF: usize = 64;
    const LOCAL_CAP: usize = 1024;
    const RB: usize = 256;
    let rep_shift: u32 = n.next_power_of_two().trailing_zeros().saturating_sub(8);
    let rep_bucket = |rep: u32| -> usize { ((rep as usize) >> rep_shift).min(RB - 1) };

    // Keep 64-bit full-sequence hashes in super-bucket `NS - 1` when regular k-mers fit in fewer
    // bits, so regular super-buckets need fewer LSD radix passes while staying uniformly balanced.
    let reg_limit: Option<u64> = base.checked_pow(kp.kmer_size as u32).filter(|&v| v > 1);
    let reg_bits: u32 = reg_limit.map_or(64, |v| 64 - (v - 1).leading_zeros());
    let super_bucket = |kmer: u64| -> usize {
        match reg_limit {
            Some(lim) if kmer < lim => (((mix_kmer(kmer) >> 56) as usize) * (NS - 1)) >> 8,
            Some(_) => NS - 1,
            None => (mix_kmer(kmer) >> 60) as usize,
        }
    };

    // GPU kmer extraction is available when explicitly requested on huge inputs; CPU AVX2/AVX-512
    // rolling extraction avoids 192 MB unpinned PCIe download and is faster on <= 600k seqs.
    let gpu_eligible = contiguous && kp.kmers_per_seq <= 64 && kp.kmers_per_seq_scale == 0.0;
    let want_gpu = gpu_eligible && device == "gpu" && std::env::var_os("MMSF_GPU_KMER").is_some() && crate::gpu::gpu_available().is_some();
    let gpu_extracted = if want_gpu {
        match crate::gpu::gpu_kmer_extract(db, kp, &red) {
            Ok(v) => Some(v),
            Err(e) => {
                if device == "gpu" {
                    eprintln!("warning: GPU kmer extraction failed ({e}), falling back to CPU");
                }
                None
            }
        }
    } else {
        None
    };

    let (t1, total, mut super_bufs): (f64, usize, Vec<Vec<KmerPos16>>) = if let Some((gpu_kmers, gpu_cnt, stride)) = gpu_extracted {
        let t1 = t0.elapsed().as_secs_f64();
        let mut thread_hists: Vec<[usize; NS]> = vec![[0usize; NS]; threads];
        let per = n.div_ceil(threads);
        std::thread::scope(|s| {
            for (t, hist) in thread_hists.iter_mut().enumerate() {
                let lo = (t * per).min(n);
                let hi = ((t + 1) * per).min(n);
                let gk = &gpu_kmers;
                let gc = &gpu_cnt;
                s.spawn(move || {
                    for id in lo..hi {
                        let c = gc[id] as usize;
                        let base_idx = id * stride;
                        for j in 0..c {
                            hist[super_bucket(gk[base_idx + j].kmer)] += 1;
                        }
                    }
                });
            }
        });
        let mut sb_totals = [0usize; NS];
        let mut thread_offs: Vec<[usize; NS]> = vec![[0usize; NS]; threads];
        let mut total = 0usize;
        for sb in 0..NS {
            let mut off = 0usize;
            for t in 0..threads {
                thread_offs[t][sb] = off;
                off += thread_hists[t][sb];
            }
            sb_totals[sb] = off;
            total += off;
        }
        let mut super_bufs: Vec<Vec<KmerPos16>> = sb_totals
            .iter()
            .map(|&cnt| {
                let mut v = Vec::with_capacity(cnt);
                // SAFETY: every slot 0..cnt is written once by the scatter below.
                unsafe { v.set_len(cnt) };
                v
            })
            .collect();
        let sb_ptrs: [SendPtr<KmerPos16>; NS] = std::array::from_fn(|sb| SendPtr(super_bufs[sb].as_mut_ptr()));
        std::thread::scope(|s| {
            for t in 0..threads {
                let lo = (t * per).min(n);
                let hi = ((t + 1) * per).min(n);
                let mut offs = thread_offs[t];
                let sb_ptrs = &sb_ptrs;
                let gk = &gpu_kmers;
                let gc = &gpu_cnt;
                s.spawn(move || {
                    for id in lo..hi {
                        let c = gc[id] as usize;
                        let base_idx = id * stride;
                        for j in 0..c {
                            let e = gk[base_idx + j];
                            let sb = super_bucket(e.kmer);
                            let dst_idx = offs[sb];
                            offs[sb] = dst_idx + 1;
                            // SAFETY: disjoint per-thread ranges within each super-bucket.
                            unsafe { *sb_ptrs[sb].0.add(dst_idx) = e };
                        }
                    }
                });
            }
        });
        drop(gpu_kmers);
        drop(gpu_cnt);
        (t1, total, super_bufs)
    } else {
        // Phase 1: Extract directly into `NS` pre-sized super-buckets via tiny L2-resident
        // per-thread staging buffers, avoiding the 2-copy `thread_bufs` + `a` peak.
        let total_est: usize = (0..n)
            .map(|id| {
                let l = db.len[id] as usize;
                if l < span {
                    1
                } else {
                    let considered = ((kp.kmers_per_seq as i64 - 1) as f32 + kp.kmers_per_seq_scale * l as f32) as usize;
                    1 + considered.min(l - span + 1)
                }
            })
            .sum();
        let super_bufs: Vec<Mutex<Vec<KmerPos16>>> = (0..NS)
            .map(|sb| {
                let cap = if reg_limit.is_some() {
                    if sb + 1 < NS {
                        let reg_est = total_est.saturating_sub(n);
                        (reg_est / (NS - 1)) + (reg_est / ((NS - 1) * 8)).max(64)
                    } else {
                        n + (n / 8).max(64)
                    }
                } else {
                    (total_est / NS) + (total_est / (NS * 8)).max(64)
                };
                Mutex::new(Vec::with_capacity(cap))
            })
            .collect();

        let next_seq = AtomicUsize::new(0);
        let chunk = 512usize;
        std::thread::scope(|s| {
            for _ in 0..threads {
                let next_seq = &next_seq;
                let super_bufs = &super_bufs;
                let red = &red;
                let lut27 = &lut27;
                let pat = &pat;
                let mul_top = &mul_top;
                s.spawn(move || {
                    let mut scratch = ExtractScratch::new();
                    let mut local: Vec<Vec<KmerPos16>> = (0..NS).map(|_| Vec::with_capacity(LOCAL_CAP)).collect();
                    loop {
                        let start = next_seq.fetch_add(chunk, Ordering::Relaxed);
                        if start >= n {
                            break;
                        }
                        let end = (start + chunk).min(n);
                        for id in start..end {
                            let raw = db.raw_seq(id);
                            let seq_len = raw.len() as u16;
                            sequence_kmers_fast(raw, red, lut27, pat, contiguous, base, mul_top, kp, &mut scratch, |kmer, pos| {
                                let sb = super_bucket(kmer);
                                let lb = &mut local[sb];
                                lb.push(KmerPos16 { kmer, id: id as u32, seq_len, pos: pos as u16 });
                                if lb.len() == LOCAL_CAP {
                                    super_bufs[sb].lock().unwrap().extend_from_slice(lb);
                                    lb.clear();
                                }
                            });
                        }
                    }
                    for (sb, lb) in local.iter_mut().enumerate() {
                        if !lb.is_empty() {
                            super_bufs[sb].lock().unwrap().extend_from_slice(lb);
                            lb.clear();
                        }
                    }
                });
            }
        });
        let super_bufs: Vec<Vec<KmerPos16>> = super_bufs.into_iter().map(|m| m.into_inner().unwrap()).collect();
        let total: usize = super_bufs.iter().map(Vec::len).sum();
        let t1 = t0.elapsed().as_secs_f64();
        (t1, total, super_bufs)
    };
    let t2 = t0.elapsed().as_secs_f64();

    // Phase 2: Consume super-buckets one at a time, dropping each `src` before sorting/grouping.
    // Compacted edges overwrite processed `sub` slots in place (invariant: edges emitted <= kmers),
    // eliminating the simultaneous `a` + `edge_bufs` peak and per-thread arena bloat.
    let max_sb_len = super_bufs.iter().map(Vec::len).max().unwrap_or(0);
    let mut sub: Vec<KmerPos16> = Vec::with_capacity(max_sb_len);
    let mut edge_chunks: Vec<(Vec<Edge>, [usize; RB])> = Vec::with_capacity(NS);

    for sb in 0..NS {
        let src = std::mem::take(&mut super_bufs[sb]);
        let slen = src.len();
        if slen <= 1 {
            continue;
        }
        let use_threads = if slen < 4096 { 1 } else { threads };

        let mut fine_bounds = [0usize; NF + 1];
        // SAFETY: `sub` has capacity >= `max_sb_len >= slen`; every slot 0..slen is written below.
        unsafe { sub.set_len(slen) };
        if use_threads == 1 {
            let mut counts = [0usize; NF];
            for &e in &src {
                counts[fine_bucket(e.kmer)] += 1;
            }
            let mut sum = 0usize;
            for fb in 0..NF {
                fine_bounds[fb] = sum;
                sum += counts[fb];
                counts[fb] = fine_bounds[fb];
            }
            fine_bounds[NF] = sum;
            for &e in &src {
                let fb = fine_bucket(e.kmer);
                let idx = counts[fb];
                counts[fb] = idx + 1;
                sub[idx] = e;
            }
        } else {
            let mut fine_hists: Vec<[usize; NF]> = vec![[0usize; NF]; use_threads];
            let per = slen.div_ceil(use_threads);
            std::thread::scope(|s| {
                for (t, hist) in fine_hists.iter_mut().enumerate() {
                    let lo = (t * per).min(slen);
                    let hi = ((t + 1) * per).min(slen);
                    let slice = &src[lo..hi];
                    s.spawn(move || {
                        for &e in slice {
                            hist[fine_bucket(e.kmer)] += 1;
                        }
                    });
                }
            });
            let mut fine_offs: Vec<[usize; NF]> = vec![[0usize; NF]; use_threads];
            let mut sum = 0usize;
            for fb in 0..NF {
                fine_bounds[fb] = sum;
                for t in 0..use_threads {
                    fine_offs[t][fb] = sum;
                    sum += fine_hists[t][fb];
                }
            }
            fine_bounds[NF] = sum;
            let sub_ptr = SendPtr(sub.as_mut_ptr());
            std::thread::scope(|s| {
                for t in 0..use_threads {
                    let lo = (t * per).min(slen);
                    let hi = ((t + 1) * per).min(slen);
                    let slice = &src[lo..hi];
                    let mut offs = fine_offs[t];
                    let sub_ptr = &sub_ptr;
                    s.spawn(move || {
                        for &e in slice {
                            let fb = fine_bucket(e.kmer);
                            let idx = offs[fb];
                            offs[fb] = idx + 1;
                            // SAFETY: disjoint per-thread ranges within each fine bucket.
                            unsafe { *sub_ptr.0.add(idx) = e };
                        }
                    });
                }
            });
        }
        drop(src);

        let sort_bits = if reg_limit.is_some() && sb + 1 < NS { reg_bits } else { 64 };
        let mut fb_edge_counts = [0usize; NF];
        let mut chunk_rb_hist = [0usize; RB];
        let mut thread_rb_hists: Vec<[usize; RB]> = vec![[0usize; RB]; use_threads];
        let next_fb = AtomicUsize::new(0);
        let sub_ptr = SendPtr(sub.as_mut_ptr());
        let cnt_ptr = SendPtr(fb_edge_counts.as_mut_ptr());
        std::thread::scope(|s| {
            for rhist in thread_rb_hists.iter_mut() {
                let next_fb = &next_fb;
                let sub_ptr = &sub_ptr;
                let cnt_ptr = &cnt_ptr;
                let bounds = &fine_bounds;
                s.spawn(move || {
                    let mut tmp: Vec<KmerPos16> = Vec::new();
                    loop {
                        let fb = next_fb.fetch_add(1, Ordering::Relaxed);
                        if fb >= NF {
                            break;
                        }
                        let lo = bounds[fb];
                        let hi = bounds[fb + 1];
                        if hi <= lo + 1 {
                            continue;
                        }
                        // SAFETY: disjoint fine-bucket slices in `sub`.
                        let slice = unsafe { std::slice::from_raw_parts_mut(sub_ptr.0.add(lo), hi - lo) };
                        radix_sort_kmer16(slice, &mut tmp, sort_bits);

                        let mut w = 0usize;
                        let mut i = 0usize;
                        let m = slice.len();
                        while i < m {
                            let k = slice[i].kmer;
                            let mut j = i + 1;
                            while j < m && slice[j].kmer == k {
                                j += 1;
                            }
                            if j - i > 1 {
                                let mut rep = slice[i];
                                for &e in &slice[i + 1..j] {
                                    if e.seq_len > rep.seq_len
                                        || (e.seq_len == rep.seq_len && (e.id < rep.id || (e.id == rep.id && e.pos < rep.pos)))
                                    {
                                        rep = e;
                                    }
                                }
                                let rep_id = rep.id;
                                let rep_len = rep.seq_len as i32;
                                let rep_pos = rep.pos as i32;
                                let rb = rep_bucket(rep_id);
                                for idx in i..j {
                                    let e = slice[idx];
                                    let tlen = e.seq_len as i32;
                                    let diag = rep_pos - e.pos as i32;
                                    let can_extend = diag < 0 || diag > (rep_len - tlen);
                                    let covered = can_be_covered(kp.cov, kp.cov_mode, rep_len as f32, tlen as f32);
                                    if (!kp.include_only_extendable && covered) || (can_extend && kp.include_only_extendable) {
                                        rhist[rb] += 1;
                                        debug_assert!(w <= idx);
                                        slice[w] = pack_edge(rep_id, e.id, diag);
                                        w += 1;
                                    }
                                }
                            }
                            i = j;
                        }
                        // SAFETY: disjoint index `fb`.
                        unsafe { *cnt_ptr.0.add(fb) = w };
                    }
                });
            }
        });

        let mut fb_dst = [0usize; NF];
        let mut sb_edges = 0usize;
        for fb in 0..NF {
            fb_dst[fb] = sb_edges;
            sb_edges += fb_edge_counts[fb];
        }
        if sb_edges > 0 {
            for rhist in &thread_rb_hists {
                for rb in 0..RB {
                    chunk_rb_hist[rb] += rhist[rb];
                }
            }
            let mut chunk: Vec<Edge> = Vec::with_capacity(sb_edges);
            // SAFETY: every slot 0..sb_edges is written once by disjoint fine-bucket ranges below.
            unsafe { chunk.set_len(sb_edges) };
            if use_threads == 1 || sb_edges < 4096 {
                for fb in 0..NF {
                    let cnt = fb_edge_counts[fb];
                    if cnt > 0 {
                        let lo = fine_bounds[fb];
                        let dst = fb_dst[fb];
                        for j in 0..cnt {
                            chunk[dst + j] = unpack_edge(sub[lo + j]);
                        }
                    }
                }
            } else {
                let sub_ref = &sub;
                let c_ptr = SendPtr(chunk.as_mut_ptr());
                let fbounds = &fine_bounds;
                let fcnts = &fb_edge_counts;
                let fdst = &fb_dst;
                par_for(NF, use_threads, 1, |_, fb| {
                    let cnt = fcnts[fb];
                    if cnt == 0 {
                        return;
                    }
                    let lo = fbounds[fb];
                    let dst = fdst[fb];
                    let cp = &c_ptr;
                    for j in 0..cnt {
                        // SAFETY: disjoint destination range [dst..dst+cnt].
                        unsafe { *cp.0.add(dst + j) = unpack_edge(sub_ref[lo + j]) };
                    }
                });
            }
            edge_chunks.push((chunk, chunk_rb_hist));
        }
    }
    drop(super_bufs);
    drop(sub);
    let t3 = t0.elapsed().as_secs_f64();

    // Phase 3: Parallel scatter of Edges into `RB` rep-range buckets (replaces global `sort2`!).
    let n_chunks = edge_chunks.len();
    let mut rb_bounds = [0usize; RB + 1];
    let mut chunk_offs: Vec<[usize; RB]> = vec![[0usize; RB]; n_chunks];
    let mut total_edges = 0usize;
    for rb in 0..RB {
        rb_bounds[rb] = total_edges;
        for ci in 0..n_chunks {
            chunk_offs[ci][rb] = total_edges;
            total_edges += edge_chunks[ci].1[rb];
        }
    }
    rb_bounds[RB] = total_edges;

    let mut edges: Vec<Edge> = Vec::with_capacity(total_edges);
    // SAFETY: every slot 0..total_edges is written by exactly one worker below.
    unsafe { edges.set_len(total_edges) };
    if total_edges > 0 {
        let e_ptr = SendPtr(edges.as_mut_ptr());
        let ec_ref = &edge_chunks;
        let co_ref = &chunk_offs;
        par_for(n_chunks, threads, 1, |_, ci| {
            let mut offs = co_ref[ci];
            let e_ptr = &e_ptr;
            for &e in &ec_ref[ci].0 {
                let rb = rep_bucket(e.rep);
                let idx = offs[rb];
                offs[rb] = idx + 1;
                // SAFETY: disjoint prefix-sum ranges.
                unsafe { *e_ptr.0.add(idx) = e };
            }
        });
    }
    drop(edge_chunks);
    let t4 = t0.elapsed().as_secs_f64();

    // Phase 4a: Parallel per-rep-bucket counting sort + per-rep (id, diag) sort into one
    // globally sorted `sorted: Vec<(u32, i32)>` + `rep_ranges[r] = (start, end)`.
    let mut sorted: Vec<(u32, i32)> = Vec::with_capacity(total_edges);
    // SAFETY: every slot 0..total_edges is written once in Phase 4a below.
    unsafe { sorted.set_len(total_edges) };
    let mut rep_ranges: Vec<(u32, u32)> = vec![(0, 0); n];
    let s_ptr = SendPtr(sorted.as_mut_ptr());
    let rr_ptr = SendPtr(rep_ranges.as_mut_ptr());
    let e_ptr = SendPtr(edges.as_ptr() as *mut Edge);
    let rstep = 1usize << rep_shift;
    par_for(RB, threads, 1, |_, rb| {
        let sp = &s_ptr;
        let rrp = &rr_ptr;
        let ep = &e_ptr;
        let rep_lo = rb * rstep;
        if rep_lo >= n {
            return;
        }
        let rep_hi = if rb == RB - 1 { n } else { ((rb + 1) * rstep).min(n) };
        let rlen = rep_hi - rep_lo;
        let elo = rb_bounds[rb];
        let ehi = rb_bounds[rb + 1];
        if elo == ehi {
            return;
        }
        // SAFETY: disjoint ranges [elo..ehi] and [rep_lo..rep_hi] per rb.
        let slice = unsafe { std::slice::from_raw_parts(ep.0.add(elo), ehi - elo) };
        let dst = unsafe { std::slice::from_raw_parts_mut(sp.0.add(elo), ehi - elo) };
        let mut cnt = vec![0u32; rlen + 1];
        for e in slice {
            cnt[(e.rep as usize - rep_lo) + 1] += 1;
        }
        for i in 1..=rlen {
            cnt[i] += cnt[i - 1];
        }
        let mut cursor = cnt[..rlen].to_vec();
        for e in slice {
            let ri = e.rep as usize - rep_lo;
            let pos = cursor[ri] as usize;
            cursor[ri] = (pos + 1) as u32;
            dst[pos] = (e.id, e.diag);
        }
        for ri in 0..rlen {
            let s0 = cnt[ri] as usize;
            let s1 = cnt[ri + 1] as usize;
            if s1 > s0 {
                if s1 - s0 > 1 {
                    dst[s0..s1].sort_unstable();
                }
                unsafe { *rrp.0.add(rep_lo + ri) = ((elo + s0) as u32, (elo + s1) as u32) };
            }
        }
    });
    drop(edges);

    // Phase 4b: Parallel diagonal-mode reduction reproducing upstream `writeKmerMatcherResult`
    // (including its boundary scan across equal consecutive `id`s in the global sorted array).
    let mut out: Vec<Vec<PrefHit>> = vec![Vec::new(); n];
    let out_ptr = SendPtr(out.as_mut_ptr());
    let sorted_ref = &sorted;
    let rr_ref = &rep_ranges;
    par_for(n, threads, 512, |_, r| {
        let op = &out_ptr;
        let (s0, s1) = rr_ref[r];
        let s0 = s0 as usize;
        let s1 = s1 as usize;
        let mut cap = 1usize;
        if s1 > s0 {
            let mut last = u32::MAX;
            for &(target, _) in &sorted_ref[s0..s1] {
                if target != r as u32 && target != last {
                    cap += 1;
                }
                last = target;
            }
        }
        let mut cur = Vec::with_capacity(cap);
        cur.push(PrefHit { target: r as u32, score: 0, diag: 0 });
        if s1 > s0 {
            let mut last_target = u32::MAX;
            let mut k = s0;
            while k < s1 {
                let target = sorted_ref[k].0;
                if target != r as u32 && last_target != target {
                    let mut prev_diag = sorted_ref[k].1;
                    let mut best_diag = prev_diag;
                    let mut max_diag = 0usize;
                    let mut diag_cnt = 0usize;
                    let mut top = 0i32;
                    let mut off = 0usize;
                    while k + off < total_edges && sorted_ref[k + off].0 == target {
                        let p = sorted_ref[k + off].1;
                        if prev_diag == p {
                            diag_cnt += 1;
                        } else {
                            diag_cnt = 1;
                        }
                        if diag_cnt >= max_diag {
                            best_diag = p;
                            max_diag = diag_cnt;
                        }
                        prev_diag = p;
                        off += 1;
                        top += 1;
                    }
                    cur.push(PrefHit { target, score: top, diag: best_diag as i16 as i32 });
                    last_target = target;
                    k += off.min(s1 - k);
                } else {
                    last_target = target;
                    k += 1;
                }
            }
        }
        // SAFETY: disjoint index r.
        unsafe { *op.0.add(r) = cur };
    });
    let t5 = t0.elapsed().as_secs_f64();
    if prof {
        let n_out: usize = out.iter().map(|v| v.len()).sum();
        eprintln!(
            "  [prof kmermatcher] kmers={total} grouped={total_edges} edges={n_out} | extract={:.3}s msd_scatter={:.3}s sort1+group={:.3}s rep_scatter={:.3}s write={:.3}s",
            t1, t2 - t1, t3 - t2, t4 - t3, t5 - t4
        );
    }
    out
}

/// Fallback for sequences longer than 65,535 residues (rare).
fn kmermatcher_wide(db: &SeqDb, kp: &KmerParams, threads: usize) -> Vec<Vec<PrefHit>> {
    #[derive(Clone, Copy)]
    struct KpWide {
        kmer: u64,
        id: u32,
        seq_len: i32,
        pos: i32,
    }
    let n = db.n();
    let red = ReducedAlphabet::blosum62(kp.alph_size);
    let lut27 = build_lut27(&red.aa2num, red.x_code);
    let pat = spaced_pattern(kp.kmer_size, kp.spaced);
    let contiguous = !kp.spaced;
    let base = (red.size - 1) as u64;
    let pow_km1 = base.wrapping_pow((kp.kmer_size.saturating_sub(1)) as u32);
    let mut mul_top = [0u64; 32];
    for (c, mt) in mul_top.iter_mut().enumerate() {
        *mt = (c as u64).wrapping_mul(pow_km1);
    }
    let threads = effective_threads(threads);
    let parts: Vec<Vec<KpWide>> = crate::util::par_map(n.div_ceil(1024), threads, 1, |_, c| {
        let mut out = Vec::new();
        let mut scratch = ExtractScratch::new();
        for id in c * 1024..((c + 1) * 1024).min(n) {
            let raw = db.raw_seq(id);
            let sl = raw.len() as i32;
            sequence_kmers_fast(raw, &red, &lut27, &pat, contiguous, base, &mul_top, kp, &mut scratch, |kmer, pos| {
                out.push(KpWide { kmer, id: id as u32, seq_len: sl, pos: pos as i32 });
            });
        }
        out
    });
    let mut a: Vec<KpWide> = parts.into_iter().flatten().collect();
    super::psort::par_sort_by_key(&mut a, threads, |e| (e.kmer, std::cmp::Reverse(e.seq_len), e.id, e.pos));
    let mut edges: Vec<Edge> = Vec::new();
    let mut i = 0;
    while i < a.len() {
        let k = a[i].kmer;
        let mut j = i + 1;
        while j < a.len() && a[j].kmer == k {
            j += 1;
        }
        if j - i > 1 {
            let rep = a[i];
            for &e in &a[i..j] {
                let diag = rep.pos - e.pos;
                let can_extend = diag < 0 || diag > (rep.seq_len - e.seq_len);
                let covered = can_be_covered(kp.cov, kp.cov_mode, rep.seq_len as f32, e.seq_len as f32);
                if (!kp.include_only_extendable && covered) || (can_extend && kp.include_only_extendable) {
                    edges.push(Edge { rep: rep.id, id: e.id, diag });
                }
            }
        }
        i = j;
    }
    super::psort::par_sort_by_key(&mut edges, threads, |e| (e.rep, e.id, e.diag));
    let mut out: Vec<Vec<PrefHit>> = (0..n).map(|k| vec![PrefHit { target: k as u32, score: 0, diag: 0 }]).collect();
    let mut idx = 0;
    let total_e = edges.len();
    while idx < total_e {
        let rep = edges[idx].rep;
        let cur = &mut out[rep as usize];
        let mut last_target = u32::MAX;
        while idx < total_e && edges[idx].rep == rep {
            let target = edges[idx].id;
            if target != rep && last_target != target {
                let mut prev_diag = edges[idx].diag;
                let mut best_diag = prev_diag;
                let mut max_diag = 0usize;
                let mut diag_cnt = 0usize;
                let mut top = 0i32;
                let mut off = 0usize;
                while idx + off < total_e && edges[idx + off].id == target {
                    let p = edges[idx + off].diag;
                    if prev_diag == p {
                        diag_cnt += 1;
                    } else {
                        diag_cnt = 1;
                    }
                    if diag_cnt >= max_diag {
                        best_diag = p;
                        max_diag = diag_cnt;
                    }
                    prev_diag = p;
                    top += 1;
                    off += 1;
                }
                cur.push(PrefHit { target, score: top, diag: best_diag as i16 as i32 });
                last_target = target;
            } else {
                last_target = target;
            }
            idx += 1;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simd_aa2num_matches_scalar_all_bytes() {
        let red = ReducedAlphabet::blosum62(13);
        let lut27 = build_lut27(&red.aa2num, red.x_code);
        let all: Vec<u8> = (0u8..=255).collect();
        let mut dst = vec![0u8; 256];
        translate_aa_simd(&all, &mut dst, &lut27, &red.aa2num);
        for (b, &d) in dst.iter().enumerate() {
            assert_eq!(d, red.aa2num[b], "mismatch at byte {b:#x} ({:?})", b as u8 as char);
        }
    }

    #[test]
    fn pack_edge_roundtrips_extremes() {
        for (rep, id, diag) in [
            (0u32, 0u32, 0i32),
            (u32::MAX, 123456, -65535),
            (42, u32::MAX, 65535),
            (7, 9, i32::MIN),
            (9, 7, i32::MAX),
        ] {
            let e = unpack_edge(pack_edge(rep, id, diag));
            assert_eq!((e.rep, e.id, e.diag), (rep, id, diag));
        }
    }

    #[test]
    fn kmermatcher_matches_wide_reference_and_exact_capacities() {
        let m = crate::matrix::SubMatrix::blosum62(2.0, 0.0);
        let alph = b"ACDEFGHIKLMNPQRSTVWY";
        let mut seed = 0x1234_5678u64;
        let mut next_u64 = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            seed
        };
        let mut fasta = Vec::new();
        let mut base_seqs: Vec<Vec<u8>> = Vec::new();
        for g in 0..24usize {
            let len = 45 + (g % 5) * 20;
            let seq: Vec<u8> = (0..len).map(|_| alph[(next_u64() >> 32) as usize % alph.len()]).collect();
            base_seqs.push(seq);
        }
        for i in 0..420usize {
            let mut seq = base_seqs[i % base_seqs.len()].clone();
            if i >= 24 && i % 3 != 0 {
                let mut_pos = (next_u64() >> 32) as usize % seq.len();
                seq[mut_pos] = alph[(next_u64() >> 32) as usize % alph.len()];
            }
            if i % 11 == 0 {
                let trim = (next_u64() >> 32) as usize % 6;
                seq.truncate(seq.len().saturating_sub(trim));
            }
            if i % 19 == 0 {
                seq.insert(0, b'X');
            }
            fasta.extend_from_slice(format!(">seq_{i}\n").as_bytes());
            fasta.extend_from_slice(&seq);
            fasta.push(b'\n');
        }
        // Include a short sequence (< k) and a skewed identical-sequence block.
        fasta.extend_from_slice(b">tiny\nACDE\n");
        for i in 0..40usize {
            fasta.extend_from_slice(format!(">dup_{i}\n").as_bytes());
            fasta.extend_from_slice(&base_seqs[0]);
            fasta.push(b'\n');
        }
        let db = SeqDb::parse_fasta(&fasta, &m).unwrap();
        for &(kmer_size, alph_size, spaced, extendable) in &[
            (10, 13, false, false),
            (10, 13, true, false),
            (10, 13, false, true),
            (14, 21, false, false),
        ] {
            let kp = KmerParams {
                kmer_size,
                alph_size,
                spaced,
                kmers_per_seq: 20,
                kmers_per_seq_scale: 0.0,
                hash_shift: 67,
                cov: 0.8,
                cov_mode: 0,
                include_only_extendable: extendable,
            };
            let ref_out = kmermatcher_wide(&db, &kp, 1);
            for &threads in &[1usize, 4, 8] {
                let got = kmermatcher(&db, &kp, threads);
                assert_eq!(got, ref_out, "mismatch for k={kmer_size} a={alph_size} spaced={spaced} extendable={extendable} threads={threads}");
                assert!(got.iter().all(|v| v.capacity() == v.len()), "over-allocated output vec");
            }
        }
    }
}
