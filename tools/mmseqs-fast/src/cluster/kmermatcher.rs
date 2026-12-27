//! Port of MMseqs2 `kmermatcher` (linclust step 1) for amino acids, single in-memory split.
//!
//! Optimized with:
//! - Runtime-dispatched AVX-512 / AVX2 ASCII->reduced-alphabet translation (`csrc/kmer_*.c`)
//! - O(1)-per-residue backwards rolling polynomial k-mer encoding for contiguous k-mers
//! - Zero-256KB-memset max-heap exact top-`m` k-mer selection
//! - Compact 16-byte `KmerPos16` (for `max_len <= 65535`) and 12-byte `Edge`
//! - Parallel MSD-bucketed extraction -> L2-resident LSD radix sort + fused `assign_group`
//!   -> parallel `rep`-bucketed counting sort & diagonal-mode reduction (no global `sort2`).

use super::cov::can_be_covered;
use super::hash::{seq_hash, xxh64_u64};
use super::reduced::{Mat, ReducedAlphabet};
use crate::params::Params;
use crate::prefilter::PrefHit;
use crate::seqdb::SeqDb;
use crate::util::{effective_threads, par_for, SendPtr};
use std::sync::atomic::{AtomicUsize, Ordering};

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
    probabilities: Vec<f32>,
    scales: Vec<f64>,
    /// Valid k-mers collected for current sequence: `(idx, pos, hash16)`.
    /// Stored in descending `pos` order for contiguous k-mers (iterated `.rev()`),
    /// or ascending `pos` order for spaced k-mers.
    kmers: Vec<(u64, u32, u16)>,
    heap: Vec<u16>,
}

impl ExtractScratch {
    pub(crate) fn new() -> Self {
        Self {
            num: Vec::with_capacity(1024), kmers: Vec::with_capacity(1024), heap: Vec::with_capacity(64),
            probabilities: Vec::new(), scales: Vec::new(),
        }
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
    mask: Option<(&Mat, f32)>,
    hash_whole: bool,
    scratch: &mut ExtractScratch,
    mut emit: F,
) {
    let l = raw.len();
    scratch.num.resize(l, 0);
    translate_aa_simd(raw, &mut scratch.num, lut27, &red.aa2num);
    if let Some((ratios, threshold)) = mask {
        // Mask after reducing the alphabet and before selecting the lowest
        // hashes. Modifying the alignment sequences would also change scores.
        if l > 0 {
            crate::prefilter::tantan::probabilities_ws(
                &scratch.num, ratios, &mut scratch.probabilities, &mut scratch.scales,
            );
            for (letter, &prob) in scratch.num.iter_mut().zip(&scratch.probabilities) {
                if prob >= threshold {
                    *letter = red.x_code;
                }
            }
        }
    } else if hash_whole {
        // Preserve the clustering and unmasked fast paths.
        emit(xxh64_u64(seq_hash(&scratch.num), kp.hash_shift), 0);
    }
    let num = &scratch.num;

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
    let contiguous = !kp.spaced;
    let base = (red.size - 1) as u64;
    let pow_km1 = base.wrapping_pow((kp.kmer_size.saturating_sub(1)) as u32);
    let mut mul_top = [0u64; 32];
    for (c, mt) in mul_top.iter_mut().enumerate() {
        *mt = (c as u64).wrapping_mul(pow_km1);
    }

    // Choose 8-bit MSD bucket shift matching the active bit width of regular k-mers.
    let msd_shift: u32 = match base.checked_pow(kp.kmer_size as u32) {
        Some(max_v) if max_v > 256 => (64 - (max_v - 1).leading_zeros()).saturating_sub(8),
        _ => 56,
    };
    let kmer_bucket = |kmer: u64| -> usize { ((kmer >> msd_shift).min(255)) as usize };

    let threads = effective_threads(threads);
    const NB: usize = 256;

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

    let (t1, total, bucket_bounds, mut a) = if let Some((gpu_kmers, gpu_cnt, stride)) = gpu_extracted {
        let t1 = t0.elapsed().as_secs_f64();
        // Parallel 256-bucket histogram over GPU-extracted k-mers, then parallel MSD scatter.
        let mut thread_hists: Vec<[usize; NB]> = vec![[0usize; NB]; threads];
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
                            hist[kmer_bucket(gk[base_idx + j].kmer)] += 1;
                        }
                    }
                });
            }
        });
        let mut bucket_bounds = [0usize; NB + 1];
        let mut thread_offs: Vec<[usize; NB]> = vec![[0usize; NB]; threads];
        let mut total = 0usize;
        for b in 0..NB {
            bucket_bounds[b] = total;
            for t in 0..threads {
                thread_offs[t][b] = total;
                total += thread_hists[t][b];
            }
        }
        bucket_bounds[NB] = total;
        let mut a: Vec<KmerPos16> = Vec::with_capacity(total);
        // SAFETY: every slot 0..total is written once by scatter below.
        unsafe { a.set_len(total) };
        {
            let a_ptr = SendPtr(a.as_mut_ptr());
            std::thread::scope(|s| {
                for t in 0..threads {
                    let lo = (t * per).min(n);
                    let hi = ((t + 1) * per).min(n);
                    let mut offs = thread_offs[t];
                    let a_ptr = &a_ptr;
                    let gk = &gpu_kmers;
                    let gc = &gpu_cnt;
                    s.spawn(move || {
                        for id in lo..hi {
                            let c = gc[id] as usize;
                            let base_idx = id * stride;
                            for j in 0..c {
                                let e = gk[base_idx + j];
                                let b = kmer_bucket(e.kmer);
                                let dst_idx = offs[b];
                                offs[b] = dst_idx + 1;
                                unsafe { *a_ptr.0.add(dst_idx) = e };
                            }
                        }
                    });
                }
            });
        }
        (t1, total, bucket_bounds, a)
    } else {
        // Phase 1: Parallel CPU extraction into per-thread buffers + 256-bucket MSD histograms.
        let mut thread_bufs: Vec<Vec<KmerPos16>> = (0..threads)
            .map(|_| Vec::with_capacity((n / threads + 64) * (kp.kmers_per_seq + 1)))
            .collect();
        let mut thread_hists: Vec<[usize; NB]> = vec![[0usize; NB]; threads];

        let next_seq = AtomicUsize::new(0);
        let chunk = 512usize;
        std::thread::scope(|s| {
            let mut rem_bufs = thread_bufs.as_mut_slice();
            let mut rem_hists = thread_hists.as_mut_slice();
            for _ in 0..threads {
                let (buf, rest_b) = rem_bufs.split_first_mut().unwrap();
                rem_bufs = rest_b;
                let (hist, rest_h) = rem_hists.split_first_mut().unwrap();
                rem_hists = rest_h;
                let next_seq = &next_seq;
                let red = &red;
                let lut27 = &lut27;
                let pat = &pat;
                let mul_top = &mul_top;
                s.spawn(move || {
                    let mut scratch = ExtractScratch::new();
                    loop {
                        let start = next_seq.fetch_add(chunk, Ordering::Relaxed);
                        if start >= n {
                            break;
                        }
                        let end = (start + chunk).min(n);
                        for id in start..end {
                            let raw = db.raw_seq(id);
                            let seq_len = raw.len() as u16;
                            sequence_kmers_fast(raw, red, lut27, pat, contiguous, base, mul_top, kp, None, true, &mut scratch, |kmer, pos| {
                                hist[kmer_bucket(kmer)] += 1;
                                buf.push(KmerPos16 { kmer, id: id as u32, seq_len, pos: pos as u16 });
                            });
                        }
                    }
                });
            }
        });
        let t1 = t0.elapsed().as_secs_f64();

        let mut bucket_bounds = [0usize; NB + 1];
        let mut thread_offs: Vec<[usize; NB]> = vec![[0usize; NB]; threads];
        let mut total = 0usize;
        for b in 0..NB {
            bucket_bounds[b] = total;
            for t in 0..threads {
                thread_offs[t][b] = total;
                total += thread_hists[t][b];
            }
        }
        bucket_bounds[NB] = total;

        let mut a: Vec<KmerPos16> = Vec::with_capacity(total);
        // SAFETY: every slot 0..total is written by exactly one thread in the scatter below.
        unsafe { a.set_len(total) };
        {
            let a_ptr = SendPtr(a.as_mut_ptr());
            std::thread::scope(|s| {
                for t in 0..threads {
                    let src = &thread_bufs[t];
                    let mut offs = thread_offs[t];
                    let a_ptr = &a_ptr;
                    s.spawn(move || {
                        for &e in src {
                            let b = kmer_bucket(e.kmer);
                            let dst_idx = offs[b];
                            offs[b] = dst_idx + 1;
                            // SAFETY: disjoint ranges by prefix sum.
                            unsafe { *a_ptr.0.add(dst_idx) = e };
                        }
                    });
                }
            });
        }
        drop(thread_bufs);
        (t1, total, bucket_bounds, a)
    };
    let t2 = t0.elapsed().as_secs_f64();

    // Phase 2: Parallel per-bucket LSD radix sort + fused `assign_group` -> per-thread Edge buffers
    // with 256-bucket `rep` histograms.
    const RB: usize = 256;
    let rep_shift: u32 = n.next_power_of_two().trailing_zeros().saturating_sub(8);
    let rep_bucket = |rep: u32| -> usize { ((rep as usize) >> rep_shift).min(RB - 1) };

    let mut edge_bufs: Vec<Vec<Edge>> = (0..threads).map(|_| Vec::with_capacity(total / (threads * 2) + 1024)).collect();
    let mut edge_hists: Vec<[usize; RB]> = vec![[0usize; RB]; threads];
    let next_b = AtomicUsize::new(0);
    let a_ptr = SendPtr(a.as_mut_ptr());
    std::thread::scope(|s| {
        let mut rem_eb = edge_bufs.as_mut_slice();
        let mut rem_eh = edge_hists.as_mut_slice();
        for _ in 0..threads {
            let (ebuf, rest_eb) = rem_eb.split_first_mut().unwrap();
            rem_eb = rest_eb;
            let (ehist, rest_eh) = rem_eh.split_first_mut().unwrap();
            rem_eh = rest_eh;
            let next_b = &next_b;
            let a_ptr = &a_ptr;
            let bounds = &bucket_bounds;
            s.spawn(move || {
                let mut tmp: Vec<KmerPos16> = Vec::new();
                loop {
                    let b = next_b.fetch_add(1, Ordering::Relaxed);
                    if b >= NB {
                        break;
                    }
                    let lo = bounds[b];
                    let hi = bounds[b + 1];
                    if hi <= lo + 1 {
                        continue;
                    }
                    // SAFETY: disjoint bucket slices.
                    let slice = unsafe { std::slice::from_raw_parts_mut(a_ptr.0.add(lo), hi - lo) };
                    let sort_bits = if b < 255 { msd_shift } else { 64 };
                    radix_sort_kmer16(slice, &mut tmp, sort_bits);

                    // Fused assign_group on this bucket.
                    let mut i = 0usize;
                    let m = slice.len();
                    while i < m {
                        let k = slice[i].kmer;
                        let mut j = i + 1;
                        while j < m && slice[j].kmer == k {
                            j += 1;
                        }
                        if j - i > 1 {
                            // Find representative: max seq_len, tie-break min id, tie-break min pos.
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
                            for &e in &slice[i..j] {
                                let tlen = e.seq_len as i32;
                                let diag = rep_pos - e.pos as i32;
                                let can_extend = diag < 0 || diag > (rep_len - tlen);
                                let covered = can_be_covered(kp.cov, kp.cov_mode, rep_len as f32, tlen as f32);
                                if (!kp.include_only_extendable && covered) || (can_extend && kp.include_only_extendable) {
                                    ehist[rb] += 1;
                                    ebuf.push(Edge { rep: rep_id, id: e.id, diag });
                                }
                            }
                        }
                        i = j;
                    }
                }
            });
        }
    });
    drop(a);
    let t3 = t0.elapsed().as_secs_f64();

    // Phase 3: Parallel scatter of Edges into `RB` rep-range buckets (replaces global `sort2`!).
    let mut rb_bounds = [0usize; RB + 1];
    let mut e_offs: Vec<[usize; RB]> = vec![[0usize; RB]; threads];
    let mut total_edges = 0usize;
    for rb in 0..RB {
        rb_bounds[rb] = total_edges;
        for t in 0..threads {
            e_offs[t][rb] = total_edges;
            total_edges += edge_hists[t][rb];
        }
    }
    rb_bounds[RB] = total_edges;

    let mut edges: Vec<Edge> = Vec::with_capacity(total_edges);
    // SAFETY: every slot 0..total_edges is written by exactly one thread below.
    unsafe { edges.set_len(total_edges) };
    {
        let e_ptr = SendPtr(edges.as_mut_ptr());
        std::thread::scope(|s| {
            for t in 0..threads {
                let src = &edge_bufs[t];
                let mut offs = e_offs[t];
                let e_ptr = &e_ptr;
                s.spawn(move || {
                    for &e in src {
                        let rb = rep_bucket(e.rep);
                        let idx = offs[rb];
                        offs[rb] = idx + 1;
                        // SAFETY: disjoint prefix-sum ranges.
                        unsafe { *e_ptr.0.add(idx) = e };
                    }
                });
            }
        });
    }
    drop(edge_bufs);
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
        let mut cur = Vec::with_capacity(1 + (s1 - s0).min(16));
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
            sequence_kmers_fast(raw, &red, &lut27, &pat, contiguous, base, &mul_top, kp, None, true, &mut scratch, |kmer, pos| {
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
}
