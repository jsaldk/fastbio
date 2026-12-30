//! Fast exact 6-mer (sextet) all-pairs distance matrix builder.
//!
//! Ports the four exact algorithms from `yih0nk/fast-mafft` v10 (`sextetfast`,
//! `disttbfast.c`) into Rust + x86 AVX2/SSE2/POPCNT, writing directly into a
//! single-slab [`DistanceMatrix`]:
//! - Kind 1 (DNA, `4^6 = 4096`): 4×4 tiled `u8` saturated composition tables
//!   using AVX2 `vpsadbw` (or SSE2 `psadbw`) with exact sorted overflow
//!   correction for counts `>= 255`.
//! - Kind 4 (Protein, `6^6 = 46656`, cost-selected): top-`K` (`<= 1024`,
//!   multiple of 64) most frequent `(tuple, occurrence)` elements encoded as
//!   dense `u64` bitmasks (`AND` + hardware `POPCNT`) plus a flat CSR inverted
//!   index for residual occurrences.
//! - Kind 3 (Protein, cost-selected): flat CSR inverted index `(row << cb) | c`
//!   with precomputed per-entry starting positions (`ppos`, zero binary search).
//! - Kind 2 (Fallback): dense `u16[46656]` per-thread lookup table with 2-way
//!   unrolled sparse tuple-list scan.
//!
//! All four kinds share a precomputed `lenfac` lookup table when sequence
//! lengths span `< 512` values and produce bit-for-bit identical IEEE-754
//! `f64` distances to [`super::ktuple_distance_typed`].

use std::sync::atomic::{AtomicUsize, Ordering};

use rayon::prelude::*;

use super::{compute_lenfac, DistanceMatrix};

const DNA_TW: usize = 4096;
const PROT_TW: usize = 46656;
const SEXTET_SR: usize = 16; // DNA rows per job (multiple of 4)
const SEXTET_LR: usize = 4; // Protein rows per job
const SEXTET_LFMAX: usize = 512;
const SEXTET_KD: usize = 8; // max occurrences per tuple eligible for dense bitmask (e < 7)
const SEXTET_DMAX: usize = 1024; // max dense elements (16 u64 words)

/// Lookup table matching `distance::amino_group`: `0..6` or `255` (skip).
const AMINO_GRP: [u8; 256] = {
    let mut t = [255u8; 256];
    const fn set(t: &mut [u8; 256], c: u8, g: u8) {
        t[c as usize] = g;
        t[c.to_ascii_lowercase() as usize] = g;
    }
    set(&mut t, b'A', 0);
    set(&mut t, b'G', 0);
    set(&mut t, b'P', 0);
    set(&mut t, b'S', 0);
    set(&mut t, b'T', 0);
    set(&mut t, b'I', 1);
    set(&mut t, b'L', 1);
    set(&mut t, b'M', 1);
    set(&mut t, b'V', 1);
    set(&mut t, b'J', 1);
    set(&mut t, b'N', 2);
    set(&mut t, b'D', 2);
    set(&mut t, b'Q', 2);
    set(&mut t, b'E', 2);
    set(&mut t, b'B', 2);
    set(&mut t, b'Z', 2);
    set(&mut t, b'R', 3);
    set(&mut t, b'H', 3);
    set(&mut t, b'K', 3);
    set(&mut t, b'F', 4);
    set(&mut t, b'W', 4);
    set(&mut t, b'Y', 4);
    set(&mut t, b'C', 5);
    t
};

/// Lookup table matching `distance::nuc_group`: `0..4` or `255` (skip).
const NUC_GRP: [u8; 256] = {
    let mut t = [255u8; 256];
    t[b'A' as usize] = 0;
    t[b'a' as usize] = 0;
    t[b'C' as usize] = 1;
    t[b'c' as usize] = 1;
    t[b'G' as usize] = 2;
    t[b'g' as usize] = 2;
    t[b'T' as usize] = 3;
    t[b't' as usize] = 3;
    t[b'U' as usize] = 3;
    t[b'u' as usize] = 3;
    t
};

#[derive(Clone, Copy)]
struct SendMutPtr(*mut f64);
impl SendMutPtr {
    #[inline]
    fn ptr(&self) -> *mut f64 {
        self.0
    }
}
unsafe impl Send for SendMutPtr {}
unsafe impl Sync for SendMutPtr {}

/// 32-byte aligned block so DNA 4096-byte tables are guaranteed AVX2-aligned.
#[repr(C, align(32))]
#[derive(Clone, Copy)]
struct Align32([u8; 32]);

/// Precomputed `lenfac` table when non-empty sequence lengths span `< 512`.
struct LenfacTable {
    is_dna: bool,
    lo: usize,
    lfn: usize,
    tab: Vec<f64>,
}

impl LenfacTable {
    fn new(nogap: &[usize], self_cnt: &[u32], is_dna: bool, disable: bool) -> Self {
        if disable {
            return Self { is_dna, lo: 0, lfn: 0, tab: Vec::new() };
        }
        let mut lo = usize::MAX;
        let mut hi = 0usize;
        for (&len, &sc) in nogap.iter().zip(self_cnt.iter()) {
            if sc > 0 {
                if len < lo {
                    lo = len;
                }
                if len > hi {
                    hi = len;
                }
            }
        }
        if lo <= hi && hi - lo < SEXTET_LFMAX {
            let lfn = hi - lo + 1;
            let mut tab = vec![0.0f64; lfn * lfn];
            let (b, c) = if is_dna { (2500.0, 2500.0) } else { (10000.0, 10000.0) };
            for a in 0..lfn {
                let la = (lo + a) as f64;
                for bb in 0..lfn {
                    let lb = (lo + bb) as f64;
                    tab[a * lfn + bb] = compute_lenfac(la, lb, 0.01, b, c, 0.1);
                }
            }
            Self { is_dna, lo, lfn, tab }
        } else {
            Self { is_dna, lo: 0, lfn: 0, tab: Vec::new() }
        }
    }

    #[inline(always)]
    fn get(&self, li: usize, lj: usize) -> f64 {
        if !self.tab.is_empty() {
            // SAFETY: callers only query `get` when `self_cnt[i] > 0 && self_cnt[j] > 0`,
            // which guarantees `lo <= li <= lo + lfn - 1` and `lo <= lj <= lo + lfn - 1`.
            let idx = (li - self.lo) * self.lfn + (lj - self.lo);
            unsafe { *self.tab.get_unchecked(idx) }
        } else if self.is_dna {
            compute_lenfac(li as f64, lj as f64, 0.01, 2500.0, 2500.0, 0.1)
        } else {
            compute_lenfac(li as f64, lj as f64, 0.01, 10000.0, 10000.0, 0.1)
        }
    }
}

#[inline(always)]
fn calc_dist(common: u32, si: u32, sj: u32, li: usize, lj: usize, lf: &LenfacTable) -> f64 {
    let bunbo = si.min(sj);
    if bunbo == 0 {
        2.0
    } else {
        let factor = lf.get(li, lj);
        (1.0 - common as f64 / bunbo as f64) * factor * 2.0
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct SextetMode {
    pub use_ref: bool,
    pub force_list: bool,
    pub force_inv: bool,
    pub force_dense: bool,
    pub no_inv: bool,
    pub no_dense: bool,
    pub scalar: bool,
    pub no_lftab: bool,
    pub check: bool,
}

impl SextetMode {
    pub fn from_env() -> Self {
        let mut m = Self::default();
        if let Ok(s) = std::env::var("FASTBIO_MAFFT_SEXTET") {
            let low = s.to_ascii_lowercase();
            for tok in low.split(|c: char| c == ',' || c == ':' || c.is_whitespace()) {
                match tok {
                    "ref" | "0" | "off" => m.use_ref = true,
                    "list" | "kind2" => m.force_list = true,
                    "inv" | "kind3" => m.force_inv = true,
                    "dense" | "kind4" => m.force_dense = true,
                    "noinv" => m.no_inv = true,
                    "nodense" => m.no_dense = true,
                    "scalar" => m.scalar = true,
                    "nolftab" => m.no_lftab = true,
                    "check" => m.check = true,
                    _ => {}
                }
            }
        }
        if matches!(std::env::var("FASTBIO_MAFFT_SEXTET_CHECK").as_deref(), Ok("1")) {
            m.check = true;
        }
        m
    }
}

/// Build the full symmetric upper-triangle 6-mer [`DistanceMatrix`] from raw
/// unaligned sequences, matching [`super::ktuple_distance_typed`] (`k = 6`)
/// bit-for-bit.
///
/// Returns `None` if `FASTBIO_MAFFT_SEXTET=ref` is set or if an extreme input
/// has a single 6-mer occurring `> 65535` times in a protein sequence (caller
/// falls back to [`super::ktuple_fill_row`]).
pub fn sextet_distance_matrix(sequences: &[Vec<u8>], is_nucleotide: bool) -> Option<DistanceMatrix> {
    let mode = SextetMode::from_env();
    if mode.use_ref {
        return None;
    }
    sextet_distance_matrix_with_mode(sequences, is_nucleotide, mode)
}

pub fn sextet_distance_matrix_with_mode(
    sequences: &[Vec<u8>],
    is_nucleotide: bool,
    mode: SextetMode,
) -> Option<DistanceMatrix> {
    let n = sequences.len();
    if n <= 1 {
        return Some(DistanceMatrix::new(n));
    }

    let dm = if is_nucleotide && !mode.force_list && !mode.force_inv && !mode.force_dense {
        run_dna_kind1(sequences, mode)
    } else if !is_nucleotide {
        run_protein_kinds234(sequences, mode)?
    } else {
        // Explicit `list` override on DNA: fall back cleanly or run list path.
        return None;
    };

    if mode.check {
        verify_against_ref(sequences, is_nucleotide, &dm);
    }
    Some(dm)
}

fn verify_against_ref(sequences: &[Vec<u8>], is_nucleotide: bool, dm: &DistanceMatrix) {
    let prepared: Vec<super::KtupleSeq> = sequences
        .par_iter()
        .map(|s| super::KtupleSeq::new(s, 6, is_nucleotide))
        .collect();
    let reference = DistanceMatrix::par_fill_upper_with_init(
        sequences.len(),
        super::KtupleScratch::default,
        |i, row, scratch| super::ktuple_fill_row(&prepared, i, row, scratch),
    );
    for i in 0..sequences.len() {
        let a = dm.row(i);
        let b = reference.row(i);
        for (off, (&got, &want)) in a.iter().zip(b.iter()).enumerate() {
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "sextetfast check FAILED at i={i}, j={}: want={want:.17e} got={got:.17e}",
                i + 1 + off
            );
        }
    }
}

// ============================================================================
// Kind 1: DNA dense 4096-byte saturated tables + 4x4 AVX2/SSE2 psadbw
// ============================================================================

#[inline]
fn ovcorr(a: &[(u16, u32)], b: &[(u16, u32)]) -> u32 {
    let (mut ia, mut ib, mut v) = (0usize, 0usize, 0u32);
    while ia < a.len() && ib < b.len() {
        let (pa, ca) = a[ia];
        let (pb, cb) = b[ib];
        if pa < pb {
            ia += 1;
        } else if pa > pb {
            ib += 1;
        } else {
            v += ca.min(cb) - 255;
            ia += 1;
            ib += 1;
        }
    }
    v
}

#[inline]
fn pairslow_dna(a: &[u8], b: &[u8], ova: &[(u16, u32)], ovb: &[(u16, u32)]) -> u32 {
    let mut v = 0u32;
    for k in 0..DNA_TW {
        let x = a[k];
        let y = b[k];
        v += if x < y { x as u32 } else { y as u32 };
    }
    if !ova.is_empty() && !ovb.is_empty() {
        v += ovcorr(ova, ovb);
    }
    v
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
// SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
unsafe fn absdiff4x4_sse2(ti: *const u8, tj: *const u8, d: &mut [u32; 16]) {
    use std::arch::x86_64::*;
    // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
    unsafe {
        let i0 = ti;
        let i1 = ti.add(DNA_TW);
        let i2 = ti.add(2 * DNA_TW);
        let i3 = ti.add(3 * DNA_TW);
        for h in (0..4).step_by(2) {
            let j0 = tj.add(h * DNA_TW);
            let j1 = j0.add(DNA_TW);
            let z = _mm_setzero_si128();
            let (mut a00, mut a01, mut a10, mut a11) = (z, z, z, z);
            let (mut a20, mut a21, mut a30, mut a31) = (z, z, z, z);
            let mut k = 0usize;
            while k < DNA_TW {
                let y0 = _mm_load_si128(j0.add(k) as *const __m128i);
                let y1 = _mm_load_si128(j1.add(k) as *const __m128i);
                let x0 = _mm_load_si128(i0.add(k) as *const __m128i);
                let x1 = _mm_load_si128(i1.add(k) as *const __m128i);
                let x2 = _mm_load_si128(i2.add(k) as *const __m128i);
                let x3 = _mm_load_si128(i3.add(k) as *const __m128i);
                a00 = _mm_add_epi64(a00, _mm_sad_epu8(x0, y0));
                a01 = _mm_add_epi64(a01, _mm_sad_epu8(x0, y1));
                a10 = _mm_add_epi64(a10, _mm_sad_epu8(x1, y0));
                a11 = _mm_add_epi64(a11, _mm_sad_epu8(x1, y1));
                a20 = _mm_add_epi64(a20, _mm_sad_epu8(x2, y0));
                a21 = _mm_add_epi64(a21, _mm_sad_epu8(x2, y1));
                a30 = _mm_add_epi64(a30, _mm_sad_epu8(x3, y0));
                a31 = _mm_add_epi64(a31, _mm_sad_epu8(x3, y1));
                k += 16;
            }
            let hs = |a: __m128i| -> u32 {
                let s = _mm_add_epi64(a, _mm_unpackhi_epi64(a, a));
                _mm_cvtsi128_si32(s) as u32
            };
            d[0 + h] = hs(a00);
            d[1 + h] = hs(a01);
            d[4 + h] = hs(a10);
            d[5 + h] = hs(a11);
            d[8 + h] = hs(a20);
            d[9 + h] = hs(a21);
            d[12 + h] = hs(a30);
            d[13 + h] = hs(a31);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
// SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
unsafe fn absdiff4x4_avx2(ti: *const u8, tj: *const u8, d: &mut [u32; 16]) {
    use std::arch::x86_64::*;
    // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
    unsafe {
        let i0 = ti;
        let i1 = ti.add(DNA_TW);
        let i2 = ti.add(2 * DNA_TW);
        let i3 = ti.add(3 * DNA_TW);
        for h in (0..4).step_by(2) {
            let j0 = tj.add(h * DNA_TW);
            let j1 = j0.add(DNA_TW);
            let z = _mm256_setzero_si256();
            let (mut a00, mut a01, mut a10, mut a11) = (z, z, z, z);
            let (mut a20, mut a21, mut a30, mut a31) = (z, z, z, z);
            let mut k = 0usize;
            while k < DNA_TW {
                let y0 = _mm256_load_si256(j0.add(k) as *const __m256i);
                let y1 = _mm256_load_si256(j1.add(k) as *const __m256i);
                let x0 = _mm256_load_si256(i0.add(k) as *const __m256i);
                let x1 = _mm256_load_si256(i1.add(k) as *const __m256i);
                let x2 = _mm256_load_si256(i2.add(k) as *const __m256i);
                let x3 = _mm256_load_si256(i3.add(k) as *const __m256i);
                a00 = _mm256_add_epi64(a00, _mm256_sad_epu8(x0, y0));
                a01 = _mm256_add_epi64(a01, _mm256_sad_epu8(x0, y1));
                a10 = _mm256_add_epi64(a10, _mm256_sad_epu8(x1, y0));
                a11 = _mm256_add_epi64(a11, _mm256_sad_epu8(x1, y1));
                a20 = _mm256_add_epi64(a20, _mm256_sad_epu8(x2, y0));
                a21 = _mm256_add_epi64(a21, _mm256_sad_epu8(x2, y1));
                a30 = _mm256_add_epi64(a30, _mm256_sad_epu8(x3, y0));
                a31 = _mm256_add_epi64(a31, _mm256_sad_epu8(x3, y1));
                k += 32;
            }
            let hs = |a: __m256i| -> u32 {
                let s = _mm_add_epi64(_mm256_castsi256_si128(a), _mm256_extracti128_si256::<1>(a));
                let s = _mm_add_epi64(s, _mm_unpackhi_epi64(s, s));
                _mm_cvtsi128_si32(s) as u32
            };
            d[0 + h] = hs(a00);
            d[1 + h] = hs(a01);
            d[4 + h] = hs(a10);
            d[5 + h] = hs(a11);
            d[8 + h] = hs(a20);
            d[9 + h] = hs(a21);
            d[12 + h] = hs(a30);
            d[13 + h] = hs(a31);
        }
    }
}

fn build_dna_row(seq: &[u8], tab_row: &mut [u8], cnt_scratch: &mut Vec<u32>) -> (usize, u32, u32, Vec<(u16, u32)>) {
    let mut nogap = 0usize;
    let mut valid = 0usize;
    let mut point = 0usize;
    let mut ntuples = 0u32;
    let mut saturated = false;

    for &c in seq {
        if c != b'-' {
            nogap += 1;
        }
        let g = NUC_GRP[c as usize];
        if g < 4 {
            point = ((point << 2) | g as usize) & 0xfff;
            valid += 1;
            if valid >= 6 {
                ntuples += 1;
                let slot = &mut tab_row[point];
                if *slot < 255 {
                    *slot += 1;
                } else {
                    saturated = true;
                }
            }
        }
    }

    let mut tot = 0u32;
    for &b in tab_row.iter() {
        tot += b as u32;
    }

    let mut ov = Vec::new();
    if saturated {
        if cnt_scratch.len() < DNA_TW {
            cnt_scratch.resize(DNA_TW, 0);
        }
        let mut v2 = 0usize;
        let mut pt2 = 0usize;
        for &c in seq {
            let g = NUC_GRP[c as usize];
            if g < 4 {
                pt2 = ((pt2 << 2) | g as usize) & 0xfff;
                v2 += 1;
                if v2 >= 6 {
                    cnt_scratch[pt2] += 1;
                }
            }
        }
        for k in 0..DNA_TW {
            let ck = cnt_scratch[k];
            if ck >= 255 {
                ov.push((k as u16, ck));
            }
            cnt_scratch[k] = 0;
        }
    }

    (nogap, ntuples, tot, ov)
}

fn run_dna_kind1(sequences: &[Vec<u8>], mode: SextetMode) -> DistanceMatrix {
    let n = sequences.len();
    let npad = (n + 3) & !3;
    let blocks_per_row = DNA_TW / 32;
    let mut tab_blocks = vec![Align32([0u8; 32]); npad * blocks_per_row];
    let mut nogap = vec![0usize; npad];
    let mut self_cnt = vec![0u32; npad];
    let mut tot = vec![0u32; npad];
    let mut ov: Vec<Vec<(u16, u32)>> = vec![Vec::new(); npad];

    // Phase 0: build per-row 4096-byte saturated tables directly from raw sequences.
    {
        // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
        let tab_slice: &mut [u8] = unsafe {
            std::slice::from_raw_parts_mut(tab_blocks.as_mut_ptr() as *mut u8, npad * DNA_TW)
        };
        let row_chunks = tab_slice[..n * DNA_TW].par_chunks_mut(DNA_TW);
        row_chunks
            .zip(nogap[..n].par_iter_mut())
            .zip(self_cnt[..n].par_iter_mut())
            .zip(tot[..n].par_iter_mut())
            .zip(ov[..n].par_iter_mut())
            .enumerate()
            .for_each_init(Vec::<u32>::new, |scratch, (i, ((((trow, ng), sc), tt), ovi))| {
                let (ng_v, sc_v, tt_v, ov_v) = build_dna_row(&sequences[i], trow, scratch);
                *ng = ng_v;
                *sc = sc_v;
                *tt = tt_v;
                *ovi = ov_v;
            });
    }

    let lf = LenfacTable::new(&nogap[..n], &self_cnt[..n], true, mode.no_lftab);
    let mut dm = DistanceMatrix::new(n);

    #[cfg(target_arch = "x86_64")]
    let simd_level: u8 = if mode.scalar {
        0
    } else if std::arch::is_x86_feature_detected!("avx2") {
        2
    } else if std::arch::is_x86_feature_detected!("sse2") {
        1
    } else {
        0
    };
    #[cfg(not(target_arch = "x86_64"))]
    let simd_level: u8 = 0;

    // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
    let tab_bytes: &[u8] = unsafe {
        std::slice::from_raw_parts(tab_blocks.as_ptr() as *const u8, npad * DNA_TW)
    };
    let offsets = dm.row_offsets().to_vec();
    let base = SendMutPtr(dm.as_mut_ptr());
    let next_block = AtomicUsize::new(0);
    let nthreads = rayon::current_num_threads().max(1);

    let run_worker = || {
        let base_ptr = base.ptr();
        let tab_ptr = tab_bytes.as_ptr();
        let mut d = [0u32; 16];
        loop {
            let i0 = next_block.fetch_add(SEXTET_SR, Ordering::Relaxed);
            if i0 >= n {
                break;
            }
            let i1 = (i0 + SEXTET_SR).min(n);
            let mut jb = i0;
            while jb < n {
                let mut ib = i0;
                while ib < i1 && ib <= jb {
                    if simd_level > 0 {
                        #[cfg(target_arch = "x86_64")]
                        // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
                        unsafe {
                            let ti = tab_ptr.add(ib * DNA_TW);
                            let tj = tab_ptr.add(jb * DNA_TW);
                            if simd_level == 2 {
                                absdiff4x4_avx2(ti, tj, &mut d);
                            } else {
                                absdiff4x4_sse2(ti, tj, &mut d);
                            }
                        }
                        for r in 0..4 {
                            let i = ib + r;
                            if i >= n {
                                break;
                            }
                            let row_off = offsets[i];
                            let si = self_cnt[i];
                            let li = nogap[i];
                            let ti_tot = tot[i];
                            let ovi = &ov[i];
                            for c in 0..4 {
                                let j = jb + c;
                                if j >= n {
                                    break;
                                }
                                if j > i {
                                    let mut common = (ti_tot + tot[j] - d[r * 4 + c]) >> 1;
                                    if !ovi.is_empty() && !ov[j].is_empty() {
                                        common += ovcorr(ovi, &ov[j]);
                                    }
                                    let dist = calc_dist(common, si, self_cnt[j], li, nogap[j], &lf);
                                    // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
                                    unsafe {
                                        *base_ptr.add(row_off + (j - i - 1)) = dist;
                                    }
                                }
                            }
                        }
                    } else {
                        for r in 0..4 {
                            let i = ib + r;
                            if i >= n {
                                break;
                            }
                            let row_off = offsets[i];
                            let si = self_cnt[i];
                            let li = nogap[i];
                            let ta = &tab_bytes[i * DNA_TW..(i + 1) * DNA_TW];
                            for c in 0..4 {
                                let j = jb + c;
                                if j >= n {
                                    break;
                                }
                                if j > i {
                                    let tb = &tab_bytes[j * DNA_TW..(j + 1) * DNA_TW];
                                    let common = pairslow_dna(ta, tb, &ov[i], &ov[j]);
                                    let dist = calc_dist(common, si, self_cnt[j], li, nogap[j], &lf);
                                    // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
                                    unsafe {
                                        *base_ptr.add(row_off + (j - i - 1)) = dist;
                                    }
                                }
                            }
                        }
                    }
                    ib += 4;
                }
                jb += 4;
            }
        }
    };

    if nthreads <= 1 || n < 32 {
        run_worker();
    } else {
        (0..nthreads).into_par_iter().for_each(|_| run_worker());
    }
    dm
}

// ============================================================================
// Protein Kinds 2, 3, 4
// ============================================================================

struct ProtRowChunk {
    lp: Vec<u16>,
    lc: Vec<u16>,
    ln: Vec<u32>,
    self_cnt: Vec<u32>,
    nogap: Vec<usize>,
    bad: bool,
}

fn build_protein_lists(sequences: &[Vec<u8>]) -> Option<(Vec<u16>, Vec<u16>, Vec<usize>, Vec<u32>, Vec<u32>, Vec<usize>)> {
    let n = sequences.len();
    const CHUNK: usize = 64;
    let chunks: Vec<ProtRowChunk> = sequences
        .par_chunks(CHUNK)
        .map_init(
            || vec![0u32; PROT_TW],
            |cnt, seq_chunk| {
                let est_cap: usize = seq_chunk.iter().map(|s| s.len().saturating_sub(5)).sum();
                let mut lp = Vec::with_capacity(est_cap);
                let mut lc = Vec::with_capacity(est_cap);
                let mut ln = Vec::with_capacity(seq_chunk.len());
                let mut self_cnt = Vec::with_capacity(seq_chunk.len());
                let mut nogap = Vec::with_capacity(seq_chunk.len());
                let mut bad = false;

                for seq in seq_chunk {
                    let mut ng = 0usize;
                    let mut ring = [0u32; 6];
                    let mut valid = 0usize;
                    let mut slot = 0usize;
                    let mut point = 0u32;
                    let mut ntuples = 0u32;
                    let start_len = lp.len();

                    for &c in seq {
                        if c != b'-' {
                            ng += 1;
                        }
                        let g = AMINO_GRP[c as usize];
                        if g < 6 {
                            let g32 = g as u32;
                            if valid < 6 {
                                ring[valid] = g32;
                                point = point * 6 + g32;
                                valid += 1;
                                if valid == 6 {
                                    ntuples += 1;
                                    let p = point as usize;
                                    let v = &mut cnt[p];
                                    if *v == 0 {
                                        lp.push(p as u16);
                                    }
                                    *v += 1;
                                }
                            } else {
                                let old = ring[slot];
                                ring[slot] = g32;
                                slot += 1;
                                if slot == 6 {
                                    slot = 0;
                                }
                                point = (point - old * 7776) * 6 + g32;
                                ntuples += 1;
                                let p = point as usize;
                                let v = &mut cnt[p];
                                if *v == 0 {
                                    lp.push(p as u16);
                                }
                                *v += 1;
                            }
                        }
                    }

                    let m = lp.len() - start_len;
                    for &p in &lp[start_len..] {
                        let c = cnt[p as usize];
                        if c > u16::MAX as u32 {
                            bad = true;
                        }
                        lc.push(c as u16);
                        cnt[p as usize] = 0;
                    }
                    ln.push(m as u32);
                    self_cnt.push(ntuples);
                    nogap.push(ng);
                }
                ProtRowChunk { lp, lc, ln, self_cnt, nogap, bad }
            },
        )
        .collect();

    if chunks.iter().any(|c| c.bad) {
        return None;
    }

    let total_entries: usize = chunks.iter().map(|c| c.lp.len()).sum();
    let mut lp = Vec::with_capacity(total_entries);
    let mut lc = Vec::with_capacity(total_entries);
    let mut off = Vec::with_capacity(n + 1);
    let mut ln = Vec::with_capacity(n);
    let mut self_cnt = Vec::with_capacity(n);
    let mut nogap = Vec::with_capacity(n);
    off.push(0usize);
    for ch in chunks {
        lp.extend_from_slice(&ch.lp);
        lc.extend_from_slice(&ch.lc);
        for &m in &ch.ln {
            let next = off.last().copied().unwrap() + m as usize;
            off.push(next);
            ln.push(m);
        }
        self_cnt.extend_from_slice(&ch.self_cnt);
        nogap.extend_from_slice(&ch.nogap);
    }
    Some((lp, lc, off, ln, self_cnt, nogap))
}

struct Kind4Index {
    dw: usize,
    cb: u32,
    dmask: Vec<u64>,
    poff: Vec<usize>,
    post: Vec<u32>,
    rstart: Vec<usize>,
    rpp: Vec<u32>,
    rtup: Vec<u16>,
}

fn try_build_kind4(
    n: usize,
    lp: &[u16],
    lc: &[u16],
    off: &[usize],
    ln: &[u32],
    force: bool,
) -> Option<Kind4Index> {
    let mut f = vec![0u32; PROT_TW * SEXTET_KD];
    let mut listwork = 0.0f64;
    for i in 0..n {
        let s = off[i];
        let m = ln[i] as usize;
        for k in 0..m {
            let p = lp[s + k] as usize;
            let c = (lc[s + k] as usize).min(SEXTET_KD);
            let base = p * SEXTET_KD;
            for e in 0..c {
                f[base + e] += 1;
            }
        }
        listwork += m as f64 * (i + 1) as f64;
    }

    let mut el: Vec<u64> = Vec::new();
    for p in 0..PROT_TW {
        let base = p * SEXTET_KD;
        for e in 0..(SEXTET_KD - 1) {
            let fq = f[base + e];
            if fq >= 2 {
                let q = (base + e) as u64;
                el.push(((0x7fff_ffffu64 - fq as u64) << 32) | q);
            }
        }
    }
    el.sort_unstable();

    let pairs = (n as f64) * ((n - 1) as f64) * 0.5;
    let mut sp0 = 0.0f64;
    for p in 0..PROT_TW {
        let fp0 = f[p * SEXTET_KD] as f64;
        sp0 += fp0 * fp0 * 0.5;
    }
    let mut sp = sp0;
    let mut best = 2.0 * sp;
    let mut best_k = 0usize;
    let lim = el.len().min(SEXTET_DMAX);
    for k_idx in 1..=lim {
        let q = (el[k_idx - 1] & 0xffff_ffff) as usize;
        let fq = f[q] as f64;
        let fq1 = f[q + 1] as f64;
        sp += (fq1 * fq1 - fq * fq) * 0.5;
        if k_idx % 64 == 0 {
            let cost = pairs * ((k_idx / 64) as f64) + 2.0 * sp;
            if cost < best {
                best = cost;
                best_k = k_idx;
            }
        }
    }

    if best_k == 0 || (!force && best >= 0.8 * listwork.min(2.0 * sp0)) {
        return None;
    }

    let dw = best_k / 64;
    let mut kd = vec![0u16; PROT_TW];
    let mut bitof = vec![0u16; PROT_TW * SEXTET_KD];
    for k_idx in 0..best_k {
        let q = (el[k_idx] & 0xffff_ffff) as usize;
        let p = q / SEXTET_KD;
        bitof[q] = k_idx as u16;
        kd[p] += 1;
    }

    let mut dmask = vec![0u64; n * dw];
    let mut poff = vec![0usize; PROT_TW + 1];
    let mut rstart = vec![0usize; n + 1];
    let mut nres = 0usize;
    let mut maxc = 0u32;

    for i in 0..n {
        let s = off[i];
        let m = ln[i] as usize;
        let mk = &mut dmask[i * dw..(i + 1) * dw];
        for k in 0..m {
            let p = lp[s + k] as usize;
            let c = lc[s + k];
            let kdp = kd[p];
            let dense_c = c.min(kdp) as usize;
            let base = p * SEXTET_KD;
            for e in 0..dense_c {
                let b = bitof[base + e] as usize;
                mk[b >> 6] |= 1u64 << (b & 63);
            }
            if c > kdp {
                let rem = (c - kdp) as u32;
                poff[p + 1] += 1;
                if rem > maxc {
                    maxc = rem;
                }
                nres += 1;
            }
        }
        rstart[i + 1] = nres;
    }

    let mut rb = 1u32;
    while (1usize << rb) < n {
        rb += 1;
    }
    let cb = 32 - rb;
    if cb < 2 || nres >= u32::MAX as usize || maxc >= (1u32 << cb) {
        return None;
    }

    for p in 0..PROT_TW {
        poff[p + 1] += poff[p];
    }
    let mut post = vec![0u32; nres];
    let mut rpp = vec![0u32; nres];
    let mut rtup = vec![0u16; nres];
    let mut cur = poff[..PROT_TW].to_vec();
    let mut idx = 0usize;
    for i in 0..n {
        let s = off[i];
        let m = ln[i] as usize;
        let row_hi = (i as u32) << cb;
        for k in 0..m {
            let p = lp[s + k] as usize;
            let c = lc[s + k];
            let kdp = kd[p];
            if c > kdp {
                let q = cur[p];
                cur[p] = q + 1;
                post[q] = row_hi | ((c - kdp) as u32);
                rpp[idx] = q as u32;
                rtup[idx] = p as u16;
                idx += 1;
            }
        }
    }

    Some(Kind4Index { dw, cb, dmask, poff, post, rstart, rpp, rtup })
}

#[inline(always)]
fn kind4_row_body(
    idx: &Kind4Index,
    i: usize,
    n: usize,
    out: &mut [f64],
    acc: &mut [u32],
    self_cnt: &[u32],
    nogap: &[usize],
    lf: &LenfacTable,
) {
    let dw = idx.dw;
    let cb = idx.cb;
    let mask = (1u32 << cb) - 1;
    let rs0 = idx.rstart[i];
    let rs1 = idx.rstart[i + 1];
    let has_res = rs0 < rs1;

    if has_res {
        let post = &idx.post;
        let poff = &idx.poff;
        let rpp = &idx.rpp;
        let rtup = &idx.rtup;
        for k in rs0..rs1 {
            let p_start = rpp[k] as usize;
            let p_end = poff[rtup[k] as usize + 1];
            // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
            let ci = unsafe { *post.get_unchecked(p_start) } & mask;
            for &entry in &post[p_start + 1..p_end] {
                let cj = entry & mask;
                let row = (entry >> cb) as usize;
                // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
                unsafe {
                    *acc.get_unchecked_mut(row) += if ci < cj { ci } else { cj };
                }
            }
        }
    }

    let si = self_cnt[i];
    let li = nogap[i];
    let bi = &idx.dmask[i * dw..(i + 1) * dw];
    let dmask = &idx.dmask;

    if !has_res {
        match dw {
            1 => {
                let b0 = bi[0];
                for (off, slot) in out.iter_mut().enumerate() {
                    let j = i + 1 + off;
                    // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
                    let c = (b0 & unsafe { *dmask.get_unchecked(j) }).count_ones();
                    *slot = calc_dist(c, si, self_cnt[j], li, nogap[j], lf);
                }
            }
            2 => {
                let b0 = bi[0];
                let b1 = bi[1];
                let mut base = (i + 1) * 2;
                for (off, slot) in out.iter_mut().enumerate() {
                    let j = i + 1 + off;
                    // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
                    let c = (b0 & unsafe { *dmask.get_unchecked(base) }).count_ones()
                        // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
                        + (b1 & unsafe { *dmask.get_unchecked(base + 1) }).count_ones();
                    base += 2;
                    *slot = calc_dist(c, si, self_cnt[j], li, nogap[j], lf);
                }
            }
            4 => {
                let (b0, b1, b2, b3) = (bi[0], bi[1], bi[2], bi[3]);
                let mut base = (i + 1) * 4;
                for (off, slot) in out.iter_mut().enumerate() {
                    let j = i + 1 + off;
                    // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
                    let c = (b0 & unsafe { *dmask.get_unchecked(base) }).count_ones()
                        // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
                        + (b1 & unsafe { *dmask.get_unchecked(base + 1) }).count_ones()
                        // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
                        + (b2 & unsafe { *dmask.get_unchecked(base + 2) }).count_ones()
                        // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
                        + (b3 & unsafe { *dmask.get_unchecked(base + 3) }).count_ones();
                    base += 4;
                    *slot = calc_dist(c, si, self_cnt[j], li, nogap[j], lf);
                }
            }
            _ => {
                let mut base = (i + 1) * dw;
                for (off, slot) in out.iter_mut().enumerate() {
                    let j = i + 1 + off;
                    let mut c = 0u32;
                    for w in 0..dw {
                        // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
                        c += (bi[w] & unsafe { *dmask.get_unchecked(base + w) }).count_ones();
                    }
                    base += dw;
                    *slot = calc_dist(c, si, self_cnt[j], li, nogap[j], lf);
                }
            }
        }
        return;
    }

    match dw {
        1 => {
            let b0 = bi[0];
            for j in (i + 1)..n {
                // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
                let a = unsafe { *acc.get_unchecked(j) };
                // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
                unsafe { *acc.get_unchecked_mut(j) = 0; }
                // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
                let c = a + (b0 & unsafe { *dmask.get_unchecked(j) }).count_ones();
                out[j - i - 1] = calc_dist(c, si, self_cnt[j], li, nogap[j], lf);
            }
        }
        2 => {
            let b0 = bi[0];
            let b1 = bi[1];
            let mut base = (i + 1) * 2;
            for j in (i + 1)..n {
                // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
                let a = unsafe { *acc.get_unchecked(j) };
                // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
                unsafe { *acc.get_unchecked_mut(j) = 0; }
                let c = a
                    // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
                    + (b0 & unsafe { *dmask.get_unchecked(base) }).count_ones()
                    // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
                    + (b1 & unsafe { *dmask.get_unchecked(base + 1) }).count_ones();
                base += 2;
                out[j - i - 1] = calc_dist(c, si, self_cnt[j], li, nogap[j], lf);
            }
        }
        4 => {
            let (b0, b1, b2, b3) = (bi[0], bi[1], bi[2], bi[3]);
            let mut base = (i + 1) * 4;
            for j in (i + 1)..n {
                // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
                let a = unsafe { *acc.get_unchecked(j) };
                // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
                unsafe { *acc.get_unchecked_mut(j) = 0; }
                let c = a
                    // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
                    + (b0 & unsafe { *dmask.get_unchecked(base) }).count_ones()
                    // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
                    + (b1 & unsafe { *dmask.get_unchecked(base + 1) }).count_ones()
                    // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
                    + (b2 & unsafe { *dmask.get_unchecked(base + 2) }).count_ones()
                    // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
                    + (b3 & unsafe { *dmask.get_unchecked(base + 3) }).count_ones();
                base += 4;
                out[j - i - 1] = calc_dist(c, si, self_cnt[j], li, nogap[j], lf);
            }
        }
        _ => {
            let mut base = (i + 1) * dw;
            for j in (i + 1)..n {
                // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
                let mut c = unsafe { *acc.get_unchecked(j) };
                // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
                unsafe { *acc.get_unchecked_mut(j) = 0; }
                for w in 0..dw {
                    // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
                    c += (bi[w] & unsafe { *dmask.get_unchecked(base + w) }).count_ones();
                }
                base += dw;
                out[j - i - 1] = calc_dist(c, si, self_cnt[j], li, nogap[j], lf);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "popcnt")]
// SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
unsafe fn kind4_row_popcnt(
    idx: &Kind4Index,
    i: usize,
    n: usize,
    out: &mut [f64],
    acc: &mut [u32],
    self_cnt: &[u32],
    nogap: &[usize],
    lf: &LenfacTable,
) {
    kind4_row_body(idx, i, n, out, acc, self_cnt, nogap, lf);
}

struct Kind3Index {
    cb: u32,
    poff: Vec<usize>,
    post: Vec<u32>,
    ppos: Vec<u32>,
}

fn try_build_kind3(
    n: usize,
    lp: &[u16],
    lc: &[u16],
    off: &[usize],
    ln: &[u32],
    force: bool,
) -> Option<Kind3Index> {
    let tot = off[n];
    let mut rb = 1u32;
    while (1usize << rb) < n {
        rb += 1;
    }
    let cb = 32 - rb;
    if cb < 2 || tot >= u32::MAX as usize {
        return None;
    }

    let mut poff = vec![0usize; PROT_TW + 1];
    let mut maxc = 0u32;
    let mut listwork = 0.0f64;
    for i in 0..n {
        let s = off[i];
        let m = ln[i] as usize;
        for k in 0..m {
            poff[lp[s + k] as usize + 1] += 1;
            let c = lc[s + k] as u32;
            if c > maxc {
                maxc = c;
            }
        }
        listwork += m as f64 * (i + 1) as f64;
    }
    let mut invwork = 0.0f64;
    for k in 0..PROT_TW {
        let cnt = poff[k + 1] as f64;
        invwork += cnt * (cnt + 1.0) * 0.5;
    }
    if (!force && 2.0 * invwork >= listwork) || maxc >= (1u32 << cb) {
        return None;
    }

    for k in 0..PROT_TW {
        poff[k + 1] += poff[k];
    }
    let mut post = vec![0u32; tot];
    let mut ppos = vec![0u32; tot];
    let mut cur = poff[..PROT_TW].to_vec();
    for i in 0..n {
        let s = off[i];
        let m = ln[i] as usize;
        let row_hi = (i as u32) << cb;
        for k in 0..m {
            let p = lp[s + k] as usize;
            let q = cur[p];
            cur[p] = q + 1;
            post[q] = row_hi | (lc[s + k] as u32);
            ppos[s + k] = q as u32;
        }
    }
    Some(Kind3Index { cb, poff, post, ppos })
}

fn kind3_row(
    idx: &Kind3Index,
    lp: &[u16],
    lc: &[u16],
    off: &[usize],
    ln: &[u32],
    i: usize,
    n: usize,
    out: &mut [f64],
    acc: &mut [u32],
    self_cnt: &[u32],
    nogap: &[usize],
    lf: &LenfacTable,
) {
    let cb = idx.cb;
    let mask = (1u32 << cb) - 1;
    let s = off[i];
    let m = ln[i] as usize;
    let post = &idx.post;
    let poff = &idx.poff;
    let ppos = &idx.ppos;

    for k in 0..m {
        let ci = lc[s + k] as u32;
        let p_start = ppos[s + k] as usize + 1;
        let p_end = poff[lp[s + k] as usize + 1];
        for &entry in &post[p_start..p_end] {
            let cj = entry & mask;
            let row = (entry >> cb) as usize;
            // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
            unsafe {
                *acc.get_unchecked_mut(row) += if ci < cj { ci } else { cj };
            }
        }
    }

    let si = self_cnt[i];
    let li = nogap[i];
    for j in (i + 1)..n {
        // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
        let c = unsafe { *acc.get_unchecked(j) };
        // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
        unsafe { *acc.get_unchecked_mut(j) = 0; }
        out[j - i - 1] = calc_dist(c, si, self_cnt[j], li, nogap[j], lf);
    }
}

fn kind2_row(
    lp: &[u16],
    lc: &[u16],
    off: &[usize],
    ln: &[u32],
    i: usize,
    n: usize,
    out: &mut [f64],
    tab: &mut [u16],
    self_cnt: &[u32],
    nogap: &[usize],
    lf: &LenfacTable,
) {
    let si_off = off[i];
    let mi = ln[i] as usize;
    for k in 0..mi {
        // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
        unsafe {
            *tab.get_unchecked_mut(lp[si_off + k] as usize) = lc[si_off + k];
        }
    }

    let si = self_cnt[i];
    let li = nogap[i];
    for j in (i + 1)..n {
        let sj_off = off[j];
        let mj = ln[j] as usize;
        let pj = &lp[sj_off..sj_off + mj];
        let cj = &lc[sj_off..sj_off + mj];
        let mut v0 = 0u32;
        let mut v1 = 0u32;
        let mut k = 0usize;
        while k + 1 < mj {
            // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
            let a0 = unsafe { *tab.get_unchecked(pj[k] as usize) } as u32;
            let b0 = cj[k] as u32;
            v0 += if a0 < b0 { a0 } else { b0 };
            // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
            let a1 = unsafe { *tab.get_unchecked(pj[k + 1] as usize) } as u32;
            let b1 = cj[k + 1] as u32;
            v1 += if a1 < b1 { a1 } else { b1 };
            k += 2;
        }
        if k < mj {
            // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
            let a0 = unsafe { *tab.get_unchecked(pj[k] as usize) } as u32;
            let b0 = cj[k] as u32;
            v0 += if a0 < b0 { a0 } else { b0 };
        }
        out[j - i - 1] = calc_dist(v0 + v1, si, self_cnt[j], li, nogap[j], lf);
    }

    for k in 0..mi {
        // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
        unsafe {
            *tab.get_unchecked_mut(lp[si_off + k] as usize) = 0;
        }
    }
}

fn run_protein_kinds234(sequences: &[Vec<u8>], mode: SextetMode) -> Option<DistanceMatrix> {
    let n = sequences.len();
    let (lp, lc, off, ln, self_cnt, nogap) = build_protein_lists(sequences)?;
    let lf = LenfacTable::new(&nogap, &self_cnt, false, mode.no_lftab);

    let try_k4 = !mode.force_list && !mode.force_inv && !mode.no_dense && !mode.no_inv;
    let try_k3 = !mode.force_list && !mode.no_inv;

    if try_k4 {
        if let Some(k4) = try_build_kind4(n, &lp, &lc, &off, &ln, mode.force_dense) {
            #[cfg(target_arch = "x86_64")]
            let use_popcnt = !mode.scalar && std::arch::is_x86_feature_detected!("popcnt");
            #[cfg(not(target_arch = "x86_64"))]
            let use_popcnt = false;

            return Some(par_fill_rows(
                n,
                SEXTET_LR,
                || vec![0u32; n],
                |i, row, acc| {
                    if use_popcnt {
                        #[cfg(target_arch = "x86_64")]
                        // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
                        unsafe {
                            kind4_row_popcnt(&k4, i, n, row, acc, &self_cnt, &nogap, &lf);
                        }
                    } else {
                        kind4_row_body(&k4, i, n, row, acc, &self_cnt, &nogap, &lf);
                    }
                },
            ));
        }
    }

    if try_k3 {
        if let Some(k3) = try_build_kind3(n, &lp, &lc, &off, &ln, mode.force_inv) {
            return Some(par_fill_rows(
                n,
                SEXTET_LR,
                || vec![0u32; n],
                |i, row, acc| {
                    kind3_row(&k3, &lp, &lc, &off, &ln, i, n, row, acc, &self_cnt, &nogap, &lf);
                },
            ));
        }
    }

    Some(par_fill_rows(
        n,
        SEXTET_LR,
        || vec![0u16; PROT_TW],
        |i, row, tab| {
            kind2_row(&lp, &lc, &off, &ln, i, n, row, tab, &self_cnt, &nogap, &lf);
        },
    ))
}

fn par_fill_rows<S, FInit, FRow>(
    n: usize,
    step: usize,
    init: FInit,
    fill_row: FRow,
) -> DistanceMatrix
where
    FInit: Fn() -> S + Sync + Send,
    FRow: Fn(usize, &mut [f64], &mut S) + Sync + Send,
{
    let mut dm = DistanceMatrix::new(n);
    if n <= 1 {
        return dm;
    }
    let nthreads = rayon::current_num_threads();
    if nthreads <= 1 || n < 32 {
        let mut scratch = init();
        for i in 0..(n - 1) {
            fill_row(i, dm.row_mut(i), &mut scratch);
        }
        return dm;
    }
    let offsets = dm.row_offsets().to_vec();
    let base = SendMutPtr(dm.as_mut_ptr());
    let next_row = AtomicUsize::new(0);
    let nrows = n - 1;
    (0..nthreads).into_par_iter().for_each(|_| {
        let mut scratch = init();
        let base_ptr = base.ptr();
        loop {
            let start = next_row.fetch_add(step, Ordering::Relaxed);
            if start >= nrows {
                break;
            }
            let end = (start + step).min(nrows);
            for i in start..end {
                let len = n - i - 1;
                // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
                let slice = unsafe { std::slice::from_raw_parts_mut(base_ptr.add(offsets[i]), len) };
                fill_row(i, slice, &mut scratch);
            }
        }
    });
    dm
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::{ktuple_fill_row, KtupleScratch, KtupleSeq};

    fn ref_matrix(seqs: &[Vec<u8>], is_dna: bool) -> DistanceMatrix {
        let prep: Vec<KtupleSeq> = seqs.iter().map(|s| KtupleSeq::new(s, 6, is_dna)).collect();
        let mut dm = DistanceMatrix::new(seqs.len());
        let mut scratch = KtupleScratch::default();
        for i in 0..seqs.len().saturating_sub(1) {
            ktuple_fill_row(&prep, i, dm.row_mut(i), &mut scratch);
        }
        dm
    }

    fn assert_dm_bits(a: &DistanceMatrix, b: &DistanceMatrix, label: &str) {
        assert_eq!(a.nseq, b.nseq, "{label}: nseq");
        for i in 0..a.nseq {
            let ra = a.row(i);
            let rb = b.row(i);
            for (off, (&x, &y)) in ra.iter().zip(rb.iter()).enumerate() {
                assert_eq!(
                    x.to_bits(),
                    y.to_bits(),
                    "{label}: mismatch at ({i}, {}): got={x:.17e} want={y:.17e}",
                    i + 1 + off
                );
            }
        }
    }

    #[test]
    fn dna_kind1_simd_and_scalar_match_ref_including_saturation() {
        let mut seqs: Vec<Vec<u8>> = vec![
            b"".to_vec(),
            b"ACG".to_vec(),
            b"ACGTN".to_vec(),
            b"ACGTACGT".to_vec(),
            // Saturated (>255 identical AAAAAA 6-mers) + mixed gaps/IUPAC/lowercase
            vec![b'A'; 320],
            {
                let mut v = vec![b'a'; 300];
                v.extend_from_slice(b"---NNNRYACGTU");
                v.extend(std::iter::repeat(b'A').take(80));
                v
            },
        ];
        let alphabet = b"ACGTUacgtuNnRrYy--";
        let mut seed = 0x1234_5678u32;
        for i in 0..45 {
            let len = 10 + (i * 19) % 400;
            let mut s = Vec::with_capacity(len);
            for _ in 0..len {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                s.push(alphabet[(seed >> 16) as usize % alphabet.len()]);
            }
            seqs.push(s);
        }
        let want = ref_matrix(&seqs, true);
        let simd = sextet_distance_matrix_with_mode(&seqs, true, SextetMode::default()).unwrap();
        let scalar = sextet_distance_matrix_with_mode(
            &seqs,
            true,
            SextetMode { scalar: true, ..Default::default() },
        )
        .unwrap();
        let nolftab = sextet_distance_matrix_with_mode(
            &seqs,
            true,
            SextetMode { no_lftab: true, ..Default::default() },
        )
        .unwrap();
        assert_dm_bits(&simd, &want, "dna kind1 simd");
        assert_dm_bits(&scalar, &want, "dna kind1 scalar");
        assert_dm_bits(&nolftab, &want, "dna kind1 nolftab");
    }

    #[test]
    fn protein_kinds_2_3_4_all_match_ref_bitwise() {
        let mut seqs: Vec<Vec<u8>> = vec![
            b"".to_vec(),
            b"ACDEF".to_vec(),
            b"ACDEFG".to_vec(),
            b"---XXX---".to_vec(),
            vec![b'A'; 120],
            vec![b'A'; 80],
        ];
        // Conserved core + random mutations so Kind 4 exercises both dense bitmasks
        // (including multi-occurrence elements) and CSR residuals.
        let core = b"ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYAAAGGGPPPSSSTTTIIILLLMMMVVV";
        let alpha = b"ACDEFGHIKLMNPQRSTVWYBZJX-acdef";
        let mut seed = 0xdead_beefu32;
        for i in 0..160 {
            let mut s = core.to_vec();
            let extra = (i * 7) % 120;
            for _ in 0..extra {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                s.push(alpha[(seed >> 16) as usize % alpha.len()]);
            }
            for k in (0..s.len()).step_by(9) {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                if (seed & 3) == 0 {
                    s[k] = alpha[(seed >> 16) as usize % alpha.len()];
                }
            }
            seqs.push(s);
        }
        // Also add a very long sequence to force fallback off lftab (>512 span) in a second check.
        let want = ref_matrix(&seqs, false);
        for (label, mode) in [
            ("kind2", SextetMode { force_list: true, ..Default::default() }),
            ("kind3", SextetMode { force_inv: true, ..Default::default() }),
            ("kind4", SextetMode { force_dense: true, ..Default::default() }),
            ("kind4_scalar", SextetMode { force_dense: true, scalar: true, ..Default::default() }),
            ("auto", SextetMode::default()),
        ] {
            let got = sextet_distance_matrix_with_mode(&seqs, false, mode).unwrap();
            assert_dm_bits(&got, &want, label);
        }
        // Wide length span (>512) so LenfacTable falls back to compute_lenfac directly.
        seqs.push(vec![b'L'; 700]);
        let want_wide = ref_matrix(&seqs, false);
        let got_wide = sextet_distance_matrix_with_mode(&seqs, false, SextetMode::default()).unwrap();
        assert_dm_bits(&got_wide, &want_wide, "wide_span");
    }
}
