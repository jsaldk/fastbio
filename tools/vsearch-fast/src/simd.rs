//! Runtime-dispatched AVX-512 / AVX2 / scalar SIMD kernels for DNA & FASTQ operations.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
use std::sync::atomic::{AtomicU8, Ordering};

const SIMD_UNINIT: u8 = 0;
const SIMD_SCALAR: u8 = 1;
const SIMD_SSE2: u8 = 2;
const SIMD_AVX2: u8 = 3;
const SIMD_AVX512: u8 = 4;

static SIMD_LEVEL: AtomicU8 = AtomicU8::new(SIMD_UNINIT);

#[inline(always)]
fn simd_level() -> u8 {
    let v = SIMD_LEVEL.load(Ordering::Relaxed);
    if v != SIMD_UNINIT {
        return v;
    }
    init_simd_level()
}

#[cold]
fn init_simd_level() -> u8 {
    #[cfg(target_arch = "x86_64")]
    let lvl = if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") {
        SIMD_AVX512
    } else if is_x86_feature_detected!("avx2") {
        SIMD_AVX2
    } else if is_x86_feature_detected!("sse2") {
        SIMD_SSE2
    } else {
        SIMD_SCALAR
    };
    #[cfg(not(target_arch = "x86_64"))]
    let lvl = SIMD_SCALAR;
    SIMD_LEVEL.store(lvl, Ordering::Relaxed);
    lvl
}

/// ASCII IUPAC complement lookup table (preserves case for revcomp output).
pub const COMPLEMENT_LUT: [u8; 256] = {
    let mut t = [0u8; 256];
    let mut i = 0;
    while i < 256 {
        t[i] = i as u8;
        i += 1;
    }
    t[b'A' as usize] = b'T';
    t[b'T' as usize] = b'A';
    t[b'U' as usize] = b'A';
    t[b'C' as usize] = b'G';
    t[b'G' as usize] = b'C';
    t[b'R' as usize] = b'Y';
    t[b'Y' as usize] = b'R';
    t[b'S' as usize] = b'S';
    t[b'W' as usize] = b'W';
    t[b'K' as usize] = b'M';
    t[b'M' as usize] = b'K';
    t[b'B' as usize] = b'V';
    t[b'V' as usize] = b'B';
    t[b'D' as usize] = b'H';
    t[b'H' as usize] = b'D';
    t[b'N' as usize] = b'N';

    t[b'a' as usize] = b't';
    t[b't' as usize] = b'a';
    t[b'u' as usize] = b'a';
    t[b'c' as usize] = b'g';
    t[b'g' as usize] = b'c';
    t[b'r' as usize] = b'y';
    t[b'y' as usize] = b'r';
    t[b's' as usize] = b's';
    t[b'w' as usize] = b'w';
    t[b'k' as usize] = b'm';
    t[b'm' as usize] = b'k';
    t[b'b' as usize] = b'v';
    t[b'v' as usize] = b'b';
    t[b'd' as usize] = b'h';
    t[b'h' as usize] = b'd';
    t[b'n' as usize] = b'n';
    t
};

/// Uppercase + U->T normalization table (for derep/search/cluster comparison).
pub const NORM_DNA_LUT: [u8; 256] = {
    let mut t = [0u8; 256];
    let mut i = 0;
    while i < 256 {
        let b = i as u8;
        let up = if b >= b'a' && b <= b'z' { b - 32 } else { b };
        t[i] = if up == b'U' { b'T' } else { up };
        i += 1;
    }
    t
};

/// 2-bit DNA encoding for k-mer indexing: A=0, C=1, G=2, T/U=3, invalid=0xFF.
/// Lowercase is masked (returns 0xFF) when soft-masked!
pub const DNA_2BIT_UPPER: [u8; 256] = {
    let mut t = [0xFFu8; 256];
    t[b'A' as usize] = 0;
    t[b'C' as usize] = 1;
    t[b'G' as usize] = 2;
    t[b'T' as usize] = 3;
    t[b'U' as usize] = 3;
    t
};

/// Case-insensitive 2-bit DNA encoding: A/a=0, C/c=1, G/g=2, T/t/U/u=3, invalid=0xFF.
pub const DNA_2BIT_ANY: [u8; 256] = {
    let mut t = [0xFFu8; 256];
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

/// Fast zero-copy normalized DNA equality check (uppercase, U->T).
#[inline]
pub fn normalized_dna_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    if a == b {
        return true;
    }
    a.iter()
        .zip(b.iter())
        .all(|(&x, &y)| NORM_DNA_LUT[x as usize] == NORM_DNA_LUT[y as usize])
}

/// Returns `true` if `src` is already normalized (no lowercase ASCII `a..=z` and no `'U'`).
#[inline]
pub fn is_already_normalized_dna(src: &[u8]) -> bool {
    let len = src.len();
    #[cfg(target_arch = "x86_64")]
    {
        let lvl = simd_level();
        if lvl == SIMD_AVX512 && len >= 64 {
            return unsafe { is_norm_avx512(src.as_ptr(), len) };
        }
        if lvl >= SIMD_AVX2 && len >= 32 {
            return unsafe { is_norm_avx2(src.as_ptr(), len) };
        }
    }
    src.iter().all(|&b| !b.is_ascii_lowercase() && b != b'U')
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn is_norm_avx2(src: *const u8, len: usize) -> bool {
    let v_a = _mm256_set1_epi8((b'a' as i8).wrapping_sub(1));
    let v_z = _mm256_set1_epi8((b'z' as i8).wrapping_add(1));
    let v_u = _mm256_set1_epi8(b'U' as i8);
    let mut i = 0;
    while i + 32 <= len {
        let x = _mm256_loadu_si256(src.add(i) as *const __m256i);
        let is_lower = _mm256_and_si256(_mm256_cmpgt_epi8(x, v_a), _mm256_cmpgt_epi8(v_z, x));
        let is_u = _mm256_cmpeq_epi8(x, v_u);
        if _mm256_movemask_epi8(_mm256_or_si256(is_lower, is_u)) != 0 {
            return false;
        }
        i += 32;
    }
    while i < len {
        let b = *src.add(i);
        if b.is_ascii_lowercase() || b == b'U' {
            return false;
        }
        i += 1;
    }
    true
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "avx512bw")]
unsafe fn is_norm_avx512(src: *const u8, len: usize) -> bool {
    let v_a = _mm512_set1_epi8(b'a' as i8);
    let v_z = _mm512_set1_epi8(b'z' as i8);
    let v_u = _mm512_set1_epi8(b'U' as i8);
    let mut i = 0;
    while i + 64 <= len {
        let x = _mm512_loadu_si512(src.add(i) as *const _);
        let is_lower = _mm512_cmpge_epu8_mask(x, v_a) & _mm512_cmple_epu8_mask(x, v_z);
        let is_u = _mm512_cmpeq_epi8_mask(x, v_u);
        if (is_lower | is_u) != 0 {
            return false;
        }
        i += 64;
    }
    while i < len {
        let b = *src.add(i);
        if b.is_ascii_lowercase() || b == b'U' {
            return false;
        }
        i += 1;
    }
    true
}

/// Normalize DNA into `dst` (uppercase, U->T). Uses AVX-512BW / AVX2 when available.
#[inline]
pub fn normalize_dna_into(src: &[u8], dst: &mut Vec<u8>) {
    let len = src.len();
    dst.clear();
    dst.reserve(len);
    let dst_ptr = dst.spare_capacity_mut().as_mut_ptr() as *mut u8;
    #[cfg(target_arch = "x86_64")]
    {
        let lvl = simd_level();
        if len >= 64 && lvl == SIMD_AVX512 {
            unsafe {
                normalize_dna_avx512(src.as_ptr(), dst_ptr, len);
                dst.set_len(len);
            }
            return;
        }
        if len >= 32 && lvl >= SIMD_AVX2 {
            unsafe {
                normalize_dna_avx2(src.as_ptr(), dst_ptr, len);
                dst.set_len(len);
            }
            return;
        }
    }
    unsafe {
        for (i, &s) in src.iter().enumerate() {
            dst_ptr.add(i).write(NORM_DNA_LUT[s as usize]);
        }
        dst.set_len(len);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn normalize_dna_avx2(src: *const u8, dst: *mut u8, len: usize) {
    let v_a = _mm256_set1_epi8((b'a' as i8).wrapping_sub(1));
    let v_z = _mm256_set1_epi8((b'z' as i8).wrapping_add(1));
    let v_32 = _mm256_set1_epi8(32);
    let v_u = _mm256_set1_epi8(b'U' as i8);
    let v_t = _mm256_set1_epi8(b'T' as i8);
    let mut i = 0;
    while i + 32 <= len {
        let x = _mm256_loadu_si256(src.add(i) as *const __m256i);
        let gt_a = _mm256_cmpgt_epi8(x, v_a);
        let lt_z = _mm256_cmpgt_epi8(v_z, x);
        let is_lower = _mm256_and_si256(gt_a, lt_z);
        let up = _mm256_sub_epi8(x, _mm256_and_si256(is_lower, v_32));
        let is_u = _mm256_cmpeq_epi8(up, v_u);
        let norm = _mm256_blendv_epi8(up, v_t, is_u);
        _mm256_storeu_si256(dst.add(i) as *mut __m256i, norm);
        i += 32;
    }
    while i < len {
        *dst.add(i) = NORM_DNA_LUT[*src.add(i) as usize];
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "avx512bw")]
unsafe fn normalize_dna_avx512(src: *const u8, dst: *mut u8, len: usize) {
    let v_a = _mm512_set1_epi8(b'a' as i8);
    let v_z = _mm512_set1_epi8(b'z' as i8);
    let v_32 = _mm512_set1_epi8(32);
    let v_u = _mm512_set1_epi8(b'U' as i8);
    let v_t = _mm512_set1_epi8(b'T' as i8);
    let mut i = 0;
    while i + 64 <= len {
        let x = _mm512_loadu_si512(src.add(i) as *const _);
        let ge_a = _mm512_cmpge_epu8_mask(x, v_a);
        let le_z = _mm512_cmple_epu8_mask(x, v_z);
        let up = _mm512_mask_sub_epi8(x, ge_a & le_z, x, v_32);
        let is_u = _mm512_cmpeq_epi8_mask(up, v_u);
        let norm = _mm512_mask_mov_epi8(up, is_u, v_t);
        _mm512_storeu_si512(dst.add(i) as *mut _, norm);
        i += 64;
    }
    while i < len {
        *dst.add(i) = NORM_DNA_LUT[*src.add(i) as usize];
        i += 1;
    }
}

/// Reverse-complement `src` into `dst` (preserves case and full IUPAC alphabet).
/// Fast AVX2 path when all bases are uppercase A/C/G/T/N.
#[inline]
pub fn revcomp_into(src: &[u8], dst: &mut Vec<u8>) {
    let len = src.len();
    dst.clear();
    dst.reserve(len);
    let dst_ptr = dst.spare_capacity_mut().as_mut_ptr() as *mut u8;
    #[cfg(target_arch = "x86_64")]
    {
        if len >= 32 && simd_level() >= SIMD_AVX2 {
            unsafe {
                if revcomp_avx2_acgtn(src.as_ptr(), dst_ptr, len) {
                    dst.set_len(len);
                    return;
                }
            }
        }
    }
    unsafe {
        for (i, &b) in src.iter().rev().enumerate() {
            dst_ptr.add(i).write(COMPLEMENT_LUT[b as usize]);
        }
        dst.set_len(len);
    }
}

/// Normalized (uppercase, U->T) reverse complement into `dst`.
#[inline]
pub fn revcomp_normalized_into(src: &[u8], dst: &mut Vec<u8>) {
    revcomp_into(src, dst);
    for b in dst.iter_mut() {
        *b = NORM_DNA_LUT[*b as usize];
    }
}

/// Fast AVX2 reverse-complement for standard uppercase A/C/G/T/N sequences.
/// Returns `false` if any non-ACGTN byte is encountered (caller falls back to full IUPAC LUT).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn revcomp_avx2_acgtn(src: *const u8, dst: *mut u8, len: usize) -> bool {
    // Uppercase A(0x41), C(0x43), G(0x47), T(0x54), N(0x4E):
    // Low nibble uniquely identifies each among ACGTN:
    // A: 1 -> T, C: 3 -> G, G: 7 -> C, T: 4 -> A, N: 14 -> N
    // Check that all bytes are in {A,C,G,T,N} via vpshufb validation!
    let rev_shuf = _mm256_setr_epi8(
        15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0,
        15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0,
    );
    let low_mask = _mm256_set1_epi8(0x0F);
    // Expected byte for each low nibble (0xFF for invalid)
    let expect_lut = _mm256_setr_epi8(
        0, b'A' as i8, 0, b'C' as i8, b'T' as i8, 0, 0, b'G' as i8,
        0, 0, 0, 0, 0, 0, b'N' as i8, 0,
        0, b'A' as i8, 0, b'C' as i8, b'T' as i8, 0, 0, b'G' as i8,
        0, 0, 0, 0, 0, 0, b'N' as i8, 0,
    );
    let comp_lut = _mm256_setr_epi8(
        0, b'T' as i8, 0, b'G' as i8, b'A' as i8, 0, 0, b'C' as i8,
        0, 0, 0, 0, 0, 0, b'N' as i8, 0,
        0, b'T' as i8, 0, b'G' as i8, b'A' as i8, 0, 0, b'C' as i8,
        0, 0, 0, 0, 0, 0, b'N' as i8, 0,
    );

    let mut i = 0;
    while i + 32 <= len {
        let src_pos = len - i - 32;
        let x = _mm256_loadu_si256(src.add(src_pos) as *const __m256i);
        let lo = _mm256_and_si256(x, low_mask);
        let expected = _mm256_shuffle_epi8(expect_lut, lo);
        let valid = _mm256_cmpeq_epi8(x, expected);
        if _mm256_movemask_epi8(valid) != -1i32 {
            return false;
        }
        let comp = _mm256_shuffle_epi8(comp_lut, lo);
        let rev_in_lane = _mm256_shuffle_epi8(comp, rev_shuf);
        let rev_full = _mm256_permute2x128_si256(rev_in_lane, rev_in_lane, 0x01);
        _mm256_storeu_si256(dst.add(i) as *mut __m256i, rev_full);
        i += 32;
    }
    while i < len {
        let b = *src.add(len - 1 - i);
        *dst.add(i) = COMPLEMENT_LUT[b as usize];
        i += 1;
    }
    true
}

/// Count 'N' and 'n' bases in `seq` using AVX-512 / AVX2 / scalar.
#[inline]
pub fn count_ns(seq: &[u8]) -> usize {
    let len = seq.len();
    #[cfg(target_arch = "x86_64")]
    {
        let lvl = simd_level();
        if len >= 64 && lvl == SIMD_AVX512 {
            return unsafe { count_ns_avx512(seq.as_ptr(), len) };
        }
        if len >= 32 && lvl >= SIMD_AVX2 {
            return unsafe { count_ns_avx2(seq.as_ptr(), len) };
        }
    }
    seq.iter().filter(|&&b| b == b'N' || b == b'n').count()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn count_ns_avx2(ptr: *const u8, len: usize) -> usize {
    let vn = _mm256_set1_epi8(b'N' as i8);
    let mask_up = _mm256_set1_epi8(!0x20u8 as i8);
    let mut i = 0;
    let mut total = 0usize;
    while i + 32 <= len {
        let x = _mm256_loadu_si256(ptr.add(i) as *const __m256i);
        let up = _mm256_and_si256(x, mask_up);
        let eq = _mm256_cmpeq_epi8(up, vn);
        total += (_mm256_movemask_epi8(eq) as u32).count_ones() as usize;
        i += 32;
    }
    while i < len {
        let b = *ptr.add(i);
        if b == b'N' || b == b'n' {
            total += 1;
        }
        i += 1;
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "avx512bw")]
unsafe fn count_ns_avx512(ptr: *const u8, len: usize) -> usize {
    let vn = _mm512_set1_epi8(b'N' as i8);
    let mask_up = _mm512_set1_epi8(!0x20u8 as i8);
    let mut i = 0;
    let mut total = 0usize;
    while i + 64 <= len {
        let x = _mm512_loadu_si512(ptr.add(i) as *const _);
        let up = _mm512_and_si512(x, mask_up);
        let m = _mm512_cmpeq_epi8_mask(up, vn);
        total += m.count_ones() as usize;
        i += 64;
    }
    while i < len {
        let b = *ptr.add(i);
        if b == b'N' || b == b'n' {
            total += 1;
        }
        i += 1;
    }
    total
}

/// Count mismatches between two equal-length normalized DNA slices (case-insensitive via & ~0x20).
/// Fast early-exit when `max_diffs` is exceeded! Uses AVX-512, AVX2, SSE2 (16B), and 8B SWAR.
#[inline]
pub fn count_mismatches_bounded(a: &[u8], b: &[u8], max_diffs: usize) -> usize {
    debug_assert_eq!(a.len(), b.len());
    let len = a.len();
    #[cfg(target_arch = "x86_64")]
    {
        let lvl = simd_level();
        // Fast early reject on first 16/32 bytes when max_diffs is tight (common in fastq_mergepairs)
        if len >= 32 && max_diffs < 20 && lvl >= SIMD_AVX2 {
            let head_diffs = unsafe { count_mismatches_avx2_one(a.as_ptr(), b.as_ptr()) };
            if head_diffs > max_diffs {
                return head_diffs;
            }
            if len >= 64 && lvl == SIMD_AVX512 {
                return head_diffs
                    + unsafe {
                        count_mismatches_avx512(
                            a.as_ptr().add(32),
                            b.as_ptr().add(32),
                            len - 32,
                            max_diffs - head_diffs,
                        )
                    };
            }
            return head_diffs
                + unsafe {
                    count_mismatches_avx2(
                        a.as_ptr().add(32),
                        b.as_ptr().add(32),
                        len - 32,
                        max_diffs - head_diffs,
                    )
                };
        }
        if len >= 64 && lvl == SIMD_AVX512 {
            return unsafe { count_mismatches_avx512(a.as_ptr(), b.as_ptr(), len, max_diffs) };
        }
        if len >= 32 && lvl >= SIMD_AVX2 {
            return unsafe { count_mismatches_avx2(a.as_ptr(), b.as_ptr(), len, max_diffs) };
        }
        if len >= 16 && lvl >= SIMD_SSE2 {
            return unsafe { count_mismatches_sse2(a.as_ptr(), b.as_ptr(), len, max_diffs) };
        }
    }
    let mut diffs = 0usize;
    for (&x, &y) in a.iter().zip(b.iter()) {
        if (x & !0x20) != (y & !0x20) {
            diffs += 1;
            if diffs > max_diffs {
                return diffs;
            }
        }
    }
    diffs
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn count_mismatches_sse2(
    a: *const u8,
    b: *const u8,
    len: usize,
    max_diffs: usize,
) -> usize {
    let mask_up = _mm_set1_epi8(!0x20u8 as i8);
    let mut i = 0;
    let mut diffs = 0usize;
    while i + 16 <= len {
        let va = _mm_and_si128(_mm_loadu_si128(a.add(i) as *const __m128i), mask_up);
        let vb = _mm_and_si128(_mm_loadu_si128(b.add(i) as *const __m128i), mask_up);
        let eq = _mm_cmpeq_epi8(va, vb);
        let mm = (!_mm_movemask_epi8(eq)) & 0xFFFF;
        diffs += (mm as u32).count_ones() as usize;
        if diffs > max_diffs {
            return diffs;
        }
        i += 16;
    }
    while i < len {
        if (*a.add(i) & !0x20) != (*b.add(i) & !0x20) {
            diffs += 1;
            if diffs > max_diffs {
                return diffs;
            }
        }
        i += 1;
    }
    diffs
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn count_mismatches_avx2_one(a: *const u8, b: *const u8) -> usize {
    let mask_up = _mm256_set1_epi8(!0x20u8 as i8);
    let va = _mm256_and_si256(_mm256_loadu_si256(a as *const __m256i), mask_up);
    let vb = _mm256_and_si256(_mm256_loadu_si256(b as *const __m256i), mask_up);
    let eq = _mm256_cmpeq_epi8(va, vb);
    let mm = !(_mm256_movemask_epi8(eq) as u32);
    mm.count_ones() as usize
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn count_mismatches_avx2(
    a: *const u8,
    b: *const u8,
    len: usize,
    max_diffs: usize,
) -> usize {
    let mask_up = _mm256_set1_epi8(!0x20u8 as i8);
    let mut i = 0;
    let mut diffs = 0usize;
    while i + 32 <= len {
        let va = _mm256_and_si256(_mm256_loadu_si256(a.add(i) as *const __m256i), mask_up);
        let vb = _mm256_and_si256(_mm256_loadu_si256(b.add(i) as *const __m256i), mask_up);
        let eq = _mm256_cmpeq_epi8(va, vb);
        let mm = !(_mm256_movemask_epi8(eq) as u32);
        diffs += mm.count_ones() as usize;
        if diffs > max_diffs {
            return diffs;
        }
        i += 32;
    }
    while i < len {
        if (*a.add(i) & !0x20) != (*b.add(i) & !0x20) {
            diffs += 1;
            if diffs > max_diffs {
                return diffs;
            }
        }
        i += 1;
    }
    diffs
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "avx512bw")]
unsafe fn count_mismatches_avx512(
    a: *const u8,
    b: *const u8,
    len: usize,
    max_diffs: usize,
) -> usize {
    let mask_up = _mm512_set1_epi8(!0x20u8 as i8);
    let mut i = 0;
    let mut diffs = 0usize;
    while i + 64 <= len {
        let va = _mm512_and_si512(_mm512_loadu_si512(a.add(i) as *const _), mask_up);
        let vb = _mm512_and_si512(_mm512_loadu_si512(b.add(i) as *const _), mask_up);
        let neq = _mm512_cmpneq_epi8_mask(va, vb);
        diffs += neq.count_ones() as usize;
        if diffs > max_diffs {
            return diffs;
        }
        i += 64;
    }
    while i < len {
        if (*a.add(i) & !0x20) != (*b.add(i) & !0x20) {
            diffs += 1;
            if diffs > max_diffs {
                return diffs;
            }
        }
        i += 1;
    }
    diffs
}

/// Build a 256-entry Phred error probability lookup table for a given ASCII offset.
pub fn build_phred_ee_lut(ascii_offset: i32) -> [f64; 256] {
    let mut lut = [0.0f64; 256];
    for (c, slot) in lut.iter_mut().enumerate() {
        let q = (c as i32 - ascii_offset).max(0);
        *slot = 10.0f64.powf(-(q as f64) / 10.0);
    }
    lut
}

/// Fast 4-way unrolled expected-error sum using a precomputed LUT.
#[inline]
pub fn sum_expected_errors(qual: &[u8], lut: &[f64; 256]) -> f64 {
    let mut s0 = 0.0f64;
    let mut s1 = 0.0f64;
    let mut s2 = 0.0f64;
    let mut s3 = 0.0f64;
    let chunks = qual.chunks_exact(4);
    let rem = chunks.remainder();
    for ch in chunks {
        s0 += lut[ch[0] as usize];
        s1 += lut[ch[1] as usize];
        s2 += lut[ch[2] as usize];
        s3 += lut[ch[3] as usize];
    }
    for &b in rem {
        s0 += lut[b as usize];
    }
    (s0 + s1) + (s2 + s3)
}

/// Precomputed L1-resident posterior quality score tables for `fastq_mergepairs`
/// (Edgar & Flyvbjerg 2015 Bayesian model).
pub struct MergeQualTables {
    pub match_q: [[u8; 64]; 64],
    pub mismatch_q: [[u8; 64]; 64],
    pub p_err: [f64; 64],
    pub match_p: [[f64; 64]; 64],
    pub mismatch_p: [[f64; 64]; 64],
}

impl MergeQualTables {
    pub fn new(qminout: i32, qmaxout: i32, asciiout: i32) -> Self {
        let mut p_err = [0.0f64; 64];
        for (q, slot) in p_err.iter_mut().enumerate() {
            *slot = 10.0f64.powf(-(q as f64) / 10.0);
        }
        let mut match_q = [[0u8; 64]; 64];
        let mut mismatch_q = [[0u8; 64]; 64];
        let mut match_p = [[0.0f64; 64]; 64];
        let mut mismatch_p = [[0.0f64; 64]; 64];

        for q1 in 0..64usize {
            let p1 = p_err[q1];
            for q2 in 0..64usize {
                let p2 = p_err[q2];
                // Match posterior error probability
                let denom_m = 1.0 - p1 - p2 + (4.0 / 3.0) * p1 * p2;
                let pm = if denom_m > 0.0 {
                    ((p1 * p2) / 3.0) / denom_m
                } else {
                    1.0
                };
                match_p[q1][q2] = pm;
                let qm = if pm > 0.0 {
                    (-10.0 * pm.log10()).round() as i32
                } else {
                    qmaxout
                };
                match_q[q1][q2] = (qm.clamp(qminout, qmaxout) + asciiout) as u8;

                // Mismatch posterior error probability (when q1 >= q2, pick base 1)
                let (p_hi, p_lo) = if q1 >= q2 { (p1, p2) } else { (p2, p1) };
                let denom_mm = p_hi + p_lo - (4.0 / 3.0) * p_hi * p_lo;
                let pmm = if denom_mm > 0.0 {
                    (p_hi * (1.0 - p_lo / 3.0)) / denom_mm
                } else {
                    0.75
                };
                mismatch_p[q1][q2] = pmm;
                let qmm = if pmm > 0.0 {
                    (-10.0 * pmm.log10()).round() as i32
                } else {
                    qmaxout
                };
                mismatch_q[q1][q2] = (qmm.clamp(qminout, qmaxout) + asciiout) as u8;
            }
        }
        Self {
            match_q,
            mismatch_q,
            p_err,
            match_p,
            mismatch_p,
        }
    }
}
