//! Runtime-dispatched SIMD batch pair scoring with zero aligned ZMM user-buffer ops.

use std::sync::atomic::{AtomicU8, Ordering};

use crate::matrices::{EXT_IDX, GAP_IDX};

pub const CAP_SCALAR: u8 = 1;
pub const CAP_AVX2: u8 = 2;
pub const CAP_AVX512: u8 = 3;

static SIMD_CAP: AtomicU8 = AtomicU8::new(0);

/// Return cached SIMD capability (`CAP_SCALAR`, `CAP_AVX2`, or `CAP_AVX512`).
///
/// Respects optional `JET2_SIMD=scalar|avx2|avx512` override for verification;
/// otherwise probes hardware features once via an atomic cache.
#[inline]
pub fn simd_cap() -> u8 {
    let cached = SIMD_CAP.load(Ordering::Relaxed);
    if cached != 0 {
        return cached;
    }
    let detected = detect_cap();
    SIMD_CAP.store(detected, Ordering::Relaxed);
    detected
}

/// Human-readable name of the active SIMD backend.
pub fn simd_name() -> &'static str {
    match simd_cap() {
        CAP_AVX512 => "avx512",
        CAP_AVX2 => "avx2",
        _ => "scalar",
    }
}

fn detect_cap() -> u8 {
    if let Ok(val) = std::env::var("JET2_SIMD") {
        match val.to_ascii_lowercase().as_str() {
            "scalar" => return CAP_SCALAR,
            "avx2" => {
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                {
                    if is_x86_feature_detected!("avx2") {
                        return CAP_AVX2;
                    }
                }
                return CAP_SCALAR;
            }
            "avx512" => {
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                {
                    if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") {
                        return CAP_AVX512;
                    }
                    if is_x86_feature_detected!("avx2") {
                        return CAP_AVX2;
                    }
                }
                return CAP_SCALAR;
            }
            _ => {}
        }
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") {
            return CAP_AVX512;
        }
        if is_x86_feature_detected!("avx2") {
            return CAP_AVX2;
        }
    }
    CAP_SCALAR
}

/// Split 24x24 integer substitution matrix into two 16-byte `i8` halves per row
/// for branchless `pshufb` lookups (`lo`: indices `0..16`, `hi`: indices `16..23`, zero-padded).
pub struct MatI8 {
    pub lo: [[i8; 16]; 24],
    pub hi: [[i8; 16]; 24],
}

impl MatI8 {
    pub const fn from_i32(scores: &[i32; 24 * 24]) -> Self {
        let mut lo = [[0i8; 16]; 24];
        let mut hi = [[0i8; 16]; 24];
        let mut r = 0;
        while r < 24 {
            let mut c = 0;
            while c < 16 {
                lo[r][c] = scores[r * 24 + c] as i8;
                c += 1;
            }
            // Indices 16..23 hold real residues; 23 (GAP) and 24..31 stay 0.
            let mut c = 16;
            while c < 23 {
                hi[r][c - 16] = scores[r * 24 + c] as i8;
                c += 1;
            }
            r += 1;
        }
        Self { lo, hi }
    }
}

/// Max sequences per SIMD transposed batch (`<= 64`).
pub const BATCH_STRIDE: usize = 64;

/// Transpose `m_init` (`<= 64`) row-major sequences of length `aln_len` into `seqs_t`
/// of shape `aln_len * 64`, padding columns `j >= m_init` with `EXT_IDX`.
#[inline]
pub fn transpose_seqs(seqs: &[u8], m_init: usize, aln_len: usize, seqs_t: &mut Vec<u8>) {
    seqs_t.clear();
    seqs_t.resize(aln_len * BATCH_STRIDE, EXT_IDX);
    for j in 0..m_init {
        let row = &seqs[j * aln_len..(j + 1) * aln_len];
        for (k, &r) in row.iter().enumerate() {
            seqs_t[k * BATCH_STRIDE + j] = r;
        }
    }
}

/// Compute exact integer substitution score sums and aligned counts for all pairs `(i, j)`
/// with `0 <= i < j < m_init` (`m_init <= 64`).
///
/// Output matrices have stride `BATCH_STRIDE` (64). Only `j > i` entries are written.
/// Uses `i16` inner accumulators flushed every 2000 columns (max `2000 * 14 = 28000 < 32767`).
#[inline]
pub fn score_pairs_batch_i32(
    seqs: &[u8],
    seqs_t: &[u8],
    m_init: usize,
    aln_len: usize,
    mat: (&[i32; 24 * 24], &MatI8),
    out_score: &mut [i32],
    out_aligned: &mut [u32],
) {
    let (mat_i32, mat_i8) = mat;
    debug_assert!(m_init <= BATCH_STRIDE);
    debug_assert!(seqs_t.len() >= aln_len * BATCH_STRIDE);
    debug_assert!(out_score.len() >= m_init * BATCH_STRIDE);
    debug_assert!(out_aligned.len() >= m_init * BATCH_STRIDE);

    match simd_cap() {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        CAP_AVX512 => unsafe {
            score_pairs_avx512(seqs, seqs_t, m_init, aln_len, mat_i8, out_score, out_aligned);
        },
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        CAP_AVX2 => unsafe {
            score_pairs_avx2(seqs, seqs_t, m_init, aln_len, mat_i8, out_score, out_aligned);
        },
        _ => {
            score_pairs_scalar(seqs, m_init, aln_len, mat_i32, out_score, out_aligned);
        }
    }
}

fn score_pairs_scalar(
    seqs: &[u8],
    m_init: usize,
    aln_len: usize,
    mat: &[i32; 24 * 24],
    out_score: &mut [i32],
    out_aligned: &mut [u32],
) {
    for i in 0..m_init {
        let si = &seqs[i * aln_len..(i + 1) * aln_len];
        let row_out = i * BATCH_STRIDE;
        for j in (i + 1)..m_init {
            let sj = &seqs[j * aln_len..(j + 1) * aln_len];
            let mut score = 0i32;
            let mut aligned = 0u32;
            for (&a, &b) in si.iter().zip(sj.iter()) {
                if a < GAP_IDX && b < GAP_IDX {
                    score += mat[(a as usize) * 24 + (b as usize)];
                    aligned += 1;
                }
            }
            out_score[row_out + j] = score;
            out_aligned[row_out + j] = aligned;
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn score_pairs_avx2(
    seqs: &[u8],
    seqs_t: &[u8],
    m_init: usize,
    aln_len: usize,
    mat_i8: &MatI8,
    out_score: &mut [i32],
    out_aligned: &mut [u32],
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    const CHUNK: usize = 2000;
    let v15 = _mm256_set1_epi8(15);
    let v16 = _mm256_set1_epi8(16);
    let v23 = _mm256_set1_epi8(GAP_IDX as i8);
    let has_hi = m_init > 32;

    for i in 0..m_init {
        let si = &seqs[i * aln_len..(i + 1) * aln_len];
        let row_out = i * BATCH_STRIDE;

        // First half: j in 0..32 (only needed if i + 1 < 32).
        if i + 1 < 32 {
            let mut tot_sc = [0i32; 32];
            let mut tot_al = [0u32; 32];
            let mut start = 0usize;
            while start < aln_len {
                let end = (start + CHUNK).min(aln_len);
                let mut acc_sc_0 = _mm256_setzero_si256();
                let mut acc_sc_1 = _mm256_setzero_si256();
                let mut acc_al_0 = _mm256_setzero_si256();
                let mut acc_al_1 = _mm256_setzero_si256();

                for k in start..end {
                    let a = *si.get_unchecked(k);
                    if a >= GAP_IDX {
                        continue;
                    }
                    let r = a as usize;
                    let lut_lo = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                        mat_i8.lo.get_unchecked(r).as_ptr().cast::<__m128i>(),
                    ));
                    let lut_hi = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                        mat_i8.hi.get_unchecked(r).as_ptr().cast::<__m128i>(),
                    ));
                    let c = _mm256_loadu_si256(
                        seqs_t.as_ptr().add(k * BATCH_STRIDE).cast::<__m256i>(),
                    );
                    let is_hi = _mm256_cmpgt_epi8(c, v15);
                    let s_lo = _mm256_shuffle_epi8(lut_lo, _mm256_or_si256(c, is_hi));
                    let s_hi = _mm256_shuffle_epi8(lut_hi, _mm256_sub_epi8(c, v16));
                    let sc = _mm256_or_si256(s_lo, s_hi);
                    let valid = _mm256_cmpgt_epi8(v23, c);

                    let sc_0 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(sc));
                    let sc_1 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(sc));
                    acc_sc_0 = _mm256_add_epi16(acc_sc_0, sc_0);
                    acc_sc_1 = _mm256_add_epi16(acc_sc_1, sc_1);

                    let al_0 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(valid));
                    let al_1 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(valid));
                    acc_al_0 = _mm256_sub_epi16(acc_al_0, al_0);
                    acc_al_1 = _mm256_sub_epi16(acc_al_1, al_1);
                }

                let mut buf_sc = [0i16; 32];
                let mut buf_al = [0u16; 32];
                _mm256_storeu_si256(buf_sc.as_mut_ptr().cast::<__m256i>(), acc_sc_0);
                _mm256_storeu_si256(buf_sc.as_mut_ptr().add(16).cast::<__m256i>(), acc_sc_1);
                _mm256_storeu_si256(buf_al.as_mut_ptr().cast::<__m256i>(), acc_al_0);
                _mm256_storeu_si256(buf_al.as_mut_ptr().add(16).cast::<__m256i>(), acc_al_1);
                for lane in 0..32 {
                    tot_sc[lane] += buf_sc[lane] as i32;
                    tot_al[lane] += buf_al[lane] as u32;
                }
                start = end;
            }
            let hi_j = m_init.min(32);
            out_score[(row_out + i + 1)..(row_out + hi_j)].copy_from_slice(&tot_sc[(i + 1)..hi_j]);
            out_aligned[(row_out + i + 1)..(row_out + hi_j)]
                .copy_from_slice(&tot_al[(i + 1)..hi_j]);
        }

        // Second half: j in 32..m_init (only needed if m_init > 32).
        if has_hi {
            let mut tot_sc = [0i32; 32];
            let mut tot_al = [0u32; 32];
            let mut start = 0usize;
            while start < aln_len {
                let end = (start + CHUNK).min(aln_len);
                let mut acc_sc_0 = _mm256_setzero_si256();
                let mut acc_sc_1 = _mm256_setzero_si256();
                let mut acc_al_0 = _mm256_setzero_si256();
                let mut acc_al_1 = _mm256_setzero_si256();

                for k in start..end {
                    let a = *si.get_unchecked(k);
                    if a >= GAP_IDX {
                        continue;
                    }
                    let r = a as usize;
                    let lut_lo = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                        mat_i8.lo.get_unchecked(r).as_ptr().cast::<__m128i>(),
                    ));
                    let lut_hi = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                        mat_i8.hi.get_unchecked(r).as_ptr().cast::<__m128i>(),
                    ));
                    let c = _mm256_loadu_si256(
                        seqs_t.as_ptr().add(k * BATCH_STRIDE + 32).cast::<__m256i>(),
                    );
                    let is_hi = _mm256_cmpgt_epi8(c, v15);
                    let s_lo = _mm256_shuffle_epi8(lut_lo, _mm256_or_si256(c, is_hi));
                    let s_hi = _mm256_shuffle_epi8(lut_hi, _mm256_sub_epi8(c, v16));
                    let sc = _mm256_or_si256(s_lo, s_hi);
                    let valid = _mm256_cmpgt_epi8(v23, c);

                    let sc_0 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(sc));
                    let sc_1 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(sc));
                    acc_sc_0 = _mm256_add_epi16(acc_sc_0, sc_0);
                    acc_sc_1 = _mm256_add_epi16(acc_sc_1, sc_1);

                    let al_0 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(valid));
                    let al_1 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(valid));
                    acc_al_0 = _mm256_sub_epi16(acc_al_0, al_0);
                    acc_al_1 = _mm256_sub_epi16(acc_al_1, al_1);
                }

                let mut buf_sc = [0i16; 32];
                let mut buf_al = [0u16; 32];
                _mm256_storeu_si256(buf_sc.as_mut_ptr().cast::<__m256i>(), acc_sc_0);
                _mm256_storeu_si256(buf_sc.as_mut_ptr().add(16).cast::<__m256i>(), acc_sc_1);
                _mm256_storeu_si256(buf_al.as_mut_ptr().cast::<__m256i>(), acc_al_0);
                _mm256_storeu_si256(buf_al.as_mut_ptr().add(16).cast::<__m256i>(), acc_al_1);
                for lane in 0..32 {
                    tot_sc[lane] += buf_sc[lane] as i32;
                    tot_al[lane] += buf_al[lane] as u32;
                }
                start = end;
            }
            let lo_j = (i + 1).max(32);
            out_score[(row_out + lo_j)..(row_out + m_init)]
                .copy_from_slice(&tot_sc[(lo_j - 32)..(m_init - 32)]);
            out_aligned[(row_out + lo_j)..(row_out + m_init)]
                .copy_from_slice(&tot_al[(lo_j - 32)..(m_init - 32)]);
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn score_pairs_avx512(
    seqs: &[u8],
    seqs_t: &[u8],
    m_init: usize,
    aln_len: usize,
    mat_i8: &MatI8,
    out_score: &mut [i32],
    out_aligned: &mut [u32],
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    const CHUNK: usize = 2000;
    let v16 = _mm512_set1_epi8(16);
    let v23 = _mm512_set1_epi8(GAP_IDX as i8);
    let ones16 = _mm512_set1_epi16(1);

    for i in 0..m_init {
        let si = &seqs[i * aln_len..(i + 1) * aln_len];
        let row_out = i * BATCH_STRIDE;

        let mut tot_sc = [0i32; 64];
        let mut tot_al = [0u32; 64];
        let mut start = 0usize;
        while start < aln_len {
            let end = (start + CHUNK).min(aln_len);
            let mut acc_sc_0 = _mm512_setzero_si512();
            let mut acc_sc_1 = _mm512_setzero_si512();
            let mut acc_al_0 = _mm512_setzero_si512();
            let mut acc_al_1 = _mm512_setzero_si512();

            for k in start..end {
                let a = *si.get_unchecked(k);
                if a >= GAP_IDX {
                    continue;
                }
                let r = a as usize;
                let lo128 = _mm_loadu_si128(mat_i8.lo.get_unchecked(r).as_ptr().cast::<__m128i>());
                let hi128 = _mm_loadu_si128(mat_i8.hi.get_unchecked(r).as_ptr().cast::<__m128i>());
                let lut_lo = _mm512_broadcast_i32x4(lo128);
                let lut_hi = _mm512_broadcast_i32x4(hi128);

                // Unaligned ZMM load only — never aligned user-buffer load/store.
                let c = _mm512_loadu_si512(
                    seqs_t.as_ptr().add(k * BATCH_STRIDE).cast::<__m512i>(),
                );
                let is_hi = _mm512_cmpge_epu8_mask(c, v16);
                let is_valid = _mm512_cmplt_epu8_mask(c, v23);
                let s_lo = _mm512_maskz_shuffle_epi8(!is_hi, lut_lo, c);
                let s_hi = _mm512_maskz_shuffle_epi8(is_hi, lut_hi, _mm512_sub_epi8(c, v16));
                let sc = _mm512_or_si512(s_lo, s_hi);

                let sc_0 = _mm512_cvtepi8_epi16(_mm512_castsi512_si256(sc));
                let sc_1 = _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64::<1>(sc));
                acc_sc_0 = _mm512_add_epi16(acc_sc_0, sc_0);
                acc_sc_1 = _mm512_add_epi16(acc_sc_1, sc_1);

                let valid_lo = is_valid as u32;
                let valid_hi = (is_valid >> 32) as u32;
                acc_al_0 = _mm512_mask_add_epi16(acc_al_0, valid_lo, acc_al_0, ones16);
                acc_al_1 = _mm512_mask_add_epi16(acc_al_1, valid_hi, acc_al_1, ones16);
            }

            // Unaligned ZMM stores only.
            let mut buf_sc = [0i16; 64];
            let mut buf_al = [0u16; 64];
            _mm512_storeu_si512(buf_sc.as_mut_ptr().cast::<__m512i>(), acc_sc_0);
            _mm512_storeu_si512(buf_sc.as_mut_ptr().add(32).cast::<__m512i>(), acc_sc_1);
            _mm512_storeu_si512(buf_al.as_mut_ptr().cast::<__m512i>(), acc_al_0);
            _mm512_storeu_si512(buf_al.as_mut_ptr().add(32).cast::<__m512i>(), acc_al_1);
            for lane in 0..64 {
                tot_sc[lane] += buf_sc[lane] as i32;
                tot_al[lane] += buf_al[lane] as u32;
            }
            start = end;
        }
        out_score[(row_out + i + 1)..(row_out + m_init)].copy_from_slice(&tot_sc[(i + 1)..m_init]);
        out_aligned[(row_out + i + 1)..(row_out + m_init)]
            .copy_from_slice(&tot_al[(i + 1)..m_init]);
    }
}
