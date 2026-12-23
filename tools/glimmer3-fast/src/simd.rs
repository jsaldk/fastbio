//! Runtime-dispatched AVX-512 / AVX2 / scalar SIMD kernels for DNA encoding,
//! 6-frame stop-codon scanning, and reverse-complement.

/// Encode ASCII DNA into 2-bit values (`0=A, 1=C, 2=G, 3=T`, other -> `0`)
/// and return the count of G/C bases.
pub fn encode_dna_and_count_gc(src: &[u8], dst: &mut [u8]) -> usize {
    debug_assert_eq!(src.len(), dst.len());
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if is_x86_feature_detected!("avx512bw") {
            // SAFETY: CPU feature verified at runtime.
            return unsafe { encode_dna_avx512(src, dst) };
        }
        if is_x86_feature_detected!("avx2") {
            // SAFETY: CPU feature verified at runtime.
            return unsafe { encode_dna_avx2(src, dst) };
        }
    }
    encode_dna_scalar(src, dst)
}

#[inline]
pub fn encode_dna_scalar(src: &[u8], dst: &mut [u8]) -> usize {
    let mut gc = 0usize;
    for (&b, d) in src.iter().zip(dst.iter_mut()) {
        let code = match b | 0x20 {
            b'a' => 0u8,
            b'c' => {
                gc += 1;
                1u8
            }
            b'g' => {
                gc += 1;
                2u8
            }
            b't' | b'u' => 3u8,
            _ => 0u8,
        };
        *d = code;
    }
    gc
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn encode_dna_avx2(src: &[u8], dst: &mut [u8]) -> usize {
    #[cfg(target_arch = "x86")]
    use core::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::*;

    let n = src.len();
    let mut i = 0usize;
    let mut gc = 0usize;

    let mask_lc = _mm256_set1_epi8(0x20);
    let vc = _mm256_set1_epi8(b'c' as i8);
    let vg = _mm256_set1_epi8(b'g' as i8);
    let vt = _mm256_set1_epi8(b't' as i8);
    let vu = _mm256_set1_epi8(b'u' as i8);
    let v1 = _mm256_set1_epi8(1);
    let v2 = _mm256_set1_epi8(2);
    let v3 = _mm256_set1_epi8(3);

    while i + 32 <= n {
        let raw = _mm256_loadu_si256(src.as_ptr().add(i) as *const __m256i);
        let lc = _mm256_or_si256(raw, mask_lc);
        let is_c = _mm256_cmpeq_epi8(lc, vc);
        let is_g = _mm256_cmpeq_epi8(lc, vg);
        let is_t = _mm256_or_si256(_mm256_cmpeq_epi8(lc, vt), _mm256_cmpeq_epi8(lc, vu));

        let is_gc = _mm256_or_si256(is_c, is_g);
        gc += (_mm256_movemask_epi8(is_gc) as u32).count_ones() as usize;

        let code = _mm256_or_si256(
            _mm256_or_si256(_mm256_and_si256(is_c, v1), _mm256_and_si256(is_g, v2)),
            _mm256_and_si256(is_t, v3),
        );
        _mm256_storeu_si256(dst.as_mut_ptr().add(i) as *mut __m256i, code);
        i += 32;
    }

    gc + encode_dna_scalar(&src[i..], &mut dst[i..])
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512bw")]
unsafe fn encode_dna_avx512(src: &[u8], dst: &mut [u8]) -> usize {
    #[cfg(target_arch = "x86")]
    use core::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::*;

    let n = src.len();
    let mut i = 0usize;
    let mut gc = 0usize;

    let mask_lc = _mm512_set1_epi8(0x20);
    let vc = _mm512_set1_epi8(b'c' as i8);
    let vg = _mm512_set1_epi8(b'g' as i8);
    let vt = _mm512_set1_epi8(b't' as i8);
    let vu = _mm512_set1_epi8(b'u' as i8);
    let v0 = _mm512_setzero_si512();
    let v1 = _mm512_set1_epi8(1);
    let v2 = _mm512_set1_epi8(2);
    let v3 = _mm512_set1_epi8(3);

    while i + 64 <= n {
        let raw = _mm512_loadu_si512(src.as_ptr().add(i) as *const _);
        let lc = _mm512_or_si512(raw, mask_lc);
        let mc = _mm512_cmpeq_epi8_mask(lc, vc);
        let mg = _mm512_cmpeq_epi8_mask(lc, vg);
        let mt = _mm512_cmpeq_epi8_mask(lc, vt) | _mm512_cmpeq_epi8_mask(lc, vu);
        gc += (mc | mg).count_ones() as usize;

        let r1 = _mm512_mask_blend_epi8(mc, v0, v1);
        let r2 = _mm512_mask_blend_epi8(mg, r1, v2);
        let r3 = _mm512_mask_blend_epi8(mt, r2, v3);
        _mm512_storeu_si512(dst.as_mut_ptr().add(i) as *mut _, r3);
        i += 64;
    }

    gc + encode_dna_scalar(&src[i..], &mut dst[i..])
}

/// Scan a 2-bit encoded DNA slice `bases` (values `0..4`) for all stop codons on both
/// forward and reverse strands across positions `0..limit` (where `limit + 2 < bases.len()`).
///
/// `fwd_stops` contains 6-bit codon values `(b0<<4)|(b1<<2)|b2` for forward stop codons;
/// `rev_stops` contains 6-bit forward-strand codon values corresponding to reverse-complement stops.
///
/// Returns `[f0, f1, f2, r0, r1, r2]` where each vector holds sorted 0-based start positions `p`
/// of stop codons with `p % 3 == frame`.
pub fn scan_stops_6frame(
    bases: &[u8],
    limit: usize,
    fwd_stop_mask: u64,
    rev_stop_mask: u64,
) -> [Vec<u32>; 6] {
    let cap = (limit / 60).max(16);
    let mut out = [
        Vec::with_capacity(cap),
        Vec::with_capacity(cap),
        Vec::with_capacity(cap),
        Vec::with_capacity(cap),
        Vec::with_capacity(cap),
        Vec::with_capacity(cap),
    ];
    if limit == 0 || bases.len() < limit + 2 {
        return out;
    }

    let mut fwd_list = [0u8; 4];
    let mut fwd_cnt = 0usize;
    let mut rev_list = [0u8; 4];
    let mut rev_cnt = 0usize;
    let mut m = fwd_stop_mask;
    while m != 0 && fwd_cnt < 4 {
        let tz = m.trailing_zeros() as u8;
        fwd_list[fwd_cnt] = tz;
        fwd_cnt += 1;
        m &= m - 1;
    }
    let fwd_exact = m == 0 && fwd_cnt > 0;

    let mut mr = rev_stop_mask;
    while mr != 0 && rev_cnt < 4 {
        let tz = mr.trailing_zeros() as u8;
        rev_list[rev_cnt] = tz;
        rev_cnt += 1;
        mr &= mr - 1;
    }
    let rev_exact = mr == 0 && rev_cnt > 0;

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if fwd_exact && rev_exact {
        if is_x86_feature_detected!("avx512bw") {
            unsafe {
                scan_stops_avx512(
                    bases,
                    limit,
                    &fwd_list[..fwd_cnt],
                    &rev_list[..rev_cnt],
                    &mut out,
                );
            }
            return out;
        }
        if is_x86_feature_detected!("avx2") {
            unsafe {
                scan_stops_avx2(
                    bases,
                    limit,
                    &fwd_list[..fwd_cnt],
                    &rev_list[..rev_cnt],
                    &mut out,
                );
            }
            return out;
        }
    }

    scan_stops_scalar(bases, 0, limit, fwd_stop_mask, rev_stop_mask, &mut out);
    out
}

#[inline]
fn scan_stops_scalar(
    bases: &[u8],
    start: usize,
    limit: usize,
    fwd_stop_mask: u64,
    rev_stop_mask: u64,
    out: &mut [Vec<u32>; 6],
) {
    let mut rem = start % 3;
    for p in start..limit {
        let c = ((bases[p] as usize) << 4) | ((bases[p + 1] as usize) << 2) | (bases[p + 2] as usize);
        let bit = 1u64 << c;
        if (fwd_stop_mask & bit) != 0 {
            out[rem].push(p as u32);
        }
        if (rev_stop_mask & bit) != 0 {
            out[3 + rem].push(p as u32);
        }
        rem += 1;
        if rem == 3 {
            rem = 0;
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn scan_stops_avx2(
    bases: &[u8],
    limit: usize,
    fwd: &[u8],
    rev: &[u8],
    out: &mut [Vec<u32>; 6],
) {
    #[cfg(target_arch = "x86")]
    use core::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::*;

    let mut i = 0usize;
    let mask_lo2 = _mm256_set1_epi8(0x03);
    let mask_mid2 = _mm256_set1_epi8(0x0C);
    let mask_hi2 = _mm256_set1_epi8(0x30);

    let f0 = _mm256_set1_epi8(fwd[0] as i8);
    let f1 = _mm256_set1_epi8(*fwd.get(1).unwrap_or(&fwd[0]) as i8);
    let f2 = _mm256_set1_epi8(*fwd.get(2).unwrap_or(&fwd[0]) as i8);
    let f3 = _mm256_set1_epi8(*fwd.get(3).unwrap_or(&fwd[0]) as i8);

    let r0 = _mm256_set1_epi8(rev[0] as i8);
    let r1 = _mm256_set1_epi8(*rev.get(1).unwrap_or(&rev[0]) as i8);
    let r2 = _mm256_set1_epi8(*rev.get(2).unwrap_or(&rev[0]) as i8);
    let r3 = _mm256_set1_epi8(*rev.get(3).unwrap_or(&rev[0]) as i8);

    let ptr = bases.as_ptr();
    while i + 32 <= limit {
        let b0 = _mm256_loadu_si256(ptr.add(i) as *const __m256i);
        let b1 = _mm256_loadu_si256(ptr.add(i + 1) as *const __m256i);
        let b2 = _mm256_loadu_si256(ptr.add(i + 2) as *const __m256i);

        let s0 = _mm256_and_si256(_mm256_slli_epi16(b0, 4), mask_hi2);
        let s1 = _mm256_and_si256(_mm256_slli_epi16(b1, 2), mask_mid2);
        let s2 = _mm256_and_si256(b2, mask_lo2);
        let cod = _mm256_or_si256(_mm256_or_si256(s0, s1), s2);

        let mut mf = _mm256_or_si256(_mm256_cmpeq_epi8(cod, f0), _mm256_cmpeq_epi8(cod, f1));
        if fwd.len() > 2 {
            mf = _mm256_or_si256(mf, _mm256_cmpeq_epi8(cod, f2));
        }
        if fwd.len() > 3 {
            mf = _mm256_or_si256(mf, _mm256_cmpeq_epi8(cod, f3));
        }

        let mut mr = _mm256_or_si256(_mm256_cmpeq_epi8(cod, r0), _mm256_cmpeq_epi8(cod, r1));
        if rev.len() > 2 {
            mr = _mm256_or_si256(mr, _mm256_cmpeq_epi8(cod, r2));
        }
        if rev.len() > 3 {
            mr = _mm256_or_si256(mr, _mm256_cmpeq_epi8(cod, r3));
        }

        let mut bits_f = _mm256_movemask_epi8(mf) as u32;
        while bits_f != 0 {
            let tz = bits_f.trailing_zeros() as usize;
            let p = i + tz;
            out[p % 3].push(p as u32);
            bits_f &= bits_f - 1;
        }

        let mut bits_r = _mm256_movemask_epi8(mr) as u32;
        while bits_r != 0 {
            let tz = bits_r.trailing_zeros() as usize;
            let p = i + tz;
            out[3 + (p % 3)].push(p as u32);
            bits_r &= bits_r - 1;
        }

        i += 32;
    }

    let mut fwd_mask = 0u64;
    for &c in fwd {
        fwd_mask |= 1u64 << c;
    }
    let mut rev_mask = 0u64;
    for &c in rev {
        rev_mask |= 1u64 << c;
    }
    scan_stops_scalar(bases, i, limit, fwd_mask, rev_mask, out);
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512bw")]
unsafe fn scan_stops_avx512(
    bases: &[u8],
    limit: usize,
    fwd: &[u8],
    rev: &[u8],
    out: &mut [Vec<u32>; 6],
) {
    #[cfg(target_arch = "x86")]
    use core::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::*;

    let mut i = 0usize;
    let mask_lo2 = _mm512_set1_epi8(0x03);
    let mask_mid2 = _mm512_set1_epi8(0x0C);
    let mask_hi2 = _mm512_set1_epi8(0x30);

    let f0 = _mm512_set1_epi8(fwd[0] as i8);
    let f1 = _mm512_set1_epi8(*fwd.get(1).unwrap_or(&fwd[0]) as i8);
    let f2 = _mm512_set1_epi8(*fwd.get(2).unwrap_or(&fwd[0]) as i8);
    let f3 = _mm512_set1_epi8(*fwd.get(3).unwrap_or(&fwd[0]) as i8);

    let r0 = _mm512_set1_epi8(rev[0] as i8);
    let r1 = _mm512_set1_epi8(*rev.get(1).unwrap_or(&rev[0]) as i8);
    let r2 = _mm512_set1_epi8(*rev.get(2).unwrap_or(&rev[0]) as i8);
    let r3 = _mm512_set1_epi8(*rev.get(3).unwrap_or(&rev[0]) as i8);

    let ptr = bases.as_ptr();
    while i + 64 <= limit {
        let b0 = _mm512_loadu_si512(ptr.add(i) as *const _);
        let b1 = _mm512_loadu_si512(ptr.add(i + 1) as *const _);
        let b2 = _mm512_loadu_si512(ptr.add(i + 2) as *const _);

        let s0 = _mm512_and_si512(_mm512_slli_epi16(b0, 4), mask_hi2);
        let s1 = _mm512_and_si512(_mm512_slli_epi16(b1, 2), mask_mid2);
        let s2 = _mm512_and_si512(b2, mask_lo2);
        let cod = _mm512_or_si512(_mm512_or_si512(s0, s1), s2);

        let mut bits_f = _mm512_cmpeq_epi8_mask(cod, f0) | _mm512_cmpeq_epi8_mask(cod, f1);
        if fwd.len() > 2 {
            bits_f |= _mm512_cmpeq_epi8_mask(cod, f2);
        }
        if fwd.len() > 3 {
            bits_f |= _mm512_cmpeq_epi8_mask(cod, f3);
        }

        let mut bits_r = _mm512_cmpeq_epi8_mask(cod, r0) | _mm512_cmpeq_epi8_mask(cod, r1);
        if rev.len() > 2 {
            bits_r |= _mm512_cmpeq_epi8_mask(cod, r2);
        }
        if rev.len() > 3 {
            bits_r |= _mm512_cmpeq_epi8_mask(cod, r3);
        }

        while bits_f != 0 {
            let tz = bits_f.trailing_zeros() as usize;
            let p = i + tz;
            out[p % 3].push(p as u32);
            bits_f &= bits_f - 1;
        }
        while bits_r != 0 {
            let tz = bits_r.trailing_zeros() as usize;
            let p = i + tz;
            out[3 + (p % 3)].push(p as u32);
            bits_r &= bits_r - 1;
        }

        i += 64;
    }

    let mut fwd_mask = 0u64;
    for &c in fwd {
        fwd_mask |= 1u64 << c;
    }
    let mut rev_mask = 0u64;
    for &c in rev {
        rev_mask |= 1u64 << c;
    }
    scan_stops_scalar(bases, i, limit, fwd_mask, rev_mask, out);
}

/// Fast lowercase ASCII reverse-complement.
pub fn revcomp_ascii_lower(src: &[u8], dst: &mut [u8]) {
    debug_assert_eq!(src.len(), dst.len());
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if is_x86_feature_detected!("avx2") && src.len() >= 32 {
        unsafe {
            revcomp_ascii_lower_avx2(src, dst);
        }
        return;
    }
    revcomp_ascii_lower_scalar(src, dst);
}

#[inline]
pub fn comp_ascii_lower(b: u8) -> u8 {
    match b | 0x20 {
        b'a' => b't',
        b'c' => b'g',
        b'g' => b'c',
        b't' | b'u' => b'a',
        b'r' => b'y',
        b'y' => b'r',
        b's' => b's',
        b'w' => b'w',
        b'k' => b'm',
        b'm' => b'k',
        b'b' => b'v',
        b'v' => b'b',
        b'd' => b'h',
        b'h' => b'd',
        _ => b'n',
    }
}

#[inline]
fn revcomp_ascii_lower_scalar(src: &[u8], dst: &mut [u8]) {
    let n = src.len();
    for i in 0..n {
        dst[i] = comp_ascii_lower(src[n - 1 - i]);
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn revcomp_ascii_lower_avx2(src: &[u8], dst: &mut [u8]) {
    #[cfg(target_arch = "x86")]
    use core::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::*;

    let n = src.len();
    let mut i = 0usize;

    let rev_idx = _mm256_setr_epi8(
        15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0,
        15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0,
    );
    let mask_lc = _mm256_set1_epi8(0x20);
    let va = _mm256_set1_epi8(b'a' as i8);
    let vc = _mm256_set1_epi8(b'c' as i8);
    let vg = _mm256_set1_epi8(b'g' as i8);
    let vt = _mm256_set1_epi8(b't' as i8);
    let vn = _mm256_set1_epi8(b'n' as i8);

    while i + 32 <= n {
        let src_off = n - i - 32;
        let v = _mm256_loadu_si256(src.as_ptr().add(src_off) as *const __m256i);
        // Reverse 32 bytes: swap 128-bit lanes then reverse bytes within each lane.
        let swapped = _mm256_permute2x128_si256(v, v, 0x01);
        let rev = _mm256_shuffle_epi8(swapped, rev_idx);
        let lc = _mm256_or_si256(rev, mask_lc);

        let is_a = _mm256_cmpeq_epi8(lc, va);
        let is_c = _mm256_cmpeq_epi8(lc, vc);
        let is_g = _mm256_cmpeq_epi8(lc, vg);
        let is_t = _mm256_cmpeq_epi8(lc, vt);

        let all_acgt = _mm256_or_si256(_mm256_or_si256(is_a, is_c), _mm256_or_si256(is_g, is_t));
        if _mm256_movemask_epi8(all_acgt) == -1i32 {
            let out = _mm256_or_si256(
                _mm256_or_si256(_mm256_and_si256(is_a, vt), _mm256_and_si256(is_c, vg)),
                _mm256_or_si256(_mm256_and_si256(is_g, vc), _mm256_and_si256(is_t, va)),
            );
            _mm256_storeu_si256(dst.as_mut_ptr().add(i) as *mut __m256i, out);
        } else {
            let mut out = _mm256_blendv_epi8(vn, vt, is_a);
            out = _mm256_blendv_epi8(out, vg, is_c);
            out = _mm256_blendv_epi8(out, vc, is_g);
            out = _mm256_blendv_epi8(out, va, is_t);
            _mm256_storeu_si256(dst.as_mut_ptr().add(i) as *mut __m256i, out);
            // Fix any non-N IUPAC codes in the rare slow path.
            for k in 0..32 {
                let raw = src[n - 1 - (i + k)] | 0x20;
                if !matches!(raw, b'a' | b'c' | b'g' | b't') {
                    dst[i + k] = comp_ascii_lower(raw);
                }
            }
        }
        i += 32;
    }

    for k in i..n {
        dst[k] = comp_ascii_lower(src[n - 1 - k]);
    }
}
