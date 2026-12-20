//! Wide (AVX2 / AVX-512BW) striped Smith-Waterman with results identical to
//! ksw.c's SSE2 `ksw_u8` / `ksw_i16`.
//!
//! Upstream pads the query to a multiple of 16 (u8) or 8 (i16) positions and
//! those padding columns take part in the per-row maxima (which feed the
//! sub-optimal score). We keep exactly the upstream logical length `nlen` and
//! mask every position >= nlen out of the maxima and of the `qe` scan. Padding
//! columns never influence lower positions (H/E/F only flow to higher query
//! positions), so all reported values match bit-for-bit.

use crate::ksw::{KswR, KSW_XSTOP, KSW_XSUBO};
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// ksw_u8/ksw_i16's `qe`: the smallest query position holding the maximum of
/// the best row (scan starts at -1, so an all-zero row gives 0); -1 if nlen = 0.
#[inline]
pub fn upstream_qe(nlen: usize, val: impl Fn(usize) -> i32) -> i32 {
    let mut mx = -1;
    let mut qe = -1i32;
    for pos in 0..nlen {
        let v = val(pos);
        if v > mx {
            mx = v;
            qe = pos as i32;
        }
    }
    qe
}

const G_DEFR: KswR = KswR { score: 0, te: -1, qe: -1, score2: -1, te2: -1, tb: -1, qb: -1 };

#[inline(always)]
fn push_b(b: &mut Vec<u64>, imax: i32, i: i32) {
    if b.is_empty() || (b[b.len() - 1] as u32 as i32) + 1 != i {
        b.push((imax as u64) << 32 | i as u32 as u64);
    } else if ((b[b.len() - 1] >> 32) as i32) < imax {
        let l = b.len();
        b[l - 1] = (imax as u64) << 32 | i as u32 as u64;
    }
}

#[inline(always)]
fn finish(r: &mut KswR, b: &[u64], te: i32, qmax: i32) {
    if !b.is_empty() {
        let i = (r.score + qmax - 1) / qmax;
        let low = te - i;
        let high = te + i;
        for &bi in b {
            let e = bi as u32 as i32;
            if (e < low || e > high) && ((bi >> 32) as i32) > r.score2 {
                r.score2 = (bi >> 32) as i32;
                r.te2 = e;
            }
        }
    }
}

/// Upstream profile parameters (shift / max) for a 5x5 matrix.
fn shift_max(mat: &[i8; 25]) -> (u8, u8) {
    let mut shift: u8 = 127;
    let mut mdiff: u8 = 0;
    for &m in mat.iter() {
        if m < shift as i8 {
            shift = m as u8;
        }
        if m > mdiff as i8 {
            mdiff = m as u8;
        }
    }
    ((256u32 - shift as u32) as u8, mdiff)
}

macro_rules! wide_impl {
    ($modname:ident, $feat:literal, $V:ty, $P:expr,
     zero: $zero:expr,
     set8: $set8:expr, set16: $set16:expr,
     adds_u8: $adds_u8:expr, subs_u8: $subs_u8:expr, max_u8: $max_u8:expr,
     adds_i16: $adds_i16:expr, subs_u16: $subs_u16:expr, max_i16: $max_i16:expr,
     and: $and:expr, shl8: $shl8:expr, shl16: $shl16:expr,
     eqzero_all_u8: $eqz:expr, any_gt_i16: $anygt:expr,
     hmax_u8: $hmaxu8:expr, hmax_i16: $hmaxi16:expr) => {
        pub mod $modname {
            use super::*;

            /// u8 kernel. `qp` holds 5*slen vectors, `valid` slen vectors.
            #[target_feature(enable = $feat)]
            #[allow(clippy::too_many_arguments)]
            pub unsafe fn sw_u8(
                query: &[u8],
                nlen: usize,
                target: &[u8],
                mat: &[i8; 25],
                o_del: i32,
                e_del: i32,
                o_ins: i32,
                e_ins: i32,
                xtra: i32,
                buf: &mut Vec<$V>,
            ) -> KswR {
                let p = $P;
                let qlen = query.len();
                let slen = nlen.div_ceil(p).max(1);
                let (shift, qmax) = shift_max(mat);
                // layout: qp[5*slen] valid[slen] h0 h1 e hmax
                buf.clear();
                buf.resize(slen * 10, $zero);
                let base = buf.as_mut_ptr();
                let qp = base;
                let valid = base.add(5 * slen);
                let mut h0p = base.add(6 * slen);
                let mut h1p = base.add(7 * slen);
                let ep = base.add(8 * slen);
                let hmaxp = base.add(9 * slen);
                {
                    let t = std::slice::from_raw_parts_mut(qp as *mut u8, 5 * slen * p);
                    let vm = std::slice::from_raw_parts_mut(valid as *mut u8, slen * p);
                    for a in 0..5 {
                        let ma = &mat[a * 5..a * 5 + 5];
                        for seg in 0..slen {
                            for lane in 0..p {
                                let k = seg + lane * slen;
                                let v: i8 = if k >= qlen { 0 } else { ma[query[k] as usize] };
                                t[(a * slen + seg) * p + lane] = (v as u8).wrapping_add(shift);
                            }
                        }
                    }
                    for seg in 0..slen {
                        for lane in 0..p {
                            vm[seg * p + lane] = if seg + lane * slen < nlen { 0xff } else { 0 };
                        }
                    }
                }
                let mut r = G_DEFR;
                let minsc = if xtra & KSW_XSUBO != 0 { xtra & 0xffff } else { 0x10000 };
                let endsc = if xtra & KSW_XSTOP != 0 { xtra & 0xffff } else { 0x10000 };
                let mut b: Vec<u64> = Vec::new();
                let zero = $zero;
                let oe_del = $set8((o_del + e_del) as i8);
                let e_delv = $set8(e_del as i8);
                let oe_ins = $set8((o_ins + e_ins) as i8);
                let e_insv = $set8(e_ins as i8);
                let shiftv = $set8(shift as i8);
                let mut gmax = 0i32;
                let mut te = -1i32;
                for i in 0..target.len() {
                    let mut f = zero;
                    let mut max = zero;
                    let s = qp.add(target[i] as usize * slen);
                    let mut h = $shl8(*h0p.add(slen - 1));
                    for j in 0..slen {
                        h = $adds_u8(h, *s.add(j));
                        h = $subs_u8(h, shiftv);
                        let mut e = *ep.add(j);
                        h = $max_u8(h, e);
                        h = $max_u8(h, f);
                        max = $max_u8(max, $and(h, *valid.add(j)));
                        *h1p.add(j) = h;
                        e = $subs_u8(e, e_delv);
                        let t = $subs_u8(h, oe_del);
                        e = $max_u8(e, t);
                        *ep.add(j) = e;
                        f = $subs_u8(f, e_insv);
                        let t = $subs_u8(h, oe_ins);
                        f = $max_u8(f, t);
                        h = *h0p.add(j);
                    }
                    'outer: for _k in 0..p {
                        f = $shl8(f);
                        for j in 0..slen {
                            let mut h = *h1p.add(j);
                            h = $max_u8(h, f);
                            *h1p.add(j) = h;
                            h = $subs_u8(h, oe_ins);
                            f = $subs_u8(f, e_insv);
                            if $eqz($subs_u8(f, h)) {
                                break 'outer;
                            }
                        }
                    }
                    let imax = $hmaxu8(max) as i32;
                    if imax >= minsc {
                        push_b(&mut b, imax, i as i32);
                    }
                    if imax > gmax {
                        gmax = imax;
                        te = i as i32;
                        for j in 0..slen {
                            *hmaxp.add(j) = *h1p.add(j);
                        }
                        if gmax + shift as i32 >= 255 || gmax >= endsc {
                            break;
                        }
                    }
                    std::mem::swap(&mut h0p, &mut h1p);
                }
                r.score = if gmax + (shift as i32) < 255 { gmax } else { 255 };
                r.te = te;
                if r.score != 255 {
                    let t = std::slice::from_raw_parts(hmaxp as *const u8, slen * p);
                    r.qe = upstream_qe(nlen, |pos| t[(pos % slen) * p + pos / slen] as i32);
                    finish(&mut r, &b, te, qmax as i32);
                }
                r
            }

            /// i16 kernel.
            #[target_feature(enable = $feat)]
            #[allow(clippy::too_many_arguments)]
            pub unsafe fn sw_i16(
                query: &[u8],
                nlen: usize,
                target: &[u8],
                mat: &[i8; 25],
                o_del: i32,
                e_del: i32,
                o_ins: i32,
                e_ins: i32,
                xtra: i32,
                buf: &mut Vec<$V>,
            ) -> KswR {
                let p = $P / 2;
                let qlen = query.len();
                let slen = nlen.div_ceil(p).max(1);
                let (_shift, qmax) = shift_max(mat);
                buf.clear();
                buf.resize(slen * 10, $zero);
                let base = buf.as_mut_ptr();
                let qp = base;
                let valid = base.add(5 * slen);
                let mut h0p = base.add(6 * slen);
                let mut h1p = base.add(7 * slen);
                let ep = base.add(8 * slen);
                let hmaxp = base.add(9 * slen);
                {
                    let t = std::slice::from_raw_parts_mut(qp as *mut i16, 5 * slen * p);
                    let vm = std::slice::from_raw_parts_mut(valid as *mut u16, slen * p);
                    for a in 0..5 {
                        let ma = &mat[a * 5..a * 5 + 5];
                        for seg in 0..slen {
                            for lane in 0..p {
                                let k = seg + lane * slen;
                                t[(a * slen + seg) * p + lane] = if k >= qlen { 0 } else { ma[query[k] as usize] as i16 };
                            }
                        }
                    }
                    for seg in 0..slen {
                        for lane in 0..p {
                            vm[seg * p + lane] = if seg + lane * slen < nlen { 0xffff } else { 0 };
                        }
                    }
                }
                let mut r = G_DEFR;
                let minsc = if xtra & KSW_XSUBO != 0 { xtra & 0xffff } else { 0x10000 };
                let endsc = if xtra & KSW_XSTOP != 0 { xtra & 0xffff } else { 0x10000 };
                let mut b: Vec<u64> = Vec::new();
                let zero = $zero;
                let oe_del = $set16((o_del + e_del) as i16);
                let e_delv = $set16(e_del as i16);
                let oe_ins = $set16((o_ins + e_ins) as i16);
                let e_insv = $set16(e_ins as i16);
                let mut gmax = 0i32;
                let mut te = -1i32;
                for i in 0..target.len() {
                    let mut f = zero;
                    let mut max = zero;
                    let s = qp.add(target[i] as usize * slen);
                    let mut h = $shl16(*h0p.add(slen - 1));
                    for j in 0..slen {
                        h = $adds_i16(h, *s.add(j));
                        let mut e = *ep.add(j);
                        h = $max_i16(h, e);
                        h = $max_i16(h, f);
                        max = $max_i16(max, $and(h, *valid.add(j)));
                        *h1p.add(j) = h;
                        e = $subs_u16(e, e_delv);
                        let t = $subs_u16(h, oe_del);
                        e = $max_i16(e, t);
                        *ep.add(j) = e;
                        f = $subs_u16(f, e_insv);
                        let t = $subs_u16(h, oe_ins);
                        f = $max_i16(f, t);
                        h = *h0p.add(j);
                    }
                    'outer: for _k in 0..p {
                        f = $shl16(f);
                        for j in 0..slen {
                            let mut h = *h1p.add(j);
                            h = $max_i16(h, f);
                            *h1p.add(j) = h;
                            h = $subs_u16(h, oe_ins);
                            f = $subs_u16(f, e_insv);
                            if !$anygt(f, h) {
                                break 'outer;
                            }
                        }
                    }
                    let imax = $hmaxi16(max) as i32;
                    if imax >= minsc {
                        push_b(&mut b, imax, i as i32);
                    }
                    if imax > gmax {
                        gmax = imax;
                        te = i as i32;
                        for j in 0..slen {
                            *hmaxp.add(j) = *h1p.add(j);
                        }
                        if gmax >= endsc {
                            break;
                        }
                    }
                    std::mem::swap(&mut h0p, &mut h1p);
                }
                r.score = gmax;
                r.te = te;
                {
                    let t = std::slice::from_raw_parts(hmaxp as *const u16, slen * p);
                    r.qe = upstream_qe(nlen, |pos| t[(pos % slen) * p + pos / slen] as i32);
                    finish(&mut r, &b, te, qmax as i32);
                }
                r
            }
        }
    };
}

// ----- AVX2 helpers -----
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn a2_shl8(x: __m256i) -> __m256i {
    _mm256_alignr_epi8(x, _mm256_permute2x128_si256(x, x, 0x08), 15)
}
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn a2_shl16(x: __m256i) -> __m256i {
    _mm256_alignr_epi8(x, _mm256_permute2x128_si256(x, x, 0x08), 14)
}
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn a2_hmax_u8(x: __m256i) -> u8 {
    let mut m = _mm_max_epu8(_mm256_castsi256_si128(x), _mm256_extracti128_si256(x, 1));
    m = _mm_max_epu8(m, _mm_srli_si128(m, 8));
    m = _mm_max_epu8(m, _mm_srli_si128(m, 4));
    m = _mm_max_epu8(m, _mm_srli_si128(m, 2));
    m = _mm_max_epu8(m, _mm_srli_si128(m, 1));
    (_mm_extract_epi16(m, 0) & 0xff) as u8
}
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn a2_hmax_i16(x: __m256i) -> u16 {
    let mut m = _mm_max_epi16(_mm256_castsi256_si128(x), _mm256_extracti128_si256(x, 1));
    m = _mm_max_epi16(m, _mm_srli_si128(m, 8));
    m = _mm_max_epi16(m, _mm_srli_si128(m, 4));
    m = _mm_max_epi16(m, _mm_srli_si128(m, 2));
    _mm_extract_epi16(m, 0) as u16
}

wide_impl!(avx2, "avx2", __m256i, 32,
    zero: _mm256_setzero_si256(),
    set8: |v: i8| _mm256_set1_epi8(v), set16: |v: i16| _mm256_set1_epi16(v),
    adds_u8: _mm256_adds_epu8, subs_u8: _mm256_subs_epu8, max_u8: _mm256_max_epu8,
    adds_i16: _mm256_adds_epi16, subs_u16: _mm256_subs_epu16, max_i16: _mm256_max_epi16,
    and: _mm256_and_si256, shl8: a2_shl8, shl16: a2_shl16,
    eqzero_all_u8: |x: __m256i| _mm256_movemask_epi8(_mm256_cmpeq_epi8(x, _mm256_setzero_si256())) == -1,
    any_gt_i16: |a: __m256i, b: __m256i| _mm256_movemask_epi8(_mm256_cmpgt_epi16(a, b)) != 0,
    hmax_u8: a2_hmax_u8, hmax_i16: a2_hmax_i16);

// ----- AVX-512BW helpers -----
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
unsafe fn a5_shl8(x: __m512i) -> __m512i {
    let y = _mm512_alignr_epi64(x, _mm512_setzero_si512(), 6);
    _mm512_alignr_epi8(x, y, 15)
}
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
unsafe fn a5_shl16(x: __m512i) -> __m512i {
    let y = _mm512_alignr_epi64(x, _mm512_setzero_si512(), 6);
    _mm512_alignr_epi8(x, y, 14)
}
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
unsafe fn a5_hmax_u8(x: __m512i) -> u8 {
    let a = _mm256_max_epu8(_mm512_castsi512_si256(x), _mm512_extracti64x4_epi64(x, 1));
    let mut m = _mm_max_epu8(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1));
    m = _mm_max_epu8(m, _mm_srli_si128(m, 8));
    m = _mm_max_epu8(m, _mm_srli_si128(m, 4));
    m = _mm_max_epu8(m, _mm_srli_si128(m, 2));
    m = _mm_max_epu8(m, _mm_srli_si128(m, 1));
    (_mm_extract_epi16(m, 0) & 0xff) as u8
}
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
unsafe fn a5_hmax_i16(x: __m512i) -> u16 {
    let a = _mm256_max_epi16(_mm512_castsi512_si256(x), _mm512_extracti64x4_epi64(x, 1));
    let mut m = _mm_max_epi16(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1));
    m = _mm_max_epi16(m, _mm_srli_si128(m, 8));
    m = _mm_max_epi16(m, _mm_srli_si128(m, 4));
    m = _mm_max_epi16(m, _mm_srli_si128(m, 2));
    _mm_extract_epi16(m, 0) as u16
}

wide_impl!(avx512, "avx512f,avx512bw", __m512i, 64,
    zero: _mm512_setzero_si512(),
    set8: |v: i8| _mm512_set1_epi8(v), set16: |v: i16| _mm512_set1_epi16(v),
    adds_u8: _mm512_adds_epu8, subs_u8: _mm512_subs_epu8, max_u8: _mm512_max_epu8,
    adds_i16: _mm512_adds_epi16, subs_u16: _mm512_subs_epu16, max_i16: _mm512_max_epi16,
    and: _mm512_and_si512, shl8: a5_shl8, shl16: a5_shl16,
    eqzero_all_u8: |x: __m512i| _mm512_cmpeq_epi8_mask(x, _mm512_setzero_si512()) == u64::MAX,
    any_gt_i16: |a: __m512i, b: __m512i| _mm512_cmpgt_epi16_mask(a, b) != 0,
    hmax_u8: a5_hmax_u8, hmax_i16: a5_hmax_i16);
