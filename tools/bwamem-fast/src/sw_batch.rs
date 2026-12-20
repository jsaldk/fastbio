//! Inter-task SIMD Smith-Waterman: one i16 lane per independent
//! (query, target) job, reproducing ksw_align2 (ksw_u8 / ksw_i16) results.
//!
//! The striped kernels compute exact local Gotoh H values; we compute the same
//! H values in natural column order. Upstream observables are replicated:
//! the padded logical query length (16 / 8 lanes) for per-row maxima, the u8
//! 255 cap, XSUBO sub-optimal tracking, XSTOP early exit and the first-argmax
//! `qe` rule.

use crate::ksw::{self, KswR, KSW_XBYTE, KSW_XSTART, KSW_XSTOP, KSW_XSUBO};
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

pub struct Job<'a> {
    pub q: &'a [u8],
    pub t: &'a [u8],
    pub xtra: i32,
}

fn jb_pad(j: &PassJob) -> usize {
    let u = if j.byte { 16 } else { 8 };
    j.q.len().div_ceil(u) * u
}

struct PassJob<'a> {
    q: &'a [u8],
    t: &'a [u8],
    xtra: i32,
    byte: bool,
}

/// Scoring matrix of the bwa form (a on the diagonal, -b off, -1 for N)?
fn uniform(mat: &[i8; 25]) -> Option<(i16, i16)> {
    let a = mat[0] as i16;
    let b = -(mat[1] as i16);
    for i in 0..5 {
        for j in 0..5 {
            let want = if i == 4 || j == 4 {
                -1
            } else if i == j {
                a
            } else {
                -b
            };
            if mat[i * 5 + j] as i16 != want {
                return None;
            }
        }
    }
    Some((a, b))
}

#[derive(Default)]
pub struct Scratch {
    b: Vec<Vec<u64>>,
    v: Vec<u8>,
}

#[derive(Clone, Copy)]
struct Params {
    a: i16,
    b: i16,
    shift: i32,
    qmax: i32,
    o_del: i32,
    e_del: i32,
    o_ins: i32,
    e_ins: i32,
}

#[inline]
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

/// Per-lane bookkeeping state.
#[derive(Clone, Copy, Default)]
struct Lane {
    gmax: i32,
    te: i32,
    qe: i32,
    minsc: i32,
    stop: i32,
    tl: usize,
    active: bool,
}

macro_rules! batch_impl {
    ($modname:ident, $feat:literal, $L:expr, $V:ty, $M:ty, $ops:ident) => {
        pub mod $modname {
            use super::*;
            use super::$ops as o;
            pub const L: usize = $L;

            #[target_feature(enable = $feat)]
            pub(super) unsafe fn group(jobs: &[&PassJob], p: Params, sc: &mut Scratch, out: &mut [KswR]) {
                let n = jobs.len();
                debug_assert!(n <= L && n > 0);
                let up = |byte: bool| if byte { 16 } else { 8 };
                let mut ncol = 1usize;
                let mut nrow = 0usize;
                for jb in jobs {
                    ncol = ncol.max(jb.q.len().div_ceil(up(jb.byte)) * up(jb.byte));
                    nrow = nrow.max(jb.t.len());
                }
                // layout (vectors): qc ms xs h e | masks: valid nonpad
                let vbytes = std::mem::size_of::<$V>();
                let mbytes = std::mem::size_of::<$M>();
                let need = ncol * (5 * vbytes + 2 * mbytes) + 64;
                sc.v.clear();
                sc.v.resize(need, 0);
                let base = sc.v.as_mut_ptr();
                let base = base.add(base.align_offset(64));
                let qc = base as *mut $V;
                let ms = qc.add(ncol);
                let xs = ms.add(ncol);
                let hh = xs.add(ncol);
                let ee = hh.add(ncol);
                let valid = ee.add(ncol) as *mut $M;
                let nonpad = valid.add(ncol);
                {
                    let qc16 = std::slice::from_raw_parts_mut(qc as *mut i16, ncol * L);
                    let ms16 = std::slice::from_raw_parts_mut(ms as *mut i16, ncol * L);
                    let xs16 = std::slice::from_raw_parts_mut(xs as *mut i16, ncol * L);
                    let mut vl = [0i16; L];
                    let mut ql = [0i16; L];
                    for (l, jb) in jobs.iter().enumerate() {
                        vl[l] = (jb.q.len().div_ceil(up(jb.byte)) * up(jb.byte)) as i16;
                        ql[l] = jb.q.len() as i16;
                    }
                    for j in 0..ncol {
                        for l in 0..L {
                            let (c, m, x) = if l < n && j < jobs[l].q.len() {
                                let c = jobs[l].q[j];
                                if c < 4 {
                                    (c as i16, p.a, -p.b)
                                } else {
                                    (8, -1, -1)
                                }
                            } else {
                                (8, 0, 0)
                            };
                            qc16[j * L + l] = c;
                            ms16[j * L + l] = m;
                            xs16[j * L + l] = x;
                        }
                        *valid.add(j) = o::lt_mask(j as i16, &vl);
                        *nonpad.add(j) = o::lt_mask(j as i16, &ql);
                        *hh.add(j) = o::zero();
                        *ee.add(j) = o::zero();
                    }
                }
                let mut lanes = [Lane::default(); L];
                if sc.b.len() < L {
                    sc.b.resize(L, Vec::new());
                }
                for l in 0..L {
                    sc.b[l].clear();
                }
                let mut nact = 0;
                for (l, jb) in jobs.iter().enumerate() {
                    let x = jb.xtra;
                    let minsc = if x & KSW_XSUBO != 0 { x & 0xffff } else { 0x10000 };
                    let endsc = if x & KSW_XSTOP != 0 { x & 0xffff } else { 0x10000 };
                    let cap = if jb.byte { 255 - p.shift } else { i32::MAX };
                    lanes[l] = Lane { gmax: 0, te: -1, qe: 0, minsc, stop: endsc.min(cap), tl: jb.t.len(), active: jb.t.len() > 0 };
                    nact += lanes[l].active as usize;
                }
                let oe_del = o::set1((p.o_del + p.e_del) as i16);
                let e_del = o::set1(p.e_del as i16);
                let oe_ins = o::set1((p.o_ins + p.e_ins) as i16);
                let e_ins = o::set1(p.e_ins as i16);
                let m1 = o::set1(-1);
                let mut tb = [9i16; L];
                let mut rm = [0i16; L];
                let mut i = 0usize;
                while i < nrow && nact > 0 {
                    let mut any_tn = false;
                    let mut tnl = [0i16; L];
                    for l in 0..n {
                        let ln = &lanes[l];
                        tb[l] = if ln.active && i < ln.tl {
                            let c = jobs[l].t[i];
                            if c < 4 {
                                c as i16
                            } else {
                                any_tn = true;
                                tnl[l] = 1;
                                9
                            }
                        } else {
                            9
                        };
                    }
                    let tv = o::loadu(tb.as_ptr());
                    let tn = o::nz_mask(&tnl);
                    let mut hdiag = o::zero();
                    let mut f = o::zero();
                    let mut rowmax = o::zero();
                    if any_tn {
                        for j in 0..ncol {
                            let mut s = o::blend(o::cmpeq(*qc.add(j), tv), *xs.add(j), *ms.add(j));
                            s = o::blend(o::mand(tn, *nonpad.add(j)), s, m1);
                            o::cell!(j, s, hdiag, f, rowmax, hh, ee, valid, oe_del, e_del, oe_ins, e_ins);
                        }
                    } else {
                        for j in 0..ncol {
                            let s = o::blend(o::cmpeq(*qc.add(j), tv), *xs.add(j), *ms.add(j));
                            o::cell!(j, s, hdiag, f, rowmax, hh, ee, valid, oe_del, e_del, oe_ins, e_ins);
                        }
                    }
                    o::storeu(rm.as_mut_ptr(), rowmax);
                    for l in 0..n {
                        let ln = &mut lanes[l];
                        if !ln.active {
                            continue;
                        }
                        if i >= ln.tl {
                            ln.active = false;
                            nact -= 1;
                            continue;
                        }
                        let imax = rm[l] as i32;
                        if imax >= ln.minsc {
                            let b = &mut sc.b[l];
                            let ii = i as i32;
                            if b.is_empty() || (b[b.len() - 1] as u32 as i32) + 1 != ii {
                                b.push((imax as u64) << 32 | ii as u32 as u64);
                            } else if ((b[b.len() - 1] >> 32) as i32) < imax {
                                let k = b.len() - 1;
                                b[k] = (imax as u64) << 32 | ii as u32 as u64;
                            }
                        }
                        if imax > ln.gmax {
                            ln.gmax = imax;
                            ln.te = i as i32;
                            let nl = jb_pad(jobs[l]);
                            let hh16 = std::slice::from_raw_parts(hh as *const i16, ncol * L);
                            ln.qe = crate::sw_wide::upstream_qe(nl, |j| hh16[j * L + l] as i32);
                            if imax >= ln.stop {
                                ln.active = false;
                                nact -= 1;
                            }
                        }
                    }
                    i += 1;
                }
                for l in 0..n {
                    let ln = &lanes[l];
                    let jb = jobs[l];
                    let mut r = KswR { score: 0, te: -1, qe: -1, score2: -1, te2: -1, tb: -1, qb: -1 };
                    r.te = ln.te;
                    if jb.byte && ln.gmax + p.shift >= 255 {
                        r.score = 255;
                    } else {
                        r.score = ln.gmax;
                        r.qe = ln.qe;
                        finish(&mut r, &sc.b[l], ln.te, p.qmax);
                    }
                    out[l] = r;
                }
            }
        }
    };
}


macro_rules! batch_u8_impl {
    ($modname:ident, $feat:literal, $L:expr, $V:ty, $M:ty, $ops:ident) => {
        pub mod $modname {
            use super::*;
            use super::$ops as o;
            pub const L: usize = $L;

            /// u8 (KSW_XBYTE) jobs only: saturating u8 arithmetic exactly as ksw_u8.
            #[target_feature(enable = $feat)]
            pub(super) unsafe fn group(jobs: &[&PassJob], p: Params, sc: &mut Scratch, out: &mut [KswR]) {
                let n = jobs.len();
                debug_assert!(n <= L && n > 0);
                let mut ncol = 1usize;
                let mut nrow = 0usize;
                for jb in jobs {
                    debug_assert!(jb.byte);
                    ncol = ncol.max(jb.q.len().div_ceil(16) * 16);
                    nrow = nrow.max(jb.t.len());
                }
                let vb = std::mem::size_of::<$V>();
                let mb = std::mem::size_of::<$M>();
                sc.v.clear();
                sc.v.resize(ncol * (6 * vb + 2 * mb) + 64, 0);
                let base = sc.v.as_mut_ptr();
                let base = base.add(base.align_offset(64));
                let qc = base as *mut $V;
                let ms = qc.add(ncol);
                let xs = ms.add(ncol);
                let hh = xs.add(ncol);
                let ee = hh.add(ncol);
                let hm = ee.add(ncol);
                let valid = hm.add(ncol) as *mut $M;
                let nonpad = valid.add(ncol);
                let sh = p.shift as u8;
                {
                    let qc8 = std::slice::from_raw_parts_mut(qc as *mut u8, ncol * L);
                    let ms8 = std::slice::from_raw_parts_mut(ms as *mut u8, ncol * L);
                    let xs8 = std::slice::from_raw_parts_mut(xs as *mut u8, ncol * L);
                    let mut vl = [0u16; L];
                    let mut ql = [0u16; L];
                    for (l, jb) in jobs.iter().enumerate() {
                        vl[l] = (jb.q.len().div_ceil(16) * 16) as u16;
                        ql[l] = jb.q.len() as u16;
                    }
                    for j in 0..ncol {
                        for l in 0..L {
                            let (c, m, x): (u8, i16, i16) = if l < n && j < jobs[l].q.len() {
                                let c = jobs[l].q[j];
                                if c < 4 {
                                    (c, p.a, -p.b)
                                } else {
                                    (8, -1, -1)
                                }
                            } else {
                                (8, 0, 0)
                            };
                            qc8[j * L + l] = c;
                            ms8[j * L + l] = (m as u8).wrapping_add(sh);
                            xs8[j * L + l] = (x as u8).wrapping_add(sh);
                        }
                        *valid.add(j) = o::lt_mask8(j as u16, &vl);
                        *nonpad.add(j) = o::lt_mask8(j as u16, &ql);
                        *hh.add(j) = o::zero();
                        *ee.add(j) = o::zero();
                        *hm.add(j) = o::zero();
                    }
                }
                let mut lanes = [Lane::default(); L];
                if sc.b.len() < L {
                    sc.b.resize(L, Vec::new());
                }
                for l in 0..L {
                    sc.b[l].clear();
                }
                // per-lane threshold: rows with rowmax > thr need scalar bookkeeping
                let mut thr = [255u8; L];
                let mut nact = 0;
                for (l, jb) in jobs.iter().enumerate() {
                    let x = jb.xtra;
                    let minsc = if x & KSW_XSUBO != 0 { x & 0xffff } else { 0x10000 };
                    let endsc = if x & KSW_XSTOP != 0 { x & 0xffff } else { 0x10000 };
                    lanes[l] = Lane { gmax: 0, te: -1, qe: 0, minsc, stop: endsc.min(255 - p.shift), tl: jb.t.len(), active: jb.t.len() > 0 };
                    thr[l] = 0; // min(minsc - 1, gmax = 0)
                    nact += lanes[l].active as usize;
                }
                let oe_del = o::set1_8((p.o_del + p.e_del) as u8);
                let e_del = o::set1_8(p.e_del as u8);
                let oe_ins = o::set1_8((p.o_ins + p.e_ins) as u8);
                let e_ins = o::set1_8(p.e_ins as u8);
                let shv = o::set1_8(sh);
                let m1 = o::set1_8((-1i8 as u8).wrapping_add(sh));
                let mut tb = [9u8; L];
                let mut rm = [0u8; L];
                let mut i = 0usize;
                let mut next_tl = 0usize;
                while i < nrow && nact > 0 {
                    if i >= next_tl {
                        next_tl = usize::MAX;
                        for ln in lanes[..n].iter_mut() {
                            if ln.active && i >= ln.tl {
                                ln.active = false;
                                nact -= 1;
                            }
                            if ln.active {
                                next_tl = next_tl.min(ln.tl);
                            }
                        }
                        if nact == 0 {
                            break;
                        }
                    }
                    let mut any_tn = false;
                    let mut tnl = [0u16; L];
                    for l in 0..n {
                        let ln = &lanes[l];
                        tb[l] = if ln.active && i < ln.tl {
                            let c = jobs[l].t[i];
                            if c < 4 {
                                c
                            } else {
                                any_tn = true;
                                tnl[l] = 1;
                                9
                            }
                        } else {
                            9
                        };
                    }
                    let tv = o::loadu8(tb.as_ptr());
                    let tn = o::lt_mask8(0, &tnl);
                    let mut hdiag = o::zero();
                    let mut f = o::zero();
                    let mut rowmax = o::zero();
                    macro_rules! body {
                        ($j:ident, $s:expr) => {{
                            let mut h = o::adds8(hdiag, $s);
                            h = o::subs8(h, shv);
                            hdiag = *hh.add($j);
                            let e = *ee.add($j);
                            h = o::max8(h, e);
                            h = o::max8(h, f);
                            rowmax = o::maxmask8(rowmax, *valid.add($j), h);
                            *hh.add($j) = h;
                            *ee.add($j) = o::max8(o::subs8(e, e_del), o::subs8(h, oe_del));
                            f = o::max8(o::subs8(f, e_ins), o::subs8(h, oe_ins));
                        }};
                    }
                    if any_tn {
                        for j in 0..ncol {
                            let s = o::blend8(o::cmpeq8(*qc.add(j), tv), *xs.add(j), *ms.add(j));
                            let s = o::blend8(o::mand8(tn, *nonpad.add(j)), s, m1);
                            body!(j, s);
                        }
                    } else {
                        for j in 0..ncol {
                            let s = o::blend8(o::cmpeq8(*qc.add(j), tv), *xs.add(j), *ms.add(j));
                            body!(j, s);
                        }
                    }
                    let thv = o::loadu8(thr.as_ptr());
                    let interesting = o::cmpgt_u8_bits(rowmax, thv);
                    if interesting != 0 {
                        o::storeu8(rm.as_mut_ptr(), rowmax);
                        let mut imp = [0u16; L];
                        let mut any_imp = false;
                        for l in 0..n {
                            let ln = &mut lanes[l];
                            if !ln.active {
                                continue;
                            }
                            if i >= ln.tl {
                                ln.active = false;
                                nact -= 1;
                                continue;
                            }
                            if (interesting >> l) & 1 == 0 {
                                continue;
                            }
                            let imax = rm[l] as i32;
                            if imax >= ln.minsc {
                                let b = &mut sc.b[l];
                                let ii = i as i32;
                                if b.is_empty() || (b[b.len() - 1] as u32 as i32) + 1 != ii {
                                    b.push((imax as u64) << 32 | ii as u32 as u64);
                                } else if ((b[b.len() - 1] >> 32) as i32) < imax {
                                    let k = b.len() - 1;
                                    b[k] = (imax as u64) << 32 | ii as u32 as u64;
                                }
                            }
                            if imax > ln.gmax {
                                ln.gmax = imax;
                                ln.te = i as i32;
                                imp[l] = 1;
                                any_imp = true;
                                if imax >= ln.stop {
                                    ln.active = false;
                                    nact -= 1;
                                }
                            }
                            thr[l] = ((ln.minsc - 1).clamp(0, 255) as u8).min(ln.gmax as u8);
                        }
                        if any_imp {
                            let im = o::lt_mask8(0, &imp);
                            for j in 0..ncol {
                                *hm.add(j) = o::blend8(im, *hm.add(j), *hh.add(j));
                            }
                        }
                    }
                    i += 1;
                }
                let hm8 = std::slice::from_raw_parts(hm as *const u8, ncol * L);
                for l in 0..n {
                    let ln = &lanes[l];
                    let jb = jobs[l];
                    let mut r = KswR { score: 0, te: ln.te, qe: -1, score2: -1, te2: -1, tb: -1, qb: -1 };
                    if ln.gmax + p.shift >= 255 {
                        r.score = 255;
                    } else {
                        r.score = ln.gmax;
                        let nl = jb.q.len().div_ceil(16) * 16;
                        r.qe = crate::sw_wide::upstream_qe(nl, |j| hm8[j * L + l] as i32);
                        finish(&mut r, &sc.b[l], ln.te, p.qmax);
                    }
                    out[l] = r;
                }
            }
        }
    };
}

/// AVX-512BW ops on 32 x i16 with k-masks.
mod o512 {
    use super::*;
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw")]
    pub unsafe fn zero() -> __m512i {
        _mm512_setzero_si512()
    }
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw")]
    pub unsafe fn set1(v: i16) -> __m512i {
        _mm512_set1_epi16(v)
    }
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw")]
    pub unsafe fn loadu(p: *const i16) -> __m512i {
        _mm512_loadu_si512(p as *const _)
    }
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw")]
    pub unsafe fn storeu(p: *mut i16, v: __m512i) {
        _mm512_storeu_si512(p as *mut _, v)
    }
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw")]
    pub unsafe fn cmpeq(a: __m512i, b: __m512i) -> u32 {
        _mm512_cmpeq_epi16_mask(a, b)
    }
    /// m ? y : x
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw")]
    pub unsafe fn blend(m: u32, x: __m512i, y: __m512i) -> __m512i {
        _mm512_mask_blend_epi16(m, x, y)
    }
    #[inline]
    pub fn mand(a: u32, b: u32) -> u32 {
        a & b
    }
    pub fn lt_mask(j: i16, lim: &[i16; 32]) -> u32 {
        let mut m = 0u32;
        for (l, &x) in lim.iter().enumerate() {
            if j < x {
                m |= 1 << l;
            }
        }
        m
    }
    pub fn nz_mask(v: &[i16; 32]) -> u32 {
        lt_mask(0, v)
    }
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw")]
    pub unsafe fn set1_8(v: u8) -> __m512i {
        _mm512_set1_epi8(v as i8)
    }
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw")]
    pub unsafe fn loadu8(p: *const u8) -> __m512i {
        _mm512_loadu_si512(p as *const _)
    }
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw")]
    pub unsafe fn storeu8(p: *mut u8, v: __m512i) {
        _mm512_storeu_si512(p as *mut _, v)
    }
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw")]
    pub unsafe fn cmpeq8(a: __m512i, b: __m512i) -> u64 {
        _mm512_cmpeq_epi8_mask(a, b)
    }
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw")]
    pub unsafe fn adds8(a: __m512i, b: __m512i) -> __m512i {
        _mm512_adds_epu8(a, b)
    }
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw")]
    pub unsafe fn subs8(a: __m512i, b: __m512i) -> __m512i {
        _mm512_subs_epu8(a, b)
    }
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw")]
    pub unsafe fn max8(a: __m512i, b: __m512i) -> __m512i {
        _mm512_max_epu8(a, b)
    }
    /// max(acc, h) on lanes in m
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw")]
    pub unsafe fn maxmask8(acc: __m512i, m: u64, h: __m512i) -> __m512i {
        _mm512_mask_max_epu8(acc, m, acc, h)
    }
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw")]
    pub unsafe fn cmpgt_u8_bits(a: __m512i, b: __m512i) -> u64 {
        _mm512_cmpgt_epu8_mask(a, b)
    }
    /// m ? y : x (bytes)
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw")]
    pub unsafe fn blend8(m: u64, x: __m512i, y: __m512i) -> __m512i {
        _mm512_mask_blend_epi8(m, x, y)
    }
    #[inline]
    pub fn mand8(a: u64, b: u64) -> u64 {
        a & b
    }
    pub fn lt_mask8(j: u16, lim: &[u16; 64]) -> u64 {
        let mut m = 0u64;
        for (l, &x) in lim.iter().enumerate() {
            if j < x {
                m |= 1 << l;
            }
        }
        m
    }
    macro_rules! cell512 {
        ($j:expr, $s:expr, $hdiag:ident, $f:ident, $rowmax:ident, $hh:ident, $ee:ident, $valid:ident, $oed:ident, $ed:ident, $oei:ident, $ei:ident) => {{
            let mut h = _mm512_adds_epi16($hdiag, $s);
            $hdiag = *$hh.add($j);
            let e = *$ee.add($j);
            h = _mm512_max_epi16(h, e);
            h = _mm512_max_epi16(h, $f);
            $rowmax = _mm512_mask_max_epi16($rowmax, *$valid.add($j), $rowmax, h);
            *$hh.add($j) = h;
            *$ee.add($j) = _mm512_max_epi16(_mm512_subs_epu16(e, $ed), _mm512_subs_epu16(h, $oed));
            $f = _mm512_max_epi16(_mm512_subs_epu16($f, $ei), _mm512_subs_epu16(h, $oei));
        }};
    }
    pub(crate) use cell512 as cell;
}

/// AVX2 ops on 16 x i16 with vector masks.
mod o256 {
    use super::*;
    #[inline]
    #[target_feature(enable = "avx2")]
    pub unsafe fn zero() -> __m256i {
        _mm256_setzero_si256()
    }
    #[inline]
    #[target_feature(enable = "avx2")]
    pub unsafe fn set1(v: i16) -> __m256i {
        _mm256_set1_epi16(v)
    }
    #[inline]
    #[target_feature(enable = "avx2")]
    pub unsafe fn loadu(p: *const i16) -> __m256i {
        _mm256_loadu_si256(p as *const _)
    }
    #[inline]
    #[target_feature(enable = "avx2")]
    pub unsafe fn storeu(p: *mut i16, v: __m256i) {
        _mm256_storeu_si256(p as *mut _, v)
    }
    #[inline]
    #[target_feature(enable = "avx2")]
    pub unsafe fn cmpeq(a: __m256i, b: __m256i) -> __m256i {
        _mm256_cmpeq_epi16(a, b)
    }
    /// m ? y : x
    #[inline]
    #[target_feature(enable = "avx2")]
    pub unsafe fn blend(m: __m256i, x: __m256i, y: __m256i) -> __m256i {
        _mm256_blendv_epi8(x, y, m)
    }
    #[inline]
    #[target_feature(enable = "avx2")]
    pub unsafe fn mand(a: __m256i, b: __m256i) -> __m256i {
        _mm256_and_si256(a, b)
    }
    #[target_feature(enable = "avx2")]
    pub unsafe fn lt_mask(j: i16, lim: &[i16; 16]) -> __m256i {
        let mut m = [0i16; 16];
        for (l, &x) in lim.iter().enumerate() {
            m[l] = if j < x { -1 } else { 0 };
        }
        _mm256_loadu_si256(m.as_ptr() as *const _)
    }
    #[target_feature(enable = "avx2")]
    pub unsafe fn nz_mask(v: &[i16; 16]) -> __m256i {
        lt_mask(0, v)
    }
    #[inline]
    #[target_feature(enable = "avx2")]
    pub unsafe fn set1_8(v: u8) -> __m256i {
        _mm256_set1_epi8(v as i8)
    }
    #[inline]
    #[target_feature(enable = "avx2")]
    pub unsafe fn loadu8(p: *const u8) -> __m256i {
        _mm256_loadu_si256(p as *const _)
    }
    #[inline]
    #[target_feature(enable = "avx2")]
    pub unsafe fn storeu8(p: *mut u8, v: __m256i) {
        _mm256_storeu_si256(p as *mut _, v)
    }
    #[inline]
    #[target_feature(enable = "avx2")]
    pub unsafe fn cmpeq8(a: __m256i, b: __m256i) -> __m256i {
        _mm256_cmpeq_epi8(a, b)
    }
    #[inline]
    #[target_feature(enable = "avx2")]
    pub unsafe fn adds8(a: __m256i, b: __m256i) -> __m256i {
        _mm256_adds_epu8(a, b)
    }
    #[inline]
    #[target_feature(enable = "avx2")]
    pub unsafe fn subs8(a: __m256i, b: __m256i) -> __m256i {
        _mm256_subs_epu8(a, b)
    }
    #[inline]
    #[target_feature(enable = "avx2")]
    pub unsafe fn max8(a: __m256i, b: __m256i) -> __m256i {
        _mm256_max_epu8(a, b)
    }
    /// max(acc, h) on lanes in m (h is >= 0, so and-then-max)
    #[inline]
    #[target_feature(enable = "avx2")]
    pub unsafe fn maxmask8(acc: __m256i, m: __m256i, h: __m256i) -> __m256i {
        _mm256_max_epu8(acc, _mm256_and_si256(m, h))
    }
    #[inline]
    #[target_feature(enable = "avx2")]
    pub unsafe fn cmpgt_u8_bits(a: __m256i, b: __m256i) -> u64 {
        // unsigned a > b  <=>  max(a,b) == a && a != b
        let ge = _mm256_cmpeq_epi8(_mm256_max_epu8(a, b), a);
        let eq = _mm256_cmpeq_epi8(a, b);
        (_mm256_movemask_epi8(_mm256_andnot_si256(eq, ge)) as u32) as u64
    }
    #[inline]
    #[target_feature(enable = "avx2")]
    pub unsafe fn blend8(m: __m256i, x: __m256i, y: __m256i) -> __m256i {
        _mm256_blendv_epi8(x, y, m)
    }
    #[inline]
    #[target_feature(enable = "avx2")]
    pub unsafe fn mand8(a: __m256i, b: __m256i) -> __m256i {
        _mm256_and_si256(a, b)
    }
    #[target_feature(enable = "avx2")]
    pub unsafe fn lt_mask8(j: u16, lim: &[u16; 32]) -> __m256i {
        let mut m = [0u8; 32];
        for (l, &x) in lim.iter().enumerate() {
            m[l] = if j < x { 0xff } else { 0 };
        }
        _mm256_loadu_si256(m.as_ptr() as *const _)
    }
    macro_rules! cell256 {
        ($j:expr, $s:expr, $hdiag:ident, $f:ident, $rowmax:ident, $hh:ident, $ee:ident, $valid:ident, $oed:ident, $ed:ident, $oei:ident, $ei:ident) => {{
            let mut h = _mm256_adds_epi16($hdiag, $s);
            $hdiag = *$hh.add($j);
            let e = *$ee.add($j);
            h = _mm256_max_epi16(h, e);
            h = _mm256_max_epi16(h, $f);
            $rowmax = _mm256_max_epi16($rowmax, _mm256_and_si256(h, *$valid.add($j)));
            *$hh.add($j) = h;
            *$ee.add($j) = _mm256_max_epi16(_mm256_subs_epu16(e, $ed), _mm256_subs_epu16(h, $oed));
            $f = _mm256_max_epi16(_mm256_subs_epu16($f, $ei), _mm256_subs_epu16(h, $oei));
        }};
    }
    pub(crate) use cell256 as cell;
}

batch_impl!(k512, "avx512f,avx512bw", 32, __m512i, u32, o512);
batch_impl!(k256, "avx2", 16, __m256i, __m256i, o256);
batch_u8_impl!(k512u8, "avx512f,avx512bw", 64, __m512i, u64, o512);
batch_u8_impl!(k256u8, "avx2", 32, __m256i, __m256i, o256);

fn run_pass(jobs: &[PassJob], p: Params, simd: ksw::Simd, sc: &mut Scratch, out: &mut [KswR]) {
    // group similar shapes: u8 jobs first, then by query length and target length
    let mut ord: Vec<u32> = (0..jobs.len() as u32).collect();
    ord.sort_unstable_by_key(|&k| {
        let j = &jobs[k as usize];
        (!j.byte, std::cmp::Reverse(j.q.len()), std::cmp::Reverse(j.t.len()))
    });
    let nb = ord.iter().take_while(|&&k| jobs[k as usize].byte).count();
    let (l8, l16) = match simd {
        ksw::Simd::Avx512 => (k512u8::L, k512::L),
        _ => (k256u8::L, k256::L),
    };
    let mut tmp = [KswR::default(); 64];
    let mut grp: Vec<&PassJob> = Vec::with_capacity(64);
    let (o8, o16) = ord.split_at(nb);
    for (part, lanes) in [(o8, l8), (o16, l16)] {
        for chunk in part.chunks(lanes) {
            grp.clear();
            grp.extend(chunk.iter().map(|&k| &jobs[k as usize]));
            unsafe {
                match (simd, lanes == l8 && grp[0].byte) {
                    (ksw::Simd::Avx512, true) => k512u8::group(&grp, p, sc, &mut tmp),
                    (ksw::Simd::Avx512, false) => k512::group(&grp, p, sc, &mut tmp),
                    (_, true) => k256u8::group(&grp, p, sc, &mut tmp),
                    (_, false) => k256::group(&grp, p, sc, &mut tmp),
                }
            }
            for (x, &k) in chunk.iter().enumerate() {
                out[k as usize] = tmp[x];
            }
        }
    }
}

/// ksw_align2 for many independent jobs; `out[k]` equals
/// `ksw::align2(jobs[k].q, jobs[k].t, mat, ..., jobs[k].xtra)`.
#[allow(clippy::too_many_arguments)]
pub fn align2_batch(jobs: &[Job], mat: &[i8; 25], o_del: i32, e_del: i32, o_ins: i32, e_ins: i32, sc: &mut Scratch, out: &mut Vec<KswR>) {
    out.clear();
    out.resize(jobs.len(), KswR::default());
    let simd = ksw::simd_level();
    let ab = uniform(mat);
    if jobs.is_empty() {
        return;
    }
    let (a, b) = match (simd, ab) {
        (ksw::Simd::Scalar, _) | (_, None) => {
            for (k, j) in jobs.iter().enumerate() {
                out[k] = ksw::align2(j.q, j.t, mat, o_del, e_del, o_ins, e_ins, j.xtra);
            }
            return;
        }
        (_, Some(ab)) => ab,
    };
    let mut mn = 127i32;
    let mut mx = 0i32;
    for &m in mat.iter() {
        mn = mn.min(m as i32);
        mx = mx.max(m as i32);
    }
    let shift = (256 - (mn as u8 as i32)) & 0xff;
    let p = Params { a, b, shift, qmax: mx, o_del, e_del, o_ins, e_ins };
    let p1: Vec<PassJob> = jobs.iter().map(|j| PassJob { q: j.q, t: j.t, xtra: j.xtra, byte: j.xtra & KSW_XBYTE != 0 }).collect();
    run_pass(&p1, p, simd, sc, out);
    // second pass on reversed prefixes for KSW_XSTART
    let mut idx: Vec<usize> = Vec::new();
    let mut rq: Vec<Vec<u8>> = Vec::new();
    let mut rt: Vec<Vec<u8>> = Vec::new();
    for (k, j) in jobs.iter().enumerate() {
        let r = &out[k];
        if (j.xtra & KSW_XSTART) == 0 || ((j.xtra & KSW_XSUBO) != 0 && r.score < (j.xtra & 0xffff)) || r.qe + 1 <= 0 {
            continue;
        }
        let qe = ((r.qe + 1) as usize).min(j.q.len());
        let te = ((r.te + 1).max(0) as usize).min(j.t.len());
        idx.push(k);
        rq.push(j.q[..qe].iter().rev().copied().collect());
        let mut t = j.t.to_vec();
        t[..te].reverse();
        rt.push(t);
    }
    if idx.is_empty() {
        return;
    }
    let p2: Vec<PassJob> = idx
        .iter()
        .enumerate()
        .map(|(x, &k)| PassJob { q: &rq[x], t: &rt[x], xtra: KSW_XSTOP | out[k].score, byte: jobs[k].xtra & KSW_XBYTE != 0 })
        .collect();
    let mut o2 = vec![KswR::default(); p2.len()];
    run_pass(&p2, p, simd, sc, &mut o2);
    for (x, &k) in idx.iter().enumerate() {
        let r = &mut out[k];
        if r.score == o2[x].score {
            r.tb = r.te - o2[x].te;
            r.qb = r.qe - o2[x].qe;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::hash_64;

    fn mat(a: i8, b: i8) -> [i8; 25] {
        let mut m = [0i8; 25];
        for i in 0..5 {
            for j in 0..5 {
                m[i * 5 + j] = if i == 4 || j == 4 { -1 } else if i == j { a } else { -b };
            }
        }
        m
    }

    #[test]
    fn batch_matches_align2() {
        let mut seed = 99u64;
        let mut rnd = || {
            seed = hash_64(seed.wrapping_add(0x9e3779b97f4a7c15));
            seed
        };
        let key = |r: KswR| (r.score, r.te, r.qe, r.score2, r.te2, r.tb, r.qb);
        for round in 0..40 {
            let (a, bb) = if round % 4 == 0 { (2, 3) } else { (1, 4) };
            let m = mat(a, bb);
            let (od, ed, oi, ei) = if round % 3 == 0 { (6, 1, 6, 1) } else { (5, 2, 7, 1) };
            let mut qs = Vec::new();
            let mut ts = Vec::new();
            let mut xs = Vec::new();
            for it in 0..300 {
                let qlen = 1 + (rnd() % if it % 5 == 0 { 400 } else { 160 }) as usize;
                let q: Vec<u8> = if rnd() % 3 == 0 {
                // tandem repeat: many tied maxima
                let ml = 1 + (rnd() % 6) as usize;
                let motif: Vec<u8> = (0..ml).map(|_| (rnd() % 4) as u8).collect();
                (0..qlen).map(|k| if rnd() % 40 == 0 { (rnd() % 4) as u8 } else { motif[k % ml] }).collect()
            } else {
                (0..qlen).map(|_| if rnd() % 50 == 0 { 4 } else { (rnd() % 4) as u8 }).collect()
            };
                let mut t: Vec<u8> = (0..(rnd() % 600) as usize).map(|_| if rnd() % 100 == 0 { 4 } else { (rnd() % 4) as u8 }).collect();
                for _ in 0..(rnd() % 3) {
                    let mut i = 0;
                    while i < qlen {
                        let r = rnd() % 100;
                        if r < 92 {
                            t.push(q[i]);
                            i += 1;
                        } else if r < 96 {
                            t.push((rnd() % 4) as u8);
                            i += 1;
                        } else if r < 98 {
                            i += 1;
                        } else {
                            t.push((rnd() % 5) as u8);
                        }
                    }
                    for _ in 0..(rnd() % 300) {
                        t.push((rnd() % 4) as u8);
                    }
                }
                let minsc = (rnd() % 80) as i32;
                let mut xtra = [KSW_XSTART, 0][(rnd() % 4 == 0) as usize] | [0, KSW_XSUBO][(rnd() % 2) as usize] | minsc;
                if rnd() % 5 == 0 {
                    xtra = (xtra & !0xffff) | KSW_XSTOP | (rnd() % 200) as i32;
                }
                if it % 2 == 0 {
                    xtra |= KSW_XBYTE;
                }
                qs.push(q);
                ts.push(t);
                xs.push(xtra);
            }
            let jobs: Vec<Job> = (0..qs.len()).map(|k| Job { q: &qs[k], t: &ts[k], xtra: xs[k] }).collect();
            let mut sc = Scratch::default();
            let mut out = Vec::new();
            align2_batch(&jobs, &m, od, ed, oi, ei, &mut sc, &mut out);
            let mut simds = vec![];
            if is_x86_feature_detected!("avx512bw") {
                simds.push(ksw::Simd::Avx512);
            }
            if is_x86_feature_detected!("avx2") {
                simds.push(ksw::Simd::Avx2);
            }
            for k in 0..jobs.len() {
                let r0 = ksw::align2_sse2(jobs[k].q, jobs[k].t, &m, od, ed, oi, ei, jobs[k].xtra);
                assert_eq!(key(r0), key(out[k]), "round {} job {} ql {} tl {} xtra {:x}", round, k, qs[k].len(), ts[k].len(), xs[k]);
            }
            // explicit per-ISA check
            let ab = uniform(&m).unwrap();
            let mut mn = 127i32;
            let mut mx = 0i32;
            for &v in m.iter() {
                mn = mn.min(v as i32);
                mx = mx.max(v as i32);
            }
            let p = Params { a: ab.0, b: ab.1, shift: (256 - (mn as u8 as i32)) & 0xff, qmax: mx, o_del: od, e_del: ed, o_ins: oi, e_ins: ei };
            let p1: Vec<PassJob> = jobs.iter().map(|j| PassJob { q: j.q, t: j.t, xtra: j.xtra & !KSW_XSTART, byte: j.xtra & KSW_XBYTE != 0 }).collect();
            for &s in &simds {
                let mut o1 = vec![KswR::default(); p1.len()];
                run_pass(&p1, p, s, &mut sc, &mut o1);
                for k in 0..jobs.len() {
                    let r0 = ksw::align2_sse2(jobs[k].q, jobs[k].t, &m, od, ed, oi, ei, jobs[k].xtra & !KSW_XSTART);
                    assert_eq!(key(r0), key(o1[k]), "{:?} round {} job {}", s, round, k);
                }
            }
        }
    }
}

#[cfg(test)]
mod bench {
    use super::*;
    use crate::util::hash_64;
    #[test]
    #[ignore]
    fn bench_batch_vs_striped() {
        let mut seed = 5u64;
        let mut rnd = || {
            seed = hash_64(seed.wrapping_add(0x9e3779b97f4a7c15));
            seed
        };
        let mut m = [0i8; 25];
        for i in 0..5 {
            for j in 0..5 {
                m[i * 5 + j] = if i == 4 || j == 4 { -1 } else if i == j { 1 } else { -4 };
            }
        }
        let n = 4096;
        let qs: Vec<Vec<u8>> = (0..n).map(|_| (0..150).map(|_| (rnd() % 4) as u8).collect()).collect();
        let ts: Vec<Vec<u8>> = (0..n)
            .map(|k| {
                let mut t: Vec<u8> = (0..300).map(|_| (rnd() % 4) as u8).collect();
                if k % 2 == 0 {
                    t.extend_from_slice(&qs[k]);
                }
                while t.len() < 620 {
                    t.push((rnd() % 4) as u8);
                }
                t
            })
            .collect();
        let xtra = KSW_XSUBO | KSW_XSTART | KSW_XBYTE | 19;
        let jobs: Vec<Job> = (0..n).map(|k| Job { q: &qs[k], t: &ts[k], xtra }).collect();
        let cells = (n * 150 * 620) as f64;
        for _ in 0..2 {
            let c0 = unsafe { std::arch::x86_64::_rdtsc() };
            let mut s = 0i64;
            for j in &jobs {
                s += ksw::align2(j.q, j.t, &m, 6, 1, 6, 1, j.xtra).score as i64;
            }
            let c1 = unsafe { std::arch::x86_64::_rdtsc() };
            let mut sc = Scratch::default();
            let mut out = Vec::new();
            align2_batch(&jobs, &m, 6, 1, 6, 1, &mut sc, &mut out);
            let c2 = unsafe { std::arch::x86_64::_rdtsc() };
            let s2: i64 = out.iter().map(|r| r.score as i64).sum();
            assert_eq!(s, s2);
            eprintln!("striped {:.3} cyc/cell  batch {:.3} cyc/cell", (c1 - c0) as f64 / cells, (c2 - c1) as f64 / cells);
        }
    }
}
