//! Exact ports of klib ksw.c: banded extension (`ksw_extend2`), banded global
//! alignment with CIGAR (`ksw_global2`) and the SSE2 striped local aligner
//! (`ksw_align2` / `ksw_u8` / `ksw_i16`, used for mate rescue and seed SW).

pub const KSW_XBYTE: i32 = 0x10000;
pub const KSW_XSTOP: i32 = 0x20000;
pub const KSW_XSUBO: i32 = 0x40000;
pub const KSW_XSTART: i32 = 0x80000;

#[derive(Clone, Copy, Debug, Default)]
pub struct KswR {
    pub score: i32,
    pub te: i32,
    pub qe: i32,
    pub score2: i32,
    pub te2: i32,
    pub tb: i32,
    pub qb: i32,
}

const G_DEFR: KswR = KswR { score: 0, te: -1, qe: -1, score2: -1, te2: -1, tb: -1, qb: -1 };

#[derive(Clone, Copy, Default)]
#[repr(C)]
pub struct Eh {
    pub h: i32,
    pub e: i32,
}

/// Reusable scratch for the scalar DP kernels.
#[derive(Default)]
pub struct KswBuf {
    pub qp: Vec<i8>,
    pub eh: Vec<Eh>,
    pub z: Vec<u8>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExtOut {
    pub score: i32,
    pub qle: i32,
    pub tle: i32,
    pub gtle: i32,
    pub gscore: i32,
    pub max_off: i32,
}

/// ksw_extend2 (m = 5)
#[allow(clippy::too_many_arguments)]
pub fn extend2(
    buf: &mut KswBuf,
    query: &[u8],
    target: &[u8],
    mat: &[i8; 25],
    o_del: i32,
    e_del: i32,
    o_ins: i32,
    e_ins: i32,
    mut w: i32,
    end_bonus: i32,
    zdrop: i32,
    h0: i32,
) -> ExtOut {
    let m = 5usize;
    let qlen = query.len();
    let tlen = target.len();
    let oe_del = o_del + e_del;
    let oe_ins = o_ins + e_ins;
    assert!(h0 > 0);
    buf.qp.clear();
    buf.qp.resize(qlen * m, 0);
    buf.eh.clear();
    buf.eh.resize(qlen + 1, Eh::default());
    let qp = &mut buf.qp;
    let eh = &mut buf.eh;
    let mut i = 0;
    for k in 0..m {
        let p = &mat[k * m..k * m + m];
        for j in 0..qlen {
            qp[i] = p[query[j] as usize];
            i += 1;
        }
    }
    eh[0].h = h0;
    if qlen >= 1 {
        eh[1].h = if h0 > oe_ins { h0 - oe_ins } else { 0 };
    }
    let mut j = 2;
    while j <= qlen && eh[j - 1].h > e_ins {
        eh[j].h = eh[j - 1].h - e_ins;
        j += 1;
    }
    let mut max = 0i32;
    for v in mat.iter() {
        max = max.max(*v as i32);
    }
    let mut max_ins = ((qlen as i32 * max + end_bonus - o_ins) as f64 / e_ins as f64 + 1.0) as i32;
    max_ins = max_ins.max(1);
    w = w.min(max_ins);
    let mut max_del = ((qlen as i32 * max + end_bonus - o_del) as f64 / e_del as f64 + 1.0) as i32;
    max_del = max_del.max(1);
    w = w.min(max_del);
    let mut max = h0;
    let (mut max_i, mut max_j) = (-1i32, -1i32);
    let mut max_ie = -1i32;
    let mut gscore = -1i32;
    let mut max_off = 0i32;
    let mut beg = 0i32;
    let mut end = qlen as i32;
    let qlen_i = qlen as i32;
    for i in 0..tlen as i32 {
        let mut f = 0i32;
        let mut h1: i32;
        let mut mm = 0i32;
        let mut mj = -1i32;
        let q = &qp[target[i as usize] as usize * qlen..];
        if beg < i - w {
            beg = i - w;
        }
        if end > i + w + 1 {
            end = i + w + 1;
        }
        if end > qlen_i {
            end = qlen_i;
        }
        if beg == 0 {
            h1 = h0 - (o_del + e_del * (i + 1));
            if h1 < 0 {
                h1 = 0;
            }
        } else {
            h1 = 0;
        }
        let mut j = beg;
        while j < end {
            let p = &mut eh[j as usize];
            let mut mval = p.h;
            let mut e = p.e;
            p.h = h1;
            mval = if mval != 0 { mval + q[j as usize] as i32 } else { 0 };
            let mut h = if mval > e { mval } else { e };
            h = if h > f { h } else { f };
            h1 = h;
            mj = if mm > h { mj } else { j };
            mm = if mm > h { mm } else { h };
            let mut t = mval - oe_del;
            t = if t > 0 { t } else { 0 };
            e -= e_del;
            e = if e > t { e } else { t };
            p.e = e;
            let mut t = mval - oe_ins;
            t = if t > 0 { t } else { 0 };
            f -= e_ins;
            f = if f > t { f } else { t };
            j += 1;
        }
        eh[end as usize].h = h1;
        eh[end as usize].e = 0;
        if j == qlen_i {
            max_ie = if gscore > h1 { max_ie } else { i };
            gscore = if gscore > h1 { gscore } else { h1 };
        }
        if mm == 0 {
            break;
        }
        if mm > max {
            max = mm;
            max_i = i;
            max_j = mj;
            max_off = max_off.max((mj - i).abs());
        } else if zdrop > 0 {
            if i - max_i > mj - max_j {
                if max - mm - ((i - max_i) - (mj - max_j)) * e_del > zdrop {
                    break;
                }
            } else if max - mm - ((mj - max_j) - (i - max_i)) * e_ins > zdrop {
                break;
            }
        }
        let mut j = beg;
        while j < end && eh[j as usize].h == 0 && eh[j as usize].e == 0 {
            j += 1;
        }
        beg = j;
        let mut j = end;
        while j >= beg && eh[j as usize].h == 0 && eh[j as usize].e == 0 {
            j -= 1;
        }
        end = if j + 2 < qlen_i { j + 2 } else { qlen_i };
    }
    ExtOut { score: max, qle: max_j + 1, tle: max_i + 1, gtle: max_ie + 1, gscore, max_off }
}

const MINUS_INF: i32 = -0x40000000;

#[inline]
fn push_cigar(cigar: &mut Vec<u32>, op: u32, len: u32) {
    if cigar.is_empty() || op != (cigar[cigar.len() - 1] & 0xf) {
        cigar.push(len << 4 | op);
    } else {
        let l = cigar.len();
        cigar[l - 1] += len << 4;
    }
}

/// ksw_global2 with CIGAR (m = 5). Returns score; fills `cigar`.
#[allow(clippy::too_many_arguments)]
pub fn global2(
    buf: &mut KswBuf,
    query: &[u8],
    target: &[u8],
    mat: &[i8; 25],
    o_del: i32,
    e_del: i32,
    o_ins: i32,
    e_ins: i32,
    w: i32,
    cigar: &mut Vec<u32>,
) -> i32 {
    let m = 5usize;
    let qlen = query.len() as i32;
    let tlen = target.len() as i32;
    let oe_del = o_del + e_del;
    let oe_ins = o_ins + e_ins;
    cigar.clear();
    let n_col = if qlen < 2 * w + 1 { qlen } else { 2 * w + 1 } as usize;
    buf.z.clear();
    buf.z.resize(n_col * tlen as usize, 0);
    buf.qp.clear();
    buf.qp.resize(qlen as usize * m, 0);
    buf.eh.clear();
    buf.eh.resize(qlen as usize + 1, Eh::default());
    let (qp, eh, z) = (&mut buf.qp, &mut buf.eh, &mut buf.z);
    let mut i = 0;
    for k in 0..m {
        let p = &mat[k * m..k * m + m];
        for j in 0..qlen as usize {
            qp[i] = p[query[j] as usize];
            i += 1;
        }
    }
    eh[0].h = 0;
    eh[0].e = MINUS_INF;
    let mut j = 1i32;
    while j <= qlen && j <= w {
        eh[j as usize].h = -(o_ins + e_ins * j);
        eh[j as usize].e = MINUS_INF;
        j += 1;
    }
    while j <= qlen {
        eh[j as usize].h = MINUS_INF;
        eh[j as usize].e = MINUS_INF;
        j += 1;
    }
    for i in 0..tlen {
        let mut f = MINUS_INF;
        let q = &qp[target[i as usize] as usize * qlen as usize..];
        let beg = if i > w { i - w } else { 0 };
        let end = if i + w + 1 < qlen { i + w + 1 } else { qlen };
        let mut h1 = if beg == 0 { -(o_del + e_del * (i + 1)) } else { MINUS_INF };
        let zi = &mut z[i as usize * n_col..];
        for j in beg..end {
            let p = &mut eh[j as usize];
            let mut mm = p.h;
            let mut e = p.e;
            p.h = h1;
            mm += q[j as usize] as i32;
            let mut d: u8 = if mm >= e { 0 } else { 1 };
            let mut h = if mm >= e { mm } else { e };
            d = if h >= f { d } else { 2 };
            h = if h >= f { h } else { f };
            h1 = h;
            let t = mm - oe_del;
            e -= e_del;
            d |= if e > t { 1 << 2 } else { 0 };
            e = if e > t { e } else { t };
            p.e = e;
            let t = mm - oe_ins;
            f -= e_ins;
            d |= if f > t { 2 << 4 } else { 0 };
            f = if f > t { f } else { t };
            zi[(j - beg) as usize] = d;
        }
        eh[end as usize].h = h1;
        eh[end as usize].e = MINUS_INF;
    }
    let score = eh[qlen as usize].h;
    // backtrack
    let mut which = 0u32;
    let mut i = tlen - 1;
    let mut k = (if i + w + 1 < qlen { i + w + 1 } else { qlen }) - 1;
    while i >= 0 && k >= 0 {
        which = (z[i as usize * n_col + (k - if i > w { i - w } else { 0 }) as usize] >> (which << 1) & 3) as u32;
        if which == 0 {
            push_cigar(cigar, 0, 1);
            i -= 1;
            k -= 1;
        } else if which == 1 {
            push_cigar(cigar, 2, 1);
            i -= 1;
        } else {
            push_cigar(cigar, 1, 1);
            k -= 1;
        }
    }
    if i >= 0 {
        push_cigar(cigar, 2, (i + 1) as u32);
    }
    if k >= 0 {
        push_cigar(cigar, 1, (k + 1) as u32);
    }
    cigar.reverse();
    score
}

// ---------------------------------------------------------------------------
// SSE2 striped Smith-Waterman (ksw_u8 / ksw_i16)
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

struct Kswq {
    qlen: usize,
    slen: usize,
    shift: u8,
    max: u8,
    size: usize,
    qp: Vec<__m128i>,
    h0: Vec<__m128i>,
    h1: Vec<__m128i>,
    e: Vec<__m128i>,
    hmax: Vec<__m128i>,
}

fn qinit(size: usize, query: &[u8], mat: &[i8; 25]) -> Kswq {
    let m = 5usize;
    let qlen = query.len();
    let size = if size > 1 { 2 } else { 1 };
    let p = 8 * (3 - size);
    let slen = qlen.div_ceil(p);
    let zero = unsafe { _mm_setzero_si128() };
    let mut q = Kswq {
        qlen,
        slen,
        shift: 0,
        max: 0,
        size,
        qp: vec![zero; slen * m],
        h0: vec![zero; slen],
        h1: vec![zero; slen],
        e: vec![zero; slen],
        hmax: vec![zero; slen],
    };
    let mut shift: u8 = 127;
    let mut mdiff: u8 = 0;
    for &ma in &mat[..m * m] {
        if ma < shift as i8 {
            shift = ma as u8;
        }
        if ma > mdiff as i8 {
            mdiff = ma as u8;
        }
    }
    q.max = mdiff;
    q.shift = (256u32 - shift as u32) as u8;
    let _ = mdiff.wrapping_add(q.shift);
    if size == 1 {
        let t = unsafe { std::slice::from_raw_parts_mut(q.qp.as_mut_ptr() as *mut i8, slen * m * 16) };
        let mut ti = 0;
        for a in 0..m {
            let nlen = slen * p;
            let ma = &mat[a * m..];
            for i in 0..slen {
                let mut k = i;
                while k < nlen {
                    let v = if k >= qlen { 0 } else { ma[query[k] as usize] };
                    t[ti] = v.wrapping_add(q.shift as i8);
                    ti += 1;
                    k += slen;
                }
            }
        }
    } else {
        let t = unsafe { std::slice::from_raw_parts_mut(q.qp.as_mut_ptr() as *mut i16, slen * m * 8) };
        let mut ti = 0;
        for a in 0..m {
            let nlen = slen * p;
            let ma = &mat[a * m..];
            for i in 0..slen {
                let mut k = i;
                while k < nlen {
                    t[ti] = if k >= qlen { 0 } else { ma[query[k] as usize] as i16 };
                    ti += 1;
                    k += slen;
                }
            }
        }
    }
    let _ = q.qlen;
    q
}

#[inline(always)]
fn push_b(b: &mut Vec<u64>, imax: i32, i: i32) {
    if b.is_empty() || (b[b.len() - 1] as u32 as i32) + 1 != i {
        b.push((imax as u64) << 32 | i as u32 as u64);
    } else if ((b[b.len() - 1] >> 32) as i32) < imax {
        let l = b.len();
        b[l - 1] = (imax as u64) << 32 | i as u32 as u64;
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn ksw_u8(q: &mut Kswq, target: &[u8], o_del: i32, e_del: i32, o_ins: i32, e_ins: i32, xtra: i32) -> KswR {
    let mut r = G_DEFR;
    let minsc = if xtra & KSW_XSUBO != 0 { xtra & 0xffff } else { 0x10000 };
    let endsc = if xtra & KSW_XSTOP != 0 { xtra & 0xffff } else { 0x10000 };
    let mut b: Vec<u64> = Vec::new();
    let zero = _mm_set1_epi32(0);
    let oe_del = _mm_set1_epi8((o_del + e_del) as i8);
    let e_delv = _mm_set1_epi8(e_del as i8);
    let oe_ins = _mm_set1_epi8((o_ins + e_ins) as i8);
    let e_insv = _mm_set1_epi8(e_ins as i8);
    let shift = _mm_set1_epi8(q.shift as i8);
    let slen = q.slen;
    for i in 0..slen {
        q.e[i] = zero;
        q.h0[i] = zero;
        q.hmax[i] = zero;
    }
    let mut gmax = 0i32;
    let mut te = -1i32;
    let mut h0p: *mut __m128i = q.h0.as_mut_ptr();
    let mut h1p: *mut __m128i = q.h1.as_mut_ptr();
    let ep = q.e.as_mut_ptr();
    for (i, &ti) in target.iter().enumerate() {
        let mut f = zero;
        let mut max = zero;
        let s = q.qp.as_ptr().add(ti as usize * slen);
        let mut h = *h0p.add(slen - 1);
        h = _mm_slli_si128(h, 1);
        for j in 0..slen {
            h = _mm_adds_epu8(h, *s.add(j));
            h = _mm_subs_epu8(h, shift);
            let mut e = *ep.add(j);
            h = _mm_max_epu8(h, e);
            h = _mm_max_epu8(h, f);
            max = _mm_max_epu8(max, h);
            *h1p.add(j) = h;
            e = _mm_subs_epu8(e, e_delv);
            let t = _mm_subs_epu8(h, oe_del);
            e = _mm_max_epu8(e, t);
            *ep.add(j) = e;
            f = _mm_subs_epu8(f, e_insv);
            let t = _mm_subs_epu8(h, oe_ins);
            f = _mm_max_epu8(f, t);
            h = *h0p.add(j);
        }
        'outer: for _k in 0..16 {
            f = _mm_slli_si128(f, 1);
            for j in 0..slen {
                let mut h = *h1p.add(j);
                h = _mm_max_epu8(h, f);
                *h1p.add(j) = h;
                h = _mm_subs_epu8(h, oe_ins);
                f = _mm_subs_epu8(f, e_insv);
                let cmp = _mm_movemask_epi8(_mm_cmpeq_epi8(_mm_subs_epu8(f, h), zero));
                if cmp == 0xffff {
                    break 'outer;
                }
            }
        }
        let mut xx = max;
        xx = _mm_max_epu8(xx, _mm_srli_si128(xx, 8));
        xx = _mm_max_epu8(xx, _mm_srli_si128(xx, 4));
        xx = _mm_max_epu8(xx, _mm_srli_si128(xx, 2));
        xx = _mm_max_epu8(xx, _mm_srli_si128(xx, 1));
        let imax = _mm_extract_epi16(xx, 0) & 0x00ff;
        if imax >= minsc {
            push_b(&mut b, imax, i as i32);
        }
        if imax > gmax {
            gmax = imax;
            te = i as i32;
            for j in 0..slen {
                q.hmax[j] = *h1p.add(j);
            }
            if gmax + q.shift as i32 >= 255 || gmax >= endsc {
                break;
            }
        }
        std::mem::swap(&mut h0p, &mut h1p);
    }
    r.score = if gmax + (q.shift as i32) < 255 { gmax } else { 255 };
    r.te = te;
    if r.score != 255 {
        let mut max = -1i32;
        let qlen = slen * 16;
        let t = std::slice::from_raw_parts(q.hmax.as_ptr() as *const u8, qlen);
        for (i, &tv) in t.iter().enumerate() {
            let v = tv as i32;
            if v > max {
                max = v;
                r.qe = (i / 16 + i % 16 * slen) as i32;
            } else if v == max {
                let tmp = (i / 16 + i % 16 * slen) as i32;
                if tmp < r.qe {
                    r.qe = tmp;
                }
            }
        }
        if !b.is_empty() {
            let i = (r.score + q.max as i32 - 1) / q.max as i32;
            let low = te - i;
            let high = te + i;
            for &bi in &b {
                let e = bi as u32 as i32;
                if (e < low || e > high) && ((bi >> 32) as i32) > r.score2 {
                    r.score2 = (bi >> 32) as i32;
                    r.te2 = e;
                }
            }
        }
    }
    r
}

#[allow(clippy::too_many_arguments)]
unsafe fn ksw_i16(q: &mut Kswq, target: &[u8], o_del: i32, e_del: i32, o_ins: i32, e_ins: i32, xtra: i32) -> KswR {
    let mut r = G_DEFR;
    let minsc = if xtra & KSW_XSUBO != 0 { xtra & 0xffff } else { 0x10000 };
    let endsc = if xtra & KSW_XSTOP != 0 { xtra & 0xffff } else { 0x10000 };
    let mut b: Vec<u64> = Vec::new();
    let zero = _mm_set1_epi32(0);
    let oe_del = _mm_set1_epi16((o_del + e_del) as i16);
    let e_delv = _mm_set1_epi16(e_del as i16);
    let oe_ins = _mm_set1_epi16((o_ins + e_ins) as i16);
    let e_insv = _mm_set1_epi16(e_ins as i16);
    let slen = q.slen;
    for i in 0..slen {
        q.e[i] = zero;
        q.h0[i] = zero;
        q.hmax[i] = zero;
    }
    let mut gmax = 0i32;
    let mut te = -1i32;
    let mut h0p: *mut __m128i = q.h0.as_mut_ptr();
    let mut h1p: *mut __m128i = q.h1.as_mut_ptr();
    let ep = q.e.as_mut_ptr();
    for (i, &ti) in target.iter().enumerate() {
        let mut f = zero;
        let mut max = zero;
        let s = q.qp.as_ptr().add(ti as usize * slen);
        let mut h = *h0p.add(slen - 1);
        h = _mm_slli_si128(h, 2);
        for j in 0..slen {
            h = _mm_adds_epi16(h, *s.add(j));
            let mut e = *ep.add(j);
            h = _mm_max_epi16(h, e);
            h = _mm_max_epi16(h, f);
            max = _mm_max_epi16(max, h);
            *h1p.add(j) = h;
            e = _mm_subs_epu16(e, e_delv);
            let t = _mm_subs_epu16(h, oe_del);
            e = _mm_max_epi16(e, t);
            *ep.add(j) = e;
            f = _mm_subs_epu16(f, e_insv);
            let t = _mm_subs_epu16(h, oe_ins);
            f = _mm_max_epi16(f, t);
            h = *h0p.add(j);
        }
        'outer: for _k in 0..16 {
            f = _mm_slli_si128(f, 2);
            for j in 0..slen {
                let mut h = *h1p.add(j);
                h = _mm_max_epi16(h, f);
                *h1p.add(j) = h;
                h = _mm_subs_epu16(h, oe_ins);
                f = _mm_subs_epu16(f, e_insv);
                if _mm_movemask_epi8(_mm_cmpgt_epi16(f, h)) == 0 {
                    break 'outer;
                }
            }
        }
        let mut xx = max;
        xx = _mm_max_epi16(xx, _mm_srli_si128(xx, 8));
        xx = _mm_max_epi16(xx, _mm_srli_si128(xx, 4));
        xx = _mm_max_epi16(xx, _mm_srli_si128(xx, 2));
        let imax = _mm_extract_epi16(xx, 0);
        // _mm_extract_epi16 zero-extends; C assigns to int the same way
        if imax >= minsc {
            push_b(&mut b, imax, i as i32);
        }
        if imax > gmax {
            gmax = imax;
            te = i as i32;
            for j in 0..slen {
                q.hmax[j] = *h1p.add(j);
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
        let mut max = -1i32;
        let qlen = slen * 8;
        let t = std::slice::from_raw_parts(q.hmax.as_ptr() as *const u16, qlen);
        r.qe = -1;
        for (i, &tv) in t.iter().enumerate() {
            let v = tv as i32;
            if v > max {
                max = v;
                r.qe = (i / 8 + i % 8 * slen) as i32;
            } else if v == max {
                let tmp = (i / 8 + i % 8 * slen) as i32;
                if tmp < r.qe {
                    r.qe = tmp;
                }
            }
        }
        if !b.is_empty() {
            let i = (r.score + q.max as i32 - 1) / q.max as i32;
            let low = te - i;
            let high = te + i;
            for &bi in &b {
                let e = bi as u32 as i32;
                if (e < low || e > high) && ((bi >> 32) as i32) > r.score2 {
                    r.score2 = (bi >> 32) as i32;
                    r.te2 = e;
                }
            }
        }
    }
    r
}

/// One striped pass (ksw_u8 / ksw_i16) on the widest available ISA.
#[allow(clippy::too_many_arguments)]
fn sw_pass(size: usize, query: &[u8], target: &[u8], mat: &[i8; 25], o_del: i32, e_del: i32, o_ins: i32, e_ins: i32, xtra: i32) -> KswR {
    use crate::sw_wide;
    // upstream logical (padded) query length: 16 lanes for u8, 8 for i16
    let p_up = if size == 1 { 16 } else { 8 };
    let nlen = query.len().div_ceil(p_up) * p_up;
    thread_local! {
        static B2: std::cell::RefCell<Vec<__m256i>> = const { std::cell::RefCell::new(Vec::new()) };
        static B5: std::cell::RefCell<Vec<__m512i>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    unsafe {
        // Striped SW with a short query (mate rescue: 150 bp) is row-overhead
        // bound; 64 u8 lanes measured slower than 32, so AVX2 is preferred.
        match simd_level() {
            Simd::Avx512 if std::env::var_os("BWAMEM_FAST_SW512").is_some() => B5.with(|b| {
                let b = &mut *b.borrow_mut();
                if size == 1 {
                    sw_wide::avx512::sw_u8(query, nlen, target, mat, o_del, e_del, o_ins, e_ins, xtra, b)
                } else {
                    sw_wide::avx512::sw_i16(query, nlen, target, mat, o_del, e_del, o_ins, e_ins, xtra, b)
                }
            }),
            Simd::Avx2 | Simd::Avx512 => B2.with(|b| {
                let b = &mut *b.borrow_mut();
                if size == 1 {
                    sw_wide::avx2::sw_u8(query, nlen, target, mat, o_del, e_del, o_ins, e_ins, xtra, b)
                } else {
                    sw_wide::avx2::sw_i16(query, nlen, target, mat, o_del, e_del, o_ins, e_ins, xtra, b)
                }
            }),
            Simd::Scalar => sw_pass_sse2(size, query, target, mat, o_del, e_del, o_ins, e_ins, xtra),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn sw_pass_sse2(size: usize, query: &[u8], target: &[u8], mat: &[i8; 25], o_del: i32, e_del: i32, o_ins: i32, e_ins: i32, xtra: i32) -> KswR {
    let mut q = qinit(size, query, mat);
    unsafe {
        if q.size == 2 {
            ksw_i16(&mut q, target, o_del, e_del, o_ins, e_ins, xtra)
        } else {
            ksw_u8(&mut q, target, o_del, e_del, o_ins, e_ins, xtra)
        }
    }
}

/// ksw_align2 (m = 5, qry == NULL). `query`/`target` are not modified.
#[allow(clippy::too_many_arguments)]
pub fn align2(query: &[u8], target: &[u8], mat: &[i8; 25], o_del: i32, e_del: i32, o_ins: i32, e_ins: i32, xtra: i32) -> KswR {
    align2_with(sw_pass, query, target, mat, o_del, e_del, o_ins, e_ins, xtra)
}

/// Reference ksw_align2 on the SSE2 kernels (upstream code path).
#[allow(clippy::too_many_arguments, dead_code)]
pub fn align2_sse2(query: &[u8], target: &[u8], mat: &[i8; 25], o_del: i32, e_del: i32, o_ins: i32, e_ins: i32, xtra: i32) -> KswR {
    align2_with(sw_pass_sse2, query, target, mat, o_del, e_del, o_ins, e_ins, xtra)
}

type PassFn = fn(usize, &[u8], &[u8], &[i8; 25], i32, i32, i32, i32, i32) -> KswR;

#[allow(clippy::too_many_arguments)]
fn align2_with(pass: PassFn, query: &[u8], target: &[u8], mat: &[i8; 25], o_del: i32, e_del: i32, o_ins: i32, e_ins: i32, xtra: i32) -> KswR {
    let size = if xtra & KSW_XBYTE != 0 { 1 } else { 2 };
    let mut r = pass(size, query, target, mat, o_del, e_del, o_ins, e_ins, xtra);
    if (xtra & KSW_XSTART) == 0 || ((xtra & KSW_XSUBO) != 0 && r.score < (xtra & 0xffff)) {
        return r;
    }
    if r.qe < 0 {
        return r;
    }
    // reverse query[0..=qe] and target[0..=te]
    let qe = (r.qe + 1) as usize;
    let te = (r.te + 1).max(0) as usize;
    let rq: Vec<u8> = query[..qe.min(query.len())].iter().rev().copied().collect();
    let mut rt: Vec<u8> = target.to_vec();
    rt[..te.min(target.len())].reverse();
    let rr = pass(size, &rq, &rt, mat, o_del, e_del, o_ins, e_ins, KSW_XSTOP | r.score);
    if r.score == rr.score {
        r.tb = r.te - rr.te;
        r.qb = r.qe - rr.qe;
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;
    fn mat() -> [i8; 25] {
        let mut m = [0i8; 25];
        let mut k = 0;
        for i in 0..4 {
            for j in 0..4 {
                m[k] = if i == j { 1 } else { -4 };
                k += 1;
            }
            m[k] = -1;
            k += 1;
        }
        for _ in 0..5 {
            m[k] = -1;
            k += 1;
        }
        m
    }
    #[test]
    fn extend_exact_match() {
        let q: Vec<u8> = (0..50).map(|i| (i * 7 % 4) as u8).collect();
        let mut b = KswBuf::default();
        let r = extend2(&mut b, &q, &q, &mat(), 6, 1, 6, 1, 100, 5, 100, 19);
        assert_eq!(r.score, 19 + 50);
        assert_eq!(r.qle, 50);
        assert_eq!(r.tle, 50);
    }
    #[test]
    fn global_cigar() {
        let q: Vec<u8> = (0..30).map(|i| (i * 7 % 4) as u8).collect();
        let mut t = q.clone();
        t.remove(10);
        let mut b = KswBuf::default();
        let mut c = vec![];
        let _s = global2(&mut b, &q, &t, &mat(), 6, 1, 6, 1, 10, &mut c);
        let ql: u32 = c.iter().filter(|&&x| x & 0xf != 2).map(|x| x >> 4).sum();
        assert_eq!(ql, 30);
    }
    #[test]
    fn align2_local() {
        let q: Vec<u8> = (0..40).map(|i| ((i * 13 + 5) % 4) as u8).collect();
        let mut t: Vec<u8> = vec![2; 30];
        t.extend_from_slice(&q);
        t.extend(vec![1; 30]);
        let r = align2(&q, &t, &mat(), 6, 1, 6, 1, KSW_XSTART);
        assert_eq!(r.score, 40);
        assert_eq!(r.tb, 30);
        assert_eq!(r.qb, 0);
        let r = align2(&q, &t, &mat(), 6, 1, 6, 1, KSW_XSTART | KSW_XBYTE | KSW_XSUBO | 19);
        assert_eq!(r.score, 40);
        assert_eq!(r.te, 69);
    }
}

// ---------------------------------------------------------------------------
// Row-vectorised ksw_extend2 (AVX2 / AVX-512). Exact: F only depends on M
// (not on H), so F along a row is a max-plus prefix scan that can be done in
// registers; everything else is element-wise. Results are identical to the
// scalar kernel above for every input (see tests).
// ---------------------------------------------------------------------------

#[derive(Default)]
pub struct ExtBuf {
    qp: Vec<i32>,
    hd: Vec<i32>,
    ee: Vec<i32>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Simd {
    Scalar,
    Avx2,
    Avx512,
}

pub fn detect_simd() -> Simd {
    if let Ok(v) = std::env::var("BWAMEM_FAST_SIMD") {
        match v.as_str() {
            "scalar" => return Simd::Scalar,
            "avx2" if is_x86_feature_detected!("avx2") => return Simd::Avx2,
            _ => {}
        }
    }
    if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") {
        Simd::Avx512
    } else if is_x86_feature_detected!("avx2") {
        Simd::Avx2
    } else {
        Simd::Scalar
    }
}

pub static SIMD_LEVEL: std::sync::OnceLock<Simd> = std::sync::OnceLock::new();

#[inline]
pub fn simd_level() -> Simd {
    *SIMD_LEVEL.get_or_init(detect_simd)
}

#[allow(clippy::too_many_arguments)]
pub fn extend2_fast(
    buf: &mut KswBuf,
    xb: &mut ExtBuf,
    query: &[u8],
    target: &[u8],
    mat: &[i8; 25],
    o_del: i32,
    e_del: i32,
    o_ins: i32,
    e_ins: i32,
    w: i32,
    end_bonus: i32,
    zdrop: i32,
    h0: i32,
) -> ExtOut {
    match simd_level() {
        Simd::Scalar => extend2(buf, query, target, mat, o_del, e_del, o_ins, e_ins, w, end_bonus, zdrop, h0),
        Simd::Avx2 => unsafe { extend2_avx2(xb, query, target, mat, o_del, e_del, o_ins, e_ins, w, end_bonus, zdrop, h0) },
        Simd::Avx512 => unsafe { extend2_avx512(xb, query, target, mat, o_del, e_del, o_ins, e_ins, w, end_bonus, zdrop, h0) },
    }
}

/// Shared prologue: builds the i32 profile, first row and band width.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn ext_prologue(xb: &mut ExtBuf, query: &[u8], mat: &[i8; 25], o_del: i32, e_del: i32, o_ins: i32, e_ins: i32, mut w: i32, end_bonus: i32, h0: i32) -> i32 {
    let qlen = query.len();
    let pad = 32;
    xb.qp.clear();
    xb.qp.resize(qlen * 5 + pad, 0);
    xb.hd.clear();
    xb.hd.resize(qlen + 1 + pad, 0);
    xb.ee.clear();
    xb.ee.resize(qlen + 1 + pad, 0);
    for k in 0..5 {
        let p = &mat[k * 5..k * 5 + 5];
        let row = &mut xb.qp[k * qlen..k * qlen + qlen];
        for j in 0..qlen {
            row[j] = p[query[j] as usize] as i32;
        }
    }
    let oe_ins = o_ins + e_ins;
    xb.hd[0] = h0;
    if qlen >= 1 {
        xb.hd[1] = if h0 > oe_ins { h0 - oe_ins } else { 0 };
    }
    let mut j = 2;
    while j <= qlen && xb.hd[j - 1] > e_ins {
        xb.hd[j] = xb.hd[j - 1] - e_ins;
        j += 1;
    }
    let mut max = 0i32;
    for v in mat.iter() {
        max = max.max(*v as i32);
    }
    let mut max_ins = ((qlen as i32 * max + end_bonus - o_ins) as f64 / e_ins as f64 + 1.0) as i32;
    max_ins = max_ins.max(1);
    w = w.min(max_ins);
    let mut max_del = ((qlen as i32 * max + end_bonus - o_del) as f64 / e_del as f64 + 1.0) as i32;
    max_del = max_del.max(1);
    w.min(max_del)
}

macro_rules! ext_body {
    ($name:ident, $feat:literal, $lanes:expr, $row:ident) => {
        #[target_feature(enable = $feat)]
        #[allow(clippy::too_many_arguments)]
        unsafe fn $name(
            xb: &mut ExtBuf,
            query: &[u8],
            target: &[u8],
            mat: &[i8; 25],
            o_del: i32,
            e_del: i32,
            o_ins: i32,
            e_ins: i32,
            w: i32,
            end_bonus: i32,
            zdrop: i32,
            h0: i32,
        ) -> ExtOut {
            assert!(h0 > 0);
            let w = ext_prologue(xb, query, mat, o_del, e_del, o_ins, e_ins, w, end_bonus, h0);
            let qlen = query.len() as i32;
            let tlen = target.len() as i32;
            let mut max = h0;
            let (mut max_i, mut max_j) = (-1i32, -1i32);
            let mut max_ie = -1i32;
            let mut gscore = -1i32;
            let mut max_off = 0i32;
            let mut beg = 0i32;
            let mut end = qlen;
            let hd = xb.hd.as_mut_ptr();
            let ee = xb.ee.as_mut_ptr();
            for i in 0..tlen {
                if beg < i - w {
                    beg = i - w;
                }
                if end > i + w + 1 {
                    end = i + w + 1;
                }
                if end > qlen {
                    end = qlen;
                }
                let h1_init = if beg == 0 {
                    let h = h0 - (o_del + e_del * (i + 1));
                    if h < 0 { 0 } else { h }
                } else {
                    0
                };
                let q = xb.qp.as_ptr().add(target[i as usize] as usize * qlen as usize);
                let (mm, h1) = $row(hd, ee, q, beg, end, h1_init, o_del + e_del, e_del, o_ins + e_ins, e_ins);
                let jx = if beg < end { end } else { beg };
                *hd.add(end as usize) = h1;
                *ee.add(end as usize) = 0;
                if jx == qlen {
                    max_ie = if gscore > h1 { max_ie } else { i };
                    gscore = if gscore > h1 { gscore } else { h1 };
                }
                if mm == 0 {
                    break;
                }
                // mj: last j in [beg,end) with h == mm (h[j] is now hd[j+1])
                let mut mj = end - 1;
                while *hd.add(mj as usize + 1) != mm {
                    mj -= 1;
                }
                if mm > max {
                    max = mm;
                    max_i = i;
                    max_j = mj;
                    max_off = max_off.max((mj - i).abs());
                } else if zdrop > 0 {
                    if i - max_i > mj - max_j {
                        if max - mm - ((i - max_i) - (mj - max_j)) * e_del > zdrop {
                            break;
                        }
                    } else if max - mm - ((mj - max_j) - (i - max_i)) * e_ins > zdrop {
                        break;
                    }
                }
                let mut j = beg;
                while j < end && *hd.add(j as usize) == 0 && *ee.add(j as usize) == 0 {
                    j += 1;
                }
                beg = j;
                let mut j = end;
                while j >= beg && *hd.add(j as usize) == 0 && *ee.add(j as usize) == 0 {
                    j -= 1;
                }
                end = if j + 2 < qlen { j + 2 } else { qlen };
            }
            ExtOut { score: max, qle: max_j + 1, tle: max_i + 1, gtle: max_ie + 1, gscore, max_off }
        }
    };
}

/// One DP row with AVX2. Returns (row max, last h) and updates hd/ee in place.
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn row_avx2(hd: *mut i32, ee: *mut i32, q: *const i32, beg: i32, end: i32, h1_init: i32, oe_del: i32, e_del: i32, oe_ins: i32, e_ins: i32) -> (i32, i32) {
    if beg >= end {
        *hd.add(beg as usize) = h1_init;
        return (0, h1_init);
    }
    let zero = _mm256_setzero_si256();
    let v_oe_del = _mm256_set1_epi32(oe_del);
    let v_e_del = _mm256_set1_epi32(e_del);
    let v_oe_ins = _mm256_set1_epi32(oe_ins);
    let v_e_ins = _mm256_set1_epi32(e_ins);
    let lane = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    let v_e8 = _mm256_set1_epi32(8 * e_ins);
    // jv*e_ins for the current vector
    let mut je = _mm256_mullo_epi32(_mm256_add_epi32(_mm256_set1_epi32(beg), lane), v_e_ins);
    let mut carry = _mm256_set1_epi32(beg * e_ins); // running prefix max (broadcast)
    let mut vmax = zero;
    let mut j = beg;
    let mut cur = _mm256_loadu_si256(hd.add(j as usize) as *const __m256i);
    let mut last_h = h1_init;
    let idx7 = _mm256_set1_epi32(7);
    while j < end {
        let rem = end - j;
        let next = _mm256_loadu_si256(hd.add(j as usize + 8) as *const __m256i);
        let valid = _mm256_cmpgt_epi32(_mm256_set1_epi32(rem), lane);
        let qv = _mm256_loadu_si256(q.add(j as usize) as *const __m256i);
        let ev = _mm256_loadu_si256(ee.add(j as usize) as *const __m256i);
        // M = Hd ? Hd + q : 0
        let nz = _mm256_cmpeq_epi32(cur, zero);
        let m = _mm256_andnot_si256(nz, _mm256_add_epi32(cur, qv));
        // T = max(M - oe_ins, 0); G = T + (j+1)*e_ins
        let t = _mm256_max_epi32(_mm256_sub_epi32(m, v_oe_ins), zero);
        let g = _mm256_add_epi32(_mm256_add_epi32(t, je), v_e_ins);
        // inclusive prefix max of g within the vector (0-fill is a valid -inf: g >= 0)
        let mut p = g;
        let s1 = _mm256_alignr_epi8(p, _mm256_permute2x128_si256(p, p, 0x08), 12);
        p = _mm256_max_epi32(p, s1);
        let s2 = _mm256_alignr_epi8(p, _mm256_permute2x128_si256(p, p, 0x08), 8);
        p = _mm256_max_epi32(p, s2);
        let s4 = _mm256_permute2x128_si256(p, p, 0x08);
        p = _mm256_max_epi32(p, s4);
        // exclusive: shift by one lane, lane0 <- carry
        let ex = _mm256_alignr_epi8(p, _mm256_permute2x128_si256(p, p, 0x08), 12);
        let ex = _mm256_max_epi32(ex, carry);
        let f = _mm256_sub_epi32(ex, je);
        let incl = _mm256_max_epi32(p, carry);
        carry = _mm256_permutevar8x32_epi32(incl, idx7);
        // h = max(M, E, F)
        let h = _mm256_max_epi32(_mm256_max_epi32(m, ev), f);
        let hm = _mm256_and_si256(h, valid);
        vmax = _mm256_max_epi32(vmax, hm);
        // E' = max(E - e_del, max(M - oe_del, 0))
        let t2 = _mm256_max_epi32(_mm256_sub_epi32(m, v_oe_del), zero);
        let e2 = _mm256_max_epi32(_mm256_sub_epi32(ev, v_e_del), t2);
        if rem >= 8 {
            _mm256_storeu_si256(ee.add(j as usize) as *mut __m256i, e2);
            _mm256_storeu_si256(hd.add(j as usize + 1) as *mut __m256i, h);
            last_h = _mm256_extract_epi32(h, 7);
        } else {
            _mm256_maskstore_epi32(ee.add(j as usize), valid, e2);
            _mm256_maskstore_epi32(hd.add(j as usize + 1), valid, h);
            last_h = *hd.add(end as usize);
        }
        cur = next;
        je = _mm256_add_epi32(je, v_e8);
        j += 8;
    }
    *hd.add(beg as usize) = h1_init;
    // horizontal max
    let mut x = _mm256_max_epi32(vmax, _mm256_permute2x128_si256(vmax, vmax, 1));
    x = _mm256_max_epi32(x, _mm256_shuffle_epi32(x, 0b01_00_11_10));
    x = _mm256_max_epi32(x, _mm256_shuffle_epi32(x, 0b10_11_00_01));
    let mm = _mm256_extract_epi32(x, 0);
    (mm, last_h)
}

/// One DP row with AVX-512 (16 lanes, masked tail).
#[target_feature(enable = "avx512f,avx512bw")]
#[allow(clippy::too_many_arguments)]
unsafe fn row_avx512(hd: *mut i32, ee: *mut i32, q: *const i32, beg: i32, end: i32, h1_init: i32, oe_del: i32, e_del: i32, oe_ins: i32, e_ins: i32) -> (i32, i32) {
    if beg >= end {
        *hd.add(beg as usize) = h1_init;
        return (0, h1_init);
    }
    let zero = _mm512_setzero_si512();
    let v_oe_del = _mm512_set1_epi32(oe_del);
    let v_e_del = _mm512_set1_epi32(e_del);
    let v_oe_ins = _mm512_set1_epi32(oe_ins);
    let v_e_ins = _mm512_set1_epi32(e_ins);
    let lane = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    let v_e16 = _mm512_set1_epi32(16 * e_ins);
    let mut je = _mm512_mullo_epi32(_mm512_add_epi32(_mm512_set1_epi32(beg), lane), v_e_ins);
    let mut carry = _mm512_set1_epi32(beg * e_ins);
    let mut vmax = zero;
    let mut j = beg;
    let mut cur = _mm512_loadu_si512(hd.add(j as usize) as *const _);
    let mut last_h = h1_init;
    let idx15 = _mm512_set1_epi32(15);
    let sh1 = _mm512_setr_epi32(0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14);
    let sh2 = _mm512_setr_epi32(0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13);
    let sh4 = _mm512_setr_epi32(0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11);
    let sh8 = _mm512_setr_epi32(0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7);
    while j < end {
        let rem = end - j;
        let valid: __mmask16 = if rem >= 16 { 0xffff } else { ((1u32 << rem) - 1) as u16 };
        let next = _mm512_loadu_si512(hd.add(j as usize + 16) as *const _);
        let qv = _mm512_loadu_si512(q.add(j as usize) as *const _);
        let ev = _mm512_loadu_si512(ee.add(j as usize) as *const _);
        let nzm = _mm512_cmpneq_epi32_mask(cur, zero);
        let m = _mm512_maskz_add_epi32(nzm, cur, qv);
        let t = _mm512_max_epi32(_mm512_sub_epi32(m, v_oe_ins), zero);
        let g = _mm512_add_epi32(_mm512_add_epi32(t, je), v_e_ins);
        // shifts with zero fill: permutexvar then zero lane(s) via maskz
        let mut p = g;
        p = _mm512_max_epi32(p, _mm512_maskz_permutexvar_epi32(0xfffe, sh1, p));
        p = _mm512_max_epi32(p, _mm512_maskz_permutexvar_epi32(0xfffc, sh2, p));
        p = _mm512_max_epi32(p, _mm512_maskz_permutexvar_epi32(0xfff0, sh4, p));
        p = _mm512_max_epi32(p, _mm512_maskz_permutexvar_epi32(0xff00, sh8, p));
        let ex = _mm512_maskz_permutexvar_epi32(0xfffe, sh1, p);
        let ex = _mm512_max_epi32(ex, carry);
        let f = _mm512_sub_epi32(ex, je);
        let incl = _mm512_max_epi32(p, carry);
        carry = _mm512_permutexvar_epi32(idx15, incl);
        let h = _mm512_max_epi32(_mm512_max_epi32(m, ev), f);
        vmax = _mm512_mask_max_epi32(vmax, valid, vmax, h);
        let t2 = _mm512_max_epi32(_mm512_sub_epi32(m, v_oe_del), zero);
        let e2 = _mm512_max_epi32(_mm512_sub_epi32(ev, v_e_del), t2);
        _mm512_mask_storeu_epi32(ee.add(j as usize), valid, e2);
        _mm512_mask_storeu_epi32(hd.add(j as usize + 1), valid, h);
        if rem <= 16 {
            last_h = *hd.add(end as usize);
        }
        cur = next;
        je = _mm512_add_epi32(je, v_e16);
        j += 16;
    }
    *hd.add(beg as usize) = h1_init;
    (_mm512_reduce_max_epi32(vmax), last_h)
}

ext_body!(extend2_avx2, "avx2", 8, row_avx2);
ext_body!(extend2_avx512, "avx512f,avx512bw", 16, row_avx512);

#[cfg(test)]
mod simd_tests {
    use super::*;
    use crate::util::hash_64;

    fn mat(a: i8, b: i8) -> [i8; 25] {
        let mut m = [0i8; 25];
        let mut k = 0;
        for i in 0..4 {
            for j in 0..4 {
                m[k] = if i == j { a } else { -b };
                k += 1;
            }
            m[k] = -1;
            k += 1;
        }
        for _ in 0..5 {
            m[k] = -1;
            k += 1;
        }
        m
    }

    #[test]
    fn extend_simd_matches_scalar() {
        let mut seed = 1u64;
        let mut rnd = || {
            seed = hash_64(seed.wrapping_add(0x9e3779b97f4a7c15));
            seed
        };
        let mut b = KswBuf::default();
        let mut xb = ExtBuf::default();
        let levels: Vec<Simd> = [Simd::Avx2, Simd::Avx512]
            .into_iter()
            .filter(|l| match l {
                Simd::Avx2 => is_x86_feature_detected!("avx2"),
                Simd::Avx512 => is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw"),
                _ => false,
            })
            .collect();
        for it in 0..20000 {
            let qlen = 1 + (rnd() % 200) as usize;
            let tlen = 1 + (rnd() % 260) as usize;
            let q: Vec<u8> = (0..qlen).map(|_| (rnd() % 5) as u8).collect();
            // target: mutated copy of query with indels, plus random tail
            let mut t: Vec<u8> = Vec::new();
            let mut i = 0;
            while t.len() < tlen {
                let r = rnd() % 100;
                if i < qlen && r < 85 {
                    t.push(q[i]);
                    i += 1;
                } else if r < 90 {
                    t.push((rnd() % 4) as u8);
                } else if r < 95 {
                    i += 1;
                } else {
                    t.push((rnd() % 5) as u8);
                }
            }
            let (a, bb) = if it % 7 == 0 { (2, 3) } else { (1, 4) };
            let m = mat(a, bb);
            let w = [5, 20, 100, 200][(rnd() % 4) as usize];
            let h0 = 1 + (rnd() % 120) as i32;
            let zdrop = [0, 100, 30][(rnd() % 3) as usize];
            let eb = (rnd() % 6) as i32;
            let (od, ed, oi, ei) = if it % 3 == 0 { (6, 1, 6, 1) } else { (5, 2, 7, 1) };
            let r0 = extend2(&mut b, &q, &t, &m, od, ed, oi, ei, w, eb, zdrop, h0);
            for &l in &levels {
                let r1 = unsafe {
                    match l {
                        Simd::Avx2 => extend2_avx2(&mut xb, &q, &t, &m, od, ed, oi, ei, w, eb, zdrop, h0),
                        _ => extend2_avx512(&mut xb, &q, &t, &m, od, ed, oi, ei, w, eb, zdrop, h0),
                    }
                };
                assert_eq!(r0, r1, "iter {} level {:?} qlen {} tlen {} w {} h0 {}", it, l, qlen, tlen, w, h0);
            }
        }
    }

    fn pass_with(l: Simd) -> PassFn {
        #[allow(clippy::too_many_arguments)]
        fn p2(size: usize, q: &[u8], t: &[u8], m: &[i8; 25], a: i32, b: i32, c: i32, d: i32, x: i32) -> KswR {
            let nlen = q.len().div_ceil(if size == 1 { 16 } else { 8 }) * if size == 1 { 16 } else { 8 };
            let mut v = Vec::new();
            unsafe {
                if size == 1 {
                    crate::sw_wide::avx2::sw_u8(q, nlen, t, m, a, b, c, d, x, &mut v)
                } else {
                    crate::sw_wide::avx2::sw_i16(q, nlen, t, m, a, b, c, d, x, &mut v)
                }
            }
        }
        #[allow(clippy::too_many_arguments)]
        fn p5(size: usize, q: &[u8], t: &[u8], m: &[i8; 25], a: i32, b: i32, c: i32, d: i32, x: i32) -> KswR {
            let nlen = q.len().div_ceil(if size == 1 { 16 } else { 8 }) * if size == 1 { 16 } else { 8 };
            let mut v = Vec::new();
            unsafe {
                if size == 1 {
                    crate::sw_wide::avx512::sw_u8(q, nlen, t, m, a, b, c, d, x, &mut v)
                } else {
                    crate::sw_wide::avx512::sw_i16(q, nlen, t, m, a, b, c, d, x, &mut v)
                }
            }
        }
        match l {
            Simd::Avx2 => p2,
            Simd::Avx512 => p5,
            Simd::Scalar => sw_pass_sse2,
        }
    }

    #[test]
    fn align2_wide_matches_sse2() {
        let mut seed = 7u64;
        let mut rnd = || {
            seed = hash_64(seed.wrapping_add(0x9e3779b97f4a7c15));
            seed
        };
        let levels: Vec<Simd> = [Simd::Avx2, Simd::Avx512]
            .into_iter()
            .filter(|l| match l {
                Simd::Avx2 => is_x86_feature_detected!("avx2"),
                Simd::Avx512 => is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw"),
                _ => false,
            })
            .collect();
        let key = |r: KswR| (r.score, r.te, r.qe, r.score2, r.te2, r.tb, r.qb);
        for it in 0..20000 {
            let qlen = 1 + (rnd() % if it % 5 == 0 { 400 } else { 160 }) as usize;
            let q: Vec<u8> = if rnd() % 3 == 0 {
                // tandem repeat: many tied maxima
                let ml = 1 + (rnd() % 6) as usize;
                let motif: Vec<u8> = (0..ml).map(|_| (rnd() % 4) as u8).collect();
                (0..qlen).map(|k| if rnd() % 40 == 0 { (rnd() % 4) as u8 } else { motif[k % ml] }).collect()
            } else {
                (0..qlen).map(|_| if rnd() % 50 == 0 { 4 } else { (rnd() % 4) as u8 }).collect()
            };
            let mut t: Vec<u8> = (0..(rnd() % 600) as usize).map(|_| (rnd() % 4) as u8).collect();
            let copies = 1 + rnd() % 2;
            for _ in 0..copies {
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
                        t.push((rnd() % 4) as u8);
                    }
                }
                for _ in 0..(rnd() % 300) {
                    t.push((rnd() % 5) as u8);
                }
            }
            let (a, bb) = if it % 7 == 0 { (2, 3) } else { (1, 4) };
            let m = mat(a, bb);
            let (od, ed, oi, ei) = if it % 3 == 0 { (6, 1, 6, 1) } else { (5, 2, 7, 1) };
            let minsc = (rnd() % 80) as i32;
            let mut xtra = KSW_XSTART | [0, KSW_XSUBO][(rnd() % 2) as usize] | minsc;
            if it % 2 == 0 {
                xtra |= KSW_XBYTE;
            }
            let r0 = align2_with(sw_pass_sse2, &q, &t, &m, od, ed, oi, ei, xtra);
            for &l in &levels {
                let r1 = align2_with(pass_with(l), &q, &t, &m, od, ed, oi, ei, xtra);
                assert_eq!(key(r0), key(r1), "iter {} level {:?} qlen {} tlen {} xtra {:x}", it, l, qlen, t.len(), xtra);
            }
        }
    }
}
