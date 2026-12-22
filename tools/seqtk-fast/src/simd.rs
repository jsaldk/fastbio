#![allow(dead_code)]

use std::ffi::CStr;
use std::os::raw::{c_char, c_int, c_long};

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct GcReg {
    pub start: i32,
    pub end: i32,
    pub hits: i32,
}

extern "C" {
    fn seqtk_simd_level() -> c_int;
    fn seqtk_simd_name() -> *const c_char;

    fn seqtk_revcomp_copy(src: *const u8, dst: *mut u8, len: usize);
    fn seqtk_revcomp_inplace(seq: *mut u8, len: usize);
    fn seqtk_reverse_copy(src: *const u8, dst: *mut u8, len: usize);
    fn seqtk_reverse_inplace(buf: *mut u8, len: usize);

    fn seqtk_comp_counts(
        seq: *const u8,
        len: usize,
        prev_b: u8,
        next_b: u8,
        upper_only: c_int,
        cnt: *mut i64,
    );
    fn seqtk_qual_mask(
        seq: *mut u8,
        qual: *const u8,
        len: usize,
        qual_thres: c_int,
        max_q: c_int,
        mask_chr: u8,
    );
    fn seqtk_to_upper(seq: *mut u8, len: usize);
    fn seqtk_to_upper_copy(src: *const u8, dst: *mut u8, len: usize);
    fn seqtk_has_ambig(seq: *const u8, len: usize) -> c_int;
    fn seqtk_shift_qual(qual: *mut u8, len: usize, delta: i8);
    fn seqtk_all_qual_ge(qual: *const u8, len: usize, thresh: i8) -> c_int;
    fn seqtk_fqchk_accum_u16(
        seq: *const u8,
        qual: *const u8,
        len: usize,
        b_pos: *mut u16,
        q_pos: *mut u16,
    );
    fn seqtk_find_next_n15(seq: *const u8, len: usize, start: usize) -> usize;
    fn seqtk_find_next_het(seq: *const u8, len: usize, start: usize) -> usize;
    fn seqtk_find_next_gc_hit(seq: *const u8, len: usize, start: usize, is_at: c_int) -> usize;
    fn seqtk_gc_scan(
        seq: *const u8,
        len: usize,
        is_at: c_int,
        q: f64,
        min_l: c_int,
        xdropoff: f64,
        out: *mut GcReg,
        max_out: usize,
    ) -> usize;

    fn seqtk_fmt_fqchk_hdr(
        buf: *mut c_char,
        cap: usize,
        min_len: c_int,
        max_len: c_int,
        avg_len: f64,
        n_diff_q: c_int,
    ) -> usize;
    fn seqtk_fmt_fqchk_row(
        buf: *mut c_char,
        cap: usize,
        pos: c_int,
        sum: i64,
        b: *const i64,
        avg_q: f64,
        err_q: f64,
        qthres: c_int,
        q: *const i64,
        allq: *const i64,
        sum_low: i64,
    ) -> usize;
    fn seqtk_fmt_hety_row(
        buf: *mut c_char,
        cap: usize,
        name: *const c_char,
        name_len: usize,
        beg: c_int,
        end: c_int,
        rate: f64,
        total: c_int,
        hets: c_int,
    ) -> usize;

    pub fn srand48(seedval: c_long);
    pub fn lrand48() -> c_long;
    pub fn drand48() -> f64;
}

pub fn simd_level() -> i32 {
    unsafe { seqtk_simd_level() }
}

pub fn simd_name() -> &'static str {
    unsafe {
        CStr::from_ptr(seqtk_simd_name())
            .to_str()
            .unwrap_or("scalar")
    }
}

#[inline]
pub fn revcomp_copy(src: &[u8], dst: &mut [u8]) {
    debug_assert_eq!(src.len(), dst.len());
    unsafe { seqtk_revcomp_copy(src.as_ptr(), dst.as_mut_ptr(), src.len()) }
}

#[inline]
pub fn revcomp_inplace(seq: &mut [u8]) {
    unsafe { seqtk_revcomp_inplace(seq.as_mut_ptr(), seq.len()) }
}

#[inline]
pub fn reverse_copy(src: &[u8], dst: &mut [u8]) {
    debug_assert_eq!(src.len(), dst.len());
    unsafe { seqtk_reverse_copy(src.as_ptr(), dst.as_mut_ptr(), src.len()) }
}

#[inline]
pub fn reverse_inplace(buf: &mut [u8]) {
    unsafe { seqtk_reverse_inplace(buf.as_mut_ptr(), buf.len()) }
}

#[inline]
pub fn comp_counts(
    seq: &[u8],
    prev_b: u8,
    next_b: u8,
    upper_only: bool,
    cnt: &mut [i64; 11],
) {
    unsafe {
        seqtk_comp_counts(
            seq.as_ptr(),
            seq.len(),
            prev_b,
            next_b,
            upper_only as c_int,
            cnt.as_mut_ptr(),
        )
    }
}

#[inline]
pub fn qual_mask(
    seq: &mut [u8],
    qual: &[u8],
    qual_thres: i32,
    max_q: i32,
    mask_chr: u8,
) {
    let len = seq.len().min(qual.len());
    unsafe {
        seqtk_qual_mask(
            seq.as_mut_ptr(),
            qual.as_ptr(),
            len,
            qual_thres as c_int,
            max_q as c_int,
            mask_chr,
        )
    }
}

#[inline]
pub fn to_upper(seq: &mut [u8]) {
    unsafe { seqtk_to_upper(seq.as_mut_ptr(), seq.len()) }
}

#[inline]
pub fn to_upper_copy(src: &[u8], dst: &mut [u8]) {
    debug_assert_eq!(src.len(), dst.len());
    unsafe { seqtk_to_upper_copy(src.as_ptr(), dst.as_mut_ptr(), src.len()) }
}

#[inline]
pub fn has_ambig(seq: &[u8]) -> bool {
    unsafe { seqtk_has_ambig(seq.as_ptr(), seq.len()) != 0 }
}

#[inline]
pub fn shift_qual(qual: &mut [u8], delta: i8) {
    unsafe { seqtk_shift_qual(qual.as_mut_ptr(), qual.len(), delta) }
}

#[inline]
pub fn all_qual_ge(qual: &[u8], thresh: i8) -> bool {
    unsafe { seqtk_all_qual_ge(qual.as_ptr(), qual.len(), thresh) != 0 }
}

#[inline]
pub fn fqchk_accum_u16(seq: &[u8], qual: &[u8], b_pos: &mut [u16], q_pos: &mut [u16]) {
    let len = qual.len().min(seq.len());
    debug_assert!(b_pos.len() >= len * 5);
    debug_assert!(q_pos.len() >= len * 94);
    unsafe {
        seqtk_fqchk_accum_u16(
            seq.as_ptr(),
            qual.as_ptr(),
            len,
            b_pos.as_mut_ptr(),
            q_pos.as_mut_ptr(),
        )
    }
}

#[inline]
pub fn find_next_n15(seq: &[u8], start: usize) -> usize {
    if start >= seq.len() {
        return seq.len();
    }
    unsafe { seqtk_find_next_n15(seq.as_ptr(), seq.len(), start) }
}

#[inline]
pub fn find_next_het(seq: &[u8], start: usize) -> usize {
    if start >= seq.len() {
        return seq.len();
    }
    unsafe { seqtk_find_next_het(seq.as_ptr(), seq.len(), start) }
}

#[inline]
pub fn find_next_gc_hit(seq: &[u8], start: usize, is_at: bool) -> usize {
    if start >= seq.len() {
        return seq.len();
    }
    unsafe { seqtk_find_next_gc_hit(seq.as_ptr(), seq.len(), start, is_at as c_int) }
}

pub fn gc_scan(seq: &[u8], is_at: bool, q: f64, min_l: i32, xdropoff: f64, out: &mut Vec<GcReg>) {
    out.clear();
    let cap = (seq.len() / (min_l.max(1) as usize) + 64).min(65536);
    out.resize(cap, GcReg::default());
    let n = unsafe {
        seqtk_gc_scan(
            seq.as_ptr(),
            seq.len(),
            is_at as c_int,
            q,
            min_l as c_int,
            xdropoff,
            out.as_mut_ptr(),
            out.len(),
        )
    };
    if n > out.len() {
        out.resize(n, GcReg::default());
        unsafe {
            seqtk_gc_scan(
                seq.as_ptr(),
                seq.len(),
                is_at as c_int,
                q,
                min_l as c_int,
                xdropoff,
                out.as_mut_ptr(),
                out.len(),
            );
        }
    }
    out.truncate(n);
}

pub fn fmt_fqchk_hdr(min_len: i32, max_len: i32, avg_len: f64, n_diff_q: i32) -> Vec<u8> {
    let mut buf = vec![0u8; 256];
    let n = unsafe {
        seqtk_fmt_fqchk_hdr(
            buf.as_mut_ptr() as *mut c_char,
            buf.len(),
            min_len,
            max_len,
            avg_len,
            n_diff_q,
        )
    };
    buf.truncate(n);
    buf
}

#[allow(clippy::too_many_arguments)]
pub fn fmt_fqchk_row(
    pos: i32,
    sum: i64,
    b: &[i64; 5],
    avg_q: f64,
    err_q: f64,
    qthres: i32,
    q: &[i64; 94],
    allq: &[i64; 94],
    sum_low: i64,
) -> Vec<u8> {
    let mut buf = vec![0u8; 2048];
    let n = unsafe {
        seqtk_fmt_fqchk_row(
            buf.as_mut_ptr() as *mut c_char,
            buf.len(),
            pos,
            sum,
            b.as_ptr(),
            avg_q,
            err_q,
            qthres,
            q.as_ptr(),
            allq.as_ptr(),
            sum_low,
        )
    };
    buf.truncate(n);
    buf
}

pub fn fmt_hety_row(
    name: &[u8],
    beg: i32,
    end: i32,
    rate: f64,
    total: i32,
    hets: i32,
    out: &mut Vec<u8>,
) {
    let cap = name.len() + 128;
    let old = out.len();
    out.resize(old + cap, 0);
    let n = unsafe {
        seqtk_fmt_hety_row(
            out.as_mut_ptr().add(old) as *mut c_char,
            cap,
            name.as_ptr() as *const c_char,
            name.len(),
            beg,
            end,
            rate,
            total,
            hets,
        )
    };
    out.truncate(old + n);
}
