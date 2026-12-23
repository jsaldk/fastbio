use std::ffi::CStr;
use std::os::raw::{c_char, c_int};

extern "C" {
    fn sk_simd_name() -> *const c_char;
    fn sk_count_gc_gap_default(seq: *const u8, len: usize, gc_out: *mut u64, gap_out: *mut u64);
    fn sk_count_g_c(seq: *const u8, len: usize, g_out: *mut u64, c_out: *mut u64);
    fn sk_qual_hist_256(qual: *const u8, len: usize, hist: *mut u64);
    fn sk_reverse_inplace(buf: *mut u8, len: usize);
    fn sk_complement_inplace(buf: *mut u8, len: usize, is_rna: c_int);
    fn sk_revcomp_inplace(buf: *mut u8, len: usize, is_rna: c_int);
    fn sk_to_upper_inplace(buf: *mut u8, len: usize);
    fn sk_to_lower_inplace(buf: *mut u8, len: usize);
    fn sk_dna_to_rna_inplace(buf: *mut u8, len: usize);
    fn sk_rna_to_dna_inplace(buf: *mut u8, len: usize);
}

#[allow(dead_code)]
pub fn simd_name() -> &'static str {
    unsafe { CStr::from_ptr(sk_simd_name()).to_str().unwrap_or("scalar") }
}

#[inline]
pub fn count_gc_gap_default(seq: &[u8]) -> (u64, u64) {
    let mut gc = 0u64;
    let mut gap = 0u64;
    unsafe {
        sk_count_gc_gap_default(seq.as_ptr(), seq.len(), &mut gc, &mut gap);
    }
    (gc, gap)
}

#[inline]
pub fn count_g_c(seq: &[u8]) -> (u64, u64) {
    let mut g = 0u64;
    let mut c = 0u64;
    unsafe {
        sk_count_g_c(seq.as_ptr(), seq.len(), &mut g, &mut c);
    }
    (g, c)
}

#[inline]
pub fn qual_hist_256(qual: &[u8], hist: &mut [u64; 256]) {
    unsafe {
        sk_qual_hist_256(qual.as_ptr(), qual.len(), hist.as_mut_ptr());
    }
}

#[inline]
pub fn reverse_inplace(buf: &mut [u8]) {
    unsafe {
        sk_reverse_inplace(buf.as_mut_ptr(), buf.len());
    }
}

#[inline]
pub fn complement_inplace(buf: &mut [u8], is_rna: bool) {
    unsafe {
        sk_complement_inplace(buf.as_mut_ptr(), buf.len(), if is_rna { 1 } else { 0 });
    }
}

#[inline]
pub fn revcomp_inplace(buf: &mut [u8], is_rna: bool) {
    unsafe {
        sk_revcomp_inplace(buf.as_mut_ptr(), buf.len(), if is_rna { 1 } else { 0 });
    }
}

#[inline]
pub fn to_upper_inplace(buf: &mut [u8]) {
    unsafe {
        sk_to_upper_inplace(buf.as_mut_ptr(), buf.len());
    }
}

#[inline]
pub fn to_lower_inplace(buf: &mut [u8]) {
    unsafe {
        sk_to_lower_inplace(buf.as_mut_ptr(), buf.len());
    }
}

#[inline]
pub fn dna_to_rna_inplace(buf: &mut [u8]) {
    unsafe {
        sk_dna_to_rna_inplace(buf.as_mut_ptr(), buf.len());
    }
}

#[inline]
pub fn rna_to_dna_inplace(buf: &mut [u8]) {
    unsafe {
        sk_rna_to_dna_inplace(buf.as_mut_ptr(), buf.len());
    }
}
