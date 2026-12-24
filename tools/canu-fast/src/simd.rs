use std::ffi::CStr;
use std::os::raw::{c_char, c_int};

use crate::cli::SimdMode;

extern "C" {
    fn cf_simd_backend_name(requested: c_int) -> *const c_char;
    fn cf_simd_encode_acgt(requested: c_int, src: *const u8, dst: *mut u8, len: usize);
    fn cf_simd_sorted_u64_intersect(
        requested: c_int,
        a: *const u64,
        na: usize,
        b: *const u64,
        nb: usize,
    ) -> u32;
    fn cf_simd_count_matches_u8(requested: c_int, a: *const u8, b: *const u8, len: usize) -> usize;
    fn cf_simd_revcomp_2bit(requested: c_int, src: *const u8, dst: *mut u8, len: usize) -> u32;
}

pub fn backend_name(mode: SimdMode) -> &'static str {
    unsafe {
        let p = cf_simd_backend_name(mode as c_int);
        CStr::from_ptr(p).to_str().unwrap_or("scalar")
    }
}

pub fn encode_acgt(mode: SimdMode, src: &[u8], dst: &mut [u8]) {
    assert_eq!(src.len(), dst.len());
    if src.is_empty() {
        return;
    }
    unsafe {
        cf_simd_encode_acgt(mode as c_int, src.as_ptr(), dst.as_mut_ptr(), src.len());
    }
}

pub fn sorted_u64_intersect(mode: SimdMode, a: &[u64], b: &[u64]) -> u32 {
    if a.is_empty() || b.is_empty() {
        return 0;
    }
    unsafe {
        cf_simd_sorted_u64_intersect(
            mode as c_int,
            a.as_ptr(),
            a.len(),
            b.as_ptr(),
            b.len(),
        )
    }
}

pub fn count_matches_u8(mode: SimdMode, a: &[u8], b: &[u8]) -> usize {
    let n = a.len().min(b.len());
    if n == 0 {
        return 0;
    }
    unsafe { cf_simd_count_matches_u8(mode as c_int, a.as_ptr(), b.as_ptr(), n) }
}

pub fn revcomp_2bit(mode: SimdMode, src: &[u8], dst: &mut [u8]) {
    assert_eq!(src.len(), dst.len());
    if src.is_empty() {
        return;
    }
    unsafe {
        cf_simd_revcomp_2bit(mode as c_int, src.as_ptr(), dst.as_mut_ptr(), src.len());
    }
}
