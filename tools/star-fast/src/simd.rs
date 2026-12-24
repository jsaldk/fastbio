//! Safe Rust FFI wrappers around the C11 scalar/AVX2/AVX-512 SIMD kernels.

use std::ffi::CStr;
use std::os::raw::c_char;

extern "C" {
    fn star_simd_active_isa() -> i32;
    fn star_simd_isa_name() -> *const c_char;
    fn star_simd_lcp_len(a: *const u8, b: *const u8, max_len: u32) -> u32;
    fn star_simd_ungapped_score(
        q: *const u8,
        r: *const u8,
        len: u32,
        out_matches: *mut u32,
        out_mismatches: *mut u32,
        out_n_count: *mut u32,
    ) -> i32;
    fn star_simd_best_local_ext(
        q: *const u8,
        r: *const u8,
        len: u32,
        dir: i32,
        out_ext_len: *mut u32,
        out_matches: *mut u32,
        out_mismatches: *mut u32,
    ) -> i32;
    fn star_simd_revcomp_enc(src: *const u8, len: u32, dst: *mut u8);
    fn star_simd_banded_sw(
        q: *const u8,
        q_len: u32,
        r: *const u8,
        r_len: u32,
        band: i32,
        del_open: i32,
        del_base: i32,
        ins_open: i32,
        ins_base: i32,
        out_q_end: *mut u16,
        out_r_end: *mut u16,
    ) -> i32;
}

pub fn active_isa() -> i32 {
    unsafe { star_simd_active_isa() }
}

pub fn isa_name() -> &'static str {
    unsafe {
        let p = star_simd_isa_name();
        if p.is_null() {
            "scalar"
        } else {
            CStr::from_ptr(p).to_str().unwrap_or("scalar")
        }
    }
}

#[inline]
pub fn lcp_len(a: &[u8], b: &[u8]) -> usize {
    let n = a.len().min(b.len());
    if n == 0 {
        return 0;
    }
    unsafe { star_simd_lcp_len(a.as_ptr(), b.as_ptr(), n as u32) as usize }
}

#[inline]
pub fn ungapped_score(q: &[u8], r: &[u8]) -> (i32, u32, u32, u32) {
    let n = q.len().min(r.len());
    if n == 0 {
        return (0, 0, 0, 0);
    }
    let mut matches = 0u32;
    let mut mismatches = 0u32;
    let mut n_count = 0u32;
    let score = unsafe {
        star_simd_ungapped_score(
            q.as_ptr(),
            r.as_ptr(),
            n as u32,
            &mut matches,
            &mut mismatches,
            &mut n_count,
        )
    };
    (score, matches, mismatches, n_count)
}

#[inline]
pub fn best_local_ext(q: &[u8], r: &[u8], forward: bool) -> (i32, u32, u32, u32) {
    let n = q.len().min(r.len());
    if n == 0 {
        return (0, 0, 0, 0);
    }
    let mut ext_len = 0u32;
    let mut matches = 0u32;
    let mut mismatches = 0u32;
    let score = unsafe {
        star_simd_best_local_ext(
            q.as_ptr(),
            r.as_ptr(),
            n as u32,
            if forward { 1 } else { -1 },
            &mut ext_len,
            &mut matches,
            &mut mismatches,
        )
    };
    (score, ext_len, matches, mismatches)
}

#[inline]
pub fn revcomp_enc_into(src: &[u8], dst: &mut Vec<u8>) {
    dst.resize(src.len(), 0);
    if !src.is_empty() {
        unsafe { star_simd_revcomp_enc(src.as_ptr(), src.len() as u32, dst.as_mut_ptr()) };
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn banded_sw(
    q: &[u8],
    r: &[u8],
    band: i32,
    del_open: i32,
    del_base: i32,
    ins_open: i32,
    ins_base: i32,
) -> (i32, u16, u16) {
    if q.is_empty() || r.is_empty() {
        return (0, 0, 0);
    }
    let mut q_end = 0u16;
    let mut r_end = 0u16;
    let score = unsafe {
        star_simd_banded_sw(
            q.as_ptr(),
            q.len() as u32,
            r.as_ptr(),
            r.len() as u32,
            band,
            del_open,
            del_base,
            ins_open,
            ins_base,
            &mut q_end,
            &mut r_end,
        )
    };
    (score, q_end, r_end)
}
