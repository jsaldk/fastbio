use std::ffi::CStr;
use std::os::raw::c_char;

pub const SIMD_AUTO: i32 = 0;
pub const SIMD_SCALAR: i32 = 1;
pub const SIMD_AVX2: i32 = 2;
pub const SIMD_AVX512: i32 = 3;

extern "C" {
    fn sga_simd_detect() -> i32;
    fn sga_simd_set_mode(mode: i32);
    fn sga_simd_get_mode() -> i32;
    fn sga_simd_name(mode: i32) -> *const c_char;
    fn sga_encode_2bit(src: *const u8, dst: *mut u8, len: usize);
    fn sga_revcomp_2bit(src: *const u8, dst: *mut u8, len: usize);
    fn sga_prefix_eq(a: *const u8, b: *const u8, len: usize) -> i32;
    fn sga_count_mismatches(a: *const u8, b: *const u8, len: usize) -> usize;
    fn sga_mismatches_at_most(a: *const u8, b: *const u8, len: usize, max_mm: usize) -> usize;
    fn sga_count_low_qual(qual: *const u8, len: usize, cutoff_ascii: u8) -> usize;
}

pub fn set_mode_str(s: &str) -> Result<(), String> {
    let mode = match s.to_ascii_lowercase().as_str() {
        "auto" => SIMD_AUTO,
        "scalar" => SIMD_SCALAR,
        "avx2" => SIMD_AVX2,
        "avx512" => SIMD_AVX512,
        other => {
            return Err(format!(
                "invalid --simd value '{}' (expected auto, avx512, avx2, scalar)",
                other
            ))
        }
    };
    unsafe { sga_simd_set_mode(mode) };
    Ok(())
}

pub fn active_name() -> &'static str {
    unsafe {
        let p = sga_simd_name(sga_simd_get_mode());
        CStr::from_ptr(p).to_str().unwrap_or("scalar")
    }
}

pub fn detected_name() -> &'static str {
    unsafe {
        let p = sga_simd_name(sga_simd_detect());
        CStr::from_ptr(p).to_str().unwrap_or("scalar")
    }
}

#[inline]
pub fn encode_2bit(src: &[u8], dst: &mut [u8]) {
    debug_assert_eq!(src.len(), dst.len());
    if src.is_empty() {
        return;
    }
    unsafe { sga_encode_2bit(src.as_ptr(), dst.as_mut_ptr(), src.len()) };
}

#[inline]
pub fn revcomp_2bit(src: &[u8], dst: &mut [u8]) {
    debug_assert_eq!(src.len(), dst.len());
    if src.is_empty() {
        return;
    }
    unsafe { sga_revcomp_2bit(src.as_ptr(), dst.as_mut_ptr(), src.len()) };
}

#[inline]
pub fn prefix_eq(a: &[u8], b: &[u8]) -> bool {
    let len = a.len();
    debug_assert_eq!(len, b.len());
    if len == 0 {
        return true;
    }
    unsafe { sga_prefix_eq(a.as_ptr(), b.as_ptr(), len) != 0 }
}

#[inline]
pub fn count_mismatches(a: &[u8], b: &[u8]) -> usize {
    let len = a.len();
    debug_assert_eq!(len, b.len());
    if len == 0 {
        return 0;
    }
    unsafe { sga_count_mismatches(a.as_ptr(), b.as_ptr(), len) }
}

#[inline]
pub fn mismatches_at_most(a: &[u8], b: &[u8], max_mm: usize) -> usize {
    let len = a.len();
    debug_assert_eq!(len, b.len());
    if len == 0 {
        return 0;
    }
    unsafe { sga_mismatches_at_most(a.as_ptr(), b.as_ptr(), len, max_mm) }
}

#[inline]
pub fn count_low_qual(qual: &[u8], cutoff_ascii: u8) -> usize {
    if qual.is_empty() {
        return 0;
    }
    unsafe { sga_count_low_qual(qual.as_ptr(), qual.len(), cutoff_ascii) }
}
