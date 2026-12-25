use std::ffi::CStr;
use std::os::raw::{c_char, c_int};

extern "C" {
    fn ufasta_simd_init(requested_mode: c_int) -> c_int;
    fn ufasta_simd_active_name() -> *const c_char;
    fn ufasta_find_byte(buf: *const u8, len: usize, needle: u8) -> usize;
    fn ufasta_count_byte(buf: *const u8, len: usize, needle: u8) -> u64;
    fn ufasta_copy_strip_nl(src: *const u8, len: usize, dst: *mut u8) -> usize;
    fn ufasta_copy_strip_nl_case(
        src: *const u8,
        len: usize,
        dst: *mut u8,
        to_upper: c_int,
        strip_ws: c_int,
    ) -> usize;
    fn ufasta_revcomp_bytes(src: *const u8, len: usize, dst: *mut u8);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimdMode {
    Auto = 0,
    Scalar = 1,
    Avx2 = 2,
    Avx512 = 3,
}

impl SimdMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "auto" => Ok(SimdMode::Auto),
            "scalar" => Ok(SimdMode::Scalar),
            "avx2" => Ok(SimdMode::Avx2),
            "avx512" => Ok(SimdMode::Avx512),
            _ => Err(format!(
                "invalid --simd mode '{s}' (expected auto, avx512, avx2, or scalar)"
            )),
        }
    }
}

pub fn init(mode: SimdMode) -> &'static str {
    unsafe {
        ufasta_simd_init(mode as c_int);
        let p = ufasta_simd_active_name();
        CStr::from_ptr(p).to_str().unwrap_or("scalar")
    }
}

#[inline]
pub fn find_byte(buf: &[u8], needle: u8) -> Option<usize> {
    if buf.is_empty() {
        return None;
    }
    let idx = unsafe { ufasta_find_byte(buf.as_ptr(), buf.len(), needle) };
    if idx < buf.len() {
        Some(idx)
    } else {
        None
    }
}

#[inline]
pub fn count_byte(buf: &[u8], needle: u8) -> u64 {
    if buf.is_empty() {
        return 0;
    }
    unsafe { ufasta_count_byte(buf.as_ptr(), buf.len(), needle) }
}

#[inline]
pub fn copy_strip_nl(src: &[u8], dst: &mut [u8]) -> usize {
    assert!(dst.len() >= src.len());
    if src.is_empty() {
        return 0;
    }
    unsafe { ufasta_copy_strip_nl(src.as_ptr(), src.len(), dst.as_mut_ptr()) }
}

/// Append `src` with all `\n` bytes removed directly into `dst`'s spare capacity.
#[inline]
pub fn copy_strip_nl_into(src: &[u8], dst: &mut Vec<u8>) {
    if src.is_empty() {
        return;
    }
    dst.reserve(src.len());
    let old = dst.len();
    let ptr = dst.spare_capacity_mut().as_mut_ptr() as *mut u8;
    let written = unsafe { ufasta_copy_strip_nl(src.as_ptr(), src.len(), ptr) };
    unsafe {
        dst.set_len(old + written);
    }
}

#[inline]
pub fn copy_strip_nl_case(src: &[u8], dst: &mut [u8], case_dir: i32, strip_ws: bool) -> usize {
    assert!(dst.len() >= src.len());
    if src.is_empty() {
        return 0;
    }
    unsafe {
        ufasta_copy_strip_nl_case(
            src.as_ptr(),
            src.len(),
            dst.as_mut_ptr(),
            case_dir as c_int,
            if strip_ws { 1 } else { 0 },
        )
    }
}

#[inline]
pub fn revcomp_bytes(src: &[u8], dst: &mut [u8]) {
    assert!(dst.len() >= src.len());
    if src.is_empty() {
        return;
    }
    unsafe { ufasta_revcomp_bytes(src.as_ptr(), src.len(), dst.as_mut_ptr()) }
}

/// Append reverse-complement of `src` directly into `dst`'s spare capacity.
#[inline]
pub fn revcomp_bytes_into(src: &[u8], dst: &mut Vec<u8>) {
    if src.is_empty() {
        return;
    }
    dst.reserve(src.len());
    let old = dst.len();
    let ptr = dst.spare_capacity_mut().as_mut_ptr() as *mut u8;
    unsafe {
        ufasta_revcomp_bytes(src.as_ptr(), src.len(), ptr);
        dst.set_len(old + src.len());
    }
}
