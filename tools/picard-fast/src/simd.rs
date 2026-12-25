use std::ffi::CStr;
use std::os::raw::c_char;

extern "C" {
    fn bam_simd_backend_name() -> *const c_char;
    fn bam_decode_seq(packed: *const u8, l_seq: usize, out: *mut u8);
    fn bam_decode_seq_revcomp(packed: *const u8, l_seq: usize, out: *mut u8);
    fn bam_encode_seq(ascii: *const u8, l_seq: usize, packed: *mut u8);
    fn bam_qual_to_ascii(qual: *const u8, l_seq: usize, out: *mut u8);
    fn bam_qual_to_ascii_rev(qual: *const u8, l_seq: usize, out: *mut u8);
    fn bam_ascii_to_qual(ascii: *const u8, l_seq: usize, out: *mut u8);
    fn bam_sum_qual_ge15(qual: *const u8, l_seq: usize) -> u32;
}

pub fn backend_name() -> &'static str {
    unsafe {
        CStr::from_ptr(bam_simd_backend_name())
            .to_str()
            .unwrap_or("scalar")
    }
}

#[inline]
pub fn decode_seq(packed: &[u8], l_seq: usize, out: &mut [u8]) {
    debug_assert!(packed.len() >= l_seq.div_ceil(2));
    debug_assert!(out.len() >= l_seq);
    if l_seq == 0 {
        return;
    }
    unsafe {
        bam_decode_seq(packed.as_ptr(), l_seq, out.as_mut_ptr());
    }
}

#[inline]
pub fn decode_seq_revcomp(packed: &[u8], l_seq: usize, out: &mut [u8]) {
    debug_assert!(packed.len() >= l_seq.div_ceil(2));
    debug_assert!(out.len() >= l_seq);
    if l_seq == 0 {
        return;
    }
    unsafe {
        bam_decode_seq_revcomp(packed.as_ptr(), l_seq, out.as_mut_ptr());
    }
}

#[inline]
pub fn encode_seq(ascii: &[u8], packed: &mut [u8]) {
    let l_seq = ascii.len();
    debug_assert!(packed.len() >= l_seq.div_ceil(2));
    if l_seq == 0 {
        return;
    }
    unsafe {
        bam_encode_seq(ascii.as_ptr(), l_seq, packed.as_mut_ptr());
    }
}

#[inline]
pub fn qual_to_ascii(qual: &[u8], out: &mut [u8]) {
    let n = qual.len();
    debug_assert!(out.len() >= n);
    if n == 0 {
        return;
    }
    unsafe {
        bam_qual_to_ascii(qual.as_ptr(), n, out.as_mut_ptr());
    }
}

#[inline]
pub fn qual_to_ascii_rev(qual: &[u8], out: &mut [u8]) {
    let n = qual.len();
    debug_assert!(out.len() >= n);
    if n == 0 {
        return;
    }
    unsafe {
        bam_qual_to_ascii_rev(qual.as_ptr(), n, out.as_mut_ptr());
    }
}

#[inline]
pub fn ascii_to_qual(ascii: &[u8], out: &mut [u8]) {
    let n = ascii.len();
    debug_assert!(out.len() >= n);
    if n == 0 {
        return;
    }
    unsafe {
        bam_ascii_to_qual(ascii.as_ptr(), n, out.as_mut_ptr());
    }
}

#[inline]
pub fn sum_qual_ge15(qual: &[u8]) -> u32 {
    if qual.is_empty() {
        return 0;
    }
    unsafe { bam_sum_qual_ge15(qual.as_ptr(), qual.len()) }
}
