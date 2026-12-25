use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int};

extern "C" {
    fn bam_simd_set_mode(mode: *const c_char) -> c_int;
    fn bam_simd_backend_name() -> *const c_char;
    fn bam_decode_seq(packed: *const u8, l_seq: usize, out: *mut u8);
    fn bam_decode_seq_revcomp(packed: *const u8, l_seq: usize, out: *mut u8);
    fn bam_encode_seq(ascii: *const u8, l_seq: usize, packed: *mut u8);
    fn bam_qual_to_ascii(qual: *const u8, l_seq: usize, out: *mut u8);
    fn bam_qual_to_ascii_rev(qual: *const u8, l_seq: usize, out: *mut u8);
    fn bam_ascii_to_qual(ascii: *const u8, l_seq: usize, out: *mut u8);
}

pub fn set_mode(mode: &str) -> Result<(), &'static str> {
    let c = CString::new(mode).map_err(|_| "invalid SIMD mode string")?;
    let rc = unsafe { bam_simd_set_mode(c.as_ptr()) };
    match rc {
        0 => Ok(()),
        -1 => Err("requested SIMD backend is not supported by this CPU"),
        _ => Err("unknown SIMD mode (expected auto, avx512, avx2, or scalar)"),
    }
}

pub fn backend_name() -> &'static str {
    unsafe {
        CStr::from_ptr(bam_simd_backend_name())
            .to_str()
            .unwrap_or("scalar")
    }
}

#[inline]
pub fn decode_seq_append(packed: &[u8], l_seq: usize, out: &mut Vec<u8>) {
    debug_assert!(packed.len() >= l_seq.div_ceil(2));
    if l_seq == 0 {
        return;
    }
    let start = out.len();
    out.reserve(l_seq);
    let dst = out.spare_capacity_mut().as_mut_ptr().cast::<u8>();
    unsafe {
        bam_decode_seq(packed.as_ptr(), l_seq, dst);
        out.set_len(start + l_seq);
    }
}

#[inline]
pub fn decode_seq_revcomp_append(packed: &[u8], l_seq: usize, out: &mut Vec<u8>) {
    debug_assert!(packed.len() >= l_seq.div_ceil(2));
    if l_seq == 0 {
        return;
    }
    let start = out.len();
    out.reserve(l_seq);
    let dst = out.spare_capacity_mut().as_mut_ptr().cast::<u8>();
    unsafe {
        bam_decode_seq_revcomp(packed.as_ptr(), l_seq, dst);
        out.set_len(start + l_seq);
    }
}

#[inline]
pub fn encode_seq_append(ascii: &[u8], out: &mut Vec<u8>) {
    let l_seq = ascii.len();
    if l_seq == 0 {
        return;
    }
    let seq_bytes = l_seq.div_ceil(2);
    let start = out.len();
    out.reserve(seq_bytes);
    let dst = out.spare_capacity_mut().as_mut_ptr().cast::<u8>();
    unsafe {
        bam_encode_seq(ascii.as_ptr(), l_seq, dst);
        out.set_len(start + seq_bytes);
    }
}

#[inline]
pub fn qual_to_ascii_append(qual: &[u8], out: &mut Vec<u8>) {
    let n = qual.len();
    if n == 0 {
        return;
    }
    let start = out.len();
    out.reserve(n);
    let dst = out.spare_capacity_mut().as_mut_ptr().cast::<u8>();
    unsafe {
        bam_qual_to_ascii(qual.as_ptr(), n, dst);
        out.set_len(start + n);
    }
}

#[inline]
pub fn qual_to_ascii_rev_append(qual: &[u8], out: &mut Vec<u8>) {
    let n = qual.len();
    if n == 0 {
        return;
    }
    let start = out.len();
    out.reserve(n);
    let dst = out.spare_capacity_mut().as_mut_ptr().cast::<u8>();
    unsafe {
        bam_qual_to_ascii_rev(qual.as_ptr(), n, dst);
        out.set_len(start + n);
    }
}

#[inline]
pub fn ascii_to_qual_append(ascii: &[u8], out: &mut Vec<u8>) {
    let n = ascii.len();
    if n == 0 {
        return;
    }
    let start = out.len();
    out.reserve(n);
    let dst = out.spare_capacity_mut().as_mut_ptr().cast::<u8>();
    unsafe {
        bam_ascii_to_qual(ascii.as_ptr(), n, dst);
        out.set_len(start + n);
    }
}
