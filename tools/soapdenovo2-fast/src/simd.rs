use std::ffi::CStr;
use std::os::raw::{c_char, c_int};

extern "C" {
    fn sd2_simd_detect() -> c_int;
    fn sd2_simd_set_mode(mode: c_int) -> c_int;
    fn sd2_simd_get_mode() -> c_int;
    fn sd2_simd_mode_name(mode: c_int) -> *const c_char;
    fn sd2_encode_dna_2bit(src: *const u8, dst: *mut u8, n: usize);
    fn sd2_extract_canon_edges_u64(
        seq: *const u8,
        len: usize,
        k: c_int,
        scratch_2bit: *mut u8,
        out_edges: *mut u64,
    ) -> usize;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimdMode {
    Auto,
    Scalar,
    Avx2,
    Avx512,
}

impl SimdMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "auto" => Ok(SimdMode::Auto),
            "scalar" => Ok(SimdMode::Scalar),
            "avx2" => Ok(SimdMode::Avx2),
            "avx512" | "avx-512" => Ok(SimdMode::Avx512),
            other => Err(format!("invalid --simd mode: {other}")),
        }
    }
}

pub fn set_simd_mode(mode: SimdMode) -> Result<&'static str, String> {
    let code = match mode {
        SimdMode::Auto => -1,
        SimdMode::Scalar => 0,
        SimdMode::Avx2 => 1,
        SimdMode::Avx512 => 2,
    };
    let rc = unsafe { sd2_simd_set_mode(code) };
    if rc != 0 {
        return Err(format!("requested SIMD mode {:?} is not supported on this CPU", mode));
    }
    Ok(current_simd_name())
}

pub fn detect_simd_mode() -> &'static str {
    unsafe {
        let m = sd2_simd_detect();
        CStr::from_ptr(sd2_simd_mode_name(m))
            .to_str()
            .unwrap_or("scalar")
    }
}

pub fn current_simd_name() -> &'static str {
    unsafe {
        let m = sd2_simd_get_mode();
        CStr::from_ptr(sd2_simd_mode_name(m))
            .to_str()
            .unwrap_or("scalar")
    }
}

#[inline]
pub fn encode_dna_2bit(src: &[u8], dst: &mut [u8]) {
    assert!(dst.len() >= src.len());
    if src.is_empty() {
        return;
    }
    unsafe {
        sd2_encode_dna_2bit(src.as_ptr(), dst.as_mut_ptr(), src.len());
    }
}

#[inline]
pub fn extract_canon_edges_u64(
    seq: &[u8],
    k: usize,
    scratch: &mut Vec<u8>,
    out_edges: &mut Vec<u64>,
) {
    let edge_len = k + 1;
    if edge_len > 32 || seq.len() < edge_len {
        return;
    }
    if scratch.len() < seq.len() {
        scratch.resize(seq.len(), 0);
    }
    let max_new = seq.len() - edge_len + 1;
    let base = out_edges.len();
    out_edges.reserve(max_new);
    unsafe {
        let n = sd2_extract_canon_edges_u64(
            seq.as_ptr(),
            seq.len(),
            k as c_int,
            scratch.as_mut_ptr(),
            out_edges.as_mut_ptr().add(base),
        );
        out_edges.set_len(base + n);
    }
}
