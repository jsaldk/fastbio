//! Safe Rust FFI bindings to C11 AVX-512/AVX2/scalar SIMD kernels and exact Fisher math.

use std::ffi::CStr;
use std::os::raw::{c_char, c_int};

pub const VS_SIMD_AUTO: i32 = 0;
pub const VS_SIMD_SCALAR: i32 = 1;
pub const VS_SIMD_AVX2: i32 = 2;
pub const VS_SIMD_AVX512: i32 = 3;
pub const VS_LOG_FACT_LEN: usize = 65537;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VsPileupCounts {
    pub qual_depth: u32,
    pub ref_fwd: u32,
    pub ref_rev: u32,
    pub a_fwd: u32,
    pub a_rev: u32,
    pub c_fwd: u32,
    pub c_rev: u32,
    pub g_fwd: u32,
    pub g_rev: u32,
    pub t_fwd: u32,
    pub t_rev: u32,
    pub star_cnt: u32,
    pub n_cnt: u32,
    pub _pad: u32,
    pub ref_qsum: u64,
    pub a_qsum: u64,
    pub c_qsum: u64,
    pub g_qsum: u64,
    pub t_qsum: u64,
}

extern "C" {
    fn vs_simd_init(requested_mode: c_int) -> c_int;
    fn vs_simd_active_name() -> *const c_char;
    fn vs_scan_pileup(
        bases: *const u8,
        blen: usize,
        quals: *const u8,
        qlen: usize,
        min_qual_ascii: u8,
        out: *mut VsPileupCounts,
    ) -> c_int;
    #[allow(dead_code)]
    fn vs_scan_pileup_scalar(
        bases: *const u8,
        blen: usize,
        quals: *const u8,
        qlen: usize,
        min_qual_ascii: u8,
        out: *mut VsPileupCounts,
    ) -> c_int;
    #[cfg(target_arch = "x86_64")]
    #[allow(dead_code)]
    fn vs_scan_pileup_avx2(
        bases: *const u8,
        blen: usize,
        quals: *const u8,
        qlen: usize,
        min_qual_ascii: u8,
        out: *mut VsPileupCounts,
    ) -> c_int;
    #[cfg(target_arch = "x86_64")]
    #[allow(dead_code)]
    fn vs_scan_pileup_avx512(
        bases: *const u8,
        blen: usize,
        quals: *const u8,
        qlen: usize,
        min_qual_ascii: u8,
        out: *mut VsPileupCounts,
    ) -> c_int;
    fn vs_log_fact_table() -> *const f64;
    fn vs_fisher_var_pval(reads1: u32, reads2: u32) -> f64;
    fn vs_fisher_right_tail(n11: u32, n12: u32, n21: u32, n22: u32) -> f64;
    fn vs_fisher_left_tail(n11: u32, n12: u32, n21: u32, n22: u32) -> f64;
}

pub fn init_simd(requested_mode: i32) -> i32 {
    unsafe { vs_simd_init(requested_mode) }
}

pub fn active_simd_name() -> &'static str {
    unsafe {
        let p = vs_simd_active_name();
        if p.is_null() {
            "scalar"
        } else {
            CStr::from_ptr(p).to_str().unwrap_or("scalar")
        }
    }
}

#[inline]
pub fn scan_pileup_fast(
    bases: &[u8],
    quals: &[u8],
    min_qual_ascii: u8,
) -> Option<VsPileupCounts> {
    let mut out = VsPileupCounts::default();
    let rc = unsafe {
        vs_scan_pileup(
            bases.as_ptr(),
            bases.len(),
            quals.as_ptr(),
            quals.len(),
            min_qual_ascii,
            &mut out,
        )
    };
    if rc == 0 {
        Some(out)
    } else {
        None
    }
}

#[allow(dead_code)]
pub fn scan_pileup_scalar(
    bases: &[u8],
    quals: &[u8],
    min_qual_ascii: u8,
) -> Option<VsPileupCounts> {
    let mut out = VsPileupCounts::default();
    let rc = unsafe {
        vs_scan_pileup_scalar(
            bases.as_ptr(),
            bases.len(),
            quals.as_ptr(),
            quals.len(),
            min_qual_ascii,
            &mut out,
        )
    };
    if rc == 0 {
        Some(out)
    } else {
        None
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(dead_code)]
pub fn scan_pileup_avx2(
    bases: &[u8],
    quals: &[u8],
    min_qual_ascii: u8,
) -> Option<VsPileupCounts> {
    let mut out = VsPileupCounts::default();
    let rc = unsafe {
        vs_scan_pileup_avx2(
            bases.as_ptr(),
            bases.len(),
            quals.as_ptr(),
            quals.len(),
            min_qual_ascii,
            &mut out,
        )
    };
    if rc == 0 {
        Some(out)
    } else {
        None
    }
}

pub fn log_fact_slice() -> &'static [f64] {
    unsafe {
        let p = vs_log_fact_table();
        std::slice::from_raw_parts(p, VS_LOG_FACT_LEN)
    }
}

#[inline]
pub fn fisher_var_pval(reads1: u32, reads2: u32) -> f64 {
    unsafe { vs_fisher_var_pval(reads1, reads2) }
}

#[inline]
pub fn fisher_right_tail(n11: u32, n12: u32, n21: u32, n22: u32) -> f64 {
    unsafe { vs_fisher_right_tail(n11, n12, n21, n22) }
}

#[inline]
pub fn fisher_left_tail(n11: u32, n12: u32, n21: u32, n22: u32) -> f64 {
    unsafe { vs_fisher_left_tail(n11, n12, n21, n22) }
}
