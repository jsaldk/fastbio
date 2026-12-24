//! Safe Rust bindings to the C11 AVX-512 / AVX2 / scalar SIMD Stage 1 scanner.

use std::ffi::CStr;
use std::os::raw::c_char;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum SimdMode {
    Auto = 0,
    Scalar = 1,
    Avx2 = 2,
    Avx512 = 3,
}

impl SimdMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "scalar" => Ok(Self::Scalar),
            "avx2" => Ok(Self::Avx2),
            "avx512" | "avx-512" => Ok(Self::Avx512),
            _ => Err(format!(
                "invalid --simd value '{s}' (expected auto|avx512|avx2|scalar)"
            )),
        }
    }
}

extern "C" {
    fn trnascan_simd_detect_best() -> i32;
    fn trnascan_simd_name(kind: i32) -> *const c_char;
    fn trnascan_stage1_scan_blocks(
        simd_mode: i32,
        enc_seq: *const u8,
        seq_len: usize,
        n_blocks: usize,
        max_ba_dist: u32,
        b_prefilter: i32,
        t_arm_thresh: i32,
        t_arm_strong: i32,
        a_thresh: i32,
        out_flags: *mut u8,
    );
}

pub fn detect_best_simd_name() -> String {
    unsafe {
        let best = trnascan_simd_detect_best();
        let ptr = trnascan_simd_name(best);
        if ptr.is_null() {
            "scalar".to_string()
        } else {
            CStr::from_ptr(ptr).to_string_lossy().to_string()
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn scan_blocks_cpu(
    simd_mode: SimdMode,
    enc_seq: &[u8],
    n_blocks: usize,
    max_ba_dist: u32,
    b_prefilter: i32,
    t_arm_thresh: i32,
    t_arm_strong: i32,
    a_thresh: i32,
    out_flags: &mut [u8],
) {
    debug_assert!(out_flags.len() >= n_blocks);
    if n_blocks == 0 {
        return;
    }
    unsafe {
        trnascan_stage1_scan_blocks(
            simd_mode as i32,
            enc_seq.as_ptr(),
            enc_seq.len(),
            n_blocks,
            max_ba_dist,
            b_prefilter,
            t_arm_thresh,
            t_arm_strong,
            a_thresh,
            out_flags.as_mut_ptr(),
        );
    }
}
