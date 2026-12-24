//! FFI bindings to the C11 AVX-512 / AVX2 / scalar SIMD block scanner.

use std::ffi::CStr;
use std::os::raw::c_char;

extern "C" {
    fn pilercr_simd_name() -> *const c_char;
    fn pilercr_scan_blocks(
        seq: *const u8,
        seq_len: u64,
        block_start_idx: u64,
        block_count: u64,
        d_min: u32,
        d_max: u32,
        seed_k: u32,
        verify_len: u32,
        verify_min_matches: u32,
        out_block_flags: *mut u8,
    );
    fn pilercr_find_lag_seeds(
        region: *const u8,
        limit: usize,
        d: u32,
        seed_k: u32,
        out_pos: *mut u32,
        out_cap: usize,
    ) -> usize;
}

pub fn find_lag_seeds(
    region: &[u8],
    limit: usize,
    d: u32,
    seed_k: u32,
    out_pos: &mut [u32],
) -> usize {
    if limit < seed_k as usize || out_pos.is_empty() {
        return 0;
    }
    debug_assert!(limit + d as usize <= region.len());
    unsafe {
        pilercr_find_lag_seeds(
            region.as_ptr(),
            limit,
            d,
            seed_k,
            out_pos.as_mut_ptr(),
            out_pos.len(),
        )
    }
}

pub fn simd_name() -> &'static str {
    unsafe {
        let ptr = pilercr_simd_name();
        if ptr.is_null() {
            "scalar"
        } else {
            CStr::from_ptr(ptr).to_str().unwrap_or("scalar")
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn scan_blocks_slice(
    seq: &[u8],
    seq_len: usize,
    block_start_idx: usize,
    d_min: u32,
    d_max: u32,
    seed_k: u32,
    verify_len: u32,
    verify_min_matches: u32,
    out_flags: &mut [u8],
) {
    if out_flags.is_empty() {
        return;
    }
    debug_assert!(seq.len() >= seq_len + d_max as usize + 320);
    unsafe {
        pilercr_scan_blocks(
            seq.as_ptr(),
            seq_len as u64,
            block_start_idx as u64,
            out_flags.len() as u64,
            d_min,
            d_max,
            seed_k,
            verify_len,
            verify_min_matches,
            out_flags.as_mut_ptr(),
        );
    }
}
