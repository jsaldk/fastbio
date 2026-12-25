//! Safe Rust wrapper around the C11 AVX-512 / AVX2 / scalar SIMD kernels.

use std::os::raw::c_int;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimdLevel {
    Scalar = 0,
    Avx2 = 1,
    Avx512 = 2,
}

impl SimdLevel {
    pub fn detect() -> Self {
        match unsafe { wm_simd_detect() } {
            2 => SimdLevel::Avx512,
            1 => SimdLevel::Avx2,
            _ => SimdLevel::Scalar,
        }
    }

    pub fn from_override(mode: Option<SimdLevel>) -> Self {
        let hw = Self::detect();
        match mode {
            None => hw,
            Some(SimdLevel::Scalar) => SimdLevel::Scalar,
            Some(SimdLevel::Avx2) => {
                if (hw as i32) >= (SimdLevel::Avx2 as i32) {
                    SimdLevel::Avx2
                } else {
                    SimdLevel::Scalar
                }
            }
            Some(SimdLevel::Avx512) => {
                if (hw as i32) >= (SimdLevel::Avx512 as i32) {
                    SimdLevel::Avx512
                } else {
                    hw
                }
            }
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            SimdLevel::Scalar => "scalar",
            SimdLevel::Avx2 => "avx2",
            SimdLevel::Avx512 => "avx512",
        }
    }
}

extern "C" {
    fn wm_simd_detect() -> c_int;
    fn wm_encode_dna_strict(src: *const u8, dst: *mut u8, len: usize, level: c_int) -> c_int;
    fn wm_encode_dna_dust(src: *const u8, dst: *mut u8, len: usize, level: c_int) -> c_int;
    fn wm_pack_triplets(dna: *const u8, tri: *mut u8, len: usize, level: c_int);
    fn wm_normalize_upper(src: *const u8, dst: *mut u8, len: usize, level: c_int);
    fn wm_extract_canon_batch(
        dna: *const u8,
        len: usize,
        unit_len: u32,
        out_canon: *mut u32,
        level: c_int,
    );
    fn wm_classify_prefix_windows(
        prefix: *const u32,
        n_win: usize,
        k_units: u32,
        ext_sum: u32,
        thr_sum: u32,
        out_ext_bits: *mut u16,
        out_trig_bits: *mut u16,
        level: c_int,
    );
}

#[inline]
pub fn encode_dna_strict(src: &[u8], dst: &mut [u8], level: SimdLevel) -> bool {
    debug_assert_eq!(src.len(), dst.len());
    if src.is_empty() {
        return false;
    }
    unsafe { wm_encode_dna_strict(src.as_ptr(), dst.as_mut_ptr(), src.len(), level as c_int) != 0 }
}

#[inline]
pub fn encode_dna_dust(src: &[u8], dst: &mut [u8], level: SimdLevel) -> bool {
    debug_assert_eq!(src.len(), dst.len());
    if src.is_empty() {
        return false;
    }
    unsafe { wm_encode_dna_dust(src.as_ptr(), dst.as_mut_ptr(), src.len(), level as c_int) != 0 }
}

#[inline]
pub fn pack_triplets(dna: &[u8], tri: &mut [u8], level: SimdLevel) {
    if dna.len() < 3 {
        return;
    }
    debug_assert_eq!(tri.len(), dna.len() - 2);
    unsafe {
        wm_pack_triplets(dna.as_ptr(), tri.as_mut_ptr(), dna.len(), level as c_int);
    }
}

#[inline]
pub fn normalize_upper(src: &[u8], dst: &mut [u8], level: SimdLevel) {
    debug_assert_eq!(src.len(), dst.len());
    if src.is_empty() {
        return;
    }
    unsafe {
        wm_normalize_upper(src.as_ptr(), dst.as_mut_ptr(), src.len(), level as c_int);
    }
}

#[inline]
pub fn extract_canon_batch(dna: &[u8], unit_len: u32, out_canon: &mut [u32], level: SimdLevel) {
    if dna.len() < unit_len as usize || unit_len == 0 || unit_len > 16 {
        return;
    }
    debug_assert_eq!(out_canon.len(), dna.len() - unit_len as usize + 1);
    unsafe {
        wm_extract_canon_batch(
            dna.as_ptr(),
            dna.len(),
            unit_len,
            out_canon.as_mut_ptr(),
            level as c_int,
        );
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn classify_prefix_windows(
    prefix: &[u32],
    n_win: usize,
    k_units: u32,
    ext_sum: u32,
    thr_sum: u32,
    out_ext_bits: &mut [u16],
    out_trig_bits: &mut [u16],
    level: SimdLevel,
) {
    if n_win == 0 {
        return;
    }
    debug_assert!(prefix.len() >= n_win + k_units as usize);
    let n_groups = (n_win + 15) >> 4;
    debug_assert!(out_ext_bits.len() >= n_groups);
    debug_assert!(out_trig_bits.len() >= n_groups);
    unsafe {
        wm_classify_prefix_windows(
            prefix.as_ptr(),
            n_win,
            k_units,
            ext_sum,
            thr_sum,
            out_ext_bits.as_mut_ptr(),
            out_trig_bits.as_mut_ptr(),
            level as c_int,
        );
    }
}
