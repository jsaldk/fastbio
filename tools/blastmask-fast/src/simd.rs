//! Safe Rust wrapper around the C11 AVX-512 / AVX2 / scalar SIMD kernels.

use std::os::raw::c_int;
use std::sync::atomic::{AtomicI32, Ordering};

static SIMD_LEVEL_CACHE: AtomicI32 = AtomicI32::new(-1);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimdLevel {
    Scalar = 0,
    Avx2 = 1,
    Avx512 = 2,
}

impl SimdLevel {
    #[inline]
    pub fn detect() -> Self {
        let cached = SIMD_LEVEL_CACHE.load(Ordering::Relaxed);
        let raw = if cached >= 0 {
            cached
        } else {
            let v = unsafe { blastmask_simd_detect() };
            SIMD_LEVEL_CACHE.store(v, Ordering::Relaxed);
            v
        };
        match raw {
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
    fn blastmask_simd_detect() -> c_int;
    fn blastmask_encode_aa(src: *const u8, dst: *mut u8, len: usize, level: c_int) -> c_int;
    fn blastmask_encode_dna(src: *const u8, dst: *mut u8, len: usize, level: c_int) -> c_int;
    fn blastmask_pack_triplets(dna: *const u8, tri: *mut u8, len: usize, level: c_int);
    fn blastmask_normalize_upper(src: *const u8, dst: *mut u8, len: usize, mode: c_int, level: c_int);
    fn blastmask_seg_has_trigger(
        aa: *const u8,
        len: usize,
        window: u32,
        delta_clog2c: *const f64,
        thresh_lo: *const f64,
        level: c_int,
    ) -> usize;
    fn blastmask_find_next_trigger(
        h: *const f64,
        n: usize,
        start: usize,
        locut: f64,
        level: c_int,
    ) -> usize;
    fn blastmask_find_newline(src: *const u8, len: usize, level: c_int) -> usize;
}

#[inline]
pub fn encode_aa(src: &[u8], dst: &mut [u8], level: SimdLevel) {
    let _ = encode_aa_has_bogus(src, dst, level);
}

#[inline]
pub fn encode_aa_has_bogus(src: &[u8], dst: &mut [u8], level: SimdLevel) -> bool {
    debug_assert_eq!(src.len(), dst.len());
    if src.is_empty() {
        return false;
    }
    unsafe {
        blastmask_encode_aa(src.as_ptr(), dst.as_mut_ptr(), src.len(), level as c_int) != 0
    }
}

#[inline]
pub fn encode_dna(src: &[u8], dst: &mut [u8], level: SimdLevel) -> bool {
    debug_assert_eq!(src.len(), dst.len());
    if src.is_empty() {
        return false;
    }
    unsafe {
        blastmask_encode_dna(src.as_ptr(), dst.as_mut_ptr(), src.len(), level as c_int) != 0
    }
}

#[inline]
pub fn pack_triplets(dna: &[u8], tri: &mut [u8], level: SimdLevel) {
    if dna.len() < 3 {
        return;
    }
    debug_assert!(tri.len() >= dna.len() - 2);
    unsafe {
        blastmask_pack_triplets(dna.as_ptr(), tri.as_mut_ptr(), dna.len(), level as c_int);
    }
}

#[inline]
pub fn normalize_upper(src: &[u8], dst: &mut [u8], is_dna: bool, level: SimdLevel) {
    debug_assert_eq!(src.len(), dst.len());
    if src.is_empty() {
        return;
    }
    unsafe {
        blastmask_normalize_upper(
            src.as_ptr(),
            dst.as_mut_ptr(),
            src.len(),
            if is_dna { 1 } else { 0 },
            level as c_int,
        );
    }
}

#[inline]
pub fn seg_first_trigger(
    aa: &[u8],
    window: u32,
    delta_clog2c: &[f64],
    thresh_lo: &[f64],
    level: SimdLevel,
) -> usize {
    if aa.len() < window as usize {
        return 0;
    }
    unsafe {
        blastmask_seg_has_trigger(
            aa.as_ptr(),
            aa.len(),
            window,
            delta_clog2c.as_ptr(),
            thresh_lo.as_ptr(),
            level as c_int,
        )
    }
}

#[inline]
pub fn find_next_trigger(h: &[f64], start: usize, locut: f64, level: SimdLevel) -> usize {
    if start >= h.len() {
        return h.len();
    }
    unsafe {
        blastmask_find_next_trigger(h.as_ptr(), h.len(), start, locut, level as c_int)
    }
}

#[inline]
pub fn find_newline(src: &[u8], level: SimdLevel) -> usize {
    if src.is_empty() {
        return 0;
    }
    unsafe { blastmask_find_newline(src.as_ptr(), src.len(), level as c_int) }
}
