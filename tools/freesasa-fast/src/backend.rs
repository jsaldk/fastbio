//! Compute backend boundary (CPU SIMD today, clean extension point for optional CUDA later).

use std::ffi::CStr;
use std::os::raw::{c_char, c_int};

#[repr(C)]
pub struct FreeSasaGridC {
    pub nx: c_int,
    pub ny: c_int,
    pub nz: c_int,
    pub n_atoms: c_int,
    pub cell_start: *const u32,
    pub cell_end: *const u32,
    pub slot_cx: *const u16,
    pub slot_cy: *const u16,
    pub slot_cz: *const u16,
    pub sx: *const f64,
    pub sy: *const f64,
    pub sz: *const f64,
    pub sr: *const f64,
    pub sr2: *const f64,
    pub sx32: *const f32,
    pub sy32: *const f32,
    pub sz32: *const f32,
    pub sr32: *const f32,
    pub sr2_32: *const f32,
}

unsafe impl Sync for FreeSasaGridC {}

extern "C" {
    pub fn freesasa_simd_isa_level() -> c_int;
    pub fn freesasa_simd_isa_name() -> *const c_char;

    pub fn freesasa_sr_chunk(
        grid: *const FreeSasaGridC,
        start: c_int,
        end: c_int,
        n_points: c_int,
        px: *const f64,
        py: *const f64,
        pz: *const f64,
        px32: *const f32,
        py32: *const f32,
        pz32: *const f32,
        out_areas: *mut f64,
        isa_override: c_int,
    );

    pub fn freesasa_lr_chunk(
        grid: *const FreeSasaGridC,
        start: c_int,
        end: c_int,
        n_slices: c_int,
        z_unit: *const f64,
        r_unit: *const f64,
        z_unit32: *const f32,
        r_unit32: *const f32,
        out_areas: *mut f64,
        isa_override: c_int,
    );
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimdIsa {
    Auto,
    Scalar,
    Avx2,
    Avx512,
}

impl SimdIsa {
    #[inline]
    pub fn as_override_code(self) -> c_int {
        match self {
            SimdIsa::Auto => -1,
            SimdIsa::Scalar => 0,
            SimdIsa::Avx2 => 1,
            SimdIsa::Avx512 => 2,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComputeBackend {
    CpuSimd(SimdIsa),
}

impl Default for ComputeBackend {
    fn default() -> Self {
        ComputeBackend::CpuSimd(SimdIsa::Auto)
    }
}

pub fn detected_isa_name() -> &'static str {
    unsafe {
        let ptr = freesasa_simd_isa_name();
        if ptr.is_null() {
            "scalar"
        } else {
            CStr::from_ptr(ptr).to_str().unwrap_or("scalar")
        }
    }
}

pub fn detected_isa_level() -> i32 {
    unsafe { freesasa_simd_isa_level() as i32 }
}
