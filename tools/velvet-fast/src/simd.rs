use std::ffi::CStr;
use std::os::raw::{c_char, c_int};

pub const VF_SIMD_AUTO: c_int = 0;
pub const VF_SIMD_SCALAR: c_int = 1;
pub const VF_SIMD_AVX2: c_int = 2;
pub const VF_SIMD_AVX512: c_int = 3;

extern "C" {
    fn vf_simd_resolve(requested: c_int) -> c_int;
    fn vf_simd_name(mode: c_int) -> *const c_char;
    fn vf_encode_dna_dispatch(src: *const u8, dst: *mut u8, len: usize, mode: c_int) -> usize;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimdMode {
    Auto,
    Scalar,
    Avx2,
    Avx512,
}

impl SimdMode {
    pub fn from_str_opt(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "scalar" => Ok(Self::Scalar),
            "avx2" => Ok(Self::Avx2),
            "avx512" | "avx-512" => Ok(Self::Avx512),
            other => Err(format!("invalid --simd value: {other} (expected auto|avx512|avx2|scalar)")),
        }
    }

    pub fn code(self) -> c_int {
        match self {
            Self::Auto => VF_SIMD_AUTO,
            Self::Scalar => VF_SIMD_SCALAR,
            Self::Avx2 => VF_SIMD_AVX2,
            Self::Avx512 => VF_SIMD_AVX512,
        }
    }

    pub fn resolve(self) -> c_int {
        unsafe { vf_simd_resolve(self.code()) }
    }

    pub fn active_name(resolved: c_int) -> &'static str {
        unsafe {
            let p = vf_simd_name(resolved);
            if p.is_null() {
                "scalar"
            } else {
                CStr::from_ptr(p).to_str().unwrap_or("scalar")
            }
        }
    }
}

/// Encodes ASCII DNA bytes (`A/C/G/T` case-insensitive -> `0..3`, other -> `4`).
/// Returns the number of valid bases.
#[inline]
pub fn encode_dna(src: &[u8], dst: &mut [u8], resolved_mode: c_int) -> usize {
    assert_eq!(src.len(), dst.len());
    unsafe { vf_encode_dna_dispatch(src.as_ptr(), dst.as_mut_ptr(), src.len(), resolved_mode) }
}
