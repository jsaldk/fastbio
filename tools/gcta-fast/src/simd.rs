use std::ffi::CStr;
use std::os::raw::{c_char, c_int};

pub const SIMD_AUTO: c_int = 0;
pub const SIMD_SCALAR: c_int = 1;
pub const SIMD_AVX2: c_int = 2;
pub const SIMD_AVX512: c_int = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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
            "scalar" | "none" | "ref" => Ok(SimdMode::Scalar),
            "avx2" => Ok(SimdMode::Avx2),
            "avx512" | "avx-512" => Ok(SimdMode::Avx512),
            other => Err(format!(
                "invalid --simd value '{}' (expected auto, avx512, avx2, or scalar)",
                other
            )),
        }
    }

    pub fn code(self) -> c_int {
        match self {
            SimdMode::Auto => SIMD_AUTO,
            SimdMode::Scalar => SIMD_SCALAR,
            SimdMode::Avx2 => SIMD_AVX2,
            SimdMode::Avx512 => SIMD_AVX512,
        }
    }

    pub fn resolve(self) -> c_int {
        unsafe { gcta_simd_resolve(self.code()) }
    }
}

pub fn level_name(level: c_int) -> &'static str {
    unsafe {
        let p = gcta_simd_name(level);
        if p.is_null() {
            "unknown"
        } else {
            CStr::from_ptr(p).to_str().unwrap_or("unknown")
        }
    }
}

extern "C" {
    fn gcta_simd_resolve(requested: c_int) -> c_int;
    fn gcta_simd_name(level: c_int) -> *const c_char;
    fn gcta_dot_f64_8lane(a: *const f64, b: *const f64, k: usize, simd_level: c_int) -> f64;
    fn gcta_syrk_block_f64(
        w: *const f64,
        ldw: usize,
        k: usize,
        i0: usize,
        i1: usize,
        j0: usize,
        j1: usize,
        c: *mut f64,
        ldc: usize,
        simd_level: c_int,
    );
    fn gcta_gemm_nt_f64(
        a: *const f64,
        lda: usize,
        b: *const f64,
        ldb: usize,
        m_rows: usize,
        n_cols: usize,
        k: usize,
        c: *mut f64,
        ldc: usize,
        simd_level: c_int,
    );
    fn gcta_gemv_f64(
        a: *const f64,
        lda: usize,
        x: *const f64,
        m_rows: usize,
        k: usize,
        y: *mut f64,
        simd_level: c_int,
    );
    fn gcta_dot_f64_len(a: *const f64, b: *const f64, n: usize, simd_level: c_int) -> f64;
    fn gcta_axpy_f64(alpha: f64, x: *const f64, y: *mut f64, n: usize, simd_level: c_int);
    fn gcta_syr2_sym_rows_f64(
        z: *mut f64,
        ldz: usize,
        u: *const f64,
        e: *const f64,
        r0: usize,
        r1: usize,
        len: usize,
        simd_level: c_int,
    );
    fn gcta_givens_pair_f64(
        r0: *mut f64,
        r1: *mut f64,
        n: usize,
        c: f64,
        s: f64,
        simd_level: c_int,
    );
}

#[inline]
pub fn dot_f64_8lane(a: &[f64], b: &[f64], simd_level: c_int) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len() % 8, 0);
    unsafe { gcta_dot_f64_8lane(a.as_ptr(), b.as_ptr(), a.len(), simd_level) }
}

pub fn syrk_block_f64(
    w: &[f64],
    ldw: usize,
    k: usize,
    i0: usize,
    i1: usize,
    j0: usize,
    j1: usize,
    c: &mut [f64],
    ldc: usize,
    simd_level: c_int,
) {
    debug_assert_eq!(k % 8, 0);
    unsafe {
        gcta_syrk_block_f64(w.as_ptr(), ldw, k, i0, i1, j0, j1, c.as_mut_ptr(), ldc, simd_level)
    }
}

pub fn gemm_nt_f64(
    a: &[f64],
    lda: usize,
    b: &[f64],
    ldb: usize,
    m_rows: usize,
    n_cols: usize,
    k: usize,
    c: &mut [f64],
    ldc: usize,
    simd_level: c_int,
) {
    debug_assert_eq!(k % 8, 0);
    unsafe {
        gcta_gemm_nt_f64(
            a.as_ptr(),
            lda,
            b.as_ptr(),
            ldb,
            m_rows,
            n_cols,
            k,
            c.as_mut_ptr(),
            ldc,
            simd_level,
        )
    }
}

pub fn gemv_f64(
    a: &[f64],
    lda: usize,
    x: &[f64],
    m_rows: usize,
    k: usize,
    y: &mut [f64],
    simd_level: c_int,
) {
    debug_assert_eq!(k % 8, 0);
    unsafe { gcta_gemv_f64(a.as_ptr(), lda, x.as_ptr(), m_rows, k, y.as_mut_ptr(), simd_level) }
}

#[inline]
pub fn dot_f64_len(a: &[f64], b: &[f64], simd_level: c_int) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    unsafe { gcta_dot_f64_len(a.as_ptr(), b.as_ptr(), a.len(), simd_level) }
}

#[inline]
pub fn axpy_f64(alpha: f64, x: &[f64], y: &mut [f64], simd_level: c_int) {
    debug_assert_eq!(x.len(), y.len());
    unsafe { gcta_axpy_f64(alpha, x.as_ptr(), y.as_mut_ptr(), x.len(), simd_level) }
}

#[inline]
pub fn syr2_sym_rows_f64(
    z: &mut [f64],
    ldz: usize,
    u: &[f64],
    e: &[f64],
    r0: usize,
    r1: usize,
    len: usize,
    simd_level: c_int,
) {
    unsafe {
        gcta_syr2_sym_rows_f64(
            z.as_mut_ptr(),
            ldz,
            u.as_ptr(),
            e.as_ptr(),
            r0,
            r1,
            len,
            simd_level,
        )
    }
}

#[inline]
pub fn givens_pair_f64(r0: &mut [f64], r1: &mut [f64], c: f64, s: f64, simd_level: c_int) {
    debug_assert_eq!(r0.len(), r1.len());
    unsafe { gcta_givens_pair_f64(r0.as_mut_ptr(), r1.as_mut_ptr(), r0.len(), c, s, simd_level) }
}
