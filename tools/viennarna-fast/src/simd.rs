pub const INF: i32 = 10_000_000;

extern "C" {
    fn vrna_simd_backend() -> i32;
    fn vrna_min_add_i32(a: *const i32, b: *const i32, len: i32) -> i32;
    fn vrna_min_add4_i32(
        a: *const i32,
        b0: *const i32,
        b1: *const i32,
        b2: *const i32,
        b3: *const i32,
        len: i32,
        out: *mut i32,
    );
    fn vrna_int_generic_min_i32(
        c_mmi_base: *const i32,
        stride: i32,
        size_ninio_rev: *const i32,
        i: i32,
        j: i32,
    ) -> i32;
    fn vrna_dot_f64(a: *const f64, b: *const f64, len: i32) -> f64;
}

pub fn backend_name() -> &'static str {
    match unsafe { vrna_simd_backend() } {
        2 => "avx512",
        1 => "avx2",
        _ => "scalar",
    }
}

#[inline(always)]
pub fn min_add_i32(a: &[i32], b: &[i32]) -> i32 {
    let len = a.len().min(b.len());
    if len == 0 {
        return INF;
    }
    unsafe { vrna_min_add_i32(a.as_ptr(), b.as_ptr(), len as i32) }
}

#[inline(always)]
pub fn min_add4_i32(
    a: &[i32],
    b0: &[i32],
    b1: &[i32],
    b2: &[i32],
    b3: &[i32],
    len: usize,
) -> [i32; 4] {
    let mut out = [INF; 4];
    if len == 0 {
        return out;
    }
    debug_assert!(a.len() >= len && b0.len() >= len && b1.len() >= len && b2.len() >= len && b3.len() >= len);
    unsafe {
        vrna_min_add4_i32(
            a.as_ptr(),
            b0.as_ptr(),
            b1.as_ptr(),
            b2.as_ptr(),
            b3.as_ptr(),
            len as i32,
            out.as_mut_ptr(),
        );
    }
    out
}

#[inline(always)]
pub fn int_generic_min_i32(
    c_mmi: &[i32],
    stride: usize,
    size_ninio_rev: &[i32; 32 * 32],
    i: usize,
    j: usize,
) -> i32 {
    unsafe {
        vrna_int_generic_min_i32(
            c_mmi.as_ptr(),
            stride as i32,
            size_ninio_rev.as_ptr(),
            i as i32,
            j as i32,
        )
    }
}

#[inline(always)]
pub fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
    let len = a.len().min(b.len());
    if len == 0 {
        return 0.0;
    }
    unsafe { vrna_dot_f64(a.as_ptr(), b.as_ptr(), len as i32) }
}
