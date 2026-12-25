use std::sync::OnceLock;

pub const INF: i32 = 10_000_000;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct SimdOps {
    pub backend: i32,
    pub min_add_i32: unsafe extern "C" fn(*const i32, *const i32, i32) -> i32,
    pub min_add4_i32: unsafe extern "C" fn(
        *const i32,
        *const i32,
        *const i32,
        *const i32,
        *const i32,
        i32,
        *mut i32,
    ),
    pub int_generic_min_i32: unsafe extern "C" fn(*const i32, i32, *const i32, i32, i32) -> i32,
    pub dot_f64: unsafe extern "C" fn(*const f64, *const f64, i32) -> f64,
    pub dot4_f64: unsafe extern "C" fn(
        *const f64,
        *const f64,
        *const f64,
        *const f64,
        *const f64,
        i32,
        *mut f64,
    ),
    pub int_generic_dot_f64: unsafe extern "C" fn(*const f64, i32, *const f64, i32, i32, i32) -> f64,
}

extern "C" {
    fn vrna_simd_get_ops(out: *mut SimdOps);
}

static SIMD_OPS: OnceLock<SimdOps> = OnceLock::new();

#[inline(always)]
pub fn get_ops() -> &'static SimdOps {
    SIMD_OPS.get_or_init(|| {
        let mut ops = std::mem::MaybeUninit::<SimdOps>::uninit();
        unsafe {
            vrna_simd_get_ops(ops.as_mut_ptr());
            ops.assume_init()
        }
    })
}

pub fn backend_name() -> &'static str {
    match get_ops().backend {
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
    unsafe { (get_ops().min_add_i32)(a.as_ptr(), b.as_ptr(), len as i32) }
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
    debug_assert!(
        a.len() >= len && b0.len() >= len && b1.len() >= len && b2.len() >= len && b3.len() >= len
    );
    unsafe {
        (get_ops().min_add4_i32)(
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
        (get_ops().int_generic_min_i32)(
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
    unsafe { (get_ops().dot_f64)(a.as_ptr(), b.as_ptr(), len as i32) }
}

#[inline(always)]
pub fn dot4_f64(
    a: &[f64],
    b0: &[f64],
    b1: &[f64],
    b2: &[f64],
    b3: &[f64],
    len: usize,
) -> [f64; 4] {
    let mut out = [0.0; 4];
    if len == 0 {
        return out;
    }
    debug_assert!(
        a.len() >= len && b0.len() >= len && b1.len() >= len && b2.len() >= len && b3.len() >= len
    );
    unsafe {
        (get_ops().dot4_f64)(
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
pub fn int_generic_dot_f64(
    qb_mmi: &[f64],
    stride: usize,
    exp_size_ninio_rev: &[f64; 32 * 32],
    i: usize,
    j: usize,
    max_u: usize,
) -> f64 {
    unsafe {
        (get_ops().int_generic_dot_f64)(
            qb_mmi.as_ptr(),
            stride as i32,
            exp_size_ninio_rev.as_ptr(),
            i as i32,
            j as i32,
            max_u as i32,
        )
    }
}
