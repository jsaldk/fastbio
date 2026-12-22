use std::ffi::CStr;
use std::os::raw::c_char;

pub const SIMD_SCALAR: i32 = 0;
pub const SIMD_AVX2: i32 = 1;
pub const SIMD_AVX512: i32 = 2;

extern "C" {
    fn mcl_simd_level() -> i32;
    fn mcl_simd_name(level: i32) -> *const c_char;

    fn mcl_scatter_init_f32(
        acc: *mut f32,
        touched: *mut u32,
        rows: *const u32,
        vals: *const f32,
        len: usize,
        a: f32,
    ) -> usize;

    fn mcl_scatter_add_f32(
        acc: *mut f32,
        touched: *mut u32,
        n_touched: *mut usize,
        rows: *const u32,
        vals: *const f32,
        len: usize,
        a: f32,
    );

    fn mcl_scatter_group8_f32(
        acc8: *mut f32,
        touched: *mut u32,
        n_touched: *mut usize,
        rows: *const u32,
        vals: *const f32,
        len: usize,
        a8: *const f32,
    );

    fn mcl_scatter_group16_f32(
        acc16: *mut f32,
        touched: *mut u32,
        n_touched: *mut usize,
        rows: *const u32,
        vals: *const f32,
        len: usize,
        a16: *const f32,
    );

    fn mcl_extract_zero_partition_f32(
        acc: *mut f32,
        touched: *const u32,
        m: usize,
        thresh: f32,
        pct_frac: f64,
        out_idx: *mut u32,
        out_val: *mut f32,
        out_kept_mass: *mut f64,
        out_pruned_len: *mut usize,
    ) -> usize;

    fn mcl_extract_zero_group8_f32(
        acc8: *mut f32,
        touched: *const u32,
        m: usize,
        thresh: f32,
        pct_frac: f64,
        lane_cap: usize,
        kept_idx: *mut u32,
        kept_val: *mut f32,
        kept_cnt: *mut usize,
        kept_mass: *mut f64,
        pruned_idx: *mut u32,
        pruned_val: *mut f32,
        pruned_cnt: *mut usize,
    );

    fn mcl_extract_zero_group16_f32(
        acc16: *mut f32,
        touched: *const u32,
        m: usize,
        thresh: f32,
        pct_frac: f64,
        lane_cap: usize,
        kept_idx: *mut u32,
        kept_val: *mut f32,
        kept_cnt: *mut usize,
        kept_mass: *mut f64,
        pruned_idx: *mut u32,
        pruned_val: *mut f32,
        pruned_cnt: *mut usize,
    );

    fn mcl_inflate_norm_f32(
        vals: *mut f32,
        n: usize,
        infl: f32,
        out_sum_sq: *mut f64,
        out_max: *mut f32,
    );
}

pub fn simd_level() -> i32 {
    unsafe { mcl_simd_level() }
}

pub fn simd_name() -> &'static str {
    unsafe {
        let ptr = mcl_simd_name(mcl_simd_level());
        CStr::from_ptr(ptr).to_str().unwrap_or("scalar")
    }
}

#[inline]
pub fn scatter_init_f32(
    acc: &mut [f32],
    touched: &mut [u32],
    rows: &[u32],
    vals: &[f32],
    a: f32,
) -> usize {
    unsafe {
        mcl_scatter_init_f32(
            acc.as_mut_ptr(),
            touched.as_mut_ptr(),
            rows.as_ptr(),
            vals.as_ptr(),
            rows.len(),
            a,
        )
    }
}

#[inline]
pub fn scatter_add_f32(
    acc: &mut [f32],
    touched: &mut [u32],
    n_touched: &mut usize,
    rows: &[u32],
    vals: &[f32],
    a: f32,
) {
    unsafe {
        mcl_scatter_add_f32(
            acc.as_mut_ptr(),
            touched.as_mut_ptr(),
            n_touched as *mut usize,
            rows.as_ptr(),
            vals.as_ptr(),
            rows.len(),
            a,
        );
    }
}

#[inline]
pub fn scatter_group8_f32(
    acc8: &mut [f32],
    touched: &mut [u32],
    n_touched: &mut usize,
    rows: &[u32],
    vals: &[f32],
    a8: &[f32; 8],
) {
    unsafe {
        mcl_scatter_group8_f32(
            acc8.as_mut_ptr(),
            touched.as_mut_ptr(),
            n_touched as *mut usize,
            rows.as_ptr(),
            vals.as_ptr(),
            rows.len(),
            a8.as_ptr(),
        );
    }
}

#[inline]
pub fn scatter_group16_f32(
    acc16: &mut [f32],
    touched: &mut [u32],
    n_touched: &mut usize,
    rows: &[u32],
    vals: &[f32],
    a16: &[f32; 16],
) {
    unsafe {
        mcl_scatter_group16_f32(
            acc16.as_mut_ptr(),
            touched.as_mut_ptr(),
            n_touched as *mut usize,
            rows.as_ptr(),
            vals.as_ptr(),
            rows.len(),
            a16.as_ptr(),
        );
    }
}

#[inline]
pub fn extract_zero_partition_f32(
    acc: &mut [f32],
    touched: &[u32],
    thresh: f32,
    pct_frac: f64,
    out_idx: &mut [u32],
    out_val: &mut [f32],
) -> (usize, usize, f64) {
    let mut kept_mass = 0.0f64;
    let mut pruned_len = 0usize;
    let front = unsafe {
        mcl_extract_zero_partition_f32(
            acc.as_mut_ptr(),
            touched.as_ptr(),
            touched.len(),
            thresh,
            pct_frac,
            out_idx.as_mut_ptr(),
            out_val.as_mut_ptr(),
            &mut kept_mass as *mut f64,
            &mut pruned_len as *mut usize,
        )
    };
    (front, pruned_len, kept_mass)
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn extract_zero_group8_f32(
    acc8: &mut [f32],
    touched: &[u32],
    thresh: f32,
    pct_frac: f64,
    lane_cap: usize,
    kept_idx: &mut [u32],
    kept_val: &mut [f32],
    kept_cnt: &mut [usize; 8],
    kept_mass: &mut [f64; 8],
    pruned_idx: &mut [u32],
    pruned_val: &mut [f32],
    pruned_cnt: &mut [usize; 8],
) {
    unsafe {
        mcl_extract_zero_group8_f32(
            acc8.as_mut_ptr(),
            touched.as_ptr(),
            touched.len(),
            thresh,
            pct_frac,
            lane_cap,
            kept_idx.as_mut_ptr(),
            kept_val.as_mut_ptr(),
            kept_cnt.as_mut_ptr(),
            kept_mass.as_mut_ptr(),
            pruned_idx.as_mut_ptr(),
            pruned_val.as_mut_ptr(),
            pruned_cnt.as_mut_ptr(),
        );
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn extract_zero_group16_f32(
    acc16: &mut [f32],
    touched: &[u32],
    thresh: f32,
    pct_frac: f64,
    lane_cap: usize,
    kept_idx: &mut [u32],
    kept_val: &mut [f32],
    kept_cnt: &mut [usize; 16],
    kept_mass: &mut [f64; 16],
    pruned_idx: &mut [u32],
    pruned_val: &mut [f32],
    pruned_cnt: &mut [usize; 16],
) {
    unsafe {
        mcl_extract_zero_group16_f32(
            acc16.as_mut_ptr(),
            touched.as_ptr(),
            touched.len(),
            thresh,
            pct_frac,
            lane_cap,
            kept_idx.as_mut_ptr(),
            kept_val.as_mut_ptr(),
            kept_cnt.as_mut_ptr(),
            kept_mass.as_mut_ptr(),
            pruned_idx.as_mut_ptr(),
            pruned_val.as_mut_ptr(),
            pruned_cnt.as_mut_ptr(),
        );
    }
}

#[inline]
pub fn inflate_norm_f32(vals: &mut [f32], infl: f32) -> (f64, f32) {
    let mut sum_sq = 0.0f64;
    let mut max_v = 0.0f32;
    unsafe {
        mcl_inflate_norm_f32(
            vals.as_mut_ptr(),
            vals.len(),
            infl,
            &mut sum_sq as *mut f64,
            &mut max_v as *mut f32,
        );
    }
    (sum_sq, max_v)
}
