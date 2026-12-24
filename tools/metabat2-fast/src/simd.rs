//! Runtime CPUID SIMD dispatch for metabat2-fast.

use crate::cli::SimdMode;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Mb2GraphParams {
    pub n_contigs: u32,
    pub n_samples: u32,
    pub max_edges: u32,
    pub min_score_u32: u32,
    pub min_p_tnf_user: f32,
    pub min_p_tnf_prefilter: f32,
    pub min_cv: f32,
    pub w_abd: f32,
}

extern "C" {
    pub fn mb2_count_tnf_seq(
        seq: *const u8,
        len: usize,
        canon_lut: *const u8,
        counts136: *mut u32,
    );

    pub fn mb2_knn_rows_scalar(
        tnf_q14: *const i16,
        inv_len: *const f32,
        abd_mean: *const f32,
        abd_var: *const f32,
        p: *const Mb2GraphParams,
        row_start: u32,
        row_end: u32,
        out_nbr: *mut u32,
        out_score: *mut u32,
        out_ptnf: *mut u16,
        out_deg: *mut u32,
        out_best_tnf: *mut u16,
    );

    pub fn mb2_knn_rows_avx2(
        tnf_q14: *const i16,
        inv_len: *const f32,
        abd_mean: *const f32,
        abd_var: *const f32,
        p: *const Mb2GraphParams,
        row_start: u32,
        row_end: u32,
        out_nbr: *mut u32,
        out_score: *mut u32,
        out_ptnf: *mut u16,
        out_deg: *mut u32,
        out_best_tnf: *mut u16,
    );

    pub fn mb2_knn_rows_avx512(
        tnf_q14: *const i16,
        inv_len: *const f32,
        abd_mean: *const f32,
        abd_var: *const f32,
        p: *const Mb2GraphParams,
        row_start: u32,
        row_end: u32,
        out_nbr: *mut u32,
        out_score: *mut u32,
        out_ptnf: *mut u16,
        out_deg: *mut u32,
        out_best_tnf: *mut u16,
    );

    pub fn mb2_score_pair_ref(
        tnf_a: *const i16,
        tnf_b: *const i16,
        inv_len_a: f32,
        inv_len_b: f32,
        mean_a: *const f32,
        var_a: *const f32,
        mean_b: *const f32,
        var_b: *const f32,
        n_samples: u32,
        min_cv: f32,
        w_abd: f32,
        out_p_tnf: *mut f32,
        out_p_abd: *mut f32,
        out_score_u32: *mut u32,
    );
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActiveSimd {
    Scalar,
    Avx2,
    Avx512,
}

impl ActiveSimd {
    pub fn label(self) -> &'static str {
        match self {
            ActiveSimd::Scalar => "scalar",
            ActiveSimd::Avx2 => "avx2",
            ActiveSimd::Avx512 => "avx512",
        }
    }
}

pub fn resolve_simd(mode: SimdMode) -> Result<ActiveSimd, String> {
    #[cfg(target_arch = "x86_64")]
    {
        let has_avx512 = std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512dq")
            && std::is_x86_feature_detected!("avx512vl");
        let has_avx2 =
            std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
        match mode {
            SimdMode::Auto => {
                if has_avx512 {
                    Ok(ActiveSimd::Avx512)
                } else if has_avx2 {
                    Ok(ActiveSimd::Avx2)
                } else {
                    Ok(ActiveSimd::Scalar)
                }
            }
            SimdMode::Scalar => Ok(ActiveSimd::Scalar),
            SimdMode::Avx2 => {
                if has_avx2 {
                    Ok(ActiveSimd::Avx2)
                } else {
                    Err("Requested --simd avx2, but CPU lacks AVX2+FMA".to_string())
                }
            }
            SimdMode::Avx512 => {
                if has_avx512 {
                    Ok(ActiveSimd::Avx512)
                } else {
                    Err("Requested --simd avx512, but CPU lacks AVX-512F/BW/DQ/VL".to_string())
                }
            }
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        match mode {
            SimdMode::Auto | SimdMode::Scalar => Ok(ActiveSimd::Scalar),
            _ => Err("Requested x86 SIMD mode on non-x86 architecture".to_string()),
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn run_knn_rows(
    simd: ActiveSimd,
    tnf_q14: &[i16],
    inv_len: &[f32],
    abd_mean: &[f32],
    abd_var: &[f32],
    params: &Mb2GraphParams,
    row_start: u32,
    row_end: u32,
    out_nbr: &mut [u32],
    out_score: &mut [u32],
    out_ptnf: &mut [u16],
    out_deg: &mut [u32],
    out_best_tnf: &mut [u16],
) {
    let mean_ptr = if abd_mean.is_empty() {
        std::ptr::null()
    } else {
        abd_mean.as_ptr()
    };
    let var_ptr = if abd_var.is_empty() {
        std::ptr::null()
    } else {
        abd_var.as_ptr()
    };
    unsafe {
        match simd {
            ActiveSimd::Scalar => mb2_knn_rows_scalar(
                tnf_q14.as_ptr(),
                inv_len.as_ptr(),
                mean_ptr,
                var_ptr,
                params as *const Mb2GraphParams,
                row_start,
                row_end,
                out_nbr.as_mut_ptr(),
                out_score.as_mut_ptr(),
                out_ptnf.as_mut_ptr(),
                out_deg.as_mut_ptr(),
                out_best_tnf.as_mut_ptr(),
            ),
            ActiveSimd::Avx2 => mb2_knn_rows_avx2(
                tnf_q14.as_ptr(),
                inv_len.as_ptr(),
                mean_ptr,
                var_ptr,
                params as *const Mb2GraphParams,
                row_start,
                row_end,
                out_nbr.as_mut_ptr(),
                out_score.as_mut_ptr(),
                out_ptnf.as_mut_ptr(),
                out_deg.as_mut_ptr(),
                out_best_tnf.as_mut_ptr(),
            ),
            ActiveSimd::Avx512 => mb2_knn_rows_avx512(
                tnf_q14.as_ptr(),
                inv_len.as_ptr(),
                mean_ptr,
                var_ptr,
                params as *const Mb2GraphParams,
                row_start,
                row_end,
                out_nbr.as_mut_ptr(),
                out_score.as_mut_ptr(),
                out_ptnf.as_mut_ptr(),
                out_deg.as_mut_ptr(),
                out_best_tnf.as_mut_ptr(),
            ),
        }
    }
}
