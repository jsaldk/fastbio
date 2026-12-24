//! Runtime CPUID dispatch for C11 AVX-512 / AVX2 / scalar FP64 phylogenetic kernels.

use crate::cli::SimdOverride;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimdLevel {
    Scalar,
    Avx2,
    Avx512,
}

impl SimdLevel {
    pub fn name(self) -> &'static str {
        match self {
            SimdLevel::Scalar => "scalar",
            SimdLevel::Avx2 => "AVX2",
            SimdLevel::Avx512 => "AVX-512",
        }
    }
}

pub fn detect_simd(override_mode: SimdOverride) -> SimdLevel {
    match override_mode {
        SimdOverride::Scalar => SimdLevel::Scalar,
        SimdOverride::Avx2 => {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            {
                if std::arch::is_x86_feature_detected!("avx2")
                    && std::arch::is_x86_feature_detected!("fma")
                {
                    return SimdLevel::Avx2;
                }
            }
            SimdLevel::Scalar
        }
        SimdOverride::Avx512 => {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            {
                if std::arch::is_x86_feature_detected!("avx512f")
                    && std::arch::is_x86_feature_detected!("avx512dq")
                    && std::arch::is_x86_feature_detected!("avx512vl")
                {
                    return SimdLevel::Avx512;
                }
            }
            detect_simd(SimdOverride::Avx2)
        }
        SimdOverride::Auto => {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            {
                if std::arch::is_x86_feature_detected!("avx512f")
                    && std::arch::is_x86_feature_detected!("avx512dq")
                    && std::arch::is_x86_feature_detected!("avx512vl")
                {
                    return SimdLevel::Avx512;
                }
                if std::arch::is_x86_feature_detected!("avx2")
                    && std::arch::is_x86_feature_detected!("fma")
                {
                    return SimdLevel::Avx2;
                }
            }
            SimdLevel::Scalar
        }
    }
}

extern "C" {
    fn raxml_exact_log_c(x: f64) -> f64;
    fn raxml_exact_exp_c(x: f64) -> f64;

    fn raxml_clv_tt_dna4_scalar(
        r: i32,
        p_start: i32,
        p_end: i32,
        stride: i32,
        tip_l: *const u8,
        tip_r: *const u8,
        tbl_l: *const f64,
        tbl_r: *const f64,
        out_clv: *mut f64,
        out_scale: *mut i32,
    );
    fn raxml_clv_tt_dna4_avx2(
        r: i32,
        p_start: i32,
        p_end: i32,
        stride: i32,
        tip_l: *const u8,
        tip_r: *const u8,
        tbl_l: *const f64,
        tbl_r: *const f64,
        out_clv: *mut f64,
        out_scale: *mut i32,
    );
    fn raxml_clv_tt_dna4_avx512(
        r: i32,
        p_start: i32,
        p_end: i32,
        stride: i32,
        tip_l: *const u8,
        tip_r: *const u8,
        tbl_l: *const f64,
        tbl_r: *const f64,
        out_clv: *mut f64,
        out_scale: *mut i32,
    );

    fn raxml_clv_ti_dna4_scalar(
        r: i32,
        p_start: i32,
        p_end: i32,
        stride: i32,
        tip_l: *const u8,
        tbl_l: *const f64,
        clv_r: *const f64,
        sc_r: *const i32,
        pr: *const f64,
        out_clv: *mut f64,
        out_scale: *mut i32,
    );
    fn raxml_clv_ti_dna4_avx2(
        r: i32,
        p_start: i32,
        p_end: i32,
        stride: i32,
        tip_l: *const u8,
        tbl_l: *const f64,
        clv_r: *const f64,
        sc_r: *const i32,
        pr: *const f64,
        out_clv: *mut f64,
        out_scale: *mut i32,
    );
    fn raxml_clv_ti_dna4_avx512(
        r: i32,
        p_start: i32,
        p_end: i32,
        stride: i32,
        tip_l: *const u8,
        tbl_l: *const f64,
        clv_r: *const f64,
        sc_r: *const i32,
        pr: *const f64,
        out_clv: *mut f64,
        out_scale: *mut i32,
    );

    fn raxml_clv_ii_dna4_scalar(
        r: i32,
        p_start: i32,
        p_end: i32,
        stride: i32,
        clv_l: *const f64,
        sc_l: *const i32,
        pl: *const f64,
        clv_r: *const f64,
        sc_r: *const i32,
        pr: *const f64,
        out_clv: *mut f64,
        out_scale: *mut i32,
    );
    fn raxml_clv_ii_dna4_avx2(
        r: i32,
        p_start: i32,
        p_end: i32,
        stride: i32,
        clv_l: *const f64,
        sc_l: *const i32,
        pl: *const f64,
        clv_r: *const f64,
        sc_r: *const i32,
        pr: *const f64,
        out_clv: *mut f64,
        out_scale: *mut i32,
    );
    fn raxml_clv_ii_dna4_avx512(
        r: i32,
        p_start: i32,
        p_end: i32,
        stride: i32,
        clv_l: *const f64,
        sc_l: *const i32,
        pl: *const f64,
        clv_r: *const f64,
        sc_r: *const i32,
        pr: *const f64,
        out_clv: *mut f64,
        out_scale: *mut i32,
    );

    fn raxml_clv_tt_aa20_scalar(
        r: i32,
        p_start: i32,
        p_end: i32,
        stride: i32,
        tip_l: *const u8,
        tip_r: *const u8,
        tbl_l: *const f64,
        tbl_r: *const f64,
        out_clv: *mut f64,
        out_scale: *mut i32,
    );
    fn raxml_clv_tt_aa20_avx2(
        r: i32,
        p_start: i32,
        p_end: i32,
        stride: i32,
        tip_l: *const u8,
        tip_r: *const u8,
        tbl_l: *const f64,
        tbl_r: *const f64,
        out_clv: *mut f64,
        out_scale: *mut i32,
    );
    fn raxml_clv_tt_aa20_avx512(
        r: i32,
        p_start: i32,
        p_end: i32,
        stride: i32,
        tip_l: *const u8,
        tip_r: *const u8,
        tbl_l: *const f64,
        tbl_r: *const f64,
        out_clv: *mut f64,
        out_scale: *mut i32,
    );

    fn raxml_clv_ti_aa20_scalar(
        r: i32,
        p_start: i32,
        p_end: i32,
        stride: i32,
        tip_l: *const u8,
        tbl_l: *const f64,
        clv_r: *const f64,
        sc_r: *const i32,
        pr: *const f64,
        out_clv: *mut f64,
        out_scale: *mut i32,
    );
    fn raxml_clv_ti_aa20_avx2(
        r: i32,
        p_start: i32,
        p_end: i32,
        stride: i32,
        tip_l: *const u8,
        tbl_l: *const f64,
        clv_r: *const f64,
        sc_r: *const i32,
        pr: *const f64,
        out_clv: *mut f64,
        out_scale: *mut i32,
    );
    fn raxml_clv_ti_aa20_avx512(
        r: i32,
        p_start: i32,
        p_end: i32,
        stride: i32,
        tip_l: *const u8,
        tbl_l: *const f64,
        clv_r: *const f64,
        sc_r: *const i32,
        pr: *const f64,
        out_clv: *mut f64,
        out_scale: *mut i32,
    );

    fn raxml_clv_ii_aa20_scalar(
        r: i32,
        p_start: i32,
        p_end: i32,
        stride: i32,
        clv_l: *const f64,
        sc_l: *const i32,
        pl: *const f64,
        clv_r: *const f64,
        sc_r: *const i32,
        pr: *const f64,
        out_clv: *mut f64,
        out_scale: *mut i32,
    );
    fn raxml_clv_ii_aa20_avx2(
        r: i32,
        p_start: i32,
        p_end: i32,
        stride: i32,
        clv_l: *const f64,
        sc_l: *const i32,
        pl: *const f64,
        clv_r: *const f64,
        sc_r: *const i32,
        pr: *const f64,
        out_clv: *mut f64,
        out_scale: *mut i32,
    );
    fn raxml_clv_ii_aa20_avx512(
        r: i32,
        p_start: i32,
        p_end: i32,
        stride: i32,
        clv_l: *const f64,
        sc_l: *const i32,
        pl: *const f64,
        clv_r: *const f64,
        sc_r: *const i32,
        pr: *const f64,
        out_clv: *mut f64,
        out_scale: *mut i32,
    );

    fn raxml_spec_ti_scalar(
        s: i32,
        r: i32,
        p_start: i32,
        p_end: i32,
        stride: i32,
        tip_l: *const u8,
        w_tip: *const f64,
        clv_r: *const f64,
        sc_r: *const i32,
        w_mat: *const f64,
        out_z: *mut f64,
        out_scale: *mut i32,
    );
    fn raxml_spec_ti_avx2(
        s: i32,
        r: i32,
        p_start: i32,
        p_end: i32,
        stride: i32,
        tip_l: *const u8,
        w_tip: *const f64,
        clv_r: *const f64,
        sc_r: *const i32,
        w_mat: *const f64,
        out_z: *mut f64,
        out_scale: *mut i32,
    );
    fn raxml_spec_ti_avx512(
        s: i32,
        r: i32,
        p_start: i32,
        p_end: i32,
        stride: i32,
        tip_l: *const u8,
        w_tip: *const f64,
        clv_r: *const f64,
        sc_r: *const i32,
        w_mat: *const f64,
        out_z: *mut f64,
        out_scale: *mut i32,
    );

    fn raxml_spec_ii_scalar(
        s: i32,
        r: i32,
        p_start: i32,
        p_end: i32,
        stride: i32,
        clv_l: *const f64,
        sc_l: *const i32,
        clv_r: *const f64,
        sc_r: *const i32,
        w_mat: *const f64,
        out_z: *mut f64,
        out_scale: *mut i32,
    );
    fn raxml_spec_ii_avx2(
        s: i32,
        r: i32,
        p_start: i32,
        p_end: i32,
        stride: i32,
        clv_l: *const f64,
        sc_l: *const i32,
        clv_r: *const f64,
        sc_r: *const i32,
        w_mat: *const f64,
        out_z: *mut f64,
        out_scale: *mut i32,
    );
    fn raxml_spec_ii_avx512(
        s: i32,
        r: i32,
        p_start: i32,
        p_end: i32,
        stride: i32,
        clv_l: *const f64,
        sc_l: *const i32,
        clv_r: *const f64,
        sc_r: *const i32,
        w_mat: *const f64,
        out_z: *mut f64,
        out_scale: *mut i32,
    );

    fn raxml_spec_eval_scalar(
        s: i32,
        r: i32,
        p_start: i32,
        p_end: i32,
        stride: i32,
        z_buf: *const f64,
        sc_tot: *const i32,
        weights: *const f64,
        invar_pi: *const f64,
        pinv: f64,
        e0: *const f64,
        e1: *const f64,
        e2: *const f64,
        compute_derivs: i32,
        chunk_lnl: *mut f64,
        chunk_dl: *mut f64,
        chunk_d2l: *mut f64,
    );
    fn raxml_spec_eval_avx2(
        s: i32,
        r: i32,
        p_start: i32,
        p_end: i32,
        stride: i32,
        z_buf: *const f64,
        sc_tot: *const i32,
        weights: *const f64,
        invar_pi: *const f64,
        pinv: f64,
        e0: *const f64,
        e1: *const f64,
        e2: *const f64,
        compute_derivs: i32,
        chunk_lnl: *mut f64,
        chunk_dl: *mut f64,
        chunk_d2l: *mut f64,
    );
    fn raxml_spec_eval_avx512(
        s: i32,
        r: i32,
        p_start: i32,
        p_end: i32,
        stride: i32,
        z_buf: *const f64,
        sc_tot: *const i32,
        weights: *const f64,
        invar_pi: *const f64,
        pinv: f64,
        e0: *const f64,
        e1: *const f64,
        e2: *const f64,
        compute_derivs: i32,
        chunk_lnl: *mut f64,
        chunk_dl: *mut f64,
        chunk_d2l: *mut f64,
    );

    fn raxml_build_qs_tip_scalar(
        s: i32,
        r: i32,
        p_start: i32,
        p_end: i32,
        stride: i32,
        tip_s: *const u8,
        tbl_s: *const f64,
        pi: *const f64,
        out_qs: *mut f64,
        out_sc_s: *mut i32,
    );
    fn raxml_build_qs_inn_scalar(
        s: i32,
        r: i32,
        p_start: i32,
        p_end: i32,
        stride: i32,
        clv_s: *const f64,
        sc_s: *const i32,
        ps: *const f64,
        pi: *const f64,
        out_qs: *mut f64,
        out_sc_s: *mut i32,
    );
    fn raxml_build_qs_inn_avx2(
        s: i32,
        r: i32,
        p_start: i32,
        p_end: i32,
        stride: i32,
        clv_s: *const f64,
        sc_s: *const i32,
        ps: *const f64,
        pi: *const f64,
        out_qs: *mut f64,
        out_sc_s: *mut i32,
    );
    fn raxml_build_qs_inn_avx512(
        s: i32,
        r: i32,
        p_start: i32,
        p_end: i32,
        stride: i32,
        clv_s: *const f64,
        sc_s: *const i32,
        ps: *const f64,
        pi: *const f64,
        out_qs: *mut f64,
        out_sc_s: *mut i32,
    );

    fn raxml_spr_screen_scalar(
        s: i32,
        r: i32,
        p_start: i32,
        p_end: i32,
        stride: i32,
        is_tip_a: i32,
        tip_a: *const u8,
        clv_a: *const f64,
        sc_a: *const i32,
        is_tip_b: i32,
        tip_b: *const u8,
        clv_b: *const f64,
        sc_b: *const i32,
        p_half: *const f64,
        tbl_half: *const f64,
        qs_buf: *const f64,
        sc_s: *const i32,
        weights: *const f64,
        invar_pi: *const f64,
        pinv: f64,
        chunk_lnl: *mut f64,
    );
    fn raxml_spr_screen_avx2(
        s: i32,
        r: i32,
        p_start: i32,
        p_end: i32,
        stride: i32,
        is_tip_a: i32,
        tip_a: *const u8,
        clv_a: *const f64,
        sc_a: *const i32,
        is_tip_b: i32,
        tip_b: *const u8,
        clv_b: *const f64,
        sc_b: *const i32,
        p_half: *const f64,
        tbl_half: *const f64,
        qs_buf: *const f64,
        sc_s: *const i32,
        weights: *const f64,
        invar_pi: *const f64,
        pinv: f64,
        chunk_lnl: *mut f64,
    );
    fn raxml_spr_screen_avx512(
        s: i32,
        r: i32,
        p_start: i32,
        p_end: i32,
        stride: i32,
        is_tip_a: i32,
        tip_a: *const u8,
        clv_a: *const f64,
        sc_a: *const i32,
        is_tip_b: i32,
        tip_b: *const u8,
        clv_b: *const f64,
        sc_b: *const i32,
        p_half: *const f64,
        tbl_half: *const f64,
        qs_buf: *const f64,
        sc_s: *const i32,
        weights: *const f64,
        invar_pi: *const f64,
        pinv: f64,
        chunk_lnl: *mut f64,
    );
}

#[inline]
pub fn exact_log(x: f64) -> f64 {
    unsafe { raxml_exact_log_c(x) }
}

#[inline]
pub fn exact_exp(x: f64) -> f64 {
    unsafe { raxml_exact_exp_c(x) }
}

#[allow(clippy::too_many_arguments)]
pub fn clv_tt(
    simd: SimdLevel,
    s: usize,
    r: usize,
    p_start: usize,
    p_end: usize,
    stride: usize,
    tip_l: &[u8],
    tip_r: &[u8],
    tbl_l: &[f64],
    tbl_r: &[f64],
    out_clv: &mut [f64],
    out_scale: &mut [i32],
) {
    unsafe {
        match (s, simd) {
            (4, SimdLevel::Avx512) => raxml_clv_tt_dna4_avx512(
                r as i32,
                p_start as i32,
                p_end as i32,
                stride as i32,
                tip_l.as_ptr(),
                tip_r.as_ptr(),
                tbl_l.as_ptr(),
                tbl_r.as_ptr(),
                out_clv.as_mut_ptr(),
                out_scale.as_mut_ptr(),
            ),
            (4, SimdLevel::Avx2) => raxml_clv_tt_dna4_avx2(
                r as i32,
                p_start as i32,
                p_end as i32,
                stride as i32,
                tip_l.as_ptr(),
                tip_r.as_ptr(),
                tbl_l.as_ptr(),
                tbl_r.as_ptr(),
                out_clv.as_mut_ptr(),
                out_scale.as_mut_ptr(),
            ),
            (4, SimdLevel::Scalar) => raxml_clv_tt_dna4_scalar(
                r as i32,
                p_start as i32,
                p_end as i32,
                stride as i32,
                tip_l.as_ptr(),
                tip_r.as_ptr(),
                tbl_l.as_ptr(),
                tbl_r.as_ptr(),
                out_clv.as_mut_ptr(),
                out_scale.as_mut_ptr(),
            ),
            (20, SimdLevel::Avx512) => raxml_clv_tt_aa20_avx512(
                r as i32,
                p_start as i32,
                p_end as i32,
                stride as i32,
                tip_l.as_ptr(),
                tip_r.as_ptr(),
                tbl_l.as_ptr(),
                tbl_r.as_ptr(),
                out_clv.as_mut_ptr(),
                out_scale.as_mut_ptr(),
            ),
            (20, SimdLevel::Avx2) => raxml_clv_tt_aa20_avx2(
                r as i32,
                p_start as i32,
                p_end as i32,
                stride as i32,
                tip_l.as_ptr(),
                tip_r.as_ptr(),
                tbl_l.as_ptr(),
                tbl_r.as_ptr(),
                out_clv.as_mut_ptr(),
                out_scale.as_mut_ptr(),
            ),
            _ => raxml_clv_tt_aa20_scalar(
                r as i32,
                p_start as i32,
                p_end as i32,
                stride as i32,
                tip_l.as_ptr(),
                tip_r.as_ptr(),
                tbl_l.as_ptr(),
                tbl_r.as_ptr(),
                out_clv.as_mut_ptr(),
                out_scale.as_mut_ptr(),
            ),
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn clv_ti(
    simd: SimdLevel,
    s: usize,
    r: usize,
    p_start: usize,
    p_end: usize,
    stride: usize,
    tip_l: &[u8],
    tbl_l: &[f64],
    clv_r: &[f64],
    sc_r: &[i32],
    pr: &[f64],
    out_clv: &mut [f64],
    out_scale: &mut [i32],
) {
    unsafe {
        match (s, simd) {
            (4, SimdLevel::Avx512) => raxml_clv_ti_dna4_avx512(
                r as i32,
                p_start as i32,
                p_end as i32,
                stride as i32,
                tip_l.as_ptr(),
                tbl_l.as_ptr(),
                clv_r.as_ptr(),
                sc_r.as_ptr(),
                pr.as_ptr(),
                out_clv.as_mut_ptr(),
                out_scale.as_mut_ptr(),
            ),
            (4, SimdLevel::Avx2) => raxml_clv_ti_dna4_avx2(
                r as i32,
                p_start as i32,
                p_end as i32,
                stride as i32,
                tip_l.as_ptr(),
                tbl_l.as_ptr(),
                clv_r.as_ptr(),
                sc_r.as_ptr(),
                pr.as_ptr(),
                out_clv.as_mut_ptr(),
                out_scale.as_mut_ptr(),
            ),
            (4, SimdLevel::Scalar) => raxml_clv_ti_dna4_scalar(
                r as i32,
                p_start as i32,
                p_end as i32,
                stride as i32,
                tip_l.as_ptr(),
                tbl_l.as_ptr(),
                clv_r.as_ptr(),
                sc_r.as_ptr(),
                pr.as_ptr(),
                out_clv.as_mut_ptr(),
                out_scale.as_mut_ptr(),
            ),
            (20, SimdLevel::Avx512) => raxml_clv_ti_aa20_avx512(
                r as i32,
                p_start as i32,
                p_end as i32,
                stride as i32,
                tip_l.as_ptr(),
                tbl_l.as_ptr(),
                clv_r.as_ptr(),
                sc_r.as_ptr(),
                pr.as_ptr(),
                out_clv.as_mut_ptr(),
                out_scale.as_mut_ptr(),
            ),
            (20, SimdLevel::Avx2) => raxml_clv_ti_aa20_avx2(
                r as i32,
                p_start as i32,
                p_end as i32,
                stride as i32,
                tip_l.as_ptr(),
                tbl_l.as_ptr(),
                clv_r.as_ptr(),
                sc_r.as_ptr(),
                pr.as_ptr(),
                out_clv.as_mut_ptr(),
                out_scale.as_mut_ptr(),
            ),
            _ => raxml_clv_ti_aa20_scalar(
                r as i32,
                p_start as i32,
                p_end as i32,
                stride as i32,
                tip_l.as_ptr(),
                tbl_l.as_ptr(),
                clv_r.as_ptr(),
                sc_r.as_ptr(),
                pr.as_ptr(),
                out_clv.as_mut_ptr(),
                out_scale.as_mut_ptr(),
            ),
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn clv_ii(
    simd: SimdLevel,
    s: usize,
    r: usize,
    p_start: usize,
    p_end: usize,
    stride: usize,
    clv_l: &[f64],
    sc_l: &[i32],
    pl: &[f64],
    clv_r: &[f64],
    sc_r: &[i32],
    pr: &[f64],
    out_clv: &mut [f64],
    out_scale: &mut [i32],
) {
    unsafe {
        match (s, simd) {
            (4, SimdLevel::Avx512) => raxml_clv_ii_dna4_avx512(
                r as i32,
                p_start as i32,
                p_end as i32,
                stride as i32,
                clv_l.as_ptr(),
                sc_l.as_ptr(),
                pl.as_ptr(),
                clv_r.as_ptr(),
                sc_r.as_ptr(),
                pr.as_ptr(),
                out_clv.as_mut_ptr(),
                out_scale.as_mut_ptr(),
            ),
            (4, SimdLevel::Avx2) => raxml_clv_ii_dna4_avx2(
                r as i32,
                p_start as i32,
                p_end as i32,
                stride as i32,
                clv_l.as_ptr(),
                sc_l.as_ptr(),
                pl.as_ptr(),
                clv_r.as_ptr(),
                sc_r.as_ptr(),
                pr.as_ptr(),
                out_clv.as_mut_ptr(),
                out_scale.as_mut_ptr(),
            ),
            (4, SimdLevel::Scalar) => raxml_clv_ii_dna4_scalar(
                r as i32,
                p_start as i32,
                p_end as i32,
                stride as i32,
                clv_l.as_ptr(),
                sc_l.as_ptr(),
                pl.as_ptr(),
                clv_r.as_ptr(),
                sc_r.as_ptr(),
                pr.as_ptr(),
                out_clv.as_mut_ptr(),
                out_scale.as_mut_ptr(),
            ),
            (20, SimdLevel::Avx512) => raxml_clv_ii_aa20_avx512(
                r as i32,
                p_start as i32,
                p_end as i32,
                stride as i32,
                clv_l.as_ptr(),
                sc_l.as_ptr(),
                pl.as_ptr(),
                clv_r.as_ptr(),
                sc_r.as_ptr(),
                pr.as_ptr(),
                out_clv.as_mut_ptr(),
                out_scale.as_mut_ptr(),
            ),
            (20, SimdLevel::Avx2) => raxml_clv_ii_aa20_avx2(
                r as i32,
                p_start as i32,
                p_end as i32,
                stride as i32,
                clv_l.as_ptr(),
                sc_l.as_ptr(),
                pl.as_ptr(),
                clv_r.as_ptr(),
                sc_r.as_ptr(),
                pr.as_ptr(),
                out_clv.as_mut_ptr(),
                out_scale.as_mut_ptr(),
            ),
            _ => raxml_clv_ii_aa20_scalar(
                r as i32,
                p_start as i32,
                p_end as i32,
                stride as i32,
                clv_l.as_ptr(),
                sc_l.as_ptr(),
                pl.as_ptr(),
                clv_r.as_ptr(),
                sc_r.as_ptr(),
                pr.as_ptr(),
                out_clv.as_mut_ptr(),
                out_scale.as_mut_ptr(),
            ),
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn spec_ti(
    simd: SimdLevel,
    s: usize,
    r: usize,
    p_start: usize,
    p_end: usize,
    stride: usize,
    tip_l: &[u8],
    w_tip: &[f64],
    clv_r: &[f64],
    sc_r: &[i32],
    w_mat: &[f64],
    out_z: &mut [f64],
    out_scale: &mut [i32],
) {
    unsafe {
        match simd {
            SimdLevel::Avx512 => raxml_spec_ti_avx512(
                s as i32,
                r as i32,
                p_start as i32,
                p_end as i32,
                stride as i32,
                tip_l.as_ptr(),
                w_tip.as_ptr(),
                clv_r.as_ptr(),
                sc_r.as_ptr(),
                w_mat.as_ptr(),
                out_z.as_mut_ptr(),
                out_scale.as_mut_ptr(),
            ),
            SimdLevel::Avx2 => raxml_spec_ti_avx2(
                s as i32,
                r as i32,
                p_start as i32,
                p_end as i32,
                stride as i32,
                tip_l.as_ptr(),
                w_tip.as_ptr(),
                clv_r.as_ptr(),
                sc_r.as_ptr(),
                w_mat.as_ptr(),
                out_z.as_mut_ptr(),
                out_scale.as_mut_ptr(),
            ),
            SimdLevel::Scalar => raxml_spec_ti_scalar(
                s as i32,
                r as i32,
                p_start as i32,
                p_end as i32,
                stride as i32,
                tip_l.as_ptr(),
                w_tip.as_ptr(),
                clv_r.as_ptr(),
                sc_r.as_ptr(),
                w_mat.as_ptr(),
                out_z.as_mut_ptr(),
                out_scale.as_mut_ptr(),
            ),
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn spec_ii(
    simd: SimdLevel,
    s: usize,
    r: usize,
    p_start: usize,
    p_end: usize,
    stride: usize,
    clv_l: &[f64],
    sc_l: &[i32],
    clv_r: &[f64],
    sc_r: &[i32],
    w_mat: &[f64],
    out_z: &mut [f64],
    out_scale: &mut [i32],
) {
    unsafe {
        match simd {
            SimdLevel::Avx512 => raxml_spec_ii_avx512(
                s as i32,
                r as i32,
                p_start as i32,
                p_end as i32,
                stride as i32,
                clv_l.as_ptr(),
                sc_l.as_ptr(),
                clv_r.as_ptr(),
                sc_r.as_ptr(),
                w_mat.as_ptr(),
                out_z.as_mut_ptr(),
                out_scale.as_mut_ptr(),
            ),
            SimdLevel::Avx2 => raxml_spec_ii_avx2(
                s as i32,
                r as i32,
                p_start as i32,
                p_end as i32,
                stride as i32,
                clv_l.as_ptr(),
                sc_l.as_ptr(),
                clv_r.as_ptr(),
                sc_r.as_ptr(),
                w_mat.as_ptr(),
                out_z.as_mut_ptr(),
                out_scale.as_mut_ptr(),
            ),
            SimdLevel::Scalar => raxml_spec_ii_scalar(
                s as i32,
                r as i32,
                p_start as i32,
                p_end as i32,
                stride as i32,
                clv_l.as_ptr(),
                sc_l.as_ptr(),
                clv_r.as_ptr(),
                sc_r.as_ptr(),
                w_mat.as_ptr(),
                out_z.as_mut_ptr(),
                out_scale.as_mut_ptr(),
            ),
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn spec_eval(
    simd: SimdLevel,
    s: usize,
    r: usize,
    p_start: usize,
    p_end: usize,
    stride: usize,
    z_buf: &[f64],
    sc_tot: &[i32],
    weights: &[f64],
    invar_pi: &[f64],
    pinv: f64,
    e0: &[f64],
    e1: &[f64],
    e2: &[f64],
    compute_derivs: bool,
    chunk_lnl: &mut [f64],
    chunk_dl: &mut [f64],
    chunk_d2l: &mut [f64],
) {
    let cd = if compute_derivs { 1 } else { 0 };
    unsafe {
        match simd {
            SimdLevel::Avx512 => raxml_spec_eval_avx512(
                s as i32,
                r as i32,
                p_start as i32,
                p_end as i32,
                stride as i32,
                z_buf.as_ptr(),
                sc_tot.as_ptr(),
                weights.as_ptr(),
                invar_pi.as_ptr(),
                pinv,
                e0.as_ptr(),
                e1.as_ptr(),
                e2.as_ptr(),
                cd,
                chunk_lnl.as_mut_ptr(),
                chunk_dl.as_mut_ptr(),
                chunk_d2l.as_mut_ptr(),
            ),
            SimdLevel::Avx2 => raxml_spec_eval_avx2(
                s as i32,
                r as i32,
                p_start as i32,
                p_end as i32,
                stride as i32,
                z_buf.as_ptr(),
                sc_tot.as_ptr(),
                weights.as_ptr(),
                invar_pi.as_ptr(),
                pinv,
                e0.as_ptr(),
                e1.as_ptr(),
                e2.as_ptr(),
                cd,
                chunk_lnl.as_mut_ptr(),
                chunk_dl.as_mut_ptr(),
                chunk_d2l.as_mut_ptr(),
            ),
            SimdLevel::Scalar => raxml_spec_eval_scalar(
                s as i32,
                r as i32,
                p_start as i32,
                p_end as i32,
                stride as i32,
                z_buf.as_ptr(),
                sc_tot.as_ptr(),
                weights.as_ptr(),
                invar_pi.as_ptr(),
                pinv,
                e0.as_ptr(),
                e1.as_ptr(),
                e2.as_ptr(),
                cd,
                chunk_lnl.as_mut_ptr(),
                chunk_dl.as_mut_ptr(),
                chunk_d2l.as_mut_ptr(),
            ),
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn build_qs_tip(
    s: usize,
    r: usize,
    p_start: usize,
    p_end: usize,
    stride: usize,
    tip_s: &[u8],
    tbl_s: &[f64],
    pi: &[f64],
    out_qs: &mut [f64],
    out_sc_s: &mut [i32],
) {
    unsafe {
        raxml_build_qs_tip_scalar(
            s as i32,
            r as i32,
            p_start as i32,
            p_end as i32,
            stride as i32,
            tip_s.as_ptr(),
            tbl_s.as_ptr(),
            pi.as_ptr(),
            out_qs.as_mut_ptr(),
            out_sc_s.as_mut_ptr(),
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub fn build_qs_inn(
    simd: SimdLevel,
    s: usize,
    r: usize,
    p_start: usize,
    p_end: usize,
    stride: usize,
    clv_s: &[f64],
    sc_s: &[i32],
    ps: &[f64],
    pi: &[f64],
    out_qs: &mut [f64],
    out_sc_s: &mut [i32],
) {
    unsafe {
        match simd {
            SimdLevel::Avx512 => raxml_build_qs_inn_avx512(
                s as i32,
                r as i32,
                p_start as i32,
                p_end as i32,
                stride as i32,
                clv_s.as_ptr(),
                sc_s.as_ptr(),
                ps.as_ptr(),
                pi.as_ptr(),
                out_qs.as_mut_ptr(),
                out_sc_s.as_mut_ptr(),
            ),
            SimdLevel::Avx2 => raxml_build_qs_inn_avx2(
                s as i32,
                r as i32,
                p_start as i32,
                p_end as i32,
                stride as i32,
                clv_s.as_ptr(),
                sc_s.as_ptr(),
                ps.as_ptr(),
                pi.as_ptr(),
                out_qs.as_mut_ptr(),
                out_sc_s.as_mut_ptr(),
            ),
            SimdLevel::Scalar => raxml_build_qs_inn_scalar(
                s as i32,
                r as i32,
                p_start as i32,
                p_end as i32,
                stride as i32,
                clv_s.as_ptr(),
                sc_s.as_ptr(),
                ps.as_ptr(),
                pi.as_ptr(),
                out_qs.as_mut_ptr(),
                out_sc_s.as_mut_ptr(),
            ),
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn spr_screen(
    simd: SimdLevel,
    s: usize,
    r: usize,
    p_start: usize,
    p_end: usize,
    stride: usize,
    is_tip_a: bool,
    tip_a: &[u8],
    clv_a: &[f64],
    sc_a: &[i32],
    is_tip_b: bool,
    tip_b: &[u8],
    clv_b: &[f64],
    sc_b: &[i32],
    p_half: &[f64],
    tbl_half: &[f64],
    qs_buf: &[f64],
    sc_s: &[i32],
    weights: &[f64],
    invar_pi: &[f64],
    pinv: f64,
    chunk_lnl: &mut [f64],
) {
    let ta = if is_tip_a { 1 } else { 0 };
    let tb = if is_tip_b { 1 } else { 0 };
    unsafe {
        match simd {
            SimdLevel::Avx512 => raxml_spr_screen_avx512(
                s as i32,
                r as i32,
                p_start as i32,
                p_end as i32,
                stride as i32,
                ta,
                tip_a.as_ptr(),
                clv_a.as_ptr(),
                sc_a.as_ptr(),
                tb,
                tip_b.as_ptr(),
                clv_b.as_ptr(),
                sc_b.as_ptr(),
                p_half.as_ptr(),
                tbl_half.as_ptr(),
                qs_buf.as_ptr(),
                sc_s.as_ptr(),
                weights.as_ptr(),
                invar_pi.as_ptr(),
                pinv,
                chunk_lnl.as_mut_ptr(),
            ),
            SimdLevel::Avx2 => raxml_spr_screen_avx2(
                s as i32,
                r as i32,
                p_start as i32,
                p_end as i32,
                stride as i32,
                ta,
                tip_a.as_ptr(),
                clv_a.as_ptr(),
                sc_a.as_ptr(),
                tb,
                tip_b.as_ptr(),
                clv_b.as_ptr(),
                sc_b.as_ptr(),
                p_half.as_ptr(),
                tbl_half.as_ptr(),
                qs_buf.as_ptr(),
                sc_s.as_ptr(),
                weights.as_ptr(),
                invar_pi.as_ptr(),
                pinv,
                chunk_lnl.as_mut_ptr(),
            ),
            SimdLevel::Scalar => raxml_spr_screen_scalar(
                s as i32,
                r as i32,
                p_start as i32,
                p_end as i32,
                stride as i32,
                ta,
                tip_a.as_ptr(),
                clv_a.as_ptr(),
                sc_a.as_ptr(),
                tb,
                tip_b.as_ptr(),
                clv_b.as_ptr(),
                sc_b.as_ptr(),
                p_half.as_ptr(),
                tbl_half.as_ptr(),
                qs_buf.as_ptr(),
                sc_s.as_ptr(),
                weights.as_ptr(),
                invar_pi.as_ptr(),
                pinv,
                chunk_lnl.as_mut_ptr(),
            ),
        }
    }
}
