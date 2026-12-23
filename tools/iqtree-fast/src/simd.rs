#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimdKind {
    Avx512,
    Avx2,
    Scalar,
}

impl SimdKind {
    pub fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx512f")
                && std::is_x86_feature_detected!("avx512dq")
                && std::is_x86_feature_detected!("avx512vl")
                && std::is_x86_feature_detected!("avx2")
                && std::is_x86_feature_detected!("fma")
            {
                return SimdKind::Avx512;
            }
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                return SimdKind::Avx2;
            }
        }
        SimdKind::Scalar
    }

    pub fn name(self) -> &'static str {
        match self {
            SimdKind::Avx512 => "AVX-512",
            SimdKind::Avx2 => "AVX2+FMA",
            SimdKind::Scalar => "Scalar",
        }
    }
}

extern "C" {
    pub fn iq_prune_scalar(
        m: i32,
        k: i32,
        s_total: i32,
        s_start: i32,
        s_end: i32,
        pt_l: *const f64,
        clv_l: *const f64,
        exp_l: *const i32,
        tip_st_l: *const u8,
        tip_mk_l: *const u32,
        pt_r: *const f64,
        clv_r: *const f64,
        exp_r: *const i32,
        tip_st_r: *const u8,
        tip_mk_r: *const u32,
        clv_out: *mut f64,
        exp_out: *mut i32,
    );

    pub fn iq_prune_avx2(
        m: i32,
        k: i32,
        s_total: i32,
        s_start: i32,
        s_end: i32,
        pt_l: *const f64,
        clv_l: *const f64,
        exp_l: *const i32,
        tip_st_l: *const u8,
        tip_mk_l: *const u32,
        pt_r: *const f64,
        clv_r: *const f64,
        exp_r: *const i32,
        tip_st_r: *const u8,
        tip_mk_r: *const u32,
        clv_out: *mut f64,
        exp_out: *mut i32,
    );

    pub fn iq_prune_avx512(
        m: i32,
        k: i32,
        s_total: i32,
        s_start: i32,
        s_end: i32,
        pt_l: *const f64,
        clv_l: *const f64,
        exp_l: *const i32,
        tip_st_l: *const u8,
        tip_mk_l: *const u32,
        pt_r: *const f64,
        clv_r: *const f64,
        exp_r: *const i32,
        tip_st_r: *const u8,
        tip_mk_r: *const u32,
        clv_out: *mut f64,
        exp_out: *mut i32,
    );

    pub fn iq_branch_eval_scalar(
        m: i32,
        k: i32,
        s_total: i32,
        s_start: i32,
        s_end: i32,
        pt0: *const f64,
        pt1: *const f64,
        pt2: *const f64,
        pi: *const f64,
        cat_w: *const f64,
        p_inv: f64,
        invar_lh: *const f64,
        clv_l: *const f64,
        exp_l: *const i32,
        tip_st_l: *const u8,
        tip_mk_l: *const u32,
        clv_r: *const f64,
        exp_r: *const i32,
        tip_st_r: *const u8,
        tip_mk_r: *const u32,
        compute_derivs: i32,
        out_site_lnl: *mut f64,
        out_site_d1: *mut f64,
        out_site_d2: *mut f64,
    );

    pub fn iq_branch_eval_avx2(
        m: i32,
        k: i32,
        s_total: i32,
        s_start: i32,
        s_end: i32,
        pt0: *const f64,
        pt1: *const f64,
        pt2: *const f64,
        pi: *const f64,
        cat_w: *const f64,
        p_inv: f64,
        invar_lh: *const f64,
        clv_l: *const f64,
        exp_l: *const i32,
        tip_st_l: *const u8,
        tip_mk_l: *const u32,
        clv_r: *const f64,
        exp_r: *const i32,
        tip_st_r: *const u8,
        tip_mk_r: *const u32,
        compute_derivs: i32,
        out_site_lnl: *mut f64,
        out_site_d1: *mut f64,
        out_site_d2: *mut f64,
    );

    pub fn iq_branch_eval_avx512(
        m: i32,
        k: i32,
        s_total: i32,
        s_start: i32,
        s_end: i32,
        pt0: *const f64,
        pt1: *const f64,
        pt2: *const f64,
        pi: *const f64,
        cat_w: *const f64,
        p_inv: f64,
        invar_lh: *const f64,
        clv_l: *const f64,
        exp_l: *const i32,
        tip_st_l: *const u8,
        tip_mk_l: *const u32,
        clv_r: *const f64,
        exp_r: *const i32,
        tip_st_r: *const u8,
        tip_mk_r: *const u32,
        compute_derivs: i32,
        out_site_lnl: *mut f64,
        out_site_d1: *mut f64,
        out_site_d2: *mut f64,
    );

    pub fn iq_branch_prep_scalar(
        m: i32,
        k: i32,
        s_total: i32,
        s_start: i32,
        s_end: i32,
        pi_u: *const f64,
        uinv_t: *const f64,
        clv_l: *const f64,
        exp_l: *const i32,
        tip_st_l: *const u8,
        tip_mk_l: *const u32,
        clv_r: *const f64,
        exp_r: *const i32,
        tip_st_r: *const u8,
        tip_mk_r: *const u32,
        eigen_c: *mut f64,
        edge_exp: *mut i32,
    );

    pub fn iq_branch_prep_avx2(
        m: i32,
        k: i32,
        s_total: i32,
        s_start: i32,
        s_end: i32,
        pi_u: *const f64,
        uinv_t: *const f64,
        clv_l: *const f64,
        exp_l: *const i32,
        tip_st_l: *const u8,
        tip_mk_l: *const u32,
        clv_r: *const f64,
        exp_r: *const i32,
        tip_st_r: *const u8,
        tip_mk_r: *const u32,
        eigen_c: *mut f64,
        edge_exp: *mut i32,
    );

    pub fn iq_branch_prep_avx512(
        m: i32,
        k: i32,
        s_total: i32,
        s_start: i32,
        s_end: i32,
        pi_u: *const f64,
        uinv_t: *const f64,
        clv_l: *const f64,
        exp_l: *const i32,
        tip_st_l: *const u8,
        tip_mk_l: *const u32,
        clv_r: *const f64,
        exp_r: *const i32,
        tip_st_r: *const u8,
        tip_mk_r: *const u32,
        eigen_c: *mut f64,
        edge_exp: *mut i32,
    );

    pub fn iq_branch_eval_eigen_scalar(
        km: i32,
        s_start: i32,
        s_end: i32,
        eigen_c: *const f64,
        edge_exp: *const i32,
        e0: *const f64,
        e1: *const f64,
        e2: *const f64,
        p_inv: f64,
        invar_lh: *const f64,
        compute_derivs: i32,
        out_site_lnl: *mut f64,
        out_site_d1: *mut f64,
        out_site_d2: *mut f64,
    );

    pub fn iq_branch_eval_eigen_avx2(
        km: i32,
        s_start: i32,
        s_end: i32,
        eigen_c: *const f64,
        edge_exp: *const i32,
        e0: *const f64,
        e1: *const f64,
        e2: *const f64,
        p_inv: f64,
        invar_lh: *const f64,
        compute_derivs: i32,
        out_site_lnl: *mut f64,
        out_site_d1: *mut f64,
        out_site_d2: *mut f64,
    );

    pub fn iq_branch_eval_eigen_avx512(
        km: i32,
        s_start: i32,
        s_end: i32,
        eigen_c: *const f64,
        edge_exp: *const i32,
        e0: *const f64,
        e1: *const f64,
        e2: *const f64,
        p_inv: f64,
        invar_lh: *const f64,
        compute_derivs: i32,
        out_site_lnl: *mut f64,
        out_site_d1: *mut f64,
        out_site_d2: *mut f64,
    );
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn dispatch_prune(
    kind: SimdKind,
    m: i32,
    k: i32,
    s_total: i32,
    s_start: i32,
    s_end: i32,
    pt_l: *const f64,
    clv_l: *const f64,
    exp_l: *const i32,
    tip_st_l: *const u8,
    tip_mk_l: *const u32,
    pt_r: *const f64,
    clv_r: *const f64,
    exp_r: *const i32,
    tip_st_r: *const u8,
    tip_mk_r: *const u32,
    clv_out: *mut f64,
    exp_out: *mut i32,
) {
    match kind {
        SimdKind::Avx512 => iq_prune_avx512(
            m, k, s_total, s_start, s_end, pt_l, clv_l, exp_l, tip_st_l, tip_mk_l, pt_r, clv_r,
            exp_r, tip_st_r, tip_mk_r, clv_out, exp_out,
        ),
        SimdKind::Avx2 => iq_prune_avx2(
            m, k, s_total, s_start, s_end, pt_l, clv_l, exp_l, tip_st_l, tip_mk_l, pt_r, clv_r,
            exp_r, tip_st_r, tip_mk_r, clv_out, exp_out,
        ),
        SimdKind::Scalar => iq_prune_scalar(
            m, k, s_total, s_start, s_end, pt_l, clv_l, exp_l, tip_st_l, tip_mk_l, pt_r, clv_r,
            exp_r, tip_st_r, tip_mk_r, clv_out, exp_out,
        ),
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn dispatch_branch_eval(
    kind: SimdKind,
    m: i32,
    k: i32,
    s_total: i32,
    s_start: i32,
    s_end: i32,
    pt0: *const f64,
    pt1: *const f64,
    pt2: *const f64,
    pi: *const f64,
    cat_w: *const f64,
    p_inv: f64,
    invar_lh: *const f64,
    clv_l: *const f64,
    exp_l: *const i32,
    tip_st_l: *const u8,
    tip_mk_l: *const u32,
    clv_r: *const f64,
    exp_r: *const i32,
    tip_st_r: *const u8,
    tip_mk_r: *const u32,
    compute_derivs: i32,
    out_site_lnl: *mut f64,
    out_site_d1: *mut f64,
    out_site_d2: *mut f64,
) {
    match kind {
        SimdKind::Avx512 => iq_branch_eval_avx512(
            m,
            k,
            s_total,
            s_start,
            s_end,
            pt0,
            pt1,
            pt2,
            pi,
            cat_w,
            p_inv,
            invar_lh,
            clv_l,
            exp_l,
            tip_st_l,
            tip_mk_l,
            clv_r,
            exp_r,
            tip_st_r,
            tip_mk_r,
            compute_derivs,
            out_site_lnl,
            out_site_d1,
            out_site_d2,
        ),
        SimdKind::Avx2 => iq_branch_eval_avx2(
            m,
            k,
            s_total,
            s_start,
            s_end,
            pt0,
            pt1,
            pt2,
            pi,
            cat_w,
            p_inv,
            invar_lh,
            clv_l,
            exp_l,
            tip_st_l,
            tip_mk_l,
            clv_r,
            exp_r,
            tip_st_r,
            tip_mk_r,
            compute_derivs,
            out_site_lnl,
            out_site_d1,
            out_site_d2,
        ),
        SimdKind::Scalar => iq_branch_eval_scalar(
            m,
            k,
            s_total,
            s_start,
            s_end,
            pt0,
            pt1,
            pt2,
            pi,
            cat_w,
            p_inv,
            invar_lh,
            clv_l,
            exp_l,
            tip_st_l,
            tip_mk_l,
            clv_r,
            exp_r,
            tip_st_r,
            tip_mk_r,
            compute_derivs,
            out_site_lnl,
            out_site_d1,
            out_site_d2,
        ),
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn dispatch_branch_prep(
    kind: SimdKind,
    m: i32,
    k: i32,
    s_total: i32,
    s_start: i32,
    s_end: i32,
    pi_u: *const f64,
    uinv_t: *const f64,
    clv_l: *const f64,
    exp_l: *const i32,
    tip_st_l: *const u8,
    tip_mk_l: *const u32,
    clv_r: *const f64,
    exp_r: *const i32,
    tip_st_r: *const u8,
    tip_mk_r: *const u32,
    eigen_c: *mut f64,
    edge_exp: *mut i32,
) {
    match kind {
        SimdKind::Avx512 => iq_branch_prep_avx512(
            m, k, s_total, s_start, s_end, pi_u, uinv_t, clv_l, exp_l, tip_st_l, tip_mk_l, clv_r,
            exp_r, tip_st_r, tip_mk_r, eigen_c, edge_exp,
        ),
        SimdKind::Avx2 => iq_branch_prep_avx2(
            m, k, s_total, s_start, s_end, pi_u, uinv_t, clv_l, exp_l, tip_st_l, tip_mk_l, clv_r,
            exp_r, tip_st_r, tip_mk_r, eigen_c, edge_exp,
        ),
        SimdKind::Scalar => iq_branch_prep_scalar(
            m, k, s_total, s_start, s_end, pi_u, uinv_t, clv_l, exp_l, tip_st_l, tip_mk_l, clv_r,
            exp_r, tip_st_r, tip_mk_r, eigen_c, edge_exp,
        ),
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn dispatch_branch_eval_eigen(
    kind: SimdKind,
    km: i32,
    s_start: i32,
    s_end: i32,
    eigen_c: *const f64,
    edge_exp: *const i32,
    e0: *const f64,
    e1: *const f64,
    e2: *const f64,
    p_inv: f64,
    invar_lh: *const f64,
    compute_derivs: i32,
    out_site_lnl: *mut f64,
    out_site_d1: *mut f64,
    out_site_d2: *mut f64,
) {
    match kind {
        SimdKind::Avx512 => iq_branch_eval_eigen_avx512(
            km, s_start, s_end, eigen_c, edge_exp, e0, e1, e2, p_inv, invar_lh, compute_derivs,
            out_site_lnl, out_site_d1, out_site_d2,
        ),
        SimdKind::Avx2 => iq_branch_eval_eigen_avx2(
            km, s_start, s_end, eigen_c, edge_exp, e0, e1, e2, p_inv, invar_lh, compute_derivs,
            out_site_lnl, out_site_d1, out_site_d2,
        ),
        SimdKind::Scalar => iq_branch_eval_eigen_scalar(
            km, s_start, s_end, eigen_c, edge_exp, e0, e1, e2, p_inv, invar_lh, compute_derivs,
            out_site_lnl, out_site_d1, out_site_d2,
        ),
    }
}
