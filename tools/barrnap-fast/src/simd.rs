#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimdIsa {
    Scalar,
    Avx2,
    Avx512,
}

impl SimdIsa {
    pub fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512bw")
            {
                return SimdIsa::Avx512;
            }
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                return SimdIsa::Avx2;
            }
        }
        SimdIsa::Scalar
    }

    pub fn name(self) -> &'static str {
        match self {
            SimdIsa::Avx512 => "avx512bw",
            SimdIsa::Avx2 => "avx2",
            SimdIsa::Scalar => "scalar",
        }
    }
}

#[repr(C)]
pub struct EnvBuf {
    pp_m: *mut f32,
    pp_i: *mut f32,
    bp: *mut u8,
    cap_cells: usize,
    pp_n: *mut f32,
    pp_c: *mut f32,
    buf_sp: *mut f32,
    row_lo: *mut i32,
    row_hi: *mut i32,
    row_off: *mut usize,
    e_best_k: *mut u32,
    c_from_e: *mut u8,
    cap_l: usize,
    buf_dp: *mut f32,
    oea_dp: *mut f32,
    cap_m: usize,
}

impl Default for EnvBuf {
    fn default() -> Self {
        Self {
            pp_m: std::ptr::null_mut(),
            pp_i: std::ptr::null_mut(),
            bp: std::ptr::null_mut(),
            cap_cells: 0,
            pp_n: std::ptr::null_mut(),
            pp_c: std::ptr::null_mut(),
            buf_sp: std::ptr::null_mut(),
            row_lo: std::ptr::null_mut(),
            row_hi: std::ptr::null_mut(),
            row_off: std::ptr::null_mut(),
            e_best_k: std::ptr::null_mut(),
            c_from_e: std::ptr::null_mut(),
            cap_l: 0,
            buf_dp: std::ptr::null_mut(),
            oea_dp: std::ptr::null_mut(),
            cap_m: 0,
        }
    }
}

unsafe impl Send for EnvBuf {}

impl Drop for EnvBuf {
    fn drop(&mut self) {
        unsafe {
            barrnap_env_buf_free(self as *mut EnvBuf);
        }
    }
}

#[allow(dead_code)]
extern "C" {
    fn barrnap_env_buf_free(buf: *mut EnvBuf);
    fn barrnap_ssv1_scalar(
        seq_pad: *const u8,
        d_start: i32,
        d_end: i32,
        lut1: *const i8,
        m_len: i32,
        thr_s: i8,
        hit_diags: *mut i32,
        max_hits: i32,
    ) -> i32;

    fn barrnap_ssv2_scalar(
        seq_di: *const u8,
        d_start: i32,
        d_end: i32,
        lut2: *const i8,
        n_pairs: i32,
        thr_s: i8,
        hit_diags: *mut i32,
        max_hits: i32,
    ) -> i32;

    fn barrnap_viterbi_scalar(
        seq: *const u8,
        seq_len: i32,
        m_len: i32,
        msc: *const i16,
        isc: *const i16,
        tsc_mm: *const i16,
        tsc_im: *const i16,
        tsc_dm: *const i16,
        tsc_bm: *const i16,
        tsc_mi: *const i16,
        tsc_ii: *const i16,
        tsc_md: *const i16,
        tsc_dd: *const i16,
        x_nb: i16,
        x_nn: i16,
        x_ec: i16,
        x_ej: i16,
        x_jj: i16,
        x_jb: i16,
        x_cc: i16,
        x_ct: i16,
        base_w: i16,
        scratch: *mut i16,
    ) -> i32;

    #[cfg(target_arch = "x86_64")]
    fn barrnap_ssv1_avx2(
        seq_pad: *const u8,
        d_start: i32,
        d_end: i32,
        lut1: *const i8,
        m_len: i32,
        thr_s: i8,
        hit_diags: *mut i32,
        max_hits: i32,
    ) -> i32;

    #[cfg(target_arch = "x86_64")]
    fn barrnap_ssv2_avx2(
        seq_di: *const u8,
        d_start: i32,
        d_end: i32,
        lut2: *const i8,
        n_pairs: i32,
        thr_s: i8,
        hit_diags: *mut i32,
        max_hits: i32,
    ) -> i32;

    #[cfg(target_arch = "x86_64")]
    fn barrnap_ssv1_avx512(
        seq_pad: *const u8,
        d_start: i32,
        d_end: i32,
        lut1: *const i8,
        m_len: i32,
        thr_s: i8,
        hit_diags: *mut i32,
        max_hits: i32,
    ) -> i32;

    #[cfg(target_arch = "x86_64")]
    fn barrnap_ssv2_avx512(
        seq_di: *const u8,
        d_start: i32,
        d_end: i32,
        lut2: *const i8,
        n_pairs: i32,
        thr_s: i8,
        hit_diags: *mut i32,
        max_hits: i32,
    ) -> i32;

    #[cfg(target_arch = "x86_64")]
    fn barrnap_viterbi_avx2(
        seq: *const u8,
        seq_len: i32,
        q_len: i32,
        rw_msc: *const i16,
        rw_isc: *const i16,
        tw: *const i16,
        x_nb: i16,
        x_nn: i16,
        x_ec: i16,
        x_ej: i16,
        x_jj: i16,
        x_jb: i16,
        x_cc: i16,
        x_ct: i16,
        base_w: i16,
        scratch: *mut i16,
    ) -> i32;

    fn barrnap_fb_seg_scalar(
        seq: *const u8,
        seq_len: i32,
        m_len: i32,
        msc_prob: *const f32,
        isc_prob: *const f32,
        t_mm: *const f32,
        t_im: *const f32,
        t_dm: *const f32,
        t_bm: *const f32,
        t_mi: *const f32,
        t_ii: *const f32,
        t_md: *const f32,
        t_dd: *const f32,
        t_nn: f32,
        t_nb: f32,
        t_ec: f32,
        t_ej: f32,
        t_jj: f32,
        t_jb: f32,
        t_cc: f32,
        t_ct: f32,
        pp_b: *mut f32,
        pp_e: *mut f32,
        pp_model: *mut f32,
        pp_j: *mut f32,
    ) -> f64;

    fn barrnap_fb_env_scalar(
        seq: *const u8,
        seq_len: i32,
        m_len: i32,
        msc_prob: *const f32,
        isc_prob: *const f32,
        t_mm: *const f32,
        t_im: *const f32,
        t_dm: *const f32,
        t_bm: *const f32,
        t_mi: *const f32,
        t_ii: *const f32,
        t_md: *const f32,
        t_dd: *const f32,
        t_nn: f32,
        t_nb: f32,
        t_ec: f32,
        t_cc: f32,
        t_ct: f32,
        out_pp_m: *mut f32,
        out_pp_i: *mut f32,
        out_pp_n: *mut f32,
        out_pp_c: *mut f32,
        out_row_lo: *mut i32,
        out_row_hi: *mut i32,
    ) -> f64;

    #[cfg(target_arch = "x86_64")]
    fn barrnap_fb_seg_avx2(
        seq: *const u8,
        seq_len: i32,
        m_len: i32,
        msc_prob: *const f32,
        isc_prob: *const f32,
        t_mm: *const f32,
        t_im: *const f32,
        t_dm: *const f32,
        t_bm: *const f32,
        t_mi: *const f32,
        t_ii: *const f32,
        t_md: *const f32,
        t_dd: *const f32,
        t_nn: f32,
        t_nb: f32,
        t_ec: f32,
        t_ej: f32,
        t_jj: f32,
        t_jb: f32,
        t_cc: f32,
        t_ct: f32,
        pp_b: *mut f32,
        pp_e: *mut f32,
        pp_model: *mut f32,
        pp_j: *mut f32,
    ) -> f64;

    #[cfg(target_arch = "x86_64")]
    fn barrnap_fb_env_avx2(
        seq: *const u8,
        seq_len: i32,
        m_len: i32,
        msc_prob: *const f32,
        isc_prob: *const f32,
        t_mm: *const f32,
        t_im: *const f32,
        t_dm: *const f32,
        t_bm: *const f32,
        t_mi: *const f32,
        t_ii: *const f32,
        t_md: *const f32,
        t_dd: *const f32,
        t_nn: f32,
        t_nb: f32,
        t_ec: f32,
        t_cc: f32,
        t_ct: f32,
        out_pp_m: *mut f32,
        out_pp_i: *mut f32,
        out_pp_n: *mut f32,
        out_pp_c: *mut f32,
        out_row_lo: *mut i32,
        out_row_hi: *mut i32,
    ) -> f64;

    fn barrnap_fwd_unihit_scalar(
        seq: *const u8,
        seq_len: i32,
        m_len: i32,
        msc_prob: *const f32,
        isc_prob: *const f32,
        t_mm: *const f32,
        t_im: *const f32,
        t_dm: *const f32,
        t_bm: *const f32,
        t_mi: *const f32,
        t_ii: *const f32,
        t_md: *const f32,
        t_dd: *const f32,
        t_nn: f32,
        t_nb: f32,
        t_ec: f32,
        t_cc: f32,
        t_ct: f32,
    ) -> f64;

    #[cfg(target_arch = "x86_64")]
    fn barrnap_fwd_unihit_avx2(
        seq: *const u8,
        seq_len: i32,
        m_len: i32,
        msc_prob: *const f32,
        isc_prob: *const f32,
        t_mm: *const f32,
        t_im: *const f32,
        t_dm: *const f32,
        t_bm: *const f32,
        t_mi: *const f32,
        t_ii: *const f32,
        t_md: *const f32,
        t_dd: *const f32,
        t_nn: f32,
        t_nb: f32,
        t_ec: f32,
        t_cc: f32,
        t_ct: f32,
    ) -> f64;

    fn barrnap_oea_scalar(
        seq_len: i32,
        m_len: i32,
        pp_m: *const f32,
        pp_i: *const f32,
        pp_n: *const f32,
        pp_c: *const f32,
        row_lo: *const i32,
        row_hi: *const i32,
        t_mm: *const f32,
        t_im: *const f32,
        t_dm: *const f32,
        t_mi: *const f32,
        t_ii: *const f32,
        t_md: *const f32,
        t_dd: *const f32,
        bp_scratch: *mut u8,
        out_ali_start: *mut i32,
        out_ali_end: *mut i32,
        out_hmm_from: *mut i32,
        out_hmm_to: *mut i32,
    ) -> i32;

    fn barrnap_env_fb_oea_scalar(
        seq: *const u8,
        seq_len: i32,
        m_len: i32,
        msc_prob: *const f32,
        isc_prob: *const f32,
        t_mm: *const f32,
        t_im: *const f32,
        t_dm: *const f32,
        t_bm: *const f32,
        t_mi: *const f32,
        t_ii: *const f32,
        t_md: *const f32,
        t_dd: *const f32,
        t_nn: f32,
        t_nb: f32,
        t_ec: f32,
        t_cc: f32,
        t_ct: f32,
        buf: *mut EnvBuf,
        out_ali_start: *mut i32,
        out_ali_end: *mut i32,
        out_hmm_from: *mut i32,
        out_hmm_to: *mut i32,
        out_env_start: *mut i32,
        out_env_end: *mut i32,
    ) -> f64;

    #[cfg(target_arch = "x86_64")]
    fn barrnap_env_fb_oea_avx2(
        seq: *const u8,
        seq_len: i32,
        m_len: i32,
        msc_prob: *const f32,
        isc_prob: *const f32,
        t_mm: *const f32,
        t_im: *const f32,
        t_dm: *const f32,
        t_bm: *const f32,
        t_mi: *const f32,
        t_ii: *const f32,
        t_md: *const f32,
        t_dd: *const f32,
        t_nn: f32,
        t_nb: f32,
        t_ec: f32,
        t_cc: f32,
        t_ct: f32,
        buf: *mut EnvBuf,
        out_ali_start: *mut i32,
        out_ali_end: *mut i32,
        out_hmm_from: *mut i32,
        out_hmm_to: *mut i32,
        out_env_start: *mut i32,
        out_env_end: *mut i32,
    ) -> f64;
}

#[allow(clippy::too_many_arguments)]
pub fn ssv1_scan(
    isa: SimdIsa,
    seq_pad: &[u8],
    d_start: usize,
    d_end: usize,
    lut1: &[i8],
    m_len: usize,
    thr_s: i8,
    hit_diags: &mut [i32],
) -> usize {
    debug_assert!(d_end >= d_start);
    debug_assert!(seq_pad.len() >= d_end + m_len + 64);
    debug_assert!(lut1.len() >= m_len * 16);
    let n = unsafe {
        match isa {
            #[cfg(target_arch = "x86_64")]
            SimdIsa::Avx512 => barrnap_ssv1_avx512(
                seq_pad.as_ptr(),
                d_start as i32,
                d_end as i32,
                lut1.as_ptr(),
                m_len as i32,
                thr_s,
                hit_diags.as_mut_ptr(),
                hit_diags.len() as i32,
            ),
            #[cfg(target_arch = "x86_64")]
            SimdIsa::Avx2 => barrnap_ssv1_avx2(
                seq_pad.as_ptr(),
                d_start as i32,
                d_end as i32,
                lut1.as_ptr(),
                m_len as i32,
                thr_s,
                hit_diags.as_mut_ptr(),
                hit_diags.len() as i32,
            ),
            _ => barrnap_ssv1_scalar(
                seq_pad.as_ptr(),
                d_start as i32,
                d_end as i32,
                lut1.as_ptr(),
                m_len as i32,
                thr_s,
                hit_diags.as_mut_ptr(),
                hit_diags.len() as i32,
            ),
        }
    };
    n.max(0) as usize
}

#[allow(clippy::too_many_arguments)]
pub fn ssv2_scan(
    isa: SimdIsa,
    seq_di: &[u8],
    d_start: usize,
    d_end: usize,
    lut2: &[i8],
    n_pairs: usize,
    thr_s: i8,
    hit_diags: &mut [i32],
) -> usize {
    debug_assert!(d_end >= d_start);
    debug_assert!(seq_di.len() >= d_end + n_pairs * 2 + 64);
    debug_assert!(lut2.len() >= n_pairs * 16);
    let n = unsafe {
        match isa {
            #[cfg(target_arch = "x86_64")]
            SimdIsa::Avx512 => barrnap_ssv2_avx512(
                seq_di.as_ptr(),
                d_start as i32,
                d_end as i32,
                lut2.as_ptr(),
                n_pairs as i32,
                thr_s,
                hit_diags.as_mut_ptr(),
                hit_diags.len() as i32,
            ),
            #[cfg(target_arch = "x86_64")]
            SimdIsa::Avx2 => barrnap_ssv2_avx2(
                seq_di.as_ptr(),
                d_start as i32,
                d_end as i32,
                lut2.as_ptr(),
                n_pairs as i32,
                thr_s,
                hit_diags.as_mut_ptr(),
                hit_diags.len() as i32,
            ),
            _ => barrnap_ssv2_scalar(
                seq_di.as_ptr(),
                d_start as i32,
                d_end as i32,
                lut2.as_ptr(),
                n_pairs as i32,
                thr_s,
                hit_diags.as_mut_ptr(),
                hit_diags.len() as i32,
            ),
        }
    };
    n.max(0) as usize
}

#[allow(clippy::too_many_arguments)]
pub fn viterbi_scalar_run(
    seq: &[u8],
    m_len: usize,
    msc: &[i16],
    isc: &[i16],
    tsc_mm: &[i16],
    tsc_im: &[i16],
    tsc_dm: &[i16],
    tsc_bm: &[i16],
    tsc_mi: &[i16],
    tsc_ii: &[i16],
    tsc_md: &[i16],
    tsc_dd: &[i16],
    x_nb: i16,
    x_nn: i16,
    x_ec: i16,
    x_ej: i16,
    x_jj: i16,
    x_jb: i16,
    x_cc: i16,
    x_ct: i16,
    base_w: i16,
    scratch: &mut [i16],
) -> i32 {
    unsafe {
        barrnap_viterbi_scalar(
            seq.as_ptr(),
            seq.len() as i32,
            m_len as i32,
            msc.as_ptr(),
            isc.as_ptr(),
            tsc_mm.as_ptr(),
            tsc_im.as_ptr(),
            tsc_dm.as_ptr(),
            tsc_bm.as_ptr(),
            tsc_mi.as_ptr(),
            tsc_ii.as_ptr(),
            tsc_md.as_ptr(),
            tsc_dd.as_ptr(),
            x_nb,
            x_nn,
            x_ec,
            x_ej,
            x_jj,
            x_jb,
            x_cc,
            x_ct,
            base_w,
            scratch.as_mut_ptr(),
        )
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
pub fn viterbi_avx2_run(
    seq: &[u8],
    q_len: usize,
    rw_msc: &[i16],
    rw_isc: &[i16],
    tw: &[i16],
    x_nb: i16,
    x_nn: i16,
    x_ec: i16,
    x_ej: i16,
    x_jj: i16,
    x_jb: i16,
    x_cc: i16,
    x_ct: i16,
    base_w: i16,
    scratch: &mut [i16],
) -> i32 {
    unsafe {
        barrnap_viterbi_avx2(
            seq.as_ptr(),
            seq.len() as i32,
            q_len as i32,
            rw_msc.as_ptr(),
            rw_isc.as_ptr(),
            tw.as_ptr(),
            x_nb,
            x_nn,
            x_ec,
            x_ej,
            x_jj,
            x_jb,
            x_cc,
            x_ct,
            base_w,
            scratch.as_mut_ptr(),
        )
    }
}

#[allow(clippy::too_many_arguments)]
pub fn fb_seg_run(
    isa: SimdIsa,
    seq: &[u8],
    m_len: usize,
    msc_prob: &[f32],
    isc_prob: &[f32],
    t_mm: &[f32],
    t_im: &[f32],
    t_dm: &[f32],
    t_bm: &[f32],
    t_mi: &[f32],
    t_ii: &[f32],
    t_md: &[f32],
    t_dd: &[f32],
    t_nn: f32,
    t_nb: f32,
    t_ec: f32,
    t_ej: f32,
    t_jj: f32,
    t_jb: f32,
    t_cc: f32,
    t_ct: f32,
    pp_b: &mut [f32],
    pp_e: &mut [f32],
    pp_model: &mut [f32],
    pp_j: &mut [f32],
) -> f64 {
    unsafe {
        match isa {
            #[cfg(target_arch = "x86_64")]
            SimdIsa::Avx2 | SimdIsa::Avx512 => barrnap_fb_seg_avx2(
                seq.as_ptr(),
                seq.len() as i32,
                m_len as i32,
                msc_prob.as_ptr(),
                isc_prob.as_ptr(),
                t_mm.as_ptr(),
                t_im.as_ptr(),
                t_dm.as_ptr(),
                t_bm.as_ptr(),
                t_mi.as_ptr(),
                t_ii.as_ptr(),
                t_md.as_ptr(),
                t_dd.as_ptr(),
                t_nn,
                t_nb,
                t_ec,
                t_ej,
                t_jj,
                t_jb,
                t_cc,
                t_ct,
                pp_b.as_mut_ptr(),
                pp_e.as_mut_ptr(),
                pp_model.as_mut_ptr(),
                pp_j.as_mut_ptr(),
            ),
            _ => barrnap_fb_seg_scalar(
                seq.as_ptr(),
                seq.len() as i32,
                m_len as i32,
                msc_prob.as_ptr(),
                isc_prob.as_ptr(),
                t_mm.as_ptr(),
                t_im.as_ptr(),
                t_dm.as_ptr(),
                t_bm.as_ptr(),
                t_mi.as_ptr(),
                t_ii.as_ptr(),
                t_md.as_ptr(),
                t_dd.as_ptr(),
                t_nn,
                t_nb,
                t_ec,
                t_ej,
                t_jj,
                t_jb,
                t_cc,
                t_ct,
                pp_b.as_mut_ptr(),
                pp_e.as_mut_ptr(),
                pp_model.as_mut_ptr(),
                pp_j.as_mut_ptr(),
            ),
        }
    }
}

#[allow(dead_code, clippy::too_many_arguments)]
pub fn fb_env_run(
    isa: SimdIsa,
    seq: &[u8],
    m_len: usize,
    msc_prob: &[f32],
    isc_prob: &[f32],
    t_mm: &[f32],
    t_im: &[f32],
    t_dm: &[f32],
    t_bm: &[f32],
    t_mi: &[f32],
    t_ii: &[f32],
    t_md: &[f32],
    t_dd: &[f32],
    t_nn: f32,
    t_nb: f32,
    t_ec: f32,
    t_cc: f32,
    t_ct: f32,
    out_pp_m: &mut [f32],
    out_pp_i: &mut [f32],
    out_pp_n: &mut [f32],
    out_pp_c: &mut [f32],
    out_row_lo: &mut [i32],
    out_row_hi: &mut [i32],
) -> f64 {
    unsafe {
        match isa {
            #[cfg(target_arch = "x86_64")]
            SimdIsa::Avx2 | SimdIsa::Avx512 => barrnap_fb_env_avx2(
                seq.as_ptr(),
                seq.len() as i32,
                m_len as i32,
                msc_prob.as_ptr(),
                isc_prob.as_ptr(),
                t_mm.as_ptr(),
                t_im.as_ptr(),
                t_dm.as_ptr(),
                t_bm.as_ptr(),
                t_mi.as_ptr(),
                t_ii.as_ptr(),
                t_md.as_ptr(),
                t_dd.as_ptr(),
                t_nn,
                t_nb,
                t_ec,
                t_cc,
                t_ct,
                out_pp_m.as_mut_ptr(),
                out_pp_i.as_mut_ptr(),
                out_pp_n.as_mut_ptr(),
                out_pp_c.as_mut_ptr(),
                out_row_lo.as_mut_ptr(),
                out_row_hi.as_mut_ptr(),
            ),
            _ => barrnap_fb_env_scalar(
                seq.as_ptr(),
                seq.len() as i32,
                m_len as i32,
                msc_prob.as_ptr(),
                isc_prob.as_ptr(),
                t_mm.as_ptr(),
                t_im.as_ptr(),
                t_dm.as_ptr(),
                t_bm.as_ptr(),
                t_mi.as_ptr(),
                t_ii.as_ptr(),
                t_md.as_ptr(),
                t_dd.as_ptr(),
                t_nn,
                t_nb,
                t_ec,
                t_cc,
                t_ct,
                out_pp_m.as_mut_ptr(),
                out_pp_i.as_mut_ptr(),
                out_pp_n.as_mut_ptr(),
                out_pp_c.as_mut_ptr(),
                out_row_lo.as_mut_ptr(),
                out_row_hi.as_mut_ptr(),
            ),
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn fwd_unihit_run(
    isa: SimdIsa,
    seq: &[u8],
    m_len: usize,
    msc_prob: &[f32],
    isc_prob: &[f32],
    t_mm: &[f32],
    t_im: &[f32],
    t_dm: &[f32],
    t_bm: &[f32],
    t_mi: &[f32],
    t_ii: &[f32],
    t_md: &[f32],
    t_dd: &[f32],
    t_nn: f32,
    t_nb: f32,
    t_ec: f32,
    t_cc: f32,
    t_ct: f32,
) -> f64 {
    unsafe {
        match isa {
            #[cfg(target_arch = "x86_64")]
            SimdIsa::Avx2 | SimdIsa::Avx512 => barrnap_fwd_unihit_avx2(
                seq.as_ptr(),
                seq.len() as i32,
                m_len as i32,
                msc_prob.as_ptr(),
                isc_prob.as_ptr(),
                t_mm.as_ptr(),
                t_im.as_ptr(),
                t_dm.as_ptr(),
                t_bm.as_ptr(),
                t_mi.as_ptr(),
                t_ii.as_ptr(),
                t_md.as_ptr(),
                t_dd.as_ptr(),
                t_nn,
                t_nb,
                t_ec,
                t_cc,
                t_ct,
            ),
            _ => barrnap_fwd_unihit_scalar(
                seq.as_ptr(),
                seq.len() as i32,
                m_len as i32,
                msc_prob.as_ptr(),
                isc_prob.as_ptr(),
                t_mm.as_ptr(),
                t_im.as_ptr(),
                t_dm.as_ptr(),
                t_bm.as_ptr(),
                t_mi.as_ptr(),
                t_ii.as_ptr(),
                t_md.as_ptr(),
                t_dd.as_ptr(),
                t_nn,
                t_nb,
                t_ec,
                t_cc,
                t_ct,
            ),
        }
    }
}

#[allow(dead_code, clippy::too_many_arguments)]
pub fn oea_run(
    seq_len: usize,
    m_len: usize,
    pp_m: &[f32],
    pp_i: &[f32],
    pp_n: &[f32],
    pp_c: &[f32],
    row_lo: &[i32],
    row_hi: &[i32],
    t_mm: &[f32],
    t_im: &[f32],
    t_dm: &[f32],
    t_mi: &[f32],
    t_ii: &[f32],
    t_md: &[f32],
    t_dd: &[f32],
    bp_scratch: &mut [u8],
) -> Option<(usize, usize, usize, usize)> {
    let mut ali_start = 0i32;
    let mut ali_end = 0i32;
    let mut hmm_from = 0i32;
    let mut hmm_to = 0i32;
    let ok = unsafe {
        barrnap_oea_scalar(
            seq_len as i32,
            m_len as i32,
            pp_m.as_ptr(),
            pp_i.as_ptr(),
            pp_n.as_ptr(),
            pp_c.as_ptr(),
            row_lo.as_ptr(),
            row_hi.as_ptr(),
            t_mm.as_ptr(),
            t_im.as_ptr(),
            t_dm.as_ptr(),
            t_mi.as_ptr(),
            t_ii.as_ptr(),
            t_md.as_ptr(),
            t_dd.as_ptr(),
            bp_scratch.as_mut_ptr(),
            &mut ali_start,
            &mut ali_end,
            &mut hmm_from,
            &mut hmm_to,
        )
    };
    if ok != 0 && ali_start >= 0 && ali_end >= ali_start && hmm_from >= 1 && hmm_to >= hmm_from {
        Some((
            ali_start as usize,
            ali_end as usize,
            hmm_from as usize,
            hmm_to as usize,
        ))
    } else {
        None
    }
}

#[allow(clippy::too_many_arguments)]
pub fn env_fb_oea_run(
    isa: SimdIsa,
    seq: &[u8],
    m_len: usize,
    msc_prob: &[f32],
    isc_prob: &[f32],
    t_mm: &[f32],
    t_im: &[f32],
    t_dm: &[f32],
    t_bm: &[f32],
    t_mi: &[f32],
    t_ii: &[f32],
    t_md: &[f32],
    t_dd: &[f32],
    t_nn: f32,
    t_nb: f32,
    t_ec: f32,
    t_cc: f32,
    t_ct: f32,
    buf: &mut EnvBuf,
) -> Option<(f64, usize, usize, usize, usize, usize, usize)> {
    let mut ali_start = 0i32;
    let mut ali_end = 0i32;
    let mut hmm_from = 0i32;
    let mut hmm_to = 0i32;
    let mut env_start = 0i32;
    let mut env_end = 0i32;

    let fwd = unsafe {
        match isa {
            #[cfg(target_arch = "x86_64")]
            SimdIsa::Avx2 | SimdIsa::Avx512 => barrnap_env_fb_oea_avx2(
                seq.as_ptr(),
                seq.len() as i32,
                m_len as i32,
                msc_prob.as_ptr(),
                isc_prob.as_ptr(),
                t_mm.as_ptr(),
                t_im.as_ptr(),
                t_dm.as_ptr(),
                t_bm.as_ptr(),
                t_mi.as_ptr(),
                t_ii.as_ptr(),
                t_md.as_ptr(),
                t_dd.as_ptr(),
                t_nn,
                t_nb,
                t_ec,
                t_cc,
                t_ct,
                buf as *mut EnvBuf,
                &mut ali_start,
                &mut ali_end,
                &mut hmm_from,
                &mut hmm_to,
                &mut env_start,
                &mut env_end,
            ),
            _ => barrnap_env_fb_oea_scalar(
                seq.as_ptr(),
                seq.len() as i32,
                m_len as i32,
                msc_prob.as_ptr(),
                isc_prob.as_ptr(),
                t_mm.as_ptr(),
                t_im.as_ptr(),
                t_dm.as_ptr(),
                t_bm.as_ptr(),
                t_mi.as_ptr(),
                t_ii.as_ptr(),
                t_md.as_ptr(),
                t_dd.as_ptr(),
                t_nn,
                t_nb,
                t_ec,
                t_cc,
                t_ct,
                buf as *mut EnvBuf,
                &mut ali_start,
                &mut ali_end,
                &mut hmm_from,
                &mut hmm_to,
                &mut env_start,
                &mut env_end,
            ),
        }
    };
    if fwd > -1e20 && fwd.is_finite() && ali_start >= 0 && ali_end >= ali_start && hmm_from >= 1 {
        Some((
            fwd,
            ali_start as usize,
            ali_end as usize,
            hmm_from as usize,
            hmm_to as usize,
            env_start.max(0) as usize,
            env_end.max(0) as usize,
        ))
    } else {
        None
    }
}
