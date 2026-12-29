//! HHalign profile-profile alignment as used by Clustal Omega: lin-space Forward/Backward,
//! Maximum-ACcuracy (MAC) alignment, MAC backtrace and FullAlignment merging
//! (hhhit-C.h, hhfullalignment-C.h, hhhalfalignment-C.h), plus the progressive driver
//! (HHalignWrapper).

use crate::hhmath::*;
use crate::hmm::*;
use crate::simd::{self, Level};
use crate::tree::{TNode, Tree};
use std::cell::RefCell;

const STOP: u8 = 0;
const IM: u8 = 3;
const MI: u8 = 5;
const MM: u8 = 10;

#[derive(Debug)]
pub enum AlignError {
    TruncatedBoth,
    NumericOverflow,
}

fn neutralize_tags(q: &mut Hmm) {
    let pb = submat().pb;
    let s = &q.seq[0];
    let l = q.l;
    let set = |p: &mut Vec<[f32; 20]>, i: usize| {
        if i < p.len() {
            p[i] = pb;
        }
    };
    if let Some(pos) = find(s, b"HHHHH") {
        let i0 = pos + 1;
        let start = if i0 >= 6 { i0 - 5 } else { 1 };
        for i in start..i0 {
            set(&mut q.p, i);
        }
        let end = (i0 + 5).min(l + 1);
        for i in i0..end {
            set(&mut q.p, i);
        }
    }
    if let Some(pos) = find(s, b"EQKLISEEDL") {
        for i in pos + 1..=pos + 10 {
            set(&mut q.p, i);
        }
    }
    if let Some(pos) = find(s, b"DYKDDDDK") {
        for i in pos + 1..=pos + 8 {
            set(&mut q.p, i);
        }
    }
}

fn find(h: &[u8], n: &[u8]) -> Option<usize> {
    if h.len() < n.len() {
        return None;
    }
    h.windows(n.len()).position(|w| w == n)
}

fn include_null(q: &Hmm, t: &mut Hmm) {
    let mut pnul = [0f32; 20];
    for a in 0..20 {
        pnul[a] = (0.5f64 * (q.pav[a] + t.pav[a]) as f64) as f32;
    }
    for j in 0..=t.l + 1 {
        for a in 0..20 {
            t.p[j][a] /= pnul[a];
        }
    }
}

/// Result of MAC: path steps from the end (index 0) to the start.
struct Path {
    steps: Vec<(u8, usize, usize)>,
    i1: usize,
    j1: usize,
    i2: usize,
    j2: usize,
}

/// Per-thread reusable scratch buffers for `mac_align`.
#[derive(Default)]
struct AlignWork {
    tpt: Vec<f32>,
    t_m2m: Vec<f64>,
    t_m2d: Vec<f64>,
    t_m2i: Vec<f64>,
    t_i2m: Vec<f64>,
    t_i2i: Vec<f64>,
    t_d2m: Vec<f64>,
    t_d2d: Vec<f64>,
    pmatch: Vec<f64>,
    pfm: Vec<f32>,
    fmm: Vec<f64>,
    gd_p: Vec<f64>,
    gd_c: Vec<f64>,
    im_p: Vec<f64>,
    im_c: Vec<f64>,
    dg_p: Vec<f64>,
    mi_p: Vec<f64>,
    dg_c: Vec<f64>,
    mi_c: Vec<f64>,
    scale: Vec<f64>,
    bmm_n: Vec<f64>,
    bmm_c: Vec<f64>,
    bgd: Vec<f64>,
    bim: Vec<f64>,
    bdg_n: Vec<f64>,
    bmi_n: Vec<f64>,
    bdg_c: Vec<f64>,
    bmi_c: Vec<f64>,
    bt: Vec<u8>,
    sp: Vec<f64>,
    sc: Vec<f64>,
}

impl AlignWork {
    fn ensure(&mut self, ql: usize, w: usize) {
        let cells = (ql + 1) * w;
        if self.tpt.len() < 20 * w {
            self.tpt.resize(20 * w, 0.0);
        }
        if self.pfm.len() < cells {
            self.pfm.resize(cells, 0.0);
        }
        if self.fmm.len() < cells {
            self.fmm.resize(cells, 0.0);
        }
        if self.bt.len() < cells {
            self.bt.resize(cells, 0);
        }
        if self.scale.len() < ql + 2 {
            self.scale.resize(ql + 2, 1.0);
        }
        let w1 = w + 1;
        for v in [
            &mut self.t_m2m,
            &mut self.t_m2d,
            &mut self.t_m2i,
            &mut self.t_i2m,
            &mut self.t_i2i,
            &mut self.t_d2m,
            &mut self.t_d2d,
            &mut self.pmatch,
            &mut self.gd_p,
            &mut self.gd_c,
            &mut self.im_p,
            &mut self.im_c,
            &mut self.dg_p,
            &mut self.mi_p,
            &mut self.dg_c,
            &mut self.mi_c,
            &mut self.bmm_n,
            &mut self.bmm_c,
            &mut self.bgd,
            &mut self.bim,
            &mut self.bdg_n,
            &mut self.bmi_n,
            &mut self.bdg_c,
            &mut self.bmi_c,
            &mut self.sp,
            &mut self.sc,
        ] {
            if v.len() < w1 {
                v.resize(w1, 0.0);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn fwd_row_avx2(
    j0: usize,
    jmax: usize,
    fprev: &[f64],
    gd_p: &[f64],
    im_p: &[f64],
    dg_p: &[f64],
    mi_p: &[f64],
    pfr: &[f32],
    t_m2m: &[f64],
    t_d2m: &[f64],
    t_i2m: &[f64],
    t_m2i: &[f64],
    t_i2i: &[f64],
    q_m2m: f64,
    q_i2m: f64,
    q_d2m: f64,
    q_m2d: f64,
    q_d2d: f64,
    cshift: f64,
    si: f64,
    fcur: &mut [f64],
    dg_c: &mut [f64],
    mi_c: &mut [f64],
) -> f64 {
    use std::arch::x86_64::*;
    let v_qm2m = _mm256_set1_pd(q_m2m);
    let v_qi2m = _mm256_set1_pd(q_i2m);
    let v_qd2m = _mm256_set1_pd(q_d2m);
    let v_qm2d = _mm256_set1_pd(q_m2d);
    let v_qd2d = _mm256_set1_pd(q_d2d);
    let v_cshift = _mm256_set1_pd(cshift);
    let v_si = _mm256_set1_pd(si);
    let mut v_pmax = _mm256_setzero_pd();
    let end = jmax + 1;
    let mut j = j0;
    while j + 4 <= end {
        let jm1 = j - 1;
        let vt_m2m = _mm256_loadu_pd(t_m2m.as_ptr().add(jm1));
        let vt_d2m = _mm256_loadu_pd(t_d2m.as_ptr().add(jm1));
        let vt_i2m = _mm256_loadu_pd(t_i2m.as_ptr().add(jm1));

        let t0 = _mm256_mul_pd(_mm256_mul_pd(_mm256_loadu_pd(fprev.as_ptr().add(jm1)), v_qm2m), vt_m2m);
        let t1 = _mm256_mul_pd(_mm256_mul_pd(_mm256_loadu_pd(gd_p.as_ptr().add(jm1)), v_qm2m), vt_d2m);
        let t2 = _mm256_mul_pd(_mm256_mul_pd(_mm256_loadu_pd(im_p.as_ptr().add(jm1)), v_qi2m), vt_m2m);
        let t3 = _mm256_mul_pd(_mm256_mul_pd(_mm256_loadu_pd(dg_p.as_ptr().add(jm1)), v_qd2m), vt_m2m);
        let t4 = _mm256_mul_pd(_mm256_mul_pd(_mm256_loadu_pd(mi_p.as_ptr().add(jm1)), v_qm2m), vt_i2m);
        let sum = _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(_mm256_add_pd(t0, t1), t2), t3), t4);

        let v_pf = _mm256_cvtps_pd(_mm_loadu_ps(pfr.as_ptr().add(j)));
        let mm = _mm256_mul_pd(_mm256_mul_pd(_mm256_mul_pd(v_pf, v_cshift), v_si), sum);
        _mm256_storeu_pd(fcur.as_mut_ptr().add(j), mm);
        v_pmax = _mm256_max_pd(v_pmax, mm);

        let v_fp = _mm256_loadu_pd(fprev.as_ptr().add(j));
        let v_dgp = _mm256_loadu_pd(dg_p.as_ptr().add(j));
        let v_mip = _mm256_loadu_pd(mi_p.as_ptr().add(j));
        let dg = _mm256_mul_pd(v_si, _mm256_add_pd(_mm256_mul_pd(v_fp, v_qm2d), _mm256_mul_pd(v_dgp, v_qd2d)));
        _mm256_storeu_pd(dg_c.as_mut_ptr().add(j), dg);

        let mi = _mm256_mul_pd(
            v_si,
            _mm256_add_pd(
                _mm256_mul_pd(_mm256_mul_pd(v_fp, v_qm2m), _mm256_loadu_pd(t_m2i.as_ptr().add(j))),
                _mm256_mul_pd(_mm256_mul_pd(v_mip, v_qm2m), _mm256_loadu_pd(t_i2i.as_ptr().add(j))),
            ),
        );
        _mm256_storeu_pd(mi_c.as_mut_ptr().add(j), mi);
        j += 4;
    }
    let mut tmp = [0.0f64; 4];
    _mm256_storeu_pd(tmp.as_mut_ptr(), v_pmax);
    let mut pmax = tmp[0].max(tmp[1]).max(tmp[2].max(tmp[3]));
    while j < end {
        let jm1 = j - 1;
        let sum = fprev[jm1] * q_m2m * t_m2m[jm1]
            + gd_p[jm1] * q_m2m * t_d2m[jm1]
            + im_p[jm1] * q_i2m * t_m2m[jm1]
            + dg_p[jm1] * q_d2m * t_m2m[jm1]
            + mi_p[jm1] * q_m2m * t_i2m[jm1];
        let mm = pfr[j] as f64 * cshift * si * sum;
        dg_c[j] = si * (fprev[j] * q_m2d + dg_p[j] * q_d2d);
        mi_c[j] = si * (fprev[j] * q_m2m * t_m2i[j] + mi_p[j] * q_m2m * t_i2i[j]);
        fcur[j] = mm;
        if mm > pmax {
            pmax = mm;
        }
        j += 1;
    }
    pmax
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn fwd_row_avx512(
    j0: usize,
    jmax: usize,
    fprev: &[f64],
    gd_p: &[f64],
    im_p: &[f64],
    dg_p: &[f64],
    mi_p: &[f64],
    pfr: &[f32],
    t_m2m: &[f64],
    t_d2m: &[f64],
    t_i2m: &[f64],
    t_m2i: &[f64],
    t_i2i: &[f64],
    q_m2m: f64,
    q_i2m: f64,
    q_d2m: f64,
    q_m2d: f64,
    q_d2d: f64,
    cshift: f64,
    si: f64,
    fcur: &mut [f64],
    dg_c: &mut [f64],
    mi_c: &mut [f64],
) -> f64 {
    use std::arch::x86_64::*;
    let v_qm2m = _mm512_set1_pd(q_m2m);
    let v_qi2m = _mm512_set1_pd(q_i2m);
    let v_qd2m = _mm512_set1_pd(q_d2m);
    let v_qm2d = _mm512_set1_pd(q_m2d);
    let v_qd2d = _mm512_set1_pd(q_d2d);
    let v_cshift = _mm512_set1_pd(cshift);
    let v_si = _mm512_set1_pd(si);
    let mut v_pmax = _mm512_setzero_pd();
    let end = jmax + 1;
    let mut j = j0;
    while j + 8 <= end {
        let jm1 = j - 1;
        let vt_m2m = _mm512_loadu_pd(t_m2m.as_ptr().add(jm1));
        let vt_d2m = _mm512_loadu_pd(t_d2m.as_ptr().add(jm1));
        let vt_i2m = _mm512_loadu_pd(t_i2m.as_ptr().add(jm1));

        let t0 = _mm512_mul_pd(_mm512_mul_pd(_mm512_loadu_pd(fprev.as_ptr().add(jm1)), v_qm2m), vt_m2m);
        let t1 = _mm512_mul_pd(_mm512_mul_pd(_mm512_loadu_pd(gd_p.as_ptr().add(jm1)), v_qm2m), vt_d2m);
        let t2 = _mm512_mul_pd(_mm512_mul_pd(_mm512_loadu_pd(im_p.as_ptr().add(jm1)), v_qi2m), vt_m2m);
        let t3 = _mm512_mul_pd(_mm512_mul_pd(_mm512_loadu_pd(dg_p.as_ptr().add(jm1)), v_qd2m), vt_m2m);
        let t4 = _mm512_mul_pd(_mm512_mul_pd(_mm512_loadu_pd(mi_p.as_ptr().add(jm1)), v_qm2m), vt_i2m);
        let sum = _mm512_add_pd(_mm512_add_pd(_mm512_add_pd(_mm512_add_pd(t0, t1), t2), t3), t4);

        let v_pf = _mm512_cvtps_pd(_mm256_loadu_ps(pfr.as_ptr().add(j)));
        let mm = _mm512_mul_pd(_mm512_mul_pd(_mm512_mul_pd(v_pf, v_cshift), v_si), sum);
        _mm512_storeu_pd(fcur.as_mut_ptr().add(j), mm);
        v_pmax = _mm512_max_pd(v_pmax, mm);

        let v_fp = _mm512_loadu_pd(fprev.as_ptr().add(j));
        let v_dgp = _mm512_loadu_pd(dg_p.as_ptr().add(j));
        let v_mip = _mm512_loadu_pd(mi_p.as_ptr().add(j));
        let dg = _mm512_mul_pd(v_si, _mm512_add_pd(_mm512_mul_pd(v_fp, v_qm2d), _mm512_mul_pd(v_dgp, v_qd2d)));
        _mm512_storeu_pd(dg_c.as_mut_ptr().add(j), dg);

        let mi = _mm512_mul_pd(
            v_si,
            _mm512_add_pd(
                _mm512_mul_pd(_mm512_mul_pd(v_fp, v_qm2m), _mm512_loadu_pd(t_m2i.as_ptr().add(j))),
                _mm512_mul_pd(_mm512_mul_pd(v_mip, v_qm2m), _mm512_loadu_pd(t_i2i.as_ptr().add(j))),
            ),
        );
        _mm512_storeu_pd(mi_c.as_mut_ptr().add(j), mi);
        j += 8;
    }
    let mut tmp = [0.0f64; 8];
    _mm512_storeu_pd(tmp.as_mut_ptr(), v_pmax);
    let mut pmax = 0.0f64;
    for &v in &tmp {
        if v > pmax {
            pmax = v;
        }
    }
    while j < end {
        let jm1 = j - 1;
        let sum = fprev[jm1] * q_m2m * t_m2m[jm1]
            + gd_p[jm1] * q_m2m * t_d2m[jm1]
            + im_p[jm1] * q_i2m * t_m2m[jm1]
            + dg_p[jm1] * q_d2m * t_m2m[jm1]
            + mi_p[jm1] * q_m2m * t_i2m[jm1];
        let mm = pfr[j] as f64 * cshift * si * sum;
        dg_c[j] = si * (fprev[j] * q_m2d + dg_p[j] * q_d2d);
        mi_c[j] = si * (fprev[j] * q_m2m * t_m2i[j] + mi_p[j] * q_m2m * t_i2i[j]);
        fcur[j] = mm;
        if mm > pmax {
            pmax = mm;
        }
        j += 1;
    }
    pmax
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn bwd_pass_a_avx2(
    jmin: usize,
    jhi: usize,
    bmm_n: &[f64],
    pfr: &[f32],
    bdg_n: &[f64],
    bmi_n: &[f64],
    t_m2m: &[f64],
    t_i2m: &[f64],
    t_i2i: &[f64],
    q_m2m: f64,
    q_d2m: f64,
    q_d2d: f64,
    cshift: f64,
    s1: f64,
    pmatch: &mut [f64],
    bdg_c: &mut [f64],
    bmi_c: &mut [f64],
) {
    use std::arch::x86_64::*;
    let v_qm2m = _mm256_set1_pd(q_m2m);
    let v_qd2m = _mm256_set1_pd(q_d2m);
    let v_qd2d = _mm256_set1_pd(q_d2d);
    let v_cshift = _mm256_set1_pd(cshift);
    let v_s1 = _mm256_set1_pd(s1);
    let end = jhi + 1;
    let mut j = jmin;
    while j + 4 <= end {
        let vpfr = _mm256_cvtps_pd(_mm_loadu_ps(pfr.as_ptr().add(j + 1)));
        let vpm = _mm256_mul_pd(_mm256_mul_pd(_mm256_mul_pd(_mm256_loadu_pd(bmm_n.as_ptr().add(j + 1)), vpfr), v_cshift), v_s1);
        _mm256_storeu_pd(pmatch.as_mut_ptr().add(j), vpm);

        let v_bdg = _mm256_add_pd(
            _mm256_mul_pd(_mm256_mul_pd(vpm, v_qd2m), _mm256_loadu_pd(t_m2m.as_ptr().add(j))),
            _mm256_mul_pd(_mm256_mul_pd(_mm256_loadu_pd(bdg_n.as_ptr().add(j)), v_qd2d), v_s1),
        );
        _mm256_storeu_pd(bdg_c.as_mut_ptr().add(j), v_bdg);

        let v_bmi = _mm256_add_pd(
            _mm256_mul_pd(_mm256_mul_pd(vpm, v_qm2m), _mm256_loadu_pd(t_i2m.as_ptr().add(j))),
            _mm256_mul_pd(
                _mm256_mul_pd(_mm256_mul_pd(_mm256_loadu_pd(bmi_n.as_ptr().add(j)), v_qm2m), _mm256_loadu_pd(t_i2i.as_ptr().add(j))),
                v_s1,
            ),
        );
        _mm256_storeu_pd(bmi_c.as_mut_ptr().add(j), v_bmi);
        j += 4;
    }
    while j < end {
        let pm = bmm_n[j + 1] * pfr[j + 1] as f64 * cshift * s1;
        pmatch[j] = pm;
        bdg_c[j] = pm * q_d2m * t_m2m[j] + bdg_n[j] * q_d2d * s1;
        bmi_c[j] = pm * q_m2m * t_i2m[j] + bmi_n[j] * q_m2m * t_i2i[j] * s1;
        j += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn bwd_pass_c_avx2(
    jmin: usize,
    jhi: usize,
    pmatch: &[f64],
    bgd: &[f64],
    bim: &[f64],
    bdg_n: &[f64],
    bmi_n: &[f64],
    t_m2m: &[f64],
    t_m2d: &[f64],
    t_m2i: &[f64],
    q_m2m: f64,
    q_m2i: f64,
    q_m2d: f64,
    s1: f64,
    pfw: f64,
    bmm_c: &mut [f64],
    fmm_row: &mut [f64],
    update_post: bool,
) {
    use std::arch::x86_64::*;
    let v_qm2m = _mm256_set1_pd(q_m2m);
    let v_qm2i = _mm256_set1_pd(q_m2i);
    let v_qm2d = _mm256_set1_pd(q_m2d);
    let v_s1 = _mm256_set1_pd(s1);
    let v_pfw = _mm256_set1_pd(pfw);
    let end = jhi + 1;
    let mut j = jmin;
    while j + 4 <= end {
        let vt_m2m = _mm256_loadu_pd(t_m2m.as_ptr().add(j));
        let t0 = _mm256_mul_pd(_mm256_mul_pd(_mm256_loadu_pd(pmatch.as_ptr().add(j)), v_qm2m), vt_m2m);
        let t1 = _mm256_mul_pd(_mm256_loadu_pd(bgd.as_ptr().add(j + 1)), _mm256_loadu_pd(t_m2d.as_ptr().add(j)));
        let t2 = _mm256_mul_pd(_mm256_mul_pd(_mm256_loadu_pd(bim.as_ptr().add(j + 1)), v_qm2i), vt_m2m);
        let t3 = _mm256_mul_pd(_mm256_mul_pd(_mm256_loadu_pd(bdg_n.as_ptr().add(j)), v_qm2d), v_s1);
        let t4 = _mm256_mul_pd(
            _mm256_mul_pd(_mm256_mul_pd(_mm256_loadu_pd(bmi_n.as_ptr().add(j)), v_qm2m), _mm256_loadu_pd(t_m2i.as_ptr().add(j))),
            v_s1,
        );
        let b_mm = _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(_mm256_add_pd(t0, t1), t2), t3), t4);
        _mm256_storeu_pd(bmm_c.as_mut_ptr().add(j), b_mm);
        if update_post {
            let f_ptr = fmm_row.as_mut_ptr().add(j);
            let r = _mm256_div_pd(_mm256_loadu_pd(f_ptr), v_pfw);
            _mm256_storeu_pd(f_ptr, _mm256_mul_pd(b_mm, r));
        }
        j += 4;
    }
    while j < end {
        let b_mm = pmatch[j] * q_m2m * t_m2m[j]
            + bgd[j + 1] * t_m2d[j]
            + bim[j + 1] * q_m2i * t_m2m[j]
            + bdg_n[j] * q_m2d * s1
            + bmi_n[j] * q_m2m * t_m2i[j] * s1;
        bmm_c[j] = b_mm;
        if update_post {
            let r = fmm_row[j] / pfw;
            fmm_row[j] = b_mm * r;
        }
        j += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn bwd_pass_a_avx512(
    jmin: usize,
    jhi: usize,
    bmm_n: &[f64],
    pfr: &[f32],
    bdg_n: &[f64],
    bmi_n: &[f64],
    t_m2m: &[f64],
    t_i2m: &[f64],
    t_i2i: &[f64],
    q_m2m: f64,
    q_d2m: f64,
    q_d2d: f64,
    cshift: f64,
    s1: f64,
    pmatch: &mut [f64],
    bdg_c: &mut [f64],
    bmi_c: &mut [f64],
) {
    use std::arch::x86_64::*;
    let v_qm2m = _mm512_set1_pd(q_m2m);
    let v_qd2m = _mm512_set1_pd(q_d2m);
    let v_qd2d = _mm512_set1_pd(q_d2d);
    let v_cshift = _mm512_set1_pd(cshift);
    let v_s1 = _mm512_set1_pd(s1);
    let end = jhi + 1;
    let mut j = jmin;
    while j + 8 <= end {
        let vpfr = _mm512_cvtps_pd(_mm256_loadu_ps(pfr.as_ptr().add(j + 1)));
        let vpm = _mm512_mul_pd(_mm512_mul_pd(_mm512_mul_pd(_mm512_loadu_pd(bmm_n.as_ptr().add(j + 1)), vpfr), v_cshift), v_s1);
        _mm512_storeu_pd(pmatch.as_mut_ptr().add(j), vpm);

        let v_bdg = _mm512_add_pd(
            _mm512_mul_pd(_mm512_mul_pd(vpm, v_qd2m), _mm512_loadu_pd(t_m2m.as_ptr().add(j))),
            _mm512_mul_pd(_mm512_mul_pd(_mm512_loadu_pd(bdg_n.as_ptr().add(j)), v_qd2d), v_s1),
        );
        _mm512_storeu_pd(bdg_c.as_mut_ptr().add(j), v_bdg);

        let v_bmi = _mm512_add_pd(
            _mm512_mul_pd(_mm512_mul_pd(vpm, v_qm2m), _mm512_loadu_pd(t_i2m.as_ptr().add(j))),
            _mm512_mul_pd(
                _mm512_mul_pd(_mm512_mul_pd(_mm512_loadu_pd(bmi_n.as_ptr().add(j)), v_qm2m), _mm512_loadu_pd(t_i2i.as_ptr().add(j))),
                v_s1,
            ),
        );
        _mm512_storeu_pd(bmi_c.as_mut_ptr().add(j), v_bmi);
        j += 8;
    }
    while j < end {
        let pm = bmm_n[j + 1] * pfr[j + 1] as f64 * cshift * s1;
        pmatch[j] = pm;
        bdg_c[j] = pm * q_d2m * t_m2m[j] + bdg_n[j] * q_d2d * s1;
        bmi_c[j] = pm * q_m2m * t_i2m[j] + bmi_n[j] * q_m2m * t_i2i[j] * s1;
        j += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn bwd_pass_c_avx512(
    jmin: usize,
    jhi: usize,
    pmatch: &[f64],
    bgd: &[f64],
    bim: &[f64],
    bdg_n: &[f64],
    bmi_n: &[f64],
    t_m2m: &[f64],
    t_m2d: &[f64],
    t_m2i: &[f64],
    q_m2m: f64,
    q_m2i: f64,
    q_m2d: f64,
    s1: f64,
    pfw: f64,
    bmm_c: &mut [f64],
    fmm_row: &mut [f64],
    update_post: bool,
) {
    use std::arch::x86_64::*;
    let v_qm2m = _mm512_set1_pd(q_m2m);
    let v_qm2i = _mm512_set1_pd(q_m2i);
    let v_qm2d = _mm512_set1_pd(q_m2d);
    let v_s1 = _mm512_set1_pd(s1);
    let v_pfw = _mm512_set1_pd(pfw);
    let end = jhi + 1;
    let mut j = jmin;
    while j + 8 <= end {
        let vt_m2m = _mm512_loadu_pd(t_m2m.as_ptr().add(j));
        let t0 = _mm512_mul_pd(_mm512_mul_pd(_mm512_loadu_pd(pmatch.as_ptr().add(j)), v_qm2m), vt_m2m);
        let t1 = _mm512_mul_pd(_mm512_loadu_pd(bgd.as_ptr().add(j + 1)), _mm512_loadu_pd(t_m2d.as_ptr().add(j)));
        let t2 = _mm512_mul_pd(_mm512_mul_pd(_mm512_loadu_pd(bim.as_ptr().add(j + 1)), v_qm2i), vt_m2m);
        let t3 = _mm512_mul_pd(_mm512_mul_pd(_mm512_loadu_pd(bdg_n.as_ptr().add(j)), v_qm2d), v_s1);
        let t4 = _mm512_mul_pd(
            _mm512_mul_pd(_mm512_mul_pd(_mm512_loadu_pd(bmi_n.as_ptr().add(j)), v_qm2m), _mm512_loadu_pd(t_m2i.as_ptr().add(j))),
            v_s1,
        );
        let b_mm = _mm512_add_pd(_mm512_add_pd(_mm512_add_pd(_mm512_add_pd(t0, t1), t2), t3), t4);
        _mm512_storeu_pd(bmm_c.as_mut_ptr().add(j), b_mm);
        if update_post {
            let f_ptr = fmm_row.as_mut_ptr().add(j);
            let r = _mm512_div_pd(_mm512_loadu_pd(f_ptr), v_pfw);
            _mm512_storeu_pd(f_ptr, _mm512_mul_pd(b_mm, r));
        }
        j += 8;
    }
    while j < end {
        let b_mm = pmatch[j] * q_m2m * t_m2m[j]
            + bgd[j + 1] * t_m2d[j]
            + bim[j + 1] * q_m2i * t_m2m[j]
            + bdg_n[j] * q_m2d * s1
            + bmi_n[j] * q_m2m * t_m2i[j] * s1;
        bmm_c[j] = b_mm;
        if update_post {
            let r = fmm_row[j] / pfw;
            fmm_row[j] = b_mm * r;
        }
        j += 1;
    }
}

thread_local! {
    static ALIGN_WORK: RefCell<AlignWork> = RefCell::new(AlignWork::default());
}

fn release_align_tls_local() {
    ALIGN_WORK.with(|cell| {
        *cell.borrow_mut() = AlignWork::default();
    });
}

fn mac_align(q: &mut Hmm, t: &mut Hmm) -> Result<Path, AlignError> {
    ALIGN_WORK.with(|cell| {
        let mut wk = cell.borrow_mut();
        mac_align_with(q, t, &mut wk)
    })
}

fn mac_align_with(q: &mut Hmm, t: &mut Hmm, wk: &mut AlignWork) -> Result<Path, AlignError> {
    let ql = q.l;
    let tl = t.l;
    // irep == 1 transition overrides
    {
        let a = &mut q.tr[0];
        a[M2D] = 0.0;
        a[M2I] = 0.0;
        a[I2M] = 0.0;
        a[I2I] = 0.0;
        a[D2M] = 0.0;
        a[D2D] = 0.0;
        let b = &mut t.tr[0];
        b[M2M] = 1.0;
        b[M2D] = 0.0;
        b[M2I] = 0.0;
        b[I2M] = 0.0;
        b[I2I] = 0.0;
        b[D2M] = 0.0;
        b[D2D] = 0.0;
        for tr in [&mut q.tr[ql], &mut t.tr[tl]] {
            tr[M2M] = 1.0;
            tr[M2D] = 0.0;
            tr[M2I] = 0.0;
            tr[I2M] = 0.0;
            tr[I2I] = 0.0;
            tr[D2M] = 1.0;
            tr[D2D] = 0.0;
        }
    }
    let mo = 60usize.min(((0.333f32 * ql.min(tl) as f32) as usize) + 1);
    let w = tl + 1;
    let cells = (ql + 1) * w;
    let w1 = w + 1;
    wk.ensure(ql, w);
    let tpt = &mut wk.tpt[..20 * w];
    for j in 1..=tl {
        for a in 0..20 {
            tpt[a * w + j] = t.p[j][a];
        }
    }
    let t_m2m = &mut wk.t_m2m[..w1];
    let t_m2d = &mut wk.t_m2d[..w1];
    let t_m2i = &mut wk.t_m2i[..w1];
    let t_i2m = &mut wk.t_i2m[..w1];
    let t_i2i = &mut wk.t_i2i[..w1];
    let t_d2m = &mut wk.t_d2m[..w1];
    let t_d2d = &mut wk.t_d2d[..w1];
    for j in 0..=tl {
        let tt = &t.tr[j];
        t_m2m[j] = tt[M2M] as f64;
        t_m2d[j] = tt[M2D] as f64;
        t_m2i[j] = tt[M2I] as f64;
        t_i2m[j] = tt[I2M] as f64;
        t_i2i[j] = tt[I2I] as f64;
        t_d2m[j] = tt[D2M] as f64;
        t_d2d[j] = tt[D2D] as f64;
    }
    let pmatch = &mut wk.pmatch[..w1];
    let simd_lvl = simd::level();
    let cshift = 2f64.powf(-0.01f32 as f64);
    let pfm = &mut wk.pfm[..cells];
    let fmm = &mut wk.fmm[..cells];
    let mut gd_p = &mut wk.gd_p[..w1];
    let mut gd_c = &mut wk.gd_c[..w1];
    let mut im_p = &mut wk.im_p[..w1];
    let mut im_c = &mut wk.im_c[..w1];
    let mut dg_p = &mut wk.dg_p[..w1];
    let mut mi_p = &mut wk.mi_p[..w1];
    let mut dg_c = &mut wk.dg_c[..w1];
    let mut mi_c = &mut wk.mi_c[..w1];
    let scale = &mut wk.scale[..ql + 2];
    gd_p.fill(0.0);
    gd_c.fill(0.0);
    im_p.fill(0.0);
    im_c.fill(0.0);
    dg_p.fill(0.0);
    mi_p.fill(0.0);
    dg_c.fill(0.0);
    mi_c.fill(0.0);
    scale.fill(1.0);
    // ---- Forward
    let tf = crate::pacc::now();
    let jmax1 = (tl as i64).min(1i64 - mo as i64 + tl as i64) as usize;
    {
        let (pr, _) = pfm.split_at_mut(2 * w);
        simd::pf_row_range(&q.p[1], tpt, w, 1, jmax1, &mut pr[w..2 * w]);
    }
    let qtr1 = q.tr[1];
    {
        let q1_m2i = qtr1[M2I] as f64;
        let q1_i2i = qtr1[I2I] as f64;
        fmm[w] = 0.0;
        for j in 1..=jmax1 {
            let pf = pfm[w + j];
            fmm[w + j] = (pf as f64) * cshift;
            mi_p[j] = 0.0;
            dg_p[j] = 0.0;
            let jm1 = j - 1;
            im_p[j] = fmm[w + jm1] * q1_m2i * t_m2m[jm1] + im_p[jm1] * q1_i2i * t_m2m[jm1];
            gd_p[j] = fmm[w + jm1] * t_m2d[jm1] + gd_p[jm1] * t_d2d[jm1];
        }
        if jmax1 < tl {
            fmm[w + jmax1 + 1..w + tl + 1].fill(0.0);
            mi_p[jmax1 + 1..=tl].fill(0.0);
            dg_p[jmax1 + 1..=tl].fill(0.0);
            im_p[jmax1 + 1..=tl].fill(0.0);
            gd_p[jmax1 + 1..=tl].fill(0.0);
        }
    }
    let mut scale_prod = 1.0f64;
    for i in 2..=ql {
        if scale_prod < f64::MIN_POSITIVE * 100.0 {
            scale_prod = 0.0;
        } else {
            scale_prod *= scale[i];
        }
        let jmin = 1i64.max(i as i64 + mo as i64 - ql as i64) as usize;
        let jmax = (tl as i64).min(i as i64 - mo as i64 + tl as i64) as usize;
        {
            let row = &mut pfm[i * w..(i + 1) * w];
            simd::pf_row_range(&q.p[i], tpt, w, jmin, jmax, row);
        }
        let si = scale[i];
        let qp = q.tr[i - 1];
        let qc = q.tr[i];
        let (fprev, fcur) = {
            let (a, b) = fmm.split_at_mut(i * w);
            (&a[(i - 1) * w..i * w], &mut b[..w])
        };
        let pfr = &pfm[i * w..(i + 1) * w];
        // j = 1
        if jmin > 1 {
            fcur[1..jmin].fill(0.0);
            mi_c[1..jmin].fill(0.0);
            dg_c[1..jmin].fill(0.0);
            im_c[1..jmin].fill(0.0);
            gd_c[1..jmin].fill(0.0);
        } else {
            fcur[1] = scale_prod * pfr[1] as f64 * cshift;
            im_c[1] = 0.0;
            gd_c[1] = 0.0;
            mi_c[1] = si
                * (fprev[1] * qp[M2M] as f64 * t_m2i[1]
                    + mi_p[1] * qp[M2M] as f64 * t_i2i[1]);
            dg_c[1] = si * (fprev[1] * qp[M2D] as f64 + dg_p[1] * qp[D2D] as f64);
        }
        let j0 = jmin.max(2);
        let (q_m2m, q_i2m, q_d2m, q_m2d, q_d2d) = (
            qp[M2M] as f64,
            qp[I2M] as f64,
            qp[D2M] as f64,
            qp[M2D] as f64,
            qp[D2D] as f64,
        );
        let (qc_m2i, qc_i2i) = (qc[M2I] as f64, qc[I2I] as f64);
        let pmax = if j0 <= jmax {
            #[cfg(target_arch = "x86_64")]
            let pm = match simd_lvl {
                Level::Avx512 => unsafe {
                    fwd_row_avx512(
                        j0, jmax, fprev, gd_p, im_p, dg_p, mi_p, pfr, t_m2m, t_d2m, t_i2m, t_m2i,
                        t_i2i, q_m2m, q_i2m, q_d2m, q_m2d, q_d2d, cshift, si, fcur, dg_c, mi_c,
                    )
                },
                Level::Avx2 => unsafe {
                    fwd_row_avx2(
                        j0, jmax, fprev, gd_p, im_p, dg_p, mi_p, pfr, t_m2m, t_d2m, t_i2m, t_m2i,
                        t_i2i, q_m2m, q_i2m, q_d2m, q_m2d, q_d2d, cshift, si, fcur, dg_c, mi_c,
                    )
                },
                Level::Scalar => {
                    let mut pmax = 0f64;
                    for j in j0..=jmax {
                        let jm1 = j - 1;
                        let sum = fprev[jm1] * q_m2m * t_m2m[jm1]
                            + gd_p[jm1] * q_m2m * t_d2m[jm1]
                            + im_p[jm1] * q_i2m * t_m2m[jm1]
                            + dg_p[jm1] * q_d2m * t_m2m[jm1]
                            + mi_p[jm1] * q_m2m * t_i2m[jm1];
                        let mm = pfr[j] as f64 * cshift * si * sum;
                        dg_c[j] = si * (fprev[j] * q_m2d + dg_p[j] * q_d2d);
                        mi_c[j] = si * (fprev[j] * q_m2m * t_m2i[j] + mi_p[j] * q_m2m * t_i2i[j]);
                        fcur[j] = mm;
                        if mm > pmax {
                            pmax = mm;
                        }
                    }
                    pmax
                }
            };
            #[cfg(not(target_arch = "x86_64"))]
            let pm = {
                let mut pmax = 0f64;
                for j in j0..=jmax {
                    let jm1 = j - 1;
                    let sum = fprev[jm1] * q_m2m * t_m2m[jm1]
                        + gd_p[jm1] * q_m2m * t_d2m[jm1]
                        + im_p[jm1] * q_i2m * t_m2m[jm1]
                        + dg_p[jm1] * q_d2m * t_m2m[jm1]
                        + mi_p[jm1] * q_m2m * t_i2m[jm1];
                    let mm = pfr[j] as f64 * cshift * si * sum;
                    dg_c[j] = si * (fprev[j] * q_m2d + dg_p[j] * q_d2d);
                    mi_c[j] = si * (fprev[j] * q_m2m * t_m2i[j] + mi_p[j] * q_m2m * t_i2i[j]);
                    fcur[j] = mm;
                    if mm > pmax {
                        pmax = mm;
                    }
                }
                pmax
            };
            // Tight sequential recurrence for gd_c and im_c over L1-resident fcur.
            let mut gd_left = gd_c[j0 - 1];
            let mut im_left = im_c[j0 - 1];
            for j in j0..=jmax {
                let jm1 = j - 1;
                let mm_left = fcur[jm1];
                let g = mm_left * t_m2d[jm1] + gd_left * t_d2d[jm1];
                let ii = mm_left * qc_m2i * t_m2m[jm1] + im_left * qc_i2i * t_m2m[jm1];
                gd_c[j] = g;
                im_c[j] = ii;
                gd_left = g;
                im_left = ii;
            }
            pm
        } else {
            0.0f64
        };
        if jmax < tl {
            fcur[jmax + 1..=tl].fill(0.0);
            mi_c[jmax + 1..=tl].fill(0.0);
            dg_c[jmax + 1..=tl].fill(0.0);
            im_c[jmax + 1..=tl].fill(0.0);
            gd_c[jmax + 1..=tl].fill(0.0);
        }
        scale[i + 1] = 1.0 / (pmax + 1.0);
        std::mem::swap(&mut gd_p, &mut gd_c);
        std::mem::swap(&mut im_p, &mut im_c);
        std::mem::swap(&mut dg_p, &mut dg_c);
        std::mem::swap(&mut mi_p, &mut mi_c);
    }
    // Pforward (global)
    let mut pfw = 0.0f64;
    for i in 1..ql {
        pfw = (pfw + fmm[i * w + tl]) * scale[i + 1];
    }
    for j in 1..=tl {
        pfw += fmm[ql * w + j];
    }
    pfw *= scale[ql + 1];
    let mut score = log2_hh(pfw as f32) - 10.0f32;
    for i in 1..=ql + 1 {
        score -= log2_hh(scale[i] as f32);
    }
    if score.is_nan() || score.is_infinite() || pfw.is_nan() || pfw.is_infinite() {
        return Err(AlignError::NumericOverflow);
    }
    crate::pacc::add(&crate::pacc::FWD, tf);
    // ---- Backward (posterior written into fmm)
    let tb = crate::pacc::now();
    let mut bmm_n = &mut wk.bmm_n[..w1];
    let mut bmm_c = &mut wk.bmm_c[..w1];
    let bgd = &mut wk.bgd[..w1];
    let bim = &mut wk.bim[..w1];
    let mut bdg_n = &mut wk.bdg_n[..w1];
    let mut bmi_n = &mut wk.bmi_n[..w1];
    let mut bdg_c = &mut wk.bdg_c[..w1];
    let mut bmi_c = &mut wk.bmi_c[..w1];
    let jmin_ql = 1i64.max(ql as i64 + mo as i64 - ql as i64) as usize;
    bmm_n[1..jmin_ql].fill(0.0);
    bmm_n[jmin_ql..=tl].fill(scale[ql + 1]);
    bdg_n[1..=tl].fill(0.0);
    bmi_n[1..=tl].fill(0.0);
    let fast_post = pfw > 0.0 && pfw.is_finite();
    if fast_post {
        for j in jmin_ql..=tl {
            let r = fmm[ql * w + j] / pfw;
            fmm[ql * w + j] = bmm_n[j] * r;
        }
    } else {
        for j in 1..=tl {
            let r = fmm[ql * w + j] / pfw;
            fmm[ql * w + j] = bmm_n[j] * r;
        }
    }
    let mut scale_prod = scale[ql + 1];
    let mut last_others = 0.0f64;
    let mut i = ql;
    while i > 1 {
        i -= 1;
        scale_prod *= scale[i + 1];
        let s1 = scale[i + 1];
        let jmin = 1i64.max(i as i64 + mo as i64 - ql as i64) as usize;
        let jmax = (tl as i64).min(i as i64 - mo as i64 + tl as i64) as usize;
        if jmax < tl {
            bmm_c[jmax + 1..=tl].fill(0.0);
            bgd[jmax + 1..=tl].fill(0.0);
            bim[jmax + 1..=tl].fill(0.0);
            bdg_c[jmax + 1..=tl].fill(0.0);
            bmi_c[jmax + 1..=tl].fill(0.0);
        } else {
            bmm_c[tl] = scale_prod;
            bim[tl] = 0.0;
            bmi_c[tl] = 0.0;
            bdg_c[tl] = 0.0;
            bgd[tl] = 0.0;
        }
        let qt = q.tr[i];
        let (q_m2m, q_m2d, q_m2i, q_i2m, q_i2i, q_d2m, q_d2d) = (
            qt[M2M] as f64,
            qt[M2D] as f64,
            qt[M2I] as f64,
            qt[I2M] as f64,
            qt[I2I] as f64,
            qt[D2M] as f64,
            qt[D2D] as f64,
        );
        let pfr = &pfm[(i + 1) * w..(i + 2) * w];
        let jhi = jmax.min(tl - 1);
        let fmm_row = &mut fmm[i * w..(i + 1) * w];
        if jmin <= jhi {
            #[cfg(target_arch = "x86_64")]
            match simd_lvl {
                Level::Avx512 => unsafe {
                    bwd_pass_a_avx512(
                        jmin, jhi, bmm_n, pfr, bdg_n, bmi_n, t_m2m, t_i2m, t_i2i, q_m2m, q_d2m,
                        q_d2d, cshift, s1, pmatch, bdg_c, bmi_c,
                    );
                },
                Level::Avx2 => unsafe {
                    bwd_pass_a_avx2(
                        jmin, jhi, bmm_n, pfr, bdg_n, bmi_n, t_m2m, t_i2m, t_i2i, q_m2m, q_d2m,
                        q_d2d, cshift, s1, pmatch, bdg_c, bmi_c,
                    );
                },
                Level::Scalar => {
                    for j in jmin..=jhi {
                        let pm = bmm_n[j + 1] * pfr[j + 1] as f64 * cshift * s1;
                        pmatch[j] = pm;
                        bdg_c[j] = pm * q_d2m * t_m2m[j] + bdg_n[j] * q_d2d * s1;
                        bmi_c[j] = pm * q_m2m * t_i2m[j] + bmi_n[j] * q_m2m * t_i2i[j] * s1;
                    }
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            for j in jmin..=jhi {
                let pm = bmm_n[j + 1] * pfr[j + 1] as f64 * cshift * s1;
                pmatch[j] = pm;
                bdg_c[j] = pm * q_d2m * t_m2m[j] + bdg_n[j] * q_d2d * s1;
                bmi_c[j] = pm * q_m2m * t_i2m[j] + bmi_n[j] * q_m2m * t_i2i[j] * s1;
            }
            let mut j = jhi + 1;
            while j > jmin {
                j -= 1;
                let pm = pmatch[j];
                bgd[j] = pm * q_m2m * t_d2m[j] + bgd[j + 1] * t_d2d[j];
                bim[j] = pm * q_i2m * t_m2m[j] + bim[j + 1] * q_i2i * t_m2m[j];
            }
            #[cfg(target_arch = "x86_64")]
            match simd_lvl {
                Level::Avx512 => unsafe {
                    bwd_pass_c_avx512(
                        jmin, jhi, pmatch, bgd, bim, bdg_n, bmi_n, t_m2m, t_m2d, t_m2i, q_m2m,
                        q_m2i, q_m2d, s1, pfw, bmm_c, fmm_row, fast_post,
                    );
                },
                Level::Avx2 => unsafe {
                    bwd_pass_c_avx2(
                        jmin, jhi, pmatch, bgd, bim, bdg_n, bmi_n, t_m2m, t_m2d, t_m2i, q_m2m,
                        q_m2i, q_m2d, s1, pfw, bmm_c, fmm_row, fast_post,
                    );
                },
                Level::Scalar => {
                    for j in jmin..=jhi {
                        let b_mm = pmatch[j] * q_m2m * t_m2m[j]
                            + bgd[j + 1] * t_m2d[j]
                            + bim[j + 1] * q_m2i * t_m2m[j]
                            + bdg_n[j] * q_m2d * s1
                            + bmi_n[j] * q_m2m * t_m2i[j] * s1;
                        bmm_c[j] = b_mm;
                        if fast_post {
                            let r = fmm_row[j] / pfw;
                            fmm_row[j] = b_mm * r;
                        }
                    }
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            for j in jmin..=jhi {
                let b_mm = pmatch[j] * q_m2m * t_m2m[j]
                    + bgd[j + 1] * t_m2d[j]
                    + bim[j + 1] * q_m2i * t_m2m[j]
                    + bdg_n[j] * q_m2d * s1
                    + bmi_n[j] * q_m2m * t_m2i[j] * s1;
                bmm_c[j] = b_mm;
                if fast_post {
                    let r = fmm_row[j] / pfw;
                    fmm_row[j] = b_mm * r;
                }
            }
        }
        if jmin > 1 {
            bmm_c[1..jmin].fill(0.0);
            bgd[1..jmin].fill(0.0);
            bim[1..jmin].fill(0.0);
            bdg_c[1..jmin].fill(0.0);
            bmi_c[1..jmin].fill(0.0);
        }
        if fast_post {
            if jmax == tl {
                let r = fmm_row[tl] / pfw;
                fmm_row[tl] = bmm_c[tl] * r;
            }
        } else {
            for j in 1..=tl {
                let r = fmm_row[j] / pfw;
                fmm_row[j] = bmm_c[j] * r;
            }
        }
        if i == 1 {
            last_others = bmi_c[1] + bim[1] + bdg_c[1] + bgd[1];
        }
        std::mem::swap(&mut bmm_n, &mut bmm_c);
        std::mem::swap(&mut bdg_n, &mut bdg_c);
        std::mem::swap(&mut bmi_n, &mut bmi_c);
    }
    if (fmm[w + 1] + last_others).is_infinite() {
        return Err(AlignError::NumericOverflow);
    }
    crate::pacc::add(&crate::pacc::BWD, tb);
    // ---- MAC
    let tm = crate::pacc::now();
    let post = &fmm[..];
    let bt = &mut wk.bt[..cells];
    let mut sp = &mut wk.sp[..w1];
    let mut sc = &mut wk.sc[..w1];
    sp.fill(0.0);
    sc.fill(0.0);
    let mut score_mac = -(i32::MAX as f64);
    let (mut i2, mut j2) = (0usize, 0usize);
    for i in 1..=ql {
        let jmin = 1i64.max(i as i64 + mo as i64 - ql as i64) as usize;
        let jmax = (tl as i64).min(i as i64 - mo as i64 + tl as i64) as usize;
        sc[jmin - 1] = 0.0;
        if jmax < tl {
            sp[jmax] = 0.0;
        }
        let prow = &post[i * w..(i + 1) * w];
        let brow = &mut bt[i * w..(i + 1) * w];
        if i < ql {
            for j in jmin..=jmax {
                let b = prow[j];
                let v1 = b;
                let v2 = sp[j - 1] + b;
                let v3 = sp[j];
                let v4 = sc[j - 1];
                let (mut m, mut st) = if v1 > v2 { (v1, STOP) } else { (v2, MM) };
                if v3 > m {
                    m = v3;
                    st = MI;
                }
                if v4 > m {
                    m = v4;
                    st = IM;
                }
                sc[j] = m;
                brow[j] = st;
            }
        } else {
            for j in jmin..=jmax {
                let b = prow[j];
                let v1 = b;
                let v2 = sp[j - 1] + b;
                let v3 = sp[j];
                let v4 = sc[j - 1];
                let (mut m, mut st) = if v1 > v2 { (v1, STOP) } else { (v2, MM) };
                if v3 > m {
                    m = v3;
                    st = MI;
                }
                if v4 > m {
                    m = v4;
                    st = IM;
                }
                sc[j] = m;
                brow[j] = st;
                if m > score_mac {
                    i2 = i;
                    j2 = j;
                    score_mac = m;
                }
            }
        }
        sc[jmax + 1..=tl].fill(0.0);
        if sc[jmax] > score_mac {
            i2 = i;
            j2 = jmax;
            score_mac = sc[jmax];
        }
        std::mem::swap(&mut sp, &mut sc);
    }
    // ---- BacktraceMAC
    for i in 0..=ql {
        bt[i * w + 1] = STOP;
    }
    for j in 1..=tl {
        bt[w + j] = STOP;
    }
    let mut steps = Vec::new();
    let (mut i, mut j) = (i2, j2);
    loop {
        let st = bt[i * w + j];
        steps.push((st, i, j));
        match st {
            MM => {
                i -= 1;
                j -= 1;
            }
            IM => j -= 1,
            MI => i -= 1,
            _ => break,
        }
    }
    let last = steps.len() - 1;
    steps[last].0 = MM;
    let (i1, j1) = (steps[last].1, steps[last].2);
    crate::pacc::add(&crate::pacc::MAC, tm);
    Ok(Path {
        steps,
        i1,
        j1,
        i2,
        j2,
    })
}

struct Half<'a> {
    seq: &'a [Vec<u8>],
    m: Vec<Vec<usize>>,
    s: Vec<Vec<u8>>,
    pos: usize,
    inserts: bool,
}

impl<'a> Half<'a> {
    fn new(seq: &'a [Vec<u8>], l: usize, inserts: bool, cap: usize) -> Half<'a> {
        let m = if inserts {
            seq.iter()
                .map(|s| {
                    let mut m = vec![0usize; l + 2];
                    let mut i = 1;
                    let mut mm = 1;
                    while mm < s.len() {
                        let c = s[mm];
                        if match_chr(c) == c {
                            if i < m.len() {
                                m[i] = mm;
                            }
                            i += 1;
                        }
                        mm += 1;
                    }
                    if i < m.len() {
                        m[i] = mm;
                    }
                    m
                })
                .collect()
        } else {
            Vec::new()
        };
        Half {
            seq,
            m,
            s: (0..seq.len()).map(|_| Vec::with_capacity(cap)).collect(),
            pos: 0,
            inserts,
        }
    }
    #[inline]
    fn mpos(&self, k: usize, i: usize) -> usize {
        if self.inserts {
            self.m[k][i]
        } else {
            i
        }
    }
    fn add_column(&mut self, i: usize) {
        for k in 0..self.s.len() {
            let c = self.seq[k][self.mpos(k, i)];
            self.s[k].push(c);
        }
        self.pos += 1;
    }
    fn add_char(&mut self, c: u8) {
        for s in self.s.iter_mut() {
            s.push(c);
        }
        self.pos += 1;
    }
    fn add_inserts_fill(&mut self, i: usize) {
        if self.inserts {
            for k in 0..self.s.len() {
                let (a, b) = (self.m[k][i] + 1, self.m[k][i + 1]);
                for mm in a..b {
                    let c = self.seq[k][mm];
                    self.s[k].push(c);
                }
            }
        }
        let mut pos = 0;
        for s in &self.s {
            pos = pos.max(s.len());
        }
        for s in self.s.iter_mut() {
            while s.len() < pos {
                s.push(b'.');
            }
        }
        self.pos = pos;
    }
}

fn add_gaps(qa: &mut Half, ta: &mut Half) {
    while qa.pos < ta.pos {
        qa.add_char(b'.');
    }
    while ta.pos < qa.pos {
        ta.add_char(b'.');
    }
}

fn add_columns(qa: &mut Half, ta: &mut Half, i: usize, j: usize, prev: u8, state: u8) {
    match state {
        MM => {
            add_gaps(qa, ta);
            qa.add_column(i);
            ta.add_column(j);
            qa.add_inserts_fill(i);
            ta.add_inserts_fill(j);
        }
        IM => {
            if prev == MI {
                add_gaps(qa, ta);
            }
            ta.add_column(j);
            ta.add_inserts_fill(j);
        }
        MI => {
            if prev == IM {
                add_gaps(qa, ta);
            }
            qa.add_column(i);
            qa.add_inserts_fill(i);
        }
        _ => {}
    }
}

/// Align profile `qp` (query) with `tp` (template); returns the new rows for q and t.
pub fn hhalign_pair(
    qp: &[&[u8]],
    tp: &[&[u8]],
) -> Result<(Vec<Vec<u8>>, Vec<Vec<u8>>), AlignError> {
    let par = PROTEIN_PARAMS;
    let th = crate::pacc::now();
    let (mut q, mut t) = if qp.len() + tp.len() > 64 {
        rayon::join(|| build_hmm(qp, &par), || build_hmm(tp, &par))
    } else {
        (build_hmm(qp, &par), build_hmm(tp, &par))
    };
    neutralize_tags(&mut q);
    include_null(&q, &mut t);
    crate::pacc::add(&crate::pacc::HMM, th);
    let path = mac_align(&mut q, &mut t)?;
    let tasm = crate::pacc::now();
    let cap = q.l + t.l + 8;
    let mut qa = Half::new(&q.seq, q.l, q.has_inserts, cap);
    let mut ta = Half::new(&t.seq, t.l, t.has_inserts, cap);
    let (i1, j1, i2, j2) = (path.i1, path.j1, path.i2, path.j2);
    if i1 == 1 && j1 == 1 {
    } else if i1 == 1 {
        for j in 1..j1 {
            add_columns(&mut qa, &mut ta, 0, j, MM, IM);
        }
    } else if j1 == 1 {
        for i in 1..i1 {
            add_columns(&mut qa, &mut ta, i, 0, MM, MI);
        }
    } else {
        return Err(AlignError::TruncatedBoth);
    }
    let mut state = MM;
    for &(st, i, j) in path.steps.iter().rev() {
        let prev = state;
        state = st;
        add_columns(&mut qa, &mut ta, i, j, prev, state);
    }
    if q.l == i2 && t.l == j2 {
    } else if q.l == i2 {
        for j in j2 + 1..=t.l {
            add_columns(&mut qa, &mut ta, 0, j, MM, IM);
        }
    } else if t.l == j2 {
        for i in i2 + 1..=q.l {
            add_columns(&mut qa, &mut ta, i, 0, MM, MI);
        }
    } else {
        return Err(AlignError::TruncatedBoth);
    }
    add_gaps(&mut qa, &mut ta);
    let fix = |mut v: Vec<Vec<u8>>| -> Vec<Vec<u8>> {
        for s in v.iter_mut() {
            for c in s.iter_mut() {
                if *c == b'.' {
                    *c = b'-';
                }
            }
        }
        v
    };
    let r = (fix(qa.s), fix(ta.s));
    crate::pacc::add(&crate::pacc::ASM, tasm);
    Ok(r)
}

struct Profile {
    members: Vec<usize>,
    rows: Vec<Vec<u8>>,
}

fn merge(mut l: Profile, mut r: Profile) -> Profile {
    if l.rows.len() == 1 && r.rows.len() == 1 {
        let (a, b) = (&mut l.rows[0], &mut r.rows[0]);
        if a[0] == b'X' && b[0] == b'X' {
            a[0] = b'N';
            b[0] = b'N';
        }
        let (la, lb) = (a.len(), b.len());
        if a[la - 1] == b'X' && b[lb - 1] == b'X' {
            a[la - 1] = b'N';
            b[lb - 1] = b'N';
        }
    }
    let len1 = l.rows[0].len();
    let len2 = r.rows[0].len();
    let lref: Vec<&[u8]> = l.rows.iter().map(|v| v.as_slice()).collect();
    let rref: Vec<&[u8]> = r.rows.iter().map(|v| v.as_slice()).collect();
    let (lrows, rrows) = if len1 < len2 {
        let (a, b) = hhalign_pair(&lref, &rref).unwrap_or_else(|e| fail(e));
        (a, b)
    } else {
        let (a, b) = hhalign_pair(&rref, &lref).unwrap_or_else(|e| fail(e));
        (b, a)
    };
    let mut members = std::mem::take(&mut l.members);
    members.extend_from_slice(&r.members);
    let mut rows = lrows;
    rows.extend(rrows);
    Profile { members, rows }
}

fn fail(e: AlignError) -> (Vec<Vec<u8>>, Vec<Vec<u8>>) {
    panic!(
        "profile alignment failed ({:?}); the Viterbi fallback of upstream is not implemented",
        e
    );
}

/// Progressive alignment along the guide tree. `seqs` are sanitised sequences.
/// A merge is scheduled as soon as both children are ready (no level barriers); every merge is
/// deterministic, so the result does not depend on the scheduling.
pub fn progressive(seqs: Vec<Vec<u8>>, tree: &Tree) -> Vec<Vec<u8>> {
    use std::sync::atomic::{AtomicU8, Ordering};
    use std::sync::Mutex;
    let n = seqs.len();
    let nn = tree.nodes.len();
    let mut parent = vec![usize::MAX; nn];
    for (nd, node) in tree.nodes.iter().enumerate() {
        if let TNode::Inner(a, b) = *node {
            parent[a] = nd;
            parent[b] = nd;
        }
    }
    let slots: Vec<Mutex<Option<Profile>>> = (0..nn).map(|_| Mutex::new(None)).collect();
    let pending: Vec<AtomicU8> = (0..nn).map(|_| AtomicU8::new(2)).collect();
    let mut seqs: Vec<Option<Vec<u8>>> = seqs.into_iter().map(Some).collect();
    let mut ready = Vec::new();
    for (nd, node) in tree.nodes.iter().enumerate() {
        if let TNode::Leaf(id) = *node {
            *slots[nd].lock().unwrap() = Some(Profile {
                members: vec![id],
                rows: vec![seqs[id].take().unwrap()],
            });
            let p = parent[nd];
            if p != usize::MAX && pending[p].fetch_sub(1, Ordering::AcqRel) == 1 {
                ready.push(p);
            }
        }
    }
    fn run<'s>(
        mut nd: usize,
        tree: &'s Tree,
        parent: &'s [usize],
        slots: &'s [Mutex<Option<Profile>>],
        pending: &'s [AtomicU8],
    ) {
        loop {
            let (a, b) = match tree.nodes[nd] {
                TNode::Inner(a, b) => (a, b),
                _ => unreachable!(),
            };
            let pa = slots[a].lock().unwrap().take().unwrap();
            let pb = slots[b].lock().unwrap().take().unwrap();
            let m = merge(pa, pb);
            *slots[nd].lock().unwrap() = Some(m);
            let p = parent[nd];
            if p != usize::MAX && pending[p].fetch_sub(1, Ordering::AcqRel) == 1 {
                nd = p;
            } else {
                break;
            }
        }
    }
    {
        let (parent, slots, pending) = (&parent[..], &slots[..], &pending[..]);
        rayon::scope(|sc| {
            for nd in ready {
                sc.spawn(move |_| run(nd, tree, parent, slots, pending));
            }
        });
    }
    rayon::broadcast(|_| {
        release_align_tls_local();
        crate::ftw::release_work_local();
    });
    release_align_tls_local();
    crate::ftw::release_work_local();
    let root = slots[tree.root].lock().unwrap().take().unwrap();
    let mut out: Vec<Vec<u8>> = vec![Vec::new(); n];
    for (m, r) in root.members.into_iter().zip(root.rows) {
        out[m] = r;
    }
    out
}
