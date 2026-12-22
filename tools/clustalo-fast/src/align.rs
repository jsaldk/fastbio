//! HHalign profile-profile alignment as used by Clustal Omega: lin-space Forward/Backward,
//! Maximum-ACcuracy (MAC) alignment, MAC backtrace and FullAlignment merging
//! (hhhit-C.h, hhfullalignment-C.h, hhhalfalignment-C.h), plus the progressive driver
//! (HHalignWrapper).

use crate::hhmath::*;
use crate::hmm::*;
use crate::tree::{TNode, Tree};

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

/// Compute a row of ProbFwd values for query column qi against all template columns 1..=tl,
/// using the transposed template profile tpt[a*(tl+1)+j]; out[j] for j in 1..=tl.
#[inline]
fn pf_row(qi: &[f32; 20], tpt: &[f32], w: usize, out: &mut [f32]) {
    crate::simd::pf_row(qi, tpt, w, out);
}

fn mac_align(q: &mut Hmm, t: &mut Hmm) -> Result<Path, AlignError> {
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
    // cell_off only in the two corners (global alignment, no self, no exclstr)
    let off = |i: usize, j: usize| -> bool {
        (i < mo && (j as i64) >= i as i64 - mo as i64 + tl as i64 + 1 && j <= tl)
            || (i + mo >= ql + 1
                && i <= ql
                && j >= 1
                && (j as i64) < i as i64 + mo as i64 - ql as i64)
    };
    let w = tl + 1;
    // transposed template profile
    let mut tpt = vec![0f32; 20 * w];
    for j in 1..=tl {
        for a in 0..20 {
            tpt[a * w + j] = t.p[j][a];
        }
    }
    let ttr: Vec<[f32; NTR]> = t.tr.clone();
    let cshift = 2f64.powf(-0.01f32 as f64);
    let mut pfm = vec![0f32; (ql + 1) * w]; // ProbFwd matrix
    let mut fmm = vec![0f64; (ql + 1) * w];
    let mut gd = vec![0f64; w];
    let mut im = vec![0f64; w];
    let mut dg_p = vec![0f64; w];
    let mut mi_p = vec![0f64; w];
    let mut dg_c = vec![0f64; w];
    let mut mi_c = vec![0f64; w];
    let mut scale = vec![1f64; ql + 2];
    // ---- Forward
    let tf = std::time::Instant::now();
    {
        let (pr, _) = pfm.split_at_mut(2 * w);
        pf_row(&q.p[1], &tpt, w, &mut pr[w..2 * w]);
    }
    let qtr1 = q.tr[1];
    for j in 1..=tl {
        if off(1, j) {
            fmm[w + j] = 0.0;
            mi_p[j] = 0.0;
            dg_p[j] = 0.0;
            im[j] = 0.0;
            gd[j] = 0.0;
        } else {
            let pf = pfm[w + j];
            fmm[w + j] = (pf as f64) * cshift * 1.0f64;
            mi_p[j] = 0.0;
            dg_p[j] = 0.0;
            let tt = &ttr[j - 1];
            im[j] = fmm[w + j - 1] * qtr1[M2I] as f64 * tt[M2M] as f64
                + im[j - 1] * qtr1[I2I] as f64 * tt[M2M] as f64;
            gd[j] = fmm[w + j - 1] * tt[M2D] as f64 + gd[j - 1] * tt[D2D] as f64;
        }
    }
    let mut scale_prod = 1.0f64;
    for i in 2..=ql {
        if scale_prod < f64::MIN_POSITIVE * 100.0 {
            scale_prod = 0.0;
        } else {
            scale_prod *= scale[i];
        }
        {
            let row = &mut pfm[i * w..(i + 1) * w];
            pf_row(&q.p[i], &tpt, w, row);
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
        let gd_prev1 = gd[1];
        let im_prev1 = im[1];
        let _ = (gd_prev1, im_prev1);
        let mut gd_left; // F_GD[i][j-1]
        let mut im_left;
        let mut mm_left;
        // keep previous-row GD/IM for diagonal use
        let gd_prev = gd.clone();
        let im_prev = im.clone();
        if off(i, 1) {
            fcur[1] = 0.0;
            mi_c[1] = 0.0;
            dg_c[1] = 0.0;
            im[1] = 0.0;
            gd[1] = 0.0;
        } else {
            fcur[1] = scale_prod * pfr[1] as f64 * 1.0f64 * cshift * 1.0f64;
            im[1] = 0.0;
            gd[1] = 0.0;
            let tt = &ttr[1];
            mi_c[1] = si
                * (fprev[1] * qp[M2M] as f64 * tt[M2I] as f64
                    + mi_p[1] * qp[M2M] as f64 * tt[I2I] as f64);
            dg_c[1] = si * (fprev[1] * qp[M2D] as f64 + dg_p[1] * qp[D2D] as f64);
        }
        mm_left = fcur[1];
        gd_left = gd[1];
        im_left = im[1];
        let mut pmax = 0f64;
        let (q_m2m, q_i2m, q_d2m, q_m2d, q_d2d) = (
            qp[M2M] as f64,
            qp[I2M] as f64,
            qp[D2M] as f64,
            qp[M2D] as f64,
            qp[D2D] as f64,
        );
        let (qc_m2i, qc_i2i) = (qc[M2I] as f64, qc[I2I] as f64);
        for j in 2..=tl {
            if off(i, j) {
                fcur[j] = 0.0;
                mi_c[j] = 0.0;
                dg_c[j] = 0.0;
                im[j] = 0.0;
                gd[j] = 0.0;
            } else {
                let tp = &ttr[j - 1];
                let tc = &ttr[j];
                let (tp_m2m, tp_d2m, tp_i2m, tp_m2d, tp_d2d) = (
                    tp[M2M] as f64,
                    tp[D2M] as f64,
                    tp[I2M] as f64,
                    tp[M2D] as f64,
                    tp[D2D] as f64,
                );
                let sum = 0.0f64
                    + fprev[j - 1] * q_m2m * tp_m2m
                    + gd_prev[j - 1] * q_m2m * tp_d2m
                    + im_prev[j - 1] * q_i2m * tp_m2m
                    + dg_p[j - 1] * q_d2m * tp_m2m
                    + mi_p[j - 1] * q_m2m * tp_i2m;
                let mm = pfr[j] as f64 * cshift * 1.0f64 * si * sum;
                let g = mm_left * tp_m2d + gd_left * tp_d2d + 0.0;
                let ii = mm_left * qc_m2i * tp_m2m + im_left * qc_i2i * tp_m2m + 0.0;
                dg_c[j] = si * (fprev[j] * q_m2d + dg_p[j] * q_d2d);
                mi_c[j] =
                    si * (fprev[j] * q_m2m * tc[M2I] as f64 + mi_p[j] * q_m2m * tc[I2I] as f64);
                fcur[j] = mm;
                gd[j] = g;
                im[j] = ii;
                if mm > pmax {
                    pmax = mm;
                }
            }
            mm_left = fcur[j];
            gd_left = gd[j];
            im_left = im[j];
        }
        scale[i + 1] = 1.0 / (pmax + 1.0);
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
    let tb = std::time::Instant::now();
    let mut bmm_n = vec![0f64; w + 1];
    let mut bmm_c = vec![0f64; w + 1];
    let mut bgd = vec![0f64; w + 1];
    let mut bim = vec![0f64; w + 1];
    let mut bdg_n = vec![0f64; w + 1];
    let mut bmi_n = vec![0f64; w + 1];
    let mut bdg_c = vec![0f64; w + 1];
    let mut bmi_c = vec![0f64; w + 1];
    for j in 1..=tl {
        bmm_n[j] = if off(ql, j) { 0.0 } else { scale[ql + 1] };
        bdg_n[j] = 0.0;
        bmi_n[j] = 0.0;
    }
    for j in 1..=tl {
        let r = fmm[ql * w + j] / pfw;
        fmm[ql * w + j] = bmm_n[j] * r;
    }
    let mut scale_prod = scale[ql + 1];
    let mut last_others = 0.0f64;
    let mut i = ql;
    while i > 1 {
        i -= 1;
        scale_prod *= scale[i + 1];
        let s1 = scale[i + 1];
        bmm_c[tl] = if off(i, tl) { 0.0 } else { scale_prod };
        bim[tl] = 0.0;
        bmi_c[tl] = 0.0;
        bdg_c[tl] = 0.0;
        bgd[tl] = 0.0;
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
        let mut j = tl;
        while j > 1 {
            j -= 1;
            if off(i, j) {
                bmm_c[j] = 0.0;
                bgd[j] = 0.0;
                bim[j] = 0.0;
                bdg_c[j] = 0.0;
                bmi_c[j] = 0.0;
            } else {
                let tt = &ttr[j];
                let (t_m2m, t_m2d, t_m2i, t_i2m, t_i2i, t_d2m, t_d2d) = (
                    tt[M2M] as f64,
                    tt[M2D] as f64,
                    tt[M2I] as f64,
                    tt[I2M] as f64,
                    tt[I2I] as f64,
                    tt[D2M] as f64,
                    tt[D2D] as f64,
                );
                let pmatch = bmm_n[j + 1] * pfr[j + 1] as f64 * 1.0f64 * cshift * s1;
                let b_mm = 0.0f64
                    + pmatch * q_m2m * t_m2m
                    + bgd[j + 1] * t_m2d
                    + bim[j + 1] * q_m2i * t_m2m
                    + bdg_n[j] * q_m2d * s1
                    + bmi_n[j] * q_m2m * t_m2i * s1;
                let b_gd = pmatch * q_m2m * t_d2m + bgd[j + 1] * t_d2d;
                let b_im = pmatch * q_i2m * t_m2m + bim[j + 1] * q_i2i * t_m2m;
                let b_dg = pmatch * q_d2m * t_m2m + bdg_n[j] * q_d2d * s1;
                let b_mi = pmatch * q_m2m * t_i2m + bmi_n[j] * q_m2m * t_i2i * s1;
                bmm_c[j] = b_mm;
                bgd[j] = b_gd;
                bim[j] = b_im;
                bdg_c[j] = b_dg;
                bmi_c[j] = b_mi;
            }
        }
        for j in 1..=tl {
            let r = fmm[i * w + j] / pfw;
            fmm[i * w + j] = bmm_c[j] * r;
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
    let tm = std::time::Instant::now();
    let post = &fmm;
    let mut bt = vec![0u8; (ql + 1) * w];
    let mut sp = vec![0f64; w + 1];
    let mut sc = vec![0f64; w + 1];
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
        for j in jmin..=jmax {
            let b = prow[j];
            let v1 = b - 0.0;
            let v2 = sp[j - 1] + b - 0.0;
            let v3 = sp[j] - 0.5 * 0.0;
            let v4 = sc[j - 1] - 0.5 * 0.0;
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
            if m > score_mac && i == ql {
                i2 = i;
                j2 = j;
                score_mac = m;
            }
        }
        for j in jmax + 1..=tl {
            sc[j] = 0.0;
        }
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
    let th = std::time::Instant::now();
    let (mut q, mut t) = if qp.len() + tp.len() > 64 {
        rayon::join(|| build_hmm(qp, &par), || build_hmm(tp, &par))
    } else {
        (build_hmm(qp, &par), build_hmm(tp, &par))
    };
    neutralize_tags(&mut q);
    include_null(&q, &mut t);
    crate::pacc::add(&crate::pacc::HMM, th);
    let path = mac_align(&mut q, &mut t)?;
    let tasm = std::time::Instant::now();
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
        sc: &rayon::Scope<'s>,
        nd: usize,
        tree: &'s Tree,
        parent: &'s [usize],
        slots: &'s [Mutex<Option<Profile>>],
        pending: &'s [AtomicU8],
    ) {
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
            sc.spawn(move |sc| run(sc, p, tree, parent, slots, pending));
        }
    }
    {
        let (parent, slots, pending) = (&parent[..], &slots[..], &pending[..]);
        rayon::scope(|sc| {
            for nd in ready {
                sc.spawn(move |sc| run(sc, nd, tree, parent, slots, pending));
            }
        });
    }
    let root = slots[tree.root].lock().unwrap().take().unwrap();
    let mut out: Vec<Vec<u8>> = vec![Vec::new(); n];
    for (m, r) in root.members.into_iter().zip(root.rows) {
        out[m] = r;
    }
    out
}
