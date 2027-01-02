//! Lane-parallel first-pass Viterbi (no excluded cells) for AVX-512 (16 templates per
//! vector) and AVX2 (8 templates per vector), selected at runtime.
//!
//! This is the upstream `Viterbi::AlignWithOutCellOff` kernel with the lane count as a
//! parameter: every lane executes exactly the scalar recurrence (same operation order,
//! `_mm_max_ps` semantics, degree-4 `log2f4`), so the result per template does not depend
//! on the vector width or on which templates share a batch. Templates shorter than the
//! batch are padded like `HMMSimd::MapHMMVector` (p = 0, transitions = -FLT_MAX); padded
//! columns can never produce the maximum, so they do not change any result.

use std::arch::x86_64::*;

/// Transition order used by the kernels (HMMSimd layout).
pub const T_I2I: usize = 0;
pub const T_M2I: usize = 1;
pub const T_M2M: usize = 2;
pub const T_M2D: usize = 3;
pub const T_D2M: usize = 4;
pub const T_D2D: usize = 5;
pub const T_I2M: usize = 6;

/// Convert HMM transitions (M2M M2I M2D I2M I2I D2M D2D) to the kernel order.
#[inline]
pub fn simd_tr(tr: &[f32; 7]) -> [f32; 7] {
    [tr[4], tr[1], tr[0], tr[2], tr[5], tr[6], tr[3]]
}

pub const S_STOP: u8 = 0;
pub const S_MM: u8 = 2;
pub const S_GD: u8 = 3;
pub const S_IM: u8 = 4;
pub const S_DG: u8 = 5;
pub const S_MI: u8 = 6;

/// Query profile in kernel layout.
pub struct QProfile {
    pub lq: usize,
    /// rows 0..=lq, 20 floats each
    pub p: Vec<f32>,
    /// rows 0..=lq, 7 floats each (kernel order)
    pub tr: Vec<f32>,
}

/// Per-template result of the first Viterbi pass.
#[derive(Clone, Debug, Default)]
pub struct VitOut {
    pub score: f32,
    pub i2: i32,
    pub j2: i32,
    pub nsteps: i32,
    pub matched_cols: i32,
    /// steps 1..=nsteps (index 0 unused): step 1 is the last aligned pair
    pub i_steps: Vec<i32>,
    pub j_steps: Vec<i32>,
    pub states: Vec<u8>,
}

/// Reusable per-thread workspace.
#[derive(Default)]
pub struct Workspace {
    tp: Vec<f32>,
    ttr: Vec<f32>,
    row: Vec<f32>,
    bt: Vec<u8>,
    bt_i: Vec<i32>,
    bt_j: Vec<i32>,
    bt_s: Vec<u8>,
}

/// Template view handed to the batch kernels: emissions rows 0..=l (20 floats each) and
/// transitions rows 0..=l (7 floats each, kernel order).
pub struct TView<'a> {
    pub l: usize,
    pub p: &'a [f32],
    pub tr: &'a [f32],
}

pub fn best_width() -> usize {
    if is_x86_feature_detected!("avx512f") {
        16
    } else if is_x86_feature_detected!("avx2") {
        8
    } else {
        1
    }
}

/// Align up to `width` templates (width 16 needs AVX-512F, 8 needs AVX2).
#[allow(clippy::too_many_arguments)]
pub fn align_batch(q: &QProfile, ts: &[TView], local: bool, shift: f32, pen_q: f32, pen_t: f32, width: usize, ws: &mut Workspace) -> Vec<VitOut> {
    assert!(!ts.is_empty() && ts.len() <= width);
    let lmax = ts.iter().map(|t| t.l).max().unwrap();
    let w = width;
    let rows = lmax + 1;
    ws.tp.clear();
    ws.tp.resize(rows * 20 * w, 0.0);
    ws.ttr.clear();
    ws.ttr.resize(rows * 7 * w, -f32::MAX);
    for (lane, t) in ts.iter().enumerate() {
        for i in 0..=t.l {
            let psrc = &t.p[i * 20..(i + 1) * 20];
            let pdst = i * 20 * w + lane;
            for (a, &v) in psrc.iter().enumerate() {
                ws.tp[pdst + a * w] = v;
            }
            let tsrc = &t.tr[i * 7..(i + 1) * 7];
            let tdst = i * 7 * w + lane;
            for (x, &v) in tsrc.iter().enumerate() {
                ws.ttr[tdst + x * w] = v;
            }
        }
    }
    ws.row.resize(rows * 5 * w, 0.0);
    let bt_len = (q.lq + 1) * rows * w;
    if ws.bt.len() < bt_len {
        ws.bt.resize(bt_len, 0);
    }
    let mut score = [0f32; 16];
    let mut i2 = [0i32; 16];
    let mut j2 = [0i32; 16];
    unsafe {
        match w {
            16 => dp_avx512(q, lmax, local, shift, pen_q, pen_t, ws, &mut score[..w], &mut i2[..w], &mut j2[..w]),
            8 => dp_avx2(q, lmax, local, shift, pen_q, pen_t, ws, &mut score[..w], &mut i2[..w], &mut j2[..w]),
            1 => dp_scalar(q, lmax, local, shift, pen_q, pen_t, ws, &mut score[..1], &mut i2[..1], &mut j2[..1]),
            _ => panic!("align_batch: unsupported width {w}"),
        }
    }
    (0..ts.len())
        .map(|lane| backtrace(&ws.bt, rows, w, lane, score[lane], i2[lane], j2[lane], &mut ws.bt_i, &mut ws.bt_j, &mut ws.bt_s))
        .collect()
}

/// Align up to `width` templates with excluded cells (`CELL_OFF = 0x80` bit in backtrace matrix).
/// `excluded[lane]` holds slices of `(i_steps, j_steps, nsteps)` to mask out for that lane.
#[allow(clippy::too_many_arguments)]
pub fn align_batch_cell_off(
    q: &QProfile,
    ts: &[TView],
    excluded: &[&[crate::viterbi::ExcludedPath]],
    local: bool,
    shift: f32,
    pen_q: f32,
    pen_t: f32,
    width: usize,
    ws: &mut Workspace,
) -> Vec<VitOut> {
    assert!(!ts.is_empty() && ts.len() <= width && ts.len() == excluded.len());
    let lmax = ts.iter().map(|t| t.l).max().unwrap();
    let w = width;
    let rows = lmax + 1;
    ws.tp.clear();
    ws.tp.resize(rows * 20 * w, 0.0);
    ws.ttr.clear();
    ws.ttr.resize(rows * 7 * w, -f32::MAX);
    for (lane, t) in ts.iter().enumerate() {
        for i in 0..=t.l {
            let psrc = &t.p[i * 20..(i + 1) * 20];
            let pdst = i * 20 * w + lane;
            for (a, &v) in psrc.iter().enumerate() {
                ws.tp[pdst + a * w] = v;
            }
            let tsrc = &t.tr[i * 7..(i + 1) * 7];
            let tdst = i * 7 * w + lane;
            for (x, &v) in tsrc.iter().enumerate() {
                ws.ttr[tdst + x * w] = v;
            }
        }
    }
    ws.row.resize(rows * 5 * w, 0.0);
    let bt_len = (q.lq + 1) * rows * w;
    if ws.bt.len() < bt_len {
        ws.bt.resize(bt_len, 0);
    }
    let pw = crate::params::VITERBI_PATH_WIDTH;
    for (lane, ex_list) in excluded.iter().enumerate() {
        let lt = ts[lane].l as i32;
        let lq = q.lq as i32;
        for p in *ex_list {
            for step in 1..p.nsteps as usize {
                let (i, j) = (p.i[step], p.j[step]);
                if j >= 1 && j <= lt {
                    for ii in (i - pw).max(1)..=(i + pw).min(lq) {
                        ws.bt[(ii as usize * rows + j as usize) * w + lane] |= 0x80;
                    }
                }
                if i >= 1 && i <= lq {
                    for jj in (j - pw).max(1)..=(j + pw).min(lt) {
                        ws.bt[(i as usize * rows + jj as usize) * w + lane] |= 0x80;
                    }
                }
            }
        }
    }
    let mut score = [0f32; 16];
    let mut i2 = [0i32; 16];
    let mut j2 = [0i32; 16];
    unsafe {
        match w {
            16 => dp_avx512_cell_off(q, lmax, local, shift, pen_q, pen_t, ws, &mut score[..w], &mut i2[..w], &mut j2[..w]),
            8 => dp_avx2_cell_off(q, lmax, local, shift, pen_q, pen_t, ws, &mut score[..w], &mut i2[..w], &mut j2[..w]),
            1 => dp_scalar_cell_off(q, lmax, local, shift, pen_q, pen_t, ws, &mut score[..1], &mut i2[..1], &mut j2[..1]),
            _ => panic!("align_batch_cell_off: unsupported width {w}"),
        }
    }
    (0..ts.len())
        .map(|lane| backtrace(&ws.bt, rows, w, lane, score[lane], i2[lane], j2[lane], &mut ws.bt_i, &mut ws.bt_j, &mut ws.bt_s))
        .collect()
}

/// Viterbi::Backtrace over the lane-interleaved byte matrix.
#[allow(clippy::too_many_arguments)]
fn backtrace(
    bt: &[u8],
    rows: usize,
    w: usize,
    lane: usize,
    score: f32,
    bi: i32,
    bj: i32,
    ws_i: &mut Vec<i32>,
    ws_j: &mut Vec<i32>,
    ws_s: &mut Vec<u8>,
) -> VitOut {
    let cap = (bi + bj + 2) as usize;
    if ws_i.len() < cap {
        ws_i.resize(cap, 0);
        ws_j.resize(cap, 0);
        ws_s.resize(cap, 0);
    }
    let get = |i: i32, j: i32| bt[(i as usize * rows + j as usize) * w + lane];
    let (mut i, mut j, mut state, mut step, mut matched) = (bi, bj, S_MM, 0usize, 0);
    ws_i[0] = 0;
    ws_j[0] = 0;
    ws_s[0] = 0;
    while state != S_STOP {
        step += 1;
        ws_s[step] = state;
        ws_i[step] = i;
        ws_j[step] = j;
        match state {
            S_MM => {
                matched += 1;
                if i <= 1 || j <= 1 {
                    state = S_STOP;
                } else {
                    state = get(i, j) & 7;
                    i -= 1;
                    j -= 1;
                }
            }
            S_GD | S_IM => {
                let bit = if state == S_GD { 8 } else { 16 };
                if j <= 1 {
                    state = S_STOP;
                } else {
                    if get(i, j) & bit != 0 {
                        state = S_MM;
                    }
                    j -= 1;
                }
            }
            S_DG | S_MI => {
                let bit = if state == S_DG { 32 } else { 64 };
                if i <= 1 {
                    state = S_STOP;
                } else {
                    if get(i, j) & bit != 0 {
                        state = S_MM;
                    }
                    i -= 1;
                }
            }
            _ => panic!("Viterbi backtrace: invalid state {state} at ({i},{j})"),
        }
    }
    ws_s[step] = S_MM;
    VitOut {
        score,
        i2: bi,
        j2: bj,
        nsteps: step as i32,
        matched_cols: matched,
        i_steps: ws_i[..=step].to_vec(),
        j_steps: ws_j[..=step].to_vec(),
        states: ws_s[..=step].to_vec(),
    }
}

macro_rules! dp_kernel {
    ($name:ident, $feat:literal, $W:expr, $cell_off:expr, $vf:ty, $vi:ty,
     set1: $set1:path, seti: $seti:path, load: $load:path, store: $store:path,
     add: $add:path, mul: $mul:path, sub: $sub:path, max: |$ma:ident, $mb:ident| $maxe:expr,
     gt: |$ga:ident, $gb:ident| $gte:expr, sel: |$sm:ident, $sa:ident, $sb:ident| $sele:expr,
     iand_m: |$am:ident, $av:ident| $ande:expr, ior: $ior:path, ixor: $ixor:path, imax: $imax:path,
     log2: $log2:ident, store_bytes: |$bp:ident, $bv:ident| $sbe:expr,
     load_cell_off: |$lbp:ident, $lneg:ident| $lcoe:expr,
     storei: $storei:path) => {
        #[target_feature(enable = $feat)]
        #[allow(clippy::too_many_arguments)]
        unsafe fn $name(q: &QProfile, lmax: usize, local: bool, shift: f32, pen_q: f32, pen_t: f32, ws: &mut Workspace,
                        score_out: &mut [f32], i2_out: &mut [i32], j2_out: &mut [i32]) {
            const W: usize = $W;
            let rows = lmax + 1;
            let tp = ws.tp.as_ptr();
            let ttr = ws.ttr.as_ptr();
            let row = ws.row.as_mut_ptr();
            let bt = ws.bt.as_mut_ptr();
            let smin_s = if local { 0.0f32 } else { -f32::MAX };
            let smin = $set1(smin_s);
            let shift_v = $set1(shift);
            let neg = $set1(-f32::MAX);
            let mm_c = $seti(2);
            let gd_c = $seti(3);
            let im_c = $seti(4);
            let dg_c = $seti(5);
            let mi_c = $seti(6);
            let b8 = $seti(8);
            let b16 = $seti(16);
            let b32 = $seti(32);
            let b64 = $seti(64);
            let mut i2v = $seti(0);
            let mut j2v = $seti(0);
            let mut score = $set1(-f32::MAX);
            let mut s_mm = $set1(0.0);
            for j in 0..=lmax {
                $store(row.add((j * 5) * W), $set1((-(j as i32)) as f32 * pen_t));
                for x in 1..5 {
                    $store(row.add((j * 5 + x) * W), neg);
                }
            }
            for i in 1..=q.lq {
                let mut d_mm = $set1((-((i - 1) as i32)) as f32 * pen_q);
                let mut d_im = neg;
                let mut d_mi = neg;
                let mut d_dg = neg;
                let mut d_gd = neg;
                let mut left_mm = $set1((-(i as i32)) as f32 * pen_q);
                let mut left_gd = neg;
                let mut left_im = neg;
                $store(row, left_mm);
                for x in 1..5 {
                    $store(row.add(x * W), neg);
                }
                let qtr1 = &q.tr[(i - 1) * 7..i * 7];
                let qtr0 = &q.tr[i * 7..i * 7 + 7];
                let q_m2m = $set1(qtr1[T_M2M]);
                let q_m2d = $set1(qtr1[T_M2D]);
                let q_d2m = $set1(qtr1[T_D2M]);
                let q_d2d = $set1(qtr1[T_D2D]);
                let q_i2m = $set1(qtr1[T_I2M]);
                let q_i2i = $set1(qtr0[T_I2I]);
                let q_m2i = $set1(qtr0[T_M2I]);
                let qp = q.p.as_ptr().add(i * 20);
                let iv = $seti(i as i32);
                let find_max = local || i == q.lq;
                let btrow = bt.add(i * rows * W);
                for j in 1..=lmax {
                    let t1 = ttr.add((j - 1) * 7 * W);
                    let t0 = ttr.add(j * 7 * W);
                    let t_m2m = $load(t1.add(T_M2M * W));
                    let t_m2d = $load(t1.add(T_M2D * W));
                    let t_d2m = $load(t1.add(T_D2M * W));
                    let t_d2d = $load(t1.add(T_D2D * W));
                    let t_i2m = $load(t1.add(T_I2M * W));
                    let t_i2i = $load(t0.add(T_I2I * W));
                    let t_m2i = $load(t0.add(T_M2I * W));

                    let v = $add($add(d_mm, q_m2m), t_m2m);
                    let $am = { let $ga = v; let $gb = smin; $gte };
                    let mut code: $vi = { let $av = mm_c; $ande };
                    s_mm = { let $ma = smin; let $mb = v; $maxe };
                    let v = $add($add(d_gd, q_m2m), t_d2m);
                    let m = { let $ga = v; let $gb = s_mm; $gte };
                    code = $ior(code, { let $am = m; let $av = gd_c; $ande });
                    s_mm = { let $ma = s_mm; let $mb = v; $maxe };
                    let v = $add($add(d_im, q_i2m), t_m2m);
                    let m = { let $ga = v; let $gb = s_mm; $gte };
                    code = $imax(code, { let $am = m; let $av = im_c; $ande });
                    s_mm = { let $ma = s_mm; let $mb = v; $maxe };
                    let v = $add($add(d_dg, q_d2m), t_m2m);
                    let m = { let $ga = v; let $gb = s_mm; $gte };
                    code = $imax(code, { let $am = m; let $av = dg_c; $ande });
                    s_mm = { let $ma = s_mm; let $mb = v; $maxe };
                    let v = $add($add(d_mi, q_m2m), t_i2m);
                    let m = { let $ga = v; let $gb = s_mm; $gte };
                    code = $imax(code, { let $am = m; let $av = mi_c; $ande });
                    s_mm = { let $ma = s_mm; let $mb = v; $maxe };

                    // ScalarProd20Vec: broadcast directly from L1-resident qp (zero stack spills)
                    let tpj = tp.add(j * 20 * W);
                    let mut r0 = $mul($load(tpj), $set1(*qp));
                    let mut r1 = $mul($load(tpj.add(W)), $set1(*qp.add(1)));
                    let mut r2 = $mul($load(tpj.add(2 * W)), $set1(*qp.add(2)));
                    let mut r3 = $mul($load(tpj.add(3 * W)), $set1(*qp.add(3)));
                    let mut a = 4;
                    while a < 20 {
                        r0 = $add($mul($load(tpj.add(a * W)), $set1(*qp.add(a))), r0);
                        r1 = $add($mul($load(tpj.add((a + 1) * W)), $set1(*qp.add(a + 1))), r1);
                        r2 = $add($mul($load(tpj.add((a + 2) * W)), $set1(*qp.add(a + 2))), r2);
                        r3 = $add($mul($load(tpj.add((a + 3) * W)), $set1(*qp.add(a + 3))), r3);
                        a += 4;
                    }
                    let dot = $add($add(r0, r1), $add(r2, r3));
                    let si = $add($log2(dot), shift_v);
                    s_mm = $add(s_mm, si);

                    let cj = row.add(j * 5 * W);
                    let mm_j1 = left_mm;
                    let gd_j1 = left_gd;
                    let im_j1 = left_im;
                    let mm_j = $load(cj);
                    let dg_j = $load(cj.add(W));
                    let mi_j = $load(cj.add(2 * W));
                    d_mm = mm_j;
                    d_dg = dg_j;
                    d_mi = mi_j;
                    d_gd = $load(cj.add(3 * W));
                    d_im = $load(cj.add(4 * W));

                    let a1 = $add(mm_j1, t_m2d);
                    let c1 = $add(gd_j1, t_d2d);
                    code = $ixor(code, { let $am = { let $ga = a1; let $gb = c1; $gte }; let $av = b8; $ande });
                    let s_gd = { let $ma = a1; let $mb = c1; $maxe };
                    let a1 = $add($add(mm_j1, q_m2i), t_m2m);
                    let c1 = $add($add(im_j1, q_i2i), t_m2m);
                    code = $ixor(code, { let $am = { let $ga = a1; let $gb = c1; $gte }; let $av = b16; $ande });
                    let s_im = { let $ma = a1; let $mb = c1; $maxe };
                    let a1 = $add(mm_j, q_m2d);
                    let c1 = $add(dg_j, q_d2d);
                    code = $ixor(code, { let $am = { let $ga = a1; let $gb = c1; $gte }; let $av = b32; $ande });
                    let s_dg = { let $ma = a1; let $mb = c1; $maxe };
                    let a1 = $add($add(mm_j, q_m2m), t_m2i);
                    let c1 = $add($add(mi_j, q_m2m), t_i2i);
                    code = $ixor(code, { let $am = { let $ga = a1; let $gb = c1; $gte }; let $av = b64; $ande });
                    let s_mi = { let $ma = a1; let $mb = c1; $maxe };

                    let (s_mm_f, s_gd_f, s_im_f, s_dg_f, s_mi_f) = if $cell_off {
                        let co = { let $lbp = btrow.add(j * W); let $lneg = neg; $lcoe };
                        ($add(s_mm, co), $add(s_gd, co), $add(s_im, co), $add(s_dg, co), $add(s_mi, co))
                    } else {
                        (s_mm, s_gd, s_im, s_dg, s_mi)
                    };
                    s_mm = s_mm_f;
                    left_mm = s_mm_f;
                    left_gd = s_gd_f;
                    left_im = s_im_f;

                    $store(cj, s_mm_f);
                    $store(cj.add(W), s_dg_f);
                    $store(cj.add(2 * W), s_mi_f);
                    $store(cj.add(3 * W), s_gd_f);
                    $store(cj.add(4 * W), s_im_f);
                    { let $bp = btrow.add(j * W); let $bv = code; $sbe; }

                    if find_max {
                        let m = { let $ga = s_mm; let $gb = score; $gte };
                        j2v = { let $sm = m; let $sa = $seti(j as i32); let $sb = j2v; $sele };
                        i2v = { let $sm = m; let $sa = iv; let $sb = i2v; $sele };
                        score = { let $ma = s_mm; let $mb = score; $maxe };
                    }
                }
                if !local {
                    let m = { let $ga = s_mm; let $gb = score; $gte };
                    j2v = { let $sm = m; let $sa = $seti(lmax as i32); let $sb = j2v; $sele };
                    i2v = { let $sm = m; let $sa = iv; let $sb = i2v; $sele };
                    score = { let $ma = s_mm; let $mb = score; $maxe };
                }
            }
            $store(score_out.as_mut_ptr(), score);
            $storei(i2_out.as_mut_ptr() as *mut _, i2v);
            $storei(j2_out.as_mut_ptr() as *mut _, j2v);
        }
    };
}

#[target_feature(enable = "avx512f")]
#[allow(clippy::excessive_precision)]
unsafe fn log2f4_512(x: __m512) -> __m512 {
    let i = _mm512_castps_si512(x);
    let e = _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_srli_epi32(_mm512_and_si512(i, _mm512_set1_epi32(0x7F80_0000)), 23), _mm512_set1_epi32(127)));
    let m = _mm512_castsi512_ps(_mm512_or_si512(_mm512_and_si512(i, _mm512_set1_epi32(0x007F_FFFF)), _mm512_castps_si512(_mm512_set1_ps(1.0))));
    let mut p = _mm512_add_ps(_mm512_mul_ps(_mm512_set1_ps(-0.107254423828329604454f32), m), _mm512_set1_ps(0.688243882994381274313f32));
    p = _mm512_add_ps(_mm512_mul_ps(p, m), _mm512_set1_ps(-1.75647175389045657003f32));
    p = _mm512_add_ps(_mm512_mul_ps(p, m), _mm512_set1_ps(2.61761038894603480148f32));
    p = _mm512_mul_ps(p, _mm512_sub_ps(m, _mm512_set1_ps(1.0)));
    _mm512_add_ps(p, e)
}

#[target_feature(enable = "avx2")]
#[allow(clippy::excessive_precision)]
unsafe fn log2f4_256(x: __m256) -> __m256 {
    let i = _mm256_castps_si256(x);
    let e = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_srli_epi32(_mm256_and_si256(i, _mm256_set1_epi32(0x7F80_0000)), 23), _mm256_set1_epi32(127)));
    let m = _mm256_castsi256_ps(_mm256_or_si256(_mm256_and_si256(i, _mm256_set1_epi32(0x007F_FFFF)), _mm256_castps_si256(_mm256_set1_ps(1.0))));
    let mut p = _mm256_add_ps(_mm256_mul_ps(_mm256_set1_ps(-0.107254423828329604454f32), m), _mm256_set1_ps(0.688243882994381274313f32));
    p = _mm256_add_ps(_mm256_mul_ps(p, m), _mm256_set1_ps(-1.75647175389045657003f32));
    p = _mm256_add_ps(_mm256_mul_ps(p, m), _mm256_set1_ps(2.61761038894603480148f32));
    p = _mm256_mul_ps(p, _mm256_sub_ps(m, _mm256_set1_ps(1.0)));
    _mm256_add_ps(p, e)
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn cell_off_add_512(p: *const u8, neg: __m512) -> __m512 {
    let b = _mm_loadu_si128(p as *const __m128i);
    let mask = _mm512_test_epi32_mask(_mm512_cvtepu8_epi32(b), _mm512_set1_epi32(0x80));
    _mm512_maskz_mov_ps(mask, neg)
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn cell_off_add_256(p: *const u8, neg: __m256) -> __m256 {
    let b = _mm_loadl_epi64(p as *const __m128i);
    let v = _mm256_cvtepu8_epi32(b);
    let m = _mm256_cmpgt_epi32(v, _mm256_set1_epi32(127));
    _mm256_and_ps(_mm256_castsi256_ps(m), neg)
}

// _mm_max_ps(a, b) == (a > b) ? a : b ; AVX-512 has the same NaN/equal semantics.
dp_kernel!(dp_avx512, "avx512f", 16, false, __m512, __m512i,
    set1: _mm512_set1_ps, seti: _mm512_set1_epi32, load: _mm512_loadu_ps, store: _mm512_storeu_ps,
    add: _mm512_add_ps, mul: _mm512_mul_ps, sub: _mm512_sub_ps, max: |a, b| _mm512_max_ps(a, b),
    gt: |a, b| _mm512_cmp_ps_mask::<_CMP_GT_OQ>(a, b), sel: |m, a, b| _mm512_mask_blend_epi32(m, b, a),
    iand_m: |m, v| _mm512_maskz_mov_epi32(m, v), ior: _mm512_or_si512, ixor: _mm512_xor_si512, imax: _mm512_max_epu32,
    log2: log2f4_512, store_bytes: |p, v| _mm_storeu_si128(p as *mut __m128i, _mm512_cvtepi32_epi8(v)),
    load_cell_off: |p, neg| cell_off_add_512(p, neg),
    storei: _mm512_storeu_si512);

dp_kernel!(dp_avx512_cell_off, "avx512f", 16, true, __m512, __m512i,
    set1: _mm512_set1_ps, seti: _mm512_set1_epi32, load: _mm512_loadu_ps, store: _mm512_storeu_ps,
    add: _mm512_add_ps, mul: _mm512_mul_ps, sub: _mm512_sub_ps, max: |a, b| _mm512_max_ps(a, b),
    gt: |a, b| _mm512_cmp_ps_mask::<_CMP_GT_OQ>(a, b), sel: |m, a, b| _mm512_mask_blend_epi32(m, b, a),
    iand_m: |m, v| _mm512_maskz_mov_epi32(m, v), ior: _mm512_or_si512, ixor: _mm512_xor_si512, imax: _mm512_max_epu32,
    log2: log2f4_512, store_bytes: |p, v| _mm_storeu_si128(p as *mut __m128i, _mm512_cvtepi32_epi8(v)),
    load_cell_off: |p, neg| cell_off_add_512(p, neg),
    storei: _mm512_storeu_si512);

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn store_bytes8(p: *mut u8, v: __m256i) {
    let lo = _mm256_castsi256_si128(v);
    let hi = _mm256_extracti128_si256::<1>(v);
    let p16 = _mm_packus_epi32(lo, hi);
    let p8 = _mm_packus_epi16(p16, p16);
    _mm_storel_epi64(p as *mut __m128i, p8);
}

dp_kernel!(dp_avx2, "avx2", 8, false, __m256, __m256i,
    set1: _mm256_set1_ps, seti: _mm256_set1_epi32, load: _mm256_loadu_ps, store: _mm256_storeu_ps,
    add: _mm256_add_ps, mul: _mm256_mul_ps, sub: _mm256_sub_ps, max: |a, b| _mm256_max_ps(a, b),
    gt: |a, b| _mm256_castps_si256(_mm256_cmp_ps::<_CMP_GT_OQ>(a, b)), sel: |m, a, b| _mm256_blendv_epi8(b, a, m),
    iand_m: |m, v| _mm256_and_si256(m, v), ior: _mm256_or_si256, ixor: _mm256_xor_si256, imax: _mm256_max_epu32,
    log2: log2f4_256, store_bytes: |p, v| store_bytes8(p, v),
    load_cell_off: |p, neg| cell_off_add_256(p, neg),
    storei: _mm256_storeu_si256);

dp_kernel!(dp_avx2_cell_off, "avx2", 8, true, __m256, __m256i,
    set1: _mm256_set1_ps, seti: _mm256_set1_epi32, load: _mm256_loadu_ps, store: _mm256_storeu_ps,
    add: _mm256_add_ps, mul: _mm256_mul_ps, sub: _mm256_sub_ps, max: |a, b| _mm256_max_ps(a, b),
    gt: |a, b| _mm256_castps_si256(_mm256_cmp_ps::<_CMP_GT_OQ>(a, b)), sel: |m, a, b| _mm256_blendv_epi8(b, a, m),
    iand_m: |m, v| _mm256_and_si256(m, v), ior: _mm256_or_si256, ixor: _mm256_xor_si256, imax: _mm256_max_epu32,
    log2: log2f4_256, store_bytes: |p, v| store_bytes8(p, v),
    load_cell_off: |p, neg| cell_off_add_256(p, neg),
    storei: _mm256_storeu_si256);

#[allow(clippy::too_many_arguments)]
fn dp_scalar(q: &QProfile, lmax: usize, local: bool, shift: f32, pen_q: f32, pen_t: f32, ws: &mut Workspace,
             score_out: &mut [f32], i2_out: &mut [i32], j2_out: &mut [i32]) {
    dp_scalar_impl(q, lmax, local, shift, pen_q, pen_t, false, ws, score_out, i2_out, j2_out);
}

#[allow(clippy::too_many_arguments)]
fn dp_scalar_cell_off(q: &QProfile, lmax: usize, local: bool, shift: f32, pen_q: f32, pen_t: f32, ws: &mut Workspace,
                      score_out: &mut [f32], i2_out: &mut [i32], j2_out: &mut [i32]) {
    dp_scalar_impl(q, lmax, local, shift, pen_q, pen_t, true, ws, score_out, i2_out, j2_out);
}

#[allow(clippy::too_many_arguments)]
fn dp_scalar_impl(q: &QProfile, lmax: usize, local: bool, shift: f32, pen_q: f32, pen_t: f32, cell_off: bool, ws: &mut Workspace,
                  score_out: &mut [f32], i2_out: &mut [i32], j2_out: &mut [i32]) {
    const FMIN: f32 = -f32::MAX;
    let smin = if local { 0.0f32 } else { FMIN };
    let rows = lmax + 1;
    let maxps = |a: f32, b: f32| if a > b { a } else { b };
    for j in 0..=lmax {
        let r = j * 5;
        ws.row[r] = (-(j as i32)) as f32 * pen_t;
        ws.row[r + 1] = FMIN;
        ws.row[r + 2] = FMIN;
        ws.row[r + 3] = FMIN;
        ws.row[r + 4] = FMIN;
    }
    let (mut score, mut i2, mut j2) = (FMIN, 0i32, 0i32);
    for i in 1..=q.lq {
        let mut d_mm = (-((i - 1) as i32)) as f32 * pen_q;
        let (mut d_dg, mut d_mi, mut d_gd, mut d_im) = (FMIN, FMIN, FMIN, FMIN);
        ws.row[0] = (-(i as i32)) as f32 * pen_q;
        ws.row[1] = FMIN;
        ws.row[2] = FMIN;
        ws.row[3] = FMIN;
        ws.row[4] = FMIN;
        let qtr1 = &q.tr[(i - 1) * 7..i * 7];
        let qtr0 = &q.tr[i * 7..i * 7 + 7];
        let qp = &q.p[i * 20..i * 20 + 20];
        let find_max = local || i == q.lq;
        let btrow = i * rows;
        let mut s_mm = 0.0f32;
        for j in 1..=lmax {
            let t1 = &ws.ttr[(j - 1) * 7..j * 7];
            let t0 = &ws.ttr[j * 7..j * 7 + 7];
            let v = (d_mm + qtr1[T_M2M]) + t1[T_M2M];
            let mut code = if v > smin { 2u8 } else { 0u8 };
            s_mm = maxps(smin, v);
            let v = (d_gd + qtr1[T_M2M]) + t1[T_D2M];
            if v > s_mm { code |= 3; }
            s_mm = maxps(s_mm, v);
            let v = (d_im + qtr1[T_I2M]) + t1[T_M2M];
            if v > s_mm { code = code.max(4); }
            s_mm = maxps(s_mm, v);
            let v = (d_dg + qtr1[T_D2M]) + t1[T_M2M];
            if v > s_mm { code = code.max(5); }
            s_mm = maxps(s_mm, v);
            let v = (d_mi + qtr1[T_M2M]) + t1[T_I2M];
            if v > s_mm { code = code.max(6); }
            s_mm = maxps(s_mm, v);

            let tpj = &ws.tp[j * 20..j * 20 + 20];
            let mut r0 = tpj[0] * qp[0];
            let mut r1 = tpj[1] * qp[1];
            let mut r2 = tpj[2] * qp[2];
            let mut r3 = tpj[3] * qp[3];
            let mut a = 4;
            while a < 20 {
                r0 += tpj[a] * qp[a];
                r1 += tpj[a + 1] * qp[a + 1];
                r2 += tpj[a + 2] * qp[a + 2];
                r3 += tpj[a + 3] * qp[a + 3];
                a += 4;
            }
            s_mm += crate::viterbi::log2f4((r0 + r1) + (r2 + r3)) + shift;

            let cj1 = (j - 1) * 5;
            let cj = j * 5;
            let (mm_j1, gd_j1, im_j1) = (ws.row[cj1], ws.row[cj1 + 3], ws.row[cj1 + 4]);
            let (mm_j, dg_j, mi_j) = (ws.row[cj], ws.row[cj + 1], ws.row[cj + 2]);
            d_mm = mm_j; d_dg = dg_j; d_mi = mi_j; d_gd = ws.row[cj + 3]; d_im = ws.row[cj + 4];

            let a1 = mm_j1 + t1[T_M2D];
            let c1 = gd_j1 + t1[T_D2D];
            if a1 > c1 { code ^= 8; }
            let mut s_gd = maxps(a1, c1);
            let a1 = (mm_j1 + qtr0[T_M2I]) + t1[T_M2M];
            let c1 = (im_j1 + qtr0[T_I2I]) + t1[T_M2M];
            if a1 > c1 { code ^= 16; }
            let mut s_im = maxps(a1, c1);
            let a1 = mm_j + qtr1[T_M2D];
            let c1 = dg_j + qtr1[T_D2D];
            if a1 > c1 { code ^= 32; }
            let mut s_dg = maxps(a1, c1);
            let a1 = (mm_j + qtr1[T_M2M]) + t0[T_M2I];
            let c1 = (mi_j + qtr1[T_M2M]) + t0[T_I2I];
            if a1 > c1 { code ^= 64; }
            let mut s_mi = maxps(a1, c1);

            if cell_off {
                let add = if ws.bt[btrow + j] & 0x80 != 0 { FMIN } else { 0.0 };
                s_mm += add; s_gd += add; s_im += add; s_dg += add; s_mi += add;
            }
            ws.row[cj] = s_mm;
            ws.row[cj + 1] = s_dg;
            ws.row[cj + 2] = s_mi;
            ws.row[cj + 3] = s_gd;
            ws.row[cj + 4] = s_im;
            ws.bt[btrow + j] = code;
            if find_max && s_mm > score {
                score = s_mm; i2 = i as i32; j2 = j as i32;
            }
        }
        if !local && s_mm > score {
            score = s_mm; i2 = i as i32; j2 = lmax as i32;
        }
    }
    score_out[0] = score; i2_out[0] = i2; j2_out[0] = j2;
}
