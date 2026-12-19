//! Stochastic traceback of a full Forward matrix (port of impl_sse/stotrace.c).

use crate::easel::Randomness;
use crate::fwdback::{fdiv, fmul, fsub, FbProfile, Omx, F4, NXCELLS, OC, OE, OJ, OLOOP, OMOVE, ON, O_BM, O_DM, O_IM, O_MD, O_MI, O_II, O_MM, SD, SI, SM, XB_, XC_, XE_, XJ_, XN_, XSCALE};
use crate::trace::*;

/// esl_vec_FSum(): Kahan-compensated float sum.
pub fn fsum(v: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    let mut c = 0.0f32;
    for &x in v {
        let y = fsub(x, c);
        let t = sum + y;
        c = fsub(fsub(t, sum), y);
        sum = t;
    }
    sum
}

/// esl_vec_FNorm()
pub fn fnorm(v: &mut [f32]) {
    let sum = fsum(v);
    if sum != 0.0 {
        for x in v.iter_mut() {
            *x = fdiv(*x, sum);
        }
    } else {
        let u = (1.0f64 / (v.len() as f32) as f64) as f32;
        for x in v.iter_mut() {
            *x = u;
        }
    }
}

#[inline]
fn lane(v: F4, r: usize) -> f32 {
    v.0[r]
}

fn select_m(rng: &mut Randomness, om: &FbProfile, ox: &Omx, i: usize, k: usize) -> u8 {
    let qn = om.q;
    let q = (k - 1) % qn;
    let r = (k - 1) / qn;
    let t = &om.tfv[7 * q..7 * q + 4];
    let xbv = F4::splat(ox.x(i - 1, XB_));
    let p = ox.row(i - 1);
    let (mpv, dpv, ipv) = if q > 0 {
        (ox.dpf[p + (q - 1) * 3 + SM], ox.dpf[p + (q - 1) * 3 + SD], ox.dpf[p + (q - 1) * 3 + SI])
    } else {
        (
            ox.dpf[p + (qn - 1) * 3 + SM].rshiftz(),
            ox.dpf[p + (qn - 1) * 3 + SD].rshiftz(),
            ox.dpf[p + (qn - 1) * 3 + SI].rshiftz(),
        )
    };
    let mut path = [
        lane(xbv.mul(t[O_BM]), r),
        lane(mpv.mul(t[O_MM]), r),
        lane(ipv.mul(t[O_IM]), r),
        lane(dpv.mul(t[O_DM]), r),
    ];
    fnorm(&mut path);
    [T_B, T_M, T_I, T_D][rng.fchoose(&path)]
}

fn select_d(rng: &mut Randomness, om: &FbProfile, ox: &Omx, i: usize, k: usize) -> u8 {
    let qn = om.q;
    let q = (k - 1) % qn;
    let r = (k - 1) / qn;
    let p = ox.row(i);
    let (mpv, dpv, tmdv, tddv) = if q > 0 {
        (ox.dpf[p + (q - 1) * 3 + SM], ox.dpf[p + (q - 1) * 3 + SD], om.tfv[7 * (q - 1) + O_MD], om.tfv[7 * qn + (q - 1)])
    } else {
        (
            ox.dpf[p + (qn - 1) * 3 + SM].rshiftz(),
            ox.dpf[p + (qn - 1) * 3 + SD].rshiftz(),
            om.tfv[7 * (qn - 1) + O_MD].rshiftz(),
            om.tfv[8 * qn - 1].rshiftz(),
        )
    };
    let mut path = [lane(mpv.mul(tmdv), r), lane(dpv.mul(tddv), r)];
    fnorm(&mut path);
    [T_M, T_D][rng.fchoose(&path)]
}

fn select_i(rng: &mut Randomness, om: &FbProfile, ox: &Omx, i: usize, k: usize) -> u8 {
    let qn = om.q;
    let q = (k - 1) % qn;
    let r = (k - 1) / qn;
    let p = ox.row(i - 1);
    let mpv = ox.dpf[p + q * 3 + SM];
    let ipv = ox.dpf[p + q * 3 + SI];
    let mut path = [lane(mpv.mul(om.tfv[7 * q + O_MI]), r), lane(ipv.mul(om.tfv[7 * q + O_II]), r)];
    fnorm(&mut path);
    [T_M, T_I][rng.fchoose(&path)]
}

fn select_c(rng: &mut Randomness, om: &FbProfile, ox: &Omx, i: usize) -> u8 {
    let mut path = [
        fmul(ox.x(i - 1, XC_), om.xf[OC][OLOOP]),
        fmul(fmul(ox.x(i, XE_), om.xf[OE][OMOVE]), ox.x(i, XSCALE)),
    ];
    fnorm(&mut path);
    [T_C, T_E][rng.fchoose(&path)]
}

fn select_j(rng: &mut Randomness, om: &FbProfile, ox: &Omx, i: usize) -> u8 {
    let mut path = [
        fmul(ox.x(i - 1, XJ_), om.xf[OJ][OLOOP]),
        fmul(fmul(ox.x(i, XE_), om.xf[OE][OLOOP]), ox.x(i, XSCALE)),
    ];
    fnorm(&mut path);
    [T_J, T_E][rng.fchoose(&path)]
}

fn select_e(rng: &mut Randomness, om: &FbProfile, ox: &Omx, i: usize, ret_k: &mut usize) -> u8 {
    let qn = om.q;
    let mut sum = 0.0f64;
    let roll = rng.random();
    let norm = 1.0f64 / ox.xmx[i * NXCELLS + XE_] as f64;
    let xev = F4::splat(norm as f32);
    let p = ox.row(i);
    loop {
        for q in 0..qn {
            let u = ox.dpf[p + q * 3 + SM].mul(xev);
            for r in 0..4 {
                sum += u.0[r] as f64;
                if roll < sum {
                    *ret_k = r * qn + q + 1;
                    return T_M;
                }
            }
            let u = ox.dpf[p + q * 3 + SD].mul(xev);
            for r in 0..4 {
                sum += u.0[r] as f64;
                if roll < sum {
                    *ret_k = r * qn + q + 1;
                    return T_D;
                }
            }
        }
        // C loops forever here; with a zero total it would never terminate.
        assert!(sum > 0.0, "stochastic traceback: E(i={i}) has zero mass");
    }
}

fn select_b(rng: &mut Randomness, om: &FbProfile, ox: &Omx, i: usize) -> u8 {
    let mut path = [fmul(ox.x(i, XN_), om.xf[ON][OMOVE]), fmul(ox.x(i, XJ_), om.xf[OJ][OMOVE])];
    fnorm(&mut path);
    [T_N, T_J][rng.fchoose(&path)]
}

/// p7_StochasticTrace(): sample a path from a full Forward matrix `ox` of length L.
pub fn stochastic_trace(rng: &mut Randomness, l: usize, om: &FbProfile, ox: &Omx, tr: &mut Trace) {
    assert!(tr.n() == 0, "trace not empty; needs to be Reuse()'d?");
    let mut i = l;
    let mut k = 0usize;
    tr.append(T_T, 0, i as i32, 0.0);
    tr.append(T_C, 0, i as i32, 0.0);
    let mut s0 = T_C;
    while s0 != T_S {
        let s1 = match s0 {
            T_M => {
                let s = select_m(rng, om, ox, i, k);
                k -= 1;
                i -= 1;
                s
            }
            T_D => {
                let s = select_d(rng, om, ox, i, k);
                k -= 1;
                s
            }
            T_I => {
                let s = select_i(rng, om, ox, i, k);
                i -= 1;
                s
            }
            T_N => {
                if i == 0 {
                    T_S
                } else {
                    T_N
                }
            }
            T_C => select_c(rng, om, ox, i),
            T_J => select_j(rng, om, ox, i),
            T_E => select_e(rng, om, ox, i, &mut k),
            T_B => select_b(rng, om, ox, i),
            _ => panic!("bogus state in traceback"),
        };
        tr.append(s1, k as i32, i as i32, 0.0);
        if (s1 == T_N || s1 == T_J || s1 == T_C) && s1 == s0 {
            i -= 1;
        }
        s0 = s1;
    }
    tr.m = om.m;
    tr.l = l;
    tr.reverse();
}
