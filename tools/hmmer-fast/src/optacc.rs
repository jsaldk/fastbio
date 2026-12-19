//! Optimal accuracy alignment (port of impl_sse/optacc.c): p7_OptimalAccuracy and p7_OATrace.

use crate::fwdback::{FbProfile, Omx, F4, NXCELLS, OC, OE, OJ, OLOOP, OMOVE, ON, O_BM, O_DM, O_IM, O_MD, O_MI, O_II, O_MM, SD, SI, SM, XB_, XC_, XE_, XJ_, XN_};
use crate::trace::*;

const NINF: f32 = f32::NEG_INFINITY;

#[inline(always)]
fn fmax(a: f32, b: f32) -> f32 {
    if a > b {
        a
    } else {
        b
    }
}

/// p7_OptimalAccuracy(): fills `ox` (full matrix) with OA scores from posterior matrix `pp`.
/// Returns the OA score (expected number of correctly aligned residues).
pub fn optimal_accuracy(om: &FbProfile, pp: &Omx, ox: &mut Omx) -> f32 {
    let qn = om.q;
    let l = pp.l;
    let stride = 3 * qn;
    ox.grow_to(om.m, l + 1, l);
    ox.m = om.m;
    ox.l = l;
    let tfv = &om.tfv[..];
    let xf = &om.xf;
    let infv = F4::NEG_INF;
    let px = &pp.xmx[..];
    let pd = &pp.dpf[..];
    let dpf = &mut ox.dpf[..];
    let xmx = &mut ox.xmx[..];
    for q in 0..qn {
        dpf[q * 3 + SM] = infv;
        dpf[q * 3 + SI] = infv;
        dpf[q * 3 + SD] = infv;
    }
    xmx[XE_] = NINF;
    xmx[XN_] = 0.0;
    xmx[XJ_] = NINF;
    xmx[XB_] = 0.0;
    xmx[XC_] = NINF;

    let dd = &tfv[7 * qn..8 * qn];
    for i in 1..=l {
        let dpp = (i - 1) * stride;
        let dpc = i * stride;
        let ppr = i * stride;
        let mut dcv = infv;
        let mut xev = infv;
        let xbv = F4::splat(xmx[(i - 1) * NXCELLS + XB_]);
        let mut mpv = dpf[dpp + (qn - 1) * 3 + SM].rshift_fill(NINF);
        let mut dpv = dpf[dpp + (qn - 1) * 3 + SD].rshift_fill(NINF);
        let mut ipv = dpf[dpp + (qn - 1) * 3 + SI].rshift_fill(NINF);
        for q in 0..qn {
            let t = &tfv[7 * q..7 * q + 7];
            let mut sv = F4::gt0_and(t[O_BM], xbv);
            sv = sv.max(F4::gt0_and(t[O_MM], mpv));
            sv = sv.max(F4::gt0_and(t[O_IM], ipv));
            sv = sv.max(F4::gt0_and(t[O_DM], dpv));
            sv = sv.add(pd[ppr + q * 3 + SM]);
            xev = xev.max(sv);

            mpv = dpf[dpp + q * 3 + SM];
            dpv = dpf[dpp + q * 3 + SD];
            ipv = dpf[dpp + q * 3 + SI];

            dpf[dpc + q * 3 + SM] = sv;
            dpf[dpc + q * 3 + SD] = dcv;

            dcv = F4::gt0_and(t[O_MD], sv);

            let mut sv = F4::gt0_and(t[O_MI], mpv);
            sv = sv.max(F4::gt0_and(t[O_II], ipv));
            dpf[dpc + q * 3 + SI] = sv.add(pd[ppr + q * 3 + SI]);
        }

        dcv = dcv.rshift_fill(NINF);
        for q in 0..qn {
            let v = dcv.max(dpf[dpc + q * 3 + SD]);
            dpf[dpc + q * 3 + SD] = v;
            dcv = F4::gt0_and(dd[q], v);
        }
        for _j in 1..4 {
            dcv = dcv.rshift_fill(NINF);
            for q in 0..qn {
                dpf[dpc + q * 3 + SD] = dcv.max(dpf[dpc + q * 3 + SD]);
                dcv = F4::gt0_and(dd[q], dcv);
            }
        }
        for q in 0..qn {
            xev = xev.max(dpf[dpc + q * 3 + SD]);
        }
        let xi = i * NXCELLS;
        let xp = (i - 1) * NXCELLS;
        xmx[xi + XE_] = xev.hmax();

        let t1 = if xf[OJ][OLOOP] == 0.0 { 0.0 } else { xmx[xp + XJ_] + px[xi + XJ_] };
        let t2 = if xf[OE][OLOOP] == 0.0 { 0.0 } else { xmx[xi + XE_] };
        xmx[xi + XJ_] = fmax(t1, t2);

        let t1 = if xf[OC][OLOOP] == 0.0 { 0.0 } else { xmx[xp + XC_] + px[xi + XC_] };
        let t2 = if xf[OE][OMOVE] == 0.0 { 0.0 } else { xmx[xi + XE_] };
        xmx[xi + XC_] = fmax(t1, t2);

        xmx[xi + XN_] = if xf[ON][OLOOP] == 0.0 { 0.0 } else { xmx[xp + XN_] + px[xi + XN_] };

        let t1 = if xf[ON][OMOVE] == 0.0 { 0.0 } else { xmx[xi + XN_] };
        let t2 = if xf[OJ][OMOVE] == 0.0 { 0.0 } else { xmx[xi + XJ_] };
        xmx[xi + XB_] = fmax(t1, t2);
    }
    xmx[l * NXCELLS + XC_]
}

fn get_postprob(pp: &Omx, qn: usize, scur: u8, sprv: u8, k: usize, i: usize) -> f32 {
    match scur {
        T_M => {
            let q = (k - 1) % qn;
            let r = (k - 1) / qn;
            pp.dpf[pp.row(i) + q * 3 + SM].0[r]
        }
        T_I => {
            let q = (k - 1) % qn;
            let r = (k - 1) / qn;
            pp.dpf[pp.row(i) + q * 3 + SI].0[r]
        }
        // C falls through N -> C -> J -> default; with sprv != scur each test fails.
        T_N if sprv == scur => pp.x(i, XN_),
        T_N | T_C if sprv == scur => pp.x(i, XC_),
        T_N | T_C | T_J if sprv == scur => pp.x(i, XJ_),
        _ => 0.0,
    }
}

fn select_m(om: &FbProfile, ox: &Omx, i: usize, k: usize) -> u8 {
    let qn = om.q;
    let q = (k - 1) % qn;
    let r = (k - 1) / qn;
    let t = &om.tfv[7 * q..7 * q + 4];
    let xb = ox.x(i - 1, XB_);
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
    let mut path = [0.0f32; 4];
    path[3] = if t[O_BM].0[r] == 0.0 { NINF } else { xb };
    path[0] = if t[O_MM].0[r] == 0.0 { NINF } else { mpv.0[r] };
    path[1] = if t[O_IM].0[r] == 0.0 { NINF } else { ipv.0[r] };
    path[2] = if t[O_DM].0[r] == 0.0 { NINF } else { dpv.0[r] };
    let mut best = 0;
    for z in 1..4 {
        if path[z] > path[best] {
            best = z;
        }
    }
    [T_M, T_I, T_D, T_B][best]
}

fn select_d(om: &FbProfile, ox: &Omx, i: usize, k: usize) -> u8 {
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
    let p0 = if tmdv.0[r] == 0.0 { NINF } else { mpv.0[r] };
    let p1 = if tddv.0[r] == 0.0 { NINF } else { dpv.0[r] };
    if p0 >= p1 {
        T_M
    } else {
        T_D
    }
}

fn select_i(om: &FbProfile, ox: &Omx, i: usize, k: usize) -> u8 {
    let qn = om.q;
    let q = (k - 1) % qn;
    let r = (k - 1) / qn;
    let p = ox.row(i - 1);
    let p0 = if om.tfv[7 * q + O_MI].0[r] == 0.0 { NINF } else { ox.dpf[p + q * 3 + SM].0[r] };
    let p1 = if om.tfv[7 * q + O_II].0[r] == 0.0 { NINF } else { ox.dpf[p + q * 3 + SI].0[r] };
    if p0 >= p1 {
        T_M
    } else {
        T_I
    }
}

fn select_c(om: &FbProfile, pp: &Omx, ox: &Omx, i: usize) -> u8 {
    let p0 = if om.xf[OC][OLOOP] == 0.0 { NINF } else { ox.x(i - 1, XC_) + pp.x(i, XC_) };
    let p1 = if om.xf[OE][OMOVE] == 0.0 { NINF } else { ox.x(i, XE_) };
    if p0 > p1 {
        T_C
    } else {
        T_E
    }
}

fn select_j(om: &FbProfile, pp: &Omx, ox: &Omx, i: usize) -> u8 {
    let p0 = if om.xf[OJ][OLOOP] == 0.0 { NINF } else { ox.x(i - 1, XJ_) + pp.x(i, XJ_) };
    let p1 = if om.xf[OE][OLOOP] == 0.0 { NINF } else { ox.x(i, XE_) };
    if p0 > p1 {
        T_J
    } else {
        T_E
    }
}

fn select_e(om: &FbProfile, ox: &Omx, i: usize, ret_k: &mut usize) -> u8 {
    let qn = om.q;
    let p = ox.row(i);
    let mut max = NINF;
    let mut smax = T_BOGUS;
    let mut kmax = 0usize;
    for q in 0..qn {
        let u = ox.dpf[p + q * 3 + SM];
        for r in 0..4 {
            if u.0[r] >= max {
                max = u.0[r];
                smax = T_M;
                kmax = r * qn + q + 1;
            }
        }
        let u = ox.dpf[p + q * 3 + SD];
        for r in 0..4 {
            if u.0[r] > max {
                max = u.0[r];
                smax = T_D;
                kmax = r * qn + q + 1;
            }
        }
    }
    assert!(smax != T_BOGUS, "OA traceback: no E predecessor at i={i}");
    *ret_k = kmax;
    smax
}

fn select_b(om: &FbProfile, ox: &Omx, i: usize) -> u8 {
    let p0 = if om.xf[ON][OMOVE] == 0.0 { NINF } else { ox.x(i, XN_) };
    let p1 = if om.xf[OJ][OMOVE] == 0.0 { NINF } else { ox.x(i, XJ_) };
    if p0 > p1 {
        T_N
    } else {
        T_J
    }
}

/// p7_OATrace(): traceback of the OA matrix `ox` using posteriors `pp`, into empty `tr`.
pub fn oa_trace(om: &FbProfile, pp: &Omx, ox: &Omx, tr: &mut Trace) {
    assert!(tr.n() == 0, "trace not empty; needs to be Reuse()'d?");
    let qn = om.q;
    let mut i = ox.l;
    let mut k = 0usize;
    tr.append(T_T, 0, i as i32, 0.0);
    tr.append(T_C, 0, i as i32, 0.0);
    let mut s0 = T_C;
    while s0 != T_S {
        let s1 = match s0 {
            T_M => {
                let s = select_m(om, ox, i, k);
                k -= 1;
                i -= 1;
                s
            }
            T_D => {
                let s = select_d(om, ox, i, k);
                k -= 1;
                s
            }
            T_I => {
                let s = select_i(om, ox, i, k);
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
            T_C => select_c(om, pp, ox, i),
            T_J => select_j(om, pp, ox, i),
            T_E => select_e(om, ox, i, &mut k),
            T_B => select_b(om, ox, i),
            _ => panic!("bogus state in OA traceback"),
        };
        let postprob = get_postprob(pp, qn, s1, s0, k, i);
        tr.append(s1, k as i32, i as i32, postprob);
        if (s1 == T_N || s1 == T_J || s1 == T_C) && s1 == s0 {
            i -= 1;
        }
        s0 = s1;
    }
    tr.m = om.m;
    tr.l = ox.l;
    tr.reverse();
}
