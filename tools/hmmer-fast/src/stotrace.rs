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


/// esl_vec_FNorm() + esl_rnd_FChoose() on a small path vector, with the same single draw.
///
/// Fast path: with the raw (unnormalised) weights, the normalised cumulative sums are
/// d_j = (p_0 + .. + p_j) / S (compared as roll * S against the raw sums). C's float normalisation and double accumulation give the same
/// sums to within ~1e-6 absolute (a few float roundings of values <= 1), so whenever the roll is
/// more than 1e-5 away from every interior boundary d_j, the first j with roll < d_j is the
/// index C picks. Rolls near a boundary (and S == 0) take C's exact operation sequence.
#[inline(always)]
fn choose<const N: usize>(rng: &mut Randomness, p: [f32; N]) -> usize {
    let roll = rng.random();
    let mut c = [0.0f64; N];
    let mut acc = 0.0f64;
    for j in 0..N {
        acc += p[j] as f64;
        c[j] = acc;
    }
    if acc > 0.0 && acc.is_finite() {
        // compare roll * S with the raw sums (no division on the walk)
        let rs = roll * acc;
        let tol = 1e-5 * acc;
        let mut idx = 0usize;
        let mut near = false;
        for j in 0..N - 1 {
            idx += (rs >= c[j]) as usize;
            near |= (rs - c[j]).abs() <= tol;
        }
        if !near {
            return idx;
        }
    }
    let mut path = p;
    fnorm(&mut path);
    Randomness::fchoose_roll(&path, roll)
}

#[inline]
fn lane(v: F4, r: usize) -> f32 {
    v.0[r]
}

/// (q, r): striped position of k (k = r * Q + q + 1), tracked by the caller.
fn select_m(rng: &mut Randomness, om: &FbProfile, ox: &Omx, i: usize, q: usize, r: usize) -> u8 {
    let qn = om.q;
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
    // one lane of each 4-lane product: mulss and lane r of mulps give the same bits
    let path = [
        fmul(lane(xbv, r), lane(t[O_BM], r)),
        fmul(lane(mpv, r), lane(t[O_MM], r)),
        fmul(lane(ipv, r), lane(t[O_IM], r)),
        fmul(lane(dpv, r), lane(t[O_DM], r)),
    ];
    [T_B, T_M, T_I, T_D][choose(rng, path)]
}

/// (q, r): striped position of k (k = r * Q + q + 1), tracked by the caller.
fn select_d(rng: &mut Randomness, om: &FbProfile, ox: &Omx, i: usize, q: usize, r: usize) -> u8 {
    let qn = om.q;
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
    let path = [fmul(lane(mpv, r), lane(tmdv, r)), fmul(lane(dpv, r), lane(tddv, r))];
    [T_M, T_D][choose(rng, path)]
}

/// (q, r): striped position of k (k = r * Q + q + 1), tracked by the caller.
fn select_i(rng: &mut Randomness, om: &FbProfile, ox: &Omx, i: usize, q: usize, r: usize) -> u8 {
    let p = ox.row(i - 1);
    let mpv = ox.dpf[p + q * 3 + SM];
    let ipv = ox.dpf[p + q * 3 + SI];
    let path = [fmul(lane(mpv, r), lane(om.tfv[7 * q + O_MI], r)), fmul(lane(ipv, r), lane(om.tfv[7 * q + O_II], r))];
    [T_M, T_I][choose(rng, path)]
}

fn select_c(rng: &mut Randomness, om: &FbProfile, ox: &Omx, i: usize) -> u8 {
    let path = [
        fmul(ox.x(i - 1, XC_), om.xf[OC][OLOOP]),
        fmul(fmul(ox.x(i, XE_), om.xf[OE][OMOVE]), ox.x(i, XSCALE)),
    ];
    [T_C, T_E][choose(rng, path)]
}

fn select_j(rng: &mut Randomness, om: &FbProfile, ox: &Omx, i: usize) -> u8 {
    let path = [
        fmul(ox.x(i - 1, XJ_), om.xf[OJ][OLOOP]),
        fmul(fmul(ox.x(i, XE_), om.xf[OE][OLOOP]), ox.x(i, XSCALE)),
    ];
    [T_J, T_E][choose(rng, path)]
}

/// Per-region cache of select_e()'s running sums: every stochastic trace of a region samples
/// from the same Forward matrix, so the exact double prefix sums of row i (M then D lanes of
/// each q, in C's order) are computed once; the first index with roll < sum is then found by
/// binary search (the sums never decrease, so this is the same index the linear scan finds).
#[derive(Default, Debug)]
pub struct ECache {
    slot: Vec<u32>,
    data: Vec<f64>,
}

impl ECache {
    /// Forget all rows (call whenever the Forward matrix changes).
    pub fn reset(&mut self, l: usize) {
        self.slot.clear();
        self.slot.resize(l + 1, u32::MAX);
        self.data.clear();
    }
}

fn select_e(rng: &mut Randomness, om: &FbProfile, ox: &Omx, i: usize, ret_k: &mut usize, cache: &mut ECache) -> u8 {
    let qn = om.q;
    let roll = rng.random();
    let n = 8 * qn;
    if cache.slot[i] == u32::MAX {
        cache.slot[i] = (cache.data.len() / n) as u32;
        let norm = 1.0f64 / ox.xmx[i * NXCELLS + XE_] as f64;
        let xev = F4::splat(norm as f32);
        let p = ox.row(i);
        let mut sum = 0.0f64;
        for q in 0..qn {
            for s in [SM, SD] {
                let u = ox.dpf[p + q * 3 + s].mul(xev);
                for r in 0..4 {
                    sum += u.0[r] as f64;
                    cache.data.push(sum);
                }
            }
        }
    }
    let base = cache.slot[i] as usize * n;
    let pre = &cache.data[base..base + n];
    let idx = pre.partition_point(|&s| !(roll < s));
    if idx < n {
        let (q, j) = (idx / 8, idx % 8);
        *ret_k = (j % 4) * qn + q + 1;
        return if j < 4 { T_M } else { T_D };
    }
    // roll beyond the row total (rounding): C keeps scanning the row, accumulating further.
    let mut sum = pre[n - 1];
    assert!(sum > 0.0, "stochastic traceback: E(i={i}) has zero mass");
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
    }
}

fn select_b(rng: &mut Randomness, om: &FbProfile, ox: &Omx, i: usize) -> u8 {
    let path = [fmul(ox.x(i, XN_), om.xf[ON][OMOVE]), fmul(ox.x(i, XJ_), om.xf[OJ][OMOVE])];
    [T_N, T_J][choose(rng, path)]
}

/// p7_StochasticTrace(): sample a path from a full Forward matrix `ox` of length L.
pub fn stochastic_trace(rng: &mut Randomness, l: usize, om: &FbProfile, ox: &Omx, tr: &mut Trace, cache: &mut ECache) {
    assert!(tr.n() == 0, "trace not empty; needs to be Reuse()'d?");
    let mut i = l;
    let mut k = 0usize;
    tr.append(T_T, 0, i as i32, 0.0);
    tr.append(T_C, 0, i as i32, 0.0);
    let mut s0 = T_C;
    // striped coordinates of k, kept in step with it (no division on the walk)
    let (mut q, mut r) = (0usize, 0usize);
    let qn = om.q;
    let dec = |q: &mut usize, r: &mut usize| {
        if *q == 0 {
            *q = qn - 1;
            *r = r.wrapping_sub(1);
        } else {
            *q -= 1;
        }
    };
    while s0 != T_S {
        let s1 = match s0 {
            T_M => {
                let s = select_m(rng, om, ox, i, q, r);
                k -= 1;
                dec(&mut q, &mut r);
                i -= 1;
                s
            }
            T_D => {
                let s = select_d(rng, om, ox, i, q, r);
                k -= 1;
                dec(&mut q, &mut r);
                s
            }
            T_I => {
                let s = select_i(rng, om, ox, i, q, r);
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
            T_E => {
                let s = select_e(rng, om, ox, i, &mut k, cache);
                (q, r) = ((k - 1) % qn, (k - 1) / qn);
                s
            }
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
