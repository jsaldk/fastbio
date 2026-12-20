//! Striped probability-space Forward/Backward (port of impl_sse/fwdback.c), the float part of
//! P7_OPROFILE (fb_conversion, ReconfigRestLength/Unihit/Multihit) and the P7_OMX matrix.
//!
//! Bit exactness: every 4-lane SSE operation is emulated lane-by-lane with IEEE f32 ops in the
//! same order as the C code (Rust never contracts mul+add). C HMMER runs with MXCSR FTZ|DAZ set
//! (impl_Init), so products/quotients that land in the subnormal range are flushed to zero here
//! too (`ftz`). Sums of non-negative normal numbers can never be subnormal, so adds need no flush.
//! On x86_64 the F4 ops use SSE2 intrinsics; elsewhere (or with RUSTFLAGS="--cfg
//! hmmer_fast_portable", used to test it) a scalar per-lane implementation with identical bits.
#![allow(unexpected_cfgs)]

use crate::alphabet::KP;
use crate::easel::sse_expf;
use crate::profile::{Profile, LOOP as P_LOOP, MOVE as P_MOVE, P_BM, P_DD, P_DM, P_IM, P_II, P_MD, P_MI, P_MM, XC, XE, XJ, XN};

// ---------------------------------------------------------------- FTZ scalar helpers

/// Flush-to-zero: subnormal results become a signed zero (SSE MXCSR.FTZ).
#[inline(always)]
pub fn ftz(x: f32) -> f32 {
    let b = x.to_bits();
    if b & 0x7f80_0000 == 0 {
        f32::from_bits(b & 0x8000_0000)
    } else {
        x
    }
}
#[inline(always)]
pub fn fmul(a: f32, b: f32) -> f32 {
    ftz(a * b)
}
#[inline(always)]
pub fn fdiv(a: f32, b: f32) -> f32 {
    ftz(a / b)
}
#[inline(always)]
pub fn fsub(a: f32, b: f32) -> f32 {
    ftz(a - b)
}
/// double -> float narrowing under FTZ (cvtsd2ss)
#[inline(always)]
pub fn narrow(x: f64) -> f32 {
    ftz(x as f32)
}

// ---------------------------------------------------------------- 4-lane vector

/// One `__m128` of four floats; lane z of striped vector q holds model node k = z*Q + q + 1.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C, align(16))]
pub struct F4(pub [f32; 4]);

impl F4 {
    pub const ZERO: F4 = F4([0.0; 4]);
    pub const NEG_INF: F4 = F4([f32::NEG_INFINITY; 4]);

    #[inline(always)]
    pub fn splat(x: f32) -> F4 {
        F4([x; 4])
    }
    /// _mm_add_ps
    #[cfg(any(not(target_arch = "x86_64"), hmmer_fast_portable))]
    #[inline(always)]
    pub fn add(self, b: F4) -> F4 {
        let a = self.0;
        let b = b.0;
        F4([a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]])
    }
    /// _mm_mul_ps (with FTZ)
    #[cfg(any(not(target_arch = "x86_64"), hmmer_fast_portable))]
    #[inline(always)]
    pub fn mul(self, b: F4) -> F4 {
        let a = self.0;
        let b = b.0;
        F4([ftz(a[0] * b[0]), ftz(a[1] * b[1]), ftz(a[2] * b[2]), ftz(a[3] * b[3])])
    }
    /// _mm_max_ps(self, b): per lane `self > b ? self : b`
    #[cfg(any(not(target_arch = "x86_64"), hmmer_fast_portable))]
    #[inline(always)]
    pub fn max(self, b: F4) -> F4 {
        let a = self.0;
        let b = b.0;
        F4([
            if a[0] > b[0] { a[0] } else { b[0] },
            if a[1] > b[1] { a[1] } else { b[1] },
            if a[2] > b[2] { a[2] } else { b[2] },
            if a[3] > b[3] { a[3] } else { b[3] },
        ])
    }
    /// _mm_and_ps(_mm_cmpgt_ps(t, 0), v): v where t > 0, else +0.0
    #[cfg(any(not(target_arch = "x86_64"), hmmer_fast_portable))]
    #[inline(always)]
    pub fn gt0_and(t: F4, v: F4) -> F4 {
        let t = t.0;
        let v = v.0;
        F4([
            if t[0] > 0.0 { v[0] } else { 0.0 },
            if t[1] > 0.0 { v[1] } else { 0.0 },
            if t[2] > 0.0 { v[2] } else { 0.0 },
            if t[3] > 0.0 { v[3] } else { 0.0 },
        ])
    }

    // x86_64: the same operations with SSE2 (baseline). Identical bits to the portable code.
    #[cfg(all(target_arch = "x86_64", not(hmmer_fast_portable)))]
    #[inline(always)]
    fn v(self) -> std::arch::x86_64::__m128 {
        unsafe { std::arch::x86_64::_mm_load_ps(self.0.as_ptr()) }
    }
    #[cfg(all(target_arch = "x86_64", not(hmmer_fast_portable)))]
    #[inline(always)]
    fn from_v(v: std::arch::x86_64::__m128) -> F4 {
        let mut o = F4::ZERO;
        unsafe { std::arch::x86_64::_mm_store_ps(o.0.as_mut_ptr(), v) };
        o
    }
    #[cfg(all(target_arch = "x86_64", not(hmmer_fast_portable)))]
    #[inline(always)]
    pub fn add(self, b: F4) -> F4 {
        use std::arch::x86_64::*;
        unsafe { F4::from_v(_mm_add_ps(self.v(), b.v())) }
    }
    /// _mm_mul_ps. Flush-to-zero comes from MXCSR FTZ|DAZ, exactly as in C HMMER: every thread
    /// that runs the float stages calls `simd::hmmer_fp_init()` first (checked in debug builds).
    #[cfg(all(target_arch = "x86_64", not(hmmer_fast_portable)))]
    #[inline(always)]
    pub fn mul(self, b: F4) -> F4 {
        use std::arch::x86_64::*;
        unsafe { F4::from_v(_mm_mul_ps(self.v(), b.v())) }
    }
    #[cfg(all(target_arch = "x86_64", not(hmmer_fast_portable)))]
    #[inline(always)]
    pub fn max(self, b: F4) -> F4 {
        use std::arch::x86_64::*;
        unsafe { F4::from_v(_mm_max_ps(self.v(), b.v())) }
    }
    #[cfg(all(target_arch = "x86_64", not(hmmer_fast_portable)))]
    #[inline(always)]
    pub fn gt0_and(t: F4, v: F4) -> F4 {
        use std::arch::x86_64::*;
        unsafe { F4::from_v(_mm_and_ps(_mm_cmpgt_ps(t.v(), _mm_setzero_ps()), v.v())) }
    }
    /// esl_sse_rightshiftz_float: [a0 a1 a2 a3] -> [0 a0 a1 a2]
    #[inline(always)]
    pub fn rshiftz(self) -> F4 {
        let a = self.0;
        F4([0.0, a[0], a[1], a[2]])
    }
    /// esl_sse_rightshift_ps(a, splat(b)): [b a0 a1 a2]
    #[inline(always)]
    pub fn rshift_fill(self, b: f32) -> F4 {
        let a = self.0;
        F4([b, a[0], a[1], a[2]])
    }
    /// move_ss(a, 0) + shuffle(0,3,2,1): [a1 a2 a3 0]
    #[inline(always)]
    pub fn lshiftz(self) -> F4 {
        let a = self.0;
        F4([a[1], a[2], a[3], 0.0])
    }
    /// esl_sse_hsum_ps: lane 0 of the two shuffle-adds = (a0+a1)+(a2+a3)
    #[inline(always)]
    pub fn hsum(self) -> f32 {
        let a = self.0;
        (a[0] + a[1]) + (a[2] + a[3])
    }
    /// esl_sse_hmax_ps
    #[inline(always)]
    pub fn hmax(self) -> f32 {
        let a = self.0;
        let m0 = if a[0] > a[1] { a[0] } else { a[1] };
        let m2 = if a[2] > a[3] { a[2] } else { a[3] };
        if m0 > m2 {
            m0
        } else {
            m2
        }
    }
    /// any lane of a > b (cmpgt + movemask)
    #[inline(always)]
    pub fn any_gt(a: F4, b: F4) -> bool {
        (a.0[0] > b.0[0]) | (a.0[1] > b.0[1]) | (a.0[2] > b.0[2]) | (a.0[3] > b.0[3])
    }
}

#[inline(always)]
pub fn nqf(m: usize) -> usize {
    std::cmp::max(2, (m - 1) / 4 + 1)
}

// ---------------------------------------------------------------- optimized profile (float part)

// p7O transition order inside each q block of tfv
pub const O_BM: usize = 0;
pub const O_MM: usize = 1;
pub const O_IM: usize = 2;
pub const O_DM: usize = 3;
pub const O_MD: usize = 4;
pub const O_MI: usize = 5;
pub const O_II: usize = 6;
// special states / transitions (p7O order)
pub const OE: usize = 0;
pub const ON: usize = 1;
pub const OJ: usize = 2;
pub const OC: usize = 3;
pub const OMOVE: usize = 0;
pub const OLOOP: usize = 1;

/// N/J/C move and loop probabilities for target length l (p7_oprofile_ReconfigLength()).
pub fn length_moves(nj: f32, l: usize) -> (f32, f32) {
    let pmove = (2.0f32 + nj) / (l as f32 + 2.0f32 + nj);
    (pmove, 1.0f32 - pmove)
}

/// The Forward/Backward part of P7_OPROFILE: striped odds ratios.
#[derive(Clone, Debug)]
pub struct FbProfile {
    pub m: usize,
    pub q: usize,
    /// rfv[x*Q + q]: match emission odds for residue code x
    pub rfv: Vec<F4>,
    /// tfv[7*q + O_*] for the 7 core transitions, tfv[7*Q + q] for DD
    pub tfv: Vec<F4>,
    /// xf[OE|ON|OJ|OC][OMOVE|OLOOP]
    pub xf: [[f32; 2]; 4],
    pub nj: f32,
    pub l: usize,
    pub multihit: bool,
}

impl FbProfile {
    /// p7_oprofile_Convert(), float part (fb_conversion).
    pub fn new(gm: &Profile) -> Self {
        let m = gm.m;
        assert!(m >= 1, "profile with M=0");
        let nq = nqf(m);
        let mut rfv = vec![F4::ZERO; KP * nq];
        for x in 0..KP {
            for q in 0..nq {
                let k = q + 1;
                let mut v = [0.0f32; 4];
                for z in 0..4 {
                    v[z] = if k + z * nq <= m { sse_expf(gm.msc[k + z * nq][x]) } else { sse_expf(f32::NEG_INFINITY) };
                    v[z] = ftz(v[z]);
                }
                rfv[x * nq + q] = F4(v);
            }
        }
        let mut tfv = vec![F4::ZERO; 8 * nq];
        let mut j = 0;
        for q in 0..nq {
            let k = q + 1;
            for t in O_BM..=O_II {
                let (tg, kb) = match t {
                    O_BM => (P_BM, k - 1),
                    O_MM => (P_MM, k - 1),
                    O_IM => (P_IM, k - 1),
                    O_DM => (P_DM, k - 1),
                    O_MD => (P_MD, k),
                    O_MI => (P_MI, k),
                    O_II => (P_II, k),
                    _ => unreachable!(),
                };
                let mut v = [0.0f32; 4];
                for z in 0..4 {
                    let s = if kb + z * nq < m { gm.tsc[kb + z * nq][tg] } else { f32::NEG_INFINITY };
                    v[z] = ftz(sse_expf(s));
                }
                tfv[j] = F4(v);
                j += 1;
            }
        }
        for q in 0..nq {
            let k = q + 1;
            let mut v = [0.0f32; 4];
            for z in 0..4 {
                let s = if k + z * nq < m { gm.tsc[k + z * nq][P_DD] } else { f32::NEG_INFINITY };
                v[z] = ftz(sse_expf(s));
            }
            tfv[j] = F4(v);
            j += 1;
        }
        let mut xf = [[0.0f32; 2]; 4];
        for (os, ps) in [(OE, XE), (ON, XN), (OC, XC), (OJ, XJ)] {
            xf[os][OLOOP] = gm.xsc[ps][P_LOOP].exp();
            xf[os][OMOVE] = gm.xsc[ps][P_MOVE].exp();
        }
        // l = 0: unconfigured. As in C, the caller must reconfig_length(L) for each target
        // (the expf(log(p)) N/C/J values set here differ from the exact ploop/pmove).
        FbProfile { m, q: nq, rfv, tfv, xf, nj: gm.nj, l: 0, multihit: true }
    }

    /// p7_oprofile_ReconfigRestLength(): float N/C/J transitions for target length L.
    pub fn reconfig_length(&mut self, l: usize) {
        let (pmove, ploop) = length_moves(self.nj, l);
        for s in [ON, OC, OJ] {
            self.xf[s][OLOOP] = ploop;
            self.xf[s][OMOVE] = pmove;
        }
        self.l = l;
    }

    /// p7_oprofile_ReconfigUnihit()
    pub fn reconfig_unihit(&mut self, l: usize) {
        self.xf[OE][OMOVE] = 1.0;
        self.xf[OE][OLOOP] = 0.0;
        self.nj = 0.0;
        self.multihit = false;
        self.reconfig_length(l);
    }

    /// p7_oprofile_ReconfigMultihit()
    pub fn reconfig_multihit(&mut self, l: usize) {
        self.xf[OE][OMOVE] = 0.5;
        self.xf[OE][OLOOP] = 0.5;
        self.nj = 1.0;
        self.multihit = true;
        self.reconfig_length(l);
    }

    /// p7_oprofile_FGetEmission(): match odds ratio e(M_k, x)
    #[inline]
    pub fn emission(&self, k: usize, x: usize) -> f32 {
        let q = (k - 1) % self.q;
        let r = (k - 1) / self.q;
        self.rfv[x * self.q + q].0[r]
    }
}

// ---------------------------------------------------------------- DP matrix

pub const XE_: usize = 0;
pub const XN_: usize = 1;
pub const XJ_: usize = 2;
pub const XB_: usize = 3;
pub const XC_: usize = 4;
pub const XSCALE: usize = 5;
pub const NXCELLS: usize = 6;
pub const SM: usize = 0;
pub const SD: usize = 1;
pub const SI: usize = 2;

/// P7_OMX float matrix. `dpf` holds `rows` rows of 3*Q vectors ([M D I] per q);
/// a parser matrix has one row, a full matrix L+1 rows. `xmx` always holds rows 0..=L.
#[derive(Clone, Debug, Default)]
pub struct Omx {
    pub m: usize,
    pub l: usize,
    pub q: usize,
    pub dpf: Vec<F4>,
    pub xmx: Vec<f32>,
    pub totscale: f32,
    pub has_own_scales: bool,
}

impl Omx {
    /// p7_omx_GrowTo(ox, M, nrows-1, L): make room for `nrows` DP rows and L+1 special rows.
    pub fn grow_to(&mut self, m: usize, nrows: usize, l: usize) {
        let q = nqf(m);
        self.q = q;
        let need = nrows * 3 * q;
        if self.dpf.len() < need {
            self.dpf.resize(need, F4::ZERO);
        }
        let needx = (l + 1) * NXCELLS;
        if self.xmx.len() < needx {
            self.xmx.resize(needx, 0.0);
        }
    }
    #[inline(always)]
    pub fn x(&self, i: usize, s: usize) -> f32 {
        self.xmx[i * NXCELLS + s]
    }
    /// offset of row i's first vector, for a matrix that stores all rows
    #[inline(always)]
    pub fn row(&self, i: usize) -> usize {
        i * 3 * self.q
    }
}

/// Slice view whose indexing is bounds-checked only with debug assertions. Used in the
/// Forward/Backward inner loops after the matrix/profile sizes were asserted up front.
struct U<'a, T>(&'a mut [T]);
impl<T> std::ops::Index<usize> for U<'_, T> {
    type Output = T;
    #[inline(always)]
    fn index(&self, i: usize) -> &T {
        debug_assert!(i < self.0.len());
        unsafe { self.0.get_unchecked(i) }
    }
}
impl<T> std::ops::IndexMut<usize> for U<'_, T> {
    #[inline(always)]
    fn index_mut(&mut self, i: usize) -> &mut T {
        debug_assert!(i < self.0.len());
        unsafe { self.0.get_unchecked_mut(i) }
    }
}
struct R<'a, T>(&'a [T]);
impl<T> std::ops::Index<usize> for R<'_, T> {
    type Output = T;
    #[inline(always)]
    fn index(&self, i: usize) -> &T {
        debug_assert!(i < self.0.len());
        unsafe { self.0.get_unchecked(i) }
    }
}

/// Forward score overflow/underflow: C throws eslERANGE through ESL_EXCEPTION, which aborts.
fn range_fail(what: &str) -> ! {
    panic!("{}", what)
}

/// forward_engine(): sparse-rescaled probability-space Forward. `dsq` is 1-indexed (dsq[1..=L]).
/// Returns the Forward score in nats.
pub fn forward(do_full: bool, dsq: &[u8], l: usize, om: &FbProfile, ox: &mut Omx) -> f32 {
    debug_assert!(crate::simd::fp_flush_on(), "MXCSR FTZ|DAZ not set: call simd::hmmer_fp_init()");
    let qn = om.q;
    ox.grow_to(om.m, if do_full { l + 1 } else { 1 }, l);
    ox.m = om.m;
    ox.l = l;
    ox.has_own_scales = true;
    let stride = 3 * qn;
    let nrows = if do_full { l + 1 } else { 1 };
    assert!(om.tfv.len() == 8 * qn && om.rfv.len() == KP * qn && dsq.len() > l);
    let tfv = R(&om.tfv[..]);
    let xf = &om.xf;
    let mut dpf = U(&mut ox.dpf[..nrows * stride]);
    let xmx = &mut ox.xmx[..(l + 1) * NXCELLS];

    for q in 0..qn {
        dpf[q * 3 + SM] = F4::ZERO;
        dpf[q * 3 + SI] = F4::ZERO;
        dpf[q * 3 + SD] = F4::ZERO;
    }
    let mut xe = 0.0f32;
    let mut xn = 1.0f32;
    let mut xj = 0.0f32;
    let mut xb = xf[ON][OMOVE];
    let mut xc = 0.0f32;
    xmx[XE_] = xe;
    xmx[XN_] = xn;
    xmx[XJ_] = xj;
    xmx[XB_] = xb;
    xmx[XC_] = xc;
    xmx[XSCALE] = 1.0;
    let mut totscale = 0.0f32;

    let mut dpc = 0usize;
    for i in 1..=l {
        let dpp = dpc;
        dpc = if do_full { i * stride } else { 0 };
        let rp = R(&om.rfv[dsq[i] as usize * qn..dsq[i] as usize * qn + qn]);
        let mut tp = 0usize;
        let mut dcv = F4::ZERO;
        let mut xev = F4::ZERO;
        let xbv = F4::splat(xb);

        let mut mpv = dpf[dpp + (qn - 1) * 3 + SM].rshiftz();
        let mut dpv = dpf[dpp + (qn - 1) * 3 + SD].rshiftz();
        let mut ipv = dpf[dpp + (qn - 1) * 3 + SI].rshiftz();

        for q in 0..qn {
            let mut sv = xbv.mul(tfv[tp]);
            tp += 1;
            sv = sv.add(mpv.mul(tfv[tp]));
            tp += 1;
            sv = sv.add(ipv.mul(tfv[tp]));
            tp += 1;
            sv = sv.add(dpv.mul(tfv[tp]));
            tp += 1;
            sv = sv.mul(rp[q]);
            xev = xev.add(sv);

            mpv = dpf[dpp + q * 3 + SM];
            dpv = dpf[dpp + q * 3 + SD];
            ipv = dpf[dpp + q * 3 + SI];

            dpf[dpc + q * 3 + SM] = sv;
            dpf[dpc + q * 3 + SD] = dcv;

            dcv = sv.mul(tfv[tp]);
            tp += 1;

            let sv2 = mpv.mul(tfv[tp]);
            tp += 1;
            dpf[dpc + q * 3 + SI] = sv2.add(ipv.mul(tfv[tp]));
            tp += 1;
        }

        dcv = dcv.rshiftz();
        dpf[dpc + SD] = F4::ZERO;
        let dd = R(&om.tfv[7 * qn..8 * qn]);
        for q in 0..qn {
            let v = dcv.add(dpf[dpc + q * 3 + SD]);
            dpf[dpc + q * 3 + SD] = v;
            dcv = v.mul(dd[q]);
        }

        if om.m < 100 {
            for _j in 1..4 {
                dcv = dcv.rshiftz();
                for q in 0..qn {
                    dpf[dpc + q * 3 + SD] = dcv.add(dpf[dpc + q * 3 + SD]);
                    dcv = dcv.mul(dd[q]);
                }
            }
        } else {
            for _j in 1..4 {
                dcv = dcv.rshiftz();
                let mut cv = false;
                for q in 0..qn {
                    let old = dpf[dpc + q * 3 + SD];
                    let sv = dcv.add(old);
                    cv |= F4::any_gt(sv, old);
                    dpf[dpc + q * 3 + SD] = sv;
                    dcv = dcv.mul(dd[q]);
                }
                if !cv {
                    break;
                }
            }
        }

        for q in 0..qn {
            xev = dpf[dpc + q * 3 + SD].add(xev);
        }
        xe = xev.hsum();

        xn = fmul(xn, xf[ON][OLOOP]);
        xc = fmul(xc, xf[OC][OLOOP]) + fmul(xe, xf[OE][OMOVE]);
        xj = fmul(xj, xf[OJ][OLOOP]) + fmul(xe, xf[OE][OLOOP]);
        xb = fmul(xj, xf[OJ][OMOVE]) + fmul(xn, xf[ON][OMOVE]);

        let xr = i * NXCELLS;
        if (xe as f64) > 1.0e4 {
            xn = fdiv(xn, xe);
            xc = fdiv(xc, xe);
            xj = fdiv(xj, xe);
            xb = fdiv(xb, xe);
            let sc = F4::splat(narrow(1.0f64 / xe as f64));
            for q in 0..qn {
                let o = dpc + q * 3;
                dpf[o + SM] = dpf[o + SM].mul(sc);
                dpf[o + SD] = dpf[o + SD].mul(sc);
                dpf[o + SI] = dpf[o + SI].mul(sc);
            }
            xmx[xr + XSCALE] = xe;
            totscale = (totscale as f64 + (xe as f64).ln()) as f32;
            xe = 1.0;
        } else {
            xmx[xr + XSCALE] = 1.0;
        }
        xmx[xr + XE_] = xe;
        xmx[xr + XN_] = xn;
        xmx[xr + XJ_] = xj;
        xmx[xr + XB_] = xb;
        xmx[xr + XC_] = xc;
    }
    ox.totscale = totscale;

    if xc.is_nan() {
        range_fail("forward score is NaN");
    } else if l > 0 && xc == 0.0 {
        range_fail("forward score underflow (is 0.0)");
    } else if xc == f32::INFINITY {
        range_fail("forward score overflow (is infinity)");
    }
    (totscale as f64 + (fmul(xc, xf[OC][OMOVE]) as f64).ln()) as f32
}

/// backward_engine(): uses the forward matrix's scale factors. Returns the Backward score (nats).
pub fn backward(do_full: bool, dsq: &[u8], l: usize, om: &FbProfile, fwd: &Omx, bck: &mut Omx) -> f32 {
    debug_assert!(crate::simd::fp_flush_on(), "MXCSR FTZ|DAZ not set: call simd::hmmer_fp_init()");
    let qn = om.q;
    assert_eq!(fwd.l, l, "fwd matrix size doesn't agree with length L");
    bck.grow_to(om.m, if do_full { l + 1 } else { 1 }, l);
    bck.m = om.m;
    bck.l = l;
    bck.has_own_scales = false;
    let stride = 3 * qn;
    let nrows = if do_full { l + 1 } else { 1 };
    assert!(om.tfv.len() == 8 * qn && om.rfv.len() == KP * qn && dsq.len() > l);
    let tfv = R(&om.tfv[..]);
    let xf = &om.xf;
    let fx = &fwd.xmx[..(l + 1) * NXCELLS];
    let mut dpf = U(&mut bck.dpf[..nrows * stride]);
    let xmx = &mut bck.xmx[..(l + 1) * NXCELLS];
    let row = |i: usize| if do_full { i * stride } else { 0 };
    let dd = R(&om.tfv[7 * qn..8 * qn]);

    // row L
    let mut dpc = row(l);
    let mut xj = 0.0f32;
    let mut xb = 0.0f32;
    let mut xn = 0.0f32;
    let mut xc = xf[OC][OMOVE];
    let mut xe = fmul(xc, xf[OE][OMOVE]);
    let xev = F4::splat(xe);
    for q in 0..qn {
        dpf[dpc + q * 3 + SM] = xev;
        dpf[dpc + q * 3 + SD] = xev;
    }
    for q in 0..qn {
        dpf[dpc + q * 3 + SI] = F4::ZERO;
    }
    let mut dpv = dpf[dpc + (qn - 1) * 3 + SD].lshiftz();
    let mut dcv = F4::ZERO;
    for q in (0..qn).rev() {
        dcv = dpv.mul(dd[q]);
        let v = dpf[dpc + q * 3 + SD].add(dcv);
        dpf[dpc + q * 3 + SD] = v;
        dpv = v;
    }
    for _j in 1..4 {
        dcv = dcv.lshiftz();
        for q in (0..qn).rev() {
            dcv = dcv.mul(dd[q]);
            dpf[dpc + q * 3 + SD] = dpf[dpc + q * 3 + SD].add(dcv);
        }
    }
    dcv = dpf[dpc + SD].lshiftz();
    for q in (0..qn).rev() {
        dpf[dpc + q * 3 + SM] = dpf[dpc + q * 3 + SM].add(dcv.mul(tfv[7 * q + O_MD]));
        dcv = dpf[dpc + q * 3 + SD];
    }

    let scl = fx[l * NXCELLS + XSCALE];
    if (scl as f64) > 1.0 {
        xe = fdiv(xe, scl);
        xn = fdiv(xn, scl);
        xc = fdiv(xc, scl);
        xj = fdiv(xj, scl);
        xb = fdiv(xb, scl);
        let sv = F4::splat(narrow(1.0f64 / scl as f64));
        for q in 0..qn {
            let o = dpc + q * 3;
            dpf[o + SM] = dpf[o + SM].mul(sv);
            dpf[o + SD] = dpf[o + SD].mul(sv);
            dpf[o + SI] = dpf[o + SI].mul(sv);
        }
    }
    xmx[l * NXCELLS + XSCALE] = scl;
    let mut totscale = (scl as f64).ln() as f32;
    let mut has_own = false;
    {
        let r = l * NXCELLS;
        xmx[r + XE_] = xe;
        xmx[r + XN_] = xn;
        xmx[r + XJ_] = xj;
        xmx[r + XB_] = xb;
        xmx[r + XC_] = xc;
    }

    let tmm0 = tfv[O_MM].lshiftz();
    let tim0 = tfv[O_IM].lshiftz();
    let tdm0 = tfv[O_DM].lshiftz();
    for i in (1..l).rev() {
        dpc = row(i);
        let dpp = row(i + 1);
        let rb = dsq[i + 1] as usize * qn;
        let rp = R(&om.rfv[rb..rb + qn]);

        let mut tmmv = tmm0;
        let mut timv = tim0;
        let mut tdmv = tdm0;
        let mut mpv = dpf[dpp + SM].mul(rp[0]).lshiftz();
        let mut xbv = F4::ZERO;
        for q in (0..qn).rev() {
            let t = R(&om.tfv[7 * q..7 * q + 7]);
            let ipv = dpf[dpp + q * 3 + SI];
            dpf[dpc + q * 3 + SI] = ipv.mul(t[O_II]).add(mpv.mul(timv));
            dpf[dpc + q * 3 + SD] = mpv.mul(tdmv);
            let mcv = ipv.mul(t[O_MI]).add(mpv.mul(tmmv));
            mpv = dpf[dpp + q * 3 + SM].mul(rp[q]);
            dpf[dpc + q * 3 + SM] = mcv;
            tdmv = t[O_DM];
            timv = t[O_IM];
            tmmv = t[O_MM];
            xbv = xbv.add(mpv.mul(t[O_BM]));
        }
        xb = xbv.hsum();
        xc = fmul(xc, xf[OC][OLOOP]);
        xj = fmul(xb, xf[OJ][OMOVE]) + fmul(xj, xf[OJ][OLOOP]);
        xn = fmul(xb, xf[ON][OMOVE]) + fmul(xn, xf[ON][OLOOP]);
        xe = fmul(xc, xf[OE][OMOVE]) + fmul(xj, xf[OE][OLOOP]);
        let xev = F4::splat(xe);

        let mut dpv = dpf[dpc + SD].add(xev).lshiftz();
        let mut dcv = F4::ZERO;
        for q in (0..qn).rev() {
            dcv = dpv.mul(dd[q]);
            let v = dpf[dpc + q * 3 + SD].add(dcv.add(xev));
            dpf[dpc + q * 3 + SD] = v;
            dpv = v;
            dpf[dpc + q * 3 + SM] = dpf[dpc + q * 3 + SM].add(xev);
        }
        for _j in 1..4 {
            dcv = dcv.lshiftz();
            for q in (0..qn).rev() {
                dcv = dcv.mul(dd[q]);
                dpf[dpc + q * 3 + SD] = dpf[dpc + q * 3 + SD].add(dcv);
            }
        }
        let mut dcv = dpf[dpc + SD].lshiftz();
        for q in (0..qn).rev() {
            dpf[dpc + q * 3 + SM] = dpf[dpc + q * 3 + SM].add(dcv.mul(tfv[7 * q + O_MD]));
            dcv = dpf[dpc + q * 3 + SD];
        }

        if (xb as f64) > 1.0e16 {
            has_own = true;
        }
        let r = i * NXCELLS;
        let s = if has_own {
            if (xb as f64) > 1.0e4 {
                xb
            } else {
                1.0
            }
        } else {
            fx[r + XSCALE]
        };
        xmx[r + XSCALE] = s;
        if (s as f64) > 1.0 {
            xe = fdiv(xe, s);
            xn = fdiv(xn, s);
            xj = fdiv(xj, s);
            xb = fdiv(xb, s);
            xc = fdiv(xc, s);
            let sv = F4::splat(narrow(1.0f64 / s as f64));
            for q in 0..qn {
                let o = dpc + q * 3;
                dpf[o + SM] = dpf[o + SM].mul(sv);
                dpf[o + SD] = dpf[o + SD].mul(sv);
                dpf[o + SI] = dpf[o + SI].mul(sv);
            }
            totscale = (totscale as f64 + (s as f64).ln()) as f32;
        }
        xmx[r + XE_] = xe;
        xmx[r + XN_] = xn;
        xmx[r + XJ_] = xj;
        xmx[r + XB_] = xb;
        xmx[r + XC_] = xc;
    }

    // termination at i=0
    let dpp = row(1);
    let rb = dsq[1] as usize * qn;
    let mut xbv = F4::ZERO;
    for q in 0..qn {
        let mpv = dpf[dpp + q * 3 + SM].mul(om.rfv[rb + q]);
        let mpv = mpv.mul(tfv[7 * q + O_BM]);
        xbv = xbv.add(mpv);
    }
    xb = xbv.hsum();
    xn = fmul(xb, xf[ON][OMOVE]) + fmul(xn, xf[ON][OLOOP]);
    xmx[XB_] = xb;
    xmx[XC_] = 0.0;
    xmx[XJ_] = 0.0;
    xmx[XN_] = xn;
    xmx[XE_] = 0.0;
    xmx[XSCALE] = 1.0;
    bck.totscale = totscale;
    bck.has_own_scales = has_own;

    if xn.is_nan() {
        range_fail("backward score is NaN");
    } else if l > 0 && xn == 0.0 {
        range_fail("backward score underflow (is 0.0)");
    } else if xn == f32::INFINITY {
        range_fail("backward score overflow (is infinity)");
    }
    (totscale as f64 + (xn as f64).ln()) as f32
}
