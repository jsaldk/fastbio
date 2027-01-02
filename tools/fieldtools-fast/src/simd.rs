//! Per-run Coulomb sums over a contiguous slice of source atoms.
//!
//! Every backend sums in one fixed order, so all of them (scalar, AVX2+FMA, AVX-512 and the CUDA
//! backend) return bit-identical results:
//!
//! * FP64: the first `4 * floor(n / 4)` atoms go to 4 lanes (atom `i` -> lane `i % 4`), each lane
//!   a serial sum; the lanes are combined as `(l0 + l1) + (l2 + l3)`, then the remaining atoms
//!   are added one by one. Lane terms use fused `r2 = fma(dz, dz, fma(dy, dy, dx * dx))` (and the
//!   same for the projection `dot`); tail terms use unfused `dx * dx + dy * dy + dz * dz`.
//! * FP32: the same with 8 lanes over `8 * floor(n / 8)` atoms; lane `k` and lane `k + 4` are
//!   added first, then `(t0 + t1) + (t2 + t3)`. Terms are computed in `f32` and summed in `f64`.
//!
//! The scalar code is the specification (`f64::mul_add` is a correctly rounded FMA); the SIMD
//! paths are faster encodings of it and are checked against it bit for bit in the tests.

use std::sync::atomic::{AtomicU8, Ordering};

/// Raw sums for one run. Point target: `(sum q / r^2, sum q / r)` (second is 0 without energy).
/// Vector target: `(sum q (d . v) / r^3, 0)`.
pub type RunSums = (f64, f64);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimdBackend {
    Avx512,
    Avx2Fma,
    Scalar,
}

static SIMD_CAPS_CACHE: AtomicU8 = AtomicU8::new(0);

impl SimdBackend {
    pub fn detect() -> SimdBackend {
        match SIMD_CAPS_CACHE.load(Ordering::Relaxed) {
            1 => return SimdBackend::Scalar,
            2 => return SimdBackend::Avx2Fma,
            3 => return SimdBackend::Avx512,
            _ => {}
        }
        #[allow(unused_mut)]
        let mut backend = SimdBackend::Scalar;
        #[cfg(target_arch = "x86_64")]
        {
            let avx2 = std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma");
            if avx2 && std::arch::is_x86_feature_detected!("avx512f") {
                backend = SimdBackend::Avx512;
            } else if avx2 {
                backend = SimdBackend::Avx2Fma;
            }
        }
        let code = match backend {
            SimdBackend::Scalar => 1,
            SimdBackend::Avx2Fma => 2,
            SimdBackend::Avx512 => 3,
        };
        SIMD_CAPS_CACHE.store(code, Ordering::Relaxed);
        backend
    }

    pub fn name(self) -> &'static str {
        match self {
            SimdBackend::Avx512 => "avx512",
            SimdBackend::Avx2Fma => "avx2+fma",
            SimdBackend::Scalar => "scalar",
        }
    }
}

/// Target geometry for one (frame, target): point `t`, plus unit vector `v` for vector targets.
#[derive(Clone, Copy, Debug)]
pub struct TargetGeom {
    pub tx: f64,
    pub ty: f64,
    pub tz: f64,
    pub vx: f64,
    pub vy: f64,
    pub vz: f64,
}

// ----------------------------------------------------------------------------------------------
// Scalar reference
// ----------------------------------------------------------------------------------------------

#[inline(always)]
fn fma64(a: f64, b: f64, c: f64) -> f64 {
    a.mul_add(b, c)
}

#[inline(always)]
fn fma32(a: f32, b: f32, c: f32) -> f32 {
    a.mul_add(b, c)
}

pub fn point_scalar_fp64(xs: &[f32], ys: &[f32], zs: &[f32], qs: &[f64], g: &TargetGeom, energy: bool) -> RunSums {
    let n = xs.len();
    let nb = n / 4 * 4;
    let (mut af, mut ae) = ([0.0f64; 4], [0.0f64; 4]);
    for i in 0..nb {
        let dx = (xs[i] as f64) - g.tx;
        let dy = (ys[i] as f64) - g.ty;
        let dz = (zs[i] as f64) - g.tz;
        let r2 = fma64(dz, dz, fma64(dy, dy, dx * dx));
        af[i & 3] += qs[i] / r2;
        if energy {
            ae[i & 3] += qs[i] / r2.sqrt();
        }
    }
    let mut sf = (af[0] + af[1]) + (af[2] + af[3]);
    let mut se = if energy { (ae[0] + ae[1]) + (ae[2] + ae[3]) } else { 0.0 };
    for i in nb..n {
        let dx = (xs[i] as f64) - g.tx;
        let dy = (ys[i] as f64) - g.ty;
        let dz = (zs[i] as f64) - g.tz;
        let r2 = dx * dx + dy * dy + dz * dz;
        sf += qs[i] / r2;
        if energy {
            se += qs[i] / r2.sqrt();
        }
    }
    (sf, se)
}

pub fn vector_scalar_fp64(xs: &[f32], ys: &[f32], zs: &[f32], qs: &[f64], g: &TargetGeom) -> RunSums {
    let n = xs.len();
    let nb = n / 4 * 4;
    let mut af = [0.0f64; 4];
    for i in 0..nb {
        let dx = (xs[i] as f64) - g.tx;
        let dy = (ys[i] as f64) - g.ty;
        let dz = (zs[i] as f64) - g.tz;
        let r2 = fma64(dz, dz, fma64(dy, dy, dx * dx));
        let r3 = r2 * r2.sqrt();
        let dot = fma64(dz, g.vz, fma64(dy, g.vy, dx * g.vx));
        af[i & 3] += (qs[i] * dot) / r3;
    }
    let mut sf = (af[0] + af[1]) + (af[2] + af[3]);
    for i in nb..n {
        let dx = (xs[i] as f64) - g.tx;
        let dy = (ys[i] as f64) - g.ty;
        let dz = (zs[i] as f64) - g.tz;
        let r2 = dx * dx + dy * dy + dz * dz;
        let r = r2.sqrt();
        let dot = dx * g.vx + dy * g.vy + dz * g.vz;
        sf += qs[i] * dot / (r2 * r);
    }
    (sf, 0.0)
}

pub fn point_scalar_fp32(xs: &[f32], ys: &[f32], zs: &[f32], qs: &[f32], g: &TargetGeom, energy: bool) -> RunSums {
    let (tx, ty, tz) = (g.tx as f32, g.ty as f32, g.tz as f32);
    let n = xs.len();
    let nb = n / 8 * 8;
    let (mut af, mut ae) = ([0.0f64; 8], [0.0f64; 8]);
    for i in 0..nb {
        let dx = xs[i] - tx;
        let dy = ys[i] - ty;
        let dz = zs[i] - tz;
        let r2 = fma32(dz, dz, fma32(dy, dy, dx * dx));
        af[i & 7] += (qs[i] / r2) as f64;
        if energy {
            ae[i & 7] += (qs[i] / r2.sqrt()) as f64;
        }
    }
    let combine = |a: &[f64; 8]| {
        let t = [a[0] + a[4], a[1] + a[5], a[2] + a[6], a[3] + a[7]];
        (t[0] + t[1]) + (t[2] + t[3])
    };
    let mut sf = combine(&af);
    let mut se = if energy { combine(&ae) } else { 0.0 };
    for i in nb..n {
        let dx = xs[i] - tx;
        let dy = ys[i] - ty;
        let dz = zs[i] - tz;
        let r2 = dx * dx + dy * dy + dz * dz;
        sf += (qs[i] / r2) as f64;
        if energy {
            se += (qs[i] / r2.sqrt()) as f64;
        }
    }
    (sf, se)
}

pub fn vector_scalar_fp32(xs: &[f32], ys: &[f32], zs: &[f32], qs: &[f32], g: &TargetGeom) -> RunSums {
    let (tx, ty, tz) = (g.tx as f32, g.ty as f32, g.tz as f32);
    let (vx, vy, vz) = (g.vx as f32, g.vy as f32, g.vz as f32);
    let n = xs.len();
    let nb = n / 8 * 8;
    let mut af = [0.0f64; 8];
    for i in 0..nb {
        let dx = xs[i] - tx;
        let dy = ys[i] - ty;
        let dz = zs[i] - tz;
        let r2 = fma32(dz, dz, fma32(dy, dy, dx * dx));
        let r3 = r2 * r2.sqrt();
        let dot = fma32(dz, vz, fma32(dy, vy, dx * vx));
        af[i & 7] += ((qs[i] * dot) / r3) as f64;
    }
    let t = [af[0] + af[4], af[1] + af[5], af[2] + af[6], af[3] + af[7]];
    let mut sf = (t[0] + t[1]) + (t[2] + t[3]);
    for i in nb..n {
        let dx = xs[i] - tx;
        let dy = ys[i] - ty;
        let dz = zs[i] - tz;
        let r2 = dx * dx + dy * dy + dz * dz;
        let r = r2.sqrt();
        let dot = dx * vx + dy * vy + dz * vz;
        sf += (qs[i] * dot / (r2 * r)) as f64;
    }
    (sf, 0.0)
}

// ----------------------------------------------------------------------------------------------
// AVX2 + FMA
// ----------------------------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::{RunSums, TargetGeom};
    use std::arch::x86_64::*;

    #[inline(always)]
    unsafe fn hsum4(v: __m256d) -> f64 {
        let mut t = [0.0f64; 4];
        _mm256_storeu_pd(t.as_mut_ptr(), v);
        (t[0] + t[1]) + (t[2] + t[3])
    }

    /// 4 lane terms of a point target starting at atom `i` (fused r2) using hoisted target coords.
    #[inline(always)]
    unsafe fn point_terms4_hoisted(
        xs: *const f32,
        ys: *const f32,
        zs: *const f32,
        qs: *const f64,
        i: usize,
        tx: __m256d,
        ty: __m256d,
        tz: __m256d,
    ) -> (__m256d, __m256d) {
        let dx = _mm256_sub_pd(_mm256_cvtps_pd(_mm_loadu_ps(xs.add(i))), tx);
        let dy = _mm256_sub_pd(_mm256_cvtps_pd(_mm_loadu_ps(ys.add(i))), ty);
        let dz = _mm256_sub_pd(_mm256_cvtps_pd(_mm_loadu_ps(zs.add(i))), tz);
        let r2 = _mm256_fmadd_pd(dz, dz, _mm256_fmadd_pd(dy, dy, _mm256_mul_pd(dx, dx)));
        (_mm256_loadu_pd(qs.add(i)), r2)
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn point_avx2_fp64(xs: &[f32], ys: &[f32], zs: &[f32], qs: &[f64], g: &TargetGeom, energy: bool) -> RunSums {
        let n = xs.len();
        let nb = n / 4 * 4;
        let (xp, yp, zp, qp) = (xs.as_ptr(), ys.as_ptr(), zs.as_ptr(), qs.as_ptr());
        let (tx, ty, tz) = (_mm256_set1_pd(g.tx), _mm256_set1_pd(g.ty), _mm256_set1_pd(g.tz));
        let mut af = _mm256_setzero_pd();
        let mut ae = _mm256_setzero_pd();
        let mut i = 0;
        if energy {
            while i + 8 <= nb {
                let (q0, r2_0) = point_terms4_hoisted(xp, yp, zp, qp, i, tx, ty, tz);
                let (q1, r2_1) = point_terms4_hoisted(xp, yp, zp, qp, i + 4, tx, ty, tz);
                let f0 = _mm256_div_pd(q0, r2_0);
                let f1 = _mm256_div_pd(q1, r2_1);
                let e0 = _mm256_div_pd(q0, _mm256_sqrt_pd(r2_0));
                let e1 = _mm256_div_pd(q1, _mm256_sqrt_pd(r2_1));
                af = _mm256_add_pd(af, f0);
                af = _mm256_add_pd(af, f1);
                ae = _mm256_add_pd(ae, e0);
                ae = _mm256_add_pd(ae, e1);
                i += 8;
            }
            if i < nb {
                let (q, r2) = point_terms4_hoisted(xp, yp, zp, qp, i, tx, ty, tz);
                af = _mm256_add_pd(af, _mm256_div_pd(q, r2));
                ae = _mm256_add_pd(ae, _mm256_div_pd(q, _mm256_sqrt_pd(r2)));
            }
        } else {
            while i + 8 <= nb {
                let (q0, r2_0) = point_terms4_hoisted(xp, yp, zp, qp, i, tx, ty, tz);
                let (q1, r2_1) = point_terms4_hoisted(xp, yp, zp, qp, i + 4, tx, ty, tz);
                let f0 = _mm256_div_pd(q0, r2_0);
                let f1 = _mm256_div_pd(q1, r2_1);
                af = _mm256_add_pd(af, f0);
                af = _mm256_add_pd(af, f1);
                i += 8;
            }
            if i < nb {
                let (q, r2) = point_terms4_hoisted(xp, yp, zp, qp, i, tx, ty, tz);
                af = _mm256_add_pd(af, _mm256_div_pd(q, r2));
            }
        }
        super::finish_point_fp64(xs, ys, zs, qs, g, energy, nb, hsum4(af), if energy { hsum4(ae) } else { 0.0 })
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn vector_avx2_fp64(xs: &[f32], ys: &[f32], zs: &[f32], qs: &[f64], g: &TargetGeom) -> RunSums {
        let n = xs.len();
        let nb = n / 4 * 4;
        let (xp, yp, zp, qp) = (xs.as_ptr(), ys.as_ptr(), zs.as_ptr(), qs.as_ptr());
        let (tx, ty, tz) = (_mm256_set1_pd(g.tx), _mm256_set1_pd(g.ty), _mm256_set1_pd(g.tz));
        let (vx, vy, vz) = (_mm256_set1_pd(g.vx), _mm256_set1_pd(g.vy), _mm256_set1_pd(g.vz));
        let mut af = _mm256_setzero_pd();
        let mut i = 0;
        while i + 8 <= nb {
            let dx0 = _mm256_sub_pd(_mm256_cvtps_pd(_mm_loadu_ps(xp.add(i))), tx);
            let dy0 = _mm256_sub_pd(_mm256_cvtps_pd(_mm_loadu_ps(yp.add(i))), ty);
            let dz0 = _mm256_sub_pd(_mm256_cvtps_pd(_mm_loadu_ps(zp.add(i))), tz);
            let dx1 = _mm256_sub_pd(_mm256_cvtps_pd(_mm_loadu_ps(xp.add(i + 4))), tx);
            let dy1 = _mm256_sub_pd(_mm256_cvtps_pd(_mm_loadu_ps(yp.add(i + 4))), ty);
            let dz1 = _mm256_sub_pd(_mm256_cvtps_pd(_mm_loadu_ps(zp.add(i + 4))), tz);
            let r2_0 = _mm256_fmadd_pd(dz0, dz0, _mm256_fmadd_pd(dy0, dy0, _mm256_mul_pd(dx0, dx0)));
            let r2_1 = _mm256_fmadd_pd(dz1, dz1, _mm256_fmadd_pd(dy1, dy1, _mm256_mul_pd(dx1, dx1)));
            let r3_0 = _mm256_mul_pd(r2_0, _mm256_sqrt_pd(r2_0));
            let r3_1 = _mm256_mul_pd(r2_1, _mm256_sqrt_pd(r2_1));
            let dot0 = _mm256_fmadd_pd(dz0, vz, _mm256_fmadd_pd(dy0, vy, _mm256_mul_pd(dx0, vx)));
            let dot1 = _mm256_fmadd_pd(dz1, vz, _mm256_fmadd_pd(dy1, vy, _mm256_mul_pd(dx1, vx)));
            let num0 = _mm256_mul_pd(_mm256_loadu_pd(qp.add(i)), dot0);
            let num1 = _mm256_mul_pd(_mm256_loadu_pd(qp.add(i + 4)), dot1);
            let t0 = _mm256_div_pd(num0, r3_0);
            let t1 = _mm256_div_pd(num1, r3_1);
            af = _mm256_add_pd(af, t0);
            af = _mm256_add_pd(af, t1);
            i += 8;
        }
        if i < nb {
            let dx = _mm256_sub_pd(_mm256_cvtps_pd(_mm_loadu_ps(xp.add(i))), tx);
            let dy = _mm256_sub_pd(_mm256_cvtps_pd(_mm_loadu_ps(yp.add(i))), ty);
            let dz = _mm256_sub_pd(_mm256_cvtps_pd(_mm_loadu_ps(zp.add(i))), tz);
            let r2 = _mm256_fmadd_pd(dz, dz, _mm256_fmadd_pd(dy, dy, _mm256_mul_pd(dx, dx)));
            let r3 = _mm256_mul_pd(r2, _mm256_sqrt_pd(r2));
            let dot = _mm256_fmadd_pd(dz, vz, _mm256_fmadd_pd(dy, vy, _mm256_mul_pd(dx, vx)));
            let num = _mm256_mul_pd(_mm256_loadu_pd(qp.add(i)), dot);
            af = _mm256_add_pd(af, _mm256_div_pd(num, r3));
        }
        super::finish_vector_fp64(xs, ys, zs, qs, g, nb, hsum4(af))
    }

    /// 8 f32 lane terms (field, energy) of a point target starting at atom `i`.
    #[inline(always)]
    unsafe fn point_terms8_f32(xs: *const f32, ys: *const f32, zs: *const f32, qs: *const f32, i: usize, t: (__m256, __m256, __m256)) -> (__m256, __m256) {
        let dx = _mm256_sub_ps(_mm256_loadu_ps(xs.add(i)), t.0);
        let dy = _mm256_sub_ps(_mm256_loadu_ps(ys.add(i)), t.1);
        let dz = _mm256_sub_ps(_mm256_loadu_ps(zs.add(i)), t.2);
        let r2 = _mm256_fmadd_ps(dz, dz, _mm256_fmadd_ps(dy, dy, _mm256_mul_ps(dx, dx)));
        (_mm256_loadu_ps(qs.add(i)), r2)
    }

    #[inline(always)]
    unsafe fn acc8(lo: &mut __m256d, hi: &mut __m256d, term: __m256) {
        *lo = _mm256_add_pd(*lo, _mm256_cvtps_pd(_mm256_castps256_ps128(term)));
        *hi = _mm256_add_pd(*hi, _mm256_cvtps_pd(_mm256_extractf128_ps(term, 1)));
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn point_avx2_fp32(xs: &[f32], ys: &[f32], zs: &[f32], qs: &[f32], g: &TargetGeom, energy: bool) -> RunSums {
        let n = xs.len();
        let nb = n / 8 * 8;
        let t = (_mm256_set1_ps(g.tx as f32), _mm256_set1_ps(g.ty as f32), _mm256_set1_ps(g.tz as f32));
        let (xp, yp, zp, qp) = (xs.as_ptr(), ys.as_ptr(), zs.as_ptr(), qs.as_ptr());
        let (mut flo, mut fhi, mut elo, mut ehi) = (_mm256_setzero_pd(), _mm256_setzero_pd(), _mm256_setzero_pd(), _mm256_setzero_pd());
        let mut i = 0;
        if energy {
            while i + 16 <= nb {
                let (q0, r2_0) = point_terms8_f32(xp, yp, zp, qp, i, t);
                let (q1, r2_1) = point_terms8_f32(xp, yp, zp, qp, i + 8, t);
                let f0 = _mm256_div_ps(q0, r2_0);
                let f1 = _mm256_div_ps(q1, r2_1);
                let e0 = _mm256_div_ps(q0, _mm256_sqrt_ps(r2_0));
                let e1 = _mm256_div_ps(q1, _mm256_sqrt_ps(r2_1));
                acc8(&mut flo, &mut fhi, f0);
                acc8(&mut flo, &mut fhi, f1);
                acc8(&mut elo, &mut ehi, e0);
                acc8(&mut elo, &mut ehi, e1);
                i += 16;
            }
            if i < nb {
                let (q, r2) = point_terms8_f32(xp, yp, zp, qp, i, t);
                acc8(&mut flo, &mut fhi, _mm256_div_ps(q, r2));
                acc8(&mut elo, &mut ehi, _mm256_div_ps(q, _mm256_sqrt_ps(r2)));
            }
        } else {
            while i + 16 <= nb {
                let (q0, r2_0) = point_terms8_f32(xp, yp, zp, qp, i, t);
                let (q1, r2_1) = point_terms8_f32(xp, yp, zp, qp, i + 8, t);
                let f0 = _mm256_div_ps(q0, r2_0);
                let f1 = _mm256_div_ps(q1, r2_1);
                acc8(&mut flo, &mut fhi, f0);
                acc8(&mut flo, &mut fhi, f1);
                i += 16;
            }
            if i < nb {
                let (q, r2) = point_terms8_f32(xp, yp, zp, qp, i, t);
                acc8(&mut flo, &mut fhi, _mm256_div_ps(q, r2));
            }
        }
        let sf = hsum4(_mm256_add_pd(flo, fhi));
        let se = if energy { hsum4(_mm256_add_pd(elo, ehi)) } else { 0.0 };
        super::finish_point_fp32(xs, ys, zs, qs, g, energy, nb, sf, se)
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn vector_avx2_fp32(xs: &[f32], ys: &[f32], zs: &[f32], qs: &[f32], g: &TargetGeom) -> RunSums {
        let n = xs.len();
        let nb = n / 8 * 8;
        let (tx, ty, tz) = (_mm256_set1_ps(g.tx as f32), _mm256_set1_ps(g.ty as f32), _mm256_set1_ps(g.tz as f32));
        let (vx, vy, vz) = (_mm256_set1_ps(g.vx as f32), _mm256_set1_ps(g.vy as f32), _mm256_set1_ps(g.vz as f32));
        let (xp, yp, zp, qp) = (xs.as_ptr(), ys.as_ptr(), zs.as_ptr(), qs.as_ptr());
        let (mut lo, mut hi) = (_mm256_setzero_pd(), _mm256_setzero_pd());
        let mut i = 0;
        while i + 16 <= nb {
            let dx0 = _mm256_sub_ps(_mm256_loadu_ps(xp.add(i)), tx);
            let dy0 = _mm256_sub_ps(_mm256_loadu_ps(yp.add(i)), ty);
            let dz0 = _mm256_sub_ps(_mm256_loadu_ps(zp.add(i)), tz);
            let dx1 = _mm256_sub_ps(_mm256_loadu_ps(xp.add(i + 8)), tx);
            let dy1 = _mm256_sub_ps(_mm256_loadu_ps(yp.add(i + 8)), ty);
            let dz1 = _mm256_sub_ps(_mm256_loadu_ps(zp.add(i + 8)), tz);
            let r2_0 = _mm256_fmadd_ps(dz0, dz0, _mm256_fmadd_ps(dy0, dy0, _mm256_mul_ps(dx0, dx0)));
            let r2_1 = _mm256_fmadd_ps(dz1, dz1, _mm256_fmadd_ps(dy1, dy1, _mm256_mul_ps(dx1, dx1)));
            let r3_0 = _mm256_mul_ps(r2_0, _mm256_sqrt_ps(r2_0));
            let r3_1 = _mm256_mul_ps(r2_1, _mm256_sqrt_ps(r2_1));
            let dot0 = _mm256_fmadd_ps(dz0, vz, _mm256_fmadd_ps(dy0, vy, _mm256_mul_ps(dx0, vx)));
            let dot1 = _mm256_fmadd_ps(dz1, vz, _mm256_fmadd_ps(dy1, vy, _mm256_mul_ps(dx1, vx)));
            let t0 = _mm256_div_ps(_mm256_mul_ps(_mm256_loadu_ps(qp.add(i)), dot0), r3_0);
            let t1 = _mm256_div_ps(_mm256_mul_ps(_mm256_loadu_ps(qp.add(i + 8)), dot1), r3_1);
            acc8(&mut lo, &mut hi, t0);
            acc8(&mut lo, &mut hi, t1);
            i += 16;
        }
        if i < nb {
            let dx = _mm256_sub_ps(_mm256_loadu_ps(xp.add(i)), tx);
            let dy = _mm256_sub_ps(_mm256_loadu_ps(yp.add(i)), ty);
            let dz = _mm256_sub_ps(_mm256_loadu_ps(zp.add(i)), tz);
            let r2 = _mm256_fmadd_ps(dz, dz, _mm256_fmadd_ps(dy, dy, _mm256_mul_ps(dx, dx)));
            let r3 = _mm256_mul_ps(r2, _mm256_sqrt_ps(r2));
            let dot = _mm256_fmadd_ps(dz, vz, _mm256_fmadd_ps(dy, vy, _mm256_mul_ps(dx, vx)));
            acc8(&mut lo, &mut hi, _mm256_div_ps(_mm256_mul_ps(_mm256_loadu_ps(qp.add(i)), dot), r3));
        }
        super::finish_vector_fp32(xs, ys, zs, qs, g, nb, hsum4(_mm256_add_pd(lo, hi)))
    }

    // ------------------------------------------------------------------------------------------
    // AVX-512 (FP64): 8 atoms per step, added to the 4-lane accumulator in two halves so the
    // summation order is exactly the AVX2 / scalar one.
    // ------------------------------------------------------------------------------------------

    #[target_feature(enable = "avx512f,avx2,fma")]
    pub unsafe fn point_avx512_fp64(xs: &[f32], ys: &[f32], zs: &[f32], qs: &[f64], g: &TargetGeom, energy: bool) -> RunSums {
        let n = xs.len();
        let nb = n / 4 * 4;
        let (xp, yp, zp, qp) = (xs.as_ptr(), ys.as_ptr(), zs.as_ptr(), qs.as_ptr());
        let (tx, ty, tz) = (_mm512_set1_pd(g.tx), _mm512_set1_pd(g.ty), _mm512_set1_pd(g.tz));
        let mut af = _mm256_setzero_pd();
        let mut ae = _mm256_setzero_pd();
        let mut i = 0;
        while i + 8 <= nb {
            let dx = _mm512_sub_pd(_mm512_cvtps_pd(_mm256_loadu_ps(xp.add(i))), tx);
            let dy = _mm512_sub_pd(_mm512_cvtps_pd(_mm256_loadu_ps(yp.add(i))), ty);
            let dz = _mm512_sub_pd(_mm512_cvtps_pd(_mm256_loadu_ps(zp.add(i))), tz);
            let r2 = _mm512_fmadd_pd(dz, dz, _mm512_fmadd_pd(dy, dy, _mm512_mul_pd(dx, dx)));
            let q = _mm512_loadu_pd(qp.add(i));
            let tf = _mm512_div_pd(q, r2);
            af = _mm256_add_pd(af, _mm512_castpd512_pd256(tf));
            af = _mm256_add_pd(af, _mm512_extractf64x4_pd(tf, 1));
            if energy {
                let te = _mm512_div_pd(q, _mm512_sqrt_pd(r2));
                ae = _mm256_add_pd(ae, _mm512_castpd512_pd256(te));
                ae = _mm256_add_pd(ae, _mm512_extractf64x4_pd(te, 1));
            }
            i += 8;
        }
        if i < nb {
            let (q, r2) = point_terms4_hoisted(
                xp,
                yp,
                zp,
                qp,
                i,
                _mm256_set1_pd(g.tx),
                _mm256_set1_pd(g.ty),
                _mm256_set1_pd(g.tz),
            );
            af = _mm256_add_pd(af, _mm256_div_pd(q, r2));
            if energy {
                ae = _mm256_add_pd(ae, _mm256_div_pd(q, _mm256_sqrt_pd(r2)));
            }
        }
        super::finish_point_fp64(xs, ys, zs, qs, g, energy, nb, hsum4(af), if energy { hsum4(ae) } else { 0.0 })
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    pub unsafe fn vector_avx512_fp64(xs: &[f32], ys: &[f32], zs: &[f32], qs: &[f64], g: &TargetGeom) -> RunSums {
        let n = xs.len();
        let nb = n / 4 * 4;
        let (xp, yp, zp, qp) = (xs.as_ptr(), ys.as_ptr(), zs.as_ptr(), qs.as_ptr());
        let (tx, ty, tz) = (_mm512_set1_pd(g.tx), _mm512_set1_pd(g.ty), _mm512_set1_pd(g.tz));
        let (vx, vy, vz) = (_mm512_set1_pd(g.vx), _mm512_set1_pd(g.vy), _mm512_set1_pd(g.vz));
        let mut af = _mm256_setzero_pd();
        let mut i = 0;
        while i + 8 <= nb {
            let dx = _mm512_sub_pd(_mm512_cvtps_pd(_mm256_loadu_ps(xp.add(i))), tx);
            let dy = _mm512_sub_pd(_mm512_cvtps_pd(_mm256_loadu_ps(yp.add(i))), ty);
            let dz = _mm512_sub_pd(_mm512_cvtps_pd(_mm256_loadu_ps(zp.add(i))), tz);
            let r2 = _mm512_fmadd_pd(dz, dz, _mm512_fmadd_pd(dy, dy, _mm512_mul_pd(dx, dx)));
            let r3 = _mm512_mul_pd(r2, _mm512_sqrt_pd(r2));
            let dot = _mm512_fmadd_pd(dz, vz, _mm512_fmadd_pd(dy, vy, _mm512_mul_pd(dx, vx)));
            let t = _mm512_div_pd(_mm512_mul_pd(_mm512_loadu_pd(qp.add(i)), dot), r3);
            af = _mm256_add_pd(af, _mm512_castpd512_pd256(t));
            af = _mm256_add_pd(af, _mm512_extractf64x4_pd(t, 1));
            i += 8;
        }
        if i < nb {
            let dx = _mm256_sub_pd(_mm256_cvtps_pd(_mm_loadu_ps(xp.add(i))), _mm256_set1_pd(g.tx));
            let dy = _mm256_sub_pd(_mm256_cvtps_pd(_mm_loadu_ps(yp.add(i))), _mm256_set1_pd(g.ty));
            let dz = _mm256_sub_pd(_mm256_cvtps_pd(_mm_loadu_ps(zp.add(i))), _mm256_set1_pd(g.tz));
            let r2 = _mm256_fmadd_pd(dz, dz, _mm256_fmadd_pd(dy, dy, _mm256_mul_pd(dx, dx)));
            let r3 = _mm256_mul_pd(r2, _mm256_sqrt_pd(r2));
            let dot = _mm256_fmadd_pd(
                dz,
                _mm256_set1_pd(g.vz),
                _mm256_fmadd_pd(dy, _mm256_set1_pd(g.vy), _mm256_mul_pd(dx, _mm256_set1_pd(g.vx))),
            );
            af = _mm256_add_pd(af, _mm256_div_pd(_mm256_mul_pd(_mm256_loadu_pd(qp.add(i)), dot), r3));
        }
        super::finish_vector_fp64(xs, ys, zs, qs, g, nb, hsum4(af))
    }
}

// Unfused tails shared by the SIMD paths (identical to the scalar reference tails).

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn finish_point_fp64(xs: &[f32], ys: &[f32], zs: &[f32], qs: &[f64], g: &TargetGeom, energy: bool, nb: usize, mut sf: f64, mut se: f64) -> RunSums {
    for i in nb..xs.len() {
        let dx = (xs[i] as f64) - g.tx;
        let dy = (ys[i] as f64) - g.ty;
        let dz = (zs[i] as f64) - g.tz;
        let r2 = dx * dx + dy * dy + dz * dz;
        sf += qs[i] / r2;
        if energy {
            se += qs[i] / r2.sqrt();
        }
    }
    (sf, se)
}

#[inline(always)]
fn finish_vector_fp64(xs: &[f32], ys: &[f32], zs: &[f32], qs: &[f64], g: &TargetGeom, nb: usize, mut sf: f64) -> RunSums {
    for i in nb..xs.len() {
        let dx = (xs[i] as f64) - g.tx;
        let dy = (ys[i] as f64) - g.ty;
        let dz = (zs[i] as f64) - g.tz;
        let r2 = dx * dx + dy * dy + dz * dz;
        let r = r2.sqrt();
        let dot = dx * g.vx + dy * g.vy + dz * g.vz;
        sf += qs[i] * dot / (r2 * r);
    }
    (sf, 0.0)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn finish_point_fp32(xs: &[f32], ys: &[f32], zs: &[f32], qs: &[f32], g: &TargetGeom, energy: bool, nb: usize, mut sf: f64, mut se: f64) -> RunSums {
    let (tx, ty, tz) = (g.tx as f32, g.ty as f32, g.tz as f32);
    for i in nb..xs.len() {
        let dx = xs[i] - tx;
        let dy = ys[i] - ty;
        let dz = zs[i] - tz;
        let r2 = dx * dx + dy * dy + dz * dz;
        sf += (qs[i] / r2) as f64;
        if energy {
            se += (qs[i] / r2.sqrt()) as f64;
        }
    }
    (sf, se)
}

#[inline(always)]
fn finish_vector_fp32(xs: &[f32], ys: &[f32], zs: &[f32], qs: &[f32], g: &TargetGeom, nb: usize, mut sf: f64) -> RunSums {
    let (tx, ty, tz) = (g.tx as f32, g.ty as f32, g.tz as f32);
    let (vx, vy, vz) = (g.vx as f32, g.vy as f32, g.vz as f32);
    for i in nb..xs.len() {
        let dx = xs[i] - tx;
        let dy = ys[i] - ty;
        let dz = zs[i] - tz;
        let r2 = dx * dx + dy * dy + dz * dz;
        let r = r2.sqrt();
        let dot = dx * vx + dy * vy + dz * vz;
        sf += (qs[i] * dot / (r2 * r)) as f64;
    }
    (sf, 0.0)
}

// ----------------------------------------------------------------------------------------------
// Dispatch
// ----------------------------------------------------------------------------------------------

pub fn point_fp64(b: SimdBackend, xs: &[f32], ys: &[f32], zs: &[f32], qs: &[f64], g: &TargetGeom, energy: bool) -> RunSums {
    match b {
        #[cfg(target_arch = "x86_64")]
        SimdBackend::Avx512 => unsafe { x86::point_avx512_fp64(xs, ys, zs, qs, g, energy) },
        #[cfg(target_arch = "x86_64")]
        SimdBackend::Avx2Fma => unsafe { x86::point_avx2_fp64(xs, ys, zs, qs, g, energy) },
        _ => point_scalar_fp64(xs, ys, zs, qs, g, energy),
    }
}

pub fn vector_fp64(b: SimdBackend, xs: &[f32], ys: &[f32], zs: &[f32], qs: &[f64], g: &TargetGeom) -> RunSums {
    match b {
        #[cfg(target_arch = "x86_64")]
        SimdBackend::Avx512 => unsafe { x86::vector_avx512_fp64(xs, ys, zs, qs, g) },
        #[cfg(target_arch = "x86_64")]
        SimdBackend::Avx2Fma => unsafe { x86::vector_avx2_fp64(xs, ys, zs, qs, g) },
        _ => vector_scalar_fp64(xs, ys, zs, qs, g),
    }
}

pub fn point_fp32(b: SimdBackend, xs: &[f32], ys: &[f32], zs: &[f32], qs: &[f32], g: &TargetGeom, energy: bool) -> RunSums {
    match b {
        #[cfg(target_arch = "x86_64")]
        SimdBackend::Avx512 | SimdBackend::Avx2Fma => unsafe { x86::point_avx2_fp32(xs, ys, zs, qs, g, energy) },
        _ => point_scalar_fp32(xs, ys, zs, qs, g, energy),
    }
}

pub fn vector_fp32(b: SimdBackend, xs: &[f32], ys: &[f32], zs: &[f32], qs: &[f32], g: &TargetGeom) -> RunSums {
    match b {
        #[cfg(target_arch = "x86_64")]
        SimdBackend::Avx512 | SimdBackend::Avx2Fma => unsafe { x86::vector_avx2_fp32(xs, ys, zs, qs, g) },
        _ => vector_scalar_fp32(xs, ys, zs, qs, g),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    type Fixture = (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f64>, Vec<f32>);
    /// Deterministic pseudo-random run with realistic coordinates and charges.
    fn run(n: usize, seed: u64) -> Fixture {
        let mut s = seed;
        let mut next = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 11) as f64) / ((1u64 << 53) as f64)
        };
        let (mut x, mut y, mut z, mut q) = (vec![], vec![], vec![], vec![]);
        for _ in 0..n {
            x.push((next() * 60.0 - 30.0) as f32);
            y.push((next() * 60.0 - 30.0) as f32);
            z.push((next() * 60.0 - 30.0) as f32);
            q.push(next() * 2.0 - 1.0);
        }
        let q32 = q.iter().map(|&v| v as f32).collect();
        (x, y, z, q, q32)
    }

    #[test]
    fn simd_paths_equal_scalar_reference_bitwise() {
        let g = TargetGeom { tx: 0.123, ty: -1.5, tz: 2.25, vx: 0.6, vy: 0.0, vz: 0.8 };
        let backends = [SimdBackend::detect(), SimdBackend::Avx2Fma, SimdBackend::Scalar];
        for n in [0usize, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 1000, 4099] {
            let (x, y, z, q, q32) = run(n, n as u64 + 7);
            for &b in &backends {
                if b == SimdBackend::Avx512 && SimdBackend::detect() != SimdBackend::Avx512 {
                    continue;
                }
                if b == SimdBackend::Avx2Fma && SimdBackend::detect() == SimdBackend::Scalar {
                    continue;
                }
                for e in [false, true] {
                    let a = point_fp64(b, &x, &y, &z, &q, &g, e);
                    let r = point_scalar_fp64(&x, &y, &z, &q, &g, e);
                    assert_eq!((a.0.to_bits(), a.1.to_bits()), (r.0.to_bits(), r.1.to_bits()), "point fp64 {b:?} n={n} e={e}");
                    let a = point_fp32(b, &x, &y, &z, &q32, &g, e);
                    let r = point_scalar_fp32(&x, &y, &z, &q32, &g, e);
                    assert_eq!((a.0.to_bits(), a.1.to_bits()), (r.0.to_bits(), r.1.to_bits()), "point fp32 {b:?} n={n} e={e}");
                }
                let a = vector_fp64(b, &x, &y, &z, &q, &g);
                let r = vector_scalar_fp64(&x, &y, &z, &q, &g);
                assert_eq!(a.0.to_bits(), r.0.to_bits(), "vector fp64 {b:?} n={n}");
                let a = vector_fp32(b, &x, &y, &z, &q32, &g);
                let r = vector_scalar_fp32(&x, &y, &z, &q32, &g);
                assert_eq!(a.0.to_bits(), r.0.to_bits(), "vector fp32 {b:?} n={n}");
            }
        }
    }
}
