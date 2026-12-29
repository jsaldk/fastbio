//! Runtime-dispatched SIMD kernels (AVX-512F -> AVX2 -> scalar). No FMA: every product is
//! rounded before the addition so all paths are bit-identical to the scalar C++ reference.

use std::sync::OnceLock;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Level {
    Scalar,
    Avx2,
    Avx512,
}

static LEVEL: OnceLock<Level> = OnceLock::new();
static AVX512BW: OnceLock<bool> = OnceLock::new();

pub fn level() -> Level {
    *LEVEL.get_or_init(|| {
        if let Ok(v) = std::env::var("CLUSTALO_FAST_SIMD") {
            return match v.as_str() {
                "scalar" => Level::Scalar,
                "avx2" => Level::Avx2,
                "avx512" => Level::Avx512,
                other => panic!("CLUSTALO_FAST_SIMD={other}: expected scalar|avx2|avx512"),
            };
        }
        detect()
    })
}

#[inline]
pub fn has_avx512bw() -> bool {
    *AVX512BW.get_or_init(|| {
        if level() != Level::Avx512 {
            return false;
        }
        #[cfg(target_arch = "x86_64")]
        {
            return is_x86_feature_detected!("avx512bw");
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    })
}

fn detect() -> Level {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f") {
            return Level::Avx512;
        }
        if is_x86_feature_detected!("avx2") {
            return Level::Avx2;
        }
    }
    Level::Scalar
}

/// out[j] = sum_{a=0..19} tpt[a*w+j]*qi[a] (summed in order a = 0..19) for j in 1..w.
pub fn pf_row(qi: &[f32; 20], tpt: &[f32], w: usize, out: &mut [f32]) {
    pf_row_range(qi, tpt, w, 1, w.saturating_sub(1), out);
}

/// Banded variant: computes out[j] for j in jmin..=jmax (exact a = 0..19 no-FMA order).
pub fn pf_row_range(
    qi: &[f32; 20],
    tpt: &[f32],
    w: usize,
    jmin: usize,
    jmax: usize,
    out: &mut [f32],
) {
    assert!(tpt.len() >= 20 * w && out.len() >= w);
    if jmin > jmax || jmax >= w {
        return;
    }
    let jend = jmax + 1;
    #[cfg(target_arch = "x86_64")]
    {
        match level() {
            Level::Avx512 => return unsafe { pf_row_avx512(qi, tpt, w, jmin, jend, out) },
            Level::Avx2 => return unsafe { pf_row_avx2(qi, tpt, w, jmin, jend, out) },
            Level::Scalar => {}
        }
    }
    pf_row_scalar(qi, tpt, w, jmin, jend, out)
}

#[inline(always)]
fn pf_row_scalar(
    qi: &[f32; 20],
    tpt: &[f32],
    w: usize,
    from: usize,
    end: usize,
    out: &mut [f32],
) {
    for j in from..end {
        let mut s = tpt[j] * qi[0];
        for a in 1..20 {
            s += tpt[a * w + j] * qi[a];
        }
        out[j] = s;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn pf_row_avx2(
    qi: &[f32; 20],
    tpt: &[f32],
    w: usize,
    from: usize,
    end: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let mut j = from;
    let tp = tpt.as_ptr();
    let op = out.as_mut_ptr();
    let mut qv = [_mm256_setzero_ps(); 20];
    for a in 0..20 {
        qv[a] = _mm256_set1_ps(qi[a]);
    }
    while j + 32 <= end {
        let mut s0 = _mm256_mul_ps(_mm256_loadu_ps(tp.add(j)), qv[0]);
        let mut s1 = _mm256_mul_ps(_mm256_loadu_ps(tp.add(j + 8)), qv[0]);
        let mut s2 = _mm256_mul_ps(_mm256_loadu_ps(tp.add(j + 16)), qv[0]);
        let mut s3 = _mm256_mul_ps(_mm256_loadu_ps(tp.add(j + 24)), qv[0]);
        for a in 1..20 {
            let row = tp.add(a * w + j);
            let q = qv[a];
            s0 = _mm256_add_ps(s0, _mm256_mul_ps(_mm256_loadu_ps(row), q));
            s1 = _mm256_add_ps(s1, _mm256_mul_ps(_mm256_loadu_ps(row.add(8)), q));
            s2 = _mm256_add_ps(s2, _mm256_mul_ps(_mm256_loadu_ps(row.add(16)), q));
            s3 = _mm256_add_ps(s3, _mm256_mul_ps(_mm256_loadu_ps(row.add(24)), q));
        }
        _mm256_storeu_ps(op.add(j), s0);
        _mm256_storeu_ps(op.add(j + 8), s1);
        _mm256_storeu_ps(op.add(j + 16), s2);
        _mm256_storeu_ps(op.add(j + 24), s3);
        j += 32;
    }
    while j + 8 <= end {
        let mut s = _mm256_mul_ps(_mm256_loadu_ps(tp.add(j)), qv[0]);
        for a in 1..20 {
            let p = _mm256_mul_ps(_mm256_loadu_ps(tp.add(a * w + j)), qv[a]);
            s = _mm256_add_ps(s, p);
        }
        _mm256_storeu_ps(op.add(j), s);
        j += 8;
    }
    pf_row_scalar(qi, tpt, w, j, end, out)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn pf_row_avx512(
    qi: &[f32; 20],
    tpt: &[f32],
    w: usize,
    from: usize,
    end: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let mut j = from;
    let tp = tpt.as_ptr();
    let op = out.as_mut_ptr();
    let mut qv = [_mm512_setzero_ps(); 20];
    for a in 0..20 {
        qv[a] = _mm512_set1_ps(qi[a]);
    }
    while j + 64 <= end {
        let mut s0 = _mm512_mul_ps(_mm512_loadu_ps(tp.add(j)), qv[0]);
        let mut s1 = _mm512_mul_ps(_mm512_loadu_ps(tp.add(j + 16)), qv[0]);
        let mut s2 = _mm512_mul_ps(_mm512_loadu_ps(tp.add(j + 32)), qv[0]);
        let mut s3 = _mm512_mul_ps(_mm512_loadu_ps(tp.add(j + 48)), qv[0]);
        for a in 1..20 {
            let row = tp.add(a * w + j);
            let q = qv[a];
            s0 = _mm512_add_ps(s0, _mm512_mul_ps(_mm512_loadu_ps(row), q));
            s1 = _mm512_add_ps(s1, _mm512_mul_ps(_mm512_loadu_ps(row.add(16)), q));
            s2 = _mm512_add_ps(s2, _mm512_mul_ps(_mm512_loadu_ps(row.add(32)), q));
            s3 = _mm512_add_ps(s3, _mm512_mul_ps(_mm512_loadu_ps(row.add(48)), q));
        }
        _mm512_storeu_ps(op.add(j), s0);
        _mm512_storeu_ps(op.add(j + 16), s1);
        _mm512_storeu_ps(op.add(j + 32), s2);
        _mm512_storeu_ps(op.add(j + 48), s3);
        j += 64;
    }
    while j + 16 <= end {
        let mut s = _mm512_mul_ps(_mm512_loadu_ps(tp.add(j)), qv[0]);
        for a in 1..20 {
            let p = _mm512_mul_ps(_mm512_loadu_ps(tp.add(a * w + j)), qv[a]);
            s = _mm512_add_ps(s, p);
        }
        _mm512_storeu_ps(op.add(j), s);
        j += 16;
    }
    pf_row_scalar(qi, tpt, w, j, end, out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn simd_paths_bit_identical() {
        let w = 77;
        let mut qi = [0f32; 20];
        for a in 0..20 {
            qi[a] = 0.01 + (a as f32 * 0.731).sin().abs();
        }
        let tpt: Vec<f32> = (0..20 * w)
            .map(|k| ((k as f32) * 0.377).cos().abs() * 3.0)
            .collect();
        let mut s = vec![0f32; w];
        pf_row_scalar(&qi, &tpt, w, 1, w, &mut s);
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") {
                let mut o = vec![0f32; w];
                unsafe { pf_row_avx2(&qi, &tpt, w, 1, w, &mut o) };
                assert_eq!(o, s);
            }
            if is_x86_feature_detected!("avx512f") {
                let mut o = vec![0f32; w];
                unsafe { pf_row_avx512(&qi, &tpt, w, 1, w, &mut o) };
                assert_eq!(o, s);
            }
        }
    }
}
