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
    assert!(tpt.len() >= 20 * w && out.len() >= w);
    #[cfg(target_arch = "x86_64")]
    {
        match level() {
            Level::Avx512 => return unsafe { pf_row_avx512(qi, tpt, w, out) },
            Level::Avx2 => return unsafe { pf_row_avx2(qi, tpt, w, out) },
            Level::Scalar => {}
        }
    }
    pf_row_scalar(qi, tpt, w, out, 1)
}

#[inline(always)]
fn pf_row_scalar(qi: &[f32; 20], tpt: &[f32], w: usize, out: &mut [f32], from: usize) {
    for j in from..w {
        let mut s = tpt[j] * qi[0];
        for a in 1..20 {
            s += tpt[a * w + j] * qi[a];
        }
        out[j] = s;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn pf_row_avx2(qi: &[f32; 20], tpt: &[f32], w: usize, out: &mut [f32]) {
    use std::arch::x86_64::*;
    let mut j = 1;
    let tp = tpt.as_ptr();
    while j + 8 <= w {
        let mut s = _mm256_mul_ps(_mm256_loadu_ps(tp.add(j)), _mm256_set1_ps(qi[0]));
        for a in 1..20 {
            let p = _mm256_mul_ps(_mm256_loadu_ps(tp.add(a * w + j)), _mm256_set1_ps(qi[a]));
            s = _mm256_add_ps(s, p);
        }
        _mm256_storeu_ps(out.as_mut_ptr().add(j), s);
        j += 8;
    }
    pf_row_scalar(qi, tpt, w, out, j)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn pf_row_avx512(qi: &[f32; 20], tpt: &[f32], w: usize, out: &mut [f32]) {
    use std::arch::x86_64::*;
    let mut j = 1;
    let tp = tpt.as_ptr();
    while j + 16 <= w {
        let mut s = _mm512_mul_ps(_mm512_loadu_ps(tp.add(j)), _mm512_set1_ps(qi[0]));
        for a in 1..20 {
            let p = _mm512_mul_ps(_mm512_loadu_ps(tp.add(a * w + j)), _mm512_set1_ps(qi[a]));
            s = _mm512_add_ps(s, p);
        }
        _mm512_storeu_ps(out.as_mut_ptr().add(j), s);
        j += 16;
    }
    pf_row_scalar(qi, tpt, w, out, j)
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
        pf_row_scalar(&qi, &tpt, w, &mut s, 1);
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") {
                let mut o = vec![0f32; w];
                unsafe { pf_row_avx2(&qi, &tpt, w, &mut o) };
                assert_eq!(o, s);
            }
            if is_x86_feature_detected!("avx512f") {
                let mut o = vec![0f32; w];
                unsafe { pf_row_avx512(&qi, &tpt, w, &mut o) };
                assert_eq!(o, s);
            }
        }
    }
}
