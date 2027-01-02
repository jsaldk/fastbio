use crate::io::Matrix;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Metric {
    Euclidean,
    Cosine,
}

impl Metric {
    pub fn as_str(self) -> &'static str {
        match self {
            Metric::Euclidean => "euclidean",
            Metric::Cosine => "cosine",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "euclidean" | "l2" => Ok(Metric::Euclidean),
            "cosine" => Ok(Metric::Cosine),
            other => Err(format!(
                "unsupported metric '{other}' (expected euclidean or cosine)"
            )),
        }
    }
}

#[derive(Clone, Debug)]
pub struct MetricSpace {
    pub metric: Metric,
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>,
    pub zero_norm: Vec<bool>,
    use_avx2: bool,
}

impl MetricSpace {
    pub fn new(matrix: &Matrix, metric: Metric) -> Self {
        let use_avx2 = has_avx2_fma();
        match metric {
            Metric::Euclidean => Self {
                metric,
                rows: matrix.rows,
                cols: matrix.cols,
                data: matrix.data.clone(),
                zero_norm: Vec::new(),
                use_avx2,
            },
            Metric::Cosine => {
                let mut data = Vec::with_capacity(matrix.rows * matrix.cols);
                let mut zero_norm = Vec::with_capacity(matrix.rows);
                for i in 0..matrix.rows {
                    let row = matrix.row(i);
                    let mut norm_sq = 0.0f64;
                    for &v in row {
                        let vf = v as f64;
                        norm_sq += vf * vf;
                    }
                    if norm_sq == 0.0 {
                        zero_norm.push(true);
                        data.extend(std::iter::repeat_n(0.0f32, matrix.cols));
                    } else {
                        zero_norm.push(false);
                        let inv = 1.0 / norm_sq.sqrt();
                        for &v in row {
                            data.push((v as f64 * inv) as f32);
                        }
                    }
                }
                Self {
                    metric,
                    rows: matrix.rows,
                    cols: matrix.cols,
                    data,
                    zero_norm,
                    use_avx2,
                }
            }
        }
    }

    #[inline]
    pub fn row(&self, i: usize) -> &[f32] {
        let s = i * self.cols;
        &self.data[s..s + self.cols]
    }

    #[inline]
    pub fn distance(&self, i: usize, j: usize) -> f32 {
        if i == j {
            return 0.0;
        }
        let a = self.row(i);
        let b = self.row(j);
        match self.metric {
            Metric::Euclidean => {
                let sq = if self.use_avx2 {
                    sq_l2_dispatch(a, b)
                } else {
                    sq_l2_scalar(a, b)
                };
                if sq <= 0.0 { 0.0 } else { sq.sqrt() }
            }
            Metric::Cosine => {
                if self.zero_norm[i] || self.zero_norm[j] {
                    return 1.0;
                }
                let dot = if self.use_avx2 {
                    dot_dispatch(a, b)
                } else {
                    dot_scalar(a, b)
                };
                (1.0 - dot).clamp(0.0, 2.0)
            }
        }
    }

    #[inline]
    pub fn simd_name(&self) -> &'static str {
        if self.use_avx2 {
            "avx2+fma"
        } else {
            "scalar"
        }
    }
}

#[inline]
pub fn sq_l2_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let n = a.len();
    let chunks = n / 4;
    for c in 0..chunks {
        let k = c * 4;
        let d0 = a[k] - b[k];
        let d1 = a[k + 1] - b[k + 1];
        let d2 = a[k + 2] - b[k + 2];
        let d3 = a[k + 3] - b[k + 3];
        s0 += d0 * d0;
        s1 += d1 * d1;
        s2 += d2 * d2;
        s3 += d3 * d3;
    }
    let mut acc = (s0 + s1) + (s2 + s3);
    for k in (chunks * 4)..n {
        let d = a[k] - b[k];
        acc += d * d;
    }
    acc
}

#[inline]
pub fn dot_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let n = a.len();
    let chunks = n / 4;
    for c in 0..chunks {
        let k = c * 4;
        s0 += a[k] * b[k];
        s1 += a[k + 1] * b[k + 1];
        s2 += a[k + 2] * b[k + 2];
        s3 += a[k + 3] * b[k + 3];
    }
    let mut acc = (s0 + s1) + (s2 + s3);
    for k in (chunks * 4)..n {
        acc += a[k] * b[k];
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_avx2_fma() -> bool {
    std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
}

#[cfg(not(target_arch = "x86_64"))]
#[inline]
fn has_avx2_fma() -> bool {
    false
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn sq_l2_dispatch(a: &[f32], b: &[f32]) -> f32 {
    // SAFETY: Caller verified AVX2+FMA via runtime feature detection.
    unsafe { sq_l2_avx2(a, b) }
}

#[cfg(not(target_arch = "x86_64"))]
#[inline]
fn sq_l2_dispatch(a: &[f32], b: &[f32]) -> f32 {
    sq_l2_scalar(a, b)
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn dot_dispatch(a: &[f32], b: &[f32]) -> f32 {
    // SAFETY: Caller verified AVX2+FMA via runtime feature detection.
    unsafe { dot_avx2(a, b) }
}

#[cfg(not(target_arch = "x86_64"))]
#[inline]
fn dot_dispatch(a: &[f32], b: &[f32]) -> f32 {
    dot_scalar(a, b)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn sq_l2_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len();
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    let mut sum0 = _mm256_setzero_ps();
    let mut sum1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        let d0 = _mm256_sub_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)));
        sum0 = _mm256_fmadd_ps(d0, d0, sum0);
        let d1 = _mm256_sub_ps(
            _mm256_loadu_ps(pa.add(i + 8)),
            _mm256_loadu_ps(pb.add(i + 8)),
        );
        sum1 = _mm256_fmadd_ps(d1, d1, sum1);
        i += 16;
    }
    sum0 = _mm256_add_ps(sum0, sum1);
    while i + 8 <= n {
        let d0 = _mm256_sub_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)));
        sum0 = _mm256_fmadd_ps(d0, d0, sum0);
        i += 8;
    }
    let mut buf = [0.0f32; 8];
    _mm256_storeu_ps(buf.as_mut_ptr(), sum0);
    let mut acc = ((buf[0] + buf[1]) + (buf[2] + buf[3]))
        + ((buf[4] + buf[5]) + (buf[6] + buf[7]));
    while i < n {
        let d = *pa.add(i) - *pb.add(i);
        acc += d * d;
        i += 1;
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len();
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    let mut sum0 = _mm256_setzero_ps();
    let mut sum1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        sum0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), sum0);
        sum1 = _mm256_fmadd_ps(
            _mm256_loadu_ps(pa.add(i + 8)),
            _mm256_loadu_ps(pb.add(i + 8)),
            sum1,
        );
        i += 16;
    }
    sum0 = _mm256_add_ps(sum0, sum1);
    while i + 8 <= n {
        sum0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), sum0);
        i += 8;
    }
    let mut buf = [0.0f32; 8];
    _mm256_storeu_ps(buf.as_mut_ptr(), sum0);
    let mut acc = ((buf[0] + buf[1]) + (buf[2] + buf[3]))
        + ((buf[4] + buf[5]) + (buf[6] + buf[7]));
    while i < n {
        acc += *pa.add(i) * *pb.add(i);
        i += 1;
    }
    acc
}

#[inline]
pub fn cmp_dist_idx(d1: f32, i1: u32, d2: f32, i2: u32) -> std::cmp::Ordering {
    let n1 = if d1 == 0.0 { 0.0 } else { d1 };
    let n2 = if d2 == 0.0 { 0.0 } else { d2 };
    n1.total_cmp(&n2).then_with(|| i1.cmp(&i2))
}
