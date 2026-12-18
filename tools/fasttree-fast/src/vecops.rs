//! Scalar vector operations with exactly the upstream (USE_DOUBLE) summation
//! order. These are the reference semantics; accelerated kernels must match them
//! bit-for-bit (they vectorize across independent outputs, never re-associate a sum).

#[inline(always)]
pub fn vector_multiply(f1: &[f64], f2: &[f64], n: usize, out: &mut [f64]) {
    for i in 0..n {
        out[i] = f1[i] * f2[i];
    }
}

#[inline(always)]
pub fn vector_multiply_sum(f1: &[f64], f2: &[f64], n: usize) -> f64 {
    let mut out = 0.0;
    for i in 0..n {
        out += f1[i] * f2[i];
    }
    out
}

/// sum(f1*f2*f3)
#[inline(always)]
pub fn vector_multiply3_sum(f1: &[f64], f2: &[f64], f3: &[f64], n: usize) -> f64 {
    let mut sum = 0.0;
    for i in 0..n {
        sum += f1[i] * f2[i] * f3[i];
    }
    sum
}

/// sum(f1*fBy)*sum(f2*fBy)
#[inline(always)]
pub fn vector_dot_product_rot(f1: &[f64], f2: &[f64], f_by: &[f64], n: usize) -> f64 {
    let mut out1 = 0.0;
    let mut out2 = 0.0;
    for i in 0..n {
        out1 += f1[i] * f_by[i];
        out2 += f2[i] * f_by[i];
    }
    out1 * out2
}

#[inline(always)]
pub fn vector_sum(f1: &[f64], n: usize) -> f64 {
    let mut out = 0.0;
    for i in 0..n {
        out += f1[i];
    }
    out
}

#[inline(always)]
pub fn vector_multiply_by(f: &mut [f64], f_by: f64, n: usize) {
    for i in 0..n {
        f[i] *= f_by;
    }
}

#[inline(always)]
pub fn vector_add_mult(f_tot: &mut [f64], f_add: &[f64], weight: f64, n: usize) {
    for i in 0..n {
        f_tot[i] += f_add[i] * weight;
    }
}

/// multiply the transpose of a matrix by a vector (4x4 corner of a [4][MAXCODES] matrix)
#[inline(always)]
pub fn matrixt_by_vector4(mat: &[[f64; crate::types::MAXCODES]], vec: &[f64], out: &mut [f64]) {
    for j in 0..4 {
        let mut sum = 0.0;
        for k in 0..4 {
            sum += vec[k] * mat[k][j];
        }
        out[j] = sum;
    }
}
