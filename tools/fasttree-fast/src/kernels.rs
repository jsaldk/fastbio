//! FFI bindings to the C SIMD kernels (csrc/ft_kernels.c) and the per-model
//! pre-transposed matrices they consume.

use crate::types::*;
use std::os::raw::c_int;

pub const LD: usize = 24;

#[repr(C)]
pub struct OutUpdArgs {
    pub ow: *mut f64,
    pub ov: *mut f64,
    pub ocd: *mut f64,
    pub w1: *const f64,
    pub c1: *const u8,
    pub v1: *const f64,
    pub w2: *const f64,
    pub c2: *const u8,
    pub v2: *const f64,
    pub wn: *const f64,
    pub cn: *const u8,
    pub vn: *const f64,
    pub n_active_old: f64,
    pub code_freq: *const f64,
    pub eigentot: *const f64,
    pub eigeninv: *const f64,
    pub eigenval: *const f64,
    pub tol: f64,
}

#[repr(C)]
pub struct LkPrepData {
    pub nc: c_int,
    pub nr: c_int,
    pub n_act: c_int,
    pub used_rates_mask: u32,
    pub rate_blk_off: [c_int; 21],
    pub n_same_blks: c_int,
    pub n_mix_blks: c_int,
    pub n_tail: c_int,
    pub ab_same: *mut f64,
    pub idx_same: *mut c_int,
    pub ab_mix: *mut f64,
    pub rate_mix: *mut u8,
    pub idx_mix: *mut c_int,
    pub tail_a: [f64; 60],
    pub tail_b: [f64; 60],
    pub tail_rate: [u8; 4],
    pub tail_idx: [c_int; 4],
    pub lkb: *mut f64,
}

#[repr(C)]
pub struct LkArgs {
    pub nc: c_int,
    pub wa: *const f64,
    pub wb: *const f64,
    pub ca: *const u8,
    pub cb: *const u8,
    pub va: *const f64,
    pub vb: *const f64,
    pub code_freq: *const f64,
    pub expeigen: *const f64,
    pub ratecat: *const u32,
    pub act_a: *const u64,
    pub act_b: *const u64,
    pub vec_a: *const u64,
    pub vec_b: *const u64,
}

#[repr(C)]
pub struct PdArgs {
    pub nc: c_int,
    pub w1: *const f64,
    pub w2: *const f64,
    pub c1: *const u8,
    pub c2: *const u8,
    pub v1: *const f64,
    pub v2: *const f64,
    pub cd2: *const f64,
    pub dist: *const f64,
    pub code_freq: *const f64,
    pub eigenval: *const f64,
    pub act1: *const u64,
    pub act2: *const u64,
    pub vec1: *const u64,
    pub vec2: *const u64,
}

#[repr(C)]
pub struct AvgArgs {
    pub nc: c_int,
    pub w1: *const f64,
    pub w2: *const f64,
    pub c1: *const u8,
    pub c2: *const u8,
    pub v1: *const f64,
    pub v2: *const f64,
    pub wo: *const f64,
    pub co: *const u8,
    pub vo: *mut f64,
    pub bw: f64,
    pub code_freq: *const f64,
    pub eigentot: *const f64,
    pub tol: f64,
    pub vec1: *const u64,
    pub vec2: *const u64,
    pub vec_o: *const u64,
}

#[repr(C)]
pub struct JcArgs {
    pub wa: *const f64,
    pub wb: *const f64,
    pub ca: *const u8,
    pub cb: *const u8,
    pub va: *const f64,
    pub vb: *const f64,
    pub psame: *const f64,
    pub pdiff: *const f64,
    pub ratecat: *const u32,
}

#[repr(C)]
pub struct PostMatArgs {
    pub w1: *const f64,
    pub w2: *const f64,
    pub c1: *const u8,
    pub c2: *const u8,
    pub v1: *const f64,
    pub v2: *const f64,
    pub wo: *mut f64,
    pub co: *mut u8,
    pub vo: *mut f64,
    pub ratecat: *const u32,
    pub expeigen1: *const f64,
    pub expeigen2: *const f64,
    pub code_freq: *const f64,
    pub statinv: *const f64,
    pub eigeninv_t: *const f64,
    pub cf_t: *const f64,
    pub ei_t: *const f64,
    pub tol: f64,
    pub act1: *const u64,
    pub act2: *const u64,
    pub vec1: *const u64,
    pub vec2: *const u64,
}

#[repr(C)]
pub struct PostJcArgs {
    pub w1: *const f64,
    pub w2: *const f64,
    pub c1: *const u8,
    pub c2: *const u8,
    pub v1: *const f64,
    pub v2: *const f64,
    pub wo: *mut f64,
    pub co: *mut u8,
    pub vo: *mut f64,
    pub ratecat: *const u32,
    pub psame1: *const f64,
    pub pdiff1: *const f64,
    pub psame2: *const f64,
    pub pdiff2: *const f64,
}

extern "C" {
    pub fn ft_seq_mask(a: *const u8, b: *const u8, n: c_int, matrix: *const f64, top: *mut f64) -> c_int;
    pub fn ft_seq_dist_masked(a: *const u8, b: *const u8, ma: *const u64, mb: *const u64, n: c_int,
                              matrix: *const f64, top: *mut f64) -> c_int;
    pub fn ft_lk_jc_range(g: *const JcArgs, start: c_int, end: c_int, lk_out: *mut f64, site_lk: *mut f64) -> i64;
    pub fn ft_lk_jc_serial(g: *const JcArgs, start: c_int, end: c_int, site_lk: *mut f64, used_out: *mut i64) -> f64;
    pub fn ft_pd_pieces(g: *const PdArgs, start: c_int, end: c_int, wout: *mut f64, pout: *mut f64, used: *mut i64);
    pub fn ft_pd_fold(n: c_int, w: *const f64, p: *const f64, top: *mut f64, denom: *mut f64);
    pub fn ft_profile_dist(g: *const PdArgs, n: c_int, top: *mut f64, denom: *mut f64, used: *mut i64);
    pub fn ft_avg_vectors(g: *const AvgArgs, start: c_int, end: c_int, used: *mut i64);
    pub fn ft_lk_mat_range(g: *const LkArgs, start: c_int, end: c_int, lk_out: *mut f64, site_lk: *mut f64) -> i64;
    pub fn ft_lk_mat_serial(g: *const LkArgs, start: c_int, end: c_int, site_lk: *mut f64, used_out: *mut i64) -> f64;
    pub fn ft_lk_prep_build(g: *const LkArgs, n_pos: c_int, nr: c_int, out: *mut LkPrepData,
                            scratch_mix: *mut f64, scratch_ptrs: *mut *const f64,
                            scratch_meta: *mut c_int) -> i64;
    pub fn ft_lk_prep_eval(p: *const LkPrepData, expeigen: *const f64) -> f64;
    pub fn ft_post_aa_range(g: *const PostMatArgs, start: c_int, end: c_int, used: *mut i64) -> c_int;
    pub fn ft_post_nt_mat_range(g: *const PostMatArgs, start: c_int, end: c_int, used: *mut i64) -> c_int;
    pub fn ft_post_jc_range(g: *const PostJcArgs, start: c_int, end: c_int, used: *mut i64);
    pub fn ft_set_code_dist_aa(v: *const f64, eigeninv: *const f64, eigenval: *const f64,
                               code_dist: *mut f64, n: c_int);
    pub fn ft_update_out_profile_aa(g: *const OutUpdArgs, start: c_int, end: c_int, used: *mut i64);
    pub fn ft_sh_support(n_pos: c_int, n_boot: c_int, col: *const c_int, loglk: *const f64,
                         site4: *const f64, delta: f64) -> c_int;
    fn ft_simd_detect() -> c_int;
    fn ft_simd_set(level: c_int) -> c_int;
    fn ft_simd_level() -> c_int;
    fn ft_post_aa_batch(n: c_int, fm1: *const f64, fm2: *const f64, cf_t: *const f64, statinv: *const f64,
                        ei_t: *const f64, tol: f64, fout: *mut f64) -> c_int;
    fn ft_post_aa_batch_level(level: c_int, n: c_int, fm1: *const f64, fm2: *const f64, cf_t: *const f64,
                              statinv: *const f64, ei_t: *const f64, tol: f64, fout: *mut f64) -> c_int;
}

pub fn simd_detect() -> i32 {
    // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
    unsafe { ft_simd_detect() }
}
pub fn simd_set(level: i32) -> i32 {
    // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
    unsafe { ft_simd_set(level) }
}
pub fn simd_level() -> i32 {
    // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
    unsafe { ft_simd_level() }
}
pub fn simd_name(level: i32) -> &'static str {
    match level {
        2 => "avx512f",
        1 => "avx2",
        _ => "scalar",
    }
}

/// Transposed, padded copies of the protein transition-matrix pieces used by the
/// posterior kernel: cf_t[k*LD+j] = codeFreq[j][k], ei_t[k*LD+j] = eigeninv[j][k].
#[derive(Clone)]
pub struct AaMats {
    pub cf_t: Vec<f64>,
    pub ei_t: Vec<f64>,
    pub statinv: [f64; 24],
}

impl AaMats {
    pub fn new(t: &TransMat) -> AaMats {
        let mut cf_t = vec![0.0; MAXCODES * LD];
        let mut ei_t = vec![0.0; MAXCODES * LD];
        for k in 0..MAXCODES {
            for j in 0..MAXCODES {
                cf_t[k * LD + j] = t.code_freq[j][k];
                ei_t[k * LD + j] = t.eigeninv[j][k];
            }
        }
        let mut statinv = [0.0; 24];
        statinv[..MAXCODES].copy_from_slice(&t.statinv);
        AaMats { cf_t, ei_t, statinv }
    }
}

/// Posterior + rotation for `n` protein positions (see ft_post_aa_batch).
/// Returns Err(index) of the first position whose posterior total <= tol.
#[inline]
pub fn post_aa_batch(m: &AaMats, n: usize, fm1: &[f64], fm2: &[f64], tol: f64, fout: &mut [f64]) -> Result<(), usize> {
    debug_assert!(fm1.len() >= n * 20 && fm2.len() >= n * 20 && fout.len() >= n * 20);
    // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
    let r = unsafe {
        ft_post_aa_batch(n as c_int, fm1.as_ptr(), fm2.as_ptr(), m.cf_t.as_ptr(), m.statinv.as_ptr(),
                         m.ei_t.as_ptr(), tol, fout.as_mut_ptr())
    };
    if r == 0 {
        Ok(())
    } else {
        Err((r - 1) as usize)
    }
}

pub fn post_aa_batch_level(level: i32, m: &AaMats, n: usize, fm1: &[f64], fm2: &[f64], tol: f64,
                           fout: &mut [f64]) -> Result<(), usize> {
    // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
    let r = unsafe {
        ft_post_aa_batch_level(level, n as c_int, fm1.as_ptr(), fm2.as_ptr(), m.cf_t.as_ptr(),
                               m.statinv.as_ptr(), m.ei_t.as_ptr(), tol, fout.as_mut_ptr())
    };
    if r == 0 {
        Ok(())
    } else {
        Err((r - 1) as usize)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(s: &mut u64) -> f64 {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*s >> 11) as f64) / ((1u64 << 53) as f64)
    }

    #[test]
    fn simd_levels_bit_identical() {
        let mut s = 7u64;
        let mut t = TransMat::default();
        for j in 0..20 {
            t.statinv[j] = 1.0 / (0.01 + lcg(&mut s));
            for k in 0..20 {
                t.code_freq[j][k] = lcg(&mut s) - 0.3;
                t.eigeninv[j][k] = lcg(&mut s) - 0.5;
            }
        }
        let m = AaMats::new(&t);
        let n = 37;
        let fm1: Vec<f64> = (0..n * 20).map(|_| lcg(&mut s)).collect();
        let fm2: Vec<f64> = (0..n * 20).map(|_| lcg(&mut s)).collect();
        let mut o0 = vec![0.0; n * 20];
        post_aa_batch_level(0, &m, n, &fm1, &fm2, 1e-20, &mut o0).unwrap();
        // scalar kernel must equal the plain upstream formula
        for p in 0..n {
            let a = &fm1[p * 20..p * 20 + 20];
            let b = &fm2[p * 20..p * 20 + 20];
            let mut f_post = [0.0f64; 20];
            for j in 0..20 {
                let v = crate::vecops::vector_dot_product_rot(a, b, &t.code_freq[j], 20) * t.statinv[j];
                f_post[j] = if v >= 0.0 { v } else { 0.0 };
            }
            let tot = crate::vecops::vector_sum(&f_post, 20);
            crate::vecops::vector_multiply_by(&mut f_post, 1.0 / tot, 20);
            for j in 0..20 {
                let e = crate::vecops::vector_multiply_sum(&f_post, &t.eigeninv[j], 20);
                assert_eq!(e.to_bits(), o0[p * 20 + j].to_bits());
            }
        }
        for lvl in 1..=simd_detect() {
            let mut o = vec![0.0; n * 20];
            post_aa_batch_level(lvl, &m, n, &fm1, &fm2, 1e-20, &mut o).unwrap();
            for i in 0..n * 20 {
                assert_eq!(o[i].to_bits(), o0[i].to_bits(), "level {} idx {}", lvl, i);
            }
        }
    }
}
