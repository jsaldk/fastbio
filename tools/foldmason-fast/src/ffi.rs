//! FFI wrappers for C SIMD pairwise Smith-Waterman Gotoh and profile-profile scoring kernels.

use crate::util::{detect_isa, Isa};
use std::ffi::c_void;

#[repr(C)]
struct FmSwScratch {
    h_buf: *mut c_void,
    e_buf: *mut c_void,
    ta_t: *mut u8,
    t3_t: *mut u8,
    buf_bytes: usize,
    seq_bytes: usize,
}

pub struct SwScratch(FmSwScratch);

impl SwScratch {
    pub fn new() -> Self {
        let mut raw = FmSwScratch {
            h_buf: std::ptr::null_mut(),
            e_buf: std::ptr::null_mut(),
            ta_t: std::ptr::null_mut(),
            t3_t: std::ptr::null_mut(),
            buf_bytes: 0,
            seq_bytes: 0,
        };
        unsafe { fm_sw_scratch_init(&mut raw) };
        Self(raw)
    }
}

impl Default for SwScratch {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for SwScratch {
    fn drop(&mut self) {
        unsafe { fm_sw_scratch_free(&mut self.0) };
    }
}

extern "C" {
    fn fm_sw_scratch_init(s: *mut FmSwScratch);
    fn fm_sw_scratch_free(s: *mut FmSwScratch);

    fn fm_sw_scalar(
        q_aa: *const u8,
        q_3di: *const u8,
        q_bias: *const i16,
        q_len: i32,
        t_aa: *const u8,
        t_3di: *const u8,
        t_len: i32,
        sub_aa: *const i16,
        sub_3di: *const i16,
        gap_open: i32,
        gap_extend: i32,
        h_buf: *mut i32,
        e_buf: *mut i32,
    ) -> i32;

    fn fm_sw_batch_scalar_scratch(
        q_aa: *const u8,
        q_3di: *const u8,
        q_bias: *const i16,
        q_len: i32,
        t_aa: *const *const u8,
        t_3di: *const *const u8,
        t_lens: *const i32,
        n_targets: i32,
        sub_aa: *const i16,
        sub_3di: *const i16,
        gap_open: i32,
        gap_extend: i32,
        out_scores: *mut i32,
        scratch: *mut FmSwScratch,
    );

    fn fm_sw_batch_avx2_scratch(
        q_aa: *const u8,
        q_3di: *const u8,
        q_bias: *const i16,
        q_len: i32,
        t_aa: *const *const u8,
        t_3di: *const *const u8,
        t_lens: *const i32,
        n_targets: i32,
        sub_aa: *const i16,
        sub_3di: *const i16,
        gap_open: i32,
        gap_extend: i32,
        out_scores: *mut i32,
        scratch: *mut FmSwScratch,
    );

    fn fm_sw_batch_avx512_scratch(
        q_aa: *const u8,
        q_3di: *const u8,
        q_bias: *const i16,
        q_len: i32,
        t_aa: *const *const u8,
        t_3di: *const *const u8,
        t_lens: *const i32,
        n_targets: i32,
        sub_aa: *const i16,
        sub_3di: *const i16,
        gap_open: i32,
        gap_extend: i32,
        out_scores: *mut i32,
        scratch: *mut FmSwScratch,
    );

    fn fm_sw_batch_scalar(
        q_aa: *const u8,
        q_3di: *const u8,
        q_bias: *const i16,
        q_len: i32,
        t_aa: *const *const u8,
        t_3di: *const *const u8,
        t_lens: *const i32,
        n_targets: i32,
        sub_aa: *const i16,
        sub_3di: *const i16,
        gap_open: i32,
        gap_extend: i32,
        out_scores: *mut i32,
    );

    fn fm_sw_batch_avx2(
        q_aa: *const u8,
        q_3di: *const u8,
        q_bias: *const i16,
        q_len: i32,
        t_aa: *const *const u8,
        t_3di: *const *const u8,
        t_lens: *const i32,
        n_targets: i32,
        sub_aa: *const i16,
        sub_3di: *const i16,
        gap_open: i32,
        gap_extend: i32,
        out_scores: *mut i32,
    );

    fn fm_sw_batch_avx512(
        q_aa: *const u8,
        q_3di: *const u8,
        q_bias: *const i16,
        q_len: i32,
        t_aa: *const *const u8,
        t_3di: *const *const u8,
        t_lens: *const i32,
        n_targets: i32,
        sub_aa: *const i16,
        sub_3di: *const i16,
        gap_open: i32,
        gap_extend: i32,
        out_scores: *mut i32,
    );

    fn fm_prof_row_scalar(
        a_3di: *const f32,
        a_aa: *const f32,
        b_3di_pssm: *const f32,
        b_aa_pssm: *const f32,
        n_b: i32,
        bias: f32,
        out_row: *mut f32,
    );

    fn fm_prof_row_avx2(
        a_3di: *const f32,
        a_aa: *const f32,
        b_3di_pssm: *const f32,
        b_aa_pssm: *const f32,
        n_b: i32,
        bias: f32,
        out_row: *mut f32,
    );

    fn fm_prof_row_avx512(
        a_3di: *const f32,
        a_aa: *const f32,
        b_3di_pssm: *const f32,
        b_aa_pssm: *const f32,
        n_b: i32,
        bias: f32,
        out_row: *mut f32,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn sw_single_score(
    q_aa: &[u8],
    q_3di: &[u8],
    q_bias: Option<&[i16]>,
    t_aa: &[u8],
    t_3di: &[u8],
    sub_aa: &[i16; 21 * 21],
    sub_3di: &[i16; 21 * 21],
    gap_open: i32,
    gap_extend: i32,
    h_buf: &mut Vec<i32>,
    e_buf: &mut Vec<i32>,
) -> i32 {
    debug_assert_eq!(q_aa.len(), q_3di.len());
    debug_assert_eq!(t_aa.len(), t_3di.len());
    if q_aa.is_empty() || t_aa.is_empty() {
        return 0;
    }
    let need = t_aa.len() + 1;
    if h_buf.len() < need {
        h_buf.resize(need, 0);
    }
    if e_buf.len() < need {
        e_buf.resize(need, 0);
    }
    let bias_ptr = q_bias.map_or(std::ptr::null(), |b| {
        debug_assert_eq!(b.len(), q_aa.len());
        b.as_ptr()
    });
    unsafe {
        fm_sw_scalar(
            q_aa.as_ptr(),
            q_3di.as_ptr(),
            bias_ptr,
            q_aa.len() as i32,
            t_aa.as_ptr(),
            t_3di.as_ptr(),
            t_aa.len() as i32,
            sub_aa.as_ptr(),
            sub_3di.as_ptr(),
            gap_open,
            gap_extend,
            h_buf.as_mut_ptr(),
            e_buf.as_mut_ptr(),
        )
    }
}

#[allow(clippy::too_many_arguments)]
pub fn sw_batch_scores_scratch(
    q_aa: &[u8],
    q_3di: &[u8],
    q_bias: Option<&[i16]>,
    t_aa: &[*const u8],
    t_3di: &[*const u8],
    t_lens: &[i32],
    sub_aa: &[i16; 21 * 21],
    sub_3di: &[i16; 21 * 21],
    gap_open: i32,
    gap_extend: i32,
    out_scores: &mut [i32],
    scratch: &mut SwScratch,
) {
    let n = t_lens.len();
    debug_assert_eq!(q_aa.len(), q_3di.len());
    debug_assert_eq!(t_aa.len(), n);
    debug_assert_eq!(t_3di.len(), n);
    debug_assert_eq!(out_scores.len(), n);
    if n == 0 {
        return;
    }
    let bias_ptr = q_bias.map_or(std::ptr::null(), |b| {
        debug_assert_eq!(b.len(), q_aa.len());
        b.as_ptr()
    });
    let isa = detect_isa();
    unsafe {
        match isa {
            Isa::Avx512 => fm_sw_batch_avx512_scratch(
                q_aa.as_ptr(),
                q_3di.as_ptr(),
                bias_ptr,
                q_aa.len() as i32,
                t_aa.as_ptr(),
                t_3di.as_ptr(),
                t_lens.as_ptr(),
                n as i32,
                sub_aa.as_ptr(),
                sub_3di.as_ptr(),
                gap_open,
                gap_extend,
                out_scores.as_mut_ptr(),
                &mut scratch.0,
            ),
            Isa::Avx2 => fm_sw_batch_avx2_scratch(
                q_aa.as_ptr(),
                q_3di.as_ptr(),
                bias_ptr,
                q_aa.len() as i32,
                t_aa.as_ptr(),
                t_3di.as_ptr(),
                t_lens.as_ptr(),
                n as i32,
                sub_aa.as_ptr(),
                sub_3di.as_ptr(),
                gap_open,
                gap_extend,
                out_scores.as_mut_ptr(),
                &mut scratch.0,
            ),
            Isa::Scalar => fm_sw_batch_scalar_scratch(
                q_aa.as_ptr(),
                q_3di.as_ptr(),
                bias_ptr,
                q_aa.len() as i32,
                t_aa.as_ptr(),
                t_3di.as_ptr(),
                t_lens.as_ptr(),
                n as i32,
                sub_aa.as_ptr(),
                sub_3di.as_ptr(),
                gap_open,
                gap_extend,
                out_scores.as_mut_ptr(),
                &mut scratch.0,
            ),
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn sw_batch_scores(
    q_aa: &[u8],
    q_3di: &[u8],
    q_bias: Option<&[i16]>,
    t_aa: &[*const u8],
    t_3di: &[*const u8],
    t_lens: &[i32],
    sub_aa: &[i16; 21 * 21],
    sub_3di: &[i16; 21 * 21],
    gap_open: i32,
    gap_extend: i32,
    out_scores: &mut [i32],
) {
    let n = t_lens.len();
    debug_assert_eq!(q_aa.len(), q_3di.len());
    debug_assert_eq!(t_aa.len(), n);
    debug_assert_eq!(t_3di.len(), n);
    debug_assert_eq!(out_scores.len(), n);
    if n == 0 {
        return;
    }
    let bias_ptr = q_bias.map_or(std::ptr::null(), |b| {
        debug_assert_eq!(b.len(), q_aa.len());
        b.as_ptr()
    });
    let isa = detect_isa();
    unsafe {
        match isa {
            Isa::Avx512 => fm_sw_batch_avx512(
                q_aa.as_ptr(),
                q_3di.as_ptr(),
                bias_ptr,
                q_aa.len() as i32,
                t_aa.as_ptr(),
                t_3di.as_ptr(),
                t_lens.as_ptr(),
                n as i32,
                sub_aa.as_ptr(),
                sub_3di.as_ptr(),
                gap_open,
                gap_extend,
                out_scores.as_mut_ptr(),
            ),
            Isa::Avx2 => fm_sw_batch_avx2(
                q_aa.as_ptr(),
                q_3di.as_ptr(),
                bias_ptr,
                q_aa.len() as i32,
                t_aa.as_ptr(),
                t_3di.as_ptr(),
                t_lens.as_ptr(),
                n as i32,
                sub_aa.as_ptr(),
                sub_3di.as_ptr(),
                gap_open,
                gap_extend,
                out_scores.as_mut_ptr(),
            ),
            Isa::Scalar => fm_sw_batch_scalar(
                q_aa.as_ptr(),
                q_3di.as_ptr(),
                bias_ptr,
                q_aa.len() as i32,
                t_aa.as_ptr(),
                t_3di.as_ptr(),
                t_lens.as_ptr(),
                n as i32,
                sub_aa.as_ptr(),
                sub_3di.as_ptr(),
                gap_open,
                gap_extend,
                out_scores.as_mut_ptr(),
            ),
        }
    }
}

pub fn profile_score_row(
    a_3di: &[f32; 24],
    a_aa: &[f32; 24],
    b_3di_pssm: &[[f32; 24]],
    b_aa_pssm: &[[f32; 24]],
    bias: f32,
    out_row: &mut [f32],
) {
    let n_b = b_3di_pssm.len();
    debug_assert_eq!(b_aa_pssm.len(), n_b);
    debug_assert_eq!(out_row.len(), n_b);
    if n_b == 0 {
        return;
    }
    let isa = detect_isa();
    unsafe {
        match isa {
            Isa::Avx512 => fm_prof_row_avx512(
                a_3di.as_ptr(),
                a_aa.as_ptr(),
                b_3di_pssm.as_ptr() as *const f32,
                b_aa_pssm.as_ptr() as *const f32,
                n_b as i32,
                bias,
                out_row.as_mut_ptr(),
            ),
            Isa::Avx2 => fm_prof_row_avx2(
                a_3di.as_ptr(),
                a_aa.as_ptr(),
                b_3di_pssm.as_ptr() as *const f32,
                b_aa_pssm.as_ptr() as *const f32,
                n_b as i32,
                bias,
                out_row.as_mut_ptr(),
            ),
            Isa::Scalar => fm_prof_row_scalar(
                a_3di.as_ptr(),
                a_aa.as_ptr(),
                b_3di_pssm.as_ptr() as *const f32,
                b_aa_pssm.as_ptr() as *const f32,
                n_b as i32,
                bias,
                out_row.as_mut_ptr(),
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sw_simd_matches_scalar() {
        let q_aa = [0u8, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 4, 7, 10];
        let q_3di = [3u8, 3, 10, 7, 5, 6, 1, 2, 4, 8, 9, 11, 12, 13, 14, 15, 3, 5, 7, 10];
        let q_bias = [0i16; 20];
        let mut t_vecs: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
        for k in 0..19 {
            let mut ta = q_aa.to_vec();
            let mut t3 = q_3di.to_vec();
            if k % 3 == 0 {
                ta.truncate(12 + (k % 7));
                t3.truncate(12 + (k % 7));
            } else {
                ta.push((k % 20) as u8);
                t3.push(((k * 3) % 20) as u8);
                ta[k % 10] = ((k + 5) % 20) as u8;
            }
            t_vecs.push((ta, t3));
        }
        let mut sub_aa = [0i16; 21 * 21];
        let mut sub_3di = [0i16; 21 * 21];
        for i in 0..20 {
            for j in 0..20 {
                sub_aa[i * 21 + j] = if i == j { 6 } else { -2 };
                sub_3di[i * 21 + j] = if i == j { 12 } else { -3 };
            }
        }
        let t_aa: Vec<*const u8> = t_vecs.iter().map(|v| v.0.as_ptr()).collect();
        let t_3di: Vec<*const u8> = t_vecs.iter().map(|v| v.1.as_ptr()).collect();
        let t_lens: Vec<i32> = t_vecs.iter().map(|v| v.0.len() as i32).collect();
        let mut out_scalar = vec![0i32; t_lens.len()];
        let mut out_simd = vec![0i32; t_lens.len()];
        unsafe {
            fm_sw_batch_scalar(
                q_aa.as_ptr(),
                q_3di.as_ptr(),
                q_bias.as_ptr(),
                q_aa.len() as i32,
                t_aa.as_ptr(),
                t_3di.as_ptr(),
                t_lens.as_ptr(),
                t_lens.len() as i32,
                sub_aa.as_ptr(),
                sub_3di.as_ptr(),
                9,
                8,
                out_scalar.as_mut_ptr(),
            );
        }
        sw_batch_scores(
            &q_aa,
            &q_3di,
            Some(&q_bias),
            &t_aa,
            &t_3di,
            &t_lens,
            &sub_aa,
            &sub_3di,
            9,
            8,
            &mut out_simd,
        );
        assert_eq!(out_scalar, out_simd);
    }

    #[test]
    fn sw_i16_and_i32_fallback_match_scalar_exact() {
        let mut rng = 0x517c_c1b7_2722_0a95u64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        let mut sub_aa = [0i16; 21 * 21];
        let mut sub_3di = [0i16; 21 * 21];
        for i in 0..21 {
            for j in 0..21 {
                sub_aa[i * 21 + j] = if i == j { 12 } else { -4 };
                sub_3di[i * 21 + j] = if i == j { 32 } else { -29 };
            }
        }

        // Cover all 21 symbols (0..=20 including 16..=20 hi-LUT), varied lengths across W=16/32 boundaries,
        // zero-length targets, sorted & unsorted lengths, and i16 vs i32 overflow/bias fallback cases.
        let t_lens_spec = [
            0usize, 1, 2, 7, 15, 16, 17, 19, 31, 32, 33, 47, 48, 49, 64, 16, 16, 16, 16, 16, 16,
            16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 80, 127, 128, 129, 200,
        ];
        let t_vecs: Vec<(Vec<u8>, Vec<u8>)> = t_lens_spec
            .iter()
            .map(|&l| {
                let ta: Vec<u8> = (0..l).map(|p| ((next() as usize + p) % 21) as u8).collect();
                let t3: Vec<u8> = (0..l).map(|p| ((next() as usize + p * 3) % 21) as u8).collect();
                (ta, t3)
            })
            .collect();
        let t_aa: Vec<*const u8> = t_vecs.iter().map(|v| v.0.as_ptr()).collect();
        let t_3di: Vec<*const u8> = t_vecs.iter().map(|v| v.1.as_ptr()).collect();
        let t_lens: Vec<i32> = t_vecs.iter().map(|v| v.0.len() as i32).collect();

        let mut scratch = SwScratch::new();
        // Case 1: i16 fast path with moderate positive/negative biases & all 21 symbols.
        // Case 2: i16 fast path with None bias and zero gap penalties.
        // Case 3: i32 fallback triggered by bias pushing raa_b outside [-128, 127].
        // Case 4: i32 fallback triggered by long query (U > 32767).
        // Case 5: i32 fallback triggered by large gap penalties (go + ge > 32767).
        let cases: &[(usize, Option<i16>, i32, i32)] = &[
            (120, Some(7), 9, 8),
            (120, Some(-15), 11, 1),
            (64, None, 0, 0),
            (64, Some(120), 9, 8),
            (900, Some(0), 9, 8),
            (64, Some(0), 32000, 1000),
            (64, Some(0), 30000, 2000),
        ];

        for &(q_len, bias_val, go, ge) in cases {
            let q_aa: Vec<u8> = (0..q_len).map(|p| (p % 21) as u8).collect();
            let q_3di: Vec<u8> = (0..q_len).map(|p| ((p * 5 + 3) % 21) as u8).collect();
            let q_bias_vec: Option<Vec<i16>> = bias_val.map(|bv| {
                (0..q_len)
                    .map(|p| if p % 2 == 0 { bv } else { -bv / 2 })
                    .collect()
            });
            let mut out_scalar = vec![0i32; t_lens.len()];
            let mut out_simd = vec![0i32; t_lens.len()];
            unsafe {
                fm_sw_batch_scalar(
                    q_aa.as_ptr(),
                    q_3di.as_ptr(),
                    q_bias_vec.as_ref().map_or(std::ptr::null(), |b| b.as_ptr()),
                    q_len as i32,
                    t_aa.as_ptr(),
                    t_3di.as_ptr(),
                    t_lens.as_ptr(),
                    t_lens.len() as i32,
                    sub_aa.as_ptr(),
                    sub_3di.as_ptr(),
                    go,
                    ge,
                    out_scalar.as_mut_ptr(),
                );
            }
            sw_batch_scores_scratch(
                &q_aa,
                &q_3di,
                q_bias_vec.as_deref(),
                &t_aa,
                &t_3di,
                &t_lens,
                &sub_aa,
                &sub_3di,
                go,
                ge,
                &mut out_simd,
                &mut scratch,
            );
            assert_eq!(
                out_scalar, out_simd,
                "mismatch q_len={q_len} bias={bias_val:?} go={go} ge={ge}"
            );
        }
    }

    #[test]
    fn prof_row_simd_matches_scalar() {
        let mut a3 = [0f32; 24];
        let mut aa = [0f32; 24];
        for i in 0..21 {
            a3[i] = (i as f32 + 1.0) * 0.01;
            aa[i] = (21 - i) as f32 * 0.01;
        }
        let mut b3 = vec![[0f32; 24]; 17];
        let mut ba = vec![[0f32; 24]; 17];
        for j in 0..17 {
            for i in 0..21 {
                b3[j][i] = ((j * 7 + i * 3) as f32 % 11.0) - 5.0;
                ba[j][i] = ((j * 5 + i * 2) as f32 % 9.0) - 4.0;
            }
        }
        let mut out_scalar = vec![0f32; 17];
        let mut out_simd = vec![0f32; 17];
        unsafe {
            fm_prof_row_scalar(
                a3.as_ptr(),
                aa.as_ptr(),
                b3.as_ptr() as *const f32,
                ba.as_ptr() as *const f32,
                17,
                -0.6,
                out_scalar.as_mut_ptr(),
            );
        }
        profile_score_row(&a3, &aa, &b3, &ba, -0.6, &mut out_simd);
        for j in 0..17 {
            assert!((out_scalar[j] - out_simd[j]).abs() < 1e-4);
        }
    }
}
