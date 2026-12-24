use crate::cli::SimdMode;
use crate::conf::{ProbTables, ScoreMatrix};

pub const SIMD_AUTO: i32 = 0;
pub const SIMD_SCALAR: i32 = 1;
pub const SIMD_AVX2: i32 = 2;
pub const SIMD_AVX512: i32 = 3;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RawFrag {
    pub pos_a: u16,
    pub pos_b: u16,
    pub len: u16,
    pub raw_score: u16,
    pub weight_q16: i32,
}

#[repr(C)]
struct DiagPairConfig {
    score_mat: *const u8,
    neg_ln_p: *const i32,
    corr_lut: *const i32,
    min_score_len: *const i32,
    min_len: i32,
    max_frag_len: i32,
    score_stride: i32,
    max_single_score: i32,
    log_f_q16: i32,
    r_thresh_q16: i32,
    low_win_max: i32,
    min_win_sum: i32,
    is_dna_id: i32,
}

extern "C" {
    fn dialignt_simd_detect() -> i32;
    fn dialignt_simd_resolve(requested: i32) -> i32;
    fn dialignt_scan_pair_dispatch(
        simd_mode: i32,
        seq_a: *const u8,
        la: usize,
        seq_b: *const u8,
        lb: usize,
        cfg: *const DiagPairConfig,
        scratch_u8: *mut u8,
        scratch_i32: *mut i32,
        out_buf: *mut RawFrag,
        out_cap: usize,
    ) -> usize;
}

pub fn simd_mode_code(mode: SimdMode) -> i32 {
    match mode {
        SimdMode::Auto => SIMD_AUTO,
        SimdMode::Scalar => SIMD_SCALAR,
        SimdMode::Avx2 => SIMD_AVX2,
        SimdMode::Avx512 => SIMD_AVX512,
    }
}

pub fn simd_name(code: i32) -> &'static str {
    match code {
        SIMD_AVX512 => "avx512",
        SIMD_AVX2 => "avx2",
        _ => "scalar",
    }
}

pub fn detect_simd_code() -> i32 {
    unsafe { dialignt_simd_detect() }
}

pub fn resolve_simd_code(mode: SimdMode) -> i32 {
    unsafe { dialignt_simd_resolve(simd_mode_code(mode)) }
}

pub struct PairScanScratch {
    pub scratch_u8: Vec<u8>,
    pub scratch_i32: Vec<i32>,
    pub out_buf: Vec<RawFrag>,
}

impl PairScanScratch {
    pub fn new(max_seq_len: usize) -> Self {
        let stride = max_seq_len + 64;
        Self {
            scratch_u8: vec![0u8; stride],
            scratch_i32: vec![0i32; 5 * stride],
            out_buf: vec![
                RawFrag {
                    pos_a: 0,
                    pos_b: 0,
                    len: 0,
                    raw_score: 0,
                    weight_q16: 0,
                };
                2048
            ],
        }
    }

    pub fn ensure_len(&mut self, max_len: usize) {
        let stride = max_len + 64;
        if self.scratch_u8.len() < stride {
            self.scratch_u8.resize(stride, 0);
        }
        if self.scratch_i32.len() < 5 * stride {
            self.scratch_i32.resize(5 * stride, 0);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn scan_pair_cpu<'a>(
    simd_code: i32,
    seq_a: &[u8],
    seq_b: &[u8],
    smat: &ScoreMatrix,
    probs: &ProbTables,
    min_score_len: &[i32],
    min_len: usize,
    log_f_q16: i32,
    r_thresh_q16: i32,
    low_win_max: i32,
    min_win_sum: i32,
    scratch: &'a mut PairScanScratch,
) -> &'a [RawFrag] {
    if seq_a.is_empty() || seq_b.is_empty() {
        return &[];
    }
    scratch.ensure_len(seq_a.len().max(seq_b.len()));

    let cfg = DiagPairConfig {
        score_mat: smat.mat_32x32.as_ptr(),
        neg_ln_p: probs.neg_ln_p_q16.as_ptr(),
        corr_lut: probs.corr_lut_q16.as_ptr(),
        min_score_len: min_score_len.as_ptr(),
        min_len: min_len as i32,
        max_frag_len: probs.max_frag_len as i32,
        score_stride: probs.score_stride as i32,
        max_single_score: smat.max_single_score,
        log_f_q16,
        r_thresh_q16,
        low_win_max,
        min_win_sum,
        is_dna_id: if smat.is_dna_identity { 1 } else { 0 },
    };

    let mut count = unsafe {
        dialignt_scan_pair_dispatch(
            simd_code,
            seq_a.as_ptr(),
            seq_a.len(),
            seq_b.as_ptr(),
            seq_b.len(),
            &cfg,
            scratch.scratch_u8.as_mut_ptr(),
            scratch.scratch_i32.as_mut_ptr(),
            scratch.out_buf.as_mut_ptr(),
            scratch.out_buf.len(),
        )
    };

    if count > scratch.out_buf.len() {
        scratch.out_buf.resize(
            count,
            RawFrag {
                pos_a: 0,
                pos_b: 0,
                len: 0,
                raw_score: 0,
                weight_q16: 0,
            },
        );
        count = unsafe {
            dialignt_scan_pair_dispatch(
                simd_code,
                seq_a.as_ptr(),
                seq_a.len(),
                seq_b.as_ptr(),
                seq_b.len(),
                &cfg,
                scratch.scratch_u8.as_mut_ptr(),
                scratch.scratch_i32.as_mut_ptr(),
                scratch.out_buf.as_mut_ptr(),
                scratch.out_buf.len(),
            )
        };
    }

    &scratch.out_buf[..count]
}
