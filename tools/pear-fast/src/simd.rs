//! Safe Rust FFI wrapper over C11 AVX-512 / AVX2 / scalar SIMD kernels.

use crate::cli::SimdMode;
use crate::stats::PearTables;

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct PearAlignResult {
    pub best_pos1: i32,
    pub best_pos2: i32,
    pub best_ovl: i32,
    pub assembled: i32,
}

#[repr(C)]
pub struct PearAlignConfigC {
    pub score_match_lut: *const i32,
    pub score_mismatch_lut: *const i32,
    pub oes_match_lut: *const i32,
    pub oes_mismatch_lut: *const i32,
    pub score_n_val: i32,
    pub oes_n_val: i32,
    pub oes_crit_scaled: *const i64,
    pub crit_len: i32,
    pub min_overlap: i32,
    pub min_asm_len: i32,
    pub max_asm_len: i32,
    pub score_method: i32,
    pub test_method: i32,
    pub p_test_enabled: i32,
}

unsafe impl Sync for PearAlignConfigC {}

extern "C" {
    fn pear_simd_init(requested_mode: i32) -> i32;
    fn pear_simd_active_mode() -> i32;
    fn pear_simd_count_bases(seq: *const u8, len: usize, counts: *mut u64);
    fn pear_simd_align_pair(
        r1_seq: *const u8,
        r1_qual: *const u8,
        n: u32,
        r2_seq: *const u8,
        r2_qual: *const u8,
        m: u32,
        cfg: *const PearAlignConfigC,
        out: *mut PearAlignResult,
    );
}

pub fn init_simd(mode: SimdMode) -> &'static str {
    let active = unsafe { pear_simd_init(mode.as_c_int()) };
    mode_name(active)
}

pub fn active_simd_name() -> &'static str {
    mode_name(unsafe { pear_simd_active_mode() })
}

fn mode_name(code: i32) -> &'static str {
    match code {
        3 => "AVX-512",
        2 => "AVX2",
        _ => "scalar",
    }
}

#[inline(always)]
pub fn count_bases_simd(seq: &[u8], counts: &mut [u64; 5]) {
    unsafe {
        pear_simd_count_bases(seq.as_ptr(), seq.len(), counts.as_mut_ptr());
    }
}

#[inline(always)]
pub fn build_align_config_c(
    tables: &PearTables,
    min_overlap: usize,
    min_asm_len: usize,
    max_asm_len: usize,
    score_method: i32,
    test_method: i32,
    p_value: f64,
) -> PearAlignConfigC {
    PearAlignConfigC {
        score_match_lut: tables.score_match_lut.as_ptr(),
        score_mismatch_lut: tables.score_mismatch_lut.as_ptr(),
        oes_match_lut: tables.oes_match_lut.as_ptr(),
        oes_mismatch_lut: tables.oes_mismatch_lut.as_ptr(),
        score_n_val: tables.score_n_val,
        oes_n_val: tables.oes_n_val,
        oes_crit_scaled: tables.oes_crit_scaled.as_ptr(),
        crit_len: tables.oes_crit_scaled.len() as i32,
        min_overlap: min_overlap as i32,
        min_asm_len: min_asm_len as i32,
        max_asm_len: max_asm_len as i32,
        score_method,
        test_method,
        p_test_enabled: if p_value < 0.999999 { 1 } else { 0 },
    }
}

#[inline(always)]
pub fn align_pair_simd(
    r1_seq: &[u8],
    r1_qual: &[u8],
    r2_seq: &[u8],
    r2_qual: &[u8],
    cfg: &PearAlignConfigC,
) -> PearAlignResult {
    let mut out = PearAlignResult::default();
    unsafe {
        pear_simd_align_pair(
            r1_seq.as_ptr(),
            r1_qual.as_ptr(),
            r1_seq.len() as u32,
            r2_seq.as_ptr(),
            r2_qual.as_ptr(),
            r2_seq.len() as u32,
            cfg as *const PearAlignConfigC,
            &mut out as *mut PearAlignResult,
        );
    }
    out
}
