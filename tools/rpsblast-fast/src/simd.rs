//! Safe Rust FFI wrappers for C11 AVX-512 / AVX2 / scalar SIMD kernels.

use std::ffi::CStr;
use std::os::raw::c_char;

pub const RPS_SIMD_AUTO: i32 = 0;
pub const RPS_SIMD_SCALAR: i32 = 1;
pub const RPS_SIMD_AVX2: i32 = 2;
pub const RPS_SIMD_AVX512: i32 = 3;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct RpsUngapResult {
    pub score: i32,
    pub q_start: i32,
    pub q_end: i32,
    pub s_start: i32,
    pub s_end: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct RpsGapResult {
    pub score: i32,
    pub best_q: i32,
    pub best_s: i32,
}

extern "C" {
    fn rps_simd_detect() -> i32;
    fn rps_simd_set_mode(mode: i32);
    fn rps_simd_get_mode() -> i32;
    fn rps_simd_mode_name(mode: i32) -> *const c_char;

    fn rps_ungapped_xdrop_batch(
        qseq: *const u8,
        qlen: i32,
        pssm: *const i32,
        q_pos: *const i32,
        db_pos: *const i32,
        prof_start: *const i32,
        prof_end: *const i32,
        n: i32,
        xdrop: i32,
        out: *mut RpsUngapResult,
    );

    fn rps_gapped_pssm_xdrop(
        qseq: *const u8,
        qlen: i32,
        prof_pssm: *const i32,
        slen: i32,
        q_start: i32,
        s_start: i32,
        dir: i32,
        gap_open: i32,
        gap_extend: i32,
        xdrop: i32,
        prev_h: *mut i32,
        curr_h: *mut i32,
        prev_e: *mut i32,
        curr_e: *mut i32,
    ) -> RpsGapResult;
}

pub fn set_simd_mode(mode: i32) {
    unsafe { rps_simd_set_mode(mode) };
}

pub fn active_simd_name() -> &'static str {
    unsafe {
        let m = rps_simd_get_mode();
        let p = rps_simd_mode_name(m);
        if p.is_null() {
            "scalar"
        } else {
            CStr::from_ptr(p).to_str().unwrap_or("scalar")
        }
    }
}

pub fn detect_simd_mode() -> i32 {
    unsafe { rps_simd_detect() }
}

#[allow(clippy::too_many_arguments)]
pub fn ungapped_xdrop_batch(
    qseq: &[u8],
    pssm: &[i32],
    q_pos: &[i32],
    db_pos: &[i32],
    prof_start: &[i32],
    prof_end: &[i32],
    xdrop: i32,
    out: &mut [RpsUngapResult],
) {
    let n = q_pos.len();
    debug_assert_eq!(n, db_pos.len());
    debug_assert_eq!(n, prof_start.len());
    debug_assert_eq!(n, prof_end.len());
    debug_assert!(out.len() >= n);
    if n == 0 {
        return;
    }
    unsafe {
        rps_ungapped_xdrop_batch(
            qseq.as_ptr(),
            qseq.len() as i32,
            pssm.as_ptr(),
            q_pos.as_ptr(),
            db_pos.as_ptr(),
            prof_start.as_ptr(),
            prof_end.as_ptr(),
            n as i32,
            xdrop,
            out.as_mut_ptr(),
        );
    }
}

pub struct GappedScratch {
    pub prev_h: Vec<i32>,
    pub curr_h: Vec<i32>,
    pub prev_e: Vec<i32>,
    pub curr_e: Vec<i32>,
}

impl GappedScratch {
    pub fn new(cap: usize) -> Self {
        let n = cap.max(64);
        Self {
            prev_h: vec![0; n],
            curr_h: vec![0; n],
            prev_e: vec![0; n],
            curr_e: vec![0; n],
        }
    }

    pub fn ensure(&mut self, slen: usize) {
        let need = slen + 4;
        if self.prev_h.len() < need {
            self.prev_h.resize(need, 0);
            self.curr_h.resize(need, 0);
            self.prev_e.resize(need, 0);
            self.curr_e.resize(need, 0);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn gapped_pssm_xdrop(
    qseq: &[u8],
    prof_pssm: &[i32],
    slen: usize,
    q_start: i32,
    s_start: i32,
    dir: i32,
    gap_open: i32,
    gap_extend: i32,
    xdrop: i32,
    scratch: &mut GappedScratch,
) -> RpsGapResult {
    scratch.ensure(slen);
    unsafe {
        rps_gapped_pssm_xdrop(
            qseq.as_ptr(),
            qseq.len() as i32,
            prof_pssm.as_ptr(),
            slen as i32,
            q_start,
            s_start,
            dir,
            gap_open,
            gap_extend,
            xdrop,
            scratch.prev_h.as_mut_ptr(),
            scratch.curr_h.as_mut_ptr(),
            scratch.prev_e.as_mut_ptr(),
            scratch.curr_e.as_mut_ptr(),
        )
    }
}
