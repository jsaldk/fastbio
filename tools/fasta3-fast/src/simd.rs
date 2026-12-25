//! Safe Rust FFI bindings to the C11 AVX-512 / AVX2 / scalar Smith-Waterman kernels.

use std::ffi::c_void;
use std::sync::atomic::{AtomicI32, Ordering};

pub const SIMD_SCALAR: i32 = 0;
pub const SIMD_AVX2: i32 = 1;
pub const SIMD_AVX512: i32 = 2;

static SIMD_CAPS_CACHE: AtomicI32 = AtomicI32::new(-1);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimdMode {
    Auto,
    Avx512,
    Avx2,
    Scalar,
}

impl SimdMode {
    pub fn resolve(self) -> i32 {
        let detected = detect_simd();
        match self {
            SimdMode::Auto => detected,
            SimdMode::Avx512 => {
                if detected >= SIMD_AVX512 {
                    SIMD_AVX512
                } else {
                    detected
                }
            }
            SimdMode::Avx2 => {
                if detected >= SIMD_AVX2 {
                    SIMD_AVX2
                } else {
                    SIMD_SCALAR
                }
            }
            SimdMode::Scalar => SIMD_SCALAR,
        }
    }

    pub fn name_from_id(id: i32) -> &'static str {
        match id {
            SIMD_AVX512 => "avx512",
            SIMD_AVX2 => "avx2",
            _ => "scalar",
        }
    }
}

extern "C" {
    fn fasta3_detect_simd() -> i32;

    fn fasta3_sw_scalar(
        q: *const u8,
        qlen: i32,
        t: *const u8,
        tlen: i32,
        mat: *const i8,
        alpha_size: i32,
        gap_first: i32,
        gap_ext: i32,
        scratch: *mut i32,
    ) -> i32;

    fn fasta3_sw_banded_scalar(
        q: *const u8,
        qlen: i32,
        t: *const u8,
        tlen: i32,
        mat: *const i8,
        alpha_size: i32,
        gap_first: i32,
        gap_ext: i32,
        d_center: i32,
        band_half: i32,
        scratch: *mut i32,
    ) -> i32;

    fn fasta3_sw_profile_create(
        q: *const u8,
        qlen: i32,
        mat: *const i8,
        alpha_size: i32,
        gap_first: i32,
        gap_ext: i32,
        simd_mode: i32,
    ) -> *mut c_void;

    fn fasta3_sw_profile_free(p: *mut c_void);

    fn fasta3_sw_profile_ws_bytes(p: *const c_void) -> usize;

    fn fasta3_sw_ws_alloc(bytes: usize) -> *mut c_void;

    fn fasta3_sw_ws_free(ws: *mut c_void);

    fn fasta3_sw_score_batch_ws(
        p: *const c_void,
        t_concat: *const u8,
        t_offsets: *const u64,
        t_lens: *const u32,
        n_targets: usize,
        out_scores: *mut i32,
        ws: *mut c_void,
    );

    fn fasta3_sw_score_batch(
        p: *const c_void,
        t_concat: *const u8,
        t_offsets: *const u64,
        t_lens: *const u32,
        n_targets: usize,
        out_scores: *mut i32,
    );
}

pub fn detect_simd() -> i32 {
    let cached = SIMD_CAPS_CACHE.load(Ordering::Relaxed);
    if cached >= 0 {
        return cached;
    }
    let detected = unsafe { fasta3_detect_simd() };
    SIMD_CAPS_CACHE.store(detected, Ordering::Relaxed);
    detected
}

pub fn sw_scalar(
    q: &[u8],
    t: &[u8],
    mat: &[i8],
    alpha_size: usize,
    gap_first: i32,
    gap_ext: i32,
    scratch: &mut Vec<i32>,
) -> i32 {
    if q.is_empty() || t.is_empty() {
        return 0;
    }
    let need = q.len() * 2 + 8;
    if scratch.len() < need {
        scratch.resize(need, 0);
    }
    unsafe {
        fasta3_sw_scalar(
            q.as_ptr(),
            q.len() as i32,
            t.as_ptr(),
            t.len() as i32,
            mat.as_ptr(),
            alpha_size as i32,
            gap_first,
            gap_ext,
            scratch.as_mut_ptr(),
        )
    }
}

#[allow(clippy::too_many_arguments)]
pub fn sw_banded_scalar(
    q: &[u8],
    t: &[u8],
    mat: &[i8],
    alpha_size: usize,
    gap_first: i32,
    gap_ext: i32,
    d_center: i32,
    band_half: i32,
    scratch: &mut Vec<i32>,
) -> i32 {
    if q.is_empty() || t.is_empty() {
        return 0;
    }
    let need = q.len() * 2 + 8;
    if scratch.len() < need {
        scratch.resize(need, 0);
    }
    unsafe {
        fasta3_sw_banded_scalar(
            q.as_ptr(),
            q.len() as i32,
            t.as_ptr(),
            t.len() as i32,
            mat.as_ptr(),
            alpha_size as i32,
            gap_first,
            gap_ext,
            d_center,
            band_half,
            scratch.as_mut_ptr(),
        )
    }
}

/// Striped query profile for Farrar SIMD SW (immutable & Send+Sync across worker threads).
pub struct SwProfile {
    ptr: *mut c_void,
    _q_owned: Vec<u8>,
    _mat_owned: Vec<i8>,
}

unsafe impl Send for SwProfile {}
unsafe impl Sync for SwProfile {}

/// Reusable 64-byte aligned workspace for Farrar SIMD SW scoring.
pub struct SwWorkspace {
    ptr: *mut c_void,
    cap: usize,
}

impl SwWorkspace {
    pub fn new(bytes: usize) -> Option<Self> {
        let alloc = bytes.max(64);
        let ptr = unsafe { fasta3_sw_ws_alloc(alloc) };
        if ptr.is_null() {
            return None;
        }
        Some(Self { ptr, cap: alloc })
    }

    pub fn ensure(&mut self, bytes: usize) -> bool {
        if bytes <= self.cap {
            return true;
        }
        let next = bytes.max(self.cap.saturating_mul(2)).max(64);
        let ptr = unsafe { fasta3_sw_ws_alloc(next) };
        if ptr.is_null() {
            return false;
        }
        if !self.ptr.is_null() {
            unsafe { fasta3_sw_ws_free(self.ptr) };
        }
        self.ptr = ptr;
        self.cap = next;
        true
    }
}

impl Drop for SwWorkspace {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { fasta3_sw_ws_free(self.ptr) };
            self.ptr = std::ptr::null_mut();
            self.cap = 0;
        }
    }
}

impl SwProfile {
    pub fn new(
        q: &[u8],
        mat: &[i8],
        alpha_size: usize,
        gap_first: i32,
        gap_ext: i32,
        simd_mode: i32,
    ) -> Option<Self> {
        let q_owned = q.to_vec();
        let mat_owned = mat.to_vec();
        let ptr = unsafe {
            fasta3_sw_profile_create(
                q_owned.as_ptr(),
                q_owned.len() as i32,
                mat_owned.as_ptr(),
                alpha_size as i32,
                gap_first,
                gap_ext,
                simd_mode,
            )
        };
        if ptr.is_null() {
            return None;
        }
        Some(Self {
            ptr,
            _q_owned: q_owned,
            _mat_owned: mat_owned,
        })
    }

    pub fn ws_bytes(&self) -> usize {
        unsafe { fasta3_sw_profile_ws_bytes(self.ptr) }
    }

    pub fn score_batch_ws(
        &self,
        t_concat: &[u8],
        t_offsets: &[u64],
        t_lens: &[u32],
        out_scores: &mut [i32],
        ws: &mut SwWorkspace,
    ) {
        debug_assert_eq!(t_offsets.len(), t_lens.len());
        debug_assert_eq!(t_offsets.len(), out_scores.len());
        if t_offsets.is_empty() {
            return;
        }
        let need = self.ws_bytes();
        if ws.ensure(need) {
            unsafe {
                fasta3_sw_score_batch_ws(
                    self.ptr,
                    t_concat.as_ptr(),
                    t_offsets.as_ptr(),
                    t_lens.as_ptr(),
                    t_offsets.len(),
                    out_scores.as_mut_ptr(),
                    ws.ptr,
                );
            }
        } else {
            self.score_batch(t_concat, t_offsets, t_lens, out_scores);
        }
    }

    pub fn score_batch(
        &self,
        t_concat: &[u8],
        t_offsets: &[u64],
        t_lens: &[u32],
        out_scores: &mut [i32],
    ) {
        debug_assert_eq!(t_offsets.len(), t_lens.len());
        debug_assert_eq!(t_offsets.len(), out_scores.len());
        if t_offsets.is_empty() {
            return;
        }
        unsafe {
            fasta3_sw_score_batch(
                self.ptr,
                t_concat.as_ptr(),
                t_offsets.as_ptr(),
                t_lens.as_ptr(),
                t_offsets.len(),
                out_scores.as_mut_ptr(),
            );
        }
    }
}

impl Drop for SwProfile {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { fasta3_sw_profile_free(self.ptr) };
            self.ptr = std::ptr::null_mut();
        }
    }
}
