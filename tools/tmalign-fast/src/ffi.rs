//! Bindings to the C engine (csrc/tmf.h).
use std::os::raw::{c_char, c_int, c_void};

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct TmfOpts {
    pub stick: c_int,
    pub seed: c_int,
    pub fast: c_int,
    pub need_rot: c_int,
    pub ave: c_int,
    pub fix: c_int,
    pub l_fix: c_int,
    pub dfix: c_int,
    pub d0_fix: f32,
    pub ninit_skip: c_int,
}

#[repr(C)]
pub struct TmfChain {
    pub n: c_int,
    pub x: *const f32,
    pub y: *const f32,
    pub z: *const f32,
    pub resi: *const c_int,
}

#[repr(C)]
pub struct TmfResult {
    pub tm1: f32,
    pub tm2: f32,
    pub tm_ave: f32,
    pub tm_fix: f32,
    pub tm_d0: f32,
    pub rmsd: f32,
    pub seq_id: f32,
    pub d0_out_last: f32,
    pub anseq_out_last: f32,
    pub tm_ali: f32,
    pub rmsd_ali: f32,
    pub l_ali: c_int,
    pub n8_al: c_int,
    pub u: [[f64; 3]; 3],
    pub t: [f64; 3],
    pub have_matrix: c_int,
    pub m1: *mut c_int,
    pub m2: *mut c_int,
    pub dpair: *mut f32,
    pub xs1: *mut f32,
    pub ys1: *mut f32,
    pub zs1: *mut f32,
}

#[repr(C)]
pub struct TmfUserAln {
    pub seq1: *const c_char,
    pub seq2: *const c_char,
    pub len1: c_int,
    pub len2: c_int,
}

extern "C" {
    pub fn tmf_ws_new() -> *mut c_void;
    pub fn tmf_ws_free(w: *mut c_void);
    pub fn tmf_align(
        w: *mut c_void,
        a: *const TmfChain,
        b: *const TmfChain,
        o: *const TmfOpts,
        ua: *const TmfUserAln,
        r: *mut TmfResult,
    ) -> c_int;
    pub fn tmf_cbrt(x: f32) -> f32;
    pub fn tmf_pair_params(n1: c_int, n2: c_int, o: *const TmfOpts, p: *mut f32);
    pub fn tmf_simd_name() -> *const c_char;
    pub fn snprintf(buf: *mut c_char, n: usize, fmt: *const c_char, ...) -> c_int;
}

/// Number of per-pair parameters written by tmf_pair_params (TMF_NPARAM).
pub const NPARAM: usize = 12;

pub fn pair_params(n1: usize, n2: usize, o: &TmfOpts, out: &mut [f32]) {
    assert!(out.len() >= NPARAM);
    unsafe { tmf_pair_params(n1 as c_int, n2 as c_int, o, out.as_mut_ptr()) }
}

/// Per-thread engine workspace.
pub struct Workspace(*mut c_void);
unsafe impl Send for Workspace {}
impl Workspace {
    pub fn new() -> Self {
        let p = unsafe { tmf_ws_new() };
        assert!(!p.is_null(), "out of memory");
        Workspace(p)
    }
    pub fn ptr(&self) -> *mut c_void {
        self.0
    }
}
impl Drop for Workspace {
    fn drop(&mut self) {
        unsafe { tmf_ws_free(self.0) }
    }
}

/// printf-style "%.*f" with C rounding (used by the C++-style output formats).
pub fn cfmt(prec: usize, v: f64) -> String {
    let mut buf = [0 as c_char; 512];
    let fmt = b"%.*f\0";
    let n = unsafe { snprintf(buf.as_mut_ptr(), buf.len(), fmt.as_ptr() as *const c_char, prec as c_int, v) };
    let n = (n.max(0) as usize).min(buf.len() - 1);
    let bytes: Vec<u8> = buf[..n].iter().map(|&c| c as u8).collect();
    String::from_utf8(bytes).unwrap()
}

/// printf-style "%W.Pf".
pub fn cfmt_w(width: usize, prec: usize, v: f64) -> String {
    let s = cfmt(prec, v);
    if s.len() >= width { s } else { format!("{}{}", " ".repeat(width - s.len()), s) }
}

pub fn simd_name() -> String {
    unsafe {
        let p = tmf_simd_name();
        std::ffi::CStr::from_ptr(p).to_string_lossy().into_owned()
    }
}
