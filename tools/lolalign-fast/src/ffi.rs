//! C engine bindings (see csrc/lol_core.h).
#![allow(non_camel_case_types)]
use std::os::raw::{c_char, c_int};

#[repr(C)]
pub struct lol_chain {
    pub len: c_int,
    pub x: *const f32,
    pub y: *const f32,
    pub z: *const f32,
    pub aa: *const u8,
    pub ss: *const u8,
    pub seq: *const c_char,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct lol_result {
    pub eval: f32,
    pub score: c_int,
    pub seqid: f32,
    pub qcov: f32,
    pub tcov: f32,
    pub qstart: c_int,
    pub qend: c_int,
    pub tstart: c_int,
    pub tend: c_int,
    pub alnlen: c_int,
    pub nmatch: c_int,
    pub cigar_len: c_int,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct lol_stats {
    pub fwbw_cells: u64,
    pub mlp_evals: u64,
    pub fwbw_calls: u64,
    pub iters: u64,
}

#[repr(C)]
pub struct lol_ws {
    _p: [u8; 0],
}

extern "C" {
    pub fn lol_init() -> c_int;
    pub fn lol_ws_new(max_len: c_int) -> *mut lol_ws;
    pub fn lol_ws_free(w: *mut lol_ws);
    pub fn lol_set_query(w: *mut lol_ws, q: *const lol_chain, multidomain: c_int) -> f32;
    pub fn lol_align(w: *mut lol_ws, t: *const lol_chain, multidomain: c_int, res: *mut lol_result, cigar: *mut c_char);
    pub fn lol_threedi(len: c_int, ca: *const f64, n: *const f64, c: *const f64, cb: *mut f64, states: *mut u8);
    pub fn lol_get_stats(w: *mut lol_ws, s: *mut lol_stats);
    pub fn lol_post(w: *mut lol_ws, t: *const lol_chain, multidomain: c_int, aqb: *const u8, atb: *const u8, al: c_int,
                    max_lol: f32, max_aa3di: f32, norm_self: f32, res: *mut lol_result, cigar: *mut c_char);
    pub fn lol_gpu_tables(ps: *mut f32, sd: *mut f32, sdmax: c_int, fbpar: *mut f32);
}

/// Owned per-thread workspace.
pub struct Workspace {
    ptr: *mut lol_ws,
}

unsafe impl Send for Workspace {}

impl Workspace {
    pub fn new(max_len: usize) -> Workspace {
        let ptr = unsafe { lol_ws_new(max_len as c_int) };
        assert!(!ptr.is_null());
        Workspace { ptr }
    }
    /// Returns the query self score.
    pub fn set_query(&mut self, q: &lol_chain, multidomain: bool) -> f32 {
        unsafe { lol_set_query(self.ptr, q, multidomain as c_int) }
    }
    pub fn align(&mut self, t: &lol_chain, multidomain: bool, cigar: Option<&mut [u8]>) -> lol_result {
        let mut r = lol_result::default();
        let cp = match cigar {
            Some(c) => c.as_mut_ptr() as *mut c_char,
            None => std::ptr::null_mut(),
        };
        unsafe { lol_align(self.ptr, t, multidomain as c_int, &mut r, cp) };
        r
    }
    /// Finish an alignment from the best anchor flags and raw scores delivered by the GPU.
    #[allow(clippy::too_many_arguments)]
    pub fn post(&mut self, t: &lol_chain, multidomain: bool, aq: &[u8], at: &[u8], al: i32, raw: [f32; 3],
                cigar: Option<&mut [u8]>) -> lol_result {
        let mut r = lol_result::default();
        let cp = match cigar {
            Some(c) => c.as_mut_ptr() as *mut c_char,
            None => std::ptr::null_mut(),
        };
        unsafe {
            lol_post(self.ptr, t, multidomain as c_int, aq.as_ptr(), at.as_ptr(), al, raw[0], raw[1], raw[2], &mut r, cp)
        };
        r
    }
    pub fn stats(&self) -> lol_stats {
        let mut s = lol_stats::default();
        unsafe { lol_get_stats(self.ptr, &mut s) };
        s
    }
}

impl Drop for Workspace {
    fn drop(&mut self) {
        unsafe { lol_ws_free(self.ptr) }
    }
}
