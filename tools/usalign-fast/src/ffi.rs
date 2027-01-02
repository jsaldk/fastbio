//! Safe FFI bridge to the C11 + AVX2/AVX-512 alignment engine (`csrc/usa_core.c`).

use crate::structure::Chain;
use std::ffi::CStr;
use std::os::raw::{c_char, c_int};

pub const NPARAM: usize = 12;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct UsaOpts {
    pub fast: c_int,
    pub ave: c_int,
    pub fix: c_int,
    pub l_fix: f32,
    pub dfix: c_int,
    pub d0_fix: f32,
    pub is_rna: c_int,
    pub se: c_int,
    pub stick: c_int,
    pub seed: c_int,
    pub tm_cut: f32,
}

#[repr(C)]
struct UsaChainRaw {
    n: c_int,
    x: *const f32,
    y: *const f32,
    z: *const f32,
    resi: *const c_int,
    is_rna: c_int,
}

#[repr(C)]
struct UsaResultRaw {
    tm1: f32,
    tm2: f32,
    tm_ave: f32,
    tm_fix: f32,
    tm_d0: f32,
    d0_1: f32,
    d0_2: f32,
    d0_ave: f32,
    d0_fix_out: f32,
    rmsd: f32,
    l_ali: c_int,
    u: [[f64; 3]; 3],
    t: [f64; 3],
    have_matrix: c_int,
    m1: *mut c_int,
    m2: *mut c_int,
    dpair: *mut f32,
}

#[repr(C)]
struct UsaWsRaw {
    _private: [u8; 0],
}

extern "C" {
    fn usa_ws_new() -> *mut UsaWsRaw;
    fn usa_ws_free(w: *mut UsaWsRaw);
    fn usa_d0(l: f32, is_rna: c_int) -> f32;
    fn usa_pair_params(n1: c_int, n2: c_int, o: *const UsaOpts, p: *mut f32);
    fn usa_align_monomer(
        w: *mut UsaWsRaw,
        a: *const UsaChainRaw,
        b: *const UsaChainRaw,
        o: *const UsaOpts,
        seed_invmap: *const c_int,
        r: *mut UsaResultRaw,
    ) -> c_int;
    fn usa_score_fixed(
        w: *mut UsaWsRaw,
        a: *const UsaChainRaw,
        b: *const UsaChainRaw,
        o: *const UsaOpts,
        m1_in: *const c_int,
        m2_in: *const c_int,
        n_pairs: c_int,
        r: *mut UsaResultRaw,
    ) -> c_int;
    fn usa_dp_under_rot(
        w: *mut UsaWsRaw,
        a: *const UsaChainRaw,
        b: *const UsaChainRaw,
        u: *const [f64; 3],
        t: *const f64,
        d0_search: f32,
        gap_open: f32,
        invmap_out: *mut c_int,
    ) -> f32;
    fn usa_u3b(
        x: *const f64,
        y: *const f64,
        n: c_int,
        mode: c_int,
        rms: *mut f64,
        u: *mut [f64; 3],
        t: *mut f64,
    );
    fn usa_simd_name() -> *const c_char;
}

pub struct Workspace {
    ptr: *mut UsaWsRaw,
    m1_buf: Vec<i32>,
    m2_buf: Vec<i32>,
    dpair_buf: Vec<f32>,
}

unsafe impl Send for Workspace {}

impl Workspace {
    pub fn new() -> Self {
        let ptr = unsafe { usa_ws_new() };
        assert!(!ptr.is_null(), "usa_ws_new failed");
        Self {
            ptr,
            m1_buf: Vec::new(),
            m2_buf: Vec::new(),
            dpair_buf: Vec::new(),
        }
    }

    pub fn align_monomer(
        &mut self,
        a: &Chain,
        b: &Chain,
        o: &UsaOpts,
        seed_invmap: Option<&[i32]>,
    ) -> AlignResult {
        self.align_monomer_opt(a, b, o, seed_invmap, true)
    }

    pub fn align_monomer_compact(
        &mut self,
        a: &Chain,
        b: &Chain,
        o: &UsaOpts,
        seed_invmap: Option<&[i32]>,
    ) -> AlignResult {
        self.align_monomer_opt(a, b, o, seed_invmap, false)
    }

    fn align_monomer_opt(
        &mut self,
        a: &Chain,
        b: &Chain,
        o: &UsaOpts,
        seed_invmap: Option<&[i32]>,
        keep_arrays: bool,
    ) -> AlignResult {
        let ca = chain_raw(a);
        let cb = chain_raw(b);
        let cap = a.n.min(b.n) + 1;
        if self.m1_buf.len() < cap {
            self.m1_buf.resize(cap, 0);
            self.m2_buf.resize(cap, 0);
            self.dpair_buf.resize(cap, 0.0);
        }
        let mut raw = empty_raw(&mut self.m1_buf[..cap], &mut self.m2_buf[..cap], &mut self.dpair_buf[..cap]);
        let sp = seed_invmap.map(|s| s.as_ptr()).unwrap_or(std::ptr::null());
        let rc = unsafe { usa_align_monomer(self.ptr, &ca, &cb, o, sp, &mut raw) };
        debug_assert_eq!(rc, 0);
        let l_ali = raw.l_ali.max(0) as usize;
        let (m1, m2, dpair) = if keep_arrays {
            (
                self.m1_buf[..=l_ali].to_vec(),
                self.m2_buf[..=l_ali].to_vec(),
                self.dpair_buf[..=l_ali].to_vec(),
            )
        } else {
            (Vec::new(), Vec::new(), Vec::new())
        };
        unpack_result_slices(&raw, a, b, &self.m1_buf[..=l_ali], &self.m2_buf[..=l_ali], m1, m2, dpair)
    }

    pub fn score_fixed(
        &mut self,
        a: &Chain,
        b: &Chain,
        o: &UsaOpts,
        m1_in: &[i32],
        m2_in: &[i32],
        n_pairs: usize,
    ) -> AlignResult {
        let ca = chain_raw(a);
        let cb = chain_raw(b);
        let cap = n_pairs + 1;
        let mut m1 = vec![0i32; cap];
        let mut m2 = vec![0i32; cap];
        let mut dpair = vec![0f32; cap];
        let mut raw = empty_raw(&mut m1, &mut m2, &mut dpair);
        let rc = unsafe {
            usa_score_fixed(
                self.ptr,
                &ca,
                &cb,
                o,
                m1_in.as_ptr(),
                m2_in.as_ptr(),
                n_pairs as c_int,
                &mut raw,
            )
        };
        debug_assert_eq!(rc, 0);
        unpack_result(&raw, a, b, m1, m2, dpair)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dp_under_rot(
        &mut self,
        a: &Chain,
        b: &Chain,
        u: &[[f64; 3]; 3],
        t: &[f64; 3],
        d0_search: f32,
        gap_open: f32,
        invmap_out: &mut [i32],
    ) -> f32 {
        assert!(invmap_out.len() > b.n);
        let ca = chain_raw(a);
        let cb = chain_raw(b);
        unsafe {
            usa_dp_under_rot(
                self.ptr,
                &ca,
                &cb,
                u.as_ptr(),
                t.as_ptr(),
                d0_search,
                gap_open,
                invmap_out.as_mut_ptr(),
            )
        }
    }
}

impl Drop for Workspace {
    fn drop(&mut self) {
        unsafe { usa_ws_free(self.ptr) }
    }
}

#[derive(Clone, Default)]
pub struct AlignResult {
    pub tm1: f32,
    pub tm2: f32,
    pub tm_ave: f32,
    pub tm_fix: f32,
    pub tm_d0: f32,
    pub d0_1: f32,
    pub d0_2: f32,
    pub d0_ave: f32,
    pub d0_fix_out: f32,
    pub rmsd: f32,
    pub l_ali: usize,
    pub n_eq: usize,
    pub u: [[f64; 3]; 3],
    pub t: [f64; 3],
    #[allow(dead_code)]
    pub have_matrix: bool,
    pub m1: Vec<i32>,    // 1-based [1..=l_ali]
    pub m2: Vec<i32>,    // 1-based [1..=l_ali]
    pub dpair: Vec<f32>, // 1-based [1..=l_ali]
}

fn chain_raw(c: &Chain) -> UsaChainRaw {
    UsaChainRaw {
        n: c.n as c_int,
        x: c.x.as_ptr(),
        y: c.y.as_ptr(),
        z: c.z.as_ptr(),
        resi: c.resi.as_ptr(),
        is_rna: if c.is_rna { 1 } else { 0 },
    }
}

fn empty_raw(m1: &mut [i32], m2: &mut [i32], dpair: &mut [f32]) -> UsaResultRaw {
    UsaResultRaw {
        tm1: 0.0,
        tm2: 0.0,
        tm_ave: 0.0,
        tm_fix: 0.0,
        tm_d0: 0.0,
        d0_1: 0.0,
        d0_2: 0.0,
        d0_ave: 0.0,
        d0_fix_out: 0.0,
        rmsd: 0.0,
        l_ali: 0,
        u: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        t: [0.0; 3],
        have_matrix: 0,
        m1: m1.as_mut_ptr(),
        m2: m2.as_mut_ptr(),
        dpair: dpair.as_mut_ptr(),
    }
}

fn unpack_result_slices(
    raw: &UsaResultRaw,
    a: &Chain,
    b: &Chain,
    m1_s: &[i32],
    m2_s: &[i32],
    m1: Vec<i32>,
    m2: Vec<i32>,
    dpair: Vec<f32>,
) -> AlignResult {
    let l_ali = raw.l_ali.max(0) as usize;
    let mut n_eq = 0usize;
    for k in 1..=l_ali {
        let i = m1_s[k] as usize;
        let j = m2_s[k] as usize;
        if i >= 1 && i <= a.n && j >= 1 && j <= b.n && a.seq[i] == b.seq[j] {
            n_eq += 1;
        }
    }
    AlignResult {
        tm1: raw.tm1,
        tm2: raw.tm2,
        tm_ave: raw.tm_ave,
        tm_fix: raw.tm_fix,
        tm_d0: raw.tm_d0,
        d0_1: raw.d0_1,
        d0_2: raw.d0_2,
        d0_ave: raw.d0_ave,
        d0_fix_out: raw.d0_fix_out,
        rmsd: raw.rmsd,
        l_ali,
        n_eq,
        u: raw.u,
        t: raw.t,
        have_matrix: raw.have_matrix != 0,
        m1,
        m2,
        dpair,
    }
}

fn unpack_result(
    raw: &UsaResultRaw,
    a: &Chain,
    b: &Chain,
    mut m1: Vec<i32>,
    mut m2: Vec<i32>,
    mut dpair: Vec<f32>,
) -> AlignResult {
    let l_ali = raw.l_ali.max(0) as usize;
    m1.truncate(l_ali + 1);
    m2.truncate(l_ali + 1);
    dpair.truncate(l_ali + 1);
    let mut n_eq = 0usize;
    for k in 1..=l_ali {
        let i = m1[k] as usize;
        let j = m2[k] as usize;
        if i >= 1 && i <= a.n && j >= 1 && j <= b.n && a.seq[i] == b.seq[j] {
            n_eq += 1;
        }
    }
    AlignResult {
        tm1: raw.tm1,
        tm2: raw.tm2,
        tm_ave: raw.tm_ave,
        tm_fix: raw.tm_fix,
        tm_d0: raw.tm_d0,
        d0_1: raw.d0_1,
        d0_2: raw.d0_2,
        d0_ave: raw.d0_ave,
        d0_fix_out: raw.d0_fix_out,
        rmsd: raw.rmsd,
        l_ali,
        n_eq,
        u: raw.u,
        t: raw.t,
        have_matrix: raw.have_matrix != 0,
        m1,
        m2,
        dpair,
    }
}

pub fn d0_formula(l: f32, is_rna: bool) -> f32 {
    unsafe { usa_d0(l, if is_rna { 1 } else { 0 }) }
}

pub fn pair_params(n1: usize, n2: usize, o: &UsaOpts, out: &mut [f32]) {
    assert!(out.len() >= NPARAM);
    unsafe { usa_pair_params(n1 as c_int, n2 as c_int, o, out.as_mut_ptr()) }
}

pub fn kabsch_u3b(x: &[f64], y: &[f64], n: usize, mode: i32) -> (f64, [[f64; 3]; 3], [f64; 3]) {
    let mut rms = 0.0f64;
    let mut u = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let mut t = [0.0; 3];
    unsafe { usa_u3b(x.as_ptr(), y.as_ptr(), n as c_int, mode, &mut rms, u.as_mut_ptr(), t.as_mut_ptr()) }
    (rms, u, t)
}

pub fn simd_name() -> &'static str {
    unsafe { CStr::from_ptr(usa_simd_name()).to_str().unwrap_or("scalar") }
}
