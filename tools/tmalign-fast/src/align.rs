//! Safe wrapper around the C alignment engine.

use crate::ffi::{self, TmfChain, TmfOpts, TmfResult, TmfUserAln, Workspace};
use crate::structure::Chain;

#[derive(Clone, Default)]
pub struct PairResult {
    pub tm1: f32,
    pub tm2: f32,
    pub tm_ave: f32,
    pub tm_fix: f32,
    pub tm_d0: f32,
    pub rmsd: f32,
    pub tm_ali: f32,
    pub rmsd_ali: f32,
    pub l_ali: i32,
    pub n8_al: usize,
    pub u: [[f64; 3]; 3],
    pub t: [f64; 3],
    #[allow(dead_code)]
    pub have_matrix: bool,
    pub d0_last: f32,
    pub anseq_last: f32,
    /// aligned pairs (1-based residue indices), index 0 unused
    pub m1: Vec<i32>,
    pub m2: Vec<i32>,
    /// final distance of each aligned pair, index 0 unused
    pub dpair: Vec<f32>,
    /// number of identical residue names among aligned pairs
    pub n_eq: usize,
}

pub fn chain_view(c: &Chain) -> TmfChain {
    TmfChain { n: c.n as i32, x: c.x.as_ptr(), y: c.y.as_ptr(), z: c.z.as_ptr(), resi: c.resi.as_ptr() }
}

pub fn align(ws: &Workspace, a: &Chain, b: &Chain, opts: &TmfOpts, ua: Option<&(Vec<u8>, Vec<u8>)>) -> PairResult {
    let cap = b.n.max(a.n) + 2;
    let mut m1 = vec![0i32; cap];
    let mut m2 = vec![0i32; cap];
    let mut dpair = vec![0f32; cap];
    let mut r = TmfResult {
        tm1: 0.0, tm2: 0.0, tm_ave: 0.0, tm_fix: 0.0, tm_d0: 0.0, rmsd: 0.0, seq_id: 0.0,
        d0_out_last: 0.0, anseq_out_last: 0.0, tm_ali: 0.0, rmsd_ali: 0.0, l_ali: 0, n8_al: 0,
        u: [[0.0; 3]; 3], t: [0.0; 3], have_matrix: 0,
        m1: m1.as_mut_ptr(), m2: m2.as_mut_ptr(), dpair: dpair.as_mut_ptr(),
        xs1: std::ptr::null_mut(), ys1: std::ptr::null_mut(), zs1: std::ptr::null_mut(),
    };
    let ca = chain_view(a);
    let cb = chain_view(b);
    let ual;
    let uap: *const TmfUserAln = match ua {
        Some((s1, s2)) => {
            ual = TmfUserAln {
                seq1: s1.as_ptr() as *const _,
                seq2: s2.as_ptr() as *const _,
                len1: s1.len() as i32,
                len2: s2.len() as i32,
            };
            &ual
        }
        None => std::ptr::null(),
    };
    unsafe {
        ffi::tmf_align(ws.ptr(), &ca, &cb, opts, uap, &mut r);
    }
    let n8 = r.n8_al.max(0) as usize;
    m1.truncate(n8 + 1);
    m2.truncate(n8 + 1);
    dpair.truncate(n8 + 1);
    let mut n_eq = 0;
    for k in 1..=n8 {
        if a.resn[m1[k] as usize] == b.resn[m2[k] as usize] {
            n_eq += 1;
        }
    }
    PairResult {
        tm1: r.tm1, tm2: r.tm2, tm_ave: r.tm_ave, tm_fix: r.tm_fix, tm_d0: r.tm_d0, rmsd: r.rmsd,
        tm_ali: r.tm_ali, rmsd_ali: r.rmsd_ali, l_ali: r.l_ali, n8_al: n8, u: r.u, t: r.t,
        have_matrix: r.have_matrix != 0, d0_last: r.d0_out_last, anseq_last: r.anseq_out_last,
        m1, m2, dpair, n_eq,
    }
}

/// Seq_ID exactly as the reference computes it (single precision).
pub fn seq_id(r: &PairResult) -> f32 {
    if r.n8_al == 0 {
        return 0.0;
    }
    (r.n_eq as f32) / ((r.n8_al as f32) + 0.00000001f32)
}

/// d0 used for an output normalization length (single precision).
pub fn d0_out_len(l: f32) -> f32 {
    let mut d0 = if l > 21.0 { 1.24f32 * unsafe { ffi::tmf_cbrt(l - 15.0) } - 1.8f32 } else { 0.5 };
    if d0 < 0.5 {
        d0 = 0.5;
    }
    d0
}
