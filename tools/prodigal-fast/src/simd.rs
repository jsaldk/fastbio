//! Runtime CPUID dispatch into the C SIMD kernels (csrc/simd.c).
//! `PF_SIMD=scalar|avx2|avx512` caps the level (for testing the fallbacks).
use std::sync::OnceLock;

#[derive(Clone, Copy)]
#[repr(C)]
pub struct MaskSlow {
    pub k: u32,
    pub am: u32,
    pub bm: u32,
}

#[derive(Clone, Copy)]
#[repr(C)]
pub struct MotEntry {
    pub cid: u8,
    pub slot: u8,
}

extern "C" {
    fn pf_simd_level() -> i32;
    fn pf_ups_sum(level: i32, idx: *const u8, nblk: usize, w: *const f64, out: *mut f64);
    fn pf_ups_sum_packed(level: i32, idx: *const u8, nblk: usize, w: *const f64, out: *mut f64);
    fn pf_chain_multi(
        level: i32,
        terms: *const u16,
        ev: *const [u32; 2],
        nev: usize,
        dc: *const f64,
        mids: *const i32,
        nm: i32,
        out: *mut f64,
        nn: usize,
    );
    fn pf_chain_contig(
        level: i32,
        terms: *const u16,
        ev: *const [u32; 2],
        nev: usize,
        dc_t: *const f64,
        stride: usize,
        col0: usize,
        nm: i32,
        out: *mut f64,
        nn: usize,
    );
    pub(crate) fn pf_finish_coding_lite(
        lite: *const crate::mscore::Lite,
        fwd: *const *const crate::mscore::FrameItem,
        fwd_len: *const usize,
        rev: *const *const crate::mscore::FrameItem,
        rev_len: *const usize,
        cs: *mut f64,
        lf_tab: *const f64,
        lf_big: f64,
        lf_no_stop: f64,
        lf_base80: f64,
    );
    pub(crate) fn pf_score_starts_screen(
        lite: *const crate::mscore::Lite,
        nn: usize,
        conv: i32,
        closed: i32,
        slen: i32,
        st_wt: f64,
        uses_sd: i32,
        no_mot: f64,
        type_wt: *const f64,
        rbs_wt: *const f64,
        rank: *const u8,
        ex_lut: *const u8,
        mm_lut: *const u8,
        mask_off: *const u32,
        mask_lut: *const u16,
        mask_slow: *const MaskSlow,
        n_mask_slow: usize,
        mot_off: *const u32,
        mot: *const MotEntry,
        mot_tab: *const f64,
        mot_tab_len: usize,
        ups_ids: *const u32,
        n_ups_ids: usize,
        ups_blk: *const f64,
        ups_part_ids: *const u32,
        ups_part_vals: *const f64,
        n_ups_part: usize,
        scale_neg: *const f64,
        scale_pos: *const f64,
        cscore: *const f64,
        cs_ss: *mut f64,
        rscore: *mut f64,
        uscore: *mut f64,
    );
    pub(crate) fn pf_dprog_lite_score(
        lite: *const crate::mscore::Lite,
        nn: usize,
        cs_ss: *const f64,
        rscore: *const f64,
        uscore: *const f64,
        st: f64,
        kind: *const u8,
        min_arr: *const u32,
        ft: *const u32,
        ft_ndx: *const i32,
        nft: usize,
        rs: *const u32,
        rs_ndx: *const i32,
        rs_ft: *const u32,
        nrs: usize,
        ovlp_stops: *const crate::dpfast::OvlpStop,
        n_ovlp_stops: usize,
        ovlp_cands: *const crate::dpfast::OvlpCand,
        dp_score: *mut f64,
        dp_tb: *mut i32,
        star_ptr: *mut [i32; 3],
        ft_sc: *mut f64,
        ft_bnd: *mut i32,
        rs_sc: *mut f64,
        dq_mem: *mut crate::dpfast::DqEntry,
    ) -> f64;
}

pub fn level() -> i32 {
    static L: OnceLock<i32> = OnceLock::new();
    *L.get_or_init(|| {
        let hw = unsafe { pf_simd_level() };
        let cap = match std::env::var("PF_SIMD").as_deref() {
            Ok("scalar") => 0,
            Ok("avx2") => 1,
            _ => 2,
        };
        hw.min(cap)
    })
}

pub fn level_name() -> &'static str {
    match level() {
        2 => "avx512",
        1 => "avx2",
        _ => "scalar",
    }
}

/// Sum `w[idx]` over 32 ordered terms for 8-node blocks (see csrc/simd.c).
pub fn ups_sum(idx: &[u8], w: &[f64; 128], out: &mut [f64]) {
    let nblk = idx.len() / 256;
    assert!(idx.len() == nblk * 256 && out.len() >= nblk * 8);
    unsafe { pf_ups_sum(level(), idx.as_ptr(), nblk, w.as_ptr(), out.as_mut_ptr()) }
}

/// Sum `w[c*4 + base]` over 32 ordered terms for 8-node blocks from 2-bit packed
/// 64-byte blocks (see csrc/simd.c).
pub fn ups_sum_packed(idx: &[u8], w: &[f64; 128], out: &mut [f64]) {
    let nblk = idx.len() / 64;
    assert!(idx.len() == nblk * 64 && out.len() >= nblk * 8);
    unsafe { pf_ups_sum_packed(level(), idx.as_ptr(), nblk, w.as_ptr(), out.as_mut_ptr()) }
}

/// Run one coding chain for up to 8 models at once; `dc` holds every model's
/// 4096-entry table, lane l uses table mids[l]; `out` gets mids.len()
/// consecutive arrays of nn scores.
pub fn chain_multi(terms: &[u16], ev: &[[u32; 2]], dc: &[f64], mids: &[i32], out: &mut [f64], nn: usize) {
    let nm = mids.len();
    assert!((1..=8).contains(&nm) && out.len() >= nm * nn);
    assert!(mids.iter().all(|&m| m >= 0 && (m as usize + 1) * 4096 <= dc.len()));
    let mut prev_end = 0u32;
    for &[end, node] in ev {
        assert!(end >= prev_end && (end as usize) <= terms.len());
        assert!(node == u32::MAX || (node as usize) < nn);
        prev_end = end;
    }
    assert!(terms[..prev_end as usize].iter().all(|&t| (t as usize) < 4096));
    unsafe {
        pf_chain_multi(level(), terms.as_ptr(), ev.as_ptr(), ev.len(), dc.as_ptr(), mids.as_ptr(), nm as i32, out.as_mut_ptr(), nn)
    }
}

/// Run one coding chain for `nm` (1..=16) contiguous columns starting at `col0`
/// of a transposed `[4096][stride]` table (with at least `col0 + 16 <= stride`
/// when `nm > 8`, or `col0 + 8 <= stride` when `nm <= 8`, so both AVX2 and
/// AVX-512 vector loads stay strictly in bounds).
#[allow(clippy::too_many_arguments)]
pub fn chain_contig(
    terms: &[u16],
    ev: &[[u32; 2]],
    dc_t: &[f64],
    stride: usize,
    col0: usize,
    nm: usize,
    out: &mut [f64],
    nn: usize,
) {
    assert!((1..=16).contains(&nm) && out.len() >= nm * nn);
    let pad_cols = if nm > 8 { 16 } else { 8 };
    assert!(col0 + pad_cols <= stride && dc_t.len() >= 4096 * stride);
    let mut prev_end = 0u32;
    for &[end, node] in ev {
        assert!(end >= prev_end && (end as usize) <= terms.len());
        assert!(node == u32::MAX || (node as usize) < nn);
        prev_end = end;
    }
    assert!(terms[..prev_end as usize].iter().all(|&t| (t as usize) < 4096));
    unsafe {
        pf_chain_contig(
            level(),
            terms.as_ptr(),
            ev.as_ptr(),
            ev.len(),
            dc_t.as_ptr(),
            stride,
            col0,
            nm as i32,
            out.as_mut_ptr(),
            nn,
        )
    }
}
