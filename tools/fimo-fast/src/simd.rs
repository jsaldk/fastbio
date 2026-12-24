//! Safe Rust FFI wrappers for runtime-dispatched C11 AVX-512 / AVX2 / scalar motif scanners.

use std::ffi::CStr;
use std::os::raw::c_char;

use crate::pssm::Pssm;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RawHit {
    pub seq_idx: u32,
    pub pos: u32,
    pub motif_idx: u16,
    pub strand: u8, // 0 = '+', 1 = '-'
    pub _pad: u8,
    pub score: i32,
}

extern "C" {
    fn fimo_simd_active_isa() -> i32;
    fn fimo_simd_isa_name() -> *const c_char;

    fn fimo_simd_scan_dna_motif(
        seq: *const u8,
        pos_begin: u32,
        pos_end: u32,
        seq_idx: u32,
        motif_idx: u16,
        width: u32,
        scan_rc: i32,
        allow_ambig: i32,
        track_best: i32,
        sep_strands: i32,
        u8_fwd: *const u8,
        u8_rev: *const u8,
        u8_thresh: u8,
        u8_div: u32,
        q_fwd: *const i16,
        q_rev: *const i16,
        min_score: i32,
        out_best_fwd: *mut i32,
        out_best_rev: *mut i32,
        out_hits: *mut RawHit,
        max_hits: u32,
        overflow: *mut u32,
    ) -> u32;

    fn fimo_simd_scan_prot_motif(
        seq_raw: *const u8,
        seq_lo: *const u8,
        seq_hi: *const u8,
        pos_begin: u32,
        pos_end: u32,
        seq_idx: u32,
        motif_idx: u16,
        width: u32,
        allow_ambig: i32,
        track_best: i32,
        u8_lo: *const u8,
        u8_hi: *const u8,
        u8_thresh: u8,
        u8_div: u32,
        q_exact: *const i16,
        min_score: i32,
        out_best: *mut i32,
        out_hits: *mut RawHit,
        max_hits: u32,
        overflow: *mut u32,
    ) -> u32;
}

pub fn active_isa_id() -> i32 {
    unsafe { fimo_simd_active_isa() }
}

pub fn active_isa_name() -> &'static str {
    unsafe {
        let p = fimo_simd_isa_name();
        CStr::from_ptr(p).to_str().unwrap_or("scalar")
    }
}

#[allow(clippy::too_many_arguments)]
pub fn scan_dna_motif_range(
    seq_enc: &[u8],
    pos_begin: u32,
    pos_end: u32,
    seq_idx: u32,
    pssm: &Pssm,
    scan_rc: bool,
    allow_ambig: bool,
    track_best: bool,
    sep_strands: bool,
    best_fwd: &mut i32,
    best_rev: &mut i32,
    out_hits: &mut Vec<RawHit>,
) {
    if pos_begin >= pos_end || pssm.width == 0 {
        return;
    }
    let mut cap = 1024usize.max((pos_end - pos_begin) as usize / 256);
    loop {
        let base_len = out_hits.len();
        out_hits.resize(
            base_len + cap,
            RawHit {
                seq_idx: 0,
                pos: 0,
                motif_idx: 0,
                strand: 0,
                _pad: 0,
                score: 0,
            },
        );
        let mut ov = 0u32;
        let mut bf = *best_fwd;
        let mut br = *best_rev;
        let u8_f_ptr = if pssm.u8_fwd.is_empty() {
            std::ptr::null()
        } else {
            pssm.u8_fwd.as_ptr()
        };
        let u8_r_ptr = if pssm.u8_rev.is_empty() {
            std::ptr::null()
        } else {
            pssm.u8_rev.as_ptr()
        };
        let qr_ptr = if pssm.q_rev.is_empty() {
            std::ptr::null()
        } else {
            pssm.q_rev.as_ptr()
        };

        let n = unsafe {
            fimo_simd_scan_dna_motif(
                seq_enc.as_ptr(),
                pos_begin,
                pos_end,
                seq_idx,
                pssm.motif_idx as u16,
                pssm.width as u32,
                if scan_rc { 1 } else { 0 },
                if allow_ambig { 1 } else { 0 },
                if track_best { 1 } else { 0 },
                if sep_strands { 1 } else { 0 },
                u8_f_ptr,
                u8_r_ptr,
                pssm.u8_thresh,
                pssm.u8_div,
                pssm.q_fwd.as_ptr(),
                qr_ptr,
                pssm.min_scaled_score,
                &mut bf,
                &mut br,
                out_hits[base_len..].as_mut_ptr(),
                cap as u32,
                &mut ov,
            )
        } as usize;

        if ov == 0 {
            out_hits.truncate(base_len + n);
            *best_fwd = bf;
            *best_rev = br;
            return;
        }
        // Overflow: retry with exact needed capacity
        out_hits.truncate(base_len);
        cap = n.max(cap * 2);
    }
}

#[allow(clippy::too_many_arguments)]
pub fn scan_prot_motif_range(
    seq_raw: &[u8],
    seq_lo: &[u8],
    seq_hi: &[u8],
    pos_begin: u32,
    pos_end: u32,
    seq_idx: u32,
    pssm: &Pssm,
    allow_ambig: bool,
    track_best: bool,
    best_score: &mut i32,
    out_hits: &mut Vec<RawHit>,
) {
    if pos_begin >= pos_end || pssm.width == 0 {
        return;
    }
    let mut cap = 256usize.max((pos_end - pos_begin) as usize / 256);
    loop {
        let base_len = out_hits.len();
        out_hits.resize(
            base_len + cap,
            RawHit {
                seq_idx: 0,
                pos: 0,
                motif_idx: 0,
                strand: 0,
                _pad: 0,
                score: 0,
            },
        );
        let mut ov = 0u32;
        let mut b = *best_score;
        let u8_lo_ptr = if pssm.u8_lo.is_empty() {
            std::ptr::null()
        } else {
            pssm.u8_lo.as_ptr()
        };
        let u8_hi_ptr = if pssm.u8_hi.is_empty() {
            std::ptr::null()
        } else {
            pssm.u8_hi.as_ptr()
        };

        let n = unsafe {
            fimo_simd_scan_prot_motif(
                seq_raw.as_ptr(),
                seq_lo.as_ptr(),
                seq_hi.as_ptr(),
                pos_begin,
                pos_end,
                seq_idx,
                pssm.motif_idx as u16,
                pssm.width as u32,
                if allow_ambig { 1 } else { 0 },
                if track_best { 1 } else { 0 },
                u8_lo_ptr,
                u8_hi_ptr,
                pssm.u8_thresh,
                pssm.u8_div,
                pssm.q_fwd.as_ptr(),
                pssm.min_scaled_score,
                &mut b,
                out_hits[base_len..].as_mut_ptr(),
                cap as u32,
                &mut ov,
            )
        } as usize;

        if ov == 0 {
            out_hits.truncate(base_len + n);
            *best_score = b;
            return;
        }
        out_hits.truncate(base_len);
        cap = n.max(cap * 2);
    }
}
