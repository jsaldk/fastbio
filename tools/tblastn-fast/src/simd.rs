//! Safe Rust FFI bindings to the C11 runtime-dispatched AVX-512 / AVX2 / scalar SIMD kernels.

use std::ffi::CStr;
use std::os::raw::c_char;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct RawHit {
    pub q_pos: u32,
    pub s_pos: u32,
    pub q_start: u32,
    pub q_end: u32,
    pub s_start: u32,
    pub s_end: u32,
    pub score: i32,
    pub _pad: u32,
}

extern "C" {
    fn tblastn_simd_active_isa() -> i32;
    fn tblastn_simd_isa_name() -> *const c_char;
    fn tblastn_simd_translate_frame(
        nt: *const u8,
        nt_len: u32,
        frame: i8,
        gcode_64: *const u8,
        out_aa: *mut u8,
    );
    fn tblastn_simd_convert_a10(src_aa: *const u8, len: u32, dst_a10: *mut u8);
    fn tblastn_simd_scan_spaced_seed(
        subj_concat: *const u8,
        subj_a10: *const u8,
        pos_begin: u32,
        pos_end: u32,
        mask: *const u8,
        q_concat: *const u8,
        q_pos_to_unit: *const u32,
        q_unit_cutoffs: *const i32,
        seed_bitset: *const u32,
        seed_offsets: *const u32,
        seed_entries: *const u32,
        matrix_26x26: *const i8,
        seed_score_min: i32,
        x_drop_ungap: i32,
        out_hits: *mut RawHit,
        max_hits: u32,
    ) -> u32;
    fn tblastn_simd_gapped_half_score(
        q_base: *const u8,
        q_len: i32,
        s_base: *const u8,
        s_len: i32,
        dir: i32,
        matrix_26x26: *const i8,
        gap_open: i32,
        gap_extend: i32,
        x_drop_gap: i32,
        scratch_h: *mut i32,
        scratch_e: *mut i32,
        scratch_cap: i32,
    ) -> i32;
}

pub fn active_isa() -> i32 {
    unsafe { tblastn_simd_active_isa() }
}

pub fn isa_name() -> &'static str {
    unsafe {
        CStr::from_ptr(tblastn_simd_isa_name())
            .to_str()
            .unwrap_or("scalar")
    }
}

pub fn translate_frame(nt: &[u8], frame: i8, gcode_64: &[u8; 64], out_aa: &mut [u8]) {
    let phase = (frame.unsigned_abs() - 1) as usize;
    if nt.len() < phase + 3 {
        return;
    }
    let n_codons = (nt.len() - phase) / 3;
    assert!(out_aa.len() >= n_codons);
    unsafe {
        tblastn_simd_translate_frame(
            nt.as_ptr(),
            nt.len() as u32,
            frame,
            gcode_64.as_ptr(),
            out_aa.as_mut_ptr(),
        );
    }
}

pub fn convert_a10(src_aa: &[u8], dst_a10: &mut [u8]) {
    assert_eq!(src_aa.len(), dst_a10.len());
    unsafe {
        tblastn_simd_convert_a10(src_aa.as_ptr(), src_aa.len() as u32, dst_a10.as_mut_ptr());
    }
}

#[allow(clippy::too_many_arguments)]
pub fn scan_spaced_seed(
    subj_concat: &[u8],
    subj_a10: &[u8],
    pos_begin: u32,
    pos_end: u32,
    mask: &[u8; 6],
    q_concat: &[u8],
    q_pos_to_unit: &[u32],
    q_unit_cutoffs: &[i32],
    seed_bitset: &[u32],
    seed_offsets: &[u32],
    seed_entries: &[u32],
    matrix_26x26: &[i8],
    seed_score_min: i32,
    x_drop_ungap: i32,
    out_hits: &mut Vec<RawHit>,
) {
    if pos_begin >= pos_end {
        out_hits.clear();
        return;
    }
    let mut cap = out_hits.capacity().max(4096);
    out_hits.resize(cap, RawHit::default());
    loop {
        let count = unsafe {
            tblastn_simd_scan_spaced_seed(
                subj_concat.as_ptr(),
                subj_a10.as_ptr(),
                pos_begin,
                pos_end,
                mask.as_ptr(),
                q_concat.as_ptr(),
                q_pos_to_unit.as_ptr(),
                q_unit_cutoffs.as_ptr(),
                seed_bitset.as_ptr(),
                seed_offsets.as_ptr(),
                seed_entries.as_ptr(),
                matrix_26x26.as_ptr(),
                seed_score_min,
                x_drop_ungap,
                out_hits.as_mut_ptr(),
                cap as u32,
            )
        } as usize;
        if count <= cap {
            out_hits.truncate(count);
            return;
        }
        cap = count.next_power_of_two();
        out_hits.resize(cap, RawHit::default());
    }
}

#[allow(clippy::too_many_arguments)]
pub fn gapped_half_score(
    q_seq: &[u8],
    seed_q: usize,
    s_seq: &[u8],
    seed_s: usize,
    dir: i32,
    matrix_26x26: &[i8],
    gap_open: i32,
    gap_extend: i32,
    x_drop_gap: i32,
    scratch_h: &mut Vec<i32>,
    scratch_e: &mut Vec<i32>,
) -> i32 {
    let (q_len, s_len) = if dir > 0 {
        (q_seq.len() - seed_q, s_seq.len() - seed_s)
    } else {
        (seed_q, seed_s)
    };
    if q_len == 0 || s_len == 0 {
        return 0;
    }
    let mut cap = scratch_h.len().max(2048).next_power_of_two();
    loop {
        if scratch_h.len() < cap {
            scratch_h.resize(cap, 0);
            scratch_e.resize(cap, 0);
        }
        let sc = unsafe {
            tblastn_simd_gapped_half_score(
                q_seq.as_ptr().add(seed_q),
                q_len as i32,
                s_seq.as_ptr().add(seed_s),
                s_len as i32,
                dir,
                matrix_26x26.as_ptr(),
                gap_open,
                gap_extend,
                x_drop_gap,
                scratch_h.as_mut_ptr(),
                scratch_e.as_mut_ptr(),
                cap as i32,
            )
        };
        if sc != i32::MIN {
            return sc;
        }
        cap *= 2;
    }
}
