//! Safe Rust FFI bindings to the C11 runtime-dispatched AVX-512 / AVX2 / scalar SIMD kernels.

use std::ffi::CStr;
use std::os::raw::c_char;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RawHit {
    pub subj_oid: u32,
    pub q_start: u32,
    pub q_end: u32,
    pub s_start: u32,
    pub s_end: u32,
    pub seed_q: u32,
    pub seed_s: u32,
    pub score: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GroupHit {
    pub q_idx: u32,
    pub subj_oid: u32,
    pub q_start: u32,
    pub q_end: u32,
    pub s_start: u32,
    pub s_end: u32,
    pub seed_q: u32,
    pub seed_s: u32,
    pub score: i32,
    pub _pad: u32,
}

extern "C" {
    fn psiblast_simd_active_isa() -> i32;
    fn psiblast_simd_isa_name() -> *const c_char;
    fn psiblast_simd_decode_ncbistdaa(src: *const u8, len: u32, dst: *mut u8);
    fn psiblast_simd_scan_pssm_chunk(
        subj_concat: *const u8,
        subj_offsets: *const u32,
        subj_lens: *const u32,
        oid_begin: u32,
        oid_end: u32,
        pssm_32: *const i8,
        q_len: u32,
        pv_250: *const u32,
        offsets_8001: *const u32,
        entries: *const u32,
        window_size: i32,
        x_drop_ungap: i32,
        ungapped_cutoff: i32,
        diag_last: *mut i32,
        diag_size: u32,
        out_hits: *mut RawHit,
        max_hits: u32,
    ) -> u32;
    fn psiblast_simd_scan_pssm_group_chunk(
        subj_concat: *const u8,
        subj_offsets: *const u32,
        subj_lens: *const u32,
        oid_begin: u32,
        oid_end: u32,
        num_members: u32,
        pssm_ptrs: *const *const i8,
        q_lens: *const u32,
        ungapped_cutoffs: *const i32,
        diag_offsets: *const u32,
        diag_masks: *const u32,
        pv_250: *const u32,
        offsets_8001: *const u32,
        packed_entries: *const u32,
        window_size: i32,
        x_drop_ungap: i32,
        diag_pool: *mut i32,
        diag_pool_len: u32,
        out_hits: *mut GroupHit,
        max_hits: u32,
    ) -> u32;
    fn psiblast_fast_scan_pssm_chunk(
        subj_concat: *const u8,
        subj_offsets: *const u32,
        subj_lens: *const u32,
        oid_begin: u32,
        oid_end: u32,
        pssm_32: *const i8,
        q_len: u32,
        cell_8000: *const u32,
        overflow_u16: *const u16,
        window_size: i32,
        x_drop_ungap: i32,
        ungapped_cutoff: i32,
        diag16: *mut u16,
        diag_size: u32,
        out_hits: *mut RawHit,
        max_hits: u32,
    ) -> u32;
    fn psiblast_fast_scan_pssm_group_chunk(
        subj_concat: *const u8,
        subj_offsets: *const u32,
        subj_lens: *const u32,
        oid_begin: u32,
        oid_end: u32,
        num_members: u32,
        pssm_ptrs: *const *const i8,
        q_lens: *const u32,
        ungapped_cutoffs: *const i32,
        diag_offsets: *const u32,
        diag_masks: *const u32,
        cell_8000: *const u32,
        overflow_u16: *const u16,
        window_size: i32,
        x_drop_ungap: i32,
        diag_pool_u16: *mut u16,
        diag_pool_len: u32,
        out_hits: *mut GroupHit,
        max_hits: u32,
    ) -> u32;
    fn psiblast_c_pssm_half_traceback(
        pssm_32: *const i8,
        q_len: i32,
        seed_q: i32,
        s_seq: *const u8,
        s_len: i32,
        seed_s: i32,
        dir: i32,
        gap_open: i32,
        gap_extend: i32,
        x_drop_final: i32,
        out_ops: *mut u8,
        out_ops_cap: i32,
        out_ops_len: *mut i32,
        out_best_i: *mut i32,
        out_best_j: *mut i32,
    ) -> i32;
    fn psiblast_simd_pssm_gapped_half(
        pssm_32: *const i8,
        q_len: i32,
        seed_q: i32,
        s_seq: *const u8,
        s_len: i32,
        seed_s: i32,
        dir: i32,
        gap_open: i32,
        gap_extend: i32,
        x_drop_gap: i32,
        scratch_h: *mut i32,
        scratch_e: *mut i32,
        scratch_cap: i32,
    ) -> i32;

    #[cfg(test)]
    fn psiblast_scalar_pssm_gapped_half(
        pssm_32: *const i8,
        q_len: i32,
        seed_q: i32,
        s_seq: *const u8,
        s_len: i32,
        seed_s: i32,
        dir: i32,
        gap_open: i32,
        gap_extend: i32,
        x_drop_gap: i32,
        scratch_h: *mut i32,
        scratch_e: *mut i32,
        scratch_cap: i32,
    ) -> i32;
}

pub fn active_isa() -> i32 {
    unsafe { psiblast_simd_active_isa() }
}

pub fn isa_name() -> &'static str {
    unsafe {
        CStr::from_ptr(psiblast_simd_isa_name())
            .to_str()
            .unwrap_or("scalar")
    }
}

pub fn decode_ncbistdaa(src: &[u8], dst: &mut [u8]) {
    assert_eq!(src.len(), dst.len());
    if src.is_empty() {
        return;
    }
    unsafe {
        psiblast_simd_decode_ncbistdaa(src.as_ptr(), src.len() as u32, dst.as_mut_ptr());
    }
}

#[allow(clippy::too_many_arguments)]
pub fn scan_pssm_chunk(
    subj_concat: &[u8],
    subj_offsets: &[u32],
    subj_lens: &[u32],
    oid_begin: u32,
    oid_end: u32,
    pssm_32: &[i8],
    q_len: u32,
    pv_250: &[u32; 250],
    offsets_8001: &[u32],
    entries: &[u32],
    window_size: i32,
    x_drop_ungap: i32,
    ungapped_cutoff: i32,
    diag_last: &mut Vec<i32>,
    out_hits: &mut Vec<RawHit>,
) {
    if oid_begin >= oid_end || q_len < 3 {
        out_hits.clear();
        return;
    }
    let win = window_size.max(0) as usize;
    let diag_size = ((q_len as usize) + win + 64).max(128).next_power_of_two();
    if diag_last.len() < diag_size {
        diag_last.resize(diag_size, (-1000) << 1);
    }
    let mut cap = out_hits.capacity().max(4096);
    out_hits.resize(cap, RawHit::default());
    loop {
        let count = unsafe {
            psiblast_simd_scan_pssm_chunk(
                subj_concat.as_ptr(),
                subj_offsets.as_ptr(),
                subj_lens.as_ptr(),
                oid_begin,
                oid_end,
                pssm_32.as_ptr(),
                q_len,
                pv_250.as_ptr(),
                offsets_8001.as_ptr(),
                entries.as_ptr(),
                window_size,
                x_drop_ungap,
                ungapped_cutoff,
                diag_last.as_mut_ptr(),
                diag_size as u32,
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
pub fn fast_scan_pssm_chunk(
    subj_concat: &[u8],
    subj_offsets: &[u32],
    subj_lens: &[u32],
    oid_begin: u32,
    oid_end: u32,
    pssm_32: &[i8],
    q_len: u32,
    cell_8000: &[u32],
    overflow_u16: &[u16],
    window_size: i32,
    x_drop_ungap: i32,
    ungapped_cutoff: i32,
    diag16: &mut Vec<u16>,
    out_hits: &mut Vec<RawHit>,
) {
    if oid_begin >= oid_end || q_len < 3 {
        out_hits.clear();
        return;
    }
    let win = window_size.max(0) as usize;
    let diag_size = ((q_len as usize) + win + 64).max(128).next_power_of_two();
    if diag16.len() < diag_size {
        diag16.resize(diag_size, 0u16);
    }
    let mut cap = out_hits.capacity().max(4096);
    out_hits.resize(cap, RawHit::default());
    let ov_ptr = if overflow_u16.is_empty() {
        std::ptr::null()
    } else {
        overflow_u16.as_ptr()
    };
    loop {
        let count = unsafe {
            psiblast_fast_scan_pssm_chunk(
                subj_concat.as_ptr(),
                subj_offsets.as_ptr(),
                subj_lens.as_ptr(),
                oid_begin,
                oid_end,
                pssm_32.as_ptr(),
                q_len,
                cell_8000.as_ptr(),
                ov_ptr,
                window_size,
                x_drop_ungap,
                ungapped_cutoff,
                diag16.as_mut_ptr(),
                diag_size as u32,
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
pub fn fast_scan_pssm_group_chunk(
    subj_concat: &[u8],
    subj_offsets: &[u32],
    subj_lens: &[u32],
    oid_begin: u32,
    oid_end: u32,
    pssm_ptrs: &[*const i8],
    q_lens: &[u32],
    ungapped_cutoffs: &[i32],
    diag_offsets: &[u32],
    diag_masks: &[u32],
    diag_pool_len: u32,
    cell_8000: &[u32],
    overflow_u16: &[u16],
    window_size: i32,
    x_drop_ungap: i32,
    diag_pool_u16: &mut Vec<u16>,
    out_hits: &mut Vec<GroupHit>,
) {
    if oid_begin >= oid_end || pssm_ptrs.is_empty() {
        out_hits.clear();
        return;
    }
    if diag_pool_u16.len() < diag_pool_len as usize {
        diag_pool_u16.resize(diag_pool_len as usize, 0u16);
    }
    let mut cap = out_hits.capacity().max(8192);
    out_hits.resize(cap, GroupHit::default());
    let ov_ptr = if overflow_u16.is_empty() {
        std::ptr::null()
    } else {
        overflow_u16.as_ptr()
    };
    loop {
        let count = unsafe {
            psiblast_fast_scan_pssm_group_chunk(
                subj_concat.as_ptr(),
                subj_offsets.as_ptr(),
                subj_lens.as_ptr(),
                oid_begin,
                oid_end,
                pssm_ptrs.len() as u32,
                pssm_ptrs.as_ptr(),
                q_lens.as_ptr(),
                ungapped_cutoffs.as_ptr(),
                diag_offsets.as_ptr(),
                diag_masks.as_ptr(),
                cell_8000.as_ptr(),
                ov_ptr,
                window_size,
                x_drop_ungap,
                diag_pool_u16.as_mut_ptr(),
                diag_pool_len,
                out_hits.as_mut_ptr(),
                cap as u32,
            )
        } as usize;
        if count <= cap {
            out_hits.truncate(count);
            return;
        }
        cap = count.next_power_of_two();
        out_hits.resize(cap, GroupHit::default());
    }
}

#[allow(clippy::too_many_arguments)]
pub fn pssm_half_traceback_c(
    pssm_32: &[i8],
    q_len: usize,
    seed_q: usize,
    s_seq: &[u8],
    seed_s: usize,
    dir: i32,
    gap_open: i32,
    gap_extend: i32,
    x_drop_final: i32,
    out_ops: &mut Vec<u8>,
) -> (i32, usize, usize) {
    let cap = (q_len + s_seq.len() + 8).max(64);
    out_ops.resize(cap, 0u8);
    let mut n_ops = 0i32;
    let mut best_i = 0i32;
    let mut best_j = 0i32;
    let score = unsafe {
        psiblast_c_pssm_half_traceback(
            pssm_32.as_ptr(),
            q_len as i32,
            seed_q as i32,
            s_seq.as_ptr(),
            s_seq.len() as i32,
            seed_s as i32,
            dir,
            gap_open,
            gap_extend,
            x_drop_final,
            out_ops.as_mut_ptr(),
            cap as i32,
            &mut n_ops,
            &mut best_i,
            &mut best_j,
        )
    };
    out_ops.truncate((n_ops.max(0) as usize).min(cap));
    (score, best_i.max(0) as usize, best_j.max(0) as usize)
}

#[allow(clippy::too_many_arguments)]
pub fn scan_pssm_group_chunk(
    subj_concat: &[u8],
    subj_offsets: &[u32],
    subj_lens: &[u32],
    oid_begin: u32,
    oid_end: u32,
    pssm_ptrs: &[*const i8],
    q_lens: &[u32],
    ungapped_cutoffs: &[i32],
    diag_offsets: &[u32],
    diag_masks: &[u32],
    diag_pool_len: u32,
    pv_250: &[u32; 250],
    offsets_8001: &[u32],
    packed_entries: &[u32],
    window_size: i32,
    x_drop_ungap: i32,
    diag_pool: &mut Vec<i32>,
    out_hits: &mut Vec<GroupHit>,
) {
    if oid_begin >= oid_end || pssm_ptrs.is_empty() {
        out_hits.clear();
        return;
    }
    if diag_pool.len() < diag_pool_len as usize {
        diag_pool.resize(diag_pool_len as usize, (-1000) << 1);
    }
    let mut cap = out_hits.capacity().max(8192);
    out_hits.resize(cap, GroupHit::default());
    loop {
        let count = unsafe {
            psiblast_simd_scan_pssm_group_chunk(
                subj_concat.as_ptr(),
                subj_offsets.as_ptr(),
                subj_lens.as_ptr(),
                oid_begin,
                oid_end,
                pssm_ptrs.len() as u32,
                pssm_ptrs.as_ptr(),
                q_lens.as_ptr(),
                ungapped_cutoffs.as_ptr(),
                diag_offsets.as_ptr(),
                diag_masks.as_ptr(),
                pv_250.as_ptr(),
                offsets_8001.as_ptr(),
                packed_entries.as_ptr(),
                window_size,
                x_drop_ungap,
                diag_pool.as_mut_ptr(),
                diag_pool_len,
                out_hits.as_mut_ptr(),
                cap as u32,
            )
        } as usize;
        if count <= cap {
            out_hits.truncate(count);
            return;
        }
        cap = count.next_power_of_two();
        out_hits.resize(cap, GroupHit::default());
    }
}

#[allow(clippy::too_many_arguments)]
pub fn pssm_gapped_half(
    pssm_32: &[i8],
    q_len: usize,
    seed_q: usize,
    s_seq: &[u8],
    seed_s: usize,
    dir: i32,
    gap_open: i32,
    gap_extend: i32,
    x_drop_gap: i32,
    scratch_h: &mut Vec<i32>,
    scratch_e: &mut Vec<i32>,
) -> i32 {
    let mut cap = scratch_h.len().max(s_seq.len() + 64).next_power_of_two();
    loop {
        if scratch_h.len() < cap {
            scratch_h.resize(cap, 0);
            scratch_e.resize(cap, 0);
        }
        let sc = unsafe {
            psiblast_simd_pssm_gapped_half(
                pssm_32.as_ptr(),
                q_len as i32,
                seed_q as i32,
                s_seq.as_ptr(),
                s_seq.len() as i32,
                seed_s as i32,
                dir,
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::alphabet::{ascii_to_aa, PSSM_STRIDE};
    use crate::matrix::load_matrix;
    use crate::pssm::Pssm;

    #[test]
    fn simd_gapped_matches_scalar_exactly() {
        let mat = load_matrix("BLOSUM62", Some(11), Some(1)).unwrap();
        let q: Vec<u8> = b"MKTLLIFVAGLVAAQAPQSTVGYWLNDRKPGHCFYWMKTLLIFVAGLVAAQAPQSTVGYWLNDRKPGHCFYWM"
            .iter()
            .map(|&c| ascii_to_aa(c))
            .collect();
        let s: Vec<u8> = b"MKTLLIFVAGLVAAAAPQAPQSTVGYWLNDRKPGHCFYWMKTLLIFVAALVAAQAPQSTVGYWLANDRKPGHCFYWM"
            .iter()
            .map(|&c| ascii_to_aa(c))
            .collect();
        let pssm = Pssm::from_matrix(&q, &mat);
        assert_eq!(pssm.scores.len(), q.len() * PSSM_STRIDE);

        let mut sh = vec![0i32; 512];
        let mut se = vec![0i32; 512];
        for &(sq, ss) in &[(10usize, 10usize), (35, 38), (60, 62)] {
            for &dir in &[-1i32, 1i32] {
                let sc_simd = pssm_gapped_half(
                    &pssm.scores, q.len(), sq, &s, ss, dir, 11, 1, 38, &mut sh, &mut se,
                );
                let mut sh2 = vec![0i32; 512];
                let mut se2 = vec![0i32; 512];
                let sc_scalar = unsafe {
                    psiblast_scalar_pssm_gapped_half(
                        pssm.scores.as_ptr(),
                        q.len() as i32,
                        sq as i32,
                        s.as_ptr(),
                        s.len() as i32,
                        ss as i32,
                        dir,
                        11,
                        1,
                        38,
                        sh2.as_mut_ptr(),
                        se2.as_mut_ptr(),
                        512,
                    )
                };
                assert_eq!(sc_simd, sc_scalar, "mismatch at sq={sq} ss={ss} dir={dir}");
            }
        }
    }
}
