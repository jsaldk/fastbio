//! Safe Rust FFI wrappers around runtime-dispatched C11 SIMD kernels
//! (AVX-512 / AVX2 / scalar) for both Stage-1 RPS and Stage-2 PSI/PSSM search.

use std::ffi::CStr;
use std::os::raw::c_char;

pub const SIMD_AUTO: i32 = 0;
pub const SIMD_SCALAR: i32 = 1;
pub const SIMD_AVX2: i32 = 2;
pub const SIMD_AVX512: i32 = 3;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RpsUngapResult {
    pub score: i32,
    pub q_start: i32,
    pub q_end: i32,
    pub s_start: i32,
    pub s_end: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RpsGapResult {
    pub score: i32,
    pub best_q: i32,
    pub best_s: i32,
}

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
    fn delta_simd_set_mode(mode: i32);
    fn delta_simd_get_mode() -> i32;
    fn delta_simd_isa_name() -> *const c_char;

    fn delta_rps_ungapped_xdrop_batch(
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

    fn delta_rps_gapped_pssm_xdrop(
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

    fn delta_simd_decode_ncbistdaa(src: *const u8, len: u32, dst: *mut u8);

    fn delta_simd_scan_pssm_chunk(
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

    fn delta_fast_scan_pssm_chunk(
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

    fn delta_simd_scan_pssm_group_chunk(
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

    fn delta_fast_scan_pssm_group_chunk(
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

    fn delta_simd_pssm_gapped_half(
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

    fn delta_c_pssm_half_traceback(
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
}

pub fn set_simd_mode(mode: i32) {
    unsafe { delta_simd_set_mode(mode) };
}

pub fn active_simd_mode() -> i32 {
    unsafe { delta_simd_get_mode() }
}

pub fn active_isa_name() -> &'static str {
    unsafe {
        CStr::from_ptr(delta_simd_isa_name())
            .to_str()
            .unwrap_or("scalar")
    }
}

/* ===== Stage-1 RPS wrappers ===== */

pub struct RpsGappedScratch {
    pub prev_h: Vec<i32>,
    pub curr_h: Vec<i32>,
    pub prev_e: Vec<i32>,
    pub curr_e: Vec<i32>,
}

impl RpsGappedScratch {
    pub fn new(cap: usize) -> Self {
        let n = cap.max(256) + 32;
        Self {
            prev_h: vec![0; n],
            curr_h: vec![0; n],
            prev_e: vec![0; n],
            curr_e: vec![0; n],
        }
    }

    pub fn ensure(&mut self, slen: usize) {
        let need = slen + 32;
        if self.prev_h.len() < need {
            self.prev_h.resize(need, 0);
            self.curr_h.resize(need, 0);
            self.prev_e.resize(need, 0);
            self.curr_e.resize(need, 0);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn rps_ungapped_xdrop_batch(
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
    if n == 0 {
        return;
    }
    debug_assert_eq!(db_pos.len(), n);
    debug_assert_eq!(prof_start.len(), n);
    debug_assert_eq!(prof_end.len(), n);
    debug_assert!(out.len() >= n);
    unsafe {
        delta_rps_ungapped_xdrop_batch(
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

#[allow(clippy::too_many_arguments)]
pub fn rps_gapped_pssm_xdrop(
    qseq: &[u8],
    prof_pssm: &[i32],
    slen: usize,
    q_start: usize,
    s_start: usize,
    dir: i32,
    gap_open: i32,
    gap_extend: i32,
    xdrop: i32,
    scratch: &mut RpsGappedScratch,
) -> RpsGapResult {
    scratch.ensure(slen);
    unsafe {
        delta_rps_gapped_pssm_xdrop(
            qseq.as_ptr(),
            qseq.len() as i32,
            prof_pssm.as_ptr(),
            slen as i32,
            q_start as i32,
            s_start as i32,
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

/* ===== Stage-2 PSI/PSSM wrappers ===== */

pub fn decode_ncbistdaa(src: &[u8], dst: &mut [u8]) {
    assert_eq!(src.len(), dst.len());
    if src.is_empty() {
        return;
    }
    unsafe { delta_simd_decode_ncbistdaa(src.as_ptr(), src.len() as u32, dst.as_mut_ptr()) };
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
    pv_250: &[u32],
    offsets_8001: &[u32],
    entries: &[u32],
    window_size: i32,
    x_drop_ungap: i32,
    ungapped_cutoff: i32,
    diag_last: &mut [i32],
    out_hits: &mut Vec<RawHit>,
) {
    let mut cap = out_hits.capacity().max(4096);
    loop {
        out_hits.resize(cap, RawHit::default());
        let written = unsafe {
            delta_simd_scan_pssm_chunk(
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
                diag_last.len() as u32,
                out_hits.as_mut_ptr(),
                cap as u32,
            )
        } as usize;
        if written <= cap {
            out_hits.truncate(written);
            return;
        }
        cap = written.next_power_of_two().max(cap * 2);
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
    diag16: &mut [u16],
    out_hits: &mut Vec<RawHit>,
) {
    let mut cap = out_hits.capacity().max(4096);
    loop {
        out_hits.resize(cap, RawHit::default());
        let written = unsafe {
            delta_fast_scan_pssm_chunk(
                subj_concat.as_ptr(),
                subj_offsets.as_ptr(),
                subj_lens.as_ptr(),
                oid_begin,
                oid_end,
                pssm_32.as_ptr(),
                q_len,
                cell_8000.as_ptr(),
                overflow_u16.as_ptr(),
                window_size,
                x_drop_ungap,
                ungapped_cutoff,
                diag16.as_mut_ptr(),
                diag16.len() as u32,
                out_hits.as_mut_ptr(),
                cap as u32,
            )
        } as usize;
        if written <= cap {
            out_hits.truncate(written);
            return;
        }
        cap = written.next_power_of_two().max(cap * 2);
    }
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
    pv_250: &[u32],
    offsets_8001: &[u32],
    packed_entries: &[u32],
    window_size: i32,
    x_drop_ungap: i32,
    diag_pool: &mut [i32],
    out_hits: &mut Vec<GroupHit>,
) {
    let num_members = pssm_ptrs.len() as u32;
    let mut cap = out_hits.capacity().max(4096);
    loop {
        out_hits.resize(cap, GroupHit::default());
        let written = unsafe {
            delta_simd_scan_pssm_group_chunk(
                subj_concat.as_ptr(),
                subj_offsets.as_ptr(),
                subj_lens.as_ptr(),
                oid_begin,
                oid_end,
                num_members,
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
                diag_pool.len() as u32,
                out_hits.as_mut_ptr(),
                cap as u32,
            )
        } as usize;
        if written <= cap {
            out_hits.truncate(written);
            return;
        }
        cap = written.next_power_of_two().max(cap * 2);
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
    cell_8000: &[u32],
    overflow_u16: &[u16],
    window_size: i32,
    x_drop_ungap: i32,
    diag_pool_u16: &mut [u16],
    out_hits: &mut Vec<GroupHit>,
) {
    let num_members = pssm_ptrs.len() as u32;
    let mut cap = out_hits.capacity().max(4096);
    loop {
        out_hits.resize(cap, GroupHit::default());
        let written = unsafe {
            delta_fast_scan_pssm_group_chunk(
                subj_concat.as_ptr(),
                subj_offsets.as_ptr(),
                subj_lens.as_ptr(),
                oid_begin,
                oid_end,
                num_members,
                pssm_ptrs.as_ptr(),
                q_lens.as_ptr(),
                ungapped_cutoffs.as_ptr(),
                diag_offsets.as_ptr(),
                diag_masks.as_ptr(),
                cell_8000.as_ptr(),
                overflow_u16.as_ptr(),
                window_size,
                x_drop_ungap,
                diag_pool_u16.as_mut_ptr(),
                diag_pool_u16.len() as u32,
                out_hits.as_mut_ptr(),
                cap as u32,
            )
        } as usize;
        if written <= cap {
            out_hits.truncate(written);
            return;
        }
        cap = written.next_power_of_two().max(cap * 2);
    }
}

#[allow(clippy::too_many_arguments)]
pub fn pssm_gapped_score(
    pssm_32: &[i8],
    q_len: usize,
    seed_q: usize,
    s_seq: &[u8],
    seed_s: usize,
    gap_open: i32,
    gap_extend: i32,
    x_drop_gap: i32,
    scratch_h: &mut Vec<i32>,
    scratch_e: &mut Vec<i32>,
) -> i32 {
    let need = s_seq.len() + 64;
    if scratch_h.len() < need {
        scratch_h.resize(need, 0);
        scratch_e.resize(need, 0);
    }
    let left = unsafe {
        delta_simd_pssm_gapped_half(
            pssm_32.as_ptr(),
            q_len as i32,
            seed_q as i32,
            s_seq.as_ptr(),
            s_seq.len() as i32,
            seed_s as i32,
            -1,
            gap_open,
            gap_extend,
            x_drop_gap,
            scratch_h.as_mut_ptr(),
            scratch_e.as_mut_ptr(),
            scratch_h.len() as i32,
        )
    };
    let right = unsafe {
        delta_simd_pssm_gapped_half(
            pssm_32.as_ptr(),
            q_len as i32,
            seed_q as i32,
            s_seq.as_ptr(),
            s_seq.len() as i32,
            seed_s as i32,
            1,
            gap_open,
            gap_extend,
            x_drop_gap,
            scratch_h.as_mut_ptr(),
            scratch_e.as_mut_ptr(),
            scratch_h.len() as i32,
        )
    };
    left + right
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
    let q_rem = if dir > 0 { q_len - seed_q } else { seed_q };
    let s_rem = if dir > 0 { s_seq.len() - seed_s } else { seed_s };
    let cap = q_rem + s_rem + 16;
    if out_ops.len() < cap {
        out_ops.resize(cap, 0);
    }
    let mut ops_len: i32 = 0;
    let mut best_i: i32 = 0;
    let mut best_j: i32 = 0;
    let score = unsafe {
        delta_c_pssm_half_traceback(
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
            out_ops.len() as i32,
            &mut ops_len,
            &mut best_i,
            &mut best_j,
        )
    };
    out_ops.truncate(ops_len.max(0) as usize);
    (score, best_i.max(0) as usize, best_j.max(0) as usize)
}
