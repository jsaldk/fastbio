//! FFI bindings to csrc/muscle_kernels.h (CPU SIMD + base).

use crate::hmm::MfHmm;
use std::os::raw::c_int;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct MfEntry {
    pub p: f32,
    pub col: u32,
}

#[repr(C)]
pub struct MfSparseStore {
    pub nseq: u32,
    pub npairs: u64,
    pub seq_len: *const u32,
    pub row_off: *const u64,
    pub ent_off: *const u64,
    pub offsets: *const u32,
    pub entries: *const MfEntry,
    pub trow_off: *const u64,
    pub toffsets: *const u32,
    pub tentries: *const MfEntry,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MfPairTask {
    pub x: *const u8,
    pub y: *const u8,
    pub lx: u32,
    pub ly: u32,
    pub offsets: *mut u32,
    pub entries: *mut MfEntry,
    pub nnz: u32,
    pub ea: f32,
}

extern "C" {
    pub fn mf_cpu_isa() -> c_int;
    pub fn mf_force_isa(level: c_int);
    pub fn mf_pair_work_floats(lx: u32, ly: u32) -> u64;
    pub fn mf_pair_post(
        h: *const MfHmm,
        x: *const u8,
        lx: u32,
        y: *const u8,
        ly: u32,
        work: *mut f32,
        offsets: *mut u32,
        entries: *mut MfEntry,
        ea: *mut f32,
    ) -> u32;
    pub fn mf_pair_batch_work_floats(tasks: *const MfPairTask, count: u32) -> u64;
    pub fn mf_pair_post_batch(
        h: *const MfHmm,
        tasks: *mut MfPairTask,
        count: u32,
        work: *mut f32,
        work_floats: u64,
    );
    pub fn mf_cons_pair(
        s: *const MfSparseStore,
        x: u32,
        y: u32,
        inv_n: f32,
        out: *mut f32,
        acc: *mut f32,
    );
    pub fn mf_align_profiles(
        s: *const MfSparseStore,
        n1: u32,
        smi1: *const u32,
        p2c1: *const u32,
        p2c1_off: *const u64,
        n2: u32,
        smi2: *const u32,
        p2c2: *const u32,
        p2c2_off: *const u64,
        c1: u32,
        c2: u32,
        post: *mut f32,
        dprows: *mut f32,
        tb: *mut u8,
        path: *mut u8,
        score: *mut f32,
    ) -> u32;
    pub fn mf_build_post_slice(
        s: *const MfSparseStore,
        a_lo: u32,
        a_hi: u32,
        smi1: *const u32,
        p2c1: *const u32,
        p2c1_off: *const u64,
        n2: u32,
        smi2: *const u32,
        p2c2: *const u32,
        p2c2_off: *const u64,
        c1: u32,
        c2: u32,
        post: *mut f32,
    );
    pub fn mf_build_post_rows(
        s: *const MfSparseStore,
        c1_lo: u32,
        c1_hi: u32,
        n1: u32,
        smi1: *const u32,
        p2c1: *const u32,
        p2c1_off: *const u64,
        pos_lo1: *const u32,
        pos_hi1: *const u32,
        n2: u32,
        smi2: *const u32,
        p2c2: *const u32,
        p2c2_off: *const u64,
        c2: u32,
        post_strip: *mut f32,
    );
    pub fn mf_ea_dp_traceback(
        post: *const f32,
        c1: u32,
        c2: u32,
        dprows: *mut f32,
        tb: *mut u8,
        path: *mut u8,
        score: *mut f32,
    ) -> u32;
}
