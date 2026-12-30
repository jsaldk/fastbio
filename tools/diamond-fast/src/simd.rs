//! Safe Rust wrappers for runtime-dispatched C11 SIMD kernels (AVX-512 / AVX2 / scalar).

use std::ffi::{c_char, c_void, CStr};

use crate::align::{SwScoreResult, SwTask, UngappedHit};
use crate::index::{QuerySeedIndex, ShapeDesc};

#[repr(C)]
struct DfSeedCtx {
    q_seqs: *const u8,
    q_red: *const u8,
    q_offsets: *const u64,
    q_lengths: *const u32,
    num_queries: u32,
    shapes: *const ShapeDesc,
    num_shapes: u32,
    bloom_words: *const u64,
    bucket_starts: *const u32,
    entry_keys: *const u64,
    entry_vals: *const u64,
    mat32: *const i8,
    xdrop_ungap: i32,
    ungapped_cutoff: i32,
}

type DfEmitHitFn = extern "C" fn(*mut c_void, UngappedHit);

extern "C" {
    fn df_simd_isa_name() -> *const c_char;
    fn df_mask_tantan_periods_dispatch(red: *const u8, len: usize, max_p: u32) -> u64;
    fn df_scan_targets_dispatch(
        ctx: *const DfSeedCtx,
        t_seqs: *const u8,
        t_offsets: *const u64,
        t_lengths: *const u32,
        t_lo: u32,
        t_hi: u32,
        emit: DfEmitHitFn,
        emit_ctx: *mut c_void,
    );
    fn df_banded_sw_batch_dispatch(
        tasks: *const SwTask,
        num_tasks: usize,
        q_seqs: *const u8,
        q_bias: *const i8,
        q_offsets: *const u64,
        q_lengths: *const u32,
        t_seqs: *const u8,
        t_offsets: *const u64,
        t_lengths: *const u32,
        mat32: *const i8,
        gap_open: i32,
        gap_extend: i32,
        out: *mut SwScoreResult,
    );
}

pub fn isa_name() -> &'static str {
    unsafe { CStr::from_ptr(df_simd_isa_name()).to_str().unwrap_or("scalar") }
}

/// Bitmask of periods `p in 4..=max_p` (bit `1 << p`) whose exact RED13 (+3/-2) Kadane score
/// reaches `>= 58`. 0% false negatives, 0% false positives vs scalar Kadane.
#[inline]
pub fn mask_tantan_periods(red: &[u8], max_p: usize) -> u64 {
    if red.len() < 36 || max_p < 4 {
        return 0;
    }
    unsafe { df_mask_tantan_periods_dispatch(red.as_ptr(), red.len(), max_p.min(48) as u32) }
}

extern "C" fn emit_vec(ctx: *mut c_void, hit: UngappedHit) {
    let v = unsafe { &mut *(ctx as *mut Vec<UngappedHit>) };
    v.push(hit);
}

#[allow(clippy::too_many_arguments)]
pub fn scan_targets_range(
    idx: &QuerySeedIndex,
    t_seqs: &[u8],
    t_offsets: &[u64],
    t_lengths: &[u32],
    t_lo: u32,
    t_hi: u32,
    mat32: &[i8; 32 * 32],
    xdrop_ungap: i32,
    ungapped_cutoff: i32,
    out: &mut Vec<UngappedHit>,
) {
    let ctx = DfSeedCtx {
        q_seqs: idx.q_seqs.as_ptr(),
        q_red: idx.q_red.as_ptr(),
        q_offsets: idx.q_offsets.as_ptr(),
        q_lengths: idx.q_lengths.as_ptr(),
        num_queries: idx.q_lengths.len() as u32,
        shapes: idx.shapes.as_ptr(),
        num_shapes: idx.shapes.len() as u32,
        bloom_words: idx.bloom_words.as_ptr(),
        bucket_starts: idx.bucket_starts.as_ptr(),
        entry_keys: idx.entry_keys.as_ptr(),
        entry_vals: idx.entry_vals.as_ptr(),
        mat32: mat32.as_ptr(),
        xdrop_ungap,
        ungapped_cutoff,
    };
    unsafe {
        df_scan_targets_dispatch(
            &ctx,
            t_seqs.as_ptr(),
            t_offsets.as_ptr(),
            t_lengths.as_ptr(),
            t_lo,
            t_hi,
            emit_vec,
            (out as *mut Vec<UngappedHit>) as *mut c_void,
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub fn banded_sw_batch(
    tasks: &[SwTask],
    idx: &QuerySeedIndex,
    t_seqs: &[u8],
    t_offsets: &[u64],
    t_lengths: &[u32],
    mat32: &[i8; 32 * 32],
    gap_open: i32,
    gap_extend: i32,
    out: &mut [SwScoreResult],
) {
    assert_eq!(tasks.len(), out.len());
    if tasks.is_empty() {
        return;
    }
    unsafe {
        df_banded_sw_batch_dispatch(
            tasks.as_ptr(),
            tasks.len(),
            idx.q_seqs.as_ptr(),
            idx.q_bias.as_ptr(),
            idx.q_offsets.as_ptr(),
            idx.q_lengths.as_ptr(),
            t_seqs.as_ptr(),
            t_offsets.as_ptr(),
            t_lengths.as_ptr(),
            mat32.as_ptr(),
            gap_open,
            gap_extend,
            out.as_mut_ptr(),
        );
    }
}
