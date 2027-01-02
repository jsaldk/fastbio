use crate::cli::MclConfig;
use crate::matrix::CscMatrix;
use crate::simd::{
    extract_zero_group16_f32, extract_zero_group8_f32, extract_zero_partition_f32,
    inflate_norm_f32, scatter_add_f32, scatter_group16_f32, scatter_group8_f32, scatter_init_f32,
    simd_level, SIMD_AVX512,
};
use rayon::prelude::*;
use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::sync::Mutex;

const BLOCK_COLS: usize = 128;
const MIN_ENTRY_VAL: f32 = 1.0e-15;
const CHAOS_TOL: f64 = 1.0e-4;
const DEFAULT_CUT_SCALE: f32 = 0.002;

/// Cache-line aligned zeroed f32 buffer for grouped SIMD accumulators (kernels use unaligned loads/stores).
struct AlignedF32Buf {
    ptr: *mut f32,
    len: usize,
    layout: Layout,
}

unsafe impl Send for AlignedF32Buf {}

impl AlignedF32Buf {
    fn new_zeroed(len: usize) -> Self {
        let alloc_len = len.max(16);
        let layout = Layout::from_size_align(alloc_len * std::mem::size_of::<f32>(), 64).unwrap();
        let ptr = unsafe { alloc_zeroed(layout) as *mut f32 };
        if ptr.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        Self {
            ptr,
            len: alloc_len,
            layout,
        }
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [f32] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl Drop for AlignedF32Buf {
    fn drop(&mut self) {
        unsafe {
            dealloc(self.ptr as *mut u8, self.layout);
        }
    }
}

/// Persistent per-Rayon-worker scratch pool: allocates once per worker thread and reuses across
/// all MCL iterations (eliminating per-iteration OS page faults and reducing Peak RSS).
struct ScratchPool<T> {
    slots: Vec<Mutex<Option<T>>>,
}

impl<T: Send> ScratchPool<T> {
    fn new(num_threads: usize) -> Self {
        let count = num_threads.max(1);
        let mut slots = Vec::with_capacity(count);
        for _ in 0..count {
            slots.push(Mutex::new(None));
        }
        Self { slots }
    }

    #[inline]
    fn with_scratch<F, R>(&self, init: impl FnOnce() -> T, f: F) -> R
    where
        F: FnOnce(&mut T) -> R,
    {
        let tid = rayon::current_thread_index().unwrap_or(0) % self.slots.len();
        let mut guard = self.slots[tid].lock().unwrap();
        let sc = guard.get_or_insert_with(init);
        f(sc)
    }
}

struct SingleScratch {
    acc: Vec<f32>,
    touched: Vec<u32>,
    part_idx: Vec<u32>,
    part_val: Vec<f32>,
    tmp_r: Vec<u32>,
    tmp_v: Vec<f32>,
    sort_keys: Vec<u64>,
}

impl SingleScratch {
    fn new(n: usize) -> Self {
        Self {
            acc: vec![0.0f32; n],
            touched: vec![0u32; n + 1],
            part_idx: vec![0u32; n],
            part_val: vec![0.0f32; n],
            tmp_r: Vec::with_capacity(2048),
            tmp_v: Vec::with_capacity(2048),
            sort_keys: Vec::with_capacity(2048),
        }
    }
}

struct GroupScratch<const W: usize> {
    acc_w: AlignedF32Buf,
    touched: Vec<u32>,
    union_epoch: Vec<u32>,
    union_pos: Vec<u32>,
    epoch: u32,
    union_r: Vec<u32>,
    union_a: Vec<[f32; W]>,
    union_amax: Vec<f32>,
    union_order: Vec<u64>,
    lane_cap: usize,
    kept_idx: Vec<u32>,
    kept_val: Vec<f32>,
    pruned_idx: Vec<u32>,
    pruned_val: Vec<f32>,
    tmp_r: Vec<u32>,
    tmp_v: Vec<f32>,
    sort_keys: Vec<u64>,
}

impl<const W: usize> GroupScratch<W> {
    fn new(n: usize) -> Self {
        // Non-power-of-two lane stride avoids 4 KiB L1D cache-set aliasing across lanes.
        let init_cap = 2048 + 37;
        Self {
            acc_w: AlignedF32Buf::new_zeroed(n * W),
            touched: vec![0u32; n + 1],
            union_epoch: vec![0u32; n],
            union_pos: vec![0u32; n],
            epoch: 0,
            union_r: Vec::with_capacity(2048),
            union_a: Vec::with_capacity(2048),
            union_amax: Vec::with_capacity(2048),
            union_order: Vec::with_capacity(2048),
            lane_cap: init_cap,
            kept_idx: vec![0u32; W * init_cap],
            kept_val: vec![0.0f32; W * init_cap],
            pruned_idx: vec![0u32; W * init_cap],
            pruned_val: vec![0.0f32; W * init_cap],
            tmp_r: Vec::with_capacity(2048),
            tmp_v: Vec::with_capacity(2048),
            sort_keys: Vec::with_capacity(2048),
        }
    }

    #[inline]
    fn ensure_lane_cap(&mut self, needed: usize) -> usize {
        if needed > self.lane_cap {
            let new_cap = needed.next_power_of_two().max(2048) + 37;
            self.lane_cap = new_cap;
            self.kept_idx.resize(W * new_cap, 0);
            self.kept_val.resize(W * new_cap, 0.0);
            self.pruned_idx.resize(W * new_cap, 0);
            self.pruned_val.resize(W * new_cap, 0.0);
        }
        self.lane_cap
    }
}

struct BucketScratch {
    singletons: Vec<u32>,
    counts: Vec<usize>,
    dom: Vec<u32>,
    offsets: Vec<usize>,
    ordered: Vec<u32>,
}

impl BucketScratch {
    fn new(n: usize) -> Self {
        Self {
            singletons: Vec::with_capacity(n),
            counts: vec![0usize; n],
            dom: vec![0u32; n],
            offsets: vec![0usize; n],
            ordered: Vec::with_capacity(n),
        }
    }
}

struct SingletonScratch {
    part_idx: Vec<u32>,
    part_val: Vec<f32>,
    tmp_r: Vec<u32>,
    tmp_v: Vec<f32>,
    sort_keys: Vec<u64>,
}

impl SingletonScratch {
    fn new() -> Self {
        Self {
            part_idx: Vec::with_capacity(256),
            part_val: Vec::with_capacity(256),
            tmp_r: Vec::with_capacity(256),
            tmp_v: Vec::with_capacity(256),
            sort_keys: Vec::with_capacity(256),
        }
    }
}

#[derive(Clone, Copy)]
enum ChunkCols {
    Range(usize, usize),
    Ordered(usize, usize),
    Singletons(usize, usize),
}

struct ColChunkOut {
    cols: ChunkCols,
    col_lens: Vec<u32>,
    row_idx: Vec<u32>,
    vals: Vec<f32>,
    max_chaos: f64,
    active_cols: usize,
}

#[derive(Debug, Clone)]
pub struct MclStats {
    pub iterations: usize,
    pub final_chaos: f64,
}

/// Pack `(val_desc, row_asc)` into a single sortable `u64` key (valid for all non-negative finite f32).
#[inline]
fn pack_desc_key(row: u32, val: f32) -> u64 {
    (((!val.to_bits()) as u64) << 32) | (row as u64)
}

#[inline]
fn unpack_desc_key(key: u64) -> (u32, f32) {
    let row = key as u32;
    let val = f32::from_bits(!((key >> 32) as u32));
    (row, val)
}

/// Prune from `kept` (>= thresh) and `pruned` (< thresh) slices, SIMD inflate+normalize FIRST,
/// drop post-inflation dead tail (< post_cut), and sort surviving entries by value descending
/// using fast single-word u64 integer keys!
#[inline]
#[allow(clippy::too_many_arguments)]
fn prune_inflate_from_split(
    tmp_r: &mut Vec<u32>,
    tmp_v: &mut Vec<f32>,
    sort_keys: &mut Vec<u64>,
    kept_r: &[u32],
    kept_v: &[f32],
    kept_mass: f64,
    pruned_r: &[u32],
    pruned_v: &[f32],
    select_num: usize,
    recover_num: usize,
    pct_frac: f64,
    base_cut: f32,
    infl: f32,
    out_rows: &mut Vec<u32>,
    out_vals: &mut Vec<f32>,
) -> f64 {
    tmp_r.clear();
    tmp_v.clear();
    // Keep `r_slice` pointing directly at `kept_r` when no selection/recovery is needed.
    let mut use_kept_r = false;
    let front = kept_r.len();
    let tail = pruned_r.len();
    let m = front + tail;

    if kept_mass >= pct_frac {
        if front <= select_num {
            use_kept_r = true;
            tmp_v.extend_from_slice(kept_v);
        } else if select_num > 0 {
            sort_keys.clear();
            sort_keys.reserve(front);
            for i in 0..front {
                sort_keys.push(pack_desc_key(kept_r[i], kept_v[i]));
            }
            sort_keys.select_nth_unstable(select_num);
            tmp_r.reserve(select_num);
            tmp_v.reserve(select_num);
            for &key in &sort_keys[..select_num] {
                let (r, v) = unpack_desc_key(key);
                tmp_r.push(r);
                tmp_v.push(v);
            }
        }
    } else if m <= recover_num {
        tmp_r.reserve(m);
        tmp_v.reserve(m);
        tmp_r.extend_from_slice(kept_r);
        tmp_v.extend_from_slice(kept_v);
        tmp_r.extend_from_slice(pruned_r);
        tmp_v.extend_from_slice(pruned_v);
    } else if front == recover_num {
        // All kept entries fit. The first excluded index would be past the slice.
        use_kept_r = true;
        tmp_v.extend_from_slice(kept_v);
    } else if front > recover_num {
        if recover_num > 0 {
            sort_keys.clear();
            sort_keys.reserve(front);
            for i in 0..front {
                sort_keys.push(pack_desc_key(kept_r[i], kept_v[i]));
            }
            sort_keys.select_nth_unstable(recover_num);
            tmp_r.reserve(recover_num);
            tmp_v.reserve(recover_num);
            for &key in &sort_keys[..recover_num] {
                let (r, v) = unpack_desc_key(key);
                tmp_r.push(r);
                tmp_v.push(v);
            }
        }
    } else {
        let need = recover_num - front;
        tmp_r.reserve(recover_num);
        tmp_v.reserve(recover_num);
        tmp_r.extend_from_slice(kept_r);
        tmp_v.extend_from_slice(kept_v);
        if need < tail {
            sort_keys.clear();
            sort_keys.reserve(tail);
            for i in 0..tail {
                sort_keys.push(pack_desc_key(pruned_r[i], pruned_v[i]));
            }
            sort_keys.select_nth_unstable(need);
            for &key in &sort_keys[..need] {
                let (r, v) = unpack_desc_key(key);
                tmp_r.push(r);
                tmp_v.push(v);
            }
        } else {
            tmp_r.extend_from_slice(pruned_r);
            tmp_v.extend_from_slice(pruned_v);
        }
    }

    if tmp_v.is_empty() {
        return 0.0;
    }

    // Inflate & normalize BEFORE sorting so dead post-inflation entries can be filtered out
    // before sorting (cuts iter-1/iter-2 sort size significantly).
    // Fast inline path for short columns (avoids FFI + SIMD dispatch overhead on the common case).
    let (sum_sq, max_v) = if tmp_v.len() < 8 && infl == 2.0f32 {
        let mut sum = 0.0f64;
        for v in tmp_v.iter_mut() {
            let sq = (*v) * (*v);
            *v = sq;
            sum += sq as f64;
        }
        if sum <= 0.0 {
            let u = (1.0 / tmp_v.len() as f64) as f32;
            tmp_v.fill(u);
            ((tmp_v.len() as f64) * (u as f64) * (u as f64), u)
        } else {
            let inv = (1.0 / sum) as f32;
            let mut ssq = 0.0f64;
            let mut mx = 0.0f32;
            for v in tmp_v.iter_mut() {
                let nv = (*v) * inv;
                *v = nv;
                ssq += (nv as f64) * (nv as f64);
                if nv > mx {
                    mx = nv;
                }
            }
            (ssq, mx)
        }
    } else {
        inflate_norm_f32(tmp_v, infl)
    };
    let post_cut = if base_cut > 0.0 {
        MIN_ENTRY_VAL.max(base_cut.min(max_v * 1.0e-3))
    } else {
        MIN_ENTRY_VAL
    };

    let r_src = if use_kept_r { kept_r } else { tmp_r.as_slice() };
    sort_keys.clear();
    sort_keys.reserve(tmp_v.len());
    for (&r, &v) in r_src.iter().zip(tmp_v.iter()) {
        if v >= post_cut {
            sort_keys.push(pack_desc_key(r, v));
        }
    }
    if sort_keys.is_empty() {
        // Keep maximum entry if everything fell below post_cut.
        let mut best_i = 0usize;
        for i in 1..tmp_v.len() {
            if tmp_v[i] > tmp_v[best_i] {
                best_i = i;
            }
        }
        out_rows.push(r_src[best_i]);
        out_vals.push(1.0);
        return 0.0;
    }

    if sort_keys.len() <= 24 {
        for i in 1..sort_keys.len() {
            let key = sort_keys[i];
            let mut j = i;
            while j > 0 && sort_keys[j - 1] > key {
                sort_keys[j] = sort_keys[j - 1];
                j -= 1;
            }
            sort_keys[j] = key;
        }
    } else {
        sort_keys.sort_unstable();
    }

    out_rows.reserve(sort_keys.len());
    out_vals.reserve(sort_keys.len());
    for &key in sort_keys.iter() {
        let (r, v) = unpack_desc_key(key);
        out_rows.push(r);
        out_vals.push(v);
    }

    let chaos = (max_v as f64) - sum_sq;
    if chaos > 0.0 {
        chaos
    } else {
        0.0
    }
}

/// Process a batch of W-column groups (W=8 for AVX2/scalar, W=16 for AVX-512)
/// using community-grouped union SpGEMM + value-descending early-exit + aligned SIMD FMA.
#[allow(clippy::too_many_arguments)]
fn process_grouped_chunk<const W: usize>(
    m: &CscMatrix,
    col_ids: &[u32],
    ordered_offset: usize,
    thresh: f32,
    base_cut: f32,
    select_num: usize,
    recover_num: usize,
    pct_frac: f64,
    infl: f32,
    scratch: &mut GroupScratch<W>,
) -> ColChunkOut {
    let n_cols = col_ids.len();
    let mut col_lens = Vec::with_capacity(n_cols);
    let mut out_rows = Vec::with_capacity(n_cols * 16);
    let mut out_vals = Vec::with_capacity(n_cols * 16);
    let mut max_chaos = 0.0f64;
    let mut active_cols = 0usize;

    let mut pos = 0usize;
    while pos < n_cols {
        let g_len = (n_cols - pos).min(W);
        let group = &col_ids[pos..pos + g_len];
        pos += g_len;

        let group_cut = if base_cut > 0.0 {
            let mut min_lane_peak = f32::INFINITY;
            for &col_u32 in group {
                let (cr, cv) = m.col(col_u32 as usize);
                if !cr.is_empty() {
                    let (_, nv0) = m.col(cr[0] as usize);
                    let pk = if !nv0.is_empty() { cv[0] * nv0[0] } else { 0.0 };
                    if pk < min_lane_peak {
                        min_lane_peak = pk;
                    }
                }
            }
            if min_lane_peak.is_finite() {
                base_cut.min(min_lane_peak * 1.0e-3)
            } else {
                0.0
            }
        } else {
            0.0
        };

        scratch.epoch = scratch.epoch.wrapping_add(1);
        if scratch.epoch == 0 {
            scratch.union_epoch.fill(0);
            scratch.epoch = 1;
        }
        let ep = scratch.epoch;
        scratch.union_r.clear();
        scratch.union_a.clear();
        scratch.union_amax.clear();

        for (lane, &col_u32) in group.iter().enumerate() {
            let (cr, cv) = m.col(col_u32 as usize);
            for (&r, &a) in cr.iter().zip(cv.iter()) {
                if group_cut > 0.0 && a < group_cut {
                    break;
                }
                let ru = r as usize;
                let (_, nv) = m.col(ru);
                if nv.is_empty() {
                    continue;
                }
                if group_cut > 0.0 && a * nv[0] < group_cut {
                    continue;
                }
                if scratch.union_epoch[ru] != ep {
                    scratch.union_epoch[ru] = ep;
                    let slot = scratch.union_r.len();
                    scratch.union_pos[ru] = slot as u32;
                    scratch.union_r.push(r);
                    let mut arr = [0.0f32; W];
                    arr[lane] = a;
                    scratch.union_a.push(arr);
                    scratch.union_amax.push(a);
                } else {
                    let slot = scratch.union_pos[ru] as usize;
                    scratch.union_a[slot][lane] = a;
                    if a > scratch.union_amax[slot] {
                        scratch.union_amax[slot] = a;
                    }
                }
            }
        }

        let u_len = scratch.union_r.len();
        scratch.union_order.clear();
        scratch.union_order.reserve(u_len);
        for slot in 0..u_len {
            scratch
                .union_order
                .push(((scratch.union_r[slot] as u64) << 32) | (slot as u64));
        }
        scratch.union_order.sort_unstable();

        let mut nt = 0usize;
        let acc_slice = scratch.acc_w.as_mut_slice();
        for &packed in &scratch.union_order {
            let r = (packed >> 32) as usize;
            let slot = packed as u32 as usize;
            let (nr, nv) = m.col(r);
            if nr.is_empty() {
                continue;
            }
            let eff_len = if group_cut > 0.0 {
                let a_max = scratch.union_amax[slot];
                let min_b = group_cut / a_max;
                if nv[0] < min_b {
                    continue;
                }
                if *nv.last().unwrap() >= min_b {
                    nv.len()
                } else {
                    nv.partition_point(|&v| v >= min_b)
                }
            } else {
                nv.len()
            };
            if eff_len == 0 {
                continue;
            }

            if W == 8 {
                let a8: &[f32; 8] = unsafe { &*(scratch.union_a[slot].as_ptr() as *const [f32; 8]) };
                scatter_group8_f32(
                    acc_slice,
                    &mut scratch.touched,
                    &mut nt,
                    &nr[..eff_len],
                    &nv[..eff_len],
                    a8,
                );
            } else {
                let a16: &[f32; 16] =
                    unsafe { &*(scratch.union_a[slot].as_ptr() as *const [f32; 16]) };
                scatter_group16_f32(
                    acc_slice,
                    &mut scratch.touched,
                    &mut nt,
                    &nr[..eff_len],
                    &nv[..eff_len],
                    a16,
                );
            }
        }

        let lane_cap = scratch.ensure_lane_cap(nt);
        let mut kept_cnt = [0usize; W];
        let mut kept_mass = [0.0f64; W];
        let mut pruned_cnt = [0usize; W];

        if W == 8 {
            let kc = unsafe { &mut *(kept_cnt.as_mut_ptr() as *mut [usize; 8]) };
            let km = unsafe { &mut *(kept_mass.as_mut_ptr() as *mut [f64; 8]) };
            let pc = unsafe { &mut *(pruned_cnt.as_mut_ptr() as *mut [usize; 8]) };
            extract_zero_group8_f32(
                scratch.acc_w.as_mut_slice(),
                &scratch.touched[..nt],
                thresh,
                pct_frac,
                lane_cap,
                &mut scratch.kept_idx,
                &mut scratch.kept_val,
                kc,
                km,
                &mut scratch.pruned_idx,
                &mut scratch.pruned_val,
                pc,
            );
        } else {
            let kc = unsafe { &mut *(kept_cnt.as_mut_ptr() as *mut [usize; 16]) };
            let km = unsafe { &mut *(kept_mass.as_mut_ptr() as *mut [f64; 16]) };
            let pc = unsafe { &mut *(pruned_cnt.as_mut_ptr() as *mut [usize; 16]) };
            extract_zero_group16_f32(
                scratch.acc_w.as_mut_slice(),
                &scratch.touched[..nt],
                thresh,
                pct_frac,
                lane_cap,
                &mut scratch.kept_idx,
                &mut scratch.kept_val,
                kc,
                km,
                &mut scratch.pruned_idx,
                &mut scratch.pruned_val,
                pc,
            );
        }

        for (lane, &col_u32) in group.iter().enumerate() {
            let start_len = out_rows.len();
            let base_k = lane * lane_cap;
            let klen = kept_cnt[lane];
            let plen = pruned_cnt[lane];

            if klen + plen == 0 {
                out_rows.push(col_u32);
                out_vals.push(1.0);
                col_lens.push(1);
                continue;
            }

            let ch = prune_inflate_from_split(
                &mut scratch.tmp_r,
                &mut scratch.tmp_v,
                &mut scratch.sort_keys,
                &scratch.kept_idx[base_k..base_k + klen],
                &scratch.kept_val[base_k..base_k + klen],
                kept_mass[lane],
                &scratch.pruned_idx[base_k..base_k + plen],
                &scratch.pruned_val[base_k..base_k + plen],
                select_num,
                recover_num,
                pct_frac,
                base_cut,
                infl,
                &mut out_rows,
                &mut out_vals,
            );
            if ch > max_chaos {
                max_chaos = ch;
            }
            if ch > CHAOS_TOL {
                active_cols += 1;
            }
            let written = out_rows.len() - start_len;
            if written == 0 {
                out_rows.push(col_u32);
                out_vals.push(1.0);
                col_lens.push(1);
            } else {
                col_lens.push(written as u32);
            }
        }
    }

    ColChunkOut {
        cols: ChunkCols::Ordered(ordered_offset, n_cols),
        col_lens,
        row_idx: out_rows,
        vals: out_vals,
        max_chaos,
        active_cols,
    }
}

/// Fast single-column block processor for iter 1, late/sparse iterations, or tiny graphs.
#[allow(clippy::too_many_arguments)]
fn process_single_block(
    m: &CscMatrix,
    col_start: usize,
    col_end: usize,
    thresh: f32,
    base_cut: f32,
    select_num: usize,
    recover_num: usize,
    pct_frac: f64,
    infl: f32,
    scratch: &mut SingleScratch,
) -> ColChunkOut {
    let n_cols = col_end - col_start;
    let mut col_lens = Vec::with_capacity(n_cols);
    let mut out_rows = Vec::with_capacity(n_cols * 4);
    let mut out_vals = Vec::with_capacity(n_cols * 4);
    let mut max_chaos = 0.0f64;
    let mut active_cols = 0usize;

    for j in col_start..col_end {
        let (col_r, col_v) = m.col(j);
        let start_len = out_rows.len();

        if col_r.is_empty() {
            out_rows.push(j as u32);
            out_vals.push(1.0);
            col_lens.push(1);
            continue;
        }

        if col_r.len() == 1 {
            let r0 = col_r[0] as usize;
            let (nr, nv) = m.col(r0);
            if nr.len() == 1 {
                out_rows.push(nr[0]);
                out_vals.push(1.0);
                col_lens.push(1);
                continue;
            }
            if !nr.is_empty() {
                let mut front = 0usize;
                let mut back = nr.len();
                let mut mass = 0.0f64;
                for (&r, &v) in nr.iter().zip(nv.iter()) {
                    if v >= thresh {
                        scratch.part_idx[front] = r;
                        scratch.part_val[front] = v;
                        front += 1;
                        mass += v as f64;
                    } else {
                        back -= 1;
                        scratch.part_idx[back] = r;
                        scratch.part_val[back] = v;
                    }
                }
                let ch = prune_inflate_from_split(
                    &mut scratch.tmp_r,
                    &mut scratch.tmp_v,
                    &mut scratch.sort_keys,
                    &scratch.part_idx[..front],
                    &scratch.part_val[..front],
                    mass,
                    &scratch.part_idx[front..nr.len()],
                    &scratch.part_val[front..nr.len()],
                    select_num,
                    recover_num,
                    pct_frac,
                    base_cut,
                    infl,
                    &mut out_rows,
                    &mut out_vals,
                );
                if ch > max_chaos {
                    max_chaos = ch;
                }
                if ch > CHAOS_TOL {
                    active_cols += 1;
                }
                col_lens.push((out_rows.len() - start_len) as u32);
                continue;
            }
        }

        let col_cut = if base_cut > 0.0 {
            let (_, nv0) = m.col(col_r[0] as usize);
            let pk = if !nv0.is_empty() { col_v[0] * nv0[0] } else { 0.0 };
            base_cut.min(pk * 1.0e-3)
        } else {
            0.0
        };

        let mut nt = 0usize;
        for (&r, &a) in col_r.iter().zip(col_v.iter()) {
            if col_cut > 0.0 && a < col_cut {
                break;
            }
            let (nr, nv) = m.col(r as usize);
            if nr.is_empty() {
                continue;
            }
            let eff_len = if col_cut > 0.0 {
                let min_b = col_cut / a;
                if nv[0] < min_b {
                    continue;
                }
                if *nv.last().unwrap() >= min_b {
                    nv.len()
                } else {
                    nv.partition_point(|&v| v >= min_b)
                }
            } else {
                nv.len()
            };
            if eff_len == 0 {
                continue;
            }
            if nt == 0 {
                nt = scatter_init_f32(
                    &mut scratch.acc,
                    &mut scratch.touched,
                    &nr[..eff_len],
                    &nv[..eff_len],
                    a,
                );
            } else {
                scatter_add_f32(
                    &mut scratch.acc,
                    &mut scratch.touched,
                    &mut nt,
                    &nr[..eff_len],
                    &nv[..eff_len],
                    a,
                );
            }
        }

        if nt == 0 {
            out_rows.push(j as u32);
            out_vals.push(1.0);
            col_lens.push(1);
            continue;
        }

        let (front, pruned_len, kept_mass) = extract_zero_partition_f32(
            &mut scratch.acc,
            &scratch.touched[..nt],
            thresh,
            pct_frac,
            &mut scratch.part_idx,
            &mut scratch.part_val,
        );

        let ch = prune_inflate_from_split(
            &mut scratch.tmp_r,
            &mut scratch.tmp_v,
            &mut scratch.sort_keys,
            &scratch.part_idx[..front],
            &scratch.part_val[..front],
            kept_mass,
            &scratch.part_idx[front..front + pruned_len],
            &scratch.part_val[front..front + pruned_len],
            select_num,
            recover_num,
            pct_frac,
            base_cut,
            infl,
            &mut out_rows,
            &mut out_vals,
        );
        if ch > max_chaos {
            max_chaos = ch;
        }
        if ch > CHAOS_TOL {
            active_cols += 1;
        }
        let written = out_rows.len() - start_len;
        if written == 0 {
            out_rows.push(j as u32);
            out_vals.push(1.0);
            col_lens.push(1);
        } else {
            col_lens.push(written as u32);
        }
    }

    ColChunkOut {
        cols: ChunkCols::Range(col_start, col_end),
        col_lens,
        row_idx: out_rows,
        vals: out_vals,
        max_chaos,
        active_cols,
    }
}

fn partition_and_bucket_columns(
    m: &CscMatrix,
    prefer_off_diag: bool,
    bs: &mut BucketScratch,
) {
    let n = m.n;
    bs.singletons.clear();
    bs.counts.fill(0);

    for j in 0..n {
        let (cr, _) = m.col(j);
        if cr.len() <= 1 {
            bs.singletons.push(j as u32);
            continue;
        }
        let mut key = cr[0];
        if prefer_off_diag && key as usize == j && cr.len() > 1 {
            key = cr[1];
        }
        bs.dom[j] = key;
        bs.counts[key as usize] += 1;
    }

    let n_multi = n - bs.singletons.len();
    let mut acc = 0usize;
    for i in 0..n {
        bs.offsets[i] = acc;
        acc += bs.counts[i];
    }

    bs.ordered.resize(n_multi, 0);
    for j in 0..n {
        let len = m.col_ptr[j + 1] - m.col_ptr[j];
        if len > 1 {
            let b = bs.dom[j] as usize;
            bs.ordered[bs.offsets[b]] = j as u32;
            bs.offsets[b] += 1;
        }
    }
}

#[inline]
fn for_each_chunk_col(cols: ChunkCols, ordered: &[u32], singletons: &[u32], mut f: impl FnMut(usize)) {
    match cols {
        ChunkCols::Range(s, e) => {
            for c in s..e {
                f(c);
            }
        }
        ChunkCols::Ordered(off, len) => {
            for &c in &ordered[off..off + len] {
                f(c as usize);
            }
        }
        ChunkCols::Singletons(off, len) => {
            for &c in &singletons[off..off + len] {
                f(c as usize);
            }
        }
    }
}

/// Parallel CSC assembly from disjoint column chunks with zero-init elimination.
fn assemble_from_chunks(
    n: usize,
    chunks: Vec<ColChunkOut>,
    ordered: &[u32],
    singletons: &[u32],
    parallel: bool,
) -> CscMatrix {
    let mut col_len = vec![0u32; n];
    for ch in &chunks {
        let mut idx = 0usize;
        for_each_chunk_col(ch.cols, ordered, singletons, |c| {
            col_len[c] = ch.col_lens[idx];
            idx += 1;
        });
    }

    let mut col_ptr = vec![0usize; n + 1];
    for j in 0..n {
        col_ptr[j + 1] = col_ptr[j] + col_len[j] as usize;
    }
    let total_nnz = col_ptr[n];
    let mut row_idx: Vec<u32> = Vec::with_capacity(total_nnz);
    let mut vals: Vec<f32> = Vec::with_capacity(total_nnz);
    unsafe {
        row_idx.set_len(total_nnz);
        vals.set_len(total_nnz);
    }

    if parallel && total_nnz > 32_768 && chunks.len() > 1 {
        let r_base = row_idx.as_mut_ptr() as usize;
        let v_base = vals.as_mut_ptr() as usize;
        // Every column `c` belongs to exactly one chunk -> disjoint destination ranges.
        chunks.par_iter().for_each(|ch| {
            let mut src = 0usize;
            let mut idx = 0usize;
            for_each_chunk_col(ch.cols, ordered, singletons, |c| {
                let l = ch.col_lens[idx] as usize;
                idx += 1;
                let dst = col_ptr[c];
                if l > 0 {
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            ch.row_idx.as_ptr().add(src),
                            (r_base as *mut u32).add(dst),
                            l,
                        );
                        std::ptr::copy_nonoverlapping(
                            ch.vals.as_ptr().add(src),
                            (v_base as *mut f32).add(dst),
                            l,
                        );
                    }
                    src += l;
                }
            });
        });
    } else {
        for ch in &chunks {
            let mut src = 0usize;
            let mut idx = 0usize;
            for_each_chunk_col(ch.cols, ordered, singletons, |c| {
                let l = ch.col_lens[idx] as usize;
                idx += 1;
                let dst = col_ptr[c];
                row_idx[dst..dst + l].copy_from_slice(&ch.row_idx[src..src + l]);
                vals[dst..dst + l].copy_from_slice(&ch.vals[src..src + l]);
                src += l;
            });
        }
    }

    CscMatrix {
        n,
        col_ptr,
        row_idx,
        vals,
    }
}

/// Parallel sort of every column of `m` by value descending (tie-break by row_idx ascending).
fn sort_columns_val_desc(m: &mut CscMatrix, parallel: bool) {
    let n = m.n;
    let r_base = m.row_idx.as_mut_ptr() as usize;
    let v_base = m.vals.as_mut_ptr() as usize;
    let ptr = &m.col_ptr;

    let sort_col = |j: usize, keys: &mut Vec<u64>| {
        let s = ptr[j];
        let e = ptr[j + 1];
        let len = e - s;
        if len <= 1 {
            return;
        }
        keys.clear();
        keys.reserve(len);
        unsafe {
            let rp = (r_base as *mut u32).add(s);
            let vp = (v_base as *mut f32).add(s);
            for k in 0..len {
                keys.push(pack_desc_key(*rp.add(k), *vp.add(k)));
            }
            keys.sort_unstable();
            for (k, &key) in keys.iter().enumerate() {
                let (r, v) = unpack_desc_key(key);
                *rp.add(k) = r;
                *vp.add(k) = v;
            }
        }
    };

    if parallel && n >= 1024 {
        (0..n)
            .into_par_iter()
            .for_each_init(|| Vec::<u64>::with_capacity(64), |keys, j| sort_col(j, keys));
    } else {
        let mut keys = Vec::with_capacity(64);
        for j in 0..n {
            sort_col(j, &mut keys);
        }
    }
}

fn sort_columns_row_asc(m: &mut CscMatrix, parallel: bool) {
    let n = m.n;
    let r_base = m.row_idx.as_mut_ptr() as usize;
    let v_base = m.vals.as_mut_ptr() as usize;
    let ptr = &m.col_ptr;

    let sort_col = |j: usize, pairs_buf: &mut Vec<(u32, f32)>| {
        let s = ptr[j];
        let e = ptr[j + 1];
        let len = e - s;
        if len <= 1 {
            return;
        }
        pairs_buf.clear();
        pairs_buf.reserve(len);
        unsafe {
            let rp = (r_base as *mut u32).add(s);
            let vp = (v_base as *mut f32).add(s);
            for k in 0..len {
                pairs_buf.push((*rp.add(k), *vp.add(k)));
            }
            pairs_buf.sort_unstable_by_key(|&(r, _)| r);
            for (i, &(r, v)) in pairs_buf.iter().enumerate() {
                *rp.add(i) = r;
                *vp.add(i) = v;
            }
        }
    };

    if parallel && n >= 1024 {
        (0..n).into_par_iter().for_each_init(
            || Vec::<(u32, f32)>::with_capacity(64),
            |buf, j| sort_col(j, buf),
        );
    } else {
        let mut pairs_buf = Vec::with_capacity(64);
        for j in 0..n {
            sort_col(j, &mut pairs_buf);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn process_singletons(
    m: &CscMatrix,
    singletons: &[u32],
    offset: usize,
    thresh: f32,
    base_cut: f32,
    select_num: usize,
    recover_num: usize,
    pct_frac: f64,
    infl: f32,
    sc: &mut SingletonScratch,
) -> ColChunkOut {
    let mut col_lens = Vec::with_capacity(singletons.len());
    let mut out_rows = Vec::with_capacity(singletons.len());
    let mut out_vals = Vec::with_capacity(singletons.len());
    let mut max_chaos = 0.0f64;
    let mut active_cols = 0usize;

    for &j_u32 in singletons {
        let j = j_u32 as usize;
        let (cr, _) = m.col(j);
        let start_len = out_rows.len();
        if cr.is_empty() {
            out_rows.push(j_u32);
            out_vals.push(1.0);
            col_lens.push(1);
            continue;
        }
        let r0 = cr[0] as usize;
        let (nr, nv) = m.col(r0);
        if nr.len() == 1 {
            out_rows.push(nr[0]);
            out_vals.push(1.0);
            col_lens.push(1);
            continue;
        }
        if nr.is_empty() {
            out_rows.push(j_u32);
            out_vals.push(1.0);
            col_lens.push(1);
            continue;
        }
        sc.part_idx.resize(nr.len(), 0);
        sc.part_val.resize(nr.len(), 0.0);
        let mut front = 0usize;
        let mut back = nr.len();
        let mut mass = 0.0f64;
        for (&r, &v) in nr.iter().zip(nv.iter()) {
            if v >= thresh {
                sc.part_idx[front] = r;
                sc.part_val[front] = v;
                front += 1;
                mass += v as f64;
            } else {
                back -= 1;
                sc.part_idx[back] = r;
                sc.part_val[back] = v;
            }
        }
        let ch = prune_inflate_from_split(
            &mut sc.tmp_r,
            &mut sc.tmp_v,
            &mut sc.sort_keys,
            &sc.part_idx[..front],
            &sc.part_val[..front],
            mass,
            &sc.part_idx[front..nr.len()],
            &sc.part_val[front..nr.len()],
            select_num,
            recover_num,
            pct_frac,
            base_cut,
            infl,
            &mut out_rows,
            &mut out_vals,
        );
        if ch > max_chaos {
            max_chaos = ch;
        }
        if ch > CHAOS_TOL {
            active_cols += 1;
        }
        col_lens.push((out_rows.len() - start_len) as u32);
    }

    ColChunkOut {
        cols: ChunkCols::Singletons(offset, singletons.len()),
        col_lens,
        row_idx: out_rows,
        vals: out_vals,
        max_chaos,
        active_cols,
    }
}

#[allow(clippy::too_many_arguments)]
fn run_grouped_iter<const W: usize>(
    matrix: &CscMatrix,
    ordered_multi: &[u32],
    singletons: &[u32],
    use_parallel: bool,
    thresh: f32,
    base_cut: f32,
    select_num: usize,
    recover_num: usize,
    pct_frac: f64,
    infl: f32,
    pool: &ScratchPool<GroupScratch<W>>,
    singleton_pool: &ScratchPool<SingletonScratch>,
) -> Vec<ColChunkOut> {
    let chunk_cols = W * 8;
    let mut chunks: Vec<ColChunkOut> = if use_parallel {
        ordered_multi
            .par_chunks(chunk_cols)
            .enumerate()
            .map(|(ci, sl)| {
                let off = ci * chunk_cols;
                pool.with_scratch(
                    || GroupScratch::<W>::new(matrix.n),
                    |sc| {
                        process_grouped_chunk(
                            matrix,
                            sl,
                            off,
                            thresh,
                            base_cut,
                            select_num,
                            recover_num,
                            pct_frac,
                            infl,
                            sc,
                        )
                    },
                )
            })
            .collect()
    } else {
        pool.with_scratch(
            || GroupScratch::<W>::new(matrix.n),
            |sc| {
                ordered_multi
                    .chunks(chunk_cols)
                    .enumerate()
                    .map(|(ci, sl)| {
                        process_grouped_chunk(
                            matrix,
                            sl,
                            ci * chunk_cols,
                            thresh,
                            base_cut,
                            select_num,
                            recover_num,
                            pct_frac,
                            infl,
                            sc,
                        )
                    })
                    .collect()
            },
        )
    };

    if !singletons.is_empty() {
        if use_parallel && singletons.len() >= 1024 {
            let s_chunk = 512usize;
            let s_chunks: Vec<ColChunkOut> = singletons
                .par_chunks(s_chunk)
                .enumerate()
                .map(|(ci, sl)| {
                    singleton_pool.with_scratch(SingletonScratch::new, |sc| {
                        process_singletons(
                            matrix,
                            sl,
                            ci * s_chunk,
                            thresh,
                            base_cut,
                            select_num,
                            recover_num,
                            pct_frac,
                            infl,
                            sc,
                        )
                    })
                })
                .collect();
            chunks.extend(s_chunks);
        } else {
            let ch = singleton_pool.with_scratch(SingletonScratch::new, |sc| {
                process_singletons(
                    matrix,
                    singletons,
                    0,
                    thresh,
                    base_cut,
                    select_num,
                    recover_num,
                    pct_frac,
                    infl,
                    sc,
                )
            });
            chunks.push(ch);
        }
    }
    chunks
}

pub fn run_mcl(mut matrix: CscMatrix, cfg: &MclConfig) -> (CscMatrix, MclStats) {
    let n = matrix.n;
    if n == 0 {
        return (
            matrix,
            MclStats {
                iterations: 0,
                final_chaos: 0.0,
            },
        );
    }

    let use_parallel = cfg.threads > 1 && n >= 256;
    sort_columns_val_desc(&mut matrix, use_parallel);

    let thresh = cfg.effective_prune_thresh();
    let cut_scale: f32 = std::env::var("MCL_FAST_CUT_SCALE")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(DEFAULT_CUT_SCALE);
    let base_cut = (thresh * cut_scale).max(0.0);
    let select_num = cfg.select_num;
    let recover_num = cfg.recover_num;
    let pct_frac = (cfg.recover_pct as f64) * 0.01;
    let n_blocks = n.div_ceil(BLOCK_COLS);
    let use_w16 = simd_level() == SIMD_AVX512;

    let single_pool: ScratchPool<SingleScratch> = ScratchPool::new(cfg.threads);
    let singleton_pool: ScratchPool<SingletonScratch> = ScratchPool::new(cfg.threads);
    let group8_pool: ScratchPool<GroupScratch<8>> = ScratchPool::new(cfg.threads);
    let group16_pool: ScratchPool<GroupScratch<16>> = ScratchPool::new(cfg.threads);
    let mut bucket_scratch = BucketScratch::new(n);

    let mut final_chaos = 1.0f64;
    let mut iterations = 0usize;
    let mut consecutive_small = 0usize;

    for iter in 1..=cfg.max_iters {
        let in_nnz = matrix.nnz();
        let infl = if iter <= cfg.init_loop_len {
            cfg.init_inflation
        } else {
            cfg.inflation
        };

        // Use community-grouped SIMD SpGEMM for dense/mid iterations (iter >= 2 and avg deg >= 4).
        // On iter 1, input weights are un-inflated and sparse bridges scatter widely, so single-column
        // SpGEMM has much tighter cache footprint and lower Peak RSS.
        let use_grouped = iter >= 2 && n >= 64 && in_nnz >= n * 4;
        let iter_parallel = use_parallel && (in_nnz >= n + n / 5 || n > 100_000);

        let chunks: Vec<ColChunkOut> = if use_grouped {
            partition_and_bucket_columns(&matrix, iter == 1, &mut bucket_scratch);
            if use_w16 {
                run_grouped_iter::<16>(
                    &matrix,
                    &bucket_scratch.ordered,
                    &bucket_scratch.singletons,
                    iter_parallel,
                    thresh,
                    base_cut,
                    select_num,
                    recover_num,
                    pct_frac,
                    infl,
                    &group16_pool,
                    &singleton_pool,
                )
            } else {
                run_grouped_iter::<8>(
                    &matrix,
                    &bucket_scratch.ordered,
                    &bucket_scratch.singletons,
                    iter_parallel,
                    thresh,
                    base_cut,
                    select_num,
                    recover_num,
                    pct_frac,
                    infl,
                    &group8_pool,
                    &singleton_pool,
                )
            }
        } else if iter_parallel {
            (0..n_blocks)
                .into_par_iter()
                .map(|bi| {
                    single_pool.with_scratch(
                        || SingleScratch::new(n),
                        |sc| {
                            let cs = bi * BLOCK_COLS;
                            let ce = (cs + BLOCK_COLS).min(n);
                            process_single_block(
                                &matrix,
                                cs,
                                ce,
                                thresh,
                                base_cut,
                                select_num,
                                recover_num,
                                pct_frac,
                                infl,
                                sc,
                            )
                        },
                    )
                })
                .collect()
        } else {
            single_pool.with_scratch(
                || SingleScratch::new(n),
                |sc| {
                    (0..n_blocks)
                        .map(|bi| {
                            let cs = bi * BLOCK_COLS;
                            let ce = (cs + BLOCK_COLS).min(n);
                            process_single_block(
                                &matrix,
                                cs,
                                ce,
                                thresh,
                                base_cut,
                                select_num,
                                recover_num,
                                pct_frac,
                                infl,
                                sc,
                            )
                        })
                        .collect()
                },
            )
        };

        let mut max_chaos = 0.0f64;
        let mut active_cols = 0usize;
        for ch in &chunks {
            if ch.max_chaos > max_chaos {
                max_chaos = ch.max_chaos;
            }
            active_cols += ch.active_cols;
        }

        // Release old matrix buffers before allocating the next iteration's CSC arrays to cut Peak RSS.
        drop(matrix);
        matrix = assemble_from_chunks(
            n,
            chunks,
            &bucket_scratch.ordered,
            &bucket_scratch.singletons,
            iter_parallel,
        );
        iterations = iter;
        final_chaos = max_chaos;

        if !cfg.quiet && cfg.show_iterands && n <= 20 {
            eprintln!("^ {} iter chaos={:.6} nnz={}", iter, max_chaos, matrix.nnz());
        }

        if max_chaos < CHAOS_TOL {
            consecutive_small += 1;
            if consecutive_small >= 2 || max_chaos < 1.0e-6 {
                break;
            }
        } else {
            consecutive_small = 0;
        }

        if iter >= 200 && active_cols == 0 {
            break;
        }
    }

    sort_columns_row_asc(&mut matrix, use_parallel);

    (
        matrix,
        MclStats {
            iterations,
            final_chaos,
        },
    )
}
