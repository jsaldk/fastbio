//! Safe Rust FFI over C11 spatial-grid SIMD engine (libhbcore.a) plus
//! lock-free atomic work-stealing thread orchestration.

use crate::chem::ChemData;
use crate::pdb::SpatialGrid;
use std::sync::atomic::{AtomicI32, AtomicUsize, Ordering};

pub const SIMD_AUTO: i32 = 0;
pub const SIMD_SCALAR: i32 = 1;
pub const SIMD_AVX2: i32 = 2;
pub const SIMD_AVX512: i32 = 3;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct HbHit {
    pub d_idx: i32,
    pub a_idx: i32,
    pub da: f64,
    pub dha: f64,
    pub ha: f64,
    pub haaa: f64,
    pub daaa: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct HbParams {
    pub d_max: f64,
    pub h_max: f64,
    pub dha_min: f64,
    pub haaa_min: f64,
    pub daaa_min: f64,
    pub nb_mode: i32,
}

#[repr(C)]
struct HbGridView {
    n_atoms: i32,
    n_cells: i32,
    x: *const f64,
    y: *const f64,
    z: *const f64,
    flags: *const u8,
    hx: *const f64,
    hy: *const f64,
    hz: *const f64,
    aa0: *const i32,
    aa1: *const i32,
    excl_off: *const i32,
    excl_idx: *const i32,
    sxf: *const f32,
    syf: *const f32,
    szf: *const f32,
    orig_idx: *const i32,
    cell_start: *const i32,
    cell_end: *const i32,
    cell_nbrs: *const i32,
    cell_nnbr: *const i32,
}

// Read-only pointers across scoped threads
unsafe impl Sync for HbGridView {}

#[repr(C)]
struct HbHitVec {
    data: *mut HbHit,
    len: i64,
    cap: i64,
}

extern "C" {
    fn hb_detect_simd() -> i32;
    fn hb_resolve_simd(requested: i32) -> i32;
    fn hb_eval_cells(
        g: *const HbGridView,
        p: *const HbParams,
        cell_lo: i32,
        cell_hi: i32,
        simd_mode: i32,
        out_vec: *mut HbHitVec,
    ) -> i32;
    fn hb_hitvec_free(v: *mut HbHitVec);
}

pub fn simd_name(mode: i32) -> &'static str {
    let resolved = unsafe { hb_resolve_simd(mode) };
    match resolved {
        SIMD_AVX512 => "avx512",
        SIMD_AVX2 => "avx2",
        _ => "scalar",
    }
}

pub fn detect_simd_name() -> &'static str {
    let best = unsafe { hb_detect_simd() };
    match best {
        SIMD_AVX512 => "avx512",
        SIMD_AVX2 => "avx2",
        _ => "scalar",
    }
}

pub fn eval_structure_cpu(
    chem: &ChemData,
    grid: &SpatialGrid,
    excl_off: &[i32],
    excl_idx: &[i32],
    params: &HbParams,
    simd_mode: i32,
    threads: usize,
) -> Result<Vec<HbHit>, String> {
    let n_cells = grid.cell_start.len();
    if n_cells == 0 {
        return Ok(Vec::new());
    }
    let view = HbGridView {
        n_atoms: chem.x.len() as i32,
        n_cells: n_cells as i32,
        x: chem.x.as_ptr(),
        y: chem.y.as_ptr(),
        z: chem.z.as_ptr(),
        flags: chem.flags.as_ptr(),
        hx: chem.hx.as_ptr(),
        hy: chem.hy.as_ptr(),
        hz: chem.hz.as_ptr(),
        aa0: chem.aa0.as_ptr(),
        aa1: chem.aa1.as_ptr(),
        excl_off: excl_off.as_ptr(),
        excl_idx: if excl_idx.is_empty() {
            std::ptr::null()
        } else {
            excl_idx.as_ptr()
        },
        sxf: grid.sxf.as_ptr(),
        syf: grid.syf.as_ptr(),
        szf: grid.szf.as_ptr(),
        orig_idx: grid.orig_idx.as_ptr(),
        cell_start: grid.cell_start.as_ptr(),
        cell_end: grid.cell_end.as_ptr(),
        cell_nbrs: grid.cell_nbrs.as_ptr(),
        cell_nnbr: grid.cell_nnbr.as_ptr(),
    };

    let n_threads = threads.max(1).min((n_cells / 64).max(1));
    if n_threads <= 1 {
        let mut hv = HbHitVec {
            data: std::ptr::null_mut(),
            len: 0,
            cap: 0,
        };
        let rc = unsafe { hb_eval_cells(&view, params, 0, n_cells as i32, simd_mode, &mut hv) };
        if rc != 0 {
            unsafe { hb_hitvec_free(&mut hv) };
            return Err("OOM in C11 contact evaluator".into());
        }
        let mut out = Vec::with_capacity(hv.len as usize);
        if hv.len > 0 && !hv.data.is_null() {
            let slice = unsafe { std::slice::from_raw_parts(hv.data, hv.len as usize) };
            out.extend_from_slice(slice);
        }
        unsafe { hb_hitvec_free(&mut hv) };
        sort_hits_canonical(&mut out);
        return Ok(out);
    }

    let chunk = (n_cells / (n_threads * 4)).clamp(16, 256);
    let next_cell = AtomicUsize::new(0);
    let err_flag = AtomicI32::new(0);
    let view_ref = &view;
    let params_ref = params;

    let mut per_thread: Vec<Vec<HbHit>> = vec![Vec::new(); n_threads];
    std::thread::scope(|s| {
        for slot in per_thread.iter_mut() {
            let next_ref = &next_cell;
            let err_ref = &err_flag;
            s.spawn(move || {
                let mut hv = HbHitVec {
                    data: std::ptr::null_mut(),
                    len: 0,
                    cap: 0,
                };
                loop {
                    if err_ref.load(Ordering::Relaxed) != 0 {
                        break;
                    }
                    let lo = next_ref.fetch_add(chunk, Ordering::Relaxed);
                    if lo >= n_cells {
                        break;
                    }
                    let hi = (lo + chunk).min(n_cells);
                    let rc = unsafe {
                        hb_eval_cells(
                            view_ref,
                            params_ref,
                            lo as i32,
                            hi as i32,
                            simd_mode,
                            &mut hv,
                        )
                    };
                    if rc != 0 {
                        err_ref.store(rc, Ordering::Relaxed);
                        break;
                    }
                }
                if err_ref.load(Ordering::Relaxed) == 0 && hv.len > 0 && !hv.data.is_null() {
                    let slice = unsafe { std::slice::from_raw_parts(hv.data, hv.len as usize) };
                    slot.extend_from_slice(slice);
                }
                unsafe { hb_hitvec_free(&mut hv) };
            });
        }
    });

    if err_flag.load(Ordering::Relaxed) != 0 {
        return Err("OOM in parallel C11 contact evaluator".into());
    }
    let total: usize = per_thread.iter().map(|v| v.len()).sum();
    let mut out = Vec::with_capacity(total);
    for v in per_thread {
        out.extend(v);
    }
    sort_hits_canonical(&mut out);
    Ok(out)
}

#[inline]
pub fn sort_hits_canonical(hits: &mut [HbHit]) {
    hits.sort_unstable_by_key(|h| {
        let lo = h.d_idx.min(h.a_idx);
        let hi = h.d_idx.max(h.a_idx);
        let dir = if h.d_idx < h.a_idx { 0u8 } else { 1u8 };
        (lo, hi, dir)
    });
}
