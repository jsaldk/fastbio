//! Opt-in dual CUDA 13 / CUDA 12 backend loaded exclusively via dlopen.
//! NEVER called when --device cpu (the default) is active, guaranteeing
//! zero CUDA library loads and 0 MiB VRAM in pure-CPU mode.

use crate::chem::ChemData;
use crate::ffi::{sort_hits_canonical, HbHit, HbParams};
use crate::pdb::SpatialGrid;
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_void};
use std::path::PathBuf;

extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
    fn dlclose(handle: *mut c_void) -> c_int;
}

const RTLD_NOW: c_int = 2;
const RTLD_LOCAL: c_int = 0;

#[repr(C)]
struct HbCudaBatch {
    n_structs: i32,
    total_atoms: i32,
    total_grid_atoms: i32,
    total_cells: i32,
    total_excl: i32,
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
    cell_sid: *const i32,
    params: HbParams,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct HbCudaHit {
    struct_id: i32,
    d_idx: i32,
    a_idx: i32,
    _pad: i32,
    da: f64,
    dha: f64,
    ha: f64,
    haaa: f64,
    daaa: f64,
}

type ProbeFn = unsafe extern "C" fn(*mut c_char, i32) -> i32;
type RunBatchFn = unsafe extern "C" fn(
    *const HbCudaBatch,
    *mut *mut HbCudaHit,
    *mut i64,
    *mut c_char,
    i32,
) -> i32;
type FreeHitsFn = unsafe extern "C" fn(*mut HbCudaHit);

pub struct GpuEngine {
    handle: *mut c_void,
    run_fn: RunBatchFn,
    free_fn: FreeHitsFn,
    pub desc: String,
}

impl Drop for GpuEngine {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { dlclose(self.handle) };
        }
    }
}

fn candidates() -> Vec<PathBuf> {
    if let Ok(p) = std::env::var("HBPLUS_FAST_CUDA_LIB") {
        return p
            .split(':')
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .collect();
    }
    let mut v = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            for base in [dir.join("../lib"), dir.join("lib"), dir.to_path_buf()] {
                v.push(base.join("libhbplus_fast_cuda.so"));
                v.push(base.join("libhbplus_fast_cuda_cu12.so"));
            }
        }
    }
    v
}

fn last_dlerror() -> String {
    unsafe {
        let e = dlerror();
        if e.is_null() {
            "unknown dlopen error".to_string()
        } else {
            CStr::from_ptr(e).to_string_lossy().into_owned()
        }
    }
}

pub struct PreparedItem<'a> {
    pub chem: &'a ChemData,
    pub grid: &'a SpatialGrid,
    pub excl_off: &'a [i32],
    pub excl_idx: &'a [i32],
}

impl GpuEngine {
    pub fn open() -> Result<Self, String> {
        if std::env::var("CUDA_VISIBLE_DEVICES")
            .map(|v| v.trim().is_empty() || v.trim() == "-1")
            .unwrap_or(false)
        {
            return Err("CUDA_VISIBLE_DEVICES hides all devices".to_string());
        }
        let mut errors = Vec::new();
        for path in candidates() {
            if !path.exists() {
                continue;
            }
            let c = CString::new(path.to_string_lossy().as_bytes())
                .map_err(|_| "invalid path for dlopen".to_string())?;
            let h = unsafe { dlopen(c.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
            if h.is_null() {
                errors.push(format!("{}: {}", path.display(), last_dlerror()));
                continue;
            }
            let probe = unsafe { dlsym(h, b"hbc_probe\0".as_ptr() as *const c_char) };
            let run = unsafe { dlsym(h, b"hbc_run_batch\0".as_ptr() as *const c_char) };
            let free_f = unsafe { dlsym(h, b"hbc_free_hits\0".as_ptr() as *const c_char) };
            if probe.is_null() || run.is_null() || free_f.is_null() {
                errors.push(format!("{}: missing CUDA ABI symbols", path.display()));
                unsafe { dlclose(h) };
                continue;
            }
            let probe: ProbeFn = unsafe { std::mem::transmute(probe) };
            let run_fn: RunBatchFn = unsafe { std::mem::transmute(run) };
            let free_fn: FreeHitsFn = unsafe { std::mem::transmute(free_f) };
            let mut buf = vec![0 as c_char; 512];
            let rc = unsafe { probe(buf.as_mut_ptr(), buf.len() as i32) };
            let desc = unsafe { CStr::from_ptr(buf.as_ptr()) }
                .to_string_lossy()
                .into_owned();
            if rc != 0 {
                errors.push(format!(
                    "{}: {}",
                    path.file_name().unwrap().to_string_lossy(),
                    desc
                ));
                unsafe { dlclose(h) };
                continue;
            }
            let lib = path.file_name().unwrap().to_string_lossy().into_owned();
            return Ok(GpuEngine {
                handle: h,
                run_fn,
                free_fn,
                desc: format!("{} via {}", desc, lib),
            });
        }
        if errors.is_empty() {
            Err("CUDA library (libhbplus_fast_cuda.so / _cu12.so) not found".to_string())
        } else {
            Err(errors.join("; "))
        }
    }

    pub fn eval_batch(
        &self,
        items: &[PreparedItem<'_>],
        params: &HbParams,
    ) -> Result<Vec<Vec<HbHit>>, String> {
        let ns = items.len();
        if ns == 0 {
            return Ok(Vec::new());
        }
        let tot_atoms: usize = items.iter().map(|it| it.chem.x.len()).sum();
        let tot_grid_atoms: usize = items.iter().map(|it| it.grid.orig_idx.len()).sum();
        let tot_cells: usize = items.iter().map(|it| it.grid.cell_start.len()).sum();
        let tot_excl: usize = items.iter().map(|it| it.excl_idx.len()).sum();
        if tot_atoms == 0 || tot_grid_atoms == 0 || tot_cells == 0 {
            return Ok(vec![Vec::new(); ns]);
        }

        let mut x = Vec::with_capacity(tot_atoms);
        let mut y = Vec::with_capacity(tot_atoms);
        let mut z = Vec::with_capacity(tot_atoms);
        let mut flags = Vec::with_capacity(tot_atoms);
        let mut hx = Vec::with_capacity(tot_atoms * 3);
        let mut hy = Vec::with_capacity(tot_atoms * 3);
        let mut hz = Vec::with_capacity(tot_atoms * 3);
        let mut aa0 = Vec::with_capacity(tot_atoms);
        let mut aa1 = Vec::with_capacity(tot_atoms);
        let mut excl_off = Vec::with_capacity(tot_atoms + 1);
        let mut excl_idx = Vec::with_capacity(tot_excl);
        let mut sxf = Vec::with_capacity(tot_grid_atoms);
        let mut syf = Vec::with_capacity(tot_grid_atoms);
        let mut szf = Vec::with_capacity(tot_grid_atoms);
        let mut orig_idx = Vec::with_capacity(tot_grid_atoms);
        let mut cell_start = Vec::with_capacity(tot_cells);
        let mut cell_end = Vec::with_capacity(tot_cells);
        let mut cell_nbrs = Vec::with_capacity(tot_cells * 14);
        let mut cell_nnbr = Vec::with_capacity(tot_cells);
        let mut cell_sid = Vec::with_capacity(tot_cells);

        let mut atom_bases = Vec::with_capacity(ns);
        let mut atom_off: i32 = 0;
        let mut grid_off: i32 = 0;
        let mut cell_off: i32 = 0;

        for (sid, it) in items.iter().enumerate() {
            atom_bases.push(atom_off);
            let na = it.chem.x.len();
            let ng = it.grid.orig_idx.len();
            let nc = it.grid.cell_start.len();
            x.extend_from_slice(&it.chem.x);
            y.extend_from_slice(&it.chem.y);
            z.extend_from_slice(&it.chem.z);
            flags.extend_from_slice(&it.chem.flags);
            hx.extend_from_slice(&it.chem.hx);
            hy.extend_from_slice(&it.chem.hy);
            hz.extend_from_slice(&it.chem.hz);
            for &a in &it.chem.aa0 {
                aa0.push(if a >= 0 { a + atom_off } else { -1 });
            }
            for &a in &it.chem.aa1 {
                aa1.push(if a >= 0 { a + atom_off } else { -1 });
            }
            let ebase = excl_idx.len() as i32;
            for i in 0..na {
                excl_off.push(ebase + it.excl_off[i]);
            }
            for &e in it.excl_idx {
                excl_idx.push(e + atom_off);
            }

            sxf.extend_from_slice(&it.grid.sxf);
            syf.extend_from_slice(&it.grid.syf);
            szf.extend_from_slice(&it.grid.szf);
            for &oi in &it.grid.orig_idx {
                orig_idx.push(oi + atom_off);
            }
            for c in 0..nc {
                cell_start.push(it.grid.cell_start[c] + grid_off);
                cell_end.push(it.grid.cell_end[c] + grid_off);
                let nn = it.grid.cell_nnbr[c];
                cell_nnbr.push(nn);
                cell_sid.push(sid as i32);
                for k in 0..14 {
                    let nb = it.grid.cell_nbrs[c * 14 + k];
                    cell_nbrs.push(if (k as i32) < nn { nb + cell_off } else { 0 });
                }
            }
            atom_off += na as i32;
            grid_off += ng as i32;
            cell_off += nc as i32;
        }
        excl_off.push(excl_idx.len() as i32);

        let batch = HbCudaBatch {
            n_structs: ns as i32,
            total_atoms: tot_atoms as i32,
            total_grid_atoms: tot_grid_atoms as i32,
            total_cells: tot_cells as i32,
            total_excl: excl_idx.len() as i32,
            x: x.as_ptr(),
            y: y.as_ptr(),
            z: z.as_ptr(),
            flags: flags.as_ptr(),
            hx: hx.as_ptr(),
            hy: hy.as_ptr(),
            hz: hz.as_ptr(),
            aa0: aa0.as_ptr(),
            aa1: aa1.as_ptr(),
            excl_off: excl_off.as_ptr(),
            excl_idx: if excl_idx.is_empty() {
                std::ptr::null()
            } else {
                excl_idx.as_ptr()
            },
            sxf: sxf.as_ptr(),
            syf: syf.as_ptr(),
            szf: szf.as_ptr(),
            orig_idx: orig_idx.as_ptr(),
            cell_start: cell_start.as_ptr(),
            cell_end: cell_end.as_ptr(),
            cell_nbrs: cell_nbrs.as_ptr(),
            cell_nnbr: cell_nnbr.as_ptr(),
            cell_sid: cell_sid.as_ptr(),
            params: *params,
        };

        let mut out_ptr: *mut HbCudaHit = std::ptr::null_mut();
        let mut out_cnt: i64 = 0;
        let mut err_buf = vec![0 as c_char; 512];
        let rc = unsafe {
            (self.run_fn)(
                &batch,
                &mut out_ptr,
                &mut out_cnt,
                err_buf.as_mut_ptr(),
                err_buf.len() as i32,
            )
        };
        if rc != 0 {
            let msg = unsafe { CStr::from_ptr(err_buf.as_ptr()) }
                .to_string_lossy()
                .into_owned();
            return Err(format!("CUDA batch execution failed: {}", msg));
        }

        let mut results: Vec<Vec<HbHit>> = vec![Vec::new(); ns];
        if out_cnt > 0 && !out_ptr.is_null() {
            let slice = unsafe { std::slice::from_raw_parts(out_ptr, out_cnt as usize) };
            for ch in slice {
                let sid = ch.struct_id as usize;
                let base = atom_bases[sid];
                results[sid].push(HbHit {
                    d_idx: ch.d_idx - base,
                    a_idx: ch.a_idx - base,
                    da: ch.da,
                    dha: ch.dha,
                    ha: ch.ha,
                    haaa: ch.haaa,
                    daaa: ch.daaa,
                });
            }
            unsafe { (self.free_fn)(out_ptr) };
        }
        for v in &mut results {
            sort_hits_canonical(v);
        }
        Ok(results)
    }
}
