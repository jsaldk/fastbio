//! Opt-in dual CUDA 13 / CUDA 12 backend loaded exclusively via dlopen.
//! NEVER called when --device cpu (the default) is active, guaranteeing
//! zero CUDA/NVIDIA shared-library loads and 0 MiB VRAM in pure-CPU mode.

use crate::ffi::{MsmsArcGeom, MsmsExposedArc, MsmsProbeGeom};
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
pub struct MsmsCudaSdfArgs {
    pub n_atoms: i32,
    pub n_nbr_idx: i32,
    pub ax: *const f64,
    pub ay: *const f64,
    pub az: *const f64,
    pub ar: *const f64,
    pub ar_exp: *const f64,
    pub nbr_off: *const i32,
    pub nbr_idx: *const i32,

    pub rp: f64,

    pub n_probes: i32,
    pub n_probe_cells: i32,
    pub n_probe_idx: i32,
    pub probes: *const MsmsProbeGeom,
    pub probe_cell_off: *const i32,
    pub probe_cell_idx: *const i32,
    pub p_ox: f64,
    pub p_oy: f64,
    pub p_oz: f64,
    pub p_inv_cell: f64,
    pub p_nx: i32,
    pub p_ny: i32,
    pub p_nz: i32,

    pub n_arcs: i32,
    pub n_arc_cells: i32,
    pub n_arc_idx: i32,
    pub arcs: *const MsmsArcGeom,
    pub arc_cell_off: *const i32,
    pub arc_cell_idx: *const i32,
    pub a_ox: f64,
    pub a_oy: f64,
    pub a_oz: f64,
    pub a_inv_cell: f64,
    pub a_nx: i32,
    pub a_ny: i32,
    pub a_nz: i32,

    pub n_ea_cells: i32,
    pub n_ea_idx: i32,
    pub ea_cell_off: *const i32,
    pub ea_cell_idx: *const i32,
    pub e_ox: f64,
    pub e_oy: f64,
    pub e_oz: f64,
    pub e_inv_cell: f64,
    pub e_nx: i32,
    pub e_ny: i32,
    pub e_nz: i32,
}

type ProbeFn = unsafe extern "C" fn(*mut c_char, i32) -> i32;
type EvalPairsFn = unsafe extern "C" fn(
    i32,
    i32,
    i32,
    *const i32,
    *const i32,
    *const f64,
    *const f64,
    *const f64,
    *const f64,
    *const i32,
    *const i32,
    *mut *mut MsmsExposedArc,
    *mut i32,
    *mut c_char,
    i32,
) -> i32;
type FreeArcsFn = unsafe extern "C" fn(*mut MsmsExposedArc);
type EvalSdfFn = unsafe extern "C" fn(
    *const MsmsCudaSdfArgs,
    i32,
    *const f64,
    *const f64,
    *const f64,
    *mut f64,
    *mut c_char,
    i32,
) -> i32;
type ProjectVertsFn = unsafe extern "C" fn(
    *const MsmsCudaSdfArgs,
    i32,
    *const f64,
    *const f64,
    *const f64,
    f64,
    *mut f64,
    *mut f64,
    *mut f64,
    *mut f64,
    *mut f64,
    *mut f64,
    *mut i32,
    *mut i32,
    *mut c_char,
    i32,
) -> i32;

pub struct GpuEngine {
    handle: *mut c_void,
    eval_pairs_fn: EvalPairsFn,
    free_arcs_fn: FreeArcsFn,
    eval_sdf_fn: EvalSdfFn,
    project_verts_fn: ProjectVertsFn,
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
    if let Ok(p) = std::env::var("MSMS_FAST_CUDA_LIB") {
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
                v.push(base.join("libmsms_fast_cuda.so"));
                v.push(base.join("libmsms_fast_cuda_cu12.so"));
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
            let p_probe = unsafe { dlsym(h, b"msms_cuda_probe\0".as_ptr() as *const c_char) };
            let p_pairs = unsafe { dlsym(h, b"msms_cuda_eval_pairs\0".as_ptr() as *const c_char) };
            let p_free = unsafe { dlsym(h, b"msms_cuda_free_arcs\0".as_ptr() as *const c_char) };
            let p_sdf = unsafe { dlsym(h, b"msms_cuda_eval_sdf\0".as_ptr() as *const c_char) };
            let p_proj = unsafe { dlsym(h, b"msms_cuda_project_vertices\0".as_ptr() as *const c_char) };
            if p_probe.is_null() || p_pairs.is_null() || p_free.is_null() || p_sdf.is_null() || p_proj.is_null() {
                errors.push(format!("{}: missing CUDA ABI symbols", path.display()));
                unsafe { dlclose(h) };
                continue;
            }
            let probe: ProbeFn = unsafe { std::mem::transmute(p_probe) };
            let eval_pairs_fn: EvalPairsFn = unsafe { std::mem::transmute(p_pairs) };
            let free_arcs_fn: FreeArcsFn = unsafe { std::mem::transmute(p_free) };
            let eval_sdf_fn: EvalSdfFn = unsafe { std::mem::transmute(p_sdf) };
            let project_verts_fn: ProjectVertsFn = unsafe { std::mem::transmute(p_proj) };
            let mut buf = vec![0 as c_char; 512];
            let rc = unsafe { probe(buf.as_mut_ptr(), buf.len() as i32) };
            let msg = unsafe { CStr::from_ptr(buf.as_ptr()).to_string_lossy().into_owned() };
            if rc == 0 {
                return Ok(Self {
                    handle: h,
                    eval_pairs_fn,
                    free_arcs_fn,
                    eval_sdf_fn,
                    project_verts_fn,
                    desc: format!("{} ({})", msg, path.display()),
                });
            }
            errors.push(format!("{}: {}", path.display(), msg));
            unsafe { dlclose(h) };
        }
        if errors.is_empty() {
            Err("no CUDA library (libmsms_fast_cuda.so / libmsms_fast_cuda_cu12.so) found beside binary".to_string())
        } else {
            Err(errors.join("; "))
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn eval_pairs(
        &self,
        n_atoms: i32,
        n_pairs: i32,
        n_nbr_idx: i32,
        pair_i: &[i32],
        pair_j: &[i32],
        ax: &[f64],
        ay: &[f64],
        az: &[f64],
        ar_exp: &[f64],
        nbr_off: &[i32],
        nbr_idx: &[i32],
    ) -> Result<Vec<MsmsExposedArc>, String> {
        let mut err = vec![0 as c_char; 512];
        let mut ptr: *mut MsmsExposedArc = std::ptr::null_mut();
        let mut n_out: i32 = 0;
        let rc = unsafe {
            (self.eval_pairs_fn)(
                n_atoms,
                n_pairs,
                n_nbr_idx,
                pair_i.as_ptr(),
                pair_j.as_ptr(),
                ax.as_ptr(),
                ay.as_ptr(),
                az.as_ptr(),
                ar_exp.as_ptr(),
                nbr_off.as_ptr(),
                nbr_idx.as_ptr(),
                &mut ptr,
                &mut n_out,
                err.as_mut_ptr(),
                err.len() as i32,
            )
        };
        if rc != 0 {
            let msg = unsafe { CStr::from_ptr(err.as_ptr()).to_string_lossy().into_owned() };
            return Err(format!("CUDA eval_pairs failed: {}", msg));
        }
        let res = if !ptr.is_null() && n_out > 0 {
            let slice = unsafe { std::slice::from_raw_parts(ptr, n_out as usize) };
            let v = slice.to_vec();
            unsafe { (self.free_arcs_fn)(ptr) };
            v
        } else {
            if !ptr.is_null() {
                unsafe { (self.free_arcs_fn)(ptr) };
            }
            Vec::new()
        };
        Ok(res)
    }

    pub fn eval_sdf(
        &self,
        args: &MsmsCudaSdfArgs,
        qx: &[f64],
        qy: &[f64],
        qz: &[f64],
        out_phi: &mut [f64],
    ) -> Result<(), String> {
        let mut err = vec![0 as c_char; 512];
        let rc = unsafe {
            (self.eval_sdf_fn)(
                args as *const MsmsCudaSdfArgs,
                qx.len() as i32,
                qx.as_ptr(),
                qy.as_ptr(),
                qz.as_ptr(),
                out_phi.as_mut_ptr(),
                err.as_mut_ptr(),
                err.len() as i32,
            )
        };
        if rc != 0 {
            let msg = unsafe { CStr::from_ptr(err.as_ptr()).to_string_lossy().into_owned() };
            return Err(format!("CUDA eval_sdf failed: {}", msg));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn project_vertices(
        &self,
        args: &MsmsCudaSdfArgs,
        v0x: &[f64],
        v0y: &[f64],
        v0z: &[f64],
        max_disp: f64,
        out_vx: &mut [f64],
        out_vy: &mut [f64],
        out_vz: &mut [f64],
        out_nx: &mut [f64],
        out_ny: &mut [f64],
        out_nz: &mut [f64],
        out_type: &mut [i32],
        out_atom: &mut [i32],
    ) -> Result<(), String> {
        let mut err = vec![0 as c_char; 512];
        let rc = unsafe {
            (self.project_verts_fn)(
                args as *const MsmsCudaSdfArgs,
                v0x.len() as i32,
                v0x.as_ptr(),
                v0y.as_ptr(),
                v0z.as_ptr(),
                max_disp,
                out_vx.as_mut_ptr(),
                out_vy.as_mut_ptr(),
                out_vz.as_mut_ptr(),
                out_nx.as_mut_ptr(),
                out_ny.as_mut_ptr(),
                out_nz.as_mut_ptr(),
                out_type.as_mut_ptr(),
                out_atom.as_mut_ptr(),
                err.as_mut_ptr(),
                err.len() as i32,
            )
        };
        if rc != 0 {
            let msg = unsafe { CStr::from_ptr(err.as_ptr()).to_string_lossy().into_owned() };
            return Err(format!("CUDA project_vertices failed: {}", msg));
        }
        Ok(())
    }
}
