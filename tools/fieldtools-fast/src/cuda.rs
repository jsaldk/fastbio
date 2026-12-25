//! Run-time loaded CUDA backend (`dlopen`; no link-time CUDA dependency).
//!
//! Tries `libfieldtools_cuda.so` (CUDA 13) then `libfieldtools_cuda_cu12.so` (CUDA 12), looking
//! in `$FIELDTOOLS_FAST_CUDA_DIR`, next to the executable, and in `../lib` relative to it.

use std::cell::Cell;
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::{Path, PathBuf};

use crate::kernel::{AtomRun, Precision};
use crate::simd::{RunSums, TargetGeom};
use crate::topology::Target;
use crate::trajectory::Trajectory;

extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}
const RTLD_NOW: c_int = 2;

/// C ABI version this binary expects (`FIELDTOOLS_CUDA_ABI` in `include/fieldtools_cuda.h`).
const ABI: c_int = 1;
pub const LIBS: [&str; 2] = ["libfieldtools_cuda.so", "libfieldtools_cuda_cu12.so"];

type FnAbi = unsafe extern "C" fn() -> c_int;
type FnErr = unsafe extern "C" fn() -> *const c_char;
type FnOpen = unsafe extern "C" fn(c_int, *mut c_char, c_int, *mut c_int, *mut usize) -> c_int;
type FnClose = unsafe extern "C" fn();
type FnBytes = unsafe extern "C" fn() -> usize;
type FnRunSums = unsafe extern "C" fn(
    i32,
    i32,
    *const *const f32,
    *const *const f32,
    *const *const f32,
    *const *const f64,
    *const *const f32,
    i32,
    *const i32,
    *const i32,
    *const i32,
    i32,
    *const u8,
    *const f64,
    i32,
    i32,
    *mut f64,
    *mut f64,
) -> c_int;

pub struct FieldGpu {
    err: FnErr,
    close: FnClose,
    dev_bytes: FnBytes,
    run_sums_fn: FnRunSums,
    pub name: String,
    pub sm_count: i32,
    pub total_mem: usize,
    pub lib: String,
    /// GPU time of the last `run_sums` call (uploads + kernels + downloads), ms.
    pub last_ms: Cell<f64>,
}

// The backend keeps one global device context; calls are serialised by the caller.
unsafe impl Send for FieldGpu {}

fn candidate_dirs() -> Vec<PathBuf> {
    let mut v = Vec::new();
    if let Ok(d) = std::env::var("FIELDTOOLS_FAST_CUDA_DIR") {
        v.push(PathBuf::from(d));
    }
    if let Ok(exe) = std::fs::read_link("/proc/self/exe") {
        if let Some(dir) = exe.parent() {
            v.push(dir.to_path_buf());
            v.push(dir.join("../lib"));
        }
    }
    v
}

unsafe fn sym<T: Copy>(h: *mut c_void, name: &str) -> Result<T, String> {
    let c = CString::new(name).unwrap();
    let p = dlsym(h, c.as_ptr());
    if p.is_null() {
        return Err(format!("symbol {name} missing"));
    }
    Ok(std::mem::transmute_copy::<*mut c_void, T>(&p))
}

impl FieldGpu {
    /// Load the first backend that opens `device`; on failure, the reason for each candidate.
    pub fn load(device: i32) -> Result<FieldGpu, String> {
        let mut why = Vec::new();
        for lib in LIBS {
            for dir in candidate_dirs() {
                let path = dir.join(lib);
                if !path.exists() {
                    continue;
                }
                match unsafe { Self::try_open(&path, device) } {
                    Ok(g) => return Ok(g),
                    Err(e) => why.push(format!("{}: {}", path.display(), e)),
                }
            }
        }
        if why.is_empty() {
            why.push("no libfieldtools_cuda*.so next to the executable, in ../lib or in $FIELDTOOLS_FAST_CUDA_DIR".into());
        }
        Err(why.join("; "))
    }

    unsafe fn try_open(path: &Path, device: i32) -> Result<FieldGpu, String> {
        let c = CString::new(path.to_string_lossy().as_bytes()).unwrap();
        let h = dlopen(c.as_ptr(), RTLD_NOW);
        if h.is_null() {
            let e = dlerror();
            return Err(if e.is_null() {
                "dlopen failed".to_string()
            } else {
                CStr::from_ptr(e).to_string_lossy().into_owned()
            });
        }
        let abi: FnAbi = sym(h, "ft_abi_version")?;
        if abi() != ABI {
            return Err(format!("ABI version {} != {ABI}", abi()));
        }
        let err: FnErr = sym(h, "ft_last_error")?;
        let open: FnOpen = sym(h, "ft_open")?;
        let close: FnClose = sym(h, "ft_close")?;
        let dev_bytes: FnBytes = sym(h, "ft_last_device_bytes")?;
        let run_sums_fn: FnRunSums = sym(h, "ft_run_sums")?;
        let mut name = vec![0 as c_char; 256];
        let mut sm = 0;
        let mut mem = 0usize;
        if open(device, name.as_mut_ptr(), 256, &mut sm, &mut mem) != 0 {
            return Err(CStr::from_ptr(err()).to_string_lossy().into_owned());
        }
        let name = CStr::from_ptr(name.as_ptr()).to_string_lossy().into_owned();
        Ok(FieldGpu {
            err,
            close,
            dev_bytes,
            run_sums_fn,
            name,
            sm_count: sm,
            total_mem: mem,
            lib: path.display().to_string(),
            last_ms: Cell::new(0.0),
        })
    }

    /// Device memory allocated by the last compute call (buffers only, not the CUDA context).
    pub fn last_device_bytes(&self) -> usize {
        unsafe { (self.dev_bytes)() }
    }

    fn last_error(&self) -> String {
        unsafe { CStr::from_ptr((self.err)()).to_string_lossy().into_owned() }
    }

    /// Raw sums for every (frame, run): result[f * runs.len() + r]. `runs` lists every target's
    /// runs in target order as `(target index, run)`; `geoms[f * n_targets + t]`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_sums(
        &self,
        traj: &Trajectory,
        frame_q: &[(&[f64], &[f32])],
        targets: &[Target],
        runs: &[(usize, AtomRun)],
        geoms: &[TargetGeom],
        calc_energy: bool,
        precision: Precision,
    ) -> Result<Vec<RunSums>, String> {
        let n_frames = traj.frames.len();
        let n_targets = targets.len();
        assert_eq!(frame_q.len(), n_frames);
        assert_eq!(geoms.len(), n_frames * n_targets);
        if n_frames == 0 || runs.is_empty() {
            return Ok(vec![(0.0, 0.0); n_frames * runs.len()]);
        }
        let xs: Vec<*const f32> = traj.frames.iter().map(|f| f.xs.as_ptr()).collect();
        let ys: Vec<*const f32> = traj.frames.iter().map(|f| f.ys.as_ptr()).collect();
        let zs: Vec<*const f32> = traj.frames.iter().map(|f| f.zs.as_ptr()).collect();
        let q64: Vec<*const f64> = frame_q.iter().map(|q| q.0.as_ptr()).collect();
        let q32: Vec<*const f32> = frame_q.iter().map(|q| q.1.as_ptr()).collect();
        let run_start: Vec<i32> = runs.iter().map(|(_, r)| r.start as i32).collect();
        let run_len: Vec<i32> = runs.iter().map(|(_, r)| (r.end - r.start) as i32).collect();
        let run_target: Vec<i32> = runs.iter().map(|(t, _)| *t as i32).collect();
        let tvec: Vec<u8> = targets.iter().map(|t| (t.atoms.len() == 2) as u8).collect();
        let g: Vec<f64> = geoms.iter().flat_map(|g| [g.tx, g.ty, g.tz, g.vx, g.vy, g.vz]).collect();
        let mut out = vec![0.0f64; n_frames * runs.len() * 2];
        let mut ms = 0.0f64;
        let r = unsafe {
            (self.run_sums_fn)(
                traj.n_atoms as i32,
                n_frames as i32,
                xs.as_ptr(),
                ys.as_ptr(),
                zs.as_ptr(),
                q64.as_ptr(),
                q32.as_ptr(),
                runs.len() as i32,
                run_start.as_ptr(),
                run_len.as_ptr(),
                run_target.as_ptr(),
                n_targets as i32,
                tvec.as_ptr(),
                g.as_ptr(),
                calc_energy as i32,
                (precision == Precision::Fp32) as i32,
                out.as_mut_ptr(),
                &mut ms,
            )
        };
        if r != 0 {
            return Err(self.last_error());
        }
        self.last_ms.set(ms);
        Ok(out.chunks_exact(2).map(|c| (c[0], c[1])).collect())
    }
}

impl Drop for FieldGpu {
    fn drop(&mut self) {
        unsafe { (self.close)() }
    }
}
