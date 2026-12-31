//! Run-time loaded CUDA backend (`dlopen`; no link-time CUDA dependency).
//!
//! Tries `libgemme_cuda.so` (CUDA 13) then `libgemme_cuda_cu12.so` (CUDA 12), looking in
//! `$GEMME_FAST_CUDA_DIR`, next to the executable, and in `../lib` relative to it.

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::{Path, PathBuf};

use crate::engine::ColumnStats;
use crate::io::Alignment;

extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}
const RTLD_NOW: c_int = 2;

/// C ABI version this binary expects (`GEMME_CUDA_ABI` in `include/gemme_cuda.h`).
const ABI: c_int = 1;
pub const LIBS: [&str; 2] = ["libgemme_cuda.so", "libgemme_cuda_cu12.so"];

type FnAbi = unsafe extern "C" fn() -> c_int;
type FnErr = unsafe extern "C" fn() -> *const c_char;
type FnOpen = unsafe extern "C" fn(c_int, *mut c_char, c_int, *mut c_int, *mut usize) -> c_int;
type FnClose = unsafe extern "C" fn();
type FnBytes = unsafe extern "C" fn() -> usize;
type FnStats = unsafe extern "C" fn(
    *const u8,
    i64,
    i32,
    *const f64,
    f64,
    *mut u32,
    *mut u32,
    *mut u32,
    *mut u32,
    *mut f64,
    *mut f64,
    *mut i64,
    *mut i64,
    *mut f64,
) -> c_int;

pub struct Gpu {
    err: FnErr,
    close: FnClose,
    dev_bytes: FnBytes,
    stats: FnStats,
    pub name: String,
    pub sm_count: i32,
    pub total_mem: usize,
    pub lib: String,
}

// The backend keeps one global device context; calls are serialised by the caller.
unsafe impl Send for Gpu {}

fn candidate_dirs() -> Vec<PathBuf> {
    let mut v = Vec::new();
    if let Ok(d) = std::env::var("GEMME_FAST_CUDA_DIR") {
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

impl Gpu {
    /// Quick filesystem/env check used by `--device auto` to avoid materializing an in-memory
    /// `Alignment` matrix when no CUDA backend library is installed or `CUDA_VISIBLE_DEVICES=""`.
    pub fn has_candidate_lib() -> bool {
        if let Ok(v) = std::env::var("CUDA_VISIBLE_DEVICES") {
            if v.trim().is_empty() {
                return false;
            }
        }
        for lib in LIBS {
            for dir in candidate_dirs() {
                if dir.join(lib).exists() {
                    return true;
                }
            }
        }
        false
    }

    /// Load the first backend that opens `device`; on failure, the reason for each candidate.
    pub fn load(device: i32) -> Result<Gpu, String> {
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
            why.push("no libgemme_cuda*.so next to the executable, in ../lib or in $GEMME_FAST_CUDA_DIR".into());
        }
        Err(why.join("; "))
    }

    unsafe fn try_open(path: &Path, device: i32) -> Result<Gpu, String> {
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
        let abi: FnAbi = sym(h, "gc_abi_version")?;
        if abi() != ABI {
            return Err(format!("ABI version {} != {ABI}", abi()));
        }
        let err: FnErr = sym(h, "gc_last_error")?;
        let open: FnOpen = sym(h, "gc_open")?;
        let close: FnClose = sym(h, "gc_close")?;
        let dev_bytes: FnBytes = sym(h, "gc_last_device_bytes")?;
        let stats: FnStats = sym(h, "gc_column_stats")?;
        let mut name = vec![0 as c_char; 256];
        let mut sm = 0;
        let mut mem = 0usize;
        if open(device, name.as_mut_ptr(), 256, &mut sm, &mut mem) != 0 {
            return Err(CStr::from_ptr(err()).to_string_lossy().into_owned());
        }
        let name = CStr::from_ptr(name.as_ptr()).to_string_lossy().into_owned();
        Ok(Gpu { err, close, dev_bytes, stats, name, sm_count: sm, total_mem: mem, lib: path.display().to_string() })
    }

    /// Device memory allocated by the last compute call (buffers only, not the CUDA context).
    pub fn last_device_bytes(&self) -> usize {
        unsafe { (self.dev_bytes)() }
    }

    fn last_error(&self) -> String {
        unsafe { CStr::from_ptr((self.err)()).to_string_lossy().into_owned() }
    }

    /// Column statistics on the GPU; returns them with the device kernel time in ms.
    pub fn column_stats(&self, ali: &Alignment, t2: &[f64]) -> Result<(ColumnStats, f64), String> {
        let npos = ali.npos;
        assert_eq!(t2.len(), npos);
        assert_eq!(ali.data.len(), ali.n_seqs * npos);
        let mut st = ColumnStats::zeroed(npos);
        let (mut n_cons, mut n_vc, mut ms) = (0i64, 0i64, 0f64);
        let r = unsafe {
            (self.stats)(
                ali.data.as_ptr(),
                ali.n_seqs as i64,
                npos as i32,
                t2.as_ptr(),
                1.0 / (npos as f64),
                st.occ_all.as_mut_ptr() as *mut u32,
                st.occ_cons.as_mut_ptr() as *mut u32,
                st.occ_very_cons.as_mut_ptr() as *mut u32,
                st.cnt.as_mut_ptr() as *mut u32,
                st.min1.as_mut_ptr() as *mut f64,
                st.min2.as_mut_ptr() as *mut f64,
                &mut n_cons,
                &mut n_vc,
                &mut ms,
            )
        };
        if r != 0 {
            return Err(self.last_error());
        }
        st.n_cons = n_cons as usize;
        st.n_very_cons = n_vc as usize;
        Ok((st, ms))
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        unsafe { (self.close)() }
    }
}
