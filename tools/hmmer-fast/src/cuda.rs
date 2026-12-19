//! Runtime-loaded CUDA backend (dlopen; no link-time CUDA dependency).
//!
//! Tries `libhmmer_fast_cuda.so` (CUDA 13) then `libhmmer_fast_cuda_cu12.so` (CUDA 12), looking
//! in `$HMMER_FAST_CUDA_DIR`, next to the executable, and in `../lib` relative to it.

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::PathBuf;

extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}
const RTLD_NOW: c_int = 2;
const RTLD_LOCAL: c_int = 0;

type FnAbi = unsafe extern "C" fn() -> c_int;
type FnErr = unsafe extern "C" fn() -> *const c_char;
type FnOpen = unsafe extern "C" fn(c_int, *mut c_char, c_int, *mut c_int, *mut usize) -> c_int;
type FnClose = unsafe extern "C" fn();
type FnUpload = unsafe extern "C" fn(*const u8, usize, *const i64, *const i32, c_int) -> c_int;
type FnSsv = unsafe extern "C" fn(*const u8, usize, *const i64, *const i32, c_int, *mut i16) -> c_int;

/// C ABI version this binary expects from the backend.
const ABI: c_int = 2;
/// Largest model table width (P) the GPU kernel supports (32 lanes x 48 cells).
pub const GPU_MAX_P: i32 = 1536;

pub struct Gpu {
    err: FnErr,
    close: FnClose,
    upload: FnUpload,
    ssv: FnSsv,
    pub name: String,
    pub sm_count: i32,
    pub total_mem: usize,
    pub lib: String,
    /// backends tried before this one, with the reason each was skipped
    pub skipped: Vec<String>,
}

// The backend keeps a single global context; all calls are made from one thread at a time.
unsafe impl Send for Gpu {}
// Shared by reference with one helper thread at a time (the driver never overlaps two GPU calls).
unsafe impl Sync for Gpu {}

fn candidate_dirs() -> Vec<PathBuf> {
    let mut v = Vec::new();
    if let Ok(d) = std::env::var("HMMER_FAST_CUDA_DIR") {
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
    /// Load the first backend that opens `device`. Returns a list of reasons on failure.
    pub fn load(device: i32) -> Result<Gpu, String> {
        let mut why = Vec::new();
        for lib in ["libhmmer_fast_cuda.so", "libhmmer_fast_cuda_cu12.so"] {
            for dir in candidate_dirs() {
                let path = dir.join(lib);
                if !path.exists() {
                    continue;
                }
                match unsafe { Self::try_open(&path, device) } {
                    Ok(mut g) => {
                        g.skipped = why;
                        return Ok(g);
                    }
                    Err(e) => why.push(format!("{}: {}", path.display(), e)),
                }
            }
        }
        if why.is_empty() {
            why.push("no libhmmer_fast_cuda*.so found next to the executable or in $HMMER_FAST_CUDA_DIR".into());
        }
        Err(why.join("; "))
    }

    unsafe fn try_open(path: &std::path::Path, device: i32) -> Result<Gpu, String> {
        let c = CString::new(path.to_string_lossy().as_bytes()).unwrap();
        let h = dlopen(c.as_ptr(), RTLD_NOW | RTLD_LOCAL);
        if h.is_null() {
            let e = dlerror();
            let msg = if e.is_null() { "dlopen failed".to_string() } else { CStr::from_ptr(e).to_string_lossy().into_owned() };
            return Err(msg);
        }
        let abi: FnAbi = sym(h, "hf_cuda_abi_version")?;
        if abi() != ABI {
            return Err(format!("ABI version {} != {ABI}", abi()));
        }
        let err: FnErr = sym(h, "hf_cuda_last_error")?;
        let open: FnOpen = sym(h, "hf_cuda_open")?;
        let close: FnClose = sym(h, "hf_cuda_close")?;
        let upload: FnUpload = sym(h, "hf_cuda_upload_models")?;
        let ssv: FnSsv = sym(h, "hf_cuda_ssv_cross")?;
        let mut name = vec![0 as c_char; 256];
        let mut sm = 0;
        let mut mem = 0usize;
        if open(device, name.as_mut_ptr(), 256, &mut sm, &mut mem) != 0 {
            return Err(CStr::from_ptr(err()).to_string_lossy().into_owned());
        }
        let name = CStr::from_ptr(name.as_ptr()).to_string_lossy().into_owned();
        Ok(Gpu { err, close, upload, ssv, name, sm_count: sm, total_mem: mem, lib: path.display().to_string(), skipped: Vec::new() })
    }

    fn last_error(&self) -> String {
        unsafe { CStr::from_ptr((self.err)()).to_string_lossy().into_owned() }
    }

    pub fn upload_models(&self, tables: &[u8], moff: &[i64], p: &[i32]) -> Result<(), String> {
        let r = unsafe { (self.upload)(tables.as_ptr(), tables.len(), moff.as_ptr(), p.as_ptr(), p.len() as c_int) };
        if r != 0 {
            return Err(self.last_error());
        }
        Ok(())
    }

    /// SSV of every uploaded model x every sequence: out[m * nseq + s] = signed max cell.
    pub fn ssv_cross(&self, seq: &[u8], soff: &[i64], slen: &[i32], nmodels: usize, out: &mut [i16]) -> Result<(), String> {
        assert_eq!(soff.len(), slen.len());
        assert_eq!(out.len(), nmodels * slen.len());
        let r = unsafe { (self.ssv)(seq.as_ptr(), seq.len(), soff.as_ptr(), slen.as_ptr(), slen.len() as c_int, out.as_mut_ptr()) };
        if r != 0 {
            return Err(self.last_error());
        }
        Ok(())
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        unsafe { (self.close)() }
    }
}

/// GPU circular table (non-reversed): tab[x*P + t], P multiple of 32, SSV signed scores.
pub fn gpu_table(msv: &crate::msv::MsvProfile) -> (Vec<u8>, i32) {
    use crate::alphabet::KP;
    let m = msv.m;
    let p = ((m + 1 + 31) / 32) * 32;
    let mut tab = vec![127u8; KP * p];
    for x in 0..KP {
        for t in 1..=m {
            tab[x * p + t] = msv.sbv_of(msv.rb[t][x]);
        }
    }
    (tab, p as i32)
}
