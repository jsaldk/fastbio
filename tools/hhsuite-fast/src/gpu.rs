//! Runtime-loaded CUDA backend.
//!
//! The binary never links CUDA. It `dlopen()`s `libhhsuite_fast_cuda.so` (CUDA 13) or
//! `libhhsuite_fast_cuda_cu12.so` (CUDA 12) from `$HHSUITE_FAST_LIB_DIR`, `<exe>/../lib`
//! or `<exe>/`. With `--device auto` the CPU path is used when no library, driver or
//! device is usable (including `CUDA_VISIBLE_DEVICES=""`); `--device cuda` turns any of
//! those into a hard error.

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::sync::{Mutex, OnceLock};

extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *mut c_char;
}
const RTLD_NOW: c_int = 2;
const RTLD_LOCAL: c_int = 0;
const ABI: c_int = 1;

/// Mirror of `HhsfViterbiBatch` in cuda/hhsf_cuda.h.
#[repr(C)]
pub struct ViterbiBatch {
    pub lq: c_int,
    pub ntemplates: c_int,
    pub local: c_int,
    pub shift: f32,
    pub penalty_gap_query: f32,
    pub penalty_gap_template: f32,
    pub q_p: *const f32,
    pub q_tr: *const f32,
    pub t_p: *const f32,
    pub t_tr: *const f32,
    pub t_row_off: *const i64,
    pub t_len: *const c_int,
    pub path_off: *const i64,
    pub path_total: i64,
    pub t_rows_total: i64,
    pub score: *mut f32,
    pub i2: *mut c_int,
    pub j2: *mut c_int,
    pub nsteps: *mut c_int,
    pub matched_cols: *mut c_int,
    pub path_i: *mut c_int,
    pub path_j: *mut c_int,
    pub path_state: *mut u8,
}

type ProbeFn = unsafe extern "C" fn(*mut c_char, c_int, *mut c_int, *mut c_int) -> c_int;
type InitFn = unsafe extern "C" fn(c_int) -> c_int;
type AbiFn = unsafe extern "C" fn() -> c_int;
type PeakFn = unsafe extern "C" fn() -> u64;
type ErrFn = unsafe extern "C" fn() -> *const c_char;
type ViterbiFn = unsafe extern "C" fn(*const ViterbiBatch) -> c_int;

pub struct Cuda {
    viterbi: ViterbiFn,
    peak: PeakFn,
    last_error: ErrFn,
    lock: Mutex<()>,
    pub device: String,
    pub library: String,
    pub runtime: i32,
    pub driver: i32,
    pub ndevices: i32,
}

// function pointers into a library that stays loaded for the process lifetime
unsafe impl Sync for Cuda {}
unsafe impl Send for Cuda {}

fn lib_dirs() -> Vec<std::path::PathBuf> {
    let mut v = Vec::new();
    if let Some(d) = std::env::var_os("HHSUITE_FAST_LIB_DIR") {
        v.push(std::path::PathBuf::from(d));
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            v.push(dir.join("../lib"));
            v.push(dir.to_path_buf());
        }
    }
    v
}

unsafe fn sym<T: Copy>(h: *mut c_void, name: &str) -> Result<T, String> {
    let c = CString::new(name).unwrap();
    let p = dlsym(h, c.as_ptr());
    if p.is_null() {
        Err(format!("missing symbol {name}"))
    } else {
        Ok(std::mem::transmute_copy::<*mut c_void, T>(&p))
    }
}

impl Cuda {
    fn load() -> Result<Cuda, String> {
        if std::env::var("CUDA_VISIBLE_DEVICES").is_ok_and(|v| v.trim().is_empty()) {
            return Err("CUDA_VISIBLE_DEVICES is empty".into());
        }
        let names: &[&str] = match std::env::var("HHSUITE_FAST_CUDA").as_deref() {
            Ok("cu12") => &["libhhsuite_fast_cuda_cu12.so"],
            Ok("cu13") => &["libhhsuite_fast_cuda.so"],
            _ => &["libhhsuite_fast_cuda.so", "libhhsuite_fast_cuda_cu12.so"],
        };
        let mut why = Vec::new();
        for dir in lib_dirs() {
            for name in names {
                let path = dir.join(name);
                if !path.exists() {
                    continue;
                }
                match unsafe { Self::try_load(&path) } {
                    Ok(c) => return Ok(c),
                    Err(e) => why.push(format!("{}: {}", path.display(), e)),
                }
            }
            if !why.is_empty() {
                break;
            }
        }
        if why.is_empty() {
            why.push("no CUDA backend library found".to_string());
        }
        Err(why.join("; "))
    }

    unsafe fn try_load(path: &std::path::Path) -> Result<Cuda, String> {
        let cpath = CString::new(path.to_string_lossy().as_bytes()).map_err(|e| e.to_string())?;
        let h = dlopen(cpath.as_ptr(), RTLD_NOW | RTLD_LOCAL);
        if h.is_null() {
            let e = dlerror();
            return Err(if e.is_null() { "dlopen failed".into() } else { CStr::from_ptr(e).to_string_lossy().into_owned() });
        }
        let abi: AbiFn = sym(h, "hhsf_cuda_abi")?;
        if abi() != ABI {
            return Err(format!("ABI mismatch (library {}, binary {ABI})", abi()));
        }
        let probe: ProbeFn = sym(h, "hhsf_cuda_probe")?;
        let init: InitFn = sym(h, "hhsf_cuda_init")?;
        let mut name = [0 as c_char; 256];
        let (mut rt, mut dr) = (0, 0);
        let n = probe(name.as_mut_ptr(), 256, &mut rt, &mut dr);
        if n <= 0 {
            return Err(format!("no usable CUDA device (driver {dr}, runtime {rt})"));
        }
        let rc = init(0);
        if rc != 0 {
            return Err(format!("CUDA init failed ({rc}) (driver {dr}, runtime {rt})"));
        }
        Ok(Cuda {
            viterbi: sym(h, "hhsf_cuda_viterbi")?,
            peak: sym(h, "hhsf_cuda_peak_bytes")?,
            last_error: sym(h, "hhsf_cuda_last_error")?,
            lock: Mutex::new(()),
            device: CStr::from_ptr(name.as_ptr()).to_string_lossy().into_owned(),
            library: path.file_name().unwrap().to_string_lossy().into_owned(),
            runtime: rt,
            driver: dr,
            ndevices: n,
        })
    }

    /// Run one Viterbi batch; serialised (one GPU context per process).
    pub fn viterbi(&self, b: &ViterbiBatch) -> Result<(), String> {
        let _g = self.lock.lock().unwrap();
        let rc = unsafe { (self.viterbi)(b) };
        if rc != 0 {
            let msg = unsafe { CStr::from_ptr((self.last_error)()) }.to_string_lossy().into_owned();
            return Err(format!("CUDA Viterbi failed ({rc}): {msg}"));
        }
        Ok(())
    }

    pub fn peak_bytes(&self) -> u64 {
        unsafe { (self.peak)() }
    }
}

static CUDA: OnceLock<Result<Cuda, String>> = OnceLock::new();
static LOAD_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The process-wide CUDA backend (loaded on first use).
pub fn cuda() -> &'static Result<Cuda, String> {
    CUDA.get_or_init(|| {
        let t0 = std::time::Instant::now();
        let r = Cuda::load();
        LOAD_MS.store(t0.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
        r
    })
}

/// Time the backend load (dlopen + driver + context creation) took, in seconds.
pub fn load_seconds() -> f64 {
    LOAD_MS.load(std::sync::atomic::Ordering::Relaxed) as f64 * 1e-6
}

/// Start loading the CUDA backend on a background thread (driver + context creation take
/// a few hundred ms), so it overlaps reading the query and the first templates.
pub fn prewarm(device: &str) {
    if device != "cpu" && CUDA.get().is_none() {
        std::thread::spawn(|| {
            let _ = cuda();
        });
    }
}

/// `Some(true)`: backend loaded, `Some(false)`: failed to load, `None`: still loading.
pub fn loaded() -> Option<bool> {
    CUDA.get().map(|r| r.is_ok())
}

/// Resolve `--device auto|cuda|cpu`. Returns `Some(backend)` when the GPU is used.
pub fn select(device: &str) -> Result<Option<&'static Cuda>, String> {
    match device {
        "cpu" => Ok(None),
        "cuda" => match cuda() {
            Ok(c) => Ok(Some(c)),
            Err(e) => Err(format!("--device cuda requested but CUDA is unavailable: {e}")),
        },
        _ => Ok(cuda().as_ref().ok()),
    }
}
