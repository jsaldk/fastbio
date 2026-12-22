//! Runtime-loaded CUDA backend. The binary never links CUDA: it dlopen()s
//! `libfpocket_fast_cuda.so` (CUDA 13) or `libfpocket_fast_cuda_cu12.so`
//! (CUDA 12) from `$FPOCKET_FAST_LIB_DIR`, `<exe>/../lib` or `<exe>/`, and
//! falls back to the CPU when no library, driver or device is usable.

use crate::run::McBackend;
use crate::volume::{FpfMcJob, McBatch, MC_REPS};
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::sync::Mutex;

extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *mut c_char;
}
const RTLD_NOW: c_int = 2;
const RTLD_LOCAL: c_int = 0;

type ProbeFn = unsafe extern "C" fn(*mut c_char, c_int, *mut c_int, *mut c_int) -> c_int;
type InitFn = unsafe extern "C" fn(c_int) -> c_int;
type McFn = unsafe extern "C" fn(
    *const FpfMcJob,
    c_int,
    *const u32,
    u64,
    *const f32,
    *const f32,
    *const f32,
    *const f32,
    u64,
    *mut u32,
) -> c_int;
type VramFn = unsafe extern "C" fn(*mut u64);

pub struct CudaMc {
    mc: McFn,
    vram: VramFn,
    lock: Mutex<()>,
    pub device: String,
    pub library: String,
    pub runtime: i32,
    pub driver: i32,
}

// function pointers into a library that stays loaded for the process lifetime
unsafe impl Sync for CudaMc {}
unsafe impl Send for CudaMc {}

fn lib_dirs() -> Vec<std::path::PathBuf> {
    let mut v = Vec::new();
    if let Some(d) = std::env::var_os("FPOCKET_FAST_LIB_DIR") {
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

unsafe fn sym<T: Copy>(h: *mut c_void, name: &str) -> Option<T> {
    let c = CString::new(name).ok()?;
    let p = dlsym(h, c.as_ptr());
    if p.is_null() {
        None
    } else {
        Some(std::mem::transmute_copy::<*mut c_void, T>(&p))
    }
}

impl CudaMc {
    /// Try CUDA 13 then CUDA 12. Returns the reasons each candidate failed on error.
    pub fn load() -> Result<CudaMc, String> {
        let mut why = Vec::new();
        // FPOCKET_FAST_CUDA=cu12|cu13 pins one backend; otherwise CUDA 13 first
        let names: &[&str] = match std::env::var("FPOCKET_FAST_CUDA").as_deref() {
            Ok("cu12") => &["libfpocket_fast_cuda_cu12.so"],
            Ok("cu13") => &["libfpocket_fast_cuda.so"],
            _ => &["libfpocket_fast_cuda.so", "libfpocket_fast_cuda_cu12.so"],
        };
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

    unsafe fn try_load(path: &std::path::Path) -> Result<CudaMc, String> {
        let cpath = CString::new(path.to_string_lossy().as_bytes()).map_err(|e| e.to_string())?;
        let h = dlopen(cpath.as_ptr(), RTLD_NOW | RTLD_LOCAL);
        if h.is_null() {
            let e = dlerror();
            return Err(if e.is_null() {
                "dlopen failed".into()
            } else {
                CStr::from_ptr(e).to_string_lossy().into_owned()
            });
        }
        let probe: ProbeFn = sym(h, "fpf_cuda_probe").ok_or("missing fpf_cuda_probe")?;
        let init: InitFn = sym(h, "fpf_cuda_init").ok_or("missing fpf_cuda_init")?;
        let mc: McFn = sym(h, "fpf_cuda_mc").ok_or("missing fpf_cuda_mc")?;
        let vram: VramFn = sym(h, "fpf_cuda_vram").ok_or("missing fpf_cuda_vram")?;
        let mut name = [0 as c_char; 256];
        let (mut rt, mut dr) = (0, 0);
        let n = probe(name.as_mut_ptr(), 256, &mut rt, &mut dr);
        if n <= 0 {
            return Err(format!(
                "no usable CUDA device (driver {}, runtime {})",
                dr, rt
            ));
        }
        let rc = init(0);
        if rc != 0 {
            return Err(format!(
                "CUDA init failed ({}) (driver {}, runtime {})",
                rc, dr, rt
            ));
        }
        Ok(CudaMc {
            mc,
            vram,
            lock: Mutex::new(()),
            device: CStr::from_ptr(name.as_ptr()).to_string_lossy().into_owned(),
            library: path
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_default(),
            runtime: rt,
            driver: dr,
        })
    }

    pub fn pool_bytes(&self) -> u64 {
        let mut b = 0u64;
        unsafe { (self.vram)(&mut b) };
        b
    }
}

impl CudaMc {
    /// Hit counts for every job, or the CUDA error code.
    fn run_counts(&self, b: &McBatch) -> Result<Vec<Vec<u32>>, i32> {
        let n = b.jobs.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        let mut counts = vec![0u32; n * MC_REPS];
        let rc = {
            let _g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
            unsafe {
                (self.mc)(
                    b.jobs.as_ptr(),
                    n as c_int,
                    b.cell_start.as_ptr(),
                    b.cell_start.len() as u64,
                    b.sx.as_ptr(),
                    b.sy.as_ptr(),
                    b.sz.as_ptr(),
                    b.sr2.as_ptr(),
                    b.sx.len() as u64,
                    counts.as_mut_ptr(),
                )
            }
        };
        if rc != 0 {
            return Err(rc);
        }
        Ok(counts.chunks(MC_REPS).map(|c| c.to_vec()).collect())
    }
    fn name(&self) -> String {
        format!("cuda ({}, {})", self.device, self.library)
    }
}

/// CUDA backend initialised on a background thread. Until the device is
/// ready (or when it is unavailable) pockets are evaluated on the CPU; both
/// paths give bit-identical hit counts, so the switch is invisible in output.
pub struct HybridMc {
    state: std::sync::Arc<(Mutex<Option<Result<CudaMc, String>>>, std::sync::Condvar)>,
    strict: bool,
}

impl HybridMc {
    /// `strict`: wait for the device and fail hard when it is unusable.
    pub fn start(strict: bool) -> HybridMc {
        let state = std::sync::Arc::new((Mutex::new(None), std::sync::Condvar::new()));
        let s2 = state.clone();
        std::thread::spawn(move || {
            let r = CudaMc::load();
            let (m, cv) = &*s2;
            *m.lock().unwrap_or_else(|e| e.into_inner()) = Some(r);
            cv.notify_all();
        });
        HybridMc { state, strict }
    }

    /// Block until initialisation finished; Err(reason) if CUDA is unusable.
    pub fn wait(&self) -> Result<(), String> {
        let (m, cv) = &*self.state;
        let mut g = m.lock().unwrap_or_else(|e| e.into_inner());
        while g.is_none() {
            g = cv.wait(g).unwrap_or_else(|e| e.into_inner());
        }
        match g.as_ref().unwrap() {
            Ok(_) => Ok(()),
            Err(e) => Err(e.clone()),
        }
    }

    fn with_ready<R>(&self, f: impl FnOnce(Option<&CudaMc>) -> R) -> R {
        if self.strict {
            if let Err(e) = self.wait() {
                eprintln!(
                    "! fpocket-fast: --device cuda requested but unavailable: {}",
                    e
                );
                std::process::exit(2);
            }
        }
        let (m, _) = &*self.state;
        let g = m.lock().unwrap_or_else(|e| e.into_inner());
        match g.as_ref() {
            Some(Ok(c)) => {
                // CudaMc serialises its own calls; release the state lock first
                let c: *const CudaMc = c;
                drop(g);
                f(Some(unsafe { &*c }))
            }
            _ => {
                drop(g);
                f(None)
            }
        }
    }
}

impl McBackend for HybridMc {
    fn run(&self, b: &McBatch, threads: usize) -> Vec<Vec<u32>> {
        let strict = self.strict;
        self.with_ready(|c| match c.map(|c| c.run_counts(b)) {
            Some(Ok(counts)) => counts,
            Some(Err(rc)) if strict => {
                eprintln!("! fpocket-fast: --device cuda: CUDA volume kernel failed ({})", rc);
                std::process::exit(2);
            }
            Some(Err(rc)) => {
                eprintln!(
                    "! fpocket-fast: CUDA volume kernel failed ({}), using the CPU for this structure",
                    rc
                );
                crate::run::CpuMc.run(b, threads)
            }
            None => crate::run::CpuMc.run(b, threads),
        })
    }
    fn name(&self) -> String {
        self.with_ready(|c| match c {
            Some(c) => c.name(),
            None => format!("{} (cuda not ready)", crate::run::CpuMc.name()),
        })
    }
    fn device_bytes(&self) -> u64 {
        self.with_ready(|c| c.map(|c| c.pool_bytes()).unwrap_or(0))
    }
}
