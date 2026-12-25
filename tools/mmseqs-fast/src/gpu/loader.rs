//! Finds and opens the CUDA shim (`libmmseqs_fast_cuda.so` for CUDA 13 drivers,
//! `libmmseqs_fast_cuda_cu12.so` for CUDA 12 drivers) with dlopen; the shim dlopens the
//! driver itself, so the binary has no link-time CUDA dependency.
//!
//! Search order: `$MMSEQS_FAST_CUDA_LIB` (an explicit shim file, the only candidate when set),
//! else `<exe_dir>/../lib/` then `<exe_dir>/`, CU13 shim before CU12 shim. A CU13 shim whose
//! module the driver rejects (driver older than CUDA 13, no image for the card) falls through
//! to the CU12 shim.

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::PathBuf;

extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *mut c_char;
    fn dlclose(handle: *mut c_void) -> c_int;
}
const RTLD_NOW: c_int = 2;

pub const SHIM_CU13: &str = "libmmseqs_fast_cuda.so";
pub const SHIM_CU12: &str = "libmmseqs_fast_cuda_cu12.so";
const CUDA_ERROR_NO_DEVICE: i32 = 100;

type FnOpen = unsafe extern "C" fn(*mut c_char, c_int) -> c_int;
type FnStr = unsafe extern "C" fn(c_int) -> *const c_char;
type FnFlavor = unsafe extern "C" fn() -> *const c_char;
type FnInt = unsafe extern "C" fn(*mut c_int) -> c_int;
type FnInfo = unsafe extern "C" fn(c_int, *mut c_char, c_int, *mut usize, *mut c_int, *mut c_int, *mut c_int, *mut c_int, *mut c_int) -> c_int;
type FnInitDev = unsafe extern "C" fn(c_int) -> c_int;
type FnFunc = unsafe extern "C" fn(*const c_char, *mut *mut c_void) -> c_int;
type FnAlloc = unsafe extern "C" fn(*mut u64, usize) -> c_int;
type FnFree = unsafe extern "C" fn(u64) -> c_int;
type FnHtoD = unsafe extern "C" fn(u64, *const c_void, usize) -> c_int;
type FnDtoH = unsafe extern "C" fn(*mut c_void, u64, usize) -> c_int;
type FnMemInfo = unsafe extern "C" fn(*mut usize, *mut usize) -> c_int;
type FnSync = unsafe extern "C" fn() -> c_int;
type FnLaunch = unsafe extern "C" fn(*mut c_void, u32, u32, u32, u32, u32, u32, u32, *mut *mut c_void) -> c_int;

/// Entry points of an opened shim.
pub struct Shim {
    handle: *mut c_void,
    pub flavor: String,
    error_string: FnStr,
    pub(crate) init_device: FnInitDev,
    pub(crate) function: FnFunc,
    pub(crate) alloc: FnAlloc,
    pub(crate) free: FnFree,
    pub(crate) htod: FnHtoD,
    pub(crate) dtoh: FnDtoH,
    pub(crate) mem_info: FnMemInfo,
    pub(crate) sync: FnSync,
    pub(crate) launch: FnLaunch,
    driver_version: FnInt,
    device_count: FnInt,
    device_info: FnInfo,
}

// SAFETY: the shim's functions bind the CUDA context per call; callers serialize use.
unsafe impl Send for Shim {}
unsafe impl Sync for Shim {}

/// Properties of the selected device.
#[derive(Clone, Debug)]
pub struct GpuInfo {
    pub name: String,
    /// "cu13" or "cu12": which shim (toolkit build) is in use.
    pub flavor: String,
    pub lib: PathBuf,
    pub driver_version: i32,
    pub cc_major: i32,
    pub cc_minor: i32,
    pub sms: i32,
    pub clock_khz: i32,
    pub mem_total: usize,
    pub pci_bus: i32,
}

impl Shim {
    pub fn err(&self, code: i32) -> String {
        // SAFETY: returns a static string owned by the driver.
        let s = unsafe { CStr::from_ptr((self.error_string)(code)) };
        format!("CUDA error {code} ({})", s.to_string_lossy())
    }
    pub fn check(&self, code: i32, what: &str) -> Result<(), String> {
        if code == 0 {
            Ok(())
        } else {
            Err(format!("{what}: {}", self.err(code)))
        }
    }
}

unsafe fn sym<T: Copy>(h: *mut c_void, name: &str) -> Result<T, String> {
    let c = CString::new(name).unwrap();
    let p = dlsym(h, c.as_ptr());
    if p.is_null() {
        return Err(format!("shim lacks symbol {name}"));
    }
    Ok(std::mem::transmute_copy::<*mut c_void, T>(&p))
}

unsafe fn open_shim(path: &std::path::Path) -> Result<Shim, String> {
    let c = CString::new(path.as_os_str().as_encoded_bytes()).map_err(|_| "bad shim path".to_string())?;
    let h = dlopen(c.as_ptr(), RTLD_NOW);
    if h.is_null() {
        let e = dlerror();
        let msg = if e.is_null() { "unknown".into() } else { CStr::from_ptr(e).to_string_lossy().into_owned() };
        return Err(format!("cannot load {}: {msg}", path.display()));
    }
    let r = (|| -> Result<Shim, String> {
        let flavor: FnFlavor = sym(h, "mmsf_cuda_flavor")?;
        Ok(Shim {
            handle: h,
            flavor: CStr::from_ptr(flavor()).to_string_lossy().into_owned(),
            error_string: sym(h, "mmsf_cuda_error_string")?,
            init_device: sym(h, "mmsf_cuda_init_device")?,
            function: sym(h, "mmsf_cuda_function")?,
            alloc: sym(h, "mmsf_cuda_alloc")?,
            free: sym(h, "mmsf_cuda_free")?,
            htod: sym(h, "mmsf_cuda_htod")?,
            dtoh: sym(h, "mmsf_cuda_dtoh")?,
            mem_info: sym(h, "mmsf_cuda_mem_info")?,
            sync: sym(h, "mmsf_cuda_sync")?,
            launch: sym(h, "mmsf_cuda_launch")?,
            driver_version: sym(h, "mmsf_cuda_driver_version")?,
            device_count: sym(h, "mmsf_cuda_device_count")?,
            device_info: sym(h, "mmsf_cuda_device_info")?,
        })
    })();
    if r.is_err() {
        dlclose(h);
    }
    r
}

fn candidates() -> Vec<PathBuf> {
    if let Some(p) = std::env::var_os("MMSEQS_FAST_CUDA_LIB") {
        if !p.is_empty() {
            return vec![PathBuf::from(p)];
        }
    }
    let mut out = Vec::new();
    if let Some(dir) = std::env::current_exe().ok().and_then(|e| e.parent().map(|d| d.to_path_buf())) {
        for d in [dir.join("..").join("lib"), dir.clone()] {
            for name in [SHIM_CU13, SHIM_CU12] {
                let p = d.join(name);
                if p.is_file() {
                    out.push(p);
                }
            }
        }
    }
    out
}

/// Outcome of probing for a GPU: a ready shim, or the reason there is none.
#[allow(clippy::large_enum_variant)]
pub enum Probe {
    Ready(Shim, GpuInfo),
    NoGpu(String),
}

/// Opens the first shim whose module the driver accepts on device 0.
pub fn probe() -> Probe {
    let cands = candidates();
    if cands.is_empty() {
        return Probe::NoGpu("no CUDA shim library found next to the executable".into());
    }
    let mut reasons = Vec::new();
    for path in cands {
        // SAFETY: dlopen of our own shim; all calls follow the shim's documented contract.
        unsafe {
            let shim = match open_shim(&path) {
                Ok(s) => s,
                Err(e) => {
                    reasons.push(e);
                    continue;
                }
            };
            let open: FnOpen = match sym(shim.handle, "mmsf_cuda_open") {
                Ok(f) => f,
                Err(e) => {
                    reasons.push(e);
                    continue;
                }
            };
            let mut ebuf = [0 as c_char; 512];
            let rc = open(ebuf.as_mut_ptr(), ebuf.len() as c_int);
            if rc != 0 {
                let msg = CStr::from_ptr(ebuf.as_ptr()).to_string_lossy().into_owned();
                // no driver / no visible device: no other shim can do better
                if rc == -1 || rc == CUDA_ERROR_NO_DEVICE {
                    return Probe::NoGpu(msg);
                }
                reasons.push(format!("{}: {msg}", path.display()));
                continue;
            }
            let mut drv = 0;
            let mut n = 0;
            if (shim.driver_version)(&mut drv) != 0 || (shim.device_count)(&mut n) != 0 || n == 0 {
                return Probe::NoGpu("no visible CUDA device".into());
            }
            if shim.flavor == "cu13" && drv < 13000 {
                reasons.push(format!("driver supports CUDA {}.{} < 13, skipping {}", drv / 1000, (drv % 1000) / 10, path.display()));
                continue;
            }
            let rc = (shim.init_device)(0);
            if rc != 0 {
                reasons.push(format!("{}: module load on device 0 failed: {}", path.display(), shim.err(rc)));
                continue;
            }
            let mut name = [0 as c_char; 256];
            let (mut mem, mut maj, mut min, mut sms, mut clk, mut bus) = (0usize, 0, 0, 0, 0, 0);
            let rc = (shim.device_info)(0, name.as_mut_ptr(), 256, &mut mem, &mut maj, &mut min, &mut sms, &mut clk, &mut bus);
            if rc != 0 {
                reasons.push(format!("device query failed: {}", shim.err(rc)));
                continue;
            }
            let info = GpuInfo {
                name: CStr::from_ptr(name.as_ptr()).to_string_lossy().into_owned(),
                flavor: shim.flavor.clone(),
                lib: path.clone(),
                driver_version: drv,
                cc_major: maj,
                cc_minor: min,
                sms,
                clock_khz: clk,
                mem_total: mem,
                pci_bus: bus,
            };
            return Probe::Ready(shim, info);
        }
    }
    Probe::NoGpu(reasons.join("; "))
}
