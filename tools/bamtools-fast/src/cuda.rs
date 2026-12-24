use std::ffi::{c_char, c_int, c_void, CString};
use std::path::PathBuf;

extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

const RTLD_LAZY: c_int = 1;
const RTLD_LOCAL: c_int = 0;

type FnInit = unsafe extern "C" fn() -> c_int;
type FnShutdown = unsafe extern "C" fn();
type FnStats = unsafe extern "C" fn(*const u16, *const u8, usize, *mut u64) -> c_int;
type FnFilter =
    unsafe extern "C" fn(*const u16, *const u8, usize, u16, u16, u8, u8, u8, u16, *mut u8) -> c_int;
type FnQual = unsafe extern "C" fn(*const u8, usize, *mut u64, *mut u64) -> c_int;

pub struct CudaCtx {
    handle: *mut c_void,
    fn_shutdown: FnShutdown,
    fn_stats: FnStats,
    fn_filter: FnFilter,
    #[allow(dead_code)]
    fn_qual: FnQual,
    pub lib_name: String,
}

impl CudaCtx {
    fn candidate_paths() -> Vec<PathBuf> {
        let mut out = Vec::new();
        let names = ["libbamtools_fast_cuda.so", "libbamtools_fast_cuda_cu12.so"];
        if let Ok(dir) = std::env::var("BAMTOOLS_FAST_LIB_DIR") {
            let p = PathBuf::from(dir);
            for n in names {
                out.push(p.join(n));
            }
        }
        if let Ok(exe) = std::env::current_exe() {
            if let Some(bin_dir) = exe.parent() {
                for n in names {
                    out.push(bin_dir.join("../lib").join(n));
                    out.push(bin_dir.join(n));
                }
            }
        }
        for n in names {
            out.push(PathBuf::from(n));
        }
        out
    }

    pub fn try_load() -> Result<Self, String> {
        let mut errs = Vec::new();
        for path in Self::candidate_paths() {
            if path.is_absolute() && !path.exists() {
                continue;
            }
            let cpath = match CString::new(path.to_string_lossy().as_bytes()) {
                Ok(c) => c,
                Err(_) => continue,
            };
            let handle = unsafe { dlopen(cpath.as_ptr(), RTLD_LAZY | RTLD_LOCAL) };
            if handle.is_null() {
                continue;
            }
            unsafe {
                let s_init = dlsym(handle, c"bt_cuda_init".as_ptr());
                let s_shut = dlsym(handle, c"bt_cuda_shutdown".as_ptr());
                let s_stat = dlsym(handle, c"bt_cuda_stats_batch".as_ptr());
                let s_filt = dlsym(handle, c"bt_cuda_filter_batch".as_ptr());
                let s_qual = dlsym(handle, c"bt_cuda_qual_agg".as_ptr());
                if s_init.is_null()
                    || s_shut.is_null()
                    || s_stat.is_null()
                    || s_filt.is_null()
                    || s_qual.is_null()
                {
                    dlclose(handle);
                    errs.push(format!("{}: missing symbols", path.display()));
                    continue;
                }
                let fn_init: FnInit = std::mem::transmute(s_init);
                let rc = fn_init();
                if rc != 0 {
                    dlclose(handle);
                    errs.push(format!("{}: bt_cuda_init returned {}", path.display(), rc));
                    continue;
                }
                return Ok(Self {
                    handle,
                    fn_shutdown: std::mem::transmute(s_shut),
                    fn_stats: std::mem::transmute(s_stat),
                    fn_filter: std::mem::transmute(s_filt),
                    fn_qual: std::mem::transmute(s_qual),
                    lib_name: path.display().to_string(),
                });
            }
        }
        if errs.is_empty() {
            Err("no CUDA plugin library (libbamtools_fast_cuda.so / _cu12.so) found".to_string())
        } else {
            Err(format!("CUDA init failed: {}", errs.join("; ")))
        }
    }

    pub fn stats_batch(&self, flags: &[u16], mapqs: &[u8], out: &mut [u64; 16]) -> Result<(), String> {
        let n = flags.len().min(mapqs.len());
        if n == 0 {
            return Ok(());
        }
        let rc = unsafe { (self.fn_stats)(flags.as_ptr(), mapqs.as_ptr(), n, out.as_mut_ptr()) };
        if rc == 0 {
            Ok(())
        } else {
            Err(format!("bt_cuda_stats_batch failed with code {}", rc))
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn filter_batch(
        &self,
        flags: &[u16],
        mapqs: &[u8],
        req_bits: u16,
        exc_bits: u16,
        min_mapq: u8,
        max_mapq: u8,
        exact_flag: Option<u16>,
        out_mask: &mut [u8],
    ) -> Result<(), String> {
        let n = flags.len().min(mapqs.len()).min(out_mask.len());
        if n == 0 {
            return Ok(());
        }
        let (em, ef) = match exact_flag {
            Some(v) => (1u8, v),
            None => (0u8, 0u16),
        };
        let rc = unsafe {
            (self.fn_filter)(
                flags.as_ptr(),
                mapqs.as_ptr(),
                n,
                req_bits,
                exc_bits,
                min_mapq,
                max_mapq,
                em,
                ef,
                out_mask.as_mut_ptr(),
            )
        };
        if rc == 0 {
            Ok(())
        } else {
            Err(format!("bt_cuda_filter_batch failed with code {}", rc))
        }
    }
}

impl Drop for CudaCtx {
    fn drop(&mut self) {
        unsafe {
            (self.fn_shutdown)();
            dlclose(self.handle);
        }
    }
}
