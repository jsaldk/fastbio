use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_void};
use std::path::PathBuf;

const RTLD_LAZY: c_int = 1;

extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct CfCandPair {
    pub a: u32,
    pub b: u32,
    pub shared: u32,
    pub strand_flag: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct CfChainResult {
    pub best_diag: i32,
    pub best_count: u32,
    pub a_bgn: u32,
    pub a_end: u32,
    pub b_bgn: u32,
    pub b_end: u32,
}

type FnProbe = unsafe extern "C" fn() -> c_int;
type FnDevName = unsafe extern "C" fn(*mut c_char, usize) -> c_int;
type FnMemInfo = unsafe extern "C" fn(*mut usize, *mut usize) -> c_int;
type FnMinhashAllPairs = unsafe extern "C" fn(
    *const u64,
    *const u32,
    u32,
    u32,
    u32,
    *mut CfCandPair,
    u32,
    *mut u32,
    *mut i32,
) -> c_int;
type FnBatchDiagChain = unsafe extern "C" fn(
    *const u32,
    *const u32,
    *const u32,
    u32,
    u32,
    *mut CfChainResult,
) -> c_int;

pub struct CudaBackend {
    handle: *mut c_void,
    pub lib_name: String,
    pub device_name: String,
    fn_mem_info: FnMemInfo,
    fn_minhash: FnMinhashAllPairs,
    fn_chain: FnBatchDiagChain,
}

impl Drop for CudaBackend {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                dlclose(self.handle);
            }
        }
    }
}

fn candidate_lib_paths() -> Vec<PathBuf> {
    let mut paths = Vec::new();
    let names = ["libcanu_fast_cuda.so", "libcanu_fast_cuda_cu12.so"];
    if let Ok(dir) = std::env::var("CANU_FAST_LIB_DIR") {
        for n in names {
            paths.push(PathBuf::from(&dir).join(n));
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(bin_dir) = exe.parent() {
            for n in names {
                paths.push(bin_dir.join(n));
            }
            if let Some(root) = bin_dir.parent() {
                for n in names {
                    paths.push(root.join("lib").join(n));
                }
            }
        }
    }
    for n in names {
        paths.push(PathBuf::from(n));
    }
    paths
}

impl CudaBackend {
    pub fn try_load() -> Result<Self, String> {
        let mut last_err = String::from("no CUDA plugin library found");
        for path in candidate_lib_paths() {
            let cpath = match CString::new(path.to_string_lossy().as_bytes()) {
                Ok(c) => c,
                Err(_) => continue,
            };
            let handle = unsafe { dlopen(cpath.as_ptr(), RTLD_LAZY) };
            if handle.is_null() {
                last_err = format!("dlopen failed for {}", path.display());
                continue;
            }
            let sym = |name: &str| -> Option<*mut c_void> {
                let cn = CString::new(name).ok()?;
                let p = unsafe { dlsym(handle, cn.as_ptr()) };
                if p.is_null() { None } else { Some(p) }
            };
            let (Some(p_probe), Some(p_name), Some(p_mem), Some(p_mh), Some(p_ch)) = (
                sym("cf_cuda_probe"),
                sym("cf_cuda_device_name"),
                sym("cf_cuda_mem_info"),
                sym("cf_cuda_minhash_all_pairs"),
                sym("cf_cuda_batch_diag_chain"),
            ) else {
                unsafe { dlclose(handle) };
                last_err = format!("missing symbols in {}", path.display());
                continue;
            };
            let probe: FnProbe = unsafe { std::mem::transmute(p_probe) };
            if unsafe { probe() } != 1 {
                unsafe { dlclose(handle) };
                last_err = format!("cf_cuda_probe returned 0 for {}", path.display());
                continue;
            }
            let dev_name_fn: FnDevName = unsafe { std::mem::transmute(p_name) };
            let mut buf = [0u8; 256];
            let device_name = if unsafe { dev_name_fn(buf.as_mut_ptr() as *mut c_char, buf.len()) } == 0 {
                unsafe { CStr::from_ptr(buf.as_ptr() as *const c_char) }
                    .to_string_lossy()
                    .into_owned()
            } else {
                "CUDA GPU".to_string()
            };
            return Ok(Self {
                handle,
                lib_name: path.to_string_lossy().into_owned(),
                device_name,
                fn_mem_info: unsafe { std::mem::transmute(p_mem) },
                fn_minhash: unsafe { std::mem::transmute(p_mh) },
                fn_chain: unsafe { std::mem::transmute(p_ch) },
            });
        }
        Err(last_err)
    }

    pub fn mem_info_mib(&self) -> Option<(usize, usize)> {
        let mut used = 0usize;
        let mut total = 0usize;
        if unsafe { (self.fn_mem_info)(&mut used, &mut total) } == 0 {
            Some((used, total))
        } else {
            None
        }
    }

    pub fn minhash_all_pairs(
        &self,
        sketches: &[u64],
        lens: &[u32],
        num_reads: u32,
        sketch_len: u32,
        min_shared: u32,
        max_pairs: u32,
    ) -> Result<(Vec<CfCandPair>, bool), String> {
        let mut out = vec![CfCandPair::default(); max_pairs as usize];
        let mut count = 0u32;
        let mut overflow = 0i32;
        let rc = unsafe {
            (self.fn_minhash)(
                sketches.as_ptr(),
                lens.as_ptr(),
                num_reads,
                sketch_len,
                min_shared,
                out.as_mut_ptr(),
                max_pairs,
                &mut count,
                &mut overflow,
            )
        };
        if rc != 0 {
            return Err(format!("cf_cuda_minhash_all_pairs failed with code {rc}"));
        }
        out.truncate(count as usize);
        Ok((out, overflow != 0))
    }

    #[allow(dead_code)]
    pub fn batch_diag_chain(
        &self,
        seed_a: &[u32],
        seed_b: &[u32],
        seed_offsets: &[u32],
        bin_shift: u32,
    ) -> Result<Vec<CfChainResult>, String> {
        let num_pairs = seed_offsets.len().saturating_sub(1) as u32;
        let mut out = vec![CfChainResult::default(); num_pairs as usize];
        let rc = unsafe {
            (self.fn_chain)(
                seed_a.as_ptr(),
                seed_b.as_ptr(),
                seed_offsets.as_ptr(),
                num_pairs,
                bin_shift,
                out.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(format!("cf_cuda_batch_diag_chain failed with code {rc}"));
        }
        Ok(out)
    }
}
