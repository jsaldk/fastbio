use std::ffi::{c_char, c_int, c_void, CString};
use std::path::PathBuf;

const RTLD_NOW: c_int = 2;

extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuOverlapEdge {
    pub q_idx: u32,
    pub t_idx: u32,
    pub s1: u32,
    pub ori: u32, // 0 = same strand (fwd->fwd), 1 = fwd->rc
    pub len: u32,
    pub _pad: u32,
}

type FnInit = unsafe extern "C" fn() -> c_int;
type FnShutdown = unsafe extern "C" fn();
type FnFindOverlaps = unsafe extern "C" fn(
    *const u8,          // seqs_flat (encoded 0..4, fwd then rc)
    *const u32,         // offsets (2 * n_reads + 1)
    u32,                // n_reads
    u32,                // min_overlap
    *const u64,         // bucket_hashes (sorted CSR hash table, cap entries)
    *const u32,         // bucket_offsets (cap + 1)
    *const u32,         // bucket_targets (2 * n_reads)
    u32,                // table_mask (cap - 1)
    u32,                // max_edges_per_read (0 = unlimited)
    u32,                // edge_cap
    *mut GpuOverlapEdge,// out_edges
    *mut u32,           // out_count
) -> c_int;

pub struct GpuCtx {
    handle: *mut c_void,
    fn_find_overlaps: FnFindOverlaps,
    fn_shutdown: FnShutdown,
    pub shim_name: String,
}

unsafe impl Send for GpuCtx {}

impl Drop for GpuCtx {
    fn drop(&mut self) {
        unsafe {
            (self.fn_shutdown)();
            if !self.handle.is_null() {
                dlclose(self.handle);
            }
        }
    }
}

fn candidate_paths() -> Vec<PathBuf> {
    let names = ["libsga_fast_cuda.so", "libsga_fast_cuda_cu12.so"];
    let mut paths = Vec::new();
    if let Ok(env_dir) = std::env::var("SGA_FAST_CUDA_DIR") {
        let p = PathBuf::from(env_dir);
        for n in &names {
            paths.push(p.join(n));
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            for n in &names {
                paths.push(dir.join(n));
            }
            if let Some(parent) = dir.parent() {
                for n in &names {
                    paths.push(parent.join("lib").join(n));
                    paths.push(parent.join("cuda").join(n));
                }
            }
        }
    }
    for n in &names {
        paths.push(PathBuf::from(n));
    }
    paths
}

impl GpuCtx {
    pub fn try_init() -> Result<Self, String> {
        let mut last_err = String::from("no CUDA shim library found");
        for path in candidate_paths() {
            if !path.exists() {
                continue;
            }
            let cpath = match CString::new(path.to_string_lossy().as_bytes()) {
                Ok(c) => c,
                Err(_) => continue,
            };
            unsafe {
                let handle = dlopen(cpath.as_ptr(), RTLD_NOW);
                if handle.is_null() {
                    last_err = format!("dlopen failed for {}", path.display());
                    continue;
                }
                let sym = |name: &str| -> Option<*mut c_void> {
                    let cn = CString::new(name).ok()?;
                    let p = dlsym(handle, cn.as_ptr());
                    if p.is_null() { None } else { Some(p) }
                };
                let (Some(p_init), Some(p_find), Some(p_shut)) = (
                    sym("sga_gpu_init"),
                    sym("sga_gpu_find_exact_overlaps"),
                    sym("sga_gpu_shutdown"),
                ) else {
                    dlclose(handle);
                    last_err = format!("missing symbols in {}", path.display());
                    continue;
                };
                let fn_init: FnInit = std::mem::transmute(p_init);
                let rc = fn_init();
                if rc != 0 {
                    dlclose(handle);
                    last_err = format!("sga_gpu_init returned {} for {}", rc, path.display());
                    continue;
                }
                return Ok(Self {
                    handle,
                    fn_find_overlaps: std::mem::transmute(p_find),
                    fn_shutdown: std::mem::transmute(p_shut),
                    shim_name: path
                        .file_name()
                        .map(|s| s.to_string_lossy().to_string())
                        .unwrap_or_else(|| "unknown".to_string()),
                });
            }
        }
        Err(last_err)
    }

    pub fn find_exact_overlaps(
        &self,
        seqs_flat: &[u8],
        offsets: &[u32],
        n_reads: u32,
        min_overlap: u32,
        bucket_hashes: &[u64],
        bucket_offsets: &[u32],
        bucket_targets: &[u32],
        table_mask: u32,
        max_edges_per_read: u32,
    ) -> Result<Vec<GpuOverlapEdge>, String> {
        let mut edge_cap: usize = (n_reads as usize).saturating_mul(16).max(65536);
        loop {
            let mut out = vec![
                GpuOverlapEdge {
                    q_idx: 0,
                    t_idx: 0,
                    s1: 0,
                    ori: 0,
                    len: 0,
                    _pad: 0,
                };
                edge_cap
            ];
            let mut out_count: u32 = 0;
            let rc = unsafe {
                (self.fn_find_overlaps)(
                    seqs_flat.as_ptr(),
                    offsets.as_ptr(),
                    n_reads,
                    min_overlap,
                    bucket_hashes.as_ptr(),
                    bucket_offsets.as_ptr(),
                    bucket_targets.as_ptr(),
                    table_mask,
                    max_edges_per_read,
                    edge_cap as u32,
                    out.as_mut_ptr(),
                    &mut out_count,
                )
            };
            if rc == 0 {
                let n = out_count as usize;
                if n <= edge_cap {
                    out.truncate(n);
                    return Ok(out);
                }
                edge_cap = n.next_power_of_two().max(edge_cap * 2);
                continue;
            } else if rc == 2 {
                // overflow hint in out_count
                let needed = (out_count as usize).max(edge_cap * 2);
                if needed > 256 * 1024 * 1024 {
                    return Err("GPU overlap buffer exceeded 256M edges".to_string());
                }
                edge_cap = needed;
                continue;
            } else {
                return Err(format!("GPU overlap kernel failed with code {}", rc));
            }
        }
    }
}
