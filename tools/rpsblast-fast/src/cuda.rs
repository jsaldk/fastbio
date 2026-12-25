//! Runtime dlopen loader for dual CUDA 13 (`librpsblast_fast_cuda.so`) and
//! CUDA 12 (`librpsblast_fast_cuda_cu12.so`) shims.
//! Default `--device cpu` never invokes `dlopen` and opens ZERO CUDA/NVIDIA libraries.

use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_void};
use std::path::PathBuf;

const RTLD_NOW: c_int = 2;
const RTLD_LOCAL: c_int = 0;

extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct RpsCudaHit {
    pub query_idx: u32,
    pub prof_id: u32,
    pub q_start: i32,
    pub q_end: i32,
    pub s_start: i32,
    pub s_end: i32,
    pub ungapped_score: i32,
    pub gapped_score: i32,
}

type FnProbe = unsafe extern "C" fn(*mut i32, *mut c_char, i32) -> i32;
type FnDbUpload = unsafe extern "C" fn(
    *const i32,
    u32,
    *const u32,
    u32,
    *const u32,
    u32,
    *const u32,
    *const u32,
    *const u32,
    *const u16,
    u32,
    *mut *mut c_void,
) -> i32;
type FnDbFree = unsafe extern "C" fn(*mut c_void);
type FnSearchBatch = unsafe extern "C" fn(
    *mut c_void,
    *const u8,
    u32,
    *const u32,
    *const u32,
    *const i32,
    *const i32,
    u32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    *mut RpsCudaHit,
    u32,
    *mut u32,
) -> i32;

pub struct CudaBackend {
    lib_handle: *mut c_void,
    pub lib_path: String,
    pub device_name: String,
    fn_db_upload: FnDbUpload,
    fn_db_free: FnDbFree,
    fn_search_batch: FnSearchBatch,
}

unsafe impl Send for CudaBackend {}
unsafe impl Sync for CudaBackend {}

impl Drop for CudaBackend {
    fn drop(&mut self) {
        if !self.lib_handle.is_null() {
            unsafe {
                dlclose(self.lib_handle);
            }
        }
    }
}

pub struct CudaDbHandle<'a> {
    backend: &'a CudaBackend,
    raw: *mut c_void,
}

impl<'a> Drop for CudaDbHandle<'a> {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { (self.backend.fn_db_free)(self.raw) };
        }
    }
}

fn candidate_lib_paths() -> Vec<PathBuf> {
    let mut out = Vec::new();
    let names = ["librpsblast_fast_cuda.so", "librpsblast_fast_cuda_cu12.so"];

    if let Ok(explicit) = std::env::var("RPSBLAST_FAST_CUDA_LIB") {
        let p = PathBuf::from(explicit);
        if p.exists() {
            out.push(p);
        }
    }

    if let Ok(exe) = std::env::current_exe() {
        let exe = std::fs::canonicalize(&exe).unwrap_or(exe);
        if let Some(dir) = exe.parent() {
            for name in &names {
                out.push(dir.join("../lib").join(name));
                out.push(dir.join(name));
            }
        }
    }
    for name in &names {
        out.push(PathBuf::from(name));
    }
    out
}

impl CudaBackend {
    pub fn try_load() -> Result<Self, String> {
        // Respect CUDA_VISIBLE_DEVICES="" cleanly without error noise
        if let Ok(v) = std::env::var("CUDA_VISIBLE_DEVICES") {
            let t = v.trim();
            if t.is_empty() || t == "-1" || t.eq_ignore_ascii_case("none") {
                return Err("no CUDA devices visible (CUDA_VISIBLE_DEVICES disabled)".into());
            }
        }

        let mut tried = Vec::new();
        for cand in candidate_lib_paths() {
            let path_str = cand.to_string_lossy().to_string();
            if cand.is_absolute() && !cand.exists() {
                continue;
            }
            tried.push(path_str.clone());
            let cpath = match CString::new(path_str.clone()) {
                Ok(c) => c,
                Err(_) => continue,
            };
            let handle = unsafe { dlopen(cpath.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
            if handle.is_null() {
                continue;
            }
            let sym = |name: &str| -> *mut c_void {
                let cn = CString::new(name).unwrap();
                unsafe { dlsym(handle, cn.as_ptr()) }
            };
            let p_probe = sym("rps_cuda_probe");
            let p_up = sym("rps_cuda_db_upload");
            let p_free = sym("rps_cuda_db_free");
            let p_search = sym("rps_cuda_search_batch");
            if p_probe.is_null() || p_up.is_null() || p_free.is_null() || p_search.is_null() {
                unsafe { dlclose(handle) };
                continue;
            }

            let fn_probe: FnProbe = unsafe { std::mem::transmute(p_probe) };
            let mut dev_count = 0i32;
            let mut name_buf = [0u8; 256];
            let rc = unsafe {
                fn_probe(
                    &mut dev_count,
                    name_buf.as_mut_ptr() as *mut c_char,
                    name_buf.len() as i32,
                )
            };
            if rc == 0 && dev_count > 0 {
                let dev_name = unsafe {
                    CStr::from_ptr(name_buf.as_ptr() as *const c_char)
                        .to_string_lossy()
                        .to_string()
                };
                return Ok(Self {
                    lib_handle: handle,
                    lib_path: path_str,
                    device_name: dev_name,
                    fn_db_upload: unsafe { std::mem::transmute::<*mut c_void, FnDbUpload>(p_up) },
                    fn_db_free: unsafe { std::mem::transmute::<*mut c_void, FnDbFree>(p_free) },
                    fn_search_batch: unsafe { std::mem::transmute::<*mut c_void, FnSearchBatch>(p_search) },
                });
            }
            unsafe { dlclose(handle) };
        }
        Err(format!(
            "failed to load CUDA backend or no GPU available (tried: {})",
            tried.join(", ")
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn upload_db(
        &self,
        pssm: &[i32],
        total_cols: u32,
        prof_offsets: &[u32],
        num_profs: u32,
        col_to_prof: &[u32],
        chunk_col_starts: &[u32],
        chunk_col_ends: &[u32],
        chunk_lut_offsets: &[u32],
        chunk_lut_hits_u16: &[u16],
    ) -> Result<CudaDbHandle<'_>, String> {
        let mut raw: *mut c_void = std::ptr::null_mut();
        let rc = unsafe {
            (self.fn_db_upload)(
                pssm.as_ptr(),
                total_cols,
                prof_offsets.as_ptr(),
                num_profs,
                col_to_prof.as_ptr(),
                chunk_col_starts.len() as u32,
                chunk_col_starts.as_ptr(),
                chunk_col_ends.as_ptr(),
                chunk_lut_offsets.as_ptr(),
                chunk_lut_hits_u16.as_ptr(),
                chunk_lut_hits_u16.len() as u32,
                &mut raw,
            )
        };
        if rc != 0 || raw.is_null() {
            return Err(format!("CUDA db upload failed (rc={rc})"));
        }
        Ok(CudaDbHandle { backend: self, raw })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn search_batch(
        &self,
        db: &CudaDbHandle<'_>,
        qseqs: &[u8],
        q_offsets: &[u32],
        q_lens: &[u32],
        q_ungap_cutoffs: &[i32],
        q_gap_cutoffs: &[i32],
        window_size: i32,
        xdrop_ungap: i32,
        run_gapped_filter: bool,
        gap_open: i32,
        gap_extend: i32,
        xdrop_gap: i32,
    ) -> Result<Vec<RpsCudaHit>, String> {
        let mut cap: u32 = ((q_lens.len() as u32).saturating_mul(256)).max(262_144);
        loop {
            let mut hits = vec![RpsCudaHit::default(); cap as usize];
            let mut total_found = 0u32;
            let rc = unsafe {
                (self.fn_search_batch)(
                    db.raw,
                    qseqs.as_ptr(),
                    qseqs.len() as u32,
                    q_offsets.as_ptr(),
                    q_lens.as_ptr(),
                    q_ungap_cutoffs.as_ptr(),
                    q_gap_cutoffs.as_ptr(),
                    q_lens.len() as u32,
                    window_size,
                    xdrop_ungap,
                    if run_gapped_filter { 1 } else { 0 },
                    gap_open,
                    gap_extend,
                    xdrop_gap,
                    hits.as_mut_ptr(),
                    cap,
                    &mut total_found,
                )
            };
            if rc < 0 {
                return Err(format!("CUDA search_batch failed (rc={rc})"));
            }
            if total_found <= cap {
                hits.truncate(total_found as usize);
                return Ok(hits);
            }
            cap = total_found.saturating_add(16384);
        }
    }
}
