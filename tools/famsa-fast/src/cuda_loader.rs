use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_void};
use std::sync::Mutex;

type MstEdges = (Vec<u32>, Vec<u32>, Vec<f64>);

type InitFn = unsafe extern "C" fn(c_int, *mut c_char, usize, *mut c_int, *mut c_int) -> *mut c_void;
type DestroyFn = unsafe extern "C" fn(*mut c_void);
type BoruvkaFn = unsafe extern "C" fn(
    *mut c_void,
    u32,
    *const u8,
    *const u64,
    *const u32,
    c_int,
    *mut u32,
    *mut u32,
    *mut f64,
) -> c_int;
type DistMatFn = unsafe extern "C" fn(
    *mut c_void,
    u32,
    *const u8,
    *const u64,
    *const u32,
    c_int,
    c_int,
    *mut f32,
) -> c_int;
type QueriesLcsFn = unsafe extern "C" fn(
    *mut c_void,
    u32,
    *const u8,
    *const u64,
    *const u32,
    *const u32,
    u32,
    *mut u32,
) -> c_int;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct FamsaDpTaskDesc {
    pub w1: u32,
    pub w2: u32,
    pub card1: u32,
    pub card2: u32,
    pub c1_off: u64,
    pub s1_off: u64,
    pub c2_off: u64,
    pub s2_off: u64,
    pub path_off: u64,
}

type AlignWaveBatchFn = unsafe extern "C" fn(
    *mut c_void,
    u32,
    *const FamsaDpTaskDesc,
    *const i32, u64,
    *const i64, u64,
    *const i32, u64,
    *const i64, u64,
    i64, i64, i64, i64,
    *mut u8, u64,
    *mut u32,
    *mut i64,
) -> c_int;

type MstExFn = unsafe extern "C" fn(
    *mut c_void,
    u32,
    *const u8,
    *const u64,
    *const u32,
    c_int,
    *mut u32,
    *mut u32,
    *mut f64,
    *mut c_char,
    usize,
    *mut c_char,
    usize,
) -> c_int;

pub struct CudaBackend {
    dl_handle: *mut c_void,
    ctx: *mut c_void,
    pub device_name: String,
    pub cc_major: i32,
    pub cc_minor: i32,
    pub loaded_so: String,
    destroy_fn: DestroyFn,
    boruvka_fn: BoruvkaFn,
    dist_mat_fn: DistMatFn,
    queries_lcs_fn: QueriesLcsFn,
    align_wave_fn: Option<AlignWaveBatchFn>,
    mst_ex_fn: Option<MstExFn>,
    mst_lock: Mutex<()>,
}

unsafe impl Send for CudaBackend {}
unsafe impl Sync for CudaBackend {}

impl Drop for CudaBackend {
    fn drop(&mut self) {
        unsafe {
            if !self.ctx.is_null() {
                (self.destroy_fn)(self.ctx);
            }
            if !self.dl_handle.is_null() {
                libc::dlclose(self.dl_handle);
            }
        }
    }
}

fn candidate_so_paths() -> Vec<String> {
    let mut paths = Vec::new();
    let names = ["libfamsa_cuda.so", "libfamsa_cuda_cu12.so"];

    if let Ok(exe) = std::env::current_exe() {
        let exe_real = std::fs::canonicalize(&exe).unwrap_or(exe);
        if let Some(dir) = exe_real.parent() {
            for name in &names {
                let p = dir.join(name);
                if p.exists() {
                    paths.push(p.to_string_lossy().into_owned());
                }
            }
            if let Some(parent) = dir.parent() {
                for sub in ["lib", "lib64", "."] {
                    for name in &names {
                        let p = parent.join(sub).join(name);
                        if p.exists() {
                            paths.push(p.to_string_lossy().into_owned());
                        }
                    }
                }
            }
        }
    }

    for name in &names {
        paths.push((*name).to_string());
    }

    // Deduplicate preserving order
    let mut uniq = Vec::new();
    for p in paths {
        if !uniq.contains(&p) {
            uniq.push(p);
        }
    }
    uniq
}

impl CudaBackend {
    pub fn try_load(gpu_id: i32) -> Option<Self> {
        if let Ok(vis) = std::env::var("CUDA_VISIBLE_DEVICES") {
            let v = vis.trim();
            if v.is_empty() || v == "-1" || v.eq_ignore_ascii_case("nodevfiles") {
                return None;
            }
        }
        for cand in candidate_so_paths() {
            let c_path = match CString::new(cand.as_str()) {
                Ok(c) => c,
                Err(_) => continue,
            };
            unsafe {
                let handle = libc::dlopen(c_path.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL);
                if handle.is_null() {
                    continue;
                }
                let sym_init = libc::dlsym(handle, c"famsa_cuda_init".as_ptr());
                let sym_destroy = libc::dlsym(handle, c"famsa_cuda_destroy".as_ptr());
                let sym_boruvka = libc::dlsym(handle, c"famsa_cuda_boruvka_mst".as_ptr());
                let sym_dist = libc::dlsym(handle, c"famsa_cuda_dist_matrix_f32".as_ptr());
                let sym_queries = libc::dlsym(handle, c"famsa_cuda_lcs_queries_vs_all".as_ptr());
                let sym_wave = libc::dlsym(handle, c"famsa_cuda_align_wave_batch".as_ptr());
                let sym_mst_ex = libc::dlsym(handle, c"famsa_cuda_mst_ex".as_ptr());

                if sym_init.is_null()
                    || sym_destroy.is_null()
                    || sym_boruvka.is_null()
                    || sym_dist.is_null()
                    || sym_queries.is_null()
                {
                    libc::dlclose(handle);
                    continue;
                }

                let init_fn: InitFn = std::mem::transmute::<*mut c_void, InitFn>(sym_init);
                let destroy_fn: DestroyFn = std::mem::transmute::<*mut c_void, DestroyFn>(sym_destroy);
                let boruvka_fn: BoruvkaFn = std::mem::transmute::<*mut c_void, BoruvkaFn>(sym_boruvka);
                let dist_mat_fn: DistMatFn = std::mem::transmute::<*mut c_void, DistMatFn>(sym_dist);
                let queries_lcs_fn: QueriesLcsFn = std::mem::transmute::<*mut c_void, QueriesLcsFn>(sym_queries);
                let align_wave_fn: Option<AlignWaveBatchFn> = if sym_wave.is_null() {
                    None
                } else {
                    Some(std::mem::transmute::<*mut c_void, AlignWaveBatchFn>(sym_wave))
                };
                let mst_ex_fn: Option<MstExFn> = if sym_mst_ex.is_null() {
                    None
                } else {
                    Some(std::mem::transmute::<*mut c_void, MstExFn>(sym_mst_ex))
                };

                let mut name_buf = [0u8; 256];
                let mut cc_major: c_int = 0;
                let mut cc_minor: c_int = 0;
                let ctx = init_fn(
                    gpu_id as c_int,
                    name_buf.as_mut_ptr() as *mut c_char,
                    name_buf.len(),
                    &mut cc_major,
                    &mut cc_minor,
                );
                if ctx.is_null() {
                    libc::dlclose(handle);
                    continue;
                }
                let device_name = CStr::from_ptr(name_buf.as_ptr() as *const c_char)
                    .to_string_lossy()
                    .into_owned();

                return Some(Self {
                    dl_handle: handle,
                    ctx,
                    device_name,
                    cc_major,
                    cc_minor,
                    loaded_so: cand,
                    destroy_fn,
                    boruvka_fn,
                    dist_mat_fn,
                    queries_lcs_fn,
                    align_wave_fn,
                    mst_ex_fn,
                    mst_lock: Mutex::new(()),
                });
            }
        }
        None
    }

    pub fn boruvka_mst(
        &self,
        n_seqs: u32,
        seqs_flat: &[u8],
        offsets: &[u64],
        lens: &[u32],
        dist_mode: i32,
    ) -> Result<MstEdges, i32> {
        self.mst_with_info(n_seqs, seqs_flat, offsets, lens, dist_mode)
            .map(|(edges, _, _)| edges)
            .map_err(|(rc, _)| rc)
    }

    /// Thread-safe MST call returning `(edges, actual_backend, fallback_or_error_reason)` directly
    /// from per-call caller-owned output buffers (serialized per `CudaBackend` to prevent
    /// default-stream vs stream-capture contention across parallel medoid subtrees).
    pub fn mst_with_info(
        &self,
        n_seqs: u32,
        seqs_flat: &[u8],
        offsets: &[u64],
        lens: &[u32],
        dist_mode: i32,
    ) -> Result<(MstEdges, String, String), (i32, String)> {
        let _guard = self.mst_lock.lock().unwrap_or_else(|e| e.into_inner());
        let m = (n_seqs as usize).saturating_sub(1);
        let mut out_u = vec![0u32; m];
        let mut out_v = vec![0u32; m];
        let mut out_d = vec![0.0f64; m];
        if let Some(f_ex) = self.mst_ex_fn {
            let mut backend_buf = [0u8; 64];
            let mut reason_buf = [0u8; 256];
            let rc = unsafe {
                f_ex(
                    self.ctx,
                    n_seqs,
                    seqs_flat.as_ptr(),
                    offsets.as_ptr(),
                    lens.as_ptr(),
                    dist_mode as c_int,
                    out_u.as_mut_ptr(),
                    out_v.as_mut_ptr(),
                    out_d.as_mut_ptr(),
                    backend_buf.as_mut_ptr() as *mut c_char,
                    backend_buf.len(),
                    reason_buf.as_mut_ptr() as *mut c_char,
                    reason_buf.len(),
                )
            };
            let backend = unsafe {
                CStr::from_ptr(backend_buf.as_ptr() as *const c_char)
                    .to_string_lossy()
                    .into_owned()
            };
            let reason = unsafe {
                CStr::from_ptr(reason_buf.as_ptr() as *const c_char)
                    .to_string_lossy()
                    .into_owned()
            };
            if rc == 0 {
                Ok(((out_u, out_v, out_d), backend, reason))
            } else {
                Err((rc, reason))
            }
        } else {
            let rc = unsafe {
                (self.boruvka_fn)(
                    self.ctx,
                    n_seqs,
                    seqs_flat.as_ptr(),
                    offsets.as_ptr(),
                    lens.as_ptr(),
                    dist_mode as c_int,
                    out_u.as_mut_ptr(),
                    out_v.as_mut_ptr(),
                    out_d.as_mut_ptr(),
                )
            };
            if rc == 0 {
                Ok(((out_u, out_v, out_d), "cuda_mst_legacy".to_string(), String::new()))
            } else {
                Err((rc, String::new()))
            }
        }
    }

    pub fn dist_matrix_f32(
        &self,
        n_seqs: u32,
        seqs_flat: &[u8],
        offsets: &[u64],
        lens: &[u32],
        dist_mode: i32,
        square: bool,
    ) -> Result<Vec<f32>, i32> {
        let n = n_seqs as usize;
        let elems = if square { n * n } else { n * (n.saturating_sub(1)) / 2 };
        let mut out = vec![0.0f32; elems];
        let rc = unsafe {
            (self.dist_mat_fn)(
                self.ctx,
                n_seqs,
                seqs_flat.as_ptr(),
                offsets.as_ptr(),
                lens.as_ptr(),
                dist_mode as c_int,
                if square { 1 } else { 0 },
                out.as_mut_ptr(),
            )
        };
        if rc == 0 {
            Ok(out)
        } else {
            Err(rc)
        }
    }

    pub fn lcs_queries_vs_all(
        &self,
        n_seqs: u32,
        seqs_flat: &[u8],
        offsets: &[u64],
        lens: &[u32],
        query_ids: &[u32],
    ) -> Result<Vec<u32>, i32> {
        let n = n_seqs as usize;
        let q = query_ids.len();
        let mut out = vec![0u32; q * n];
        let rc = unsafe {
            (self.queries_lcs_fn)(
                self.ctx,
                n_seqs,
                seqs_flat.as_ptr(),
                offsets.as_ptr(),
                lens.as_ptr(),
                query_ids.as_ptr(),
                q as u32,
                out.as_mut_ptr(),
            )
        };
        if rc == 0 {
            Ok(out)
        } else {
            Err(rc)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn align_wave_batch(
        &self,
        tasks: &[FamsaDpTaskDesc],
        c1_buf: &[i32],
        c1_cols_total: u64,
        s1_buf: &[i64],
        s1_cols_total: u64,
        c2_buf: &[i32],
        c2_cols_total: u64,
        s2_buf: &[i64],
        s2_cols_total: u64,
        gap_open: i64,
        gap_ext: i64,
        gap_term_open: i64,
        gap_term_ext: i64,
        out_paths: &mut [u8],
        out_path_lens: &mut [u32],
        out_scores: &mut [i64],
    ) -> Result<(), i32> {
        let f = self.align_wave_fn.ok_or(-99)?;
        let rc = unsafe {
            f(
                self.ctx,
                tasks.len() as u32,
                tasks.as_ptr(),
                c1_buf.as_ptr(),
                c1_cols_total,
                s1_buf.as_ptr(),
                s1_cols_total,
                c2_buf.as_ptr(),
                c2_cols_total,
                s2_buf.as_ptr(),
                s2_cols_total,
                gap_open,
                gap_ext,
                gap_term_open,
                gap_term_ext,
                out_paths.as_mut_ptr(),
                out_paths.len() as u64,
                out_path_lens.as_mut_ptr(),
                out_scores.as_mut_ptr(),
            )
        };
        if rc == 0 { Ok(()) } else { Err(rc) }
    }
}
