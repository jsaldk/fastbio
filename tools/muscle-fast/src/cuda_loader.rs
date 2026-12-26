//! Dynamic CUDA loader (`dlopen` of libmuscle_cuda.so CU13 / libmuscle_cuda_cu12.so CU12).
//! Zero hard link dependency on libcudart or libcuda.

use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_void};
use std::path::PathBuf;

use crate::ffi::MfEntry;
use crate::hmm::MfHmm;

type InitFn = unsafe extern "C" fn(c_int, *mut c_char, usize, *mut c_int, *mut c_int) -> *mut c_void;
type DestroyFn = unsafe extern "C" fn(*mut c_void);
type PosteriorsFn = unsafe extern "C" fn(
    *mut c_void,
    *const MfHmm,
    u32,
    *const u8,
    *const u64,
    *const u32,
    *mut f32,
    *mut u64,
    *mut u64,
    *mut *mut u32,
    *mut *mut MfEntry,
    *mut u64,
    *mut u64,
) -> c_int;
type FreeBufFn = unsafe extern "C" fn(*mut c_void);
type ConsistencyFn = unsafe extern "C" fn(
    *mut c_void,
    u32,
    *const u32,
    u32,
    *const u64,
    *const u64,
    *const u32,
    u64,
    *mut MfEntry,
    u64,
) -> c_int;
type PeakVramFn = unsafe extern "C" fn(*mut c_void) -> u64;
type BuildPostFn = unsafe extern "C" fn(
    *mut c_void,
    u32, *const u32, *const u32, u64, *const u64,
    u32, *const u32, *const u32, u64, *const u64,
    u32, u32, *mut f32,
) -> c_int;

pub struct CudaBackend {
    dl_handle: *mut c_void,
    ctx: *mut c_void,
    pub device_name: String,
    pub cc_major: i32,
    pub cc_minor: i32,
    pub loaded_so: String,
    destroy_fn: DestroyFn,
    posteriors_fn: PosteriorsFn,
    free_buf_fn: FreeBufFn,
    consistency_fn: ConsistencyFn,
    peak_vram_fn: Option<PeakVramFn>,
    build_post_fn: Option<BuildPostFn>,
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
    let names = ["libmuscle_cuda.so", "libmuscle_cuda_cu12.so"];

    if let Ok(env_so) = std::env::var("MUSCLE_CUDA_SO") {
        if !env_so.is_empty() {
            paths.push(env_so);
        }
    }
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
    // A standalone build already carries its own shims. Never search the
    // working directory or system path for a replacement after a failed probe.
    if option_env!("FASTBIO_SHIM_LOCATOR").is_some() {
        return paths;
    }
    if let Ok(cwd) = std::env::current_dir() {
        for sub in ["", "lib", "target/release", "target/debug"] {
            for name in &names {
                let p = if sub.is_empty() {
                    cwd.join(name)
                } else {
                    cwd.join(sub).join(name)
                };
                if p.exists() {
                    let s = p.to_string_lossy().into_owned();
                    if !paths.contains(&s) {
                        paths.push(s);
                    }
                }
            }
        }
    }
    for name in &names {
        let s = (*name).to_string();
        if !paths.contains(&s) {
            paths.push(s);
        }
    }
    let _ = PathBuf::new();
    paths
}

pub type PosteriorsOutput = (Vec<f32>, Vec<u64>, Vec<u64>, Vec<u32>, Vec<MfEntry>);

impl CudaBackend {
    pub fn try_load(gpu_id: i32) -> Option<Self> {
        if let Ok(v) = std::env::var("CUDA_VISIBLE_DEVICES") {
            let trimmed = v.trim();
            if trimmed.is_empty() || trimmed == "-1" || trimmed.eq_ignore_ascii_case("none") {
                return None;
            }
        }
        for path in candidate_so_paths() {
            let cpath = match CString::new(path.as_str()) {
                Ok(c) => c,
                Err(_) => continue,
            };
            unsafe {
                let handle = libc::dlopen(cpath.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL);
                if handle.is_null() {
                    continue;
                }
                let sym = |name: &str| -> *mut c_void {
                    let cn = CString::new(name).unwrap();
                    libc::dlsym(handle, cn.as_ptr())
                };
                let p_init = sym("mf_cuda_init");
                let p_destroy = sym("mf_cuda_destroy");
                let p_post = sym("mf_cuda_posteriors");
                let p_free = sym("mf_cuda_free_host");
                let p_cons = sym("mf_cuda_consistency");
                let p_vram = sym("mf_cuda_peak_vram");
                let p_bpost = sym("mf_cuda_build_post");
                if p_init.is_null() || p_destroy.is_null() || p_post.is_null() || p_free.is_null() || p_cons.is_null() {
                    libc::dlclose(handle);
                    continue;
                }
                let init_fn: InitFn = std::mem::transmute(p_init);
                let destroy_fn: DestroyFn = std::mem::transmute(p_destroy);
                let posteriors_fn: PosteriorsFn = std::mem::transmute(p_post);
                let free_buf_fn: FreeBufFn = std::mem::transmute(p_free);
                let consistency_fn: ConsistencyFn = std::mem::transmute(p_cons);
                let peak_vram_fn: Option<PeakVramFn> = if p_vram.is_null() {
                    None
                } else {
                    Some(std::mem::transmute::<*mut c_void, PeakVramFn>(p_vram))
                };
                let build_post_fn: Option<BuildPostFn> = if p_bpost.is_null() {
                    None
                } else {
                    Some(std::mem::transmute::<*mut c_void, BuildPostFn>(p_bpost))
                };

                let mut name_buf = [0i8; 256];
                let mut maj: c_int = 0;
                let mut min: c_int = 0;
                let ctx = init_fn(gpu_id as c_int, name_buf.as_mut_ptr(), name_buf.len(), &mut maj, &mut min);
                if ctx.is_null() {
                    libc::dlclose(handle);
                    continue;
                }
                let device_name = CStr::from_ptr(name_buf.as_ptr()).to_string_lossy().into_owned();
                return Some(Self {
                    dl_handle: handle,
                    ctx,
                    device_name,
                    cc_major: maj as i32,
                    cc_minor: min as i32,
                    loaded_so: path,
                    destroy_fn,
                    posteriors_fn,
                    free_buf_fn,
                    consistency_fn,
                    peak_vram_fn,
                    build_post_fn,
                });
            }
        }
        None
    }

    pub fn peak_vram_bytes(&self) -> u64 {
        if let Some(f) = self.peak_vram_fn {
            unsafe { f(self.ctx) }
        } else {
            0
        }
    }

    /// Compute all pairwise posteriors + EA matrix on GPU.
    /// Returns (ea_mat[n*n], row_off, ent_off, offsets, entries).
    pub fn calc_posteriors(
        &self,
        hmm: &MfHmm,
        seqs_flat: &[u8],
        seq_off: &[u64],
        seq_len: &[u32],
    ) -> Result<PosteriorsOutput, String> {
        let n = seq_len.len();
        let npairs = (n * (n - 1)) / 2;
        let mut ea_mat = vec![0.0f32; n * n];
        let mut row_off = vec![0u64; npairs];
        let mut ent_off = vec![0u64; npairs];
        let mut out_offsets: *mut u32 = std::ptr::null_mut();
        let mut out_entries: *mut MfEntry = std::ptr::null_mut();
        let mut total_off: u64 = 0;
        let mut total_ent: u64 = 0;
        let rc = unsafe {
            (self.posteriors_fn)(
                self.ctx,
                hmm as *const MfHmm,
                n as u32,
                seqs_flat.as_ptr(),
                seq_off.as_ptr(),
                seq_len.as_ptr(),
                ea_mat.as_mut_ptr(),
                row_off.as_mut_ptr(),
                ent_off.as_mut_ptr(),
                &mut out_offsets,
                &mut out_entries,
                &mut total_off,
                &mut total_ent,
            )
        };
        if rc != 0 {
            return Err(format!("mf_cuda_posteriors failed with rc={}", rc));
        }
        let offsets = unsafe { std::slice::from_raw_parts(out_offsets, total_off as usize).to_vec() };
        let entries = unsafe { std::slice::from_raw_parts(out_entries, total_ent as usize).to_vec() };
        unsafe {
            (self.free_buf_fn)(out_offsets as *mut c_void);
            (self.free_buf_fn)(out_entries as *mut c_void);
        }
        Ok((ea_mat, row_off, ent_off, offsets, entries))
    }

    /// Run `iters` iterations of sparse ProbCons consistency transformation on GPU in place.
    #[allow(clippy::too_many_arguments)]
    pub fn run_consistency(
        &self,
        n: usize,
        seq_len: &[u32],
        iters: u32,
        row_off: &[u64],
        ent_off: &[u64],
        offsets: &[u32],
        entries: &mut [MfEntry],
    ) -> Result<(), String> {
        let rc = unsafe {
            (self.consistency_fn)(
                self.ctx,
                n as u32,
                seq_len.as_ptr(),
                iters,
                row_off.as_ptr(),
                ent_off.as_ptr(),
                offsets.as_ptr(),
                offsets.len() as u64,
                entries.as_mut_ptr(),
                entries.len() as u64,
            )
        };
        if rc != 0 {
            return Err(format!("mf_cuda_consistency failed with rc={}", rc));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn build_post(
        &self,
        smi1: &[u32],
        p2c1: &[u32],
        p2c1_off: &[u64],
        smi2: &[u32],
        p2c2: &[u32],
        p2c2_off: &[u64],
        c1: usize,
        c2: usize,
        post_out: &mut [f32],
    ) -> bool {
        let f = match self.build_post_fn {
            Some(f) => f,
            None => return false,
        };
        let rc = unsafe {
            f(
                self.ctx,
                smi1.len() as u32,
                smi1.as_ptr(),
                p2c1.as_ptr(),
                p2c1.len() as u64,
                p2c1_off.as_ptr(),
                smi2.len() as u32,
                smi2.as_ptr(),
                p2c2.as_ptr(),
                p2c2.len() as u64,
                p2c2_off.as_ptr(),
                c1 as u32,
                c2 as u32,
                post_out.as_mut_ptr(),
            )
        };
        rc == 0
    }
}
