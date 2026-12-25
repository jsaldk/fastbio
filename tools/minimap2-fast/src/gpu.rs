//! dlopen-based Dual CUDA 13 / CUDA 12 GPU backend for minimap2-fast.
//! Links zero CUDA libraries at compile time; probes MINIMAP2_FAST_CUDA_LIB,
//! libminimap2_fast_cuda.so (CU13), and libminimap2_fast_cuda_cu12.so (CU12),
//! falling back seamlessly to CPU SIMD if unavailable.

use crate::cli::DeviceMode;
use crate::simd::{Mm2AlignParams, Mm2AlignResult, Mm2ChainParams};
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::PathBuf;
use std::sync::Mutex;

extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

const RTLD_NOW: c_int = 2;
const LIB_CU13: &str = "libminimap2_fast_cuda.so";
const LIB_CU12: &str = "libminimap2_fast_cuda_cu12.so";

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Mm2AlignTask {
    pub q_off: u32,
    pub t_off: u32,
    pub cigar_off: u32,
    pub cigar_cap: u32,
    pub qlen: i32,
    pub tlen: i32,
    pub band: i32,
    pub mode: i32,
}

#[repr(C)]
struct Mm2GpuDeviceInfoRaw {
    name: [c_char; 128],
    cc_major: i32,
    cc_minor: i32,
    sms: i32,
    runtime_ver: i32,
    driver_ver: i32,
    total_mem: u64,
    free_mem: u64,
}

type FnDevCount = unsafe extern "C" fn(*mut i32) -> i32;
type FnFlavor = unsafe extern "C" fn() -> *const c_char;
type FnDevInfo = unsafe extern "C" fn(i32, *mut Mm2GpuDeviceInfoRaw) -> i32;
type FnCtxCreate = unsafe extern "C" fn(i32, *mut i32) -> *mut c_void;
type FnCtxDestroy = unsafe extern "C" fn(*mut c_void);
type FnUploadIndex = unsafe extern "C" fn(
    *mut c_void,
    *const u64,
    *const u64,
    usize,
    *const u64,
    usize,
    i32,
    i32,
) -> i32;
type FnSeedCountBatch = unsafe extern "C" fn(
    *mut c_void,
    *const u8,
    usize,
    *const u32,
    i32,
    *mut u32,
) -> i32;
type FnSeedEmitChainBatch = unsafe extern "C" fn(
    *mut c_void,
    i32,
    *const u32,
    *const u32,
    i32,
    *const u32,
    i32,
    i32,
    *const Mm2ChainParams,
    *mut u32,
    *mut u64,
    *mut i32,
    *mut i32,
    *mut i32,
    *mut i32,
    *mut i32,
) -> i32;
type FnChainBatch = unsafe extern "C" fn(
    *mut c_void,
    i32,
    *const u32,
    *const u32,
    i32,
    *const u32,
    i32,
    *const u64,
    *const i32,
    *const i32,
    *const i32,
    i32,
    *const Mm2ChainParams,
    *mut i32,
    *mut i32,
) -> i32;
type FnAlignBatch = unsafe extern "C" fn(
    *mut c_void,
    *const u8,
    usize,
    *const u8,
    usize,
    *const Mm2AlignTask,
    i32,
    *const Mm2AlignParams,
    i32,
    i32,
    *mut u32,
    usize,
    *mut Mm2AlignResult,
) -> i32;

#[derive(Clone, Debug)]
pub struct GpuInfo {
    pub name: String,
    pub flavor: String,
    pub lib_path: PathBuf,
    pub cc_major: i32,
    pub cc_minor: i32,
    pub sms: i32,
    pub runtime_ver: i32,
    pub driver_ver: i32,
    pub total_mem: u64,
    pub free_mem: u64,
}

pub struct GpuBackend {
    handle: *mut c_void,
    ctx: Mutex<*mut c_void>,
    fn_ctx_destroy: FnCtxDestroy,
    fn_upload_index: FnUploadIndex,
    fn_seed_count_batch: FnSeedCountBatch,
    fn_seed_emit_chain_batch: FnSeedEmitChainBatch,
    fn_chain_batch: FnChainBatch,
    fn_align_batch: FnAlignBatch,
    pub info: GpuInfo,
}

unsafe impl Send for GpuBackend {}
unsafe impl Sync for GpuBackend {}

impl Drop for GpuBackend {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.ctx.lock() {
            if !guard.is_null() {
                unsafe {
                    (self.fn_ctx_destroy)(*guard);
                }
                *guard = std::ptr::null_mut();
            }
        }
        if !self.handle.is_null() {
            unsafe {
                dlclose(self.handle);
            }
            self.handle = std::ptr::null_mut();
        }
    }
}

fn candidate_lib_paths() -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Ok(env_path) = std::env::var("MINIMAP2_FAST_CUDA_LIB") {
        let trimmed = env_path.trim();
        if !trimmed.is_empty() {
            out.push(PathBuf::from(trimmed));
            return out;
        }
    }
    let names = [LIB_CU13, LIB_CU12];
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            for n in &names {
                out.push(dir.join(n));
                out.push(dir.join("lib").join(n));
                if let Some(parent) = dir.parent() {
                    out.push(parent.join("lib").join(n));
                    out.push(parent.join(n));
                }
            }
        }
    }
    for n in &names {
        out.push(PathBuf::from(n));
    }
    out
}

unsafe fn load_sym<T>(handle: *mut c_void, name: &str) -> Result<T, String> {
    let c = CString::new(name).unwrap();
    let ptr = dlsym(handle, c.as_ptr());
    if ptr.is_null() {
        return Err(format!("missing symbol '{name}'"));
    }
    Ok(std::mem::transmute_copy::<*mut c_void, T>(&ptr))
}

impl GpuBackend {
    /// Attempt to initialize the dual CUDA 13/12 backend for `device_id`.
    /// Returns `Ok(Some(backend))` on success, `Ok(None)` in `Auto` mode if unavailable,
    /// or `Err(...)` in explicit `Gpu` mode if no working CUDA device/lib is found.
    pub fn try_init(mode: DeviceMode, device_id: i32) -> Result<Option<Self>, String> {
        if mode == DeviceMode::Cpu {
            return Ok(None);
        }
        if let Ok(cvd) = std::env::var("CUDA_VISIBLE_DEVICES") {
            if cvd.trim().is_empty() {
                return if mode == DeviceMode::Gpu {
                    Err("[ERROR] --device gpu requested, but CUDA_VISIBLE_DEVICES is empty".into())
                } else {
                    Ok(None)
                };
            }
        }

        let candidates = candidate_lib_paths();
        let mut last_err = String::from("no CUDA shared library found");

        for path in candidates {
            if path.is_absolute() && !path.exists() {
                continue;
            }
            let cpath = match CString::new(path.to_string_lossy().as_bytes()) {
                Ok(c) => c,
                Err(_) => continue,
            };
            let handle = unsafe { dlopen(cpath.as_ptr(), RTLD_NOW) };
            if handle.is_null() {
                last_err = format!("dlopen failed for {}", path.display());
                continue;
            }
            match unsafe { Self::init_from_handle(handle, path.clone(), device_id) } {
                Ok(backend) => return Ok(Some(backend)),
                Err(e) => {
                    unsafe {
                        dlclose(handle);
                    }
                    last_err = format!("{}: {}", path.display(), e);
                }
            }
        }

        if mode == DeviceMode::Gpu {
            Err(format!("[ERROR] failed to initialize GPU backend: {last_err}"))
        } else {
            Ok(None)
        }
    }

    unsafe fn init_from_handle(
        handle: *mut c_void,
        lib_path: PathBuf,
        device_id: i32,
    ) -> Result<Self, String> {
        let fn_dev_count: FnDevCount = load_sym(handle, "mm2_cuda_device_count")?;
        let fn_flavor: FnFlavor = load_sym(handle, "mm2_cuda_flavor")?;
        let fn_dev_info: FnDevInfo = load_sym(handle, "mm2_cuda_device_info")?;
        let fn_ctx_create: FnCtxCreate = load_sym(handle, "mm2_cuda_ctx_create")?;
        let fn_ctx_destroy: FnCtxDestroy = load_sym(handle, "mm2_cuda_ctx_destroy")?;
        let fn_upload_index: FnUploadIndex = load_sym(handle, "mm2_cuda_upload_index")?;
        let fn_seed_count_batch: FnSeedCountBatch = load_sym(handle, "mm2_cuda_seed_count_batch")?;
        let fn_seed_emit_chain_batch: FnSeedEmitChainBatch =
            load_sym(handle, "mm2_cuda_seed_emit_and_chain_batch")?;
        let fn_chain_batch: FnChainBatch = load_sym(handle, "mm2_cuda_chain_dp_batch")?;
        let fn_align_batch: FnAlignBatch = load_sym(handle, "mm2_cuda_ksw2_extd2_batch")?;

        let mut count = 0i32;
        let rc = fn_dev_count(&mut count);
        if rc != 0 || count <= 0 {
            return Err(format!("no CUDA devices available (rc={rc}, count={count})"));
        }
        if device_id < 0 || device_id >= count {
            return Err(format!("invalid --gpu {} (available: 0..{})", device_id, count));
        }

        let mut raw_info = std::mem::zeroed::<Mm2GpuDeviceInfoRaw>();
        let rc = fn_dev_info(device_id, &mut raw_info);
        if rc != 0 {
            return Err(format!("device_info failed (rc={rc})"));
        }

        // Check driver supports this CUDA runtime version
        if raw_info.driver_ver < raw_info.runtime_ver {
            return Err(format!(
                "driver version {} < runtime version {}",
                raw_info.driver_ver, raw_info.runtime_ver
            ));
        }

        let mut err = 0i32;
        let ctx = fn_ctx_create(device_id, &mut err);
        if ctx.is_null() || err != 0 {
            return Err(format!("ctx_create failed (rc={err})"));
        }

        let name = CStr::from_ptr(raw_info.name.as_ptr())
            .to_string_lossy()
            .into_owned();
        let flavor = CStr::from_ptr(fn_flavor())
            .to_string_lossy()
            .into_owned();

        Ok(Self {
            handle,
            ctx: Mutex::new(ctx),
            fn_ctx_destroy,
            fn_upload_index,
            fn_seed_count_batch,
            fn_seed_emit_chain_batch,
            fn_chain_batch,
            fn_align_batch,
            info: GpuInfo {
                name,
                flavor,
                lib_path,
                cc_major: raw_info.cc_major,
                cc_minor: raw_info.cc_minor,
                sms: raw_info.sms,
                runtime_ver: raw_info.runtime_ver,
                driver_ver: raw_info.driver_ver,
                total_mem: raw_info.total_mem,
                free_mem: raw_info.free_mem,
            },
        })
    }

    pub fn upload_index(
        &self,
        ht_keys: &[u64],
        ht_vals: &[u64],
        positions: &[u64],
        k: i32,
        w: i32,
    ) -> Result<(), String> {
        let guard = self.ctx.lock().map_err(|_| "GPU mutex poisoned".to_string())?;
        let rc = unsafe {
            (self.fn_upload_index)(
                *guard,
                ht_keys.as_ptr(),
                ht_vals.as_ptr(),
                ht_keys.len(),
                if positions.is_empty() {
                    std::ptr::null()
                } else {
                    positions.as_ptr()
                },
                positions.len(),
                k,
                w,
            )
        };
        if rc != 0 {
            Err(format!("mm2_cuda_upload_index failed (rc={rc})"))
        } else {
            Ok(())
        }
    }

    /// Full GPU-resident sketching + hash seeding + heapsort + dedup + chaining DP!
    /// Returns `(offsets, dedup_lens, rid_rev, x, y, w, out_f, out_p)`.
    #[allow(clippy::type_complexity)]
    pub fn seed_and_chain_batch(
        &self,
        q_nt4_flat: &[u8],
        q_offs: &[u32],
        params: &Mm2ChainParams,
    ) -> Result<
        (
            Vec<u32>,
            Vec<u32>,
            Vec<u64>,
            Vec<i32>,
            Vec<i32>,
            Vec<i32>,
            Vec<i32>,
            Vec<i32>,
        ),
        String,
    > {
        let n_reads = q_offs.len().saturating_sub(1);
        if n_reads == 0 {
            return Ok((
                vec![0],
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
            ));
        }
        let guard = self.ctx.lock().map_err(|_| "GPU mutex poisoned".to_string())?;
        let mut raw_cnts = vec![0u32; n_reads];
        let rc = unsafe {
            (self.fn_seed_count_batch)(
                *guard,
                if q_nt4_flat.is_empty() {
                    std::ptr::null()
                } else {
                    q_nt4_flat.as_ptr()
                },
                q_nt4_flat.len(),
                q_offs.as_ptr(),
                n_reads as i32,
                raw_cnts.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(format!("mm2_cuda_seed_count_batch failed (rc={rc})"));
        }

        let mut offsets = Vec::with_capacity(n_reads + 1);
        let mut small_ids = Vec::new();
        let mut large_ids = Vec::new();
        let mut cur = 0u32;
        offsets.push(0u32);
        for (r, &c) in raw_cnts.iter().enumerate() {
            if c > 0 {
                if c <= 256 {
                    small_ids.push(r as u32);
                } else {
                    large_ids.push(r as u32);
                }
            }
            cur += c;
            offsets.push(cur);
        }

        let total = cur as usize;
        let mut dedup_lens = vec![0u32; n_reads];
        let mut rid_rev = vec![0u64; total];
        let mut x = vec![0i32; total];
        let mut y = vec![0i32; total];
        let mut w = vec![0i32; total];
        let mut out_f = vec![0i32; total];
        let mut out_p = vec![-1i32; total];

        if total == 0 {
            return Ok((offsets, dedup_lens, rid_rev, x, y, w, out_f, out_p));
        }

        let rc = unsafe {
            (self.fn_seed_emit_chain_batch)(
                *guard,
                n_reads as i32,
                offsets.as_ptr(),
                if small_ids.is_empty() {
                    std::ptr::null()
                } else {
                    small_ids.as_ptr()
                },
                small_ids.len() as i32,
                if large_ids.is_empty() {
                    std::ptr::null()
                } else {
                    large_ids.as_ptr()
                },
                large_ids.len() as i32,
                total as i32,
                params,
                dedup_lens.as_mut_ptr(),
                rid_rev.as_mut_ptr(),
                x.as_mut_ptr(),
                y.as_mut_ptr(),
                w.as_mut_ptr(),
                out_f.as_mut_ptr(),
                out_p.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(format!("mm2_cuda_seed_emit_and_chain_batch failed (rc={rc})"));
        }

        Ok((offsets, dedup_lens, rid_rev, x, y, w, out_f, out_p))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn chain_dp_batch(
        &self,
        offsets: &[u32],
        small_ids: &[u32],
        large_ids: &[u32],
        rid_rev: &[u64],
        x: &[i32],
        y: &[i32],
        w: &[i32],
        params: &Mm2ChainParams,
        out_f: &mut [i32],
        out_p: &mut [i32],
    ) -> Result<(), String> {
        let n_reads = offsets.len().saturating_sub(1);
        let total_anchors = rid_rev.len();
        if n_reads == 0 || total_anchors == 0 {
            return Ok(());
        }
        let guard = self.ctx.lock().map_err(|_| "GPU mutex poisoned".to_string())?;
        let rc = unsafe {
            (self.fn_chain_batch)(
                *guard,
                n_reads as i32,
                offsets.as_ptr(),
                if small_ids.is_empty() {
                    std::ptr::null()
                } else {
                    small_ids.as_ptr()
                },
                small_ids.len() as i32,
                if large_ids.is_empty() {
                    std::ptr::null()
                } else {
                    large_ids.as_ptr()
                },
                large_ids.len() as i32,
                rid_rev.as_ptr(),
                x.as_ptr(),
                y.as_ptr(),
                w.as_ptr(),
                total_anchors as i32,
                params,
                out_f.as_mut_ptr(),
                out_p.as_mut_ptr(),
            )
        };
        if rc != 0 {
            Err(format!("mm2_cuda_chain_dp_batch failed (rc={rc})"))
        } else {
            Ok(())
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ksw2_extd2_batch(
        &self,
        q_pool: &[u8],
        t_pool: &[u8],
        tasks: &[Mm2AlignTask],
        base_params: &Mm2AlignParams,
        max_qlen_hint: i32,
        max_tb_bytes_hint: i32,
        cigar_pool: &mut [u32],
        results: &mut [Mm2AlignResult],
    ) -> Result<(), String> {
        if tasks.is_empty() {
            return Ok(());
        }
        let guard = self.ctx.lock().map_err(|_| "GPU mutex poisoned".to_string())?;
        let rc = unsafe {
            (self.fn_align_batch)(
                *guard,
                if q_pool.is_empty() {
                    std::ptr::null()
                } else {
                    q_pool.as_ptr()
                },
                q_pool.len(),
                if t_pool.is_empty() {
                    std::ptr::null()
                } else {
                    t_pool.as_ptr()
                },
                t_pool.len(),
                tasks.as_ptr(),
                tasks.len() as i32,
                base_params,
                max_qlen_hint,
                max_tb_bytes_hint,
                if cigar_pool.is_empty() {
                    std::ptr::null_mut()
                } else {
                    cigar_pool.as_mut_ptr()
                },
                cigar_pool.len(),
                results.as_mut_ptr(),
            )
        };
        if rc != 0 {
            Err(format!("mm2_cuda_ksw2_extd2_batch failed (rc={rc})"))
        } else {
            Ok(())
        }
    }
}
