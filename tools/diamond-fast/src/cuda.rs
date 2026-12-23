//! Runtime-loaded dual CUDA 13 / CUDA 12 backend (`dlopen`, zero link-time CUDA dependency).
//!
//! Search order:
//!   1. `$DIAMOND_FAST_CUDA_LIB` (explicit `.so` file path)
//!   2. `$DIAMOND_FAST_CUDA_DIR` (`libdiamond_fast_cuda.so` then `libdiamond_fast_cuda_cu12.so`)
//!   3. Executable directory and `../lib` relative to the executable.

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::{Path, PathBuf};

use crate::align::{SwScoreResult, SwTask, UngappedHit};
use crate::index::{QuerySeedIndex, ShapeDesc};

extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}

const RTLD_NOW: c_int = 2;
const RTLD_LOCAL: c_int = 0;
const ABI: c_int = 4;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct CudaTbTask {
    pub qid: u32,
    pub tid: u32,
    pub center_diag: i32,
    pub band_half: i32,
    pub q_end_hint: i32,
    pub pad: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct CudaAlnStats {
    pub raw_score: i32,
    pub qstart: u32,
    pub qend: u32,
    pub sstart: u32,
    pub send: u32,
    pub aln_len: u32,
    pub nident: u32,
    pub mismatch: u32,
    pub gapopen: u32,
    pub gaps: u32,
    pub positive: u32,
    pub valid: u32,
}

type FnAbi = unsafe extern "C" fn() -> c_int;
type FnErr = unsafe extern "C" fn() -> *const c_char;
type FnOpen = unsafe extern "C" fn(c_int, *mut c_char, c_int, *mut c_int, *mut usize) -> c_int;
type FnClose = unsafe extern "C" fn();
type FnPeak = unsafe extern "C" fn() -> usize;
type FnUploadTargets = unsafe extern "C" fn(*const u8, usize, *const u64, *const u32, u32) -> c_int;
type FnUploadQueries = unsafe extern "C" fn(
    *const u8,
    *const u8,
    *const i8,
    usize,
    *const u64,
    *const u32,
    u32,
    *const ShapeDesc,
    u32,
    *const u64,
    usize,
    *const u32,
    usize,
    *const u64,
    *const u64,
    usize,
    *const i8,
) -> c_int;
type FnSeedUngapped = unsafe extern "C" fn(
    u32,
    u32,
    i32,
    i32,
    *mut UngappedHit,
    u32,
    *mut u32,
) -> c_int;
type FnBandedSw = unsafe extern "C" fn(
    *const SwTask,
    u32,
    i32,
    i32,
    *mut SwScoreResult,
) -> c_int;
type FnBandedTbStats = unsafe extern "C" fn(
    *const CudaTbTask,
    u32,
    i32,
    i32,
    *mut CudaAlnStats,
) -> c_int;

pub struct GpuBackend {
    err: FnErr,
    close: FnClose,
    peak: FnPeak,
    upload_targets: FnUploadTargets,
    upload_queries: FnUploadQueries,
    seed_ungapped: FnSeedUngapped,
    banded_sw: FnBandedSw,
    banded_tb_stats: FnBandedTbStats,
    pub name: String,
    pub sm_count: i32,
    pub total_mem: usize,
    pub lib_path: String,
}

unsafe impl Send for GpuBackend {}
unsafe impl Sync for GpuBackend {}

pub fn gpus_hidden() -> bool {
    match std::env::var("CUDA_VISIBLE_DEVICES") {
        Ok(v) => {
            let t = v.trim();
            t.is_empty() || t == "-1"
        }
        Err(_) => false,
    }
}

fn candidate_libs() -> Vec<PathBuf> {
    let mut libs = Vec::new();
    if let Ok(explicit) = std::env::var("DIAMOND_FAST_CUDA_LIB") {
        let p = PathBuf::from(explicit);
        if p.is_file() {
            libs.push(p);
            return libs;
        }
    }
    let mut dirs = Vec::new();
    if let Ok(d) = std::env::var("DIAMOND_FAST_CUDA_DIR") {
        dirs.push(PathBuf::from(d));
    }
    if let Ok(exe) = std::fs::read_link("/proc/self/exe") {
        if let Some(dir) = exe.parent() {
            dirs.push(dir.to_path_buf());
            dirs.push(dir.join("../lib"));
        }
    }
    for dir in dirs {
        for name in ["libdiamond_fast_cuda.so", "libdiamond_fast_cuda_cu12.so"] {
            let p = dir.join(name);
            if p.exists() {
                libs.push(p);
            }
        }
    }
    libs
}

unsafe fn sym<T: Copy>(h: *mut c_void, name: &str) -> Result<T, String> {
    let c = CString::new(name).unwrap();
    let p = dlsym(h, c.as_ptr());
    if p.is_null() {
        return Err(format!("missing symbol {name}"));
    }
    Ok(std::mem::transmute_copy::<*mut c_void, T>(&p))
}

impl GpuBackend {
    pub fn load(device: i32) -> Result<Self, String> {
        if gpus_hidden() {
            return Err("CUDA_VISIBLE_DEVICES hides all GPUs".into());
        }
        let mut errs = Vec::new();
        for path in candidate_libs() {
            match unsafe { Self::try_open(&path, device) } {
                Ok(g) => return Ok(g),
                Err(e) => errs.push(format!("{}: {e}", path.display())),
            }
        }
        if errs.is_empty() {
            Err("no libdiamond_fast_cuda*.so found (set DIAMOND_FAST_CUDA_LIB or DIAMOND_FAST_CUDA_DIR)".into())
        } else {
            Err(errs.join("; "))
        }
    }

    unsafe fn try_open(path: &Path, device: i32) -> Result<Self, String> {
        let c = CString::new(path.to_string_lossy().as_bytes()).unwrap();
        let h = dlopen(c.as_ptr(), RTLD_NOW | RTLD_LOCAL);
        if h.is_null() {
            let e = dlerror();
            return Err(if e.is_null() {
                "dlopen failed".into()
            } else {
                CStr::from_ptr(e).to_string_lossy().into_owned()
            });
        }
        let abi: FnAbi = sym(h, "df_cuda_abi_version")?;
        if abi() != ABI {
            return Err(format!("CUDA ABI mismatch: {} != {ABI}", abi()));
        }
        let err: FnErr = sym(h, "df_cuda_last_error")?;
        let open: FnOpen = sym(h, "df_cuda_open")?;
        let close: FnClose = sym(h, "df_cuda_close")?;
        let peak: FnPeak = sym(h, "df_cuda_peak_bytes")?;
        let upload_targets: FnUploadTargets = sym(h, "df_cuda_upload_targets")?;
        let upload_queries: FnUploadQueries = sym(h, "df_cuda_upload_queries")?;
        let seed_ungapped: FnSeedUngapped = sym(h, "df_cuda_seed_ungapped")?;
        let banded_sw: FnBandedSw = sym(h, "df_cuda_banded_sw")?;
        let banded_tb_stats: FnBandedTbStats = sym(h, "df_cuda_banded_tb_stats")?;

        let mut name = vec![0 as c_char; 256];
        let mut sm = 0i32;
        let mut total = 0usize;
        if open(device, name.as_mut_ptr(), 256, &mut sm, &mut total) != 0 {
            return Err(CStr::from_ptr(err()).to_string_lossy().into_owned());
        }
        let name = CStr::from_ptr(name.as_ptr()).to_string_lossy().into_owned();
        Ok(GpuBackend {
            err,
            close,
            peak,
            upload_targets,
            upload_queries,
            seed_ungapped,
            banded_sw,
            banded_tb_stats,
            name,
            sm_count: sm,
            total_mem: total,
            lib_path: path.display().to_string(),
        })
    }

    fn last_error(&self) -> String {
        unsafe { CStr::from_ptr((self.err)()).to_string_lossy().into_owned() }
    }

    pub fn peak_bytes(&self) -> usize {
        unsafe { (self.peak)() }
    }

    pub fn upload_targets(&self, t_seqs: &[u8], t_offsets: &[u64], t_lengths: &[u32]) -> Result<(), String> {
        let rc = unsafe {
            (self.upload_targets)(
                t_seqs.as_ptr(),
                t_seqs.len(),
                t_offsets.as_ptr(),
                t_lengths.as_ptr(),
                t_lengths.len() as u32,
            )
        };
        if rc != 0 {
            return Err(self.last_error());
        }
        Ok(())
    }

    pub fn upload_queries(&self, idx: &QuerySeedIndex, mat32: &[i8; 32 * 32]) -> Result<(), String> {
        let rc = unsafe {
            (self.upload_queries)(
                idx.q_seqs.as_ptr(),
                idx.q_red.as_ptr(),
                idx.q_bias.as_ptr(),
                idx.q_seqs.len(),
                idx.q_offsets.as_ptr(),
                idx.q_lengths.as_ptr(),
                idx.q_lengths.len() as u32,
                idx.shapes.as_ptr(),
                idx.shapes.len() as u32,
                idx.bloom_words.as_ptr(),
                idx.bloom_words.len(),
                idx.bucket_starts.as_ptr(),
                idx.bucket_starts.len(),
                idx.entry_keys.as_ptr(),
                idx.entry_vals.as_ptr(),
                idx.entry_keys.len(),
                mat32.as_ptr(),
            )
        };
        if rc != 0 {
            return Err(self.last_error());
        }
        Ok(())
    }

    pub fn seed_ungapped(
        &self,
        t_lo: u32,
        t_hi: u32,
        xdrop_ungap: i32,
        ungapped_cutoff: i32,
        out: &mut Vec<UngappedHit>,
    ) -> Result<(), String> {
        let mut cap = out.capacity().max(2_097_152);
        loop {
            out.clear();
            out.resize(cap, UngappedHit::default());
            let mut cnt = 0u32;
            let rc = unsafe {
                (self.seed_ungapped)(
                    t_lo,
                    t_hi,
                    xdrop_ungap,
                    ungapped_cutoff,
                    out.as_mut_ptr(),
                    cap as u32,
                    &mut cnt,
                )
            };
            match rc {
                0 => {
                    out.truncate(cnt as usize);
                    return Ok(());
                }
                1 => {
                    cap = (cnt as usize).saturating_add(65_536);
                }
                _ => return Err(self.last_error()),
            }
        }
    }

    pub fn banded_sw(
        &self,
        tasks: &[SwTask],
        gap_open: i32,
        gap_extend: i32,
        out: &mut Vec<SwScoreResult>,
    ) -> Result<(), String> {
        out.clear();
        out.resize(tasks.len(), SwScoreResult::default());
        if tasks.is_empty() {
            return Ok(());
        }
        let rc = unsafe {
            (self.banded_sw)(
                tasks.as_ptr(),
                tasks.len() as u32,
                gap_open,
                gap_extend,
                out.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(self.last_error());
        }
        Ok(())
    }

    pub fn banded_tb_stats(
        &self,
        tasks: &[CudaTbTask],
        gap_open: i32,
        gap_extend: i32,
        out: &mut Vec<CudaAlnStats>,
    ) -> Result<(), String> {
        out.clear();
        out.resize(tasks.len(), CudaAlnStats::default());
        if tasks.is_empty() {
            return Ok(());
        }
        let rc = unsafe {
            (self.banded_tb_stats)(
                tasks.as_ptr(),
                tasks.len() as u32,
                gap_open,
                gap_extend,
                out.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(self.last_error());
        }
        Ok(())
    }
}

impl Drop for GpuBackend {
    fn drop(&mut self) {
        unsafe { (self.close)() }
    }
}
