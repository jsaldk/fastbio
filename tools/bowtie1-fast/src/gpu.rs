//! Optional runtime-loaded (`dlopen`) dual CUDA 13 / CUDA 12 GPU backend.
//!
//! In default `--device cpu` mode, nothing in this module calls `dlopen`,
//! guaranteeing 0 MiB VRAM and 0 CUDA/NVIDIA library loads (`LD_DEBUG=libs`).

use crate::align::{Hit, PairHit};
use crate::cli::{AlignArgs, AlignPolicy, PairOrient};
use crate::ebwt::{EbwtIndex, FmBlock, RStart};
use std::env;
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_void};
use std::path::PathBuf;

const RTLD_NOW: c_int = 2;
const RTLD_LOCAL: c_int = 0;

pub const BWT1_CUDA_OK: c_int = 0;
pub const GPU_HIT_STRIDE: usize = 16;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct CudaHit {
    pub ref_idx: u32,
    pub ref_off: u32,
    pub joined_off: u32,
    pub is_rc: u8,
    pub seed_mms: u8,
    pub total_mms: u8,
    pub _pad: u8,
    pub qual_sum: u16,
    pub _pad2: u16,
}

impl From<CudaHit> for Hit {
    #[inline]
    fn from(h: CudaHit) -> Self {
        Self {
            ref_idx: h.ref_idx,
            ref_off: h.ref_off,
            joined_off: h.joined_off,
            is_rc: h.is_rc != 0,
            seed_mms: h.seed_mms,
            total_mms: h.total_mms,
            qual_sum: h.qual_sum,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct CudaPairHit {
    pub h1: CudaHit,
    pub h2: CudaHit,
}

impl From<CudaPairHit> for PairHit {
    #[inline]
    fn from(p: CudaPairHit) -> Self {
        let h1: Hit = p.h1.into();
        let h2: Hit = p.h2.into();
        Self {
            stratum: h1.seed_mms as u16 + h2.seed_mms as u16,
            qual_sum: h1.qual_sum as u32 + h2.qual_sum as u32,
            h1,
            h2,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CudaAlignCfg {
    pub mode_v: u32,
    pub max_mm: u32,
    pub seed_len: u32,
    pub maq_err: u32,
    pub nofw: u32,
    pub norc: u32,
    pub report_k: u32,
    pub report_all: u32,
    pub has_m_cap: u32,
    pub best: u32,
    pub strata: u32,
    pub maxbts: u32,
    pub minins: u32,
    pub maxins: u32,
    pub orient: u32,
    pub hit_stride: u32,
}

impl CudaAlignCfg {
    pub fn from_args(args: &AlignArgs) -> Self {
        let (mode_v, max_mm, seed_len, maq_err) = match args.policy {
            AlignPolicy::EndToEnd(v) => (1, v, 0, u32::MAX),
            AlignPolicy::MaqSeed {
                seed_mms,
                seed_len,
                maq_err,
                ..
            } => (0, seed_mms, seed_len, maq_err),
        };
        let orient = match args.orient {
            PairOrient::Fr => 0,
            PairOrient::Rf => 1,
            PairOrient::Ff => 2,
        };
        let hit_stride = if !args.report_all
            && args.report_k == 1
            && args.max_report_m.is_none()
            && args.max_report_cap_m.is_none()
        {
            4u32
        } else {
            GPU_HIT_STRIDE as u32
        };
        Self {
            mode_v,
            max_mm,
            seed_len,
            maq_err,
            nofw: args.nofw as u32,
            norc: args.norc as u32,
            report_k: args.report_k,
            report_all: args.report_all as u32,
            has_m_cap: (args.max_report_m.is_some() || args.max_report_cap_m.is_some()) as u32,
            best: args.best as u32,
            strata: args.strata as u32,
            maxbts: args.maxbts,
            minins: args.minins,
            maxins: args.maxins,
            orient,
            hit_stride,
        }
    }
}

extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

type ProbeFn =
    unsafe extern "C" fn(*mut c_int, *mut c_char, usize, *mut c_int, *mut c_int) -> c_int;
type FlavorFn = unsafe extern "C" fn() -> *const c_char;
type UploadIndexFn = unsafe extern "C" fn(
    u32,
    u32,
    u32,
    *const u32,
    *const FmBlock,
    usize,
    *const u32,
    usize,
    u32,
    *const u32,
    *const u32,
    u32,
    *const u32,
    *const FmBlock,
    usize,
    *const u32,
    usize,
    u32,
    *const u32,
    *const u32,
    *const u8,
    usize,
    *const RStart,
    *const u32,
    u32,
    *const u32,
    u32,
) -> c_int;
type AlignSeFn = unsafe extern "C" fn(
    *const u8,
    usize,
    *const u8,
    *const u32,
    *const u32,
    u32,
    *const CudaAlignCfg,
    *mut CudaHit,
    *mut i32,
) -> c_int;
type AlignPeFn = unsafe extern "C" fn(
    *const u8,
    usize,
    *const u8,
    *const u32,
    *const u32,
    *const u8,
    usize,
    *const u8,
    *const u32,
    *const u32,
    u32,
    *const CudaAlignCfg,
    *mut CudaPairHit,
    *mut i32,
) -> c_int;
type CleanupFn = unsafe extern "C" fn();

pub struct CudaBackend {
    handle: *mut c_void,
    upload_index_fn: UploadIndexFn,
    align_se_fn: AlignSeFn,
    align_pe_fn: AlignPeFn,
    cleanup_fn: CleanupFn,
    pub flavor: String,
    pub device_name: String,
    pub cc_major: i32,
    pub cc_minor: i32,
    pub lib_path: String,
}

unsafe impl Send for CudaBackend {}
unsafe impl Sync for CudaBackend {}

impl Drop for CudaBackend {
    fn drop(&mut self) {
        unsafe {
            (self.cleanup_fn)();
            if !self.handle.is_null() {
                dlclose(self.handle);
            }
        }
    }
}

fn cuda_disabled_by_env() -> bool {
    if let Ok(v) = env::var("CUDA_VISIBLE_DEVICES") {
        let t = v.trim();
        if t.is_empty() || t == "-1" || t.eq_ignore_ascii_case("none") || t.eq_ignore_ascii_case("novisual") {
            return true;
        }
    }
    false
}

fn candidate_lib_paths() -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Ok(p) = env::var("BOWTIE1_FAST_CUDA_LIB") {
        let t = p.trim();
        if !t.is_empty() {
            out.push(PathBuf::from(t));
            return out;
        }
    }
    let names = ["libbowtie1_fast_cuda.so", "libbowtie1_fast_cuda_cu12.so"];
    if let Ok(exe) = env::current_exe() {
        if let Some(dir) = exe.parent() {
            for n in &names {
                out.push(dir.join(n));
                out.push(dir.join("../lib").join(n));
            }
        }
    }
    for n in &names {
        out.push(PathBuf::from(n));
    }
    out
}

unsafe fn load_sym<T>(handle: *mut c_void, name: &[u8]) -> Option<T> {
    let sym = dlsym(handle, name.as_ptr() as *const c_char);
    if sym.is_null() {
        return None;
    }
    Some(std::mem::transmute_copy(&sym))
}

impl CudaBackend {
    pub fn try_load() -> Result<Self, String> {
        if cuda_disabled_by_env() {
            return Err("CUDA disabled by CUDA_VISIBLE_DEVICES".into());
        }
        let mut last_err = "no compatible CUDA backend library found".to_string();
        for path in candidate_lib_paths() {
            let p_str = path.to_string_lossy().into_owned();
            let Ok(c_path) = CString::new(p_str.as_str()) else {
                continue;
            };
            unsafe {
                let handle = dlopen(c_path.as_ptr(), RTLD_NOW | RTLD_LOCAL);
                if handle.is_null() {
                    continue;
                }
                let probe: Option<ProbeFn> = load_sym(handle, b"bwt1_cuda_probe\0");
                let flavor_fn: Option<FlavorFn> = load_sym(handle, b"bwt1_cuda_flavor\0");
                let upload_fn: Option<UploadIndexFn> = load_sym(handle, b"bwt1_cuda_upload_index\0");
                let align_se_fn: Option<AlignSeFn> = load_sym(handle, b"bwt1_cuda_align_se_batch\0");
                let align_pe_fn: Option<AlignPeFn> = load_sym(handle, b"bwt1_cuda_align_pe_batch\0");
                let cleanup_fn: Option<CleanupFn> = load_sym(handle, b"bwt1_cuda_cleanup\0");

                let (Some(probe), Some(flavor_fn), Some(upload_index_fn), Some(align_se_fn), Some(align_pe_fn), Some(cleanup_fn)) =
                    (probe, flavor_fn, upload_fn, align_se_fn, align_pe_fn, cleanup_fn)
                else {
                    dlclose(handle);
                    last_err = format!("missing symbols in {p_str}");
                    continue;
                };

                let mut count: c_int = 0;
                let mut name_buf = [0u8; 128];
                let mut cc_maj: c_int = 0;
                let mut cc_min: c_int = 0;
                let rc = probe(
                    &mut count,
                    name_buf.as_mut_ptr() as *mut c_char,
                    name_buf.len(),
                    &mut cc_maj,
                    &mut cc_min,
                );
                if rc != BWT1_CUDA_OK || count <= 0 {
                    dlclose(handle);
                    last_err = format!("CUDA probe failed on {p_str} (rc={rc}, devices={count})");
                    continue;
                }
                let flavor = CStr::from_ptr(flavor_fn()).to_string_lossy().into_owned();
                let device_name = CStr::from_ptr(name_buf.as_ptr() as *const c_char)
                    .to_string_lossy()
                    .into_owned();

                return Ok(Self {
                    handle,
                    upload_index_fn,
                    align_se_fn,
                    align_pe_fn,
                    cleanup_fn,
                    flavor,
                    device_name,
                    cc_major: cc_maj,
                    cc_minor: cc_min,
                    lib_path: p_str,
                });
            }
        }
        Err(last_err)
    }

    pub fn upload_index(&self, idx: &EbwtIndex) -> Result<(), String> {
        let rc = unsafe {
            (self.upload_index_fn)(
                idx.fwd.len,
                idx.fwd.bwt_len,
                idx.fwd.off_rate,
                idx.fwd.fchr.as_ptr(),
                idx.fwd.blocks.as_ptr(),
                idx.fwd.blocks.len(),
                idx.fwd.sa_samples.as_ptr(),
                idx.fwd.sa_samples.len(),
                idx.fwd.fast_k,
                idx.fwd.fast_lo.as_ptr(),
                idx.fwd.fast_hi.as_ptr(),
                idx.rev.off_rate,
                idx.rev.fchr.as_ptr(),
                idx.rev.blocks.as_ptr(),
                idx.rev.blocks.len(),
                idx.rev.sa_samples.as_ptr(),
                idx.rev.sa_samples.len(),
                idx.rev.fast_k,
                idx.rev.fast_lo.as_ptr(),
                idx.rev.fast_hi.as_ptr(),
                idx.ref_packed.as_ptr(),
                idx.ref_packed.len(),
                idx.rstarts.as_ptr(),
                idx.frag_lens.as_ptr(),
                idx.rstarts.len() as u32,
                idx.plen.as_ptr(),
                idx.plen.len() as u32,
            )
        };
        if rc != BWT1_CUDA_OK {
            return Err(format!("CUDA upload_index failed (rc={rc})"));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn align_se_batch(
        &self,
        seqs: &[u8],
        quals: &[u8],
        offsets: &[u32],
        lengths: &[u32],
        cfg: &CudaAlignCfg,
        out_hits: &mut [CudaHit],
        out_counts: &mut [i32],
    ) -> Result<(), String> {
        let n_reads = offsets.len() as u32;
        if n_reads == 0 {
            return Ok(());
        }
        let rc = unsafe {
            (self.align_se_fn)(
                seqs.as_ptr(),
                seqs.len(),
                quals.as_ptr(),
                offsets.as_ptr(),
                lengths.as_ptr(),
                n_reads,
                cfg as *const CudaAlignCfg,
                out_hits.as_mut_ptr(),
                out_counts.as_mut_ptr(),
            )
        };
        if rc != BWT1_CUDA_OK {
            return Err(format!("CUDA align_se_batch failed (rc={rc})"));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn align_pe_batch(
        &self,
        seqs1: &[u8],
        quals1: &[u8],
        offsets1: &[u32],
        lengths1: &[u32],
        seqs2: &[u8],
        quals2: &[u8],
        offsets2: &[u32],
        lengths2: &[u32],
        cfg: &CudaAlignCfg,
        out_pairs: &mut [CudaPairHit],
        out_counts: &mut [i32],
    ) -> Result<(), String> {
        let n_pairs = offsets1.len() as u32;
        if n_pairs == 0 {
            return Ok(());
        }
        let rc = unsafe {
            (self.align_pe_fn)(
                seqs1.as_ptr(),
                seqs1.len(),
                quals1.as_ptr(),
                offsets1.as_ptr(),
                lengths1.as_ptr(),
                seqs2.as_ptr(),
                seqs2.len(),
                quals2.as_ptr(),
                offsets2.as_ptr(),
                lengths2.as_ptr(),
                n_pairs,
                cfg as *const CudaAlignCfg,
                out_pairs.as_mut_ptr(),
                out_counts.as_mut_ptr(),
            )
        };
        if rc != BWT1_CUDA_OK {
            return Err(format!("CUDA align_pe_batch failed (rc={rc})"));
        }
        Ok(())
    }
}
