//! CUDA backend (driver API via a dlopened shim; see `loader`). OWNER: GPU worker.
//!
//! `gpu_available()` probes once per process. `CUDA_VISIBLE_DEVICES=""`, a missing driver or a
//! missing shim all yield `None`, and callers run on the CPU. All device work is serialized
//! through one lock (one context, default stream).

mod linclust;
mod loader;
mod ungapped;

pub use loader::GpuInfo;
pub use ungapped::{choose_k, last_kernel_seconds};
use loader::{Probe, Shim};
use std::ffi::{c_void, CString};
use std::sync::{Mutex, OnceLock};

use crate::align::{AlignOpts, AlnHit};
use crate::cluster::kmermatcher::{KmerParams, KmerPos16};
use crate::cluster::reduced::ReducedAlphabet;
use crate::cluster::AlnRec;
use crate::params::Params;
use crate::prefilter::PrefHit;
use crate::seqdb::SeqDb;

pub(crate) struct Gpu {
    pub shim: Shim,
    pub info: GpuInfo,
    lock: Mutex<()>,
}

static GPU: OnceLock<Result<Gpu, String>> = OnceLock::new();

fn gpu() -> &'static Result<Gpu, String> {
    GPU.get_or_init(|| match loader::probe() {
        Probe::Ready(shim, info) => Ok(Gpu { shim, info, lock: Mutex::new(()) }),
        Probe::NoGpu(why) => Err(why),
    })
}

/// The selected device (ordinal 0 of the visible devices), or `None` when no usable GPU exists.
pub fn gpu_available() -> Option<GpuInfo> {
    gpu().as_ref().ok().map(|g| g.info.clone())
}

/// Why no GPU is used (for logs); `None` if a GPU is available.
pub fn gpu_unavailable_reason() -> Option<String> {
    gpu().as_ref().err().cloned()
}

/// Exhaustive ungapped prefilter on the GPU; bit-identical to
/// [`crate::ungapped::ungapped_prefilter_cpu`].
pub fn gpu_ungapped_prefilter(q: &SeqDb, t: &SeqDb, p: &Params, same_db: bool) -> Result<Vec<Vec<PrefHit>>, String> {
    let g = gpu().as_ref().map_err(|e| format!("no GPU: {e}"))?;
    let _guard = g.lock.lock().unwrap_or_else(|e| e.into_inner());
    ungapped::run(g, q, t, p, same_db)
}

/// GPU k-mer extraction for `easy-linclust`; bit-identical to CPU extraction.
pub(crate) fn gpu_kmer_extract(
    db: &SeqDb,
    kp: &KmerParams,
    red: &ReducedAlphabet,
) -> Result<(Vec<KmerPos16>, Vec<u32>, usize), String> {
    let g = gpu().as_ref().map_err(|e| format!("no GPU: {e}"))?;
    let _guard = g.lock.lock().unwrap_or_else(|e| e.into_inner());
    linclust::run_kmer_extract(g, db, kp, red)
}

/// GPU exact striped Smith-Waterman alignment for clustering; bit-identical to CPU.
pub(crate) fn gpu_align_subset_for_clust(
    db: &SeqDb,
    qkeys: &[u32],
    pref: &[Vec<PrefHit>],
    p: &Params,
    db_res: u64,
    sim_type: u8,
) -> Result<Vec<Vec<AlnRec>>, String> {
    let g = gpu().as_ref().map_err(|e| format!("no GPU: {e}"))?;
    let _guard = g.lock.lock().unwrap_or_else(|e| e.into_inner());
    linclust::run_align_subset(g, db, qkeys, pref, p, db_res, sim_type)
}

/// GPU exact striped Smith-Waterman alignment for `easy-search` / `search` / `easy-linsearch` / `linsearch`;
/// bit-identical to CPU `align::align_all_opts`.
pub fn gpu_align_all(
    q: &SeqDb,
    t: &SeqDb,
    pref: &[Vec<PrefHit>],
    p: &Params,
    same_db: bool,
    o: &AlignOpts,
) -> Result<Vec<Vec<AlnHit>>, String> {
    let g = gpu().as_ref().map_err(|e| format!("no GPU: {e}"))?;
    let _guard = g.lock.lock().unwrap_or_else(|e| e.into_inner());
    linclust::run_align_all(g, q, t, pref, p, same_db, o)
}

/// Device buffer freed on drop.
pub(crate) struct DevBuf<'a> {
    g: &'a Gpu,
    pub ptr: u64,
    pub bytes: usize,
}

impl Drop for DevBuf<'_> {
    fn drop(&mut self) {
        // SAFETY: pointer came from this shim's alloc.
        unsafe { (self.g.shim.free)(self.ptr) };
    }
}

impl Gpu {
    pub(crate) fn alloc(&self, bytes: usize) -> Result<DevBuf<'_>, String> {
        let mut ptr = 0u64;
        // SAFETY: shim call with a valid out-pointer.
        let rc = unsafe { (self.shim.alloc)(&mut ptr, bytes) };
        self.shim.check(rc, &format!("cuMemAlloc({bytes} bytes)"))?;
        Ok(DevBuf { g: self, ptr, bytes })
    }
    pub(crate) fn upload<T: Copy>(&self, data: &[T]) -> Result<DevBuf<'_>, String> {
        let bytes = std::mem::size_of_val(data);
        let b = self.alloc(bytes)?;
        // SAFETY: `data` spans `bytes` bytes; the device buffer has the same size.
        let rc = unsafe { (self.shim.htod)(b.ptr, data.as_ptr() as *const c_void, bytes) };
        self.shim.check(rc, "cuMemcpyHtoD")?;
        Ok(b)
    }
    pub(crate) fn download<T: Copy>(&self, src: &DevBuf, out: &mut [T]) -> Result<(), String> {
        let bytes = std::mem::size_of_val(out);
        assert!(bytes <= src.bytes, "download of {bytes} bytes from a {}-byte buffer", src.bytes);
        // SAFETY: sizes checked above.
        let rc = unsafe { (self.shim.dtoh)(out.as_mut_ptr() as *mut c_void, src.ptr, bytes) };
        self.shim.check(rc, "cuMemcpyDtoH")
    }
    pub(crate) fn function(&self, name: &str) -> Result<*mut c_void, String> {
        let c = CString::new(name).unwrap();
        let mut f = std::ptr::null_mut();
        // SAFETY: valid name and out-pointer.
        let rc = unsafe { (self.shim.function)(c.as_ptr(), &mut f) };
        self.shim.check(rc, &format!("cuModuleGetFunction({name})"))?;
        Ok(f)
    }
    /// Launches a kernel whose only parameter is the `#[repr(C)]` struct `args`.
    pub(crate) fn launch<A>(&self, f: *mut c_void, grid: (u32, u32), block: u32, args: &A, what: &str) -> Result<(), String> {
        let mut argp = [args as *const A as *mut c_void];
        // SAFETY: `args` matches the kernel's single by-value struct parameter.
        let rc = unsafe { (self.shim.launch)(f, grid.0, grid.1, 1, block, 1, 1, 0, argp.as_mut_ptr()) };
        self.shim.check(rc, &format!("launch {what}"))
    }
    pub(crate) fn sync(&self, what: &str) -> Result<(), String> {
        // SAFETY: plain shim call.
        let rc = unsafe { (self.shim.sync)() };
        self.shim.check(rc, what)
    }
    pub(crate) fn mem_free(&self) -> Result<usize, String> {
        let (mut f, mut t) = (0usize, 0usize);
        // SAFETY: valid out-pointers.
        let rc = unsafe { (self.shim.mem_info)(&mut f, &mut t) };
        self.shim.check(rc, "cuMemGetInfo")?;
        Ok(f)
    }
}
