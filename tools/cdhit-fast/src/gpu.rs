//! Optional CUDA backend loaded at runtime with dlopen (no link-time CUDA dependency).
//! The CUDA 13 library is tried first, then the CUDA 12 one; any failure means CPU path.

use std::ffi::{c_char, c_int, c_void, CStr, CString};

extern "C" {
    fn dlopen(name: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(h: *mut c_void, name: *const c_char) -> *mut c_void;
}
const RTLD_NOW: c_int = 2;
const RTLD_LOCAL: c_int = 0;

type FInit = unsafe extern "C" fn(c_int, *mut c_char, c_int, *mut usize, *mut c_int) -> c_int;
type FAbi = unsafe extern "C" fn() -> c_int;
type FReset = unsafe extern "C" fn(usize) -> c_int;
type FAdd = unsafe extern "C" fn(*const u32, usize) -> c_int;
type FRemap = unsafe extern "C" fn(*const u32, usize) -> c_int;
type FSeqs = unsafe extern "C" fn(*const u8, usize, *const u64, usize) -> c_int;
type FBlock = unsafe extern "C" fn(*const u32, *const u8, usize) -> c_int;
type FDAdd = unsafe extern "C" fn(*const u8, usize) -> c_int;
type FDpParams = unsafe extern "C" fn(*const i32, i64, i64, c_int, c_int, c_int, f64, f64) -> c_int;
type FCounters = unsafe extern "C" fn(*mut u64);
type FFilter = unsafe extern "C" fn(c_int, *mut u32, c_int, *const u32, usize, *const u32, usize, c_int, f64, *mut u32, usize) -> i64;

pub struct Gpu {
    pub name: String,
    pub lib: String,
    pub mem: usize,
    pub cc: i32,
    /// seconds spent loading the library and creating the CUDA context
    pub init_s: f64,
    reset: FReset,
    add: FAdd,
    #[allow(dead_code)]
    remap: FRemap,
    seqs: FSeqs,
    block: FBlock,
    dreset: FReset,
    dadd: FDAdd,
    #[allow(dead_code)]
    dremap: FRemap,
    filter: FFilter,
    dp_params: FDpParams,
    counters: FCounters,
}

/// Slot header width (u32) of `Gpu::filter`.
pub const HS: usize = 16;
/// Survivor record width (u32) of `Gpu::filter`: slot, rep, j0, best_sum, band left /
/// center / right, alignment status (0 = host aligns, 1 = aligned, 2 = rejected),
/// iden_no, alnln, info[5], pad.
pub const RS: usize = 16;

pub const LIBS: [&str; 2] = ["libcdhit_fast_cuda.so", "libcdhit_fast_cuda_cu12.so"];

fn lib_dirs() -> Vec<std::path::PathBuf> {
    let mut v = Vec::new();
    if let Ok(d) = std::env::var("CDHIT_FAST_LIB_DIR") {
        v.push(d.into());
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(d) = exe.parent() {
            v.push(d.join("../lib"));
            v.push(d.to_path_buf());
        }
    }
    v
}

unsafe fn sym<T: Copy>(h: *mut c_void, name: &str) -> Option<T> {
    let c = CString::new(name).ok()?;
    let p = dlsym(h, c.as_ptr());
    if p.is_null() {
        return None;
    }
    Some(std::mem::transmute_copy(&p))
}

static PROBE: std::sync::OnceLock<Option<Gpu>> = std::sync::OnceLock::new();
static PROBE_STARTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Start CUDA initialisation on a background thread (once per process).
pub fn start_probe() {
    if !PROBE_STARTED.swap(true, std::sync::atomic::Ordering::SeqCst) {
        std::thread::spawn(|| {
            let _ = PROBE.set(Gpu::probe());
        });
    }
}

/// Outcome of the background probe; None while it is still running (or never started).
pub fn probe_done() -> Option<Option<&'static Gpu>> {
    PROBE.get().map(|g| g.as_ref())
}

/// Wait for the background probe (starting it if needed).
pub fn probe_wait() -> Option<&'static Gpu> {
    start_probe();
    PROBE.wait().as_ref()
}

impl Gpu {
    pub fn probe() -> Option<Gpu> {
        if std::env::var("CUDA_VISIBLE_DEVICES").map(|v| v.trim().is_empty() || v.trim() == "-1").unwrap_or(false) {
            return None;
        }
        let t = std::time::Instant::now();
        for d in lib_dirs() {
            for l in LIBS {
                let p = d.join(l);
                if !p.exists() {
                    continue;
                }
                if let Some(mut g) = unsafe { Self::load(&p) } {
                    g.init_s = t.elapsed().as_secs_f64();
                    return Some(g);
                }
            }
        }
        None
    }

    unsafe fn load(p: &std::path::Path) -> Option<Gpu> {
        let c = CString::new(p.to_string_lossy().as_bytes()).ok()?;
        let h = dlopen(c.as_ptr(), RTLD_NOW | RTLD_LOCAL);
        if h.is_null() {
            return None;
        }
        let abi: FAbi = sym(h, "cdf_abi_version")?;
        if abi() != 5 {
            return None;
        }
        let init: FInit = sym(h, "cdf_init")?;
        let mut name = [0 as c_char; 256];
        let mut mem = 0usize;
        let mut cc = 0;
        if init(0, name.as_mut_ptr(), 256, &mut mem, &mut cc) != 0 {
            return None;
        }
        Some(Gpu {
            name: CStr::from_ptr(name.as_ptr()).to_string_lossy().into_owned(),
            lib: p.file_name().map(|f| f.to_string_lossy().into_owned()).unwrap_or_default(),
            mem,
            cc,
            init_s: 0.0,
            reset: sym(h, "cdf_tab_reset")?,
            add: sym(h, "cdf_tab_add")?,
            remap: sym(h, "cdf_tab_remap")?,
            seqs: sym(h, "cdf_seqs")?,
            block: sym(h, "cdf_block")?,
            dreset: sym(h, "cdf_dense_reset")?,
            dadd: sym(h, "cdf_dense_add")?,
            dremap: sym(h, "cdf_dense_remap")?,
            filter: sym(h, "cdf_filter")?,
            dp_params: sym(h, "cdf_dp_params")?,
            counters: sym(h, "cdf_counters")?,
        })
    }

    /// Empty the device word index (words in [0, naan)).
    pub fn reset(&self, naan: usize) {
        let e = unsafe { (self.reset)(naan) };
        assert_eq!(e, 0, "GPU index reset failed ({})", e);
    }

    /// Append postings as (word, local rep, count) triples; local reps must exceed all
    /// reps already in the index.
    pub fn add(&self, trip: &[u32]) {
        let e = unsafe { (self.add)(trip.as_ptr(), trip.len() / 3) };
        assert_eq!(e, 0, "GPU index insert failed ({})", e);
    }

    /// Renumber local reps (u32::MAX = drop); monotone on kept ids.
    #[allow(dead_code)]
    pub fn remap(&self, remap: &[u32]) {
        let e = unsafe { (self.remap)(remap.as_ptr(), remap.len()) };
        assert_eq!(e, 0, "GPU index remap failed ({})", e);
    }

    /// Upload all sequences (residue codes) of the run; ids index `offs`.
    pub fn seqs(&self, res: &[u8], offs: &[u64]) {
        let e = unsafe { (self.seqs)(res.as_ptr(), res.len(), offs.as_ptr(), offs.len() - 1) };
        assert_eq!(e, 0, "GPU sequence upload failed ({})", e);
    }

    /// Dense count table: reset (row stride in bytes), append rows, remap.
    pub fn dense_reset(&self, stride: usize) {
        unsafe { (self.dreset)(stride) };
    }
    pub fn dense_add(&self, rows: &[u8], n: usize) {
        let e = unsafe { (self.dadd)(rows.as_ptr(), n) };
        assert_eq!(e, 0, "GPU dense insert failed ({})", e);
    }
    #[allow(dead_code)]
    pub fn dense_remap(&self, remap: &[u32]) {
        let e = unsafe { (self.dremap)(remap.as_ptr(), remap.len()) };
        assert_eq!(e, 0, "GPU dense remap failed ({})", e);
    }

    /// Scoring and acceptance parameters of the banded alignment run on survivors.
    pub fn dp_params(&self, mat: &crate::align::Scoring, p: &crate::align::AlnParams) {
        let e = unsafe {
            (self.dp_params)(
                mat.matrix.as_ptr() as *const i32,
                mat.gap as i64,
                mat.ext_gap as i64,
                p.global_identity as c_int,
                p.is_est as c_int,
                p.unmatch_len,
                p.short_unmatch_per,
                p.long_unmatch_per,
            )
        };
        assert_eq!(e, 0, "GPU alignment setup failed ({})", e);
    }

    /// Device-side totals: diag_test pairs, survivors.
    pub fn counters(&self) -> [u64; 2] {
        let mut c = [0u64; 2];
        unsafe { (self.counters)(c.as_mut_ptr()) };
        c
    }

    /// Local id -> sequence id and class (0 = dead) of the current block.
    pub fn block(&self, seqmap: &[u32], cls: &[u8]) {
        let e = unsafe { (self.block)(seqmap.as_ptr(), cls.as_ptr(), seqmap.len()) };
        assert_eq!(e, 0, "GPU block upload failed ({})", e);
    }

    /// Candidate counting (`dense` selects the dense table), diag_test and the diag
    /// threshold, then the banded alignment, for all slots. Returns `RS`-wide survivor
    /// records; best_sum == i32::MIN: diag_test left to the CPU.
    #[allow(clippy::too_many_arguments)]
    pub fn filter(&self, dense: bool, hdr: &mut [u32], words: &[u32], extra: &[u32], est: bool, thd: f64, out: &mut Vec<u32>) {
        let nq = hdr.len() / HS;
        if out.len() < RS * 65536 {
            out.resize(RS * 65536, 0);
        }
        loop {
            let n = unsafe {
                (self.filter)(dense as c_int, hdr.as_mut_ptr(), nq as c_int, words.as_ptr(), words.len() / 3, extra.as_ptr(), extra.len() / 3, est as c_int, thd, out.as_mut_ptr(), out.len())
            };
            assert!(n >= 0, "GPU filter failed ({})", n);
            let need = RS * n as usize;
            if need <= out.len() {
                out.truncate(need);
                return;
            }
            out.resize(need + need / 4, 0);
        }
    }
}

// The library handle is process-global and only driven from one thread at a time.
unsafe impl Sync for Gpu {}
unsafe impl Send for Gpu {}
