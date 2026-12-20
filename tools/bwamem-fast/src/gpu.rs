//! CUDA engine loaded at runtime with `dlopen` (no link-time CUDA dependency).
//! Two builds of the kernel library ship side by side:
//! `libbwamemfast_cuda.so` (CUDA 13) and `libbwamemfast_cuda_cu12.so` (CUDA 12);
//! the first one whose runtime accepts the installed driver wins.
//!
//! The GPU does the FM-index work of a whole batch (SMEM seeding and the
//! suffix-array lookup of every seed occurrence); chaining, extension, pairing
//! and SAM output run on the CPU threads. Results are identical to the CPU path.

use crate::bntseq::Bns;
use crate::bwt::{Bwt, Intv};
use crate::opt::MemOpt;
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::sync::Mutex;

#[repr(C)]
struct IndexDesc {
    bwt: *const u32,
    bwt_words: u64,
    l2: [u64; 5],
    primary: u64,
    seq_len: u64,
    sa: *const u64,
    n_sa: u64,
    sa_intv: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SeedOpt {
    min_seed_len: i32,
    split_len: i32,
    split_width: i32,
    max_occ: i32,
    max_mem_intv: u64,
}

#[repr(C)]
struct RawOut {
    intv: *const Intv,
    cnt: *const u32,
    off: *const u64,
    sa: *const u64,
    sa_off: *const u64,
    n_intv: u64,
    n_sa: u64,
}

/// Per-read seeding result of one batch (copied out of the library's buffers).
#[derive(Default)]
pub struct SeedView {
    cnt: Vec<u32>,
    off: Vec<u64>,
    intv: Vec<Intv>,
    sa: Vec<u64>,
    sa_off: Vec<u64>,
}

pub const OVF: u32 = u32::MAX;

impl SeedView {
    /// Intervals of read `i` (unsorted, as collect_intv produced them before
    /// its sort) and the global index of the first, or None if the read must
    /// be seeded on the CPU.
    pub fn read(&self, i: usize) -> Option<(&[Intv], usize)> {
        let n = self.cnt[i];
        if n == OVF {
            return None;
        }
        let o = self.off[i] as usize;
        Some((&self.intv[o..o + n as usize], o))
    }
    /// SA values of interval `j` (global index).
    pub fn sa_of(&self, j: usize) -> &[u64] {
        &self.sa[self.sa_off[j] as usize..self.sa_off[j + 1] as usize]
    }
}

type FnDeviceCount = unsafe extern "C" fn() -> c_int;
type FnDeviceInfo = unsafe extern "C" fn(c_int, *mut c_char, usize, *mut u64, *mut u64, *mut c_int, *mut c_int) -> c_int;
type FnCreate = unsafe extern "C" fn(c_int, *const IndexDesc, *mut c_char, usize) -> *mut c_void;
type FnSeed = unsafe extern "C" fn(*mut c_void, *const SeedOpt, *const u8, u64, *const u64, u32, *mut RawOut) -> c_int;
type FnDestroy = unsafe extern "C" fn(*mut c_void);
type FnVersion = unsafe extern "C" fn() -> *const c_char;
type FnLastError = unsafe extern "C" fn(*mut c_void) -> *const c_char;
type FnResident = unsafe extern "C" fn(*mut c_void) -> u64;

struct Lib {
    path: String,
    device_count: FnDeviceCount,
    device_info: FnDeviceInfo,
    create: FnCreate,
    seed: FnSeed,
    destroy: FnDestroy,
    version: FnVersion,
    last_error: FnLastError,
    resident: FnResident,
}

unsafe fn sym<T: Copy>(h: *mut c_void, name: &str) -> Result<T, String> {
    let c = CString::new(name).unwrap();
    let p = libc::dlsym(h, c.as_ptr());
    if p.is_null() {
        Err(format!("missing symbol {}", name))
    } else {
        Ok(std::mem::transmute_copy::<*mut c_void, T>(&p))
    }
}

fn load_lib(path: &str) -> Result<Lib, String> {
    let c = CString::new(path).unwrap();
    let h = unsafe { libc::dlopen(c.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
    if h.is_null() {
        return Err(unsafe { CStr::from_ptr(libc::dlerror()) }.to_string_lossy().into_owned());
    }
    unsafe {
        Ok(Lib {
            path: path.to_string(),
            device_count: sym(h, "bmf_cuda_device_count")?,
            device_info: sym(h, "bmf_cuda_device_info")?,
            create: sym(h, "bmf_cuda_create")?,
            seed: sym(h, "bmf_cuda_seed")?,
            destroy: sym(h, "bmf_cuda_destroy")?,
            version: sym(h, "bmf_cuda_version")?,
            last_error: sym(h, "bmf_cuda_last_error")?,
            resident: sym(h, "bmf_cuda_resident_bytes")?,
        })
    }
}

fn candidate_paths() -> Vec<String> {
    let mut v = Vec::new();
    if let Ok(p) = std::env::var("BWAMEM_FAST_CUDA_LIB") {
        v.push(p);
    }
    if let Ok(exe) = std::env::current_exe() {
        let exe = exe.canonicalize().unwrap_or(exe);
        if let Some(d) = exe.parent() {
            for dir in [d.to_path_buf(), d.join("../lib")] {
                for n in ["libbwamemfast_cuda.so", "libbwamemfast_cuda_cu12.so"] {
                    let p = dir.join(n);
                    if p.exists() {
                        v.push(p.to_string_lossy().into_owned());
                    }
                }
            }
        }
    }
    v
}

/// A kernel library whose CUDA runtime works with the installed driver.
fn find_lib(log: &mut Vec<String>) -> Option<(Lib, i32)> {
    // An empty CUDA_VISIBLE_DEVICES hides every GPU; skip driver start-up.
    if std::env::var_os("CUDA_VISIBLE_DEVICES").is_some_and(|v| v.is_empty()) {
        log.push("CUDA_VISIBLE_DEVICES is empty".into());
        return None;
    }
    for p in candidate_paths() {
        match load_lib(&p) {
            Ok(lib) => {
                let n = unsafe { (lib.device_count)() };
                if n > 0 {
                    return Some((lib, n));
                }
                log.push(format!("{}: no usable CUDA device (code {})", p, n));
            }
            Err(e) => log.push(format!("{}: {}", p, e)),
        }
    }
    if log.is_empty() {
        log.push("no CUDA engine library found next to the binary".into());
    }
    None
}

fn device_line(lib: &Lib, dev: i32) -> String {
    let mut name = [0 as c_char; 256];
    let (mut free, mut total, mut ma, mut mi) = (0u64, 0u64, 0, 0);
    if unsafe { (lib.device_info)(dev, name.as_mut_ptr(), name.len(), &mut free, &mut total, &mut ma, &mut mi) } != 0 {
        return format!("device {} (info unavailable)", dev);
    }
    let name = unsafe { CStr::from_ptr(name.as_ptr()) }.to_string_lossy().into_owned();
    format!("{} (sm_{}{}, {:.1}/{:.1} GiB free)", name, ma, mi, free as f64 / (1u64 << 30) as f64, total as f64 / (1u64 << 30) as f64)
}

pub fn probe(d: crate::Device) -> Option<String> {
    if d == crate::Device::Cpu {
        return None;
    }
    let mut log = Vec::new();
    match find_lib(&mut log) {
        Some((lib, n)) => {
            let ver = unsafe { CStr::from_ptr((lib.version)()) }.to_string_lossy().into_owned();
            let name = std::path::Path::new(&lib.path).file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
            Some(format!("{} [{} {}; {} device(s)]", device_line(&lib, 0), name, ver, n))
        }
        None => {
            for l in &log {
                eprintln!("gpu: {}", l);
            }
            None
        }
    }
}

pub struct Gpu {
    lib: Lib,
    h: Mutex<usize>,
}
unsafe impl Send for Gpu {}
unsafe impl Sync for Gpu {}

impl Drop for Gpu {
    fn drop(&mut self) {
        let h = *self.h.lock().unwrap();
        unsafe { (self.lib.destroy)(h as *mut c_void) };
    }
}

pub fn open(d: crate::Device, bwt: &Bwt, _bns: &Bns, _pac: &[u8], verbose: i32) -> Option<Gpu> {
    if d == crate::Device::Cpu {
        return None;
    }
    let mut log = Vec::new();
    let Some((lib, _n)) = find_lib(&mut log) else {
        if d == crate::Device::Cuda || verbose >= 3 {
            for l in &log {
                eprintln!("[M::gpu] {}", l);
            }
        }
        return None;
    };
    let words = bwt.words();
    let sa = bwt.sa_stored();
    let desc = IndexDesc {
        bwt: words.as_ptr(),
        bwt_words: words.len() as u64,
        l2: bwt.l2,
        primary: bwt.primary,
        seq_len: bwt.seq_len,
        sa: sa.as_ptr(),
        n_sa: bwt.n_sa,
        sa_intv: bwt.sa_intv,
    };
    let mut err = [0 as c_char; 512];
    let h = unsafe { (lib.create)(0, &desc, err.as_mut_ptr(), err.len()) };
    if h.is_null() {
        let e = unsafe { CStr::from_ptr(err.as_ptr()) }.to_string_lossy().into_owned();
        eprintln!("[M::gpu] {}: {}", lib.path, e);
        return None;
    }
    let res = unsafe { (lib.resident)(h) };
    let descr = format!("{}; {:.2} GiB resident", device_line(&lib, 0), res as f64 / (1u64 << 30) as f64);
    if verbose >= 3 {
        eprintln!("[M::gpu] CUDA engine on {}", descr);
    }
    Some(Gpu { lib, h: Mutex::new(h as usize) })
}

impl Gpu {
    /// Seed a batch of 2-bit encoded reads on the GPU.
    pub fn seed(&self, opt: &MemOpt, seqs: &[&[u8]]) -> Result<SeedView, String> {
        let mut packed = Vec::with_capacity(seqs.iter().map(|s| s.len()).sum());
        let mut offs = Vec::with_capacity(seqs.len() + 1);
        offs.push(0u64);
        for s in seqs {
            packed.extend_from_slice(s);
            offs.push(packed.len() as u64);
        }
        let so = SeedOpt {
            min_seed_len: opt.min_seed_len,
            split_len: ((opt.min_seed_len as f32 * opt.split_factor) as f64 + 0.499) as i32,
            split_width: opt.split_width,
            max_occ: opt.max_occ,
            max_mem_intv: opt.max_mem_intv,
        };
        let guard = self.h.lock().unwrap();
        let h = *guard as *mut c_void;
        let mut o = RawOut {
            intv: std::ptr::null(),
            cnt: std::ptr::null(),
            off: std::ptr::null(),
            sa: std::ptr::null(),
            sa_off: std::ptr::null(),
            n_intv: 0,
            n_sa: 0,
        };
        let rc = unsafe { (self.lib.seed)(h, &so, packed.as_ptr(), packed.len() as u64, offs.as_ptr(), seqs.len() as u32, &mut o) };
        if rc != 0 {
            return Err(unsafe { CStr::from_ptr((self.lib.last_error)(h)) }.to_string_lossy().into_owned());
        }
        fn cp<T: Copy>(p: *const T, n: usize) -> Vec<T> {
            if n == 0 {
                Vec::new()
            } else {
                unsafe { std::slice::from_raw_parts(p, n) }.to_vec()
            }
        }
        let n = seqs.len();
        Ok(SeedView {
            cnt: cp(o.cnt, n),
            off: cp(o.off, n),
            intv: cp(o.intv, o.n_intv as usize),
            sa: cp(o.sa, o.n_sa as usize),
            sa_off: cp(o.sa_off, if n == 0 { 0 } else { o.n_intv as usize + 1 }),
        })
    }
}
