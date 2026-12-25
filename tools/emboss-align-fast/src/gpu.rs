//! CUDA backend (cuda/eaf_cuda.cu) loaded at runtime with dlopen, so the CLI
//! binary itself only links libc/libm/libgcc_s.
//!
//! Search order: $EAF_CUDA_LIB, then next to the executable (and ../lib):
//! libemboss_align_cuda.so (CUDA 13) first, libemboss_align_cuda_cu12.so
//! (CUDA 12) when the CUDA 13 build has no usable device (older driver).

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::PathBuf;

use crate::align::{Aln, Op};
use crate::kernels::{self, IntParams, Query};
use crate::report::Program;

const RTLD_NOW: c_int = 2;
const RTLD_LOCAL: c_int = 0;

extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}

pub const LIB_CU13: &str = "libemboss_align_cuda.so";
pub const LIB_CU12: &str = "libemboss_align_cuda_cu12.so";
const ABI_VERSION: c_int = 1;

type FnInfo = unsafe extern "C" fn(*mut c_char, c_int) -> c_int;
type FnErr = unsafe extern "C" fn() -> *const c_char;
type FnAbi = unsafe extern "C" fn() -> c_int;
#[allow(clippy::type_complexity)]
type FnAlign = unsafe extern "C" fn(
    program: c_int,
    lena: c_int,
    arow: *const u8,
    nrows: c_int,
    msize: c_int,
    rows: *const i32,
    npairs: c_int,
    bcat: *const u8,
    boff: *const i64,
    blen: *const i32,
    go: i32,
    ge: i32,
    ego: i32,
    ege: i32,
    thr: i32,
    score: *mut i32,
    starts: *mut i32,
    ops: *mut u8,
    ooff: *const i64,
    nops: *mut i32,
    mem_budget: i64,
) -> c_int;

pub struct Gpu {
    path: PathBuf,
    info: String,
    f_align: FnAlign,
    f_err: FnErr,
    mem_budget: i64,
}

// The library serialises on its own device context; calls come from one thread.
unsafe impl Send for Gpu {}
unsafe impl Sync for Gpu {}

fn dl_error() -> String {
    unsafe {
        let e = dlerror();
        if e.is_null() {
            "unknown dlerror".into()
        } else {
            CStr::from_ptr(e).to_string_lossy().into_owned()
        }
    }
}

unsafe fn sym<T: Copy>(h: *mut c_void, name: &str) -> Result<T, String> {
    let c = CString::new(name).unwrap();
    let p = dlsym(h, c.as_ptr());
    if p.is_null() {
        return Err(format!("missing symbol {}: {}", name, dl_error()));
    }
    Ok(std::mem::transmute_copy::<*mut c_void, T>(&p))
}

fn candidates() -> Vec<PathBuf> {
    if let Ok(p) = std::env::var("EAF_CUDA_LIB") {
        return p.split(':').filter(|s| !s.is_empty()).map(PathBuf::from).collect();
    }
    let mut dirs = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Ok(exe) = exe.canonicalize() {
            if let Some(d) = exe.parent() {
                dirs.push(d.to_path_buf());
                dirs.push(d.join("../lib"));
            }
        }
    }
    let mut out = Vec::new();
    for lib in [LIB_CU13, LIB_CU12] {
        for d in &dirs {
            out.push(d.join(lib));
        }
    }
    out
}

/// Cheap checks that make loading the CUDA runtime pointless (it costs
/// ~0.5 s just to find out there is no device).
fn no_device_reason() -> Option<String> {
    if let Ok(v) = std::env::var("CUDA_VISIBLE_DEVICES") {
        let v = v.trim();
        if v.is_empty() || v == "-1" || v.eq_ignore_ascii_case("NoDevFiles") {
            return Some(format!("CUDA_VISIBLE_DEVICES={:?} hides every device", v));
        }
    }
    if !std::path::Path::new("/dev/nvidiactl").exists() {
        return Some("no NVIDIA driver (/dev/nvidiactl missing)".into());
    }
    None
}

impl Gpu {
    /// Loads the first library that reports at least one usable device.
    pub fn open() -> Result<Gpu, String> {
        if let Some(why) = no_device_reason() {
            return Err(why);
        }
        let mut why = Vec::new();
        let cands = candidates();
        for path in &cands {
            if !path.exists() {
                continue;
            }
            match Gpu::open_one(path) {
                Ok(g) => return Ok(g),
                Err(e) => why.push(format!("{}: {}", path.display(), e)),
            }
        }
        if why.is_empty() {
            let list: Vec<String> = cands.iter().map(|p| p.display().to_string()).collect();
            Err(format!("no CUDA library found (looked for {}; set EAF_CUDA_LIB)", list.join(", ")))
        } else {
            Err(why.join("; "))
        }
    }

    fn open_one(path: &std::path::Path) -> Result<Gpu, String> {
        let c = CString::new(path.to_string_lossy().as_bytes()).unwrap();
        let h = unsafe { dlopen(c.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
        if h.is_null() {
            return Err(dl_error());
        }
        unsafe {
            let abi: FnAbi = sym(h, "eaf_cuda_abi_version")?;
            let v = abi();
            if v != ABI_VERSION {
                return Err(format!("ABI version {} (want {})", v, ABI_VERSION));
            }
            let f_info: FnInfo = sym(h, "eaf_cuda_info")?;
            let f_align: FnAlign = sym(h, "eaf_cuda_align")?;
            let f_err: FnErr = sym(h, "eaf_cuda_last_error")?;
            let mut buf = vec![0 as c_char; 512];
            let n = f_info(buf.as_mut_ptr(), buf.len() as c_int);
            let info = CStr::from_ptr(buf.as_ptr()).to_string_lossy().into_owned();
            if n <= 0 {
                return Err(info);
            }
            let mem_budget = std::env::var("EAF_GPU_MEM_MB")
                .ok()
                .and_then(|v| v.parse::<i64>().ok())
                .map(|mb| mb << 20)
                .unwrap_or(0);
            Ok(Gpu { path: path.to_path_buf(), info, f_align, f_err, mem_budget })
        }
    }

    pub fn describe(&self) -> String {
        format!("{} [{}]", self.info, self.path.display())
    }

    /// Aligns q against bs[idx[..]] on the device (exact integer pairs only).
    pub fn align(&self, program: Program, q: &Query, bs: &[&[u8]], idx: &[usize], ip: &IntParams) -> Result<Vec<Aln>, String> {
        let n = idx.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        if n > i32::MAX as usize || q.codes.len() > i32::MAX as usize {
            return Err("batch too large".into());
        }
        let lena = q.codes.len();
        let mut rows = Vec::with_capacity(q.rows.len() * q.msize);
        for r in &q.rows {
            rows.extend_from_slice(r);
        }
        let total_b: usize = idx.iter().map(|&k| bs[k].len()).sum();
        let mut bcat = Vec::with_capacity(total_b);
        let mut boff = Vec::with_capacity(n + 1);
        let mut blen = Vec::with_capacity(n);
        let mut ooff = Vec::with_capacity(n + 1);
        let mut o = 0i64;
        for &k in idx {
            boff.push(bcat.len() as i64);
            bcat.extend_from_slice(bs[k]);
            blen.push(bs[k].len() as i32);
            ooff.push(o);
            o += (lena + bs[k].len() + 2) as i64;
        }
        boff.push(bcat.len() as i64);
        ooff.push(o);
        let mut score = vec![0i32; n];
        let mut starts = vec![0i32; 2 * n];
        let mut ops = vec![0u8; o as usize];
        let mut nops = vec![0i32; n];
        let prog = match program {
            Program::Needle => 0,
            Program::Water => 1,
        };
        let rc = unsafe {
            (self.f_align)(
                prog,
                lena as c_int,
                q.arow.as_ptr(),
                q.rows.len() as c_int,
                q.msize as c_int,
                rows.as_ptr(),
                n as c_int,
                bcat.as_ptr(),
                boff.as_ptr(),
                blen.as_ptr(),
                ip.go,
                ip.ge,
                ip.ego,
                ip.ege,
                ip.thr,
                score.as_mut_ptr(),
                starts.as_mut_ptr(),
                ops.as_mut_ptr(),
                ooff.as_ptr(),
                nops.as_mut_ptr(),
                self.mem_budget,
            )
        };
        if rc != 0 {
            let e = unsafe { CStr::from_ptr((self.f_err)()).to_string_lossy().into_owned() };
            return Err(e);
        }
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let base = ooff[i] as usize;
            let cnt = nops[i] as usize;
            if cnt > (ooff[i + 1] - ooff[i]) as usize {
                return Err(format!("pair {}: op count {} exceeds capacity", i, cnt));
            }
            let mut v: Vec<Op> = ops[base..base + cnt]
                .iter()
                .rev()
                .map(|&c| match c {
                    0 => Op::Match,
                    1 => Op::GapA,
                    2 => Op::GapB,
                    _ => panic!("CUDA backend returned bad op code {}", c),
                })
                .collect();
            v.shrink_to_fit();
            out.push(match program {
                Program::Needle => kernels::finish_needle(score[i], ip, v),
                Program::Water => {
                    kernels::finish_water(score[i], ip, starts[2 * i] as usize, starts[2 * i + 1] as usize, v)
                }
            });
        }
        Ok(out)
    }
}
