//! Optional runtime-loaded CUDA backend (dlopen; zero link-time CUDA dependency).
//!
//! NEVER loaded in default pure-CPU mode (`--device cpu`).
//! When `--device gpu` / `--device auto` / `--gpu 1` is requested:
//!   1. If `$JACKHMMER_FAST_CUDA_LIB` is set, loads that exact shared library.
//!   2. Otherwise tries `libjackhmmer_fast_cuda.so` (CUDA 13) then `libjackhmmer_fast_cuda_cu12.so`
//!      (CUDA 12) in `$JACKHMMER_FAST_CUDA_DIR`, next to the executable, and in `../lib`.

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::{Path, PathBuf};

extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}
const RTLD_NOW: c_int = 2;
const RTLD_LOCAL: c_int = 0;

type FnAbi = unsafe extern "C" fn() -> c_int;
type FnErr = unsafe extern "C" fn() -> *const c_char;
type FnOpen = unsafe extern "C" fn(c_int, *mut c_char, c_int, *mut c_int, *mut usize) -> c_int;
type FnClose = unsafe extern "C" fn();
type FnUpload = unsafe extern "C" fn(*const u8, usize, *const i64, *const i32, c_int) -> c_int;
type FnSeqs = unsafe extern "C" fn(*const u8, usize, *const i64, *const i32, c_int) -> c_int;
type FnSsv = unsafe extern "C" fn(*mut i16) -> c_int;
type FnProf = unsafe extern "C" fn(*const u8, usize, *const ModelDesc, c_int) -> c_int;
type FnJobsF = unsafe extern "C" fn(*const Job, c_int, *mut f32, *mut i32) -> c_int;
type FnDegen = unsafe extern "C" fn(*const u32, *const i32, c_int) -> c_int;
type FnRegions = unsafe extern "C" fn(*const RegJob, c_int, *mut f32, *mut i32, *mut i32) -> i64;
type FnRegionsSp = unsafe extern "C" fn(*mut u16, i64) -> c_int;
type FnJobsI = unsafe extern "C" fn(*const Job, c_int, *mut i32) -> c_int;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ModelDesc {
    pub m: i32,
    pub q: i32,
    pub rfv: i64,
    pub tfv: i64,
    pub vtr: i64,
    pub vem: i64,
    pub xe_move: f32,
    pub xe_loop: f32,
    pub e_loop: i32,
    pub e_move: i32,
    pub eo: [f32; 58],
    pub ft1: [f32; 3],
    pub fpi: [f32; 2],
    pub tw: i32,
    pub tv: i32,
    pub pad2: i32,
    pub wfb: i64,
    pub wvt: i64,
    pub wve: i64,
    pub rft: i64,
}
const _: () = assert!(std::mem::size_of::<ModelDesc>() == 352);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Job {
    pub model: i32,
    pub seq: i32,
    pub f: [f32; 4],
}
const _: () = assert!(std::mem::size_of::<Job>() == 24);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct RegJob {
    pub model: i32,
    pub seq: i32,
    pub ireg: i32,
    pub lr: i32,
    pub f: [f32; 4],
    pub x0: u32,
    pub cap: i32,
}
const _: () = assert!(std::mem::size_of::<RegJob>() == 40);

pub const FLAG_UNCERTAIN: i32 = 1;
pub const FLAG_RANGE: i32 = 2;
pub const VIT_OVERFLOW: i32 = 0x7fff_ffff;

const ABI: c_int = 5;
pub const GPU_MAX_P: i32 = 1536;

pub struct Gpu {
    err: FnErr,
    close: FnClose,
    upload: FnUpload,
    seqs: FnSeqs,
    ssv: FnSsv,
    prof: FnProf,
    bias: FnJobsF,
    vit: FnJobsI,
    fwd: FnJobsF,
    fwdbck: FnJobsF,
    regions: FnRegions,
    regions_sp: FnRegionsSp,
    pub name: String,
    pub sm_count: i32,
    pub total_mem: usize,
    pub lib: String,
    pub skipped: Vec<String>,
}

unsafe impl Send for Gpu {}
unsafe impl Sync for Gpu {}

fn candidate_dirs() -> Vec<PathBuf> {
    let mut v = Vec::new();
    if let Ok(d) = std::env::var("JACKHMMER_FAST_CUDA_DIR") {
        if !d.is_empty() {
            v.push(PathBuf::from(d));
        }
    }
    if let Ok(exe) = std::fs::read_link("/proc/self/exe") {
        if let Some(dir) = exe.parent() {
            v.push(dir.to_path_buf());
            v.push(dir.join("../lib"));
        }
    }
    v
}

unsafe fn sym<T: Copy>(h: *mut c_void, name: &str) -> Result<T, String> {
    let c = CString::new(name).unwrap();
    let p = dlsym(h, c.as_ptr());
    if p.is_null() {
        return Err(format!("symbol {name} missing"));
    }
    Ok(std::mem::transmute_copy::<*mut c_void, T>(&p))
}

impl Gpu {
    pub fn load(device: i32) -> Result<Gpu, String> {
        if let Ok(explicit) = std::env::var("JACKHMMER_FAST_CUDA_LIB") {
            if !explicit.is_empty() {
                let p = Path::new(&explicit);
                if !p.exists() {
                    return Err(format!("JACKHMMER_FAST_CUDA_LIB={} does not exist", explicit));
                }
                return unsafe { Self::try_open(p, device) };
            }
        }
        let mut why = Vec::new();
        for lib in ["libjackhmmer_fast_cuda.so", "libjackhmmer_fast_cuda_cu12.so"] {
            for dir in candidate_dirs() {
                let path = dir.join(lib);
                if !path.exists() {
                    continue;
                }
                match unsafe { Self::try_open(&path, device) } {
                    Ok(mut g) => {
                        g.skipped = why;
                        return Ok(g);
                    }
                    Err(e) => why.push(format!("{}: {}", path.display(), e)),
                }
            }
        }
        if why.is_empty() {
            why.push(
                "no libjackhmmer_fast_cuda*.so found next to executable, in ../lib, or in $JACKHMMER_FAST_CUDA_DIR"
                    .into(),
            );
        }
        Err(why.join("; "))
    }

    unsafe fn try_open(path: &Path, device: i32) -> Result<Gpu, String> {
        let c = CString::new(path.to_string_lossy().as_bytes()).unwrap();
        let h = dlopen(c.as_ptr(), RTLD_NOW | RTLD_LOCAL);
        if h.is_null() {
            let e = dlerror();
            let msg = if e.is_null() {
                "dlopen failed".to_string()
            } else {
                CStr::from_ptr(e).to_string_lossy().into_owned()
            };
            return Err(msg);
        }
        let abi: FnAbi = sym(h, "jf_cuda_abi_version")?;
        if abi() != ABI {
            return Err(format!("ABI version {} != {ABI}", abi()));
        }
        let err: FnErr = sym(h, "jf_cuda_last_error")?;
        let open: FnOpen = sym(h, "jf_cuda_open")?;
        let close: FnClose = sym(h, "jf_cuda_close")?;
        let upload: FnUpload = sym(h, "jf_cuda_upload_models")?;
        let seqs: FnSeqs = sym(h, "jf_cuda_set_seqs")?;
        let ssv: FnSsv = sym(h, "jf_cuda_ssv")?;
        let prof: FnProf = sym(h, "jf_cuda_upload_profiles")?;
        let bias: FnJobsF = sym(h, "jf_cuda_bias")?;
        let vit: FnJobsI = sym(h, "jf_cuda_vit")?;
        let fwd: FnJobsF = sym(h, "jf_cuda_fwd")?;
        let fwdbck: FnJobsF = sym(h, "jf_cuda_fwdbck")?;
        let degen: FnDegen = sym(h, "jf_cuda_set_degen")?;
        let regions: FnRegions = sym(h, "jf_cuda_regions")?;
        let regions_sp: FnRegionsSp = sym(h, "jf_cuda_regions_sp")?;
        let mut name = vec![0 as c_char; 256];
        let mut sm = 0;
        let mut mem = 0usize;
        if open(device, name.as_mut_ptr(), 256, &mut sm, &mut mem) != 0 {
            return Err(CStr::from_ptr(err()).to_string_lossy().into_owned());
        }
        let name = CStr::from_ptr(name.as_ptr()).to_string_lossy().into_owned();
        {
            use crate::alphabet::{DEGEN, K, KP};
            let mut mask = [0u32; KP];
            let mut nd = [0i32; KP];
            for x in 0..KP {
                for y in 0..K {
                    if DEGEN.degen[x][y] {
                        mask[x] |= 1 << y;
                    }
                }
                nd[x] = DEGEN.ndegen[x] as i32;
            }
            if degen(mask.as_ptr(), nd.as_ptr(), KP as c_int) != 0 {
                let e = CStr::from_ptr(err()).to_string_lossy().into_owned();
                close();
                return Err(e);
            }
        }
        Ok(Gpu {
            err,
            close,
            upload,
            seqs,
            ssv,
            prof,
            bias,
            vit,
            fwd,
            fwdbck,
            regions,
            regions_sp,
            name,
            sm_count: sm,
            total_mem: mem,
            lib: path.display().to_string(),
            skipped: Vec::new(),
        })
    }

    fn last_error(&self) -> String {
        unsafe { CStr::from_ptr((self.err)()).to_string_lossy().into_owned() }
    }

    pub fn upload_models(&self, tables: &[u8], moff: &[i64], p: &[i32]) -> Result<(), String> {
        let r = unsafe { (self.upload)(tables.as_ptr(), tables.len(), moff.as_ptr(), p.as_ptr(), p.len() as c_int) };
        if r != 0 { return Err(self.last_error()); }
        Ok(())
    }

    fn ck(&self, r: c_int) -> Result<(), String> {
        if r != 0 { Err(self.last_error()) } else { Ok(()) }
    }

    pub fn set_seqs(&self, seq: &[u8], soff: &[i64], slen: &[i32]) -> Result<(), String> {
        assert_eq!(soff.len(), slen.len());
        self.ck(unsafe { (self.seqs)(seq.as_ptr(), seq.len(), soff.as_ptr(), slen.as_ptr(), slen.len() as c_int) })
    }

    pub fn ssv(&self, out: &mut [i16]) -> Result<(), String> {
        self.ck(unsafe { (self.ssv)(out.as_mut_ptr()) })
    }

    pub fn ssv_cross(&self, seq: &[u8], soff: &[i64], slen: &[i32], nmodels: usize, out: &mut [i16]) -> Result<(), String> {
        assert_eq!(out.len(), nmodels * slen.len());
        self.set_seqs(seq, soff, slen)?;
        self.ssv(out)
    }

    pub fn upload_profiles(&self, blob: &[u8], desc: &[ModelDesc]) -> Result<(), String> {
        self.ck(unsafe { (self.prof)(blob.as_ptr(), blob.len(), desc.as_ptr(), desc.len() as c_int) })
    }

    pub fn bias(&self, jobs: &[Job], fs: &mut [f32], flag: &mut [i32]) -> Result<(), String> {
        assert!(fs.len() >= jobs.len() && flag.len() >= jobs.len());
        self.ck(unsafe { (self.bias)(jobs.as_ptr(), jobs.len() as c_int, fs.as_mut_ptr(), flag.as_mut_ptr()) })
    }

    pub fn vit(&self, jobs: &[Job], xc: &mut [i32]) -> Result<(), String> {
        assert!(xc.len() >= jobs.len());
        self.ck(unsafe { (self.vit)(jobs.as_ptr(), jobs.len() as c_int, xc.as_mut_ptr()) })
    }

    pub fn fwd(&self, jobs: &[Job], sc: &mut [f32], flag: &mut [i32]) -> Result<(), String> {
        assert!(sc.len() >= jobs.len() && flag.len() >= jobs.len());
        self.ck(unsafe { (self.fwd)(jobs.as_ptr(), jobs.len() as c_int, sc.as_mut_ptr(), flag.as_mut_ptr()) })
    }

    pub fn fwdbck(&self, jobs: &[Job], dd: &mut [f32], flag: &mut [i32]) -> Result<(), String> {
        assert!(flag.len() >= jobs.len());
        self.ck(unsafe { (self.fwdbck)(jobs.as_ptr(), jobs.len() as c_int, dd.as_mut_ptr(), flag.as_mut_ptr()) })
    }

    pub fn regions(&self, jobs: &[RegJob], n2: &mut [f32], nsp: &mut [i32], flag: &mut [i32]) -> Result<Vec<[u16; 5]>, String> {
        assert!(nsp.len() >= jobs.len() && flag.len() >= jobs.len());
        let tot = unsafe { (self.regions)(jobs.as_ptr(), jobs.len() as c_int, n2.as_mut_ptr(), nsp.as_mut_ptr(), flag.as_mut_ptr()) };
        if tot < 0 {
            return Err(self.last_error());
        }
        let mut sp = vec![[0u16; 5]; tot as usize];
        if tot > 0 {
            self.ck(unsafe { (self.regions_sp)(sp.as_mut_ptr() as *mut u16, tot) })?;
        }
        Ok(sp)
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        unsafe { (self.close)() };
    }
}

/// GPU circular table (non-reversed): tab[x*P + t], P multiple of 32, SSV signed scores.
pub fn gpu_table(msv: &crate::msv::MsvProfile) -> (Vec<u8>, i32) {
    use crate::alphabet::KP;
    let m = msv.m;
    let p = ((m + 1 + 31) / 32) * 32;
    let mut tab = vec![127u8; KP * p];
    for x in 0..KP {
        for t in 1..=m {
            tab[x * p + t] = msv.sbv_of(msv.rb[t][x]);
        }
    }
    (tab, p as i32)
}
