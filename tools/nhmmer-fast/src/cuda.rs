//! Optional runtime-loaded dual CUDA 13 / CUDA 12 backend (`dlopen`, zero link-time CUDA dep).
//!
//! STRICT GUARDRAIL: NEVER loaded in default pure-CPU mode (`--device cpu`).
//! Only invoked when the user explicitly requests `--device gpu`, `--gpu 1`, or `--device auto`.

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::{Path, PathBuf};

extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}
const RTLD_NOW: c_int = 2;
const RTLD_LOCAL: c_int = 0;

const ABI: c_int = 3;
pub const GPU_MAX_P: i32 = 2048;
pub const VIT_OVERFLOW: i32 = 0x7fff_ffff;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct VitJob {
    pub seq_off: i64,
    pub len: i32,
    pub move_w: i32,
}
const _: () = assert!(std::mem::size_of::<VitJob>() == 16);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct SsvSegJob {
    pub seq_off: i64,
    pub seg_len: i32,
    pub sub_step: i32,
    pub out_off: i64,
    pub n_sub: i32,
    pub pad: i32,
}
const _: () = assert!(std::mem::size_of::<SsvSegJob>() == 32);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct AlignOaJob {
    pub seq_off: i64,
    pub len: i32,
    pub tr_cap: i32,
    pub tr_off: i64,
}
const _: () = assert!(std::mem::size_of::<AlignOaJob>() == 24);

type FnAbi = unsafe extern "C" fn() -> c_int;
type FnErr = unsafe extern "C" fn() -> *const c_char;
type FnOpen = unsafe extern "C" fn(c_int, *mut c_char, c_int, *mut c_int, *mut usize) -> c_int;
type FnClose = unsafe extern "C" fn();
type FnUploadSsv = unsafe extern "C" fn(*const u8, usize, *const i64, *const i32, c_int, c_int) -> c_int;
type FnSetSeqs = unsafe extern "C" fn(*const u8, usize) -> c_int;
type FnRunSsvSegs = unsafe extern "C" fn(c_int, *const SsvSegJob, c_int, *mut u8, usize) -> c_int;
type FnUploadAlign = unsafe extern "C" fn(c_int, c_int, c_int, *const f32, *const f32, *const f32, f32, f32) -> c_int;
type FnAlignOa = unsafe extern "C" fn(*const AlignOaJob, c_int, *mut u8, *mut i32, *mut i32, *mut f32, usize, *mut i32, *mut i32) -> c_int;
type FnUploadVit = unsafe extern "C" fn(c_int, c_int, *const i16, *const i16, i16, i16) -> c_int;
type FnRunVit = unsafe extern "C" fn(*const VitJob, c_int, *mut i32) -> c_int;

pub struct Gpu {
    err: FnErr,
    close: FnClose,
    upload_ssv: FnUploadSsv,
    set_seqs: FnSetSeqs,
    run_ssv_segs: FnRunSsvSegs,
    upload_align: FnUploadAlign,
    align_oa: FnAlignOa,
    upload_vit: FnUploadVit,
    run_vit: FnRunVit,
    pub name: String,
    pub sm_count: i32,
    pub total_mem: usize,
    pub lib: String,
}

unsafe impl Send for Gpu {}
unsafe impl Sync for Gpu {}

fn candidate_dirs() -> Vec<PathBuf> {
    let mut v = Vec::new();
    if let Ok(d) = std::env::var("NHMMER_FAST_CUDA_DIR") {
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
        if let Ok(explicit) = std::env::var("NHMMER_FAST_CUDA_LIB") {
            if !explicit.is_empty() {
                let p = Path::new(&explicit);
                if !p.exists() {
                    return Err(format!("NHMMER_FAST_CUDA_LIB={explicit} does not exist"));
                }
                return unsafe { Self::try_open(p, device) };
            }
        }
        let mut why = Vec::new();
        for lib in ["libnhmmer_fast_cuda.so", "libnhmmer_fast_cuda_cu12.so"] {
            for dir in candidate_dirs() {
                let path = dir.join(lib);
                if !path.exists() { continue; }
                match unsafe { Self::try_open(&path, device) } {
                    Ok(g) => return Ok(g),
                    Err(e) => why.push(format!("{}: {}", path.display(), e)),
                }
            }
        }
        if why.is_empty() {
            why.push("no libnhmmer_fast_cuda*.so found next to executable, in ../lib, or in $NHMMER_FAST_CUDA_DIR".into());
        }
        Err(why.join("; "))
    }

    unsafe fn try_open(path: &Path, device: i32) -> Result<Gpu, String> {
        let c = CString::new(path.to_string_lossy().as_bytes()).unwrap();
        let h = dlopen(c.as_ptr(), RTLD_NOW | RTLD_LOCAL);
        if h.is_null() {
            let e = dlerror();
            let msg = if e.is_null() { "dlopen failed".into() } else { CStr::from_ptr(e).to_string_lossy().into_owned() };
            return Err(msg);
        }
        let abi: FnAbi = sym(h, "nf_cuda_abi_version")?;
        if abi() != ABI {
            return Err(format!("ABI version {} != {ABI}", abi()));
        }
        let err: FnErr = sym(h, "nf_cuda_last_error")?;
        let open: FnOpen = sym(h, "nf_cuda_open")?;
        let close: FnClose = sym(h, "nf_cuda_close")?;
        let upload_ssv: FnUploadSsv = sym(h, "nf_cuda_upload_ssv")?;
        let set_seqs: FnSetSeqs = sym(h, "nf_cuda_set_seqs")?;
        let run_ssv_segs: FnRunSsvSegs = sym(h, "nf_cuda_ssv_segments")?;
        let upload_align: FnUploadAlign = sym(h, "nf_cuda_upload_align")?;
        let align_oa: FnAlignOa = sym(h, "nf_cuda_align_oa")?;
        let upload_vit: FnUploadVit = sym(h, "nf_cuda_upload_vit")?;
        let run_vit: FnRunVit = sym(h, "nf_cuda_vit")?;

        let mut name = vec![0 as c_char; 256];
        let mut sm = 0;
        let mut mem = 0usize;
        if open(device, name.as_mut_ptr(), 256, &mut sm, &mut mem) != 0 {
            return Err(CStr::from_ptr(err()).to_string_lossy().into_owned());
        }
        let name = CStr::from_ptr(name.as_ptr()).to_string_lossy().into_owned();
        Ok(Gpu {
            err,
            close,
            upload_ssv,
            set_seqs,
            run_ssv_segs,
            upload_align,
            align_oa,
            upload_vit,
            run_vit,
            name,
            sm_count: sm,
            total_mem: mem,
            lib: path.display().to_string(),
        })
    }

    fn last_error(&self) -> String {
        unsafe { CStr::from_ptr((self.err)()).to_string_lossy().into_owned() }
    }

    fn ck(&self, r: c_int) -> Result<(), String> {
        if r != 0 { Err(self.last_error()) } else { Ok(()) }
    }

    pub fn upload_ssv_models(&self, tables: &[u8], moff: &[i64], p: &[i32], kp: usize) -> Result<(), String> {
        self.ck(unsafe {
            (self.upload_ssv)(tables.as_ptr(), tables.len(), moff.as_ptr(), p.as_ptr(), p.len() as c_int, kp as c_int)
        })
    }

    pub fn set_seqs(&self, seq: &[u8]) -> Result<(), String> {
        self.ck(unsafe { (self.set_seqs)(seq.as_ptr(), seq.len()) })
    }

    pub fn ssv_segments(&self, model_idx: usize, jobs: &[SsvSegJob], out: &mut [u8]) -> Result<(), String> {
        if jobs.is_empty() { return Ok(()); }
        self.ck(unsafe {
            (self.run_ssv_segs)(model_idx as c_int, jobs.as_ptr(), jobs.len() as c_int, out.as_mut_ptr(), out.len())
        })
    }

    pub fn upload_align(
        &self,
        m: usize,
        q: usize,
        kp: usize,
        rfv: &[f32],
        tfv: &[f32],
        nt8: &[f32],
        xe_move: f32,
        xe_loop: f32,
    ) -> Result<(), String> {
        self.ck(unsafe {
            (self.upload_align)(
                m as c_int,
                q as c_int,
                kp as c_int,
                rfv.as_ptr(),
                tfv.as_ptr(),
                nt8.as_ptr(),
                xe_move,
                xe_loop,
            )
        })
    }

    pub fn align_oa(
        &self,
        jobs: &[AlignOaJob],
        out_st: &mut [u8],
        out_k: &mut [i32],
        out_i: &mut [i32],
        out_pp: &mut [f32],
        out_len: &mut [i32],
        flags: &mut [i32],
    ) -> Result<(), String> {
        if jobs.is_empty() { return Ok(()); }
        self.ck(unsafe {
            (self.align_oa)(
                jobs.as_ptr(),
                jobs.len() as c_int,
                out_st.as_mut_ptr(),
                out_k.as_mut_ptr(),
                out_i.as_mut_ptr(),
                out_pp.as_mut_ptr(),
                out_st.len(),
                out_len.as_mut_ptr(),
                flags.as_mut_ptr(),
            )
        })
    }

    pub fn upload_vit(&self, m: usize, kp: usize, trans8: &[i16], em: &[i16], e_loop: i16, e_move: i16) -> Result<(), String> {
        self.ck(unsafe {
            (self.upload_vit)(m as c_int, kp as c_int, trans8.as_ptr(), em.as_ptr(), e_loop, e_move)
        })
    }

    pub fn run_vit(&self, jobs: &[VitJob], out_xc: &mut [i32]) -> Result<(), String> {
        if jobs.is_empty() { return Ok(()); }
        assert!(out_xc.len() >= jobs.len());
        self.ck(unsafe { (self.run_vit)(jobs.as_ptr(), jobs.len() as c_int, out_xc.as_mut_ptr()) })
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        unsafe { (self.close)() };
    }
}

/// Build GPU SSV table `tab[x * P + k]` (signed byte sbv scores; k=0 and k>M hold reset pad 127).
pub fn gpu_ssv_table(msv: &crate::msv::MsvProfile) -> (Vec<u8>, i32) {
    let kp = msv.alph.kp();
    let m = msv.m;
    let p = ((m + 1 + 31) / 32) * 32;
    let mut tab = vec![127u8; kp * p];
    for x in 0..kp {
        for t in 1..=m {
            tab[x * p + t] = msv.sbv_of(msv.rb[t][x]);
        }
    }
    (tab, p as i32)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceMode {
    Cpu,
    Gpu,
    Auto,
}

impl DeviceMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "cpu" => Ok(DeviceMode::Cpu),
            "gpu" | "cuda" => Ok(DeviceMode::Gpu),
            "auto" => Ok(DeviceMode::Auto),
            other => Err(format!("Invalid --device '{other}': expected cpu|gpu|auto")),
        }
    }
}
