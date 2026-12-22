//! Optional CUDA backend, loaded at runtime with dlopen (no link-time CUDA dependency).
//! Tries `libclustalo_cuda.so` (CUDA 13) then `libclustalo_cuda_cu12.so` (CUDA 12) next to the
//! executable (., ../lib), or the path in `CLUSTALO_FAST_CUDA_SO`.

use crate::ktuple::{KSeq, KtupleParam};
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

type InitFn =
    unsafe extern "C" fn(c_int, *mut c_char, usize, *mut c_int, *mut c_int) -> *mut c_void;
type DestroyFn = unsafe extern "C" fn(*mut c_void);
type PeakFn = unsafe extern "C" fn(*mut c_void) -> u64;
type VerFn = unsafe extern "C" fn() -> c_int;
type ErrFn = unsafe extern "C" fn(c_int) -> *const c_char;
type UploadFn = unsafe extern "C" fn(
    *mut c_void,
    c_int,
    *const i8,
    u64,
    *const u64,
    *const i32,
    c_int,
    *const u32,
    *const u32,
    u64,
    *const u64,
) -> c_int;
type KtupleFn = unsafe extern "C" fn(
    *mut c_void,
    c_int,
    *const u32,
    *const u32,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    *mut f64,
) -> c_int;

/// `CF_ERR_TOO_LONG` in `clustalo_cuda.h`: the batch needs more shared memory per block than the
/// device offers. A capacity limit, not a fault: the batch goes to the (bit-identical) CPU path.
const CF_ERR_TOO_LONG: c_int = 100000;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Device {
    Auto,
    Cuda,
    Cpu,
}

struct Backend {
    handle: *mut c_void,
    ctx: *mut c_void,
    name: String,
    cc: (i32, i32),
    so: String,
    runtime: i32,
    destroy: DestroyFn,
    peak: PeakFn,
    err: ErrFn,
    upload: UploadFn,
    ktuple: KtupleFn,
}

unsafe impl Send for Backend {}

impl Drop for Backend {
    fn drop(&mut self) {
        unsafe {
            (self.destroy)(self.ctx);
            libc::dlclose(self.handle);
        }
    }
}

fn candidates() -> Vec<String> {
    let names = ["libclustalo_cuda.so", "libclustalo_cuda_cu12.so"];
    let mut v = Vec::new();
    if let Ok(p) = std::env::var("CLUSTALO_FAST_CUDA_SO") {
        if !p.is_empty() {
            v.push(p);
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        let exe = std::fs::canonicalize(&exe).unwrap_or(exe);
        if let Some(dir) = exe.parent() {
            for sub in [dir.to_path_buf(), dir.join("../lib"), dir.join("../lib64")] {
                for n in names {
                    let p = sub.join(n);
                    if p.exists() {
                        v.push(p.to_string_lossy().into_owned());
                    }
                }
            }
        }
    }
    for n in names {
        v.push(n.to_string());
    }
    v
}

unsafe fn sym<T: Copy>(h: *mut c_void, name: &str) -> Option<T> {
    let c = CString::new(name).ok()?;
    let p = libc::dlsym(h, c.as_ptr());
    if p.is_null() {
        None
    } else {
        Some(std::mem::transmute_copy::<*mut c_void, T>(&p))
    }
}

impl Backend {
    fn load(verbose: bool) -> Option<Backend> {
        if let Ok(v) = std::env::var("CUDA_VISIBLE_DEVICES") {
            let t = v.trim();
            if t.is_empty() || t == "-1" || t.eq_ignore_ascii_case("none") {
                return None;
            }
        }
        for path in candidates() {
            let c = CString::new(path.as_str()).ok()?;
            unsafe {
                let h = libc::dlopen(c.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL);
                if h.is_null() {
                    continue;
                }
                let syms = (|| {
                    Some((
                        sym::<InitFn>(h, "cf_init")?,
                        sym::<DestroyFn>(h, "cf_destroy")?,
                        sym::<PeakFn>(h, "cf_peak_vram")?,
                        sym::<VerFn>(h, "cf_runtime_version")?,
                        sym::<ErrFn>(h, "cf_error_string")?,
                        sym::<UploadFn>(h, "cf_upload_seqs")?,
                        sym::<KtupleFn>(h, "cf_ktuple")?,
                    ))
                })();
                let Some((init, destroy, peak, ver, err, upload, ktuple)) = syms else {
                    libc::dlclose(h);
                    continue;
                };
                let mut name = [0 as c_char; 256];
                let (mut ma, mut mi) = (0, 0);
                let ctx = init(0, name.as_mut_ptr(), name.len(), &mut ma, &mut mi);
                if ctx.is_null() {
                    if verbose {
                        eprintln!("cuda: {} found but no usable device/driver", path);
                    }
                    libc::dlclose(h);
                    continue;
                }
                let name = CStr::from_ptr(name.as_ptr()).to_string_lossy().into_owned();
                return Some(Backend {
                    handle: h,
                    ctx,
                    name,
                    cc: (ma, mi),
                    so: path,
                    runtime: ver(),
                    destroy,
                    peak,
                    err,
                    upload,
                    ktuple,
                });
            }
        }
        None
    }

    fn check(&self, rc: c_int) -> Result<(), String> {
        if rc == 0 {
            Ok(())
        } else {
            Err(unsafe {
                CStr::from_ptr((self.err)(rc))
                    .to_string_lossy()
                    .into_owned()
            })
        }
    }
}

struct State {
    backend: Option<Backend>,
    uploaded: usize,
}

/// Lazily initialised GPU context shared by the pipeline.
pub struct GpuCtx {
    pub device: Device,
    verbose: bool,
    state: OnceLock<Mutex<State>>,
    seq_key: Mutex<usize>,
    warned_too_long: AtomicBool,
}

/// Work (pairs x mean length) below which `--device auto` stays on the CPU.
const AUTO_MIN_WORK: f64 = 4.0e6;

impl GpuCtx {
    pub fn new(device: Device, verbose: bool) -> GpuCtx {
        GpuCtx {
            device,
            verbose,
            state: OnceLock::new(),
            seq_key: Mutex::new(0),
            warned_too_long: AtomicBool::new(false),
        }
    }

    fn state(&self) -> &Mutex<State> {
        self.state.get_or_init(|| {
            let b = if self.device == Device::Cpu {
                None
            } else {
                Backend::load(self.verbose)
            };
            if self.device == Device::Cuda && b.is_none() {
                eprintln!(
                    "FATAL: --device cuda requested but no usable CUDA device/runtime was found"
                );
                std::process::exit(1);
            }
            if self.verbose {
                match &b {
                    Some(b) => eprintln!(
                        "cuda: {} (sm_{}{}) via {} (runtime {})",
                        b.name, b.cc.0, b.cc.1, b.so, b.runtime
                    ),
                    None => eprintln!("cuda: not available, using the CPU path"),
                }
            }
            Mutex::new(State {
                backend: b,
                uploaded: 0,
            })
        })
    }

    /// Initialise now (for --info / --device cuda) and describe the device.
    pub fn describe(&self) -> Option<String> {
        let st = self.state().lock().unwrap();
        st.backend.as_ref().map(|b| {
            format!(
                "{} (sm_{}{}, {}, cudart {})",
                b.name,
                b.cc.0,
                b.cc.1,
                b.so.rsplit('/').next().unwrap_or(&b.so),
                b.runtime
            )
        })
    }

    pub fn peak_vram(&self) -> Option<u64> {
        let st = self.state.get()?.lock().unwrap();
        st.backend.as_ref().map(|b| unsafe { (b.peak)(b.ctx) })
    }

    pub fn used(&self) -> bool {
        self.state
            .get()
            .map(|s| s.lock().unwrap().backend.is_some() && s.lock().unwrap().uploaded > 0)
            .unwrap_or(false)
    }

    /// k-tuple distances on the GPU; None = use the CPU path (not worth it / unavailable / failed).
    pub fn ktuple_pairs(
        &self,
        seqs: &[KSeq],
        p: &KtupleParam,
        pairs: &[(u32, u32)],
        mals: &[u32],
    ) -> Option<Vec<f64>> {
        if self.device == Device::Cpu || p.ktup != 1 || pairs.is_empty() {
            return None;
        }
        let maxlen = pairs
            .iter()
            .map(|&(a, b)| seqs[a as usize].len.max(seqs[b as usize].len))
            .max()
            .unwrap_or(0);
        if self.device == Device::Auto {
            let mean: f64 = pairs
                .iter()
                .take(4096)
                .map(|&(a, b)| (seqs[a as usize].len + seqs[b as usize].len) as f64 * 0.5)
                .sum::<f64>()
                / pairs.len().min(4096) as f64;
            if (pairs.len() as f64) * mean * mean / 20.0 < AUTO_MIN_WORK * 50.0 {
                return None;
            }
        }
        let mut st = self.state().lock().unwrap();
        let key = seqs.as_ptr() as usize ^ seqs.len();
        let b = st.backend.as_ref()?;
        let mut sk = self.seq_key.lock().unwrap();
        if *sk != key {
            if let Err(e) = upload(b, seqs) {
                return self.failed(&e);
            }
            *sk = key;
        }
        let flat: Vec<u32> = pairs.iter().flat_map(|&(a, b)| [a, b]).collect();
        let mut out = vec![0f64; pairs.len()];
        let rc = unsafe {
            (b.ktuple)(
                b.ctx,
                pairs.len() as c_int,
                flat.as_ptr(),
                mals.as_ptr(),
                maxlen,
                p.signif,
                p.window,
                p.wind_gap,
                p.max_res_code,
                out.as_mut_ptr(),
            )
        };
        if rc == CF_ERR_TOO_LONG {
            let notify = self.device == Device::Cuda || self.verbose;
            if notify && !self.warned_too_long.swap(true, Ordering::Relaxed) {
                eprintln!(
                    "cuda: k-tuple batch with sequences up to {maxlen} residues exceeds the kernel's \
                     shared-memory limit on this device; such batches run on the CPU path"
                );
            }
            return None;
        }
        if let Err(e) = b.check(rc) {
            return self.failed(&e);
        }
        st.uploaded += 1;
        Some(out)
    }

    fn failed<T>(&self, e: &str) -> Option<T> {
        if self.device == Device::Cuda {
            eprintln!("FATAL: CUDA k-tuple kernel failed: {e}");
            std::process::exit(1);
        }
        if self.verbose {
            eprintln!("cuda: {e}; using the CPU path");
        }
        None
    }
}

fn upload(b: &Backend, seqs: &[KSeq]) -> Result<(), String> {
    let n = seqs.len();
    let limit = seqs[0].occ_start.len() as i32 - 2;
    let mut codes: Vec<i8> = Vec::new();
    let mut code_off = Vec::with_capacity(n);
    let mut lens = Vec::with_capacity(n);
    let mut occ_start: Vec<u32> = Vec::with_capacity(n * (limit as usize + 2));
    let mut occ_pos: Vec<u32> = Vec::new();
    let mut occ_off = Vec::with_capacity(n);
    for s in seqs {
        code_off.push(codes.len() as u64);
        codes.extend_from_slice(&s.code);
        lens.push(s.len);
        assert_eq!(s.occ_start.len(), limit as usize + 2);
        occ_start.extend_from_slice(&s.occ_start);
        occ_off.push(occ_pos.len() as u64);
        occ_pos.extend_from_slice(&s.occ_pos);
    }
    let rc = unsafe {
        (b.upload)(
            b.ctx,
            n as c_int,
            codes.as_ptr(),
            codes.len() as u64,
            code_off.as_ptr(),
            lens.as_ptr(),
            limit,
            occ_start.as_ptr(),
            occ_pos.as_ptr(),
            occ_pos.len() as u64,
            occ_off.as_ptr(),
        )
    };
    b.check(rc)
}
