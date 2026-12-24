//! Opt-in dual CUDA 13 / CUDA 12 backend loaded exclusively via `dlopen`.
//! NEVER invoked when `--device cpu` (the default) is active, guaranteeing
//! 0 MiB VRAM and zero CUDA library loading on pure-CPU runs.

use crate::ffi::{self, AlignResult, UsaOpts};
use crate::structure::Chain;
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_void};
use std::path::PathBuf;

pub const AUTO_MIN_PAIRS: usize = 32;

extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
    fn dlclose(handle: *mut c_void) -> c_int;
}
const RTLD_NOW: c_int = 2;
const RTLD_LOCAL: c_int = 0;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct UsacRes {
    tm1: f32,
    tm2: f32,
    tm_ave: f32,
    tm_fix: f32,
    tm_d0: f32,
    d0_1: f32,
    d0_2: f32,
    d0_ave: f32,
    d0_fix_out: f32,
    rmsd: f32,
    l_ali: c_int,
    have_matrix: c_int,
    u: [[f64; 3]; 3],
    t: [f64; 3],
}

#[repr(C)]
struct UsacBatch {
    nstruct: c_int,
    x: *const f32,
    y: *const f32,
    z: *const f32,
    soff: *const i64,
    slen: *const c_int,
    srna: *const c_int,
    npairs: c_int,
    pa: *const c_int,
    pb: *const c_int,
    params: *const f32,
    ooff: *const i64,
    ocap: *const i64,
    fast: c_int,
    ave: c_int,
    fix: c_int,
    dfix: c_int,
    d0_fix: f32,
}

type ProbeFn = unsafe extern "C" fn(*mut c_char, c_int) -> c_int;
type AlignFn = unsafe extern "C" fn(
    *const UsacBatch,
    *mut UsacRes,
    *mut c_int,
    *mut c_int,
    *mut f32,
    *mut c_char,
    c_int,
) -> c_int;

pub struct GpuEngine {
    _handle: *mut c_void,
    align_fn: AlignFn,
    pub desc: String,
}

fn candidates() -> Vec<PathBuf> {
    if let Ok(p) = std::env::var("USALIGN_FAST_CUDA_LIB") {
        return p.split(':').filter(|s| !s.is_empty()).map(PathBuf::from).collect();
    }
    let mut v = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            for base in [dir.join("../lib"), dir.join("lib"), dir.to_path_buf()] {
                v.push(base.join("libusalign_fast_cuda.so"));
                v.push(base.join("libusalign_fast_cuda_cu12.so"));
            }
        }
    }
    v
}

fn last_dlerror() -> String {
    unsafe {
        let e = dlerror();
        if e.is_null() {
            "unknown dlopen error".to_string()
        } else {
            CStr::from_ptr(e).to_string_lossy().into_owned()
        }
    }
}

impl GpuEngine {
    pub fn open() -> Result<Self, String> {
        if std::env::var("CUDA_VISIBLE_DEVICES")
            .map(|v| v.trim().is_empty() || v.trim() == "-1")
            .unwrap_or(false)
        {
            return Err("CUDA_VISIBLE_DEVICES hides all devices".to_string());
        }
        let mut errors = Vec::new();
        for path in candidates() {
            if !path.exists() {
                continue;
            }
            let c = CString::new(path.to_string_lossy().as_bytes()).unwrap();
            let h = unsafe { dlopen(c.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
            if h.is_null() {
                errors.push(format!("{}: {}", path.display(), last_dlerror()));
                continue;
            }
            let probe = unsafe { dlsym(h, b"usac_probe\0".as_ptr() as *const c_char) };
            let align = unsafe { dlsym(h, b"usac_align\0".as_ptr() as *const c_char) };
            if probe.is_null() || align.is_null() {
                errors.push(format!("{}: missing symbols", path.display()));
                unsafe { dlclose(h) };
                continue;
            }
            let probe: ProbeFn = unsafe { std::mem::transmute(probe) };
            let align_fn: AlignFn = unsafe { std::mem::transmute(align) };
            let mut buf = vec![0 as c_char; 512];
            let rc = unsafe { probe(buf.as_mut_ptr(), buf.len() as c_int) };
            let desc = unsafe { CStr::from_ptr(buf.as_ptr()) }
                .to_string_lossy()
                .into_owned();
            if rc != 0 {
                errors.push(format!(
                    "{}: {}",
                    path.file_name().unwrap().to_string_lossy(),
                    desc
                ));
                continue;
            }
            let lib = path.file_name().unwrap().to_string_lossy().into_owned();
            return Ok(GpuEngine {
                _handle: h,
                align_fn,
                desc: format!("{} via {}", desc, lib),
            });
        }
        if errors.is_empty() {
            Err("CUDA library (libusalign_fast_cuda.so / _cu12.so) not found".to_string())
        } else {
            Err(errors.join("; "))
        }
    }

    pub fn align_batch(
        &self,
        chains: &[&Chain],
        pairs: &[(usize, usize)],
        opts: &UsaOpts,
    ) -> Result<Vec<AlignResult>, String> {
        let total_res: usize = chains.iter().map(|c| c.n).sum();
        let mut x = Vec::with_capacity(total_res + 1);
        let mut y = Vec::with_capacity(total_res + 1);
        let mut z = Vec::with_capacity(total_res + 1);
        let mut soff = Vec::with_capacity(chains.len());
        let mut slen = Vec::with_capacity(chains.len());
        let mut srna = Vec::with_capacity(chains.len());
        x.push(0.0);
        y.push(0.0);
        z.push(0.0);
        for c in chains {
            soff.push(x.len() as i64);
            slen.push(c.n as c_int);
            srna.push(if c.is_rna { 1 } else { 0 });
            x.extend_from_slice(&c.x[1..=c.n]);
            y.extend_from_slice(&c.y[1..=c.n]);
            z.extend_from_slice(&c.z[1..=c.n]);
        }

        let np = pairs.len();
        let mut pa = Vec::with_capacity(np);
        let mut pb = Vec::with_capacity(np);
        let mut params = vec![0f32; np * ffi::NPARAM];
        let mut ooff = Vec::with_capacity(np);
        let mut ocap = Vec::with_capacity(np);
        let mut tot: i64 = 0;

        for (k, &(i, j)) in pairs.iter().enumerate() {
            let ca = chains[i];
            let cb = chains[j];
            pa.push(i as c_int);
            pb.push(j as c_int);
            let mut po = *opts;
            po.is_rna = if ca.is_rna && cb.is_rna { 1 } else { 0 };
            ffi::pair_params(ca.n, cb.n, &po, &mut params[k * ffi::NPARAM..(k + 1) * ffi::NPARAM]);
            let cap = ca.n.min(cb.n) as i64 + 1;
            ooff.push(tot);
            ocap.push(cap);
            tot += cap;
        }

        let batch = UsacBatch {
            nstruct: chains.len() as c_int,
            x: x.as_ptr(),
            y: y.as_ptr(),
            z: z.as_ptr(),
            soff: soff.as_ptr(),
            slen: slen.as_ptr(),
            srna: srna.as_ptr(),
            npairs: np as c_int,
            pa: pa.as_ptr(),
            pb: pb.as_ptr(),
            params: params.as_ptr(),
            ooff: ooff.as_ptr(),
            ocap: ocap.as_ptr(),
            fast: opts.fast,
            ave: opts.ave,
            fix: opts.fix,
            dfix: opts.dfix,
            d0_fix: opts.d0_fix,
        };

        let mut res = vec![UsacRes::default(); np];
        let mut m1 = vec![0 as c_int; tot as usize];
        let mut m2 = vec![0 as c_int; tot as usize];
        let mut dp = vec![0f32; tot as usize];
        let mut err = vec![0 as c_char; 512];

        let rc = unsafe {
            (self.align_fn)(
                &batch,
                res.as_mut_ptr(),
                m1.as_mut_ptr(),
                m2.as_mut_ptr(),
                dp.as_mut_ptr(),
                err.as_mut_ptr(),
                err.len() as c_int,
            )
        };
        if rc != 0 {
            let msg = unsafe { CStr::from_ptr(err.as_ptr()) }
                .to_string_lossy()
                .into_owned();
            return Err(msg);
        }

        let mut out = Vec::with_capacity(np);
        for (k, &(i, j)) in pairs.iter().enumerate() {
            let r = &res[k];
            let ca = chains[i];
            let cb = chains[j];
            let l_ali = r.l_ali.max(0) as usize;
            let off = ooff[k] as usize;
            let mut pm1 = vec![0i32; l_ali + 1];
            let mut pm2 = vec![0i32; l_ali + 1];
            let mut pdp = vec![0f32; l_ali + 1];
            if l_ali > 0 {
                pm1[1..].copy_from_slice(&m1[off + 1..off + 1 + l_ali]);
                pm2[1..].copy_from_slice(&m2[off + 1..off + 1 + l_ali]);
                pdp[1..].copy_from_slice(&dp[off + 1..off + 1 + l_ali]);
            }
            let mut n_eq = 0usize;
            for q in 1..=l_ali {
                let a = pm1[q] as usize;
                let b = pm2[q] as usize;
                if a >= 1 && a <= ca.n && b >= 1 && b <= cb.n && ca.seq[a] == cb.seq[b] {
                    n_eq += 1;
                }
            }
            out.push(AlignResult {
                tm1: r.tm1,
                tm2: r.tm2,
                tm_ave: r.tm_ave,
                tm_fix: r.tm_fix,
                tm_d0: r.tm_d0,
                d0_1: r.d0_1,
                d0_2: r.d0_2,
                d0_ave: r.d0_ave,
                d0_fix_out: r.d0_fix_out,
                rmsd: r.rmsd,
                l_ali,
                n_eq,
                u: r.u,
                t: r.t,
                have_matrix: r.have_matrix != 0,
                m1: pm1,
                m2: pm2,
                dpair: pdp,
            });
        }
        Ok(out)
    }
}

pub fn probe() -> Result<String, String> {
    GpuEngine::open().map(|e| e.desc)
}
