//! CUDA back end, loaded at run time with dlopen: no link-time CUDA
//! dependency. Two builds of the device library are shipped next to the
//! binary (`../lib/`): CUDA 13 (`libtmalign_fast_cuda.so`) and CUDA 12
//! (`libtmalign_fast_cuda_cu12.so`); the first one that finds a usable
//! device wins. `TMALIGN_FAST_CUDA_LIB` overrides the search.
use crate::align::PairResult;
use crate::ffi::{self, TmfOpts};
use crate::Batch;
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_void};
use std::path::PathBuf;

/// `--device auto` uses the GPU only from this many pairs on.
pub const AUTO_MIN_PAIRS: usize = 64;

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
struct TmfcRes {
    tm1: f32,
    tm2: f32,
    tm_ave: f32,
    tm_fix: f32,
    tm_d0: f32,
    rmsd: f32,
    d0_last: f32,
    anseq_last: f32,
    n8_al: c_int,
    pad: c_int,
}

#[repr(C)]
struct TmfcBatch {
    nstruct: c_int,
    x: *const f32,
    y: *const f32,
    z: *const f32,
    resi: *const c_int,
    soff: *const i64,
    slen: *const c_int,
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
type AlignFn = unsafe extern "C" fn(*const TmfcBatch, *mut TmfcRes, *mut c_int, *mut c_int, *mut f32, *mut c_char, c_int) -> c_int;

/// Structures of a batch laid out for the device (1 leading pad element).
struct Packed {
    key: usize,
    x: Vec<f32>,
    y: Vec<f32>,
    z: Vec<f32>,
    resi: Vec<c_int>,
    soff: Vec<i64>,
    slen: Vec<c_int>,
}

pub struct Engine {
    _handle: *mut c_void,
    align: AlignFn,
    pub desc: String,
    packed: Option<Packed>,
}

fn candidates() -> Vec<PathBuf> {
    if let Ok(p) = std::env::var("TMALIGN_FAST_CUDA_LIB") {
        return p.split(':').filter(|s| !s.is_empty()).map(PathBuf::from).collect();
    }
    let mut v = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            for base in [dir.join("../lib"), dir.join("lib"), dir.to_path_buf()] {
                v.push(base.join("libtmalign_fast_cuda.so"));
                v.push(base.join("libtmalign_fast_cuda_cu12.so"));
            }
        }
    }
    v
}

fn last_dlerror() -> String {
    unsafe {
        let e = dlerror();
        if e.is_null() { "unknown dlopen error".to_string() } else { CStr::from_ptr(e).to_string_lossy().into_owned() }
    }
}

impl Engine {
    pub fn open() -> Result<Engine, String> {
        if std::env::var("CUDA_VISIBLE_DEVICES").map(|v| v.trim().is_empty() || v.trim() == "-1").unwrap_or(false) {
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
            let probe = unsafe { dlsym(h, b"tmfc_probe\0".as_ptr() as *const c_char) };
            let align = unsafe { dlsym(h, b"tmfc_align\0".as_ptr() as *const c_char) };
            if probe.is_null() || align.is_null() {
                errors.push(format!("{}: missing symbols", path.display()));
                unsafe { dlclose(h) };
                continue;
            }
            let probe: ProbeFn = unsafe { std::mem::transmute(probe) };
            let align: AlignFn = unsafe { std::mem::transmute(align) };
            let mut buf = vec![0 as c_char; 512];
            let rc = unsafe { probe(buf.as_mut_ptr(), buf.len() as c_int) };
            let desc = unsafe { CStr::from_ptr(buf.as_ptr()) }.to_string_lossy().into_owned();
            if rc != 0 {
                errors.push(format!("{}: {}", path.file_name().unwrap().to_string_lossy(), desc));
                // keep the library mapped: CUDA runtimes do not like dlclose
                continue;
            }
            let lib = path.file_name().unwrap().to_string_lossy().into_owned();
            return Ok(Engine { _handle: h, align, desc: format!("{} via {}", desc, lib), packed: None });
        }
        if errors.is_empty() {
            Err("CUDA library not found next to the executable".to_string())
        } else {
            Err(errors.join("; "))
        }
    }

    fn pack(&mut self, b: &Batch) {
        let key = b as *const Batch as usize;
        if self.packed.as_ref().map(|p| p.key == key).unwrap_or(false) {
            return;
        }
        let total: usize = b.chains.iter().map(|c| c.as_ref().map(|c| c.n).unwrap_or(0)).sum();
        let mut p = Packed {
            key,
            x: Vec::with_capacity(total + 1),
            y: Vec::with_capacity(total + 1),
            z: Vec::with_capacity(total + 1),
            resi: Vec::with_capacity(total + 1),
            soff: Vec::with_capacity(b.chains.len()),
            slen: Vec::with_capacity(b.chains.len()),
        };
        p.x.push(0.0);
        p.y.push(0.0);
        p.z.push(0.0);
        p.resi.push(0);
        for c in &b.chains {
            p.soff.push(p.x.len() as i64);
            match c {
                Some(c) => {
                    p.slen.push(c.n as c_int);
                    p.x.extend_from_slice(&c.x[1..=c.n]);
                    p.y.extend_from_slice(&c.y[1..=c.n]);
                    p.z.extend_from_slice(&c.z[1..=c.n]);
                    p.resi.extend_from_slice(&c.resi[1..=c.n]);
                }
                None => p.slen.push(0),
            }
        }
        self.packed = Some(p);
    }

    pub fn align_chunk(&mut self, b: &Batch, chunk: &[(u32, u32)], o: &TmfOpts) -> Result<Vec<PairResult>, String> {
        self.pack(b);
        let pk = self.packed.as_ref().unwrap();
        let np = chunk.len();
        let mut pa = Vec::with_capacity(np);
        let mut pb = Vec::with_capacity(np);
        let mut params = vec![0f32; np * ffi::NPARAM];
        let mut ooff = Vec::with_capacity(np);
        let mut ocap = Vec::with_capacity(np);
        let mut tot: i64 = 0;
        for (k, &(i, j)) in chunk.iter().enumerate() {
            let (n1, n2) = (pk.slen[i as usize] as usize, pk.slen[j as usize] as usize);
            pa.push(i as c_int);
            pb.push(j as c_int);
            ffi::pair_params(n1, n2, o, &mut params[k * ffi::NPARAM..(k + 1) * ffi::NPARAM]);
            let cap = n1.min(n2) as i64 + 1;
            ooff.push(tot);
            ocap.push(cap);
            tot += cap;
        }
        let tb = TmfcBatch {
            nstruct: pk.slen.len() as c_int,
            x: pk.x.as_ptr(),
            y: pk.y.as_ptr(),
            z: pk.z.as_ptr(),
            resi: pk.resi.as_ptr(),
            soff: pk.soff.as_ptr(),
            slen: pk.slen.as_ptr(),
            npairs: np as c_int,
            pa: pa.as_ptr(),
            pb: pb.as_ptr(),
            params: params.as_ptr(),
            ooff: ooff.as_ptr(),
            ocap: ocap.as_ptr(),
            fast: o.fast,
            ave: o.ave,
            fix: o.fix,
            dfix: o.dfix,
            d0_fix: o.d0_fix,
        };
        let mut res = vec![TmfcRes::default(); np];
        let mut m1 = vec![0 as c_int; tot as usize];
        let mut m2 = vec![0 as c_int; tot as usize];
        let mut dp = vec![0f32; tot as usize];
        let mut err = vec![0 as c_char; 512];
        let rc = unsafe {
            (self.align)(&tb, res.as_mut_ptr(), m1.as_mut_ptr(), m2.as_mut_ptr(), dp.as_mut_ptr(), err.as_mut_ptr(), err.len() as c_int)
        };
        if rc != 0 {
            return Err(unsafe { CStr::from_ptr(err.as_ptr()) }.to_string_lossy().into_owned());
        }
        let mut out = Vec::with_capacity(np);
        for (k, &(i, j)) in chunk.iter().enumerate() {
            let r = &res[k];
            let a = b.chains[i as usize].as_ref().unwrap();
            let c = b.chains[j as usize].as_ref().unwrap();
            let n8 = r.n8_al.max(0) as usize;
            let off = ooff[k] as usize;
            let mut pm1 = vec![0i32; n8 + 1];
            let mut pm2 = vec![0i32; n8 + 1];
            let mut pdp = vec![0f32; n8 + 1];
            pm1[1..].copy_from_slice(&m1[off + 1..off + 1 + n8]);
            pm2[1..].copy_from_slice(&m2[off + 1..off + 1 + n8]);
            pdp[1..].copy_from_slice(&dp[off + 1..off + 1 + n8]);
            let n_eq = (1..=n8).filter(|&q| a.resn[pm1[q] as usize] == c.resn[pm2[q] as usize]).count();
            out.push(PairResult {
                tm1: r.tm1,
                tm2: r.tm2,
                tm_ave: r.tm_ave,
                tm_fix: r.tm_fix,
                tm_d0: r.tm_d0,
                rmsd: r.rmsd,
                n8_al: n8,
                d0_last: r.d0_last,
                anseq_last: r.anseq_last,
                m1: pm1,
                m2: pm2,
                dpair: pdp,
                n_eq,
                ..Default::default()
            });
        }
        Ok(out)
    }
}

pub fn probe() -> Result<String, String> {
    Engine::open().map(|e| e.desc)
}
