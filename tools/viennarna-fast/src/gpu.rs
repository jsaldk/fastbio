use crate::eval::eval_structure;
use crate::fold::FoldResult;
use crate::params::{encode_seq, EnergyParams, FoldConfig};
use crate::pf::PfResult;
use std::ffi::{c_char, c_int, c_void, CString};
use std::path::PathBuf;
use std::sync::OnceLock;

const VRNA_CUDA_ABI_VERSION: c_int = 1;

#[repr(C)]
pub struct VrnaCudaParams {
    pub terminal_au: i32,
    pub ml_closing: i32,
    pub ml_intern: i32,
    pub ml_base: i32,
    pub ninio: i32,
    pub max_ninio: i32,
    pub lxc: f64,
    pub kt_dcal: f64,
    pub kt_kcal: f64,

    pub dangles: i32,
    pub no_lp: i32,
    pub no_gu: i32,
    pub no_closing_gu: i32,
    pub no_tetra: i32,
    pub circ: i32,
    pub max_bp_span: i32,

    pub hairpin: [i32; 31],
    pub bulge: [i32; 31],
    pub internal: [i32; 31],
    pub stack: [[i32; 7]; 7],
    pub dangle5: [[i32; 5]; 7],
    pub dangle3: [[i32; 5]; 7],
    pub mismatch_h: [[[i32; 5]; 5]; 7],
    pub mismatch_i: [[[i32; 5]; 5]; 7],
    pub mismatch_1ni: [[[i32; 5]; 5]; 7],
    pub mismatch_23i: [[[i32; 5]; 5]; 7],
    pub mismatch_m: [[[i32; 5]; 5]; 7],
    pub mismatch_ext: [[[i32; 5]; 5]; 7],
    pub size_ninio_rev: [i32; 32 * 32],

    pub int11: [i32; 576],
    pub int21: [i32; 2304],
    pub int22: [i32; 9216],

    pub num_tri: i32,
    pub tri_keys: [u32; 8],
    pub tri_e: [i32; 8],
    pub num_tetra: i32,
    pub tetra_keys: [u32; 32],
    pub tetra_e: [i32; 32],
    pub num_hexa: i32,
    pub hexa_keys: [u32; 16],
    pub hexa_e: [i32; 16],
}

impl VrnaCudaParams {
    pub fn from_params(p: &EnergyParams, cfg: &FoldConfig) -> Box<Self> {
        let mut s = Box::new(Self {
            terminal_au: p.terminal_au,
            ml_closing: p.ml_closing,
            ml_intern: p.ml_intern,
            ml_base: p.ml_base,
            ninio: p.ninio,
            max_ninio: p.max_ninio,
            lxc: p.lxc,
            kt_dcal: p.kt_dcal,
            kt_kcal: p.kt_kcal,
            dangles: cfg.dangles,
            no_lp: if cfg.no_lp { 1 } else { 0 },
            no_gu: if cfg.no_gu { 1 } else { 0 },
            no_closing_gu: if cfg.no_closing_gu { 1 } else { 0 },
            no_tetra: if cfg.no_tetra { 1 } else { 0 },
            circ: if cfg.circ { 1 } else { 0 },
            max_bp_span: cfg.max_bp_span,
            hairpin: p.hairpin,
            bulge: p.bulge,
            internal: p.internal,
            stack: p.stack,
            dangle5: p.dangle5,
            dangle3: p.dangle3,
            mismatch_h: p.mismatch_h,
            mismatch_i: p.mismatch_i,
            mismatch_1ni: p.mismatch_1ni,
            mismatch_23i: p.mismatch_23i,
            mismatch_m: p.mismatch_m,
            mismatch_ext: p.mismatch_ext,
            size_ninio_rev: p.size_ninio_rev,
            int11: [0; 576],
            int21: [0; 2304],
            int22: [0; 9216],
            num_tri: p.triloops.len().min(8) as i32,
            tri_keys: [0; 8],
            tri_e: [0; 8],
            num_tetra: p.tetraloops.len().min(32) as i32,
            tetra_keys: [0; 32],
            tetra_e: [0; 32],
            num_hexa: p.hexaloops.len().min(16) as i32,
            hexa_keys: [0; 16],
            hexa_e: [0; 16],
        });
        s.int11.copy_from_slice(&p.int11);
        s.int21.copy_from_slice(&p.int21);
        s.int22.copy_from_slice(&p.int22);
        for (i, &(k, e)) in p.triloops.iter().take(8).enumerate() {
            s.tri_keys[i] = k;
            s.tri_e[i] = e;
        }
        for (i, &(k, e)) in p.tetraloops.iter().take(32).enumerate() {
            s.tetra_keys[i] = k;
            s.tetra_e[i] = e;
        }
        for (i, &(k, e)) in p.hexaloops.iter().take(16).enumerate() {
            s.hexa_keys[i] = k;
            s.hexa_e[i] = e;
        }
        s
    }
}

type ProbeFn = unsafe extern "C" fn(*mut c_int, *mut c_int, *mut c_int, *mut c_char, c_int) -> c_int;
type MfeBatchFn = unsafe extern "C" fn(
    *const VrnaCudaParams,
    c_int,
    *const u8,
    *const i32,
    *mut i32,
    *mut u8,
) -> c_int;
type PfBatchFn = unsafe extern "C" fn(
    *const VrnaCudaParams,
    c_int,
    *const u8,
    *const i32,
    *const i32,
    *mut f64,
    *mut f64,
    *mut f64,
    *mut u8,
    *mut u8,
) -> c_int;

extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}
const RTLD_NOW: c_int = 2;

pub struct CudaBackend {
    _handle: *mut c_void,
    pub lib_path: String,
    pub device_name: String,
    pub cuda_version: i32,
    mfe_batch: MfeBatchFn,
    pf_batch: PfBatchFn,
}

unsafe impl Send for CudaBackend {}
unsafe impl Sync for CudaBackend {}

static CUDA_BACKEND: OnceLock<Option<CudaBackend>> = OnceLock::new();

fn candidate_lib_paths() -> Vec<PathBuf> {
    let mut cands = Vec::new();
    if let Ok(env_p) = std::env::var("VIENNARNA_FAST_CUDA_LIB") {
        if !env_p.is_empty() {
            cands.push(PathBuf::from(env_p));
            return cands;
        }
    }
    let names = ["libviennarna_fast_cuda.so", "libviennarna_fast_cuda_cu12.so"];
    if let Ok(exe) = std::env::current_exe() {
        if let Ok(real) = std::fs::canonicalize(&exe) {
            if let Some(dir) = real.parent() {
                for n in &names {
                    cands.push(dir.join("../lib").join(n));
                }
                for n in &names {
                    cands.push(dir.join(n));
                }
            }
        }
    }
    for n in &names {
        cands.push(PathBuf::from(n));
    }
    cands
}

fn try_load_cuda() -> Option<CudaBackend> {
    if let Ok(v) = std::env::var("CUDA_VISIBLE_DEVICES") {
        let t = v.trim();
        if t.is_empty() || t == "-1" || t.eq_ignore_ascii_case("none") {
            return None;
        }
    }
    for path in candidate_lib_paths() {
        let s = path.to_string_lossy().into_owned();
        let cstr = match CString::new(s.as_str()) {
            Ok(c) => c,
            Err(_) => continue,
        };
        let handle = unsafe { dlopen(cstr.as_ptr(), RTLD_NOW) };
        if handle.is_null() {
            continue;
        }
        let p_probe = unsafe { dlsym(handle, c"vrna_cuda_probe".as_ptr()) };
        let p_mfe = unsafe { dlsym(handle, c"vrna_cuda_mfe_batch".as_ptr()) };
        let p_pf = unsafe { dlsym(handle, c"vrna_cuda_pf_batch".as_ptr()) };
        if p_probe.is_null() || p_mfe.is_null() || p_pf.is_null() {
            unsafe { dlclose(handle) };
            continue;
        }
        let probe: ProbeFn = unsafe { std::mem::transmute::<*mut std::ffi::c_void, ProbeFn>(p_probe) };
        let mut abi = 0;
        let mut cu_ver = 0;
        let mut dev_cnt = 0;
        let mut name_buf = [0u8; 128];
        let rc = unsafe {
            probe(
                &mut abi,
                &mut cu_ver,
                &mut dev_cnt,
                name_buf.as_mut_ptr() as *mut c_char,
                name_buf.len() as c_int,
            )
        };
        if rc == 0 && abi == VRNA_CUDA_ABI_VERSION && dev_cnt > 0 {
            let end = name_buf.iter().position(|&b| b == 0).unwrap_or(name_buf.len());
            let device_name = String::from_utf8_lossy(&name_buf[..end]).into_owned();
            return Some(CudaBackend {
                _handle: handle,
                lib_path: s,
                device_name,
                cuda_version: cu_ver,
                mfe_batch: unsafe { std::mem::transmute::<*mut std::ffi::c_void, MfeBatchFn>(p_mfe) },
                pf_batch: unsafe { std::mem::transmute::<*mut std::ffi::c_void, PfBatchFn>(p_pf) },
            });
        }
        unsafe { dlclose(handle) };
    }
    None
}

/// Lazily load CUDA backend. NEVER called when running in `--device cpu` (the default).
pub fn get_cuda_backend() -> Option<&'static CudaBackend> {
    CUDA_BACKEND.get_or_init(try_load_cuda).as_ref()
}

pub fn gpu_fold_mfe_batch(
    backend: &CudaBackend,
    seqs: &[String],
    params: &EnergyParams,
    cfg: &FoldConfig,
) -> Option<Vec<FoldResult>> {
    if seqs.is_empty() {
        return Some(Vec::new());
    }
    // Check if any sequence is too long for GPU workspace (max 3072) or unsupported dangles=1 on GPU
    if cfg.dangles == 1 {
        return None;
    }
    let max_len = seqs.iter().map(|s| s.len()).max().unwrap_or(0);
    if max_len > 3072 {
        return None;
    }

    let cparams = VrnaCudaParams::from_params(params, cfg);
    let mut concat = Vec::new();
    let mut offsets = Vec::with_capacity(seqs.len() + 1);
    offsets.push(0i32);
    for s in seqs {
        concat.extend_from_slice(&encode_seq(s.as_bytes()));
        offsets.push(concat.len() as i32);
    }
    let mut out_e = vec![0i32; seqs.len()];
    let mut out_db = vec![b'.'; concat.len()];

    let rc = unsafe {
        (backend.mfe_batch)(
            &*cparams,
            seqs.len() as c_int,
            concat.as_ptr(),
            offsets.as_ptr(),
            out_e.as_mut_ptr(),
            out_db.as_mut_ptr(),
        )
    };
    if rc != 0 {
        return None;
    }

    let mut res = Vec::with_capacity(seqs.len());
    for (idx, _) in seqs.iter().enumerate() {
        let a = offsets[idx] as usize;
        let b = offsets[idx + 1] as usize;
        let db = String::from_utf8(out_db[a..b].to_vec()).ok()?;
        res.push(FoldResult {
            energy_dcal: out_e[idx],
            structure: db,
        });
    }
    Some(res)
}

pub fn gpu_pf_batch(
    backend: &CudaBackend,
    seqs: &[String],
    mfe_energies: &[i32],
    params: &EnergyParams,
    cfg: &FoldConfig,
) -> Option<Vec<PfResult>> {
    if seqs.is_empty() {
        return Some(Vec::new());
    }
    // Fall back to CPU for MEA or circular PF or very long RNAs (> 1024 nt)
    if cfg.mea || cfg.circ {
        return None;
    }
    let max_len = seqs.iter().map(|s| s.len()).max().unwrap_or(0);
    if max_len > 1024 {
        return None;
    }

    let cparams = VrnaCudaParams::from_params(params, cfg);
    let mut concat = Vec::new();
    let mut offsets = Vec::with_capacity(seqs.len() + 1);
    offsets.push(0i32);
    for s in seqs {
        concat.extend_from_slice(&encode_seq(s.as_bytes()));
        offsets.push(concat.len() as i32);
    }
    let nseq = seqs.len();
    let mut out_ens = vec![0.0f64; nseq];
    let mut out_cdist = vec![0.0f64; nseq];
    let mut out_div = vec![0.0f64; nseq];
    let mut out_sum = vec![b'.'; concat.len()];
    let mut out_cstr = vec![b'.'; concat.len()];

    let rc = unsafe {
        (backend.pf_batch)(
            &*cparams,
            nseq as c_int,
            concat.as_ptr(),
            offsets.as_ptr(),
            mfe_energies.as_ptr(),
            out_ens.as_mut_ptr(),
            out_cdist.as_mut_ptr(),
            out_div.as_mut_ptr(),
            out_sum.as_mut_ptr(),
            out_cstr.as_mut_ptr(),
        )
    };
    if rc != 0 {
        return None;
    }

    let mut res = Vec::with_capacity(nseq);
    for i in 0..nseq {
        let a = offsets[i] as usize;
        let b = offsets[i + 1] as usize;
        let prob_summary = String::from_utf8(out_sum[a..b].to_vec()).ok()?;
        let centroid_struct = String::from_utf8(out_cstr[a..b].to_vec()).ok()?;
        let centroid_dcal = eval_structure(&seqs[i], &centroid_struct, params, cfg, false)
            .map(|r| r.energy_dcal)
            .unwrap_or(0);
        let mfe_kcal = (mfe_energies[i] as f64) / 100.0;
        let mfe_freq = ((out_ens[i] - mfe_kcal) / params.kt_kcal).exp().clamp(0.0, 1.0);
        res.push(PfResult {
            ensemble_kcal: out_ens[i],
            prob_summary,
            centroid_struct,
            centroid_dcal,
            centroid_dist: out_cdist[i],
            mfe_freq,
            diversity: out_div[i],
            mea_struct: None,
            mea_dcal: None,
            mea_score: None,
        });
    }
    Some(res)
}
