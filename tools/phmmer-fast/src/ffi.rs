/// FFI bindings to the C11 runtime-dispatched SIMD library and optional
/// dynamically loaded CUDA 13 / CUDA 12 driver-API plugins.
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_void};
use std::path::PathBuf;
use std::sync::OnceLock;

pub const SIMD_AUTO: i32 = 0;
pub const SIMD_SCALAR: i32 = 1;
pub const SIMD_AVX2: i32 = 2;
pub const SIMD_AVX512: i32 = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Device {
    Cpu,
    Gpu,
}

impl Device {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "cpu" => Ok(Device::Cpu),
            "gpu" | "cuda" => Ok(Device::Gpu),
            other => Err(format!("invalid --device '{other}' (expected cpu|gpu|cuda)")),
        }
    }
}

pub fn parse_simd(s: &str) -> Result<i32, String> {
    match s.to_ascii_lowercase().as_str() {
        "auto" => Ok(SIMD_AUTO),
        "scalar" => Ok(SIMD_SCALAR),
        "avx2" => Ok(SIMD_AVX2),
        "avx512" | "avx-512" => Ok(SIMD_AVX512),
        other => Err(format!(
            "invalid --simd '{other}' (expected auto|avx512|avx2|scalar)"
        )),
    }
}

extern "C" {
    fn phmmer_cpu_simd_level() -> c_int;
    fn phmmer_resolve_simd(requested: c_int) -> c_int;
    fn phmmer_simd_name(level: c_int) -> *const c_char;
    fn phmmer_msv_u8(
        seq: *const u8,
        seq_len: usize,
        emit_u8: *const u8,
        m_len: i32,
        k_alpha: i32,
        bias_b: u8,
        tbm_b: u8,
        tec_b: u8,
        work: *mut u8,
        simd_level: i32,
    ) -> u8;
    fn phmmer_msv_stripe_width(simd_level: i32) -> i32;
    fn phmmer_msv_pack_tiled_u8(
        emit_u8: *const u8,
        m_len: i32,
        k_alpha: i32,
        simd_level: i32,
        tiled_out: *mut u8,
    );
    fn phmmer_msv_tiled_u8(
        seq: *const u8,
        seq_len: usize,
        tiled_emit: *const u8,
        m_len: i32,
        k_alpha: i32,
        bias_b: u8,
        work: *mut u8,
        simd_level: i32,
    ) -> u8;
    fn phmmer_msv_plan_blocks(seq_len: usize, out_last_blk: *mut usize) -> usize;
    fn phmmer_msv_pair_nmin(len0: usize, len1: usize) -> usize;
    fn phmmer_msv_tiled_batch_u8(
        seqs_flat: *const u8,
        offsets: *const u64,
        start_idx: i32,
        end_idx: i32,
        tiled_emit: *const u8,
        m_len: i32,
        k_alpha: i32,
        bias_b: u8,
        out_scores: *mut u8,
        work: *mut u8,
        simd_level: i32,
    );
    fn phmmer_viterbi_i32(
        seq: *const u8,
        seq_len: i32,
        emit_i32: *const i32,
        m_len: i32,
        k_alpha: i32,
        gap_open: i32,
        gap_ext: i32,
        work_i32: *mut i32,
        out_end_m: *mut i32,
        out_end_t: *mut i32,
        simd_level: i32,
    ) -> i32;
    fn phmmer_viterbi_tb_i32(
        seq: *const u8,
        t_len: i32,
        emit_i32: *const i32,
        m_len: i32,
        m_win: i32,
        k_alpha: i32,
        gap_open: i32,
        gap_ext: i32,
        work_i32: *mut i32,
        tb_packed: *mut u8,
        simd_level: i32,
    );
}

pub fn cpu_simd_level() -> i32 {
    unsafe { phmmer_cpu_simd_level() }
}

pub fn resolve_simd(requested: i32) -> i32 {
    unsafe { phmmer_resolve_simd(requested) }
}

pub fn simd_name(level: i32) -> &'static str {
    unsafe {
        let p = phmmer_simd_name(level);
        if p.is_null() {
            "scalar"
        } else {
            CStr::from_ptr(p).to_str().unwrap_or("scalar")
        }
    }
}

pub fn msv_plan_blocks(seq_len: usize) -> (usize, usize) {
    let mut last_blk = 0usize;
    let n_blocks = unsafe { phmmer_msv_plan_blocks(seq_len, &mut last_blk) };
    (n_blocks, last_blk)
}

pub fn msv_pair_nmin(len0: usize, len1: usize) -> usize {
    unsafe { phmmer_msv_pair_nmin(len0, len1) }
}

#[inline]
pub fn msv_u8(
    seq: &[u8],
    emit_u8: &[u8],
    m_len: usize,
    k_alpha: usize,
    bias_b: u8,
    tbm_b: u8,
    tec_b: u8,
    work: &mut [u8],
    simd_level: i32,
) -> u8 {
    debug_assert!(work.len() >= 2 * (m_len + 65));
    debug_assert!(emit_u8.len() >= (k_alpha + 1) * m_len);
    unsafe {
        phmmer_msv_u8(
            seq.as_ptr(),
            seq.len(),
            emit_u8.as_ptr(),
            m_len as i32,
            k_alpha as i32,
            bias_b,
            tbm_b,
            tec_b,
            work.as_mut_ptr(),
            simd_level,
        )
    }
}

pub struct StripedMsvProfile {
    pub data: Vec<u8>,
    pub m_len: usize,
    pub q_seg: usize,
    pub width: usize,
    pub k_alpha: usize,
    pub simd: i32,
}

impl StripedMsvProfile {
    pub fn pack(emit_u8: &[u8], m_len: usize, k_alpha: usize, simd_level: i32) -> Self {
        let simd = resolve_simd(simd_level);
        if simd == SIMD_SCALAR {
            return Self {
                data: emit_u8.to_vec(),
                m_len,
                q_seg: m_len,
                width: 1,
                k_alpha,
                simd,
            };
        }
        let w = unsafe { phmmer_msv_stripe_width(simd) as usize };
        let c_max = 8 * w;
        let q_total = if m_len <= c_max {
            (m_len + w - 1) / w
        } else {
            let n_full = m_len / c_max;
            let rem = m_len % c_max;
            n_full * 8 + if rem > 0 { (rem + w - 1) / w } else { 0 }
        };
        let mut data = vec![0u8; (k_alpha + 1) * q_total * w];
        unsafe {
            phmmer_msv_pack_tiled_u8(
                emit_u8.as_ptr(),
                m_len as i32,
                k_alpha as i32,
                simd,
                data.as_mut_ptr(),
            );
        }
        Self { data, m_len, q_seg: q_total, width: w, k_alpha, simd }
    }

    pub fn work_bytes(&self) -> usize {
        if self.simd == SIMD_SCALAR {
            2 * (self.m_len + 65)
        } else {
            let c_max = 8 * self.width;
            let n_chunks = (self.m_len + c_max - 1) / c_max.max(1);
            (self.q_seg + n_chunks + 2) * self.width + n_chunks + 64
        }
    }

    #[inline]
    pub fn score(&self, seq: &[u8], bias_b: u8, work: &mut [u8]) -> u8 {
        assert!(work.len() >= self.work_bytes());
        unsafe {
            phmmer_msv_tiled_u8(
                seq.as_ptr(),
                seq.len(),
                self.data.as_ptr(),
                self.m_len as i32,
                self.k_alpha as i32,
                bias_b,
                work.as_mut_ptr(),
                self.simd,
            )
        }
    }

    #[inline]
    pub fn score_batch(
        &self,
        seqs_flat: &[u8],
        offsets: &[u64],
        start_idx: usize,
        end_idx: usize,
        bias_b: u8,
        out_scores: &mut [u8],
        work: &mut [u8],
    ) {
        assert!(work.len() >= self.work_bytes());
        assert!(out_scores.len() >= end_idx.saturating_sub(start_idx));
        unsafe {
            phmmer_msv_tiled_batch_u8(
                seqs_flat.as_ptr(),
                offsets.as_ptr(),
                start_idx as i32,
                end_idx as i32,
                self.data.as_ptr(),
                self.m_len as i32,
                self.k_alpha as i32,
                bias_b,
                out_scores.as_mut_ptr(),
                work.as_mut_ptr(),
                self.simd,
            );
        }
    }
}

#[inline]
pub fn viterbi_i32(
    seq: &[u8],
    emit_i32: &[i32],
    m_len: usize,
    k_alpha: usize,
    gap_open: i32,
    gap_ext: i32,
    work_i32: &mut [i32],
    simd_level: i32,
) -> (i32, i32, i32) {
    assert!(work_i32.len() >= 4 * (m_len + 1));
    assert!(emit_i32.len() >= (k_alpha + 1) * m_len);
    let mut end_m: i32 = 0;
    let mut end_t: i32 = 0;
    let sc = unsafe {
        phmmer_viterbi_i32(
            seq.as_ptr(),
            seq.len() as i32,
            emit_i32.as_ptr(),
            m_len as i32,
            k_alpha as i32,
            gap_open,
            gap_ext,
            work_i32.as_mut_ptr(),
            &mut end_m,
            &mut end_t,
            simd_level,
        )
    };
    (sc, end_m, end_t)
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn viterbi_tb_i32(
    seq: &[u8],
    emit_i32: &[i32],
    m_len: usize,
    m_win: usize,
    k_alpha: usize,
    gap_open: i32,
    gap_ext: i32,
    work_i32: &mut [i32],
    tb_packed: &mut [u8],
    simd_level: i32,
) {
    assert!(m_win <= m_len);
    assert!(work_i32.len() >= 4 * (m_win + 1));
    assert!(emit_i32.len() >= (k_alpha + 1) * m_len);
    assert!(tb_packed.len() >= (seq.len() + 1) * (m_win + 1));
    unsafe {
        phmmer_viterbi_tb_i32(
            seq.as_ptr(),
            seq.len() as i32,
            emit_i32.as_ptr(),
            m_len as i32,
            m_win as i32,
            k_alpha as i32,
            gap_open,
            gap_ext,
            work_i32.as_mut_ptr(),
            tb_packed.as_mut_ptr(),
            simd_level,
        );
    }
}

/* ---- Optional runtime-loaded CUDA 13 / CUDA 12 driver-API plugin ---- */

const RTLD_LAZY: c_int = 1;

extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

type FnInit = unsafe extern "C" fn() -> c_int;
type FnLastError = unsafe extern "C" fn() -> *const c_char;
type FnUploadDb = unsafe extern "C" fn(*const u8, usize, *const u64, i32, u64) -> c_int;
type FnMsvBatch = unsafe extern "C" fn(*const u8, i32, i32, u8, u8, u8, i32, *mut u8) -> c_int;
type FnVitBatch = unsafe extern "C" fn(
    *const i32,
    i32,
    *const i32,
    i32,
    i32,
    i32,
    i32,
    *mut i32,
    *mut i32,
    *mut i32,
) -> c_int;

pub struct CudaPlugin {
    pub path: PathBuf,
    last_error: FnLastError,
    upload_db: FnUploadDb,
    msv_batch: FnMsvBatch,
    vit_batch: FnVitBatch,
}

unsafe impl Send for CudaPlugin {}
unsafe impl Sync for CudaPlugin {}

impl CudaPlugin {
    pub fn last_err(&self) -> String {
        unsafe {
            let p = (self.last_error)();
            if p.is_null() {
                "unknown CUDA error".to_string()
            } else {
                CStr::from_ptr(p).to_string_lossy().into_owned()
            }
        }
    }

    pub fn upload_db(&self, seqs_flat: &[u8], offsets: &[u64], n_targets: usize, db_tag: u64) -> Result<(), String> {
        let rc = unsafe {
            (self.upload_db)(
                seqs_flat.as_ptr(),
                seqs_flat.len(),
                offsets.as_ptr(),
                n_targets as i32,
                db_tag,
            )
        };
        if rc == 0 { Ok(()) } else { Err(self.last_err()) }
    }

    pub fn msv_batch(
        &self,
        emit_u8: &[u8],
        m_len: usize,
        k_alpha: usize,
        bias_b: u8,
        tbm_b: u8,
        tec_b: u8,
        n_targets: usize,
        out_scores: &mut [u8],
    ) -> Result<(), String> {
        let rc = unsafe {
            (self.msv_batch)(
                emit_u8.as_ptr(),
                m_len as i32,
                k_alpha as i32,
                bias_b,
                tbm_b,
                tec_b,
                n_targets as i32,
                out_scores.as_mut_ptr(),
            )
        };
        if rc == 0 { Ok(()) } else { Err(self.last_err()) }
    }

    pub fn viterbi_batch(
        &self,
        cand_indices: &[i32],
        emit_i32: &[i32],
        m_len: usize,
        k_alpha: usize,
        gap_open: i32,
        gap_ext: i32,
        out_scores: &mut [i32],
        out_end_m: &mut [i32],
        out_end_t: &mut [i32],
    ) -> Result<(), String> {
        let rc = unsafe {
            (self.vit_batch)(
                cand_indices.as_ptr(),
                cand_indices.len() as i32,
                emit_i32.as_ptr(),
                m_len as i32,
                k_alpha as i32,
                gap_open,
                gap_ext,
                out_scores.as_mut_ptr(),
                out_end_m.as_mut_ptr(),
                out_end_t.as_mut_ptr(),
            )
        };
        if rc == 0 { Ok(()) } else { Err(self.last_err()) }
    }
}

static CUDA_PLUGIN: OnceLock<Result<CudaPlugin, String>> = OnceLock::new();

fn candidate_cuda_paths() -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Ok(p) = std::env::var("PHMMER_FAST_CUDA_LIB") {
        if !p.is_empty() {
            out.push(PathBuf::from(p));
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            out.push(dir.join("../lib/libphmmer_fast_cuda.so"));
            out.push(dir.join("../lib/libphmmer_fast_cuda_cu12.so"));
            out.push(dir.join("libphmmer_fast_cuda.so"));
            out.push(dir.join("libphmmer_fast_cuda_cu12.so"));
        }
    }
    out
}

unsafe fn load_sym<T: Copy>(handle: *mut c_void, name: &str) -> Result<T, String> {
    let cname = CString::new(name).unwrap();
    let ptr = dlsym(handle, cname.as_ptr());
    if ptr.is_null() {
        return Err(format!("missing symbol {name}"));
    }
    Ok(std::mem::transmute_copy(&ptr))
}

pub fn load_cuda_plugin() -> Result<&'static CudaPlugin, String> {
    let res = CUDA_PLUGIN.get_or_init(|| {
        let mut errs = Vec::new();
        for path in candidate_cuda_paths() {
            if !path.is_file() {
                continue;
            }
            let cpath = match CString::new(path.to_string_lossy().as_bytes()) {
                Ok(c) => c,
                Err(_) => continue,
            };
            let handle = unsafe { dlopen(cpath.as_ptr(), RTLD_LAZY) };
            if handle.is_null() {
                errs.push(format!("{}: dlopen failed", path.display()));
                continue;
            }
            let loaded: Result<CudaPlugin, String> = unsafe {
                let init: FnInit = load_sym(handle, "phmmer_cuda_init")?;
                let last_error: FnLastError = load_sym(handle, "phmmer_cuda_last_error")?;
                let upload_db: FnUploadDb = load_sym(handle, "phmmer_cuda_upload_db")?;
                let msv_batch: FnMsvBatch = load_sym(handle, "phmmer_cuda_msv_batch")?;
                let vit_batch: FnVitBatch = load_sym(handle, "phmmer_cuda_viterbi_batch")?;
                if init() != 0 {
                    let msg = CStr::from_ptr(last_error()).to_string_lossy().into_owned();
                    Err(msg)
                } else {
                    Ok(CudaPlugin {
                        path: path.clone(),
                        last_error,
                        upload_db,
                        msv_batch,
                        vit_batch,
                    })
                }
            };
            match loaded {
                Ok(p) => return Ok(p),
                Err(e) => errs.push(format!("{}: {e}", path.display())),
            }
        }
        Err(if errs.is_empty() {
            "no CUDA plugin found (expected ../lib/libphmmer_fast_cuda.so)".to_string()
        } else {
            format!("CUDA plugin init failed: {}", errs.join("; "))
        })
    });
    res.as_ref().map_err(|e| e.clone())
}
