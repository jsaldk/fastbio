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
    fn hmm_cpu_simd_level() -> c_int;
    fn hmm_resolve_simd(requested: c_int) -> c_int;
    fn hmm_simd_name(level: c_int) -> *const c_char;
    fn hmm_henikoff_col_accum(
        col: *const u8,
        score_lut: *const f32,
        weights: *mut f32,
        nseq: i32,
        k_alpha: i32,
        simd_level: i32,
    );
    fn hmm_col_count(
        col: *const u8,
        counts: *mut u32,
        nseq: i32,
        k_alpha: i32,
        simd_level: i32,
    );
    fn hmm_viterbi_mi_row(
        m_len: i32,
        m_prev: *const f32,
        i_prev: *const f32,
        d_prev: *const f32,
        t_mm: *const f32,
        t_im: *const f32,
        t_dm: *const f32,
        t_mi: *const f32,
        t_ii: *const f32,
        emit_m: *const f32,
        emit_i: *const f32,
        entry_bias: f32,
        m_curr: *mut f32,
        i_curr: *mut f32,
        tb_m: *mut u8,
        tb_i: *mut u8,
        simd_level: i32,
    );
    fn hmm_viterbi_dp(
        m_len: i32,
        seq_len: i32,
        encoded_seq: *const u8,
        k_alpha: i32,
        t_mm: *const f32,
        t_im: *const f32,
        t_dm: *const f32,
        t_mi: *const f32,
        t_ii: *const f32,
        t_md: *const f32,
        t_dd: *const f32,
        emit_m: *const f32,
        emit_i: *const f32,
        entry_bias: f32,
        dp_buf: *mut f32,
        tb: *mut u8,
        simd_level: i32,
    ) -> HmmViterbiResult;
    fn hmm_viterbi_dp_batch8(
        m_len: i32,
        max_len: i32,
        seq_lens: *const i32,
        encoded_batch: *const u8,
        em_stride: i32,
        t_mm: *const f32,
        t_im: *const f32,
        t_dm: *const f32,
        t_mi: *const f32,
        t_ii: *const f32,
        t_md: *const f32,
        t_dd: *const f32,
        emit_m_ka: *const f32,
        emit_i_ka: *const f32,
        entry_bias: f32,
        dp_buf: *mut f32,
        tb_batch: *mut u8,
        out_scores: *mut f32,
        out_best_i: *mut i32,
        out_best_k: *mut i32,
        simd_level: i32,
    );
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct HmmViterbiResult {
    pub score: f32,
    pub best_i: i32,
    pub best_k: i32,
}

#[inline]
pub fn cpu_simd_level() -> i32 {
    unsafe { hmm_cpu_simd_level() }
}

#[inline]
pub fn resolve_simd(requested: i32) -> i32 {
    unsafe { hmm_resolve_simd(requested) }
}

pub fn simd_name(level: i32) -> &'static str {
    unsafe {
        let p = hmm_simd_name(level);
        CStr::from_ptr(p).to_str().unwrap_or("scalar")
    }
}

#[inline]
pub fn col_count(col: &[u8], counts: &mut [u32], k_alpha: usize, simd: i32) {
    debug_assert!(counts.len() > k_alpha);
    unsafe {
        hmm_col_count(
            col.as_ptr(),
            counts.as_mut_ptr(),
            col.len() as i32,
            k_alpha as i32,
            simd,
        );
    }
}

#[inline]
pub fn henikoff_col_accum(
    col: &[u8],
    score_lut: &[f32],
    weights: &mut [f32],
    k_alpha: usize,
    simd: i32,
) {
    debug_assert!(score_lut.len() > k_alpha);
    debug_assert!(weights.len() == col.len());
    unsafe {
        hmm_henikoff_col_accum(
            col.as_ptr(),
            score_lut.as_ptr(),
            weights.as_mut_ptr(),
            col.len() as i32,
            k_alpha as i32,
            simd,
        );
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub fn viterbi_mi_row(
    m_len: usize,
    m_prev: &[f32],
    i_prev: &[f32],
    d_prev: &[f32],
    t_mm: &[f32],
    t_im: &[f32],
    t_dm: &[f32],
    t_mi: &[f32],
    t_ii: &[f32],
    emit_m: &[f32],
    emit_i: &[f32],
    entry_bias: f32,
    m_curr: &mut [f32],
    i_curr: &mut [f32],
    tb_m: &mut [u8],
    tb_i: &mut [u8],
    simd: i32,
) {
    unsafe {
        hmm_viterbi_mi_row(
            m_len as i32,
            m_prev.as_ptr(),
            i_prev.as_ptr(),
            d_prev.as_ptr(),
            t_mm.as_ptr(),
            t_im.as_ptr(),
            t_dm.as_ptr(),
            t_mi.as_ptr(),
            t_ii.as_ptr(),
            emit_m.as_ptr(),
            emit_i.as_ptr(),
            entry_bias,
            m_curr.as_mut_ptr(),
            i_curr.as_mut_ptr(),
            tb_m.as_mut_ptr(),
            tb_i.as_mut_ptr(),
            simd,
        );
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub fn viterbi_dp(
    m_len: usize,
    encoded_seq: &[u8],
    k_alpha: usize,
    t_mm: &[f32],
    t_im: &[f32],
    t_dm: &[f32],
    t_mi: &[f32],
    t_ii: &[f32],
    t_md: &[f32],
    t_dd: &[f32],
    emit_m: &[f32],
    emit_i: &[f32],
    entry_bias: f32,
    dp_buf: &mut [f32],
    tb: &mut [u8],
    simd: i32,
) -> HmmViterbiResult {
    debug_assert!(dp_buf.len() >= 6 * (m_len + 1));
    debug_assert!(tb.len() >= (encoded_seq.len() + 1) * (m_len + 1));
    unsafe {
        hmm_viterbi_dp(
            m_len as i32,
            encoded_seq.len() as i32,
            encoded_seq.as_ptr(),
            k_alpha as i32,
            t_mm.as_ptr(),
            t_im.as_ptr(),
            t_dm.as_ptr(),
            t_mi.as_ptr(),
            t_ii.as_ptr(),
            t_md.as_ptr(),
            t_dd.as_ptr(),
            emit_m.as_ptr(),
            emit_i.as_ptr(),
            entry_bias,
            dp_buf.as_mut_ptr(),
            tb.as_mut_ptr(),
            simd,
        )
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub fn viterbi_dp_batch8(
    m_len: usize,
    max_len: usize,
    seq_lens: &[i32; 8],
    encoded_batch: &[u8],
    em_stride: usize,
    t_mm: &[f32],
    t_im: &[f32],
    t_dm: &[f32],
    t_mi: &[f32],
    t_ii: &[f32],
    t_md: &[f32],
    t_dd: &[f32],
    emit_m_ka: &[f32],
    emit_i_ka: &[f32],
    entry_bias: f32,
    dp_buf: &mut [f32],
    tb_batch: &mut [u8],
    out_scores: &mut [f32; 8],
    out_best_i: &mut [i32; 8],
    out_best_k: &mut [i32; 8],
    simd: i32,
) {
    debug_assert!(dp_buf.len() >= 6 * (m_len + 1) * 8);
    debug_assert!(tb_batch.len() >= (max_len + 1) * (m_len + 1) * 8);
    unsafe {
        hmm_viterbi_dp_batch8(
            m_len as i32,
            max_len as i32,
            seq_lens.as_ptr(),
            encoded_batch.as_ptr(),
            em_stride as i32,
            t_mm.as_ptr(),
            t_im.as_ptr(),
            t_dm.as_ptr(),
            t_mi.as_ptr(),
            t_ii.as_ptr(),
            t_md.as_ptr(),
            t_dd.as_ptr(),
            emit_m_ka.as_ptr(),
            emit_i_ka.as_ptr(),
            entry_bias,
            dp_buf.as_mut_ptr(),
            tb_batch.as_mut_ptr(),
            out_scores.as_mut_ptr(),
            out_best_i.as_mut_ptr(),
            out_best_k.as_mut_ptr(),
            simd,
        );
    }
}

/* ---- Dynamic CUDA 13 / CUDA 12 plugin loader (never called on --device cpu) ---- */

extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

const RTLD_LAZY: c_int = 1;

type FnCudaInit = extern "C" fn() -> c_int;
type FnCudaHenikoff = extern "C" fn(
    cols_cm: *const u8,
    score_luts: *const f32,
    weights_out: *mut f32,
    n_match_cols: i32,
    nseq: i32,
    k_alpha: i32,
) -> c_int;
type FnCudaViterbiBatch = extern "C" fn(
    m_len: i32,
    k_alpha: i32,
    n_seqs: i32,
    seq_data: *const u8,
    seq_offsets: *const i32,
    seq_lengths: *const i32,
    t_mm: *const f32,
    t_im: *const f32,
    t_dm: *const f32,
    t_mi: *const f32,
    t_ii: *const f32,
    t_md: *const f32,
    t_dd: *const f32,
    emit_m: *const f32,
    emit_i: *const f32,
    entry_bias: f32,
    scores_out: *mut f32,
    end_i_out: *mut i32,
    end_k_out: *mut i32,
) -> c_int;
type FnCudaLastError = extern "C" fn() -> *const c_char;

pub struct CudaApi {
    _handle: usize,
    henikoff: FnCudaHenikoff,
    viterbi_batch: FnCudaViterbiBatch,
    last_error: FnCudaLastError,
    pub lib_name: String,
}

unsafe impl Send for CudaApi {}
unsafe impl Sync for CudaApi {}

static CUDA_API: OnceLock<Result<CudaApi, String>> = OnceLock::new();

fn candidate_cuda_paths() -> Vec<PathBuf> {
    let mut out = Vec::new();
    let names = [
        "libhmmbuild_fast_cuda.so",
        "libhmmbuild_fast_cuda_cu12.so",
    ];
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            for n in &names {
                out.push(dir.join(n));
                out.push(dir.join("../lib").join(n));
            }
        }
    }
    for n in &names {
        out.push(PathBuf::from(n));
    }
    out
}

pub fn load_cuda() -> Result<&'static CudaApi, String> {
    let res = CUDA_API.get_or_init(|| {
        let mut errs = Vec::new();
        for path in candidate_cuda_paths() {
            if !path.exists() {
                continue;
            }
            let cpath = match CString::new(path.to_string_lossy().as_bytes()) {
                Ok(c) => c,
                Err(_) => continue,
            };
            unsafe {
                let h = dlopen(cpath.as_ptr(), RTLD_LAZY);
                if h.is_null() {
                    errs.push(format!("dlopen failed: {}", path.display()));
                    continue;
                }
                let p_init = dlsym(h, b"hmm_cuda_init\0".as_ptr() as *const c_char);
                let p_hen = dlsym(h, b"hmm_cuda_henikoff\0".as_ptr() as *const c_char);
                let p_vit = dlsym(h, b"hmm_cuda_viterbi_batch\0".as_ptr() as *const c_char);
                let p_err = dlsym(h, b"hmm_cuda_last_error\0".as_ptr() as *const c_char);
                if p_init.is_null() || p_hen.is_null() || p_vit.is_null() || p_err.is_null() {
                    errs.push(format!("missing symbols in {}", path.display()));
                    continue;
                }
                let init: FnCudaInit = std::mem::transmute(p_init);
                let henikoff: FnCudaHenikoff = std::mem::transmute(p_hen);
                let viterbi_batch: FnCudaViterbiBatch = std::mem::transmute(p_vit);
                let last_error: FnCudaLastError = std::mem::transmute(p_err);
                if init() != 0 {
                    let msg = CStr::from_ptr(last_error()).to_string_lossy().into_owned();
                    errs.push(format!("{}: {msg}", path.display()));
                    continue;
                }
                return Ok(CudaApi {
                    _handle: h as usize,
                    henikoff,
                    viterbi_batch,
                    last_error,
                    lib_name: path.to_string_lossy().into_owned(),
                });
            }
        }
        if errs.is_empty() {
            Err("no CUDA plugin found (libhmmbuild_fast_cuda.so / _cu12.so)".to_string())
        } else {
            Err(errs.join("; "))
        }
    });
    res.as_ref().map_err(|e| e.clone())
}

impl CudaApi {
    pub fn henikoff_weights(
        &self,
        cols_cm: &[u8],
        score_luts: &[f32],
        weights_out: &mut [f32],
        n_match_cols: usize,
        nseq: usize,
        k_alpha: usize,
    ) -> Result<(), String> {
        let rc = (self.henikoff)(
            cols_cm.as_ptr(),
            score_luts.as_ptr(),
            weights_out.as_mut_ptr(),
            n_match_cols as i32,
            nseq as i32,
            k_alpha as i32,
        );
        if rc != 0 {
            let msg = unsafe { CStr::from_ptr((self.last_error)()).to_string_lossy().into_owned() };
            Err(format!("CUDA henikoff failed: {msg}"))
        } else {
            Ok(())
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn viterbi_batch(
        &self,
        m_len: usize,
        k_alpha: usize,
        seq_data: &[u8],
        seq_offsets: &[i32],
        seq_lengths: &[i32],
        t_mm: &[f32],
        t_im: &[f32],
        t_dm: &[f32],
        t_mi: &[f32],
        t_ii: &[f32],
        t_md: &[f32],
        t_dd: &[f32],
        emit_m: &[f32],
        emit_i: &[f32],
        entry_bias: f32,
        scores_out: &mut [f32],
        end_i_out: &mut [i32],
        end_k_out: &mut [i32],
    ) -> Result<(), String> {
        let n_seqs = seq_offsets.len();
        let rc = (self.viterbi_batch)(
            m_len as i32,
            k_alpha as i32,
            n_seqs as i32,
            seq_data.as_ptr(),
            seq_offsets.as_ptr(),
            seq_lengths.as_ptr(),
            t_mm.as_ptr(),
            t_im.as_ptr(),
            t_dm.as_ptr(),
            t_mi.as_ptr(),
            t_ii.as_ptr(),
            t_md.as_ptr(),
            t_dd.as_ptr(),
            emit_m.as_ptr(),
            emit_i.as_ptr(),
            entry_bias,
            scores_out.as_mut_ptr(),
            end_i_out.as_mut_ptr(),
            end_k_out.as_mut_ptr(),
        );
        if rc != 0 {
            let msg = unsafe { CStr::from_ptr((self.last_error)()).to_string_lossy().into_owned() };
            Err(format!("CUDA viterbi_batch failed: {msg}"))
        } else {
            Ok(())
        }
    }
}
