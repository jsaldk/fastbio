//! Safe FFI bindings to the statically-linked C11 + AVX2/AVX-512 PLM engine.

use std::ffi::CStr;
use std::os::raw::{c_char, c_int};

pub const SIMD_AUTO: i32 = 0;
pub const SIMD_SCALAR: i32 = 1;
pub const SIMD_AVX2: i32 = 2;
pub const SIMD_AVX512: i32 = 3;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CcmParams {
    pub nrow: i32,
    pub ncol: i32,
    pub threads: i32,
    pub max_iter: i32,
    pub last_k: i32,
    pub no_apc: i32,
    pub renorm: i32,
    pub simd_mode: i32,
    pub has_init: i32,
    pub quiet: i32,
    pub id_thresh: f64,
    pub lfactor: f64,
    pub epsilon: f64,
    pub lambda_v: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct CcmStats {
    pub b_eff: f64,
    pub w_mean: f64,
    pub w_min: f64,
    pub w_max: f64,
    pub final_fx: f64,
    pub x_norm: f64,
    pub iters: i32,
    pub evals: i32,
    pub simd_used: i32,
    pub status: i32,
}

extern "C" {
    fn ccm_cpu_run(
        seqs: *const u8,
        params: *const CcmParams,
        v_io: *mut f32,
        e_u_io: *mut f32,
        mat_out: *mut f64,
        stats: *mut CcmStats,
        err_buf: *mut c_char,
        err_cap: c_int,
    ) -> i32;
}

pub fn simd_name(code: i32) -> &'static str {
    match code {
        SIMD_SCALAR => "scalar",
        SIMD_AVX2 => "avx2",
        SIMD_AVX512 => "avx512",
        _ => "auto",
    }
}

pub fn run_cpu(
    seqs: &[u8],
    params: &CcmParams,
    v_io: &mut [f32],
    e_u_io: &mut [f32],
    mat_out: &mut [f64],
) -> Result<CcmStats, String> {
    let l = params.ncol as usize;
    let n = params.nrow as usize;
    assert_eq!(seqs.len(), n * l);
    assert_eq!(v_io.len(), l * 20);
    assert_eq!(e_u_io.len(), (l * (l - 1) / 2) * 441);
    assert_eq!(mat_out.len(), l * l);

    let mut stats = CcmStats::default();
    let mut err_buf = vec![0 as c_char; 512];
    let rc = unsafe {
        ccm_cpu_run(
            seqs.as_ptr(),
            params as *const CcmParams,
            v_io.as_mut_ptr(),
            e_u_io.as_mut_ptr(),
            mat_out.as_mut_ptr(),
            &mut stats as *mut CcmStats,
            err_buf.as_mut_ptr(),
            err_buf.len() as c_int,
        )
    };
    if rc != 0 {
        let msg = unsafe { CStr::from_ptr(err_buf.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        return Err(if msg.is_empty() {
            format!("CPU PLM engine failed with code {}", rc)
        } else {
            msg
        });
    }
    Ok(stats)
}
