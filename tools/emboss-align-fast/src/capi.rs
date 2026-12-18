//! C ABI (libemboss_align_fast.so). Same engine and numbers as the CLI:
//!
//! ```c
//! typedef struct {
//!     float score;            /* EMBOSS Score                          */
//!     int32_t length, identity, similarity, gaps;
//!     int32_t start1, start2; /* 1-based first aligned residue of a, b */
//!     char *aln_a, *aln_b;    /* gapped strings, '-' for gaps          */
//! } eaf_result;
//!
//! /* program: 0 needle, 1 water. matrix: builtin name or file path, NULL =
//!  * EBLOSUM62 (EDNAFULL when both sequences look nucleic). device: 0 auto,
//!  * 1 cuda, 2 cpu. Returns 0 on success, -1 on error (see eaf_last_error). */
//! int eaf_align_batch(int program, const char *a, const char *const *bs, int n,
//!                     const char *matrix, float gapopen, float gapextend,
//!                     int endweight, float endopen, float endextend,
//!                     int threads, int device, eaf_result *out);
//! int eaf_align(int program, const char *a, const char *b, const char *matrix,
//!               float gapopen, float gapextend, int endweight, float endopen,
//!               float endextend, eaf_result *out);
//! void eaf_result_free(eaf_result *r);      /* frees aln_a / aln_b */
//! const char *eaf_last_error(void);          /* thread-local message */
//! const char *eaf_version(void);
//! ```

use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::{c_char, c_float, c_int, CStr, CString};
use std::sync::{Mutex, OnceLock};

use crate::align::aj_round_float;
use crate::engine::{AlignParams, Device, Engine};
use crate::matrix::Matrix;
use crate::report::{alignment_stats, Program};
use crate::seqio::looks_nucleotide;

#[repr(C)]
pub struct EafResult {
    pub score: c_float,
    pub length: i32,
    pub identity: i32,
    pub similarity: i32,
    pub gaps: i32,
    pub start1: i32,
    pub start2: i32,
    pub aln_a: *mut c_char,
    pub aln_b: *mut c_char,
}

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
}

fn set_error(msg: &str) -> c_int {
    let c = CString::new(msg.replace('\0', " ")).unwrap();
    LAST_ERROR.with(|e| *e.borrow_mut() = c);
    -1
}

fn matrix_cached(name: &str) -> Result<&'static Matrix, String> {
    static CACHE: OnceLock<Mutex<HashMap<String, &'static Matrix>>> = OnceLock::new();
    let mut m = CACHE.get_or_init(|| Mutex::new(HashMap::new())).lock().unwrap();
    if let Some(&mat) = m.get(name) {
        return Ok(mat);
    }
    let mat: &'static Matrix = Box::leak(Box::new(Matrix::load(name)?));
    m.insert(name.to_string(), mat);
    Ok(mat)
}

/// Letters and '*' only, as the CLI keeps them after reading.
fn clean(p: *const c_char) -> Result<Vec<u8>, String> {
    if p.is_null() {
        return Err("NULL sequence".into());
    }
    let s = unsafe { CStr::from_ptr(p) }.to_bytes();
    let v: Vec<u8> = s.iter().copied().filter(|c| c.is_ascii_alphabetic() || *c == b'*').collect();
    if v.is_empty() {
        return Err("empty sequence".into());
    }
    Ok(v)
}

fn checked_penalty(name: &str, v: f32, lo: f32, hi: f32) -> Result<f32, String> {
    if !(v >= lo && v <= hi) {
        return Err(format!("{} {} outside [{}, {}]", name, v, lo, hi));
    }
    Ok(v)
}

#[allow(clippy::too_many_arguments)]
fn align_batch(
    program: c_int,
    a: *const c_char,
    bs: *const *const c_char,
    n: c_int,
    matrix: *const c_char,
    gapopen: f32,
    gapextend: f32,
    endweight: c_int,
    endopen: f32,
    endextend: f32,
    threads: c_int,
    device: c_int,
    out: *mut EafResult,
) -> Result<(), String> {
    let program = match program {
        0 => Program::Needle,
        1 => Program::Water,
        p => return Err(format!("program {} (0 needle, 1 water)", p)),
    };
    let device = match device {
        0 => Device::Auto,
        1 => Device::Cuda,
        2 => Device::Cpu,
        d => return Err(format!("device {} (0 auto, 1 cuda, 2 cpu)", d)),
    };
    if n < 0 || (n > 0 && (bs.is_null() || out.is_null())) {
        return Err("bad batch arguments".into());
    }
    let n = n as usize;
    let a = clean(a)?;
    let bs_raw: Vec<Vec<u8>> = (0..n).map(|i| clean(unsafe { *bs.add(i) })).collect::<Result<_, _>>()?;
    let mname = if matrix.is_null() {
        let nuc = looks_nucleotide(&a) && bs_raw.iter().all(|b| looks_nucleotide(b));
        if nuc { "EDNAFULL".to_string() } else { "EBLOSUM62".to_string() }
    } else {
        unsafe { CStr::from_ptr(matrix) }.to_string_lossy().into_owned()
    };
    let mat = matrix_cached(&mname)?;
    let params = AlignParams {
        program,
        gapopen: aj_round_float(checked_penalty("gapopen", gapopen, 0.0, 100.0)?, 8),
        gapextend: aj_round_float(checked_penalty("gapextend", gapextend, 0.0, 10.0)?, 8),
        endopen: checked_penalty("endopen", endopen, 0.0, 100.0)?,
        endextend: checked_penalty("endextend", endextend, 0.0, 10.0)?,
        endweight: endweight != 0,
    };
    let threads = if threads > 0 {
        threads as usize
    } else {
        std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
    };
    let engine = Engine::new(mat, params, threads, device)?;
    let acodes: Vec<u8> = a.iter().map(|&c| mat.code(c)).collect();
    let bcodes: Vec<Vec<u8>> = bs_raw.iter().map(|b| b.iter().map(|&c| mat.code(c)).collect()).collect();
    let refs: Vec<&[u8]> = bcodes.iter().map(|v| v.as_slice()).collect();
    let alns = engine.align_many(&acodes, &refs);
    for (i, aln) in alns.iter().enumerate() {
        let (sa, sb, st) = alignment_stats(&a, &bs_raw[i], aln, mat);
        let r = EafResult {
            score: aln.score,
            length: st.length as i32,
            identity: st.identity as i32,
            similarity: st.similarity as i32,
            gaps: st.gaps as i32,
            start1: aln.start1 as i32 + 1,
            start2: aln.start2 as i32 + 1,
            aln_a: CString::new(sa).unwrap().into_raw(),
            aln_b: CString::new(sb).unwrap().into_raw(),
        };
        unsafe { out.add(i).write(r) };
    }
    Ok(())
}

/// # Safety
/// `a` and every `bs[i]` are NUL-terminated strings; `out` holds `n` results.
#[no_mangle]
pub unsafe extern "C" fn eaf_align_batch(
    program: c_int,
    a: *const c_char,
    bs: *const *const c_char,
    n: c_int,
    matrix: *const c_char,
    gapopen: c_float,
    gapextend: c_float,
    endweight: c_int,
    endopen: c_float,
    endextend: c_float,
    threads: c_int,
    device: c_int,
    out: *mut EafResult,
) -> c_int {
    match align_batch(program, a, bs, n, matrix, gapopen, gapextend, endweight, endopen, endextend, threads, device, out) {
        Ok(()) => 0,
        Err(e) => set_error(&e),
    }
}

/// # Safety
/// `a`, `b` are NUL-terminated strings; `out` points to one result.
#[no_mangle]
pub unsafe extern "C" fn eaf_align(
    program: c_int,
    a: *const c_char,
    b: *const c_char,
    matrix: *const c_char,
    gapopen: c_float,
    gapextend: c_float,
    endweight: c_int,
    endopen: c_float,
    endextend: c_float,
    out: *mut EafResult,
) -> c_int {
    let bs = [b];
    eaf_align_batch(program, a, bs.as_ptr(), 1, matrix, gapopen, gapextend, endweight, endopen, endextend, 1, 2, out)
}

/// # Safety
/// `r` was filled by eaf_align / eaf_align_batch and not freed before.
#[no_mangle]
pub unsafe extern "C" fn eaf_result_free(r: *mut EafResult) {
    if r.is_null() {
        return;
    }
    let r = &mut *r;
    if !r.aln_a.is_null() {
        drop(CString::from_raw(r.aln_a));
        r.aln_a = std::ptr::null_mut();
    }
    if !r.aln_b.is_null() {
        drop(CString::from_raw(r.aln_b));
        r.aln_b = std::ptr::null_mut();
    }
}

#[no_mangle]
pub extern "C" fn eaf_last_error() -> *const c_char {
    LAST_ERROR.with(|e| e.borrow().as_ptr())
}

#[no_mangle]
pub extern "C" fn eaf_version() -> *const c_char {
    concat!("emboss-align-fast ", env!("CARGO_PKG_VERSION"), "\0").as_ptr() as *const c_char
}
