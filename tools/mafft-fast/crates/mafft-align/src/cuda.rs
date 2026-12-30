//! Dynamic (`dlopen`) CUDA backend loader for `mafft-fast`.
//!
//! Zero link-time dependency on CUDA: the main binary links only `libc`,
//! `libm`, and `libgcc_s`. At runtime we probe:
//!   1. `$MAFFT_FAST_CUDA_LIB` (explicit override, e.g. for CU12 testing)
//!   2. `<exe_dir>/libmafft_cuda.so` (CUDA 13)
//!   3. `<exe_dir>/../lib/libmafft_cuda.so` (CUDA 13)
//!   4. `<exe_dir>/libmafft_cuda_cu12.so` (CUDA 12 fallback)
//!   5. `<exe_dir>/../lib/libmafft_cuda_cu12.so` (CUDA 12 fallback)
//!   6. Standard `libmafft_cuda.so` / `libmafft_cuda_cu12.so` on `LD_LIBRARY_PATH`
//!
//! If no CUDA library or GPU is usable (or `--device cpu` / `CUDA_VISIBLE_DEVICES=""`),
//! every call cleanly returns `None` and `batch.rs` runs the AVX-512 / AVX2 CPU path.

use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_void};
use std::path::PathBuf;
use std::sync::atomic::{AtomicI32, AtomicU8, Ordering};
use std::sync::OnceLock;

use rayon::prelude::*;

use crate::batch::{BatchKind, IntPairParams};
use crate::dp::{AlignOp, Alignment};

/// Requested execution device (`0 = auto`, `1 = cuda`, `2 = cpu`).
static DEVICE_MODE: AtomicU8 = AtomicU8::new(0);
/// Selected GPU ordinal (`-1 = default 0`).
static GPU_ID: AtomicI32 = AtomicI32::new(0);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceMode {
    Auto = 0,
    Cuda = 1,
    Cpu = 2,
}

pub fn set_device_mode(mode: DeviceMode) {
    DEVICE_MODE.store(mode as u8, Ordering::Relaxed);
}

pub fn device_mode() -> DeviceMode {
    match DEVICE_MODE.load(Ordering::Relaxed) {
        1 => DeviceMode::Cuda,
        2 => DeviceMode::Cpu,
        _ => DeviceMode::Auto,
    }
}

pub fn set_gpu_id(id: i32) {
    GPU_ID.store(id, Ordering::Relaxed);
}

pub fn gpu_id() -> i32 {
    GPU_ID.load(Ordering::Relaxed)
}

type FnAvailable = unsafe extern "C" fn(c_int) -> c_int;
type FnDeviceInfo = unsafe extern "C" fn(c_int, *mut c_char, c_int) -> c_int;
type FnAlignPairs = unsafe extern "C" fn(
    c_int, c_int, c_int, c_int, c_int,
    *const u8, *const i32, *const i32, c_int, *const i32,
    i32, i32, i32, c_int, *const i32, *const i32,
    *mut i32, *mut i32, *mut i32, *mut i32, *const i64, *mut u8,
) -> c_int;

struct CudaLib {
    path: String,
    available: FnAvailable,
    device_info: FnDeviceInfo,
    align_pairs: FnAlignPairs,
}

unsafe impl Send for CudaLib {}
unsafe impl Sync for CudaLib {}

const RTLD_LAZY: c_int = 1;
const RTLD_LOCAL: c_int = 0;

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

fn try_load_lib(path: &str) -> Option<CudaLib> {
    let cpath = CString::new(path).ok()?;
    // SAFETY: FFI/dynamic-symbol call with validated non-null pointers, bounds, and ABI contract.
    let handle = unsafe { dlopen(cpath.as_ptr(), RTLD_LAZY | RTLD_LOCAL) };
    if handle.is_null() {
        return None;
    }
    let sym = |name: &[u8]| -> *mut c_void {
        // SAFETY: FFI/dynamic-symbol call with validated non-null pointers, bounds, and ABI contract.
        unsafe { dlsym(handle, name.as_ptr() as *const c_char) }
    };
    let f_avail = sym(b"mafft_cuda_available\0");
    let f_info = sym(b"mafft_cuda_device_info\0");
    let f_align = sym(b"mafft_cuda_align_pairs\0");
    if f_avail.is_null() || f_info.is_null() || f_align.is_null() {
        // SAFETY: FFI/dynamic-symbol call with validated non-null pointers, bounds, and ABI contract.
        unsafe { dlclose(handle); }
        return None;
    }
    // SAFETY: FFI/dynamic-symbol call with validated non-null pointers, bounds, and ABI contract.
    let available: FnAvailable = unsafe { std::mem::transmute(f_avail) };
    // SAFETY: FFI/dynamic-symbol call with validated non-null pointers, bounds, and ABI contract.
    let device_info: FnDeviceInfo = unsafe { std::mem::transmute(f_info) };
    // SAFETY: FFI/dynamic-symbol call with validated non-null pointers, bounds, and ABI contract.
    let align_pairs: FnAlignPairs = unsafe { std::mem::transmute(f_align) };
    // SAFETY: FFI/dynamic-symbol call with validated non-null pointers, bounds, and ABI contract.
    if unsafe { available(gpu_id()) } == 0 {
        // Library loaded (e.g. CU13 on a CU12 driver) but driver/GPU rejected it; try next.
        // SAFETY: FFI/dynamic-symbol call with validated non-null pointers, bounds, and ABI contract.
        unsafe { dlclose(handle); }
        return None;
    }
    Some(CudaLib { path: path.to_string(), available, device_info, align_pairs })
}

fn candidate_paths() -> Vec<String> {
    let mut out = Vec::new();
    if let Ok(p) = std::env::var("MAFFT_FAST_CUDA_LIB") {
        if !p.is_empty() {
            out.push(p);
            return out;
        }
    }
    let names = ["libmafft_cuda.so", "libmafft_cuda_cu12.so"];
    if let Ok(exe) = std::env::current_exe() {
        let exe_real = std::fs::canonicalize(&exe).unwrap_or(exe);
        if let Some(dir) = exe_real.parent() {
            for name in names {
                out.push(dir.join(name).to_string_lossy().into_owned());
            }
            if let Some(parent) = dir.parent() {
                for name in names {
                    out.push(parent.join("lib").join(name).to_string_lossy().into_owned());
                }
            }
        }
    }
    for name in names {
        let p = PathBuf::from(name);
        out.push(p.to_string_lossy().into_owned());
    }
    out
}

fn load_cuda() -> Option<&'static CudaLib> {
    static LIB: OnceLock<Option<CudaLib>> = OnceLock::new();
    LIB.get_or_init(|| {
        if let Ok(vis) = std::env::var("CUDA_VISIBLE_DEVICES") {
            if vis.trim().is_empty() || vis.trim() == "-1" || vis.trim() == "NoDevFiles" {
                return None;
            }
        }
        for p in candidate_paths() {
            if let Some(lib) = try_load_lib(&p) {
                return Some(lib);
            }
        }
        None
    })
    .as_ref()
}

pub fn cuda_available() -> bool {
    if device_mode() == DeviceMode::Cpu {
        return false;
    }
    // SAFETY: FFI/dynamic-symbol call with validated non-null pointers, bounds, and ABI contract.
    load_cuda().is_some_and(|lib| unsafe { (lib.available)(gpu_id()) != 0 })
}

pub fn cuda_info() -> Option<String> {
    let lib = load_cuda()?;
    let mut buf = [0u8; 256];
    // SAFETY: FFI/dynamic-symbol call with validated non-null pointers, bounds, and ABI contract.
    let rc = unsafe { (lib.device_info)(gpu_id(), buf.as_mut_ptr() as *mut c_char, buf.len() as c_int) };
    if rc != 0 {
        return None;
    }
    // SAFETY: FFI/dynamic-symbol call with validated non-null pointers, bounds, and ABI contract.
    let s = unsafe { CStr::from_ptr(buf.as_ptr() as *const c_char) }.to_string_lossy();
    Some(format!("{s} [{}]", lib.path))
}

/// Align all `(i, j)` pairs on CUDA GPU if available and within GPU limits.
/// Returns `None` if GPU is unavailable or declined (caller falls back to CPU SIMD).
pub fn cuda_align_pairs(
    kind: BatchKind,
    p: &IntPairParams,
    seqs: &[&[u8]],
    pairs: &[(usize, usize)],
) -> Option<Vec<Option<(Alignment, usize, usize)>>> {
    if device_mode() == DeviceMode::Cpu || pairs.is_empty() {
        return None;
    }
    // Only dispatch to GPU when there are enough pairs to amortize launch/PCIe (~500+).
    if pairs.len() < 512 && device_mode() == DeviceMode::Auto {
        return None;
    }
    let lib = load_cuda()?;

    // Pre-encode all sequences into flat buffer + offsets/lengths.
    let n_seqs = seqs.len();
    let mut seq_offs = Vec::with_capacity(n_seqs);
    let mut seq_lens = Vec::with_capacity(n_seqs);
    let mut flat_seqs = Vec::new();
    let mut max_len = 0usize;
    for &s in seqs {
        if s.len() > max_len { max_len = s.len(); }
        seq_offs.push(flat_seqs.len() as i32);
        seq_lens.push(s.len() as i32);
        flat_seqs.extend(s.iter().map(|&c| p.code[c as usize]));
    }
    // Check i32 overflow safety (same guard as CPU batch).
    if max_len == 0 || max_len > 1024 || (2 * max_len as i64 + 2) * p.maxabs.max(1) >= (1i64 << 30) {
        return None;
    }

    let n_pairs = pairs.len();
    let mut pair_i = Vec::with_capacity(n_pairs);
    let mut pair_j = Vec::with_capacity(n_pairs);
    let mut op_offs = Vec::with_capacity(n_pairs + 1);
    let mut cur_op_off: i64 = 0;
    for &(i, j) in pairs {
        pair_i.push(i as i32);
        pair_j.push(j as i32);
        op_offs.push(cur_op_off);
        cur_op_off += (seqs[i].len() + seqs[j].len() + 2) as i64;
    }
    op_offs.push(cur_op_off);

    let mut out_score = vec![0i32; n_pairs];
    let mut out_off1 = vec![0i32; n_pairs];
    let mut out_off2 = vec![0i32; n_pairs];
    let mut out_nops = vec![-1i32; n_pairs];
    let mut out_ops = vec![0u8; cur_op_off as usize];

    let (is_global, head_gap, tail_gap) = match kind {
        BatchKind::Local => (0, 0, 0),
        BatchKind::Global { head_gap, tail_gap } => (1, head_gap as c_int, tail_gap as c_int),
    };

    // SAFETY: FFI/dynamic-symbol call with validated non-null pointers, bounds, and ABI contract.
    let rc = unsafe {
        (lib.align_pairs)(
            gpu_id(), is_global, head_gap, tail_gap,
            n_seqs as c_int, flat_seqs.as_ptr(), seq_offs.as_ptr(), seq_lens.as_ptr(),
            p.a as c_int, p.mtx.as_ptr(), p.open, p.ext, p.thr,
            n_pairs as c_int, pair_i.as_ptr(), pair_j.as_ptr(),
            out_score.as_mut_ptr(), out_off1.as_mut_ptr(), out_off2.as_mut_ptr(),
            out_nops.as_mut_ptr(), op_offs.as_ptr(), out_ops.as_mut_ptr(),
        )
    };
    if rc != 0 {
        return None;
    }

    // Reconstruct Alignment structs in parallel from compact GPU op streams.
    let results: Vec<Option<(Alignment, usize, usize)>> = (0..n_pairs)
        .into_par_iter()
        .map(|k| {
            let nops = out_nops[k];
            if nops < 0 {
                return None;
            }
            let (si, sj) = pairs[k];
            let s1 = seqs[si];
            let s2 = seqs[sj];
            let off1 = out_off1[k] as usize;
            let off2 = out_off2[k] as usize;
            let nops = nops as usize;
            let op_slice = &out_ops[op_offs[k] as usize..op_offs[k] as usize + nops];
            let mut a1 = Vec::with_capacity(nops);
            let mut a2 = Vec::with_capacity(nops);
            let mut ops = Vec::with_capacity(nops);
            let mut p1 = off1;
            let mut p2 = off2;
            for &code in op_slice {
                match code {
                    0 => { a1.push(s1[p1]); a2.push(s2[p2]); p1 += 1; p2 += 1; ops.push(AlignOp::Match); }
                    1 => { a1.push(s1[p1]); a2.push(b'-'); p1 += 1; ops.push(AlignOp::Delete); }
                    _ => { a1.push(b'-'); a2.push(s2[p2]); p2 += 1; ops.push(AlignOp::Insert); }
                }
            }
            Some((
                Alignment { seq1: a1, seq2: a2, score: out_score[k] as f64, operations: ops },
                off1,
                off2,
            ))
        })
        .collect();
    Some(results)
}
