//! Optional runtime-loaded (`dlopen`) dual CUDA 13 / CUDA 12 GPU backend.
//!
//! Default `--device cpu` never calls `dlopen`, guaranteeing 0 MiB VRAM and
//! zero CUDA/NVIDIA shared library loads (`LD_DEBUG=libs`).

use std::env;
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_void};
use std::path::PathBuf;

const RTLD_NOW: c_int = 2;
const RTLD_LOCAL: c_int = 0;

pub const CDBFASTA_CUDA_OK: c_int = 0;
pub const CDBFASTA_CUDA_ERR_RUNTIME: c_int = 1;
pub const CDBFASTA_CUDA_ERR_OVERFLOW: c_int = 2;
pub const CDBFASTA_CUDA_ERR_NON4LINE: c_int = 3;

extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

type ProbeFn = unsafe extern "C" fn(*mut c_int, *mut c_char, usize, *mut c_int, *mut c_int) -> c_int;
type FlavorFn = unsafe extern "C" fn() -> *const c_char;
type ScanFastaFn = unsafe extern "C" fn(
    *const u8,
    usize,
    u8,
    c_int,
    c_int,
    c_int,
    usize,
    *mut usize,
    *mut u64,
    *mut u32,
    *mut u32,
    *mut u32,
    *mut u8,
) -> c_int;
type ScanFastqFn = unsafe extern "C" fn(
    *const u8,
    usize,
    c_int,
    c_int,
    usize,
    *mut usize,
    *mut u64,
    *mut u32,
    *mut u32,
    *mut u32,
    *mut u32,
    *mut u8,
) -> c_int;
type YankProbeFn = unsafe extern "C" fn(
    *const u8,
    usize,
    u64,
    *const u8,
    usize,
    *const u64,
    *const u32,
    u32,
    c_int,
    c_int,
    usize,
    *mut usize,
    *mut u32,
    *mut u32,
    *mut u64,
    *mut u32,
) -> c_int;
type CleanupFn = unsafe extern "C" fn();

pub struct CudaBackend {
    handle: *mut c_void,
    scan_fasta: ScanFastaFn,
    scan_fastq: ScanFastqFn,
    yank_probe: YankProbeFn,
    cleanup: CleanupFn,
    pub flavor: String,
    pub device_name: String,
    pub cc_major: i32,
    pub cc_minor: i32,
    pub lib_path: String,
}

unsafe impl Send for CudaBackend {}
unsafe impl Sync for CudaBackend {}

impl Drop for CudaBackend {
    fn drop(&mut self) {
        unsafe {
            (self.cleanup)();
            if !self.handle.is_null() {
                dlclose(self.handle);
            }
        }
    }
}

fn cuda_disabled_by_env() -> bool {
    if let Ok(v) = env::var("CUDA_VISIBLE_DEVICES") {
        let t = v.trim();
        if t.is_empty()
            || t == "-1"
            || t.eq_ignore_ascii_case("none")
            || t.eq_ignore_ascii_case("novisibledevices")
        {
            return true;
        }
    }
    false
}

fn candidate_lib_paths() -> Vec<PathBuf> {
    let mut paths = Vec::new();
    if let Ok(p) = env::var("CDBFASTA_FAST_CUDA_LIB") {
        if !p.trim().is_empty() {
            paths.push(PathBuf::from(p));
            return paths;
        }
    }
    let names = ["libcdbfasta_fast_cuda.so", "libcdbfasta_fast_cuda_cu12.so"];
    if let Ok(exe) = env::current_exe() {
        let resolved = exe.canonicalize().unwrap_or(exe);
        if let Some(dir) = resolved.parent() {
            for n in &names {
                paths.push(dir.join("../lib").join(n));
                paths.push(dir.join("lib").join(n));
                paths.push(dir.join(n));
            }
        }
    }
    for n in &names {
        paths.push(PathBuf::from(n));
    }
    paths
}

unsafe fn load_sym<T>(handle: *mut c_void, name: &str) -> Option<T> {
    let cname = CString::new(name).ok()?;
    let sym = dlsym(handle, cname.as_ptr());
    if sym.is_null() {
        None
    } else {
        Some(std::mem::transmute_copy(&sym))
    }
}

pub struct GpuFastaScanResult {
    pub rec_offs: Vec<u64>,
    pub key_lens: Vec<u32>,
    pub hashes: Vec<u32>,
    pub lower_hashes: Vec<u32>,
    pub has_upper: Vec<u8>,
}

pub struct GpuFastqScanResult {
    pub rec_offs: Vec<u64>,
    pub rec_lens: Vec<u32>,
    pub key_lens: Vec<u32>,
    pub hashes: Vec<u32>,
    pub lower_hashes: Vec<u32>,
    pub has_upper: Vec<u8>,
}

pub struct GpuYankResult {
    pub counts: Vec<u32>,
    pub hit_offsets: Vec<u32>,
    pub db_offs: Vec<u64>,
    pub db_lens: Vec<u32>,
}

impl CudaBackend {
    pub fn try_load() -> Result<Self, String> {
        if cuda_disabled_by_env() {
            return Err("CUDA disabled by CUDA_VISIBLE_DEVICES".to_string());
        }
        let mut last_err = String::from("no CUDA shared library found");
        for path in candidate_lib_paths() {
            let pstr = path.to_string_lossy().to_string();
            let cpath = match CString::new(pstr.as_str()) {
                Ok(c) => c,
                Err(_) => continue,
            };
            let handle = unsafe { dlopen(cpath.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
            if handle.is_null() {
                last_err = format!("dlopen failed for {pstr}");
                continue;
            }
            let probe: Option<ProbeFn> = unsafe { load_sym(handle, "cdbfasta_cuda_probe") };
            let flavor_fn: Option<FlavorFn> = unsafe { load_sym(handle, "cdbfasta_cuda_flavor") };
            let scan_fasta: Option<ScanFastaFn> =
                unsafe { load_sym(handle, "cdbfasta_cuda_scan_fasta_chunk") };
            let scan_fastq: Option<ScanFastqFn> =
                unsafe { load_sym(handle, "cdbfasta_cuda_scan_fastq_chunk") };
            let yank_probe: Option<YankProbeFn> =
                unsafe { load_sym(handle, "cdbfasta_cuda_yank_probe") };
            let cleanup: Option<CleanupFn> = unsafe { load_sym(handle, "cdbfasta_cuda_cleanup") };

            let (probe, flavor_fn, scan_fasta, scan_fastq, yank_probe, cleanup) = match (
                probe, flavor_fn, scan_fasta, scan_fastq, yank_probe, cleanup,
            ) {
                (Some(a), Some(b), Some(c), Some(d), Some(e), Some(f)) => (a, b, c, d, e, f),
                _ => {
                    unsafe {
                        dlclose(handle);
                    }
                    last_err = format!("missing symbols in {pstr}");
                    continue;
                }
            };

            let mut count: c_int = 0;
            let mut name_buf = [0i8; 256];
            let mut cc_maj: c_int = 0;
            let mut cc_min: c_int = 0;
            let rc = unsafe {
                probe(
                    &mut count,
                    name_buf.as_mut_ptr(),
                    name_buf.len(),
                    &mut cc_maj,
                    &mut cc_min,
                )
            };
            if rc != CDBFASTA_CUDA_OK || count <= 0 {
                unsafe {
                    dlclose(handle);
                }
                last_err = format!("no usable CUDA GPU via {pstr}");
                continue;
            }
            let device_name = unsafe {
                CStr::from_ptr(name_buf.as_ptr())
                    .to_string_lossy()
                    .into_owned()
            };
            let flavor = unsafe {
                let fp = flavor_fn();
                if fp.is_null() {
                    "cuda".to_string()
                } else {
                    CStr::from_ptr(fp).to_string_lossy().into_owned()
                }
            };
            return Ok(Self {
                handle,
                scan_fasta,
                scan_fastq,
                yank_probe,
                cleanup,
                flavor,
                device_name,
                cc_major: cc_maj,
                cc_minor: cc_min,
                lib_path: pstr,
            });
        }
        Err(last_err)
    }

    pub fn scan_fasta_chunk(
        &self,
        buf: &[u8],
        delim: u8,
        check_zero: bool,
        extract_mode: i32,
        case_insensitive: bool,
    ) -> Result<GpuFastaScanResult, String> {
        let mut cap = (buf.len() / 128).max(4096);
        loop {
            let mut rec_offs = vec![0u64; cap];
            let mut key_lens = if extract_mode <= 1 {
                vec![0u32; cap]
            } else {
                Vec::new()
            };
            let mut hashes = if extract_mode <= 1 {
                vec![0u32; cap]
            } else {
                Vec::new()
            };
            let mut lower_hashes = if extract_mode <= 1 && case_insensitive {
                vec![0u32; cap]
            } else {
                Vec::new()
            };
            let mut has_upper = if extract_mode <= 1 && case_insensitive {
                vec![0u8; cap]
            } else {
                Vec::new()
            };
            let mut out_count: usize = 0;
            let rc = unsafe {
                (self.scan_fasta)(
                    buf.as_ptr(),
                    buf.len(),
                    delim,
                    if check_zero { 1 } else { 0 },
                    extract_mode as c_int,
                    if case_insensitive { 1 } else { 0 },
                    cap,
                    &mut out_count,
                    rec_offs.as_mut_ptr(),
                    if key_lens.is_empty() {
                        std::ptr::null_mut()
                    } else {
                        key_lens.as_mut_ptr()
                    },
                    if hashes.is_empty() {
                        std::ptr::null_mut()
                    } else {
                        hashes.as_mut_ptr()
                    },
                    if lower_hashes.is_empty() {
                        std::ptr::null_mut()
                    } else {
                        lower_hashes.as_mut_ptr()
                    },
                    if has_upper.is_empty() {
                        std::ptr::null_mut()
                    } else {
                        has_upper.as_mut_ptr()
                    },
                )
            };
            if rc == CDBFASTA_CUDA_ERR_OVERFLOW {
                cap = out_count.max(cap * 2);
                continue;
            }
            if rc != CDBFASTA_CUDA_OK {
                return Err(format!("CUDA scan_fasta_chunk failed (rc={rc})"));
            }
            rec_offs.truncate(out_count);
            if !key_lens.is_empty() {
                key_lens.truncate(out_count);
                hashes.truncate(out_count);
            }
            if !lower_hashes.is_empty() {
                lower_hashes.truncate(out_count);
                has_upper.truncate(out_count);
            }
            return Ok(GpuFastaScanResult {
                rec_offs,
                key_lens,
                hashes,
                lower_hashes,
                has_upper,
            });
        }
    }

    pub fn scan_fastq_chunk(
        &self,
        buf: &[u8],
        extract_mode: i32,
        case_insensitive: bool,
    ) -> Result<Option<GpuFastqScanResult>, String> {
        let mut cap = (buf.len() / 128).max(4096);
        loop {
            let mut rec_offs = vec![0u64; cap];
            let mut rec_lens = vec![0u32; cap];
            let mut key_lens = if extract_mode <= 1 {
                vec![0u32; cap]
            } else {
                Vec::new()
            };
            let mut hashes = if extract_mode <= 1 {
                vec![0u32; cap]
            } else {
                Vec::new()
            };
            let mut lower_hashes = if extract_mode <= 1 && case_insensitive {
                vec![0u32; cap]
            } else {
                Vec::new()
            };
            let mut has_upper = if extract_mode <= 1 && case_insensitive {
                vec![0u8; cap]
            } else {
                Vec::new()
            };
            let mut out_count: usize = 0;
            let rc = unsafe {
                (self.scan_fastq)(
                    buf.as_ptr(),
                    buf.len(),
                    extract_mode as c_int,
                    if case_insensitive { 1 } else { 0 },
                    cap,
                    &mut out_count,
                    rec_offs.as_mut_ptr(),
                    rec_lens.as_mut_ptr(),
                    if key_lens.is_empty() {
                        std::ptr::null_mut()
                    } else {
                        key_lens.as_mut_ptr()
                    },
                    if hashes.is_empty() {
                        std::ptr::null_mut()
                    } else {
                        hashes.as_mut_ptr()
                    },
                    if lower_hashes.is_empty() {
                        std::ptr::null_mut()
                    } else {
                        lower_hashes.as_mut_ptr()
                    },
                    if has_upper.is_empty() {
                        std::ptr::null_mut()
                    } else {
                        has_upper.as_mut_ptr()
                    },
                )
            };
            if rc == CDBFASTA_CUDA_ERR_NON4LINE {
                return Ok(None);
            }
            if rc == CDBFASTA_CUDA_ERR_OVERFLOW {
                cap = out_count.max(cap * 2);
                continue;
            }
            if rc != CDBFASTA_CUDA_OK {
                return Err(format!("CUDA scan_fastq_chunk failed (rc={rc})"));
            }
            rec_offs.truncate(out_count);
            rec_lens.truncate(out_count);
            if !key_lens.is_empty() {
                key_lens.truncate(out_count);
                hashes.truncate(out_count);
            }
            if !lower_hashes.is_empty() {
                lower_hashes.truncate(out_count);
                has_upper.truncate(out_count);
            }
            return Ok(Some(GpuFastqScanResult {
                rec_offs,
                rec_lens,
                key_lens,
                hashes,
                lower_hashes,
                has_upper,
            }));
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn yank_probe(
        &self,
        cidx: &[u8],
        cidx_sig: u64,
        q_bytes: &[u8],
        q_offs: &[u64],
        q_lens: &[u32],
        case_insensitive: bool,
        allow_multi: bool,
    ) -> Result<GpuYankResult, String> {
        let nq = q_offs.len();
        if nq == 0 {
            return Ok(GpuYankResult {
                counts: Vec::new(),
                hit_offsets: Vec::new(),
                db_offs: Vec::new(),
                db_lens: Vec::new(),
            });
        }
        let mut counts = vec![0u32; nq];
        let mut hit_offsets = vec![0u32; nq];
        let mut max_hits = if allow_multi { nq.saturating_mul(2).max(16) } else { nq };
        loop {
            let mut db_offs = vec![0u64; max_hits];
            let mut db_lens = vec![0u32; max_hits];
            let mut total_hits: usize = 0;
            let rc = unsafe {
                (self.yank_probe)(
                    cidx.as_ptr(),
                    cidx.len(),
                    cidx_sig,
                    q_bytes.as_ptr(),
                    q_bytes.len(),
                    q_offs.as_ptr(),
                    q_lens.as_ptr(),
                    nq as u32,
                    if case_insensitive { 1 } else { 0 },
                    if allow_multi { 1 } else { 0 },
                    max_hits,
                    &mut total_hits,
                    counts.as_mut_ptr(),
                    hit_offsets.as_mut_ptr(),
                    db_offs.as_mut_ptr(),
                    db_lens.as_mut_ptr(),
                )
            };
            if rc == CDBFASTA_CUDA_ERR_OVERFLOW {
                max_hits = total_hits.max(max_hits * 2);
                continue;
            }
            if rc != CDBFASTA_CUDA_OK {
                return Err(format!("CUDA yank_probe failed (rc={rc})"));
            }
            db_offs.truncate(total_hits);
            db_lens.truncate(total_hits);
            return Ok(GpuYankResult {
                counts,
                hit_offsets,
                db_offs,
                db_lens,
            });
        }
    }
}
