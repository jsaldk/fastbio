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

pub const MBDB_CUDA_OK: c_int = 0;
pub const MBDB_CUDA_ERR_INVALID: c_int = 2;

extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

type ProbeFn = unsafe extern "C" fn(*mut c_int, *mut c_char, usize, *mut c_int, *mut c_int) -> c_int;
type FlavorFn = unsafe extern "C" fn() -> *const c_char;
type EncodeProtBatchFn = unsafe extern "C" fn(
    *const u8,
    usize,
    *const u64,
    *const u32,
    u32,
    *mut u8,
    usize,
    *mut usize,
    *mut u32,
    *mut u32,
    c_int,
    *mut u32,
    *mut u8,
) -> c_int;
type EncodeNucl4naBatchFn = unsafe extern "C" fn(
    *const u8,
    usize,
    *const u64,
    *const u32,
    u32,
    *mut u8,
    usize,
    *mut u64,
    *mut u8,
    c_int,
    *mut u32,
    *mut u8,
) -> c_int;
type PackNucl2naBatchFn = unsafe extern "C" fn(
    *const u8,
    usize,
    *const u64,
    *const u64,
    u32,
    *mut u8,
    usize,
) -> c_int;
type DecodeProtBatchFn = unsafe extern "C" fn(
    *const u8,
    usize,
    *const u64,
    *const u64,
    *const u32,
    u32,
    *mut u8,
    usize,
) -> c_int;
type DecodeNucl2naBatchFn = unsafe extern "C" fn(
    *const u8,
    usize,
    *const u64,
    *const u64,
    *const u32,
    u32,
    *mut u8,
    usize,
) -> c_int;
type CleanupFn = unsafe extern "C" fn();

#[allow(dead_code)]
pub struct CudaBackend {
    handle: *mut c_void,
    encode_prot_batch: EncodeProtBatchFn,
    encode_nucl_4na_batch: EncodeNucl4naBatchFn,
    pack_nucl_2na_batch: PackNucl2naBatchFn,
    decode_prot_batch: DecodeProtBatchFn,
    decode_nucl_2na_batch: DecodeNucl2naBatchFn,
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
    if let Ok(p) = env::var("MAKEBLASTDB_FAST_CUDA_LIB") {
        if !p.trim().is_empty() {
            paths.push(PathBuf::from(p));
            return paths;
        }
    }
    let names = [
        "libmakeblastdb_fast_cuda.so",
        "libmakeblastdb_fast_cuda_cu12.so",
    ];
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

impl CudaBackend {
    pub fn try_load() -> Result<Self, String> {
        if cuda_disabled_by_env() {
            return Err("CUDA disabled via CUDA_VISIBLE_DEVICES".into());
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
            unsafe {
                let probe: Option<ProbeFn> = load_sym(handle, "mbdb_cuda_probe");
                let flavor_fn: Option<FlavorFn> = load_sym(handle, "mbdb_cuda_flavor");
                let encode_prot_batch: Option<EncodeProtBatchFn> =
                    load_sym(handle, "mbdb_cuda_encode_prot_batch");
                let encode_nucl_4na_batch: Option<EncodeNucl4naBatchFn> =
                    load_sym(handle, "mbdb_cuda_encode_nucl_4na_batch");
                let pack_nucl_2na_batch: Option<PackNucl2naBatchFn> =
                    load_sym(handle, "mbdb_cuda_pack_nucl_2na_batch");
                let decode_prot_batch: Option<DecodeProtBatchFn> =
                    load_sym(handle, "mbdb_cuda_decode_prot_batch");
                let decode_nucl_2na_batch: Option<DecodeNucl2naBatchFn> =
                    load_sym(handle, "mbdb_cuda_decode_nucl_2na_batch");
                let cleanup: Option<CleanupFn> = load_sym(handle, "mbdb_cuda_cleanup");

                let (
                    Some(probe),
                    Some(flavor_fn),
                    Some(encode_prot_batch),
                    Some(encode_nucl_4na_batch),
                    Some(pack_nucl_2na_batch),
                    Some(decode_prot_batch),
                    Some(decode_nucl_2na_batch),
                    Some(cleanup),
                ) = (
                    probe,
                    flavor_fn,
                    encode_prot_batch,
                    encode_nucl_4na_batch,
                    pack_nucl_2na_batch,
                    decode_prot_batch,
                    decode_nucl_2na_batch,
                    cleanup,
                )
                else {
                    dlclose(handle);
                    last_err = format!("missing required symbols in {pstr}");
                    continue;
                };

                let mut dev_count: c_int = 0;
                let mut name_buf = [0u8; 128];
                let mut cc_maj: c_int = 0;
                let mut cc_min: c_int = 0;
                let rc = probe(
                    &mut dev_count,
                    name_buf.as_mut_ptr() as *mut c_char,
                    name_buf.len(),
                    &mut cc_maj,
                    &mut cc_min,
                );
                if rc != MBDB_CUDA_OK || dev_count <= 0 {
                    dlclose(handle);
                    last_err = format!("CUDA runtime probe failed in {pstr} (rc={rc})");
                    continue;
                }
                let device_name = CStr::from_ptr(name_buf.as_ptr() as *const c_char)
                    .to_string_lossy()
                    .into_owned();
                let flavor = CStr::from_ptr(flavor_fn())
                    .to_string_lossy()
                    .into_owned();
                return Ok(Self {
                    handle,
                    encode_prot_batch,
                    encode_nucl_4na_batch,
                    pack_nucl_2na_batch,
                    decode_prot_batch,
                    decode_nucl_2na_batch,
                    cleanup,
                    flavor,
                    device_name,
                    cc_major: cc_maj,
                    cc_minor: cc_min,
                    lib_path: pstr,
                });
            }
        }
        Err(last_err)
    }

    #[allow(clippy::type_complexity)]
    pub fn encode_prot(
        &self,
        raw: &[u8],
        seq_starts: &[u64],
        seq_raw_lens: &[u32],
        compute_hash: bool,
    ) -> Result<(Vec<u8>, Vec<u32>, Vec<u32>, Vec<u32>), String> {
        let nseq = seq_starts.len();
        let max_psq = raw.len() + nseq + 16;
        let mut psq = vec![0u8; max_psq];
        let mut out_psq_len: usize = 0;
        let mut seq_offs = vec![0u32; nseq + 1];
        let mut res_lens = vec![0u32; nseq];
        let mut hashes = if compute_hash { vec![0u32; nseq] } else { Vec::new() };
        let mut bad: u8 = 0;
        let rc = unsafe {
            (self.encode_prot_batch)(
                raw.as_ptr(),
                raw.len(),
                seq_starts.as_ptr(),
                seq_raw_lens.as_ptr(),
                nseq as u32,
                psq.as_mut_ptr(),
                psq.len(),
                &mut out_psq_len,
                seq_offs.as_mut_ptr(),
                res_lens.as_mut_ptr(),
                if compute_hash { 1 } else { 0 },
                if compute_hash { hashes.as_mut_ptr() } else { std::ptr::null_mut() },
                &mut bad,
            )
        };
        if rc == MBDB_CUDA_ERR_INVALID {
            return Err(format!("invalid protein character '{}' (0x{:02x})", bad as char, bad));
        }
        if rc != MBDB_CUDA_OK {
            return Err(format!("CUDA protein encoding failed (rc={rc})"));
        }
        psq.truncate(out_psq_len);
        Ok((psq, seq_offs, res_lens, hashes))
    }

    #[allow(clippy::type_complexity)]
    pub fn encode_nucl_4na(
        &self,
        raw: &[u8],
        seq_starts: &[u64],
        seq_raw_lens: &[u32],
        compute_hash: bool,
    ) -> Result<(Vec<u8>, Vec<u64>, Vec<u8>, Vec<u32>), String> {
        let nseq = seq_starts.len();
        let mut out_4na = vec![0u8; raw.len().max(1)];
        let mut seq_base_offs = vec![0u64; nseq + 1];
        let mut has_amb = vec![0u8; nseq];
        let mut hashes = if compute_hash { vec![0u32; nseq] } else { Vec::new() };
        let mut bad: u8 = 0;
        let rc = unsafe {
            (self.encode_nucl_4na_batch)(
                raw.as_ptr(),
                raw.len(),
                seq_starts.as_ptr(),
                seq_raw_lens.as_ptr(),
                nseq as u32,
                out_4na.as_mut_ptr(),
                out_4na.len(),
                seq_base_offs.as_mut_ptr(),
                has_amb.as_mut_ptr(),
                if compute_hash { 1 } else { 0 },
                if compute_hash { hashes.as_mut_ptr() } else { std::ptr::null_mut() },
                &mut bad,
            )
        };
        if rc == MBDB_CUDA_ERR_INVALID {
            return Err(format!("invalid nucleotide character '{}' (0x{:02x})", bad as char, bad));
        }
        if rc != MBDB_CUDA_OK {
            return Err(format!("CUDA nucleotide 4NA encoding failed (rc={rc})"));
        }
        let total = seq_base_offs[nseq] as usize;
        out_4na.truncate(total);
        Ok((out_4na, seq_base_offs, has_amb, hashes))
    }

    pub fn pack_nucl_2na(
        &self,
        in_4na: &[u8],
        seq_base_offs: &[u64],
        packed_byte_offs: &[u64],
    ) -> Result<Vec<u8>, String> {
        let nseq = seq_base_offs.len().saturating_sub(1);
        let total_packed = packed_byte_offs[nseq] as usize;
        let mut out_2na = vec![0u8; total_packed.max(1)];
        let rc = unsafe {
            (self.pack_nucl_2na_batch)(
                in_4na.as_ptr(),
                in_4na.len(),
                seq_base_offs.as_ptr(),
                packed_byte_offs.as_ptr(),
                nseq as u32,
                out_2na.as_mut_ptr(),
                out_2na.len(),
            )
        };
        if rc != MBDB_CUDA_OK {
            return Err(format!("CUDA nucleotide 2NA packing failed (rc={rc})"));
        }
        out_2na.truncate(total_packed);
        Ok(out_2na)
    }

    pub fn decode_prot(
        &self,
        psq: &[u8],
        src_offs: &[u64],
        dst_offs: &[u64],
        lens: &[u32],
        total_out: usize,
    ) -> Result<Vec<u8>, String> {
        let mut out = vec![0u8; total_out];
        let rc = unsafe {
            (self.decode_prot_batch)(
                psq.as_ptr(),
                psq.len(),
                src_offs.as_ptr(),
                dst_offs.as_ptr(),
                lens.as_ptr(),
                src_offs.len() as u32,
                out.as_mut_ptr(),
                out.len(),
            )
        };
        if rc != MBDB_CUDA_OK {
            return Err(format!("CUDA protein decode failed (rc={rc})"));
        }
        Ok(out)
    }

    pub fn decode_nucl_2na(
        &self,
        nsq: &[u8],
        src_offs: &[u64],
        dst_offs: &[u64],
        nbases: &[u32],
        total_out: usize,
    ) -> Result<Vec<u8>, String> {
        let mut out = vec![0u8; total_out];
        let rc = unsafe {
            (self.decode_nucl_2na_batch)(
                nsq.as_ptr(),
                nsq.len(),
                src_offs.as_ptr(),
                dst_offs.as_ptr(),
                nbases.as_ptr(),
                src_offs.len() as u32,
                out.as_mut_ptr(),
                out.len(),
            )
        };
        if rc != MBDB_CUDA_OK {
            return Err(format!("CUDA nucleotide 2NA decode failed (rc={rc})"));
        }
        Ok(out)
    }
}
