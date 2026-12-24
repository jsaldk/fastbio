use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int};

#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimdMode {
    Auto = 0,
    Scalar = 1,
    Avx2 = 2,
    Avx512 = 3,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceMode {
    Cpu,
    Gpu,
}

extern "C" {
    fn snap_simd_init(requested_mode: c_int) -> c_int;
    fn snap_simd_active_mode() -> c_int;
    fn snap_simd_mode_name(mode: c_int) -> *const c_char;
    fn snap_hamming_dist_capped(
        ref_ptr: *const u8,
        read_ptr: *const u8,
        len: usize,
        limit: u32,
    ) -> u32;
    fn snap_banded_edit_dist(
        ref_ptr: *const u8,
        ref_len: usize,
        read_ptr: *const u8,
        read_len: usize,
        max_dist: u32,
        out_end_pos: *mut u32,
    ) -> u32;
    fn snap_cuda_load(so_dir: *const c_char) -> c_int;
    fn snap_cuda_is_loaded() -> c_int;
    fn snap_cuda_info() -> *const c_char;
    fn snap_cuda_upload_index(
        genome: *const u8,
        genome_len: u64,
        slot_keys: *const u64,
        slot_vals: *const u64,
        table_mask: u64,
        overflow: *const u64,
        overflow_len: u64,
        seed_size: u32,
    ) -> c_int;
    fn snap_cuda_eval_batch(
        reads_fwd: *const u8,
        reads_rc: *const u8,
        read_lens: *const u32,
        read_offs: *const u32,
        n_reads: u32,
        cand_pos: *const u64,
        cand_rc: *const u8,
        cand_offs: *const u32,
        cand_counts: *const u32,
        total_cands: u32,
        max_dist: u32,
        out_dists: *mut u32,
        out_ends: *mut u32,
    ) -> c_int;
    fn snap_cuda_free();
    fn snap_mmap_ro(path: *const c_char, out_len: *mut usize) -> *const u8;
    fn snap_munmap(ptr: *const u8, len: usize);
    fn snap_find_byte(ptr: *const u8, len: usize, needle: u8) -> usize;
}

#[inline(always)]
pub fn find_byte(haystack: &[u8], needle: u8) -> Option<usize> {
    let idx = unsafe { snap_find_byte(haystack.as_ptr(), haystack.len(), needle) };
    if idx < haystack.len() { Some(idx) } else { None }
}

pub struct MmapFile {
    ptr: *const u8,
    len: usize,
}

unsafe impl Send for MmapFile {}
unsafe impl Sync for MmapFile {}

impl MmapFile {
    pub fn open(path: &std::path::Path) -> std::io::Result<Self> {
        let p_str = path.to_str().ok_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::InvalidInput, "non-UTF8 path")
        })?;
        let cpath = CString::new(p_str).map_err(|_| {
            std::io::Error::new(std::io::ErrorKind::InvalidInput, "interior NUL in path")
        })?;
        let mut len: usize = 0;
        let ptr = unsafe { snap_mmap_ro(cpath.as_ptr(), &mut len) };
        if ptr.is_null() {
            return Err(std::io::Error::last_os_error());
        }
        Ok(Self { ptr, len })
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl Drop for MmapFile {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.len > 0 {
            unsafe { snap_munmap(self.ptr, self.len) };
            self.ptr = std::ptr::null();
            self.len = 0;
        }
    }
}

pub fn init(mode: SimdMode) -> &'static str {
    let eff = unsafe { snap_simd_init(mode as c_int) };
    unsafe {
        let p = snap_simd_mode_name(eff);
        if p.is_null() { "unknown" } else { CStr::from_ptr(p).to_str().unwrap_or("unknown") }
    }
}

pub fn active_mode_name() -> &'static str {
    unsafe {
        let p = snap_simd_mode_name(snap_simd_active_mode());
        if p.is_null() { "unknown" } else { CStr::from_ptr(p).to_str().unwrap_or("unknown") }
    }
}

#[inline]
pub fn hamming_capped(reference: &[u8], read: &[u8], limit: u32) -> u32 {
    debug_assert_eq!(reference.len(), read.len());
    unsafe { snap_hamming_dist_capped(reference.as_ptr(), read.as_ptr(), read.len(), limit) }
}

#[inline]
pub fn banded_edit_dist(reference: &[u8], read: &[u8], max_dist: u32) -> (u32, u32) {
    let mut end_pos: u32 = 0;
    let d = unsafe {
        snap_banded_edit_dist(
            reference.as_ptr(),
            reference.len(),
            read.as_ptr(),
            read.len(),
            max_dist,
            &mut end_pos,
        )
    };
    (d, end_pos)
}

pub fn cuda_load_near_exe() -> bool {
    let mut dir_str = String::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            let lib_sibling = parent.join("../lib");
            if lib_sibling.is_dir() {
                dir_str = lib_sibling.to_string_lossy().to_string();
            } else {
                dir_str = parent.to_string_lossy().to_string();
            }
        }
    }
    let cdir = CString::new(dir_str).unwrap_or_else(|_| CString::new("").unwrap());
    unsafe { snap_cuda_load(cdir.as_ptr()) != 0 }
}

pub fn cuda_is_loaded() -> bool {
    unsafe { snap_cuda_is_loaded() != 0 }
}

pub fn cuda_info() -> String {
    unsafe {
        let p = snap_cuda_info();
        if p.is_null() {
            "none".to_string()
        } else {
            CStr::from_ptr(p).to_string_lossy().to_string()
        }
    }
}

pub fn cuda_upload_index(
    genome: &[u8],
    slot_keys: &[u64],
    slot_vals: &[u64],
    table_mask: u64,
    overflow: &[u64],
    seed_size: u32,
) -> bool {
    unsafe {
        snap_cuda_upload_index(
            genome.as_ptr(),
            genome.len() as u64,
            slot_keys.as_ptr(),
            slot_vals.as_ptr(),
            table_mask,
            if overflow.is_empty() { std::ptr::null() } else { overflow.as_ptr() },
            overflow.len() as u64,
            seed_size,
        ) == 0
    }
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_eval_batch(
    reads_fwd: &[u8],
    reads_rc: &[u8],
    read_lens: &[u32],
    read_offs: &[u32],
    cand_pos: &[u64],
    cand_rc: &[u8],
    cand_offs: &[u32],
    cand_counts: &[u32],
    max_dist: u32,
    out_dists: &mut [u32],
    out_ends: &mut [u32],
) -> bool {
    if read_lens.is_empty() || cand_pos.is_empty() {
        return true;
    }
    unsafe {
        snap_cuda_eval_batch(
            reads_fwd.as_ptr(),
            reads_rc.as_ptr(),
            read_lens.as_ptr(),
            read_offs.as_ptr(),
            read_lens.len() as u32,
            cand_pos.as_ptr(),
            cand_rc.as_ptr(),
            cand_offs.as_ptr(),
            cand_counts.as_ptr(),
            cand_pos.len() as u32,
            max_dist,
            out_dists.as_mut_ptr(),
            out_ends.as_mut_ptr(),
        ) == 0
    }
}

pub fn cuda_free() {
    unsafe { snap_cuda_free(); }
}
