use std::ffi::CStr;
use std::os::raw::c_char;

extern "C" {
    fn fastqc_simd_isa_name() -> *const c_char;
    fn fastqc_accum_seq_u8(
        seq: *const u8,
        len: usize,
        gc_trunc_len: usize,
        acc_a: *mut u8,
        acc_c: *mut u8,
        acc_g: *mut u8,
        acc_t: *mut u8,
        acc_n: *mut u8,
    ) -> u32;
    fn fastqc_flush_u8_to_u64(src: *mut u8, dst: *mut u64, len: usize);
    fn fastqc_scan_qual(
        qual: *const u8,
        len: usize,
        qual_hist_qpos: *mut u16,
        stride: usize,
        out_min: *mut u8,
        out_max: *mut u8,
        out_sum: *mut u64,
    );
    fn fastqc_scan_default_adapters(seq: *const u8, len: usize, out_pos: *mut i32);
    fn fastqc_find_adapter(
        seq: *const u8,
        len: usize,
        adapter: *const u8,
        adapter_len: usize,
    ) -> i32;
}

pub fn isa_name() -> &'static str {
    unsafe {
        let ptr = fastqc_simd_isa_name();
        CStr::from_ptr(ptr).to_str().unwrap_or("scalar")
    }
}

#[inline(always)]
pub fn accum_seq_u8(
    seq: &[u8],
    gc_trunc_len: usize,
    acc_a: &mut [u8],
    acc_c: &mut [u8],
    acc_g: &mut [u8],
    acc_t: &mut [u8],
    acc_n: &mut [u8],
) -> u32 {
    let len = seq.len();
    debug_assert!(acc_a.len() >= len);
    debug_assert!(acc_c.len() >= len);
    debug_assert!(acc_g.len() >= len);
    debug_assert!(acc_t.len() >= len);
    debug_assert!(acc_n.len() >= len);
    unsafe {
        fastqc_accum_seq_u8(
            seq.as_ptr(),
            len,
            gc_trunc_len,
            acc_a.as_mut_ptr(),
            acc_c.as_mut_ptr(),
            acc_g.as_mut_ptr(),
            acc_t.as_mut_ptr(),
            acc_n.as_mut_ptr(),
        )
    }
}

#[inline(always)]
pub fn flush_u8_to_u64(src: &mut [u8], dst: &mut [u64]) {
    let len = src.len().min(dst.len());
    unsafe {
        fastqc_flush_u8_to_u64(src.as_mut_ptr(), dst.as_mut_ptr(), len);
    }
}

#[inline(always)]
pub fn scan_qual(qual: &[u8], qual_hist_qpos: &mut [u16], stride: usize) -> (u8, u8, u64) {
    let len = qual.len();
    debug_assert!(stride >= len && qual_hist_qpos.len() >= stride * 128);
    let mut mn = 255u8;
    let mut mx = 0u8;
    let mut sum = 0u64;
    unsafe {
        fastqc_scan_qual(
            qual.as_ptr(),
            len,
            qual_hist_qpos.as_mut_ptr(),
            stride,
            &mut mn,
            &mut mx,
            &mut sum,
        );
    }
    (mn, mx, sum)
}

#[inline(always)]
pub fn scan_default_adapters(seq: &[u8]) -> [i32; 3] {
    let mut out = [-1i32; 3];
    unsafe {
        fastqc_scan_default_adapters(seq.as_ptr(), seq.len(), out.as_mut_ptr());
    }
    out
}

#[inline(always)]
pub fn find_adapter(seq: &[u8], adapter: &[u8]) -> i32 {
    unsafe {
        fastqc_find_adapter(seq.as_ptr(), seq.len(), adapter.as_ptr(), adapter.len())
    }
}
