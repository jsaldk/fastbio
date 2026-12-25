use std::ffi::CStr;
use std::os::raw::{c_char, c_int};

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct RawBedRec {
    pub start: u64,
    pub end: u64,
    pub line_off: u64,
    pub line_len: u32,
    pub chrom_off_rel: u32,
    pub chrom_len: u16,
    pub strand: u8,
    pub ncols: u8,
}

extern "C" {
    fn bed_simd_backend_id() -> c_int;
    fn bed_simd_backend_name() -> *const c_char;
    fn bed_simd_set_backend(id: c_int) -> c_int;
    fn bed_simd_find_byte(buf: *const u8, len: usize, target: u8) -> usize;
    fn bed_simd_parse_bed_chunk(
        buf: *const u8,
        len: usize,
        out: *mut RawBedRec,
        max_recs: usize,
        bytes_consumed: *mut usize,
        skip_headers: c_int,
    ) -> i64;
    fn bed_simd_count_gt_u64(ends: *const u64, n: usize, q_start: u64) -> u64;
    fn bed_simd_prefix_max_u64(inp: *const u64, out: *mut u64, n: usize);
    fn bed_simd_revcomp(src: *const u8, dst: *mut u8, len: usize, is_rna: c_int);
    fn snprintf(s: *mut c_char, n: usize, fmt: *const c_char, ...) -> c_int;
}

pub fn backend_id() -> i32 {
    unsafe { bed_simd_backend_id() }
}

pub fn set_backend_by_name(name: &str) -> Result<(), &'static str> {
    let id = match name {
        "auto" => -1,
        "scalar" => 0,
        "avx2" => 1,
        "avx512" => 2,
        _ => return Err("Invalid --simd value (expected auto, avx512, avx2, or scalar)"),
    };
    let rc = unsafe { bed_simd_set_backend(id) };
    if rc == 0 {
        Ok(())
    } else {
        Err("Requested --simd backend is not supported on this CPU")
    }
}

pub fn backend_name() -> &'static str {
    unsafe {
        let p = bed_simd_backend_name();
        CStr::from_ptr(p).to_str().unwrap_or("scalar")
    }
}

#[inline]
pub fn find_byte(buf: &[u8], target: u8) -> usize {
    unsafe { bed_simd_find_byte(buf.as_ptr(), buf.len(), target) }
}

#[inline]
pub fn parse_bed_chunk(
    buf: &[u8],
    out: &mut [RawBedRec],
    skip_headers: bool,
) -> (i64, usize) {
    let mut consumed: usize = 0;
    let n = unsafe {
        bed_simd_parse_bed_chunk(
            buf.as_ptr(),
            buf.len(),
            out.as_mut_ptr(),
            out.len(),
            &mut consumed,
            if skip_headers { 1 } else { 0 },
        )
    };
    (n, consumed)
}

#[inline]
pub fn count_gt_u64(ends: &[u64], q_start: u64) -> u64 {
    if ends.is_empty() {
        return 0;
    }
    unsafe { bed_simd_count_gt_u64(ends.as_ptr(), ends.len(), q_start) }
}

#[inline]
pub fn prefix_max_u64(inp: &[u64], out: &mut [u64]) {
    assert_eq!(inp.len(), out.len());
    if inp.is_empty() {
        return;
    }
    unsafe { bed_simd_prefix_max_u64(inp.as_ptr(), out.as_mut_ptr(), inp.len()) }
}

#[inline]
pub fn revcomp(src: &[u8], dst: &mut [u8], is_rna: bool) {
    assert_eq!(src.len(), dst.len());
    if src.is_empty() {
        return;
    }
    unsafe {
        bed_simd_revcomp(
            src.as_ptr(),
            dst.as_mut_ptr(),
            src.len(),
            if is_rna { 1 } else { 0 },
        )
    }
}

/// Format float using glibc `printf("%.*g", prec, val)` for exact BEDTools parity.
#[inline]
pub fn push_fmt_g(out: &mut Vec<u8>, val: f64, prec: i32) {
    let mut tmp = [0u8; 64];
    let n = unsafe {
        snprintf(
            tmp.as_mut_ptr() as *mut c_char,
            tmp.len(),
            c"%.*g".as_ptr() as *const c_char,
            prec as c_int,
            val,
        )
    };
    if n > 0 {
        let len = (n as usize).min(tmp.len() - 1);
        out.extend_from_slice(&tmp[..len]);
    }
}

/// Format float using glibc `printf("%.*f", prec, val)` for exact BEDTools parity.
#[inline]
pub fn push_fmt_f(out: &mut Vec<u8>, val: f64, prec: i32) {
    let mut tmp = [0u8; 64];
    let n = unsafe {
        snprintf(
            tmp.as_mut_ptr() as *mut c_char,
            tmp.len(),
            c"%.*f".as_ptr() as *const c_char,
            prec as c_int,
            val,
        )
    };
    if n > 0 {
        let len = (n as usize).min(tmp.len() - 1);
        out.extend_from_slice(&tmp[..len]);
    }
}

/// Fast exact `%.7f` formatter for `f32` fractions in `[0, 1]` and non-negative means.
/// Falls back to `snprintf` on values near a half-ULP decimal rounding boundary for 100% glibc parity.
#[inline]
pub fn push_fmt_f7_f32(out: &mut Vec<u8>, val_f32: f32) {
    if val_f32 == 0.0 {
        out.extend_from_slice(b"0.0000000");
        return;
    }
    if val_f32 == 1.0 {
        out.extend_from_slice(b"1.0000000");
        return;
    }
    let val = val_f32 as f64;
    if val > 0.0 && val < 100_000.0 {
        let scaled = val * 10_000_000.0;
        let frac = scaled - scaled.floor();
        if (frac - 0.5).abs() > 1e-4 {
            let rounded = scaled.round() as u64;
            let int_part = rounded / 10_000_000;
            let dec_part = (rounded % 10_000_000) as u32;
            crate::io::push_u64(out, int_part);
            out.push(b'.');
            let mut digs = [b'0'; 7];
            let mut d = dec_part;
            for i in (0..7).rev() {
                digs[i] = b'0' + (d % 10) as u8;
                d /= 10;
            }
            out.extend_from_slice(&digs);
            return;
        }
    }
    push_fmt_f(out, val, 7);
}
