use std::ffi::CStr;
use std::os::raw::c_char;

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct BfInterval {
    pub from: u32,
    pub to: u32,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SimdMode {
    Auto = 0,
    Scalar = 1,
    Avx2 = 2,
    Avx512 = 3,
}

impl SimdMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "auto" => Ok(SimdMode::Auto),
            "scalar" => Ok(SimdMode::Scalar),
            "avx2" => Ok(SimdMode::Avx2),
            "avx512" | "avx-512" => Ok(SimdMode::Avx512),
            other => Err(format!("invalid --simd value '{other}' (expected auto|avx512|avx2|scalar)")),
        }
    }

    pub fn resolved_name(self) -> &'static str {
        let code = match self {
            SimdMode::Auto => unsafe { bf_simd_detect() },
            m => m as i32,
        };
        unsafe {
            let p = bf_simd_name(code);
            if p.is_null() {
                "unknown"
            } else {
                CStr::from_ptr(p).to_str().unwrap_or("unknown")
            }
        }
    }
}

extern "C" {
    fn bf_simd_detect() -> i32;
    fn bf_simd_name(mode: i32) -> *const c_char;
    fn bf_scan_lower_dispatch(
        mode: i32,
        data: *const u8,
        len: usize,
        pos: *mut u32,
        in_run: *mut u8,
        run_start: *mut u32,
        out: *mut BfInterval,
        cap: usize,
        out_len: *mut usize,
    ) -> i32;
    fn bf_find_byte_dispatch(mode: i32, data: *const u8, len: usize, needle: u8) -> usize;
}

/// Scans a raw FASTA sequence body slice (skipping ASCII whitespace) and returns
/// all inclusive 0-based `[from, to]` intervals of ASCII lowercase (`a..=z`) runs.
pub fn scan_lower_runs(mode: SimdMode, data: &[u8], out: &mut Vec<BfInterval>) -> u32 {
    if data.is_empty() {
        return 0;
    }
    let mut pos: u32 = 0;
    let mut in_run: u8 = 0;
    let mut run_start: u32 = 0;
    let mut cur_len: usize = out.len();
    let mut cap: usize = out.capacity();
    if cap == 0 {
        cap = 64.min((data.len() / 8).max(8));
        out.reserve(cap);
        cap = out.capacity();
    }

    // Single-pass optimistic scan; only grow & rescan if capacity is exceeded.
    let overflow = unsafe {
        bf_scan_lower_dispatch(
            mode as i32,
            data.as_ptr(),
            data.len(),
            &mut pos,
            &mut in_run,
            &mut run_start,
            out.as_mut_ptr(),
            cap,
            &mut cur_len,
        )
    };
    if overflow == 0 {
        unsafe { out.set_len(cur_len) };
        if in_run != 0 {
            out.push(BfInterval {
                from: run_start,
                to: pos - 1,
            });
        }
        return pos;
    }

    // Overflowed initial buffer: reserve exact required count and rescan once.
    out.clear();
    out.reserve(cur_len + 1);
    let cap2 = out.capacity();
    pos = 0;
    in_run = 0;
    run_start = 0;
    let mut cur_len2: usize = 0;
    let overflow2 = unsafe {
        bf_scan_lower_dispatch(
            mode as i32,
            data.as_ptr(),
            data.len(),
            &mut pos,
            &mut in_run,
            &mut run_start,
            out.as_mut_ptr(),
            cap2,
            &mut cur_len2,
        )
    };
    debug_assert_eq!(overflow2, 0);
    unsafe { out.set_len(cur_len2) };
    if in_run != 0 {
        out.push(BfInterval {
            from: run_start,
            to: pos - 1,
        });
    }
    pos
}

#[inline]
pub fn find_byte(mode: SimdMode, data: &[u8], needle: u8) -> Option<usize> {
    if data.is_empty() {
        return None;
    }
    let idx = unsafe { bf_find_byte_dispatch(mode as i32, data.as_ptr(), data.len(), needle) };
    if idx < data.len() {
        Some(idx)
    } else {
        None
    }
}
