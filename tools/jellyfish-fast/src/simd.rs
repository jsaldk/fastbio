use std::os::raw::c_int;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct JfKmerState {
    pub fwd: u64,
    pub rev: u64,
    pub run: u32,
    pub pad: u32,
}

impl JfKmerState {
    #[inline]
    pub fn reset(&mut self) {
        self.fwd = 0;
        self.rev = 0;
        self.run = 0;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimdMode {
    Auto,
    Scalar,
    Avx2,
    Avx512,
}

extern "C" {
    fn jf_simd_detect() -> c_int;
    fn jf_simd_set_mode(mode: c_int) -> c_int;
    fn jf_simd_active_mode() -> c_int;
    fn jf_extract_kmers(
        seq: *const u8,
        qual: *const u8,
        len: usize,
        min_qual: u8,
        k: c_int,
        canonical: c_int,
        state: *mut JfKmerState,
        out_kmers: *mut u64,
    ) -> usize;
}

pub fn detect_isa() -> &'static str {
    match unsafe { jf_simd_detect() } {
        2 => "avx512",
        1 => "avx2",
        _ => "scalar",
    }
}

pub fn active_isa() -> &'static str {
    match unsafe { jf_simd_active_mode() } {
        2 => "avx512",
        1 => "avx2",
        _ => "scalar",
    }
}

pub fn configure_simd(mode: SimdMode) -> Result<&'static str, String> {
    let code = match mode {
        SimdMode::Auto => -1,
        SimdMode::Scalar => 0,
        SimdMode::Avx2 => 1,
        SimdMode::Avx512 => 2,
    };
    let rc = unsafe { jf_simd_set_mode(code) };
    if rc < 0 {
        return Err(format!(
            "requested SIMD mode {:?} is not supported on this CPU (detected: {})",
            mode,
            detect_isa()
        ));
    }
    Ok(active_isa())
}

#[inline]
pub fn extract_kmers(
    seq: &[u8],
    qual: Option<&[u8]>,
    min_qual: u8,
    k: usize,
    canonical: bool,
    state: &mut JfKmerState,
    out: &mut Vec<u64>,
) -> usize {
    if seq.is_empty() {
        return 0;
    }
    let len = if let Some(q) = qual {
        seq.len().min(q.len())
    } else {
        seq.len()
    };
    if out.capacity() < len {
        out.reserve(len - out.len());
    }
    let q_ptr = match qual {
        Some(q) if min_qual > 0 => q.as_ptr(),
        _ => std::ptr::null(),
    };
    unsafe {
        let written = jf_extract_kmers(
            seq.as_ptr(),
            q_ptr,
            len,
            min_qual,
            k as c_int,
            if canonical { 1 } else { 0 },
            state as *mut JfKmerState,
            out.as_mut_ptr(),
        );
        out.set_len(written);
        written
    }
}
