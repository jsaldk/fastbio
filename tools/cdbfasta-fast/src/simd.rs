use std::os::raw::c_int;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimdMode {
    Auto = 0,
    Scalar = 1,
    Avx2 = 2,
    Avx512 = 3,
}

impl SimdMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "scalar" => Ok(Self::Scalar),
            "avx2" => Ok(Self::Avx2),
            "avx512" | "avx-512" => Ok(Self::Avx512),
            _ => Err(format!(
                "invalid --simd value '{s}' (expected auto|avx512|avx2|scalar)"
            )),
        }
    }

    pub fn as_c_int(self) -> c_int {
        self as c_int
    }
}

extern "C" {
    fn cdbfasta_simd_caps() -> u32;
    fn cdbfasta_scan_fasta_starts(
        buf: *const u8,
        len: usize,
        delim: u8,
        check_zero: c_int,
        base_off: u64,
        out: *mut u64,
        cap: usize,
        simd_mode: c_int,
    ) -> usize;
    fn cdbfasta_scan_newlines(
        buf: *const u8,
        len: usize,
        base_off: u64,
        out: *mut u64,
        cap: usize,
        simd_mode: c_int,
    ) -> usize;
    fn cdbfasta_find_byte(buf: *const u8, len: usize, needle: u8, simd_mode: c_int) -> usize;
    fn cdbfasta_ascii_tolower(src: *const u8, dst: *mut u8, len: usize, simd_mode: c_int);
    fn cdbfasta_djb_hash_batch(
        buf: *const u8,
        offs: *const u64,
        lens: *const u32,
        n: usize,
        to_lower: c_int,
        out_hashes: *mut u32,
    );
}

pub fn simd_caps() -> u32 {
    unsafe { cdbfasta_simd_caps() }
}

pub fn scan_fasta_starts_into(
    buf: &[u8],
    delim: u8,
    check_zero: bool,
    base_off: u64,
    simd: SimdMode,
    scratch: &mut Vec<u64>,
    out: &mut Vec<u64>,
) {
    out.clear();
    if buf.is_empty() {
        return;
    }
    const SUB_CHUNK: usize = 2 * 1024 * 1024;
    const SCRATCH_CAP: usize = 32768;
    if scratch.len() < SCRATCH_CAP {
        scratch.resize(SCRATCH_CAP, 0);
    }
    let mut pos = 0usize;
    while pos < buf.len() {
        let end = (pos + SUB_CHUNK).min(buf.len());
        let (slice, cz, boff) = if pos == 0 {
            (&buf[0..end], if check_zero { 1 } else { 0 }, base_off)
        } else {
            (&buf[pos - 1..end], 0, base_off + (pos - 1) as u64)
        };
        let found = unsafe {
            cdbfasta_scan_fasta_starts(
                slice.as_ptr(),
                slice.len(),
                delim,
                cz,
                boff,
                scratch.as_mut_ptr(),
                scratch.len(),
                simd.as_c_int(),
            )
        };
        if found <= scratch.len() {
            out.extend_from_slice(&scratch[..found]);
        } else {
            let start_len = out.len();
            out.resize(start_len + found, 0);
            unsafe {
                cdbfasta_scan_fasta_starts(
                    slice.as_ptr(),
                    slice.len(),
                    delim,
                    cz,
                    boff,
                    out[start_len..].as_mut_ptr(),
                    found,
                    simd.as_c_int(),
                );
            }
        }
        pos = end;
    }
}

pub fn scan_fasta_starts(
    buf: &[u8],
    delim: u8,
    check_zero: bool,
    base_off: u64,
    simd: SimdMode,
) -> Vec<u64> {
    if buf.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity((buf.len() / 256).max(64));
    let mut scratch = Vec::new();
    scan_fasta_starts_into(buf, delim, check_zero, base_off, simd, &mut scratch, &mut out);
    out
}

pub fn scan_newlines(buf: &[u8], base_off: u64, simd: SimdMode) -> Vec<u64> {
    if buf.is_empty() {
        return Vec::new();
    }
    const SUB_CHUNK: usize = 1024 * 1024;
    const SCRATCH_CAP: usize = 65536;
    let mut out = Vec::with_capacity((buf.len() / 64).max(64));
    let mut scratch = vec![0u64; SCRATCH_CAP];
    let mut pos = 0usize;
    while pos < buf.len() {
        let end = (pos + SUB_CHUNK).min(buf.len());
        let slice = &buf[pos..end];
        let boff = base_off + pos as u64;
        let found = unsafe {
            cdbfasta_scan_newlines(
                slice.as_ptr(),
                slice.len(),
                boff,
                scratch.as_mut_ptr(),
                scratch.len(),
                simd.as_c_int(),
            )
        };
        if found <= scratch.len() {
            out.extend_from_slice(&scratch[..found]);
        } else {
            let start_len = out.len();
            out.resize(start_len + found, 0);
            unsafe {
                cdbfasta_scan_newlines(
                    slice.as_ptr(),
                    slice.len(),
                    boff,
                    out[start_len..].as_mut_ptr(),
                    found,
                    simd.as_c_int(),
                );
            }
        }
        pos = end;
    }
    out
}

#[inline]
pub fn find_byte(buf: &[u8], needle: u8, simd: SimdMode) -> Option<usize> {
    if buf.is_empty() {
        return None;
    }
    let pos = unsafe { cdbfasta_find_byte(buf.as_ptr(), buf.len(), needle, simd.as_c_int()) };
    if pos < buf.len() {
        Some(pos)
    } else {
        None
    }
}

#[inline]
pub fn ascii_tolower_into(src: &[u8], dst: &mut [u8], simd: SimdMode) {
    assert_eq!(src.len(), dst.len());
    if !src.is_empty() {
        unsafe { cdbfasta_ascii_tolower(src.as_ptr(), dst.as_mut_ptr(), src.len(), simd.as_c_int()) };
    }
}

pub fn djb_hash_batch(
    buf: &[u8],
    offs: &[u64],
    lens: &[u32],
    to_lower: bool,
    out_hashes: &mut [u32],
) {
    let n = offs.len();
    assert_eq!(lens.len(), n);
    assert_eq!(out_hashes.len(), n);
    if n == 0 {
        return;
    }
    unsafe {
        cdbfasta_djb_hash_batch(
            buf.as_ptr(),
            offs.as_ptr(),
            lens.as_ptr(),
            n,
            if to_lower { 1 } else { 0 },
            out_hashes.as_mut_ptr(),
        );
    }
}
