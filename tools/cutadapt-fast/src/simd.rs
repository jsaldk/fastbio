use std::ffi::CStr;
use std::os::raw::c_char;

extern "C" {
    fn ca_set_simd_mode(mode: i32);
    fn ca_simd_name() -> *const c_char;
    fn ca_find_exact_casei(
        haystack: *const u8,
        hlen: usize,
        needle: *const u8,
        nlen: usize,
    ) -> isize;
    fn ca_prefilter_seeds_casei(
        haystack: *const u8,
        hlen: usize,
        seeds_buf: *const u8,
        seed_offsets: *const u32,
        seed_lens: *const u32,
        num_seeds: u32,
    ) -> i32;
    fn ca_scan_full_seeds_casei(
        haystack: *const u8,
        hlen: usize,
        exact_needle: *const u8,
        exact_len: usize,
        seeds_buf: *const u8,
        seed_offsets: *const u32,
        seed_lens: *const u32,
        seed_adapt_pos: *const u32,
        num_seeds: u32,
        max_err: u32,
        out_win_start: *mut usize,
        out_win_end: *mut usize,
    ) -> isize;
    fn ca_find_exact_3p_overhang(
        read: *const u8,
        n: usize,
        adapt: *const u8,
        m: usize,
        min_ov: usize,
        max_ov: usize,
    ) -> usize;
    fn ca_find_exact_5p_overhang(
        read: *const u8,
        n: usize,
        adapt: *const u8,
        m: usize,
        min_ov: usize,
        max_ov: usize,
    ) -> usize;
    fn ca_count_n(seq: *const u8, len: usize) -> usize;
    fn ca_revcomp(src: *const u8, dst: *mut u8, len: usize);
    fn ca_myers_exists_64(
        peq: *const u64,
        m: u32,
        read: *const u8,
        n: usize,
        min_overlap: u32,
        max_err_by_len: *const u32,
        flags: u32,
    ) -> i32;
    fn ca_qual_trim_3p(qual: *const u8, len: usize, cutoff: i32, base: i32) -> usize;
    fn ca_qual_trim_5p(qual: *const u8, len: usize, cutoff: i32, base: i32) -> usize;
    fn ca_nextseq_trim_3p(
        seq: *const u8,
        qual: *const u8,
        len: usize,
        cutoff: i32,
        base: i32,
    ) -> usize;
}

pub fn set_simd_mode(mode: &str) -> Result<(), String> {
    let code = match mode {
        "auto" => -1,
        "scalar" => 0,
        "avx2" => 1,
        "avx512" => 2,
        other => {
            return Err(format!(
                "invalid --simd mode '{}' (expected auto, avx512, avx2, or scalar)",
                other
            ));
        }
    };
    unsafe { ca_set_simd_mode(code) };
    Ok(())
}

#[inline]
pub fn simd_name() -> &'static str {
    unsafe {
        CStr::from_ptr(ca_simd_name())
            .to_str()
            .unwrap_or("scalar")
    }
}

#[inline]
pub fn find_exact_casei(haystack: &[u8], needle_upper: &[u8]) -> Option<usize> {
    let r = unsafe {
        ca_find_exact_casei(
            haystack.as_ptr(),
            haystack.len(),
            needle_upper.as_ptr(),
            needle_upper.len(),
        )
    };
    if r >= 0 {
        Some(r as usize)
    } else {
        None
    }
}

#[inline]
pub fn prefilter_seeds_casei(
    haystack: &[u8],
    seeds_buf: &[u8],
    seed_offsets: &[u32],
    seed_lens: &[u32],
) -> bool {
    let r = unsafe {
        ca_prefilter_seeds_casei(
            haystack.as_ptr(),
            haystack.len(),
            seeds_buf.as_ptr(),
            seed_offsets.as_ptr(),
            seed_lens.as_ptr(),
            seed_offsets.len() as u32,
        )
    };
    r != 0
}

pub enum FullSeedScan {
    Exact(usize),
    NoHit,
    Window(usize, usize),
}

#[inline]
pub fn scan_full_seeds_casei(
    haystack: &[u8],
    exact_needle: &[u8],
    seeds_buf: &[u8],
    seed_offsets: &[u32],
    seed_lens: &[u32],
    seed_adapt_pos: &[u32],
    max_err: u32,
) -> FullSeedScan {
    let mut ws = 0usize;
    let mut we = 0usize;
    let r = unsafe {
        ca_scan_full_seeds_casei(
            haystack.as_ptr(),
            haystack.len(),
            exact_needle.as_ptr(),
            exact_needle.len(),
            seeds_buf.as_ptr(),
            seed_offsets.as_ptr(),
            seed_lens.as_ptr(),
            seed_adapt_pos.as_ptr(),
            seed_offsets.len() as u32,
            max_err,
            &mut ws,
            &mut we,
        )
    };
    if r >= 0 {
        FullSeedScan::Exact(r as usize)
    } else if r == -1 {
        FullSeedScan::NoHit
    } else {
        FullSeedScan::Window(ws, we)
    }
}

#[inline]
pub fn scan_core_seeds_casei(
    haystack: &[u8],
    full_adapt_len: usize,
    seeds_buf: &[u8],
    seed_offsets: &[u32],
    seed_lens: &[u32],
    seed_adapt_pos: &[u32],
    max_err: u32,
) -> FullSeedScan {
    let mut ws = 0usize;
    let mut we = 0usize;
    let r = unsafe {
        ca_scan_full_seeds_casei(
            haystack.as_ptr(),
            haystack.len(),
            std::ptr::null(),
            full_adapt_len,
            seeds_buf.as_ptr(),
            seed_offsets.as_ptr(),
            seed_lens.as_ptr(),
            seed_adapt_pos.as_ptr(),
            seed_offsets.len() as u32,
            max_err,
            &mut ws,
            &mut we,
        )
    };
    if r == -1 {
        FullSeedScan::NoHit
    } else {
        FullSeedScan::Window(ws, we)
    }
}

#[inline]
pub fn find_exact_3p_overhang(
    read: &[u8],
    adapt: &[u8],
    min_ov: usize,
    max_ov: usize,
) -> usize {
    unsafe {
        ca_find_exact_3p_overhang(
            read.as_ptr(),
            read.len(),
            adapt.as_ptr(),
            adapt.len(),
            min_ov,
            max_ov,
        )
    }
}

#[inline]
pub fn find_exact_5p_overhang(
    read: &[u8],
    adapt: &[u8],
    min_ov: usize,
    max_ov: usize,
) -> usize {
    unsafe {
        ca_find_exact_5p_overhang(
            read.as_ptr(),
            read.len(),
            adapt.as_ptr(),
            adapt.len(),
            min_ov,
            max_ov,
        )
    }
}

#[inline]
pub fn count_n(seq: &[u8]) -> usize {
    unsafe { ca_count_n(seq.as_ptr(), seq.len()) }
}

#[inline]
pub fn revcomp_into(src: &[u8], dst: &mut Vec<u8>) {
    dst.resize(src.len(), 0);
    if !src.is_empty() {
        unsafe { ca_revcomp(src.as_ptr(), dst.as_mut_ptr(), src.len()) };
    }
}

#[inline]
pub fn myers_exists_64(
    peq: &[u64; 256],
    m: u32,
    read: &[u8],
    min_overlap: u32,
    max_err_by_len: &[u32],
    flags: u32,
) -> bool {
    let r = unsafe {
        ca_myers_exists_64(
            peq.as_ptr(),
            m,
            read.as_ptr(),
            read.len(),
            min_overlap,
            max_err_by_len.as_ptr(),
            flags,
        )
    };
    r != 0
}

#[inline]
pub fn qual_trim_3p(qual: &[u8], cutoff: i32, base: i32) -> usize {
    unsafe { ca_qual_trim_3p(qual.as_ptr(), qual.len(), cutoff, base) }
}

#[inline]
pub fn qual_trim_5p(qual: &[u8], cutoff: i32, base: i32) -> usize {
    unsafe { ca_qual_trim_5p(qual.as_ptr(), qual.len(), cutoff, base) }
}

#[inline]
pub fn nextseq_trim_3p(seq: &[u8], qual: &[u8], cutoff: i32, base: i32) -> usize {
    unsafe { ca_nextseq_trim_3p(seq.as_ptr(), qual.as_ptr(), seq.len(), cutoff, base) }
}
