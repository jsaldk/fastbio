use std::ffi::CStr;
use std::os::raw::{c_char, c_int};

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct FpReadMetrics {
    pub q20_bases: u32,
    pub q30_bases: u32,
    pub gc_bases: u32,
    pub n_bases: u32,
    pub low_qual_bases: u32,
    pub qual_sum: u32,
    pub complexity_diffs: u32,
}

extern "C" {
    fn fp_simd_set_mode(mode: c_int) -> c_int;
    fn fp_simd_level() -> c_int;
    fn fp_simd_name() -> *const c_char;
    fn fp_scan_read_metrics(
        seq: *const u8,
        qual: *const u8,
        len: usize,
        qual_cutoff: u8,
        need_complexity: c_int,
        out: *mut FpReadMetrics,
    );
    fn fp_phred64_to_33(qual: *mut u8, len: usize);
    fn fp_min_qual(qual: *const u8, len: usize) -> u8;
    fn fp_revcomp(src: *const u8, dst: *mut u8, len: usize);
    fn fp_overlap_pe(
        r1: *const u8,
        len1: usize,
        rc2: *const u8,
        len2: usize,
        overlap_require: c_int,
        diff_limit: c_int,
        diff_percent_limit: c_int,
        out_offset: *mut c_int,
        out_overlap_len: *mut c_int,
        out_diff: *mut c_int,
    ) -> c_int;
    fn fp_find_adapter_se(
        seq: *const u8,
        rlen: usize,
        adap: *const u8,
        alen: usize,
        allow_one_mm_for_each: c_int,
        max_mm: c_int,
    ) -> isize;
    fn fp_accum_cycle_kmer(
        seq: *const u8,
        qual: *const u8,
        len: usize,
        cycle_base: *mut u32,
        cycle_qual: *mut u32,
        kmer_count: *mut u32,
    );
}

#[allow(dead_code)]
pub fn simd_level() -> i32 {
    unsafe { fp_simd_level() as i32 }
}

pub fn set_simd_mode(mode: &str) -> Result<(&'static str, bool), String> {
    let req = match mode {
        "auto" => -1,
        "scalar" => 0,
        "avx2" => 1,
        "avx512" => 2,
        other => {
            return Err(format!(
                "Invalid --simd mode '{}' (expected auto, avx512, avx2, or scalar)",
                other
            ));
        }
    };
    let active = unsafe { fp_simd_set_mode(req) };
    let fell_back = req >= 0 && active != req;
    Ok((simd_name(), fell_back))
}

pub fn simd_name() -> &'static str {
    unsafe {
        CStr::from_ptr(fp_simd_name())
            .to_str()
            .unwrap_or("scalar")
    }
}

#[inline]
pub fn scan_read_metrics(
    seq: &[u8],
    qual: &[u8],
    qual_cutoff: u8,
    need_complexity: bool,
) -> FpReadMetrics {
    let len = seq.len().min(qual.len());
    let mut out = FpReadMetrics::default();
    if len == 0 {
        return out;
    }
    unsafe {
        fp_scan_read_metrics(
            seq.as_ptr(),
            qual.as_ptr(),
            len,
            qual_cutoff,
            if need_complexity { 1 } else { 0 },
            &mut out,
        );
    }
    out
}

#[inline]
pub fn phred64_to_33(qual: &mut [u8]) {
    if !qual.is_empty() {
        unsafe {
            fp_phred64_to_33(qual.as_mut_ptr(), qual.len());
        }
    }
}

#[inline]
pub fn min_qual(qual: &[u8]) -> u8 {
    if qual.is_empty() {
        return 255;
    }
    unsafe { fp_min_qual(qual.as_ptr(), qual.len()) }
}

#[inline]
pub fn revcomp(src: &[u8], dst: &mut Vec<u8>) {
    dst.resize(src.len(), 0);
    if !src.is_empty() {
        unsafe {
            fp_revcomp(src.as_ptr(), dst.as_mut_ptr(), src.len());
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct OverlapResult {
    pub overlapped: bool,
    pub offset: i32,
    pub overlap_len: i32,
    pub diff: i32,
}

#[inline]
pub fn overlap_pe(
    r1: &[u8],
    rc2: &[u8],
    overlap_require: i32,
    diff_limit: i32,
    diff_percent_limit: i32,
) -> OverlapResult {
    let mut offset: c_int = 0;
    let mut ov_len: c_int = 0;
    let mut diff: c_int = 0;
    let ok = unsafe {
        fp_overlap_pe(
            r1.as_ptr(),
            r1.len(),
            rc2.as_ptr(),
            rc2.len(),
            overlap_require as c_int,
            diff_limit as c_int,
            diff_percent_limit as c_int,
            &mut offset,
            &mut ov_len,
            &mut diff,
        )
    };
    OverlapResult {
        overlapped: ok != 0,
        offset: offset as i32,
        overlap_len: ov_len as i32,
        diff: diff as i32,
    }
}

#[inline]
pub fn find_adapter_se(seq: &[u8], adap: &[u8]) -> Option<usize> {
    if adap.is_empty() || seq.len() <= 4 {
        return None;
    }
    let pos = unsafe {
        fp_find_adapter_se(seq.as_ptr(), seq.len(), adap.as_ptr(), adap.len(), 8, 5)
    };
    if pos >= 0 {
        Some(pos as usize)
    } else {
        None
    }
}

#[inline]
pub fn accum_cycle_kmer(
    seq: &[u8],
    qual: &[u8],
    cycle_base: &mut [[u32; 5]],
    cycle_qual: &mut [[u32; 5]],
    kmer_count: &mut [u32; 1024],
) {
    let len = seq.len().min(qual.len());
    debug_assert!(cycle_base.len() >= len && cycle_qual.len() >= len);
    if len == 0 {
        return;
    }
    unsafe {
        fp_accum_cycle_kmer(
            seq.as_ptr(),
            qual.as_ptr(),
            len,
            cycle_base.as_mut_ptr() as *mut u32,
            cycle_qual.as_mut_ptr() as *mut u32,
            kmer_count.as_mut_ptr(),
        );
    }
}
