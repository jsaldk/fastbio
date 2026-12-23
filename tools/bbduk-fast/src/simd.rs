use std::ffi::CStr;
use std::os::raw::c_char;

#[repr(C)]
pub struct BbdukKmerTableView {
    pub bloom: *const u64,
    pub bloom_mask: u64,
    pub keys: *const u64,
    pub vals: *const u32,
    pub table_mask: u64,
    pub mask: u64,
    pub middle_mask: u64,
    pub kmask: u64,
    pub k: u32,
    pub shift2: u32,
    pub minlen: u32,
    pub minlen2: u32,
    pub qskip: u32,
    pub rcomp: u8,
    pub forbid_ns: u8,
    pub speed: u8,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct BbdukKtrimScanResult {
    pub found: u32,
    pub first_id: u32,
    pub min_loc: i32,
    pub max_loc: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct BbdukKfilterScanResult {
    pub found: u32,
    pub trigger_id: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct BbdukOverlapParams {
    pub min_overlap0: u32,
    pub min_overlap: u32,
    pub min_insert0: u32,
    pub min_insert: u32,
    pub max_ratio: f32,
    pub min_second_ratio: f32,
    pub margin: f32,
    pub offset: f32,
}

extern "C" {
    fn bbduk_simd_level() -> i32;
    fn bbduk_simd_name() -> *const c_char;

    fn bbduk_validate_and_clamp(
        bases: *mut u8,
        quals: *mut u8,
        len: usize,
        qin_offset: u8,
        change_quality: u8,
        min_q: u8,
        max_q: u8,
        to_upper: u8,
    );

    fn bbduk_mott_trim(
        bases: *const u8,
        quals: *const u8,
        len: usize,
        prob_error: *const f32,
        avg_error_rate: f32,
        nprob: f32,
        fast_min_q: u8,
    ) -> u64;

    fn bbduk_revcomp_copy(src: *const u8, dst: *mut u8, len: usize);

    fn bbduk_count_overlap(
        a: *const u8,
        b: *const u8,
        len: usize,
        out_good: *mut u32,
        out_bad: *mut u32,
    );

    fn bbduk_mate_by_overlap_ratio(
        a: *const u8,
        alen: usize,
        b_rc: *const u8,
        blen: usize,
        params: *const BbdukOverlapParams,
        sum_095: *const f32,
        sum_095_len: usize,
    ) -> i32;

    fn bbduk_quals_to_ascii(quals: *const u8, dst: *mut u8, len: usize, qout_offset: u8);

    fn bbduk_count_ns(bases: *const u8, len: usize) -> u32;

    fn bbduk_min_qual(quals: *const u8, len: usize) -> u8;

    fn bbduk_ktrim_scan(
        bases: *const u8,
        start: usize,
        stop: usize,
        early_exit_first: u8,
        tbl: *const BbdukKmerTableView,
    ) -> BbdukKtrimScanResult;

    fn bbduk_kfilter_scan(
        bases: *const u8,
        start: usize,
        stop: usize,
        max_bad_kmers: u32,
        tbl: *const BbdukKmerTableView,
    ) -> BbdukKfilterScanResult;
}

pub fn simd_level() -> i32 {
    unsafe { bbduk_simd_level() }
}

pub fn simd_name() -> &'static str {
    unsafe {
        let ptr = bbduk_simd_name();
        CStr::from_ptr(ptr).to_str().unwrap_or("scalar")
    }
}

#[inline]
pub fn validate_and_clamp(
    bases: &mut [u8],
    quals: Option<&mut [u8]>,
    qin_offset: u8,
    change_quality: bool,
    min_q: u8,
    max_q: u8,
    to_upper: bool,
) {
    let len = bases.len();
    if let Some(q) = quals {
        debug_assert_eq!(q.len(), len);
        unsafe {
            bbduk_validate_and_clamp(
                bases.as_mut_ptr(),
                q.as_mut_ptr(),
                len,
                qin_offset,
                change_quality as u8,
                min_q,
                max_q,
                to_upper as u8,
            );
        }
    } else {
        unsafe {
            bbduk_validate_and_clamp(
                bases.as_mut_ptr(),
                std::ptr::null_mut(),
                len,
                qin_offset,
                0,
                min_q,
                max_q,
                to_upper as u8,
            );
        }
    }
}

#[inline]
pub fn mott_trim(
    bases: &[u8],
    quals: &[u8],
    prob_error: &[f32; 128],
    avg_error_rate: f32,
    nprob: f32,
    fast_min_q: u8,
) -> (usize, usize) {
    debug_assert_eq!(bases.len(), quals.len());
    let packed = unsafe {
        bbduk_mott_trim(
            bases.as_ptr(),
            quals.as_ptr(),
            bases.len(),
            prob_error.as_ptr(),
            avg_error_rate,
            nprob,
            fast_min_q,
        )
    };
    let left = (packed >> 32) as usize;
    let right = (packed & 0xFFFF_FFFF) as usize;
    (left, right)
}

#[inline]
pub fn revcomp_copy(src: &[u8], dst: &mut [u8]) {
    debug_assert_eq!(src.len(), dst.len());
    unsafe {
        bbduk_revcomp_copy(src.as_ptr(), dst.as_mut_ptr(), src.len());
    }
}

#[allow(dead_code)]
#[inline]
pub fn count_overlap(a: &[u8], b: &[u8]) -> (u32, u32) {
    debug_assert_eq!(a.len(), b.len());
    let mut good = 0u32;
    let mut bad = 0u32;
    unsafe {
        bbduk_count_overlap(a.as_ptr(), b.as_ptr(), a.len(), &mut good, &mut bad);
    }
    (good, bad)
}

#[inline]
pub fn mate_by_overlap_ratio(
    a: &[u8],
    b_rc: &[u8],
    params: &BbdukOverlapParams,
    sum_095: &[f32],
) -> Option<usize> {
    let r = unsafe {
        bbduk_mate_by_overlap_ratio(
            a.as_ptr(),
            a.len(),
            b_rc.as_ptr(),
            b_rc.len(),
            params,
            sum_095.as_ptr(),
            sum_095.len(),
        )
    };
    if r < 0 {
        None
    } else {
        Some(r as usize)
    }
}

#[inline]
pub fn quals_to_ascii(quals: &[u8], dst: &mut [u8], qout_offset: u8) {
    debug_assert_eq!(quals.len(), dst.len());
    unsafe {
        bbduk_quals_to_ascii(quals.as_ptr(), dst.as_mut_ptr(), quals.len(), qout_offset);
    }
}

#[inline]
pub fn count_ns(bases: &[u8]) -> u32 {
    unsafe { bbduk_count_ns(bases.as_ptr(), bases.len()) }
}

#[inline]
pub fn min_qual(quals: &[u8]) -> u8 {
    unsafe { bbduk_min_qual(quals.as_ptr(), quals.len()) }
}

#[inline]
pub fn ktrim_scan(
    bases: &[u8],
    start: usize,
    stop: usize,
    early_exit_first: bool,
    view: &BbdukKmerTableView,
) -> BbdukKtrimScanResult {
    debug_assert!(stop <= bases.len());
    unsafe { bbduk_ktrim_scan(bases.as_ptr(), start, stop, early_exit_first as u8, view) }
}

#[inline]
pub fn kfilter_scan(
    bases: &[u8],
    start: usize,
    stop: usize,
    max_bad_kmers: u32,
    view: &BbdukKmerTableView,
) -> BbdukKfilterScanResult {
    debug_assert!(stop <= bases.len());
    unsafe { bbduk_kfilter_scan(bases.as_ptr(), start, stop, max_bad_kmers, view) }
}
