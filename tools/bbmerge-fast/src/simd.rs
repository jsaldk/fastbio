#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct BbmergeOverlapResult {
    pub best_insert: i32,
    pub best_bad: i32,
    pub best_good: i32,
    pub best_n: i32,
    pub best_ratio: f32,
    pub second_ratio: f32,
    pub second_bad: i32,
    pub second_good: i32,
    pub second_insert: i32,
}

extern "C" {
    fn bbmerge_simd_level() -> i32;
    fn bbmerge_simd_name() -> *const std::ffi::c_char;

    fn bbmerge_sanitize_r1(
        seq_in: *const u8,
        qual_in: *const u8,
        seq_out: *mut u8,
        qual_out: *mut u8,
        len: usize,
    ) -> i32;

    fn bbmerge_revcomp_sanitize_r2(
        seq_in: *const u8,
        qual_in: *const u8,
        seq_out: *mut u8,
        qual_out: *mut u8,
        len: usize,
    ) -> i32;

    fn bbmerge_scan_overlaps_ratio(
        s1: *const u8,
        len1: usize,
        s2_rc: *const u8,
        len2: usize,
        min_insert: i32,
        max_insert: i32,
        min_overlap0: i32,
        max_ratio: f32,
        ratio_margin: f32,
        ratio_offset: f32,
        bad_weight: f32,
        know_no_n: i32,
        out: *mut BbmergeOverlapResult,
    );

    fn bbmerge_scan_overlaps_flat(
        s1: *const u8,
        len1: usize,
        s2_rc: *const u8,
        len2: usize,
        min_insert: i32,
        max_insert: i32,
        min_overlap0: i32,
        max_bad_cap: i32,
        know_no_n: i32,
        out: *mut BbmergeOverlapResult,
    );

    fn bbmerge_consensus_merge(
        s1: *const u8,
        q1: *const u8,
        len1: usize,
        s2_rc: *const u8,
        q2_rev: *const u8,
        len2: usize,
        insert_size: i32,
        maxq: u8,
        out_seq: *mut u8,
        out_qual: *mut u8,
    );

    fn bbmerge_has_low_qual(qual: *const u8, len: usize, thresh: u8) -> i32;
}

pub fn simd_level() -> i32 {
    unsafe { bbmerge_simd_level() }
}

pub fn simd_name() -> &'static str {
    unsafe {
        let ptr = bbmerge_simd_name();
        std::ffi::CStr::from_ptr(ptr)
            .to_str()
            .unwrap_or("scalar")
    }
}

#[inline]
pub fn sanitize_r1(seq_in: &[u8], qual_in: &[u8], seq_out: &mut [u8], qual_out: &mut [u8]) -> bool {
    let n = seq_in.len();
    debug_assert_eq!(qual_in.len(), n);
    debug_assert!(seq_out.len() >= n && qual_out.len() >= n);
    unsafe {
        bbmerge_sanitize_r1(
            seq_in.as_ptr(),
            qual_in.as_ptr(),
            seq_out.as_mut_ptr(),
            qual_out.as_mut_ptr(),
            n,
        ) != 0
    }
}

#[inline]
pub fn revcomp_sanitize_r2(
    seq_in: &[u8],
    qual_in: &[u8],
    seq_out: &mut [u8],
    qual_out: &mut [u8],
) -> bool {
    let n = seq_in.len();
    debug_assert_eq!(qual_in.len(), n);
    debug_assert!(seq_out.len() >= n && qual_out.len() >= n);
    unsafe {
        bbmerge_revcomp_sanitize_r2(
            seq_in.as_ptr(),
            qual_in.as_ptr(),
            seq_out.as_mut_ptr(),
            qual_out.as_mut_ptr(),
            n,
        ) != 0
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn scan_overlaps_ratio(
    s1: &[u8],
    s2_rc: &[u8],
    min_insert: i32,
    max_insert: i32,
    min_overlap0: i32,
    max_ratio: f32,
    ratio_margin: f32,
    ratio_offset: f32,
    bad_weight: f32,
    know_no_n: bool,
) -> BbmergeOverlapResult {
    let mut out = BbmergeOverlapResult::default();
    unsafe {
        bbmerge_scan_overlaps_ratio(
            s1.as_ptr(),
            s1.len(),
            s2_rc.as_ptr(),
            s2_rc.len(),
            min_insert,
            max_insert,
            min_overlap0,
            max_ratio,
            ratio_margin,
            ratio_offset,
            bad_weight,
            i32::from(know_no_n),
            &mut out,
        );
    }
    out
}

#[inline]
pub fn scan_overlaps_flat(
    s1: &[u8],
    s2_rc: &[u8],
    min_insert: i32,
    max_insert: i32,
    min_overlap0: i32,
    max_bad_cap: i32,
    know_no_n: bool,
) -> BbmergeOverlapResult {
    let mut out = BbmergeOverlapResult::default();
    unsafe {
        bbmerge_scan_overlaps_flat(
            s1.as_ptr(),
            s1.len(),
            s2_rc.as_ptr(),
            s2_rc.len(),
            min_insert,
            max_insert,
            min_overlap0,
            max_bad_cap,
            i32::from(know_no_n),
            &mut out,
        );
    }
    out
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn consensus_merge(
    s1: &[u8],
    q1: &[u8],
    s2_rc: &[u8],
    q2_rev: &[u8],
    insert_size: i32,
    maxq: u8,
    out_seq: &mut [u8],
    out_qual: &mut [u8],
) {
    let ins = insert_size as usize;
    debug_assert!(out_seq.len() >= ins && out_qual.len() >= ins);
    unsafe {
        bbmerge_consensus_merge(
            s1.as_ptr(),
            q1.as_ptr(),
            s1.len(),
            s2_rc.as_ptr(),
            q2_rev.as_ptr(),
            s2_rc.len(),
            insert_size,
            maxq,
            out_seq.as_mut_ptr(),
            out_qual.as_mut_ptr(),
        );
    }
}

#[inline]
pub fn has_low_qual(qual: &[u8], thresh: u8) -> bool {
    unsafe { bbmerge_has_low_qual(qual.as_ptr(), qual.len(), thresh) != 0 }
}
