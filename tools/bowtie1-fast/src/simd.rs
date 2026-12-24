//! FFI bridge to C11 AVX-512 / AVX2 / scalar SIMD kernels.

pub const SIMD_SCALAR: i32 = 0;
pub const SIMD_AVX2: i32 = 1;
pub const SIMD_AVX512: i32 = 2;

extern "C" {
    fn bwt1_simd_detect() -> i32;
    fn bwt1_simd_set_level(level: i32);
    fn bwt1_simd_get_level() -> i32;

    fn bwt1_simd_encode_dna(src: *const u8, dst: *mut u8, len: usize) -> u32;
    fn bwt1_simd_revcomp_codes(src: *const u8, dst: *mut u8, len: usize);
    fn bwt1_simd_unpack_ref(packed: *const u8, start_off: u32, len: u32, dst: *mut u8);
    fn bwt1_simd_verify_unpacked(
        read_codes: *const u8,
        read_quals: *const u8,
        ref_codes: *const u8,
        len: u32,
        seed_start: u32,
        seed_end: u32,
        out_seed_mms: *mut u32,
        out_total_mms: *mut u32,
        out_qual_sum: *mut u32,
    );

    pub fn bwt1_encode_dna_scalar(src: *const u8, dst: *mut u8, len: usize) -> u32;
    pub fn bwt1_revcomp_codes_scalar(src: *const u8, dst: *mut u8, len: usize);
    pub fn bwt1_unpack_ref_scalar(packed: *const u8, start_off: u32, len: u32, dst: *mut u8);
    pub fn bwt1_verify_unpacked_scalar(
        read_codes: *const u8,
        read_quals: *const u8,
        ref_codes: *const u8,
        len: u32,
        seed_start: u32,
        seed_end: u32,
        out_seed_mms: *mut u32,
        out_total_mms: *mut u32,
        out_qual_sum: *mut u32,
    );

    #[cfg(target_arch = "x86_64")]
    pub fn bwt1_encode_dna_avx2(src: *const u8, dst: *mut u8, len: usize) -> u32;
    #[cfg(target_arch = "x86_64")]
    pub fn bwt1_revcomp_codes_avx2(src: *const u8, dst: *mut u8, len: usize);
    #[cfg(target_arch = "x86_64")]
    pub fn bwt1_unpack_ref_avx2(packed: *const u8, start_off: u32, len: u32, dst: *mut u8);
    #[cfg(target_arch = "x86_64")]
    pub fn bwt1_verify_unpacked_avx2(
        read_codes: *const u8,
        read_quals: *const u8,
        ref_codes: *const u8,
        len: u32,
        seed_start: u32,
        seed_end: u32,
        out_seed_mms: *mut u32,
        out_total_mms: *mut u32,
        out_qual_sum: *mut u32,
    );

    #[cfg(target_arch = "x86_64")]
    pub fn bwt1_encode_dna_avx512(src: *const u8, dst: *mut u8, len: usize) -> u32;
    #[cfg(target_arch = "x86_64")]
    pub fn bwt1_revcomp_codes_avx512(src: *const u8, dst: *mut u8, len: usize);
    #[cfg(target_arch = "x86_64")]
    pub fn bwt1_unpack_ref_avx512(packed: *const u8, start_off: u32, len: u32, dst: *mut u8);
    #[cfg(target_arch = "x86_64")]
    pub fn bwt1_verify_unpacked_avx512(
        read_codes: *const u8,
        read_quals: *const u8,
        ref_codes: *const u8,
        len: u32,
        seed_start: u32,
        seed_end: u32,
        out_seed_mms: *mut u32,
        out_total_mms: *mut u32,
        out_qual_sum: *mut u32,
    );
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimdMode {
    Auto,
    Avx512,
    Avx2,
    Scalar,
}

pub fn detect_level() -> i32 {
    unsafe { bwt1_simd_detect() }
}

pub fn configure_simd(mode: SimdMode) {
    let lvl = match mode {
        SimdMode::Auto => -1,
        SimdMode::Scalar => SIMD_SCALAR,
        SimdMode::Avx2 => SIMD_AVX2,
        SimdMode::Avx512 => SIMD_AVX512,
    };
    unsafe { bwt1_simd_set_level(lvl) };
}

pub fn active_level_name() -> &'static str {
    match unsafe { bwt1_simd_get_level() } {
        SIMD_AVX512 => "avx512",
        SIMD_AVX2 => "avx2",
        _ => "scalar",
    }
}

#[inline]
pub fn encode_dna(src: &[u8], dst: &mut [u8]) -> u32 {
    debug_assert_eq!(src.len(), dst.len());
    unsafe { bwt1_simd_encode_dna(src.as_ptr(), dst.as_mut_ptr(), src.len()) }
}

#[inline]
pub fn revcomp_codes(src: &[u8], dst: &mut [u8]) {
    debug_assert_eq!(src.len(), dst.len());
    unsafe { bwt1_simd_revcomp_codes(src.as_ptr(), dst.as_mut_ptr(), src.len()) }
}

#[inline]
pub fn unpack_ref(packed: &[u8], start_off: u32, dst: &mut [u8]) {
    if dst.is_empty() {
        return;
    }
    debug_assert!(((start_off as usize + dst.len() + 3) >> 2) <= packed.len());
    unsafe { bwt1_simd_unpack_ref(packed.as_ptr(), start_off, dst.len() as u32, dst.as_mut_ptr()) }
}

#[inline]
pub fn verify_unpacked(
    read_codes: &[u8],
    read_quals: &[u8],
    ref_codes: &[u8],
    seed_start: u32,
    seed_end: u32,
) -> (u32, u32, u32) {
    debug_assert_eq!(read_codes.len(), ref_codes.len());
    debug_assert_eq!(read_codes.len(), read_quals.len());
    let mut seed_mms = 0u32;
    let mut total_mms = 0u32;
    let mut qual_sum = 0u32;
    unsafe {
        bwt1_simd_verify_unpacked(
            read_codes.as_ptr(),
            read_quals.as_ptr(),
            ref_codes.as_ptr(),
            read_codes.len() as u32,
            seed_start,
            seed_end,
            &mut seed_mms,
            &mut total_mms,
            &mut qual_sum,
        );
    }
    (seed_mms, total_mms, qual_sum)
}
