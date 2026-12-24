pub const SIMD_AUTO: i32 = 0;
pub const SIMD_SCALAR: i32 = 1;
pub const SIMD_AVX2: i32 = 2;
pub const SIMD_AVX512: i32 = 3;

extern "C" {
    fn idba_simd_detect() -> i32;
    fn idba_simd_set_mode(mode: i32);
    fn idba_simd_get_mode() -> i32;
    fn idba_simd_name(mode: i32) -> *const i8;
    fn idba_encode_2bit(src: *const u8, dst: *mut u8, len: usize);
    fn idba_revcomp_2bit(src: *const u8, dst: *mut u8, len: usize);
    fn idba_hash_kmer_u64(x: u64) -> u64;
    fn idba_hash_kmer_words(words: *const u64, nwords: usize) -> u64;
}

pub fn set_mode(name: &str) -> Result<i32, String> {
    let mode = match name.to_ascii_lowercase().as_str() {
        "auto" => SIMD_AUTO,
        "scalar" => SIMD_SCALAR,
        "avx2" => SIMD_AVX2,
        "avx512" | "avx-512" => SIMD_AVX512,
        other => return Err(format!("unknown --simd mode: {}", other)),
    };
    unsafe { idba_simd_set_mode(mode) };
    Ok(mode)
}

pub fn active_name() -> &'static str {
    unsafe {
        let mode = idba_simd_get_mode();
        let ptr = idba_simd_name(mode);
        let cstr = std::ffi::CStr::from_ptr(ptr);
        cstr.to_str().unwrap_or("scalar")
    }
}

pub fn detected_mode() -> i32 {
    unsafe { idba_simd_detect() }
}

pub fn encode_2bit_into(src: &[u8], dst: &mut Vec<u8>) {
    dst.resize(src.len(), 0);
    if !src.is_empty() {
        unsafe { idba_encode_2bit(src.as_ptr(), dst.as_mut_ptr(), src.len()) };
    }
}

pub fn encode_2bit(src: &[u8]) -> Vec<u8> {
    let mut dst = Vec::with_capacity(src.len());
    encode_2bit_into(src, &mut dst);
    dst
}

pub fn revcomp_2bit(src: &[u8]) -> Vec<u8> {
    let mut dst = vec![0u8; src.len()];
    if !src.is_empty() {
        unsafe { idba_revcomp_2bit(src.as_ptr(), dst.as_mut_ptr(), src.len()) };
    }
    dst
}

#[inline]
pub fn hash_u64(x: u64) -> u64 {
    unsafe { idba_hash_kmer_u64(x) }
}

#[inline]
pub fn hash_words(words: &[u64]) -> u64 {
    unsafe { idba_hash_kmer_words(words.as_ptr(), words.len()) }
}
