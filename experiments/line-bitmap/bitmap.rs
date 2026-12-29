use std::slice;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn words(input: &[u8], output: &mut [u8]) -> usize {
    use std::arch::x86_64::*;
    let lf = _mm256_set1_epi8(10);
    let mut done = 0;
    for block in input.chunks_exact(32) {
        let v = _mm256_loadu_si256(block.as_ptr().cast());
        let bits = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, lf));
        output[done / 8..done / 8 + 4].copy_from_slice(&bits.to_le_bytes());
        done += 32;
    }
    done
}

/// # Safety
/// For nonempty input, provide n readable bytes and ceil(n/8) disjoint,
/// writable bytes. Neither buffer is retained after return.
#[no_mangle]
pub unsafe extern "C" fn lf_bitmap(src: *const u8, n: usize, dst: *mut u8) -> i32 {
    if n == 0 {
        return 0;
    }
    let input = slice::from_raw_parts(src, n);
    let output = slice::from_raw_parts_mut(dst, n / 8 + (n % 8 != 0) as usize);
    #[cfg(target_arch = "x86_64")]
    let done = if is_x86_feature_detected!("avx2") { words(input, output) } else { 0 };
    #[cfg(not(target_arch = "x86_64"))]
    let done = 0;
    for (out, chunk) in output[done / 8..].iter_mut().zip(input[done..].chunks(8)) {
        *out = 0;
        for (i, &byte) in chunk.iter().enumerate() {
            *out |= ((byte == b'\n') as u8) << i;
        }
    }
    0
}
