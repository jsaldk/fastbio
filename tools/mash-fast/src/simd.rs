//! FFI bindings to runtime-dispatched C11 SIMD kernels (AVX-512 / AVX2 / scalar).

extern "C" {
    pub fn mash_simd_level() -> i32;

    pub fn mash_dna_prep_fwd_rev(
        src: *const u8,
        len: usize,
        fwd: *mut u8,
        rev: *mut u8,
    ) -> i32;

    pub fn mash_hash_dna_canon_run(
        fwd: *const u8,
        rev: *const u8,
        run_len: usize,
        k: u32,
        seed: u32,
        use64: i32,
        threshold: u64,
        out_hashes: *mut u64,
        out_cap: usize,
    ) -> usize;

    pub fn mash_hash_noncanon_run(
        buf: *const u8,
        run_len: usize,
        k: u32,
        seed: u32,
        use64: i32,
        threshold: u64,
        out_hashes: *mut u64,
        out_cap: usize,
    ) -> usize;

    pub fn mash_intersect_sorted_u64(
        a: *const u64,
        len_a: usize,
        b: *const u64,
        len_b: usize,
        max_size: usize,
        out_common: *mut u32,
        out_denom: *mut u32,
    );
}

#[inline]
pub fn simd_level_name() -> &'static str {
    match unsafe { mash_simd_level() } {
        2 => "AVX-512",
        1 => "AVX2",
        _ => "scalar",
    }
}

#[inline]
pub fn dna_prep_fwd_rev(src: &[u8], fwd: &mut [u8], rev: &mut [u8]) -> bool {
    debug_assert_eq!(src.len(), fwd.len());
    debug_assert_eq!(src.len(), rev.len());
    unsafe { mash_dna_prep_fwd_rev(src.as_ptr(), src.len(), fwd.as_mut_ptr(), rev.as_mut_ptr()) != 0 }
}

#[inline]
pub fn hash_dna_canon_run(
    fwd: &[u8],
    rev: &[u8],
    k: u32,
    seed: u32,
    use64: bool,
    threshold: u64,
    out: &mut [u64],
) -> usize {
    debug_assert_eq!(fwd.len(), rev.len());
    unsafe {
        mash_hash_dna_canon_run(
            fwd.as_ptr(),
            rev.as_ptr(),
            fwd.len(),
            k,
            seed,
            if use64 { 1 } else { 0 },
            threshold,
            out.as_mut_ptr(),
            out.len(),
        )
    }
}

#[inline]
pub fn hash_noncanon_run(
    buf: &[u8],
    k: u32,
    seed: u32,
    use64: bool,
    threshold: u64,
    out: &mut [u64],
) -> usize {
    unsafe {
        mash_hash_noncanon_run(
            buf.as_ptr(),
            buf.len(),
            k,
            seed,
            if use64 { 1 } else { 0 },
            threshold,
            out.as_mut_ptr(),
            out.len(),
        )
    }
}

#[inline]
pub fn intersect_sorted_u64(a: &[u64], b: &[u64], max_size: usize) -> (u32, u32) {
    let mut common = 0u32;
    let mut denom = 0u32;
    unsafe {
        mash_intersect_sorted_u64(
            a.as_ptr(),
            a.len(),
            b.as_ptr(),
            b.len(),
            max_size,
            &mut common,
            &mut denom,
        );
    }
    (common, denom)
}
