extern "C" {
    fn fastani_simd_level() -> u32;
    fn fastani_prep_seq(
        src: *const u8,
        len: usize,
        fwd_upper: *mut u8,
        rc_upper: *mut u8,
        is_bad: *mut u8,
    ) -> usize;
    fn fastani_hash_kmers(
        fwd_upper: *const u8,
        rc_upper: *const u8,
        len: usize,
        k: u32,
        out_hashes: *mut u32,
    );
    fn fastani_winnow_u32(
        hashes: *const u32,
        n_hashes: usize,
        w: u32,
        base_pos: u32,
        out_hash: *mut u32,
        out_pos: *mut u32,
    ) -> usize;
    fn fastani_winnow_hashes_only_u32(
        hashes: *const u32,
        n_hashes: usize,
        w: u32,
        out_hash: *mut u32,
    ) -> usize;
}

pub fn simd_level_name() -> &'static str {
    match unsafe { fastani_simd_level() } {
        2 => "AVX-512",
        1 => "AVX2",
        _ => "scalar",
    }
}

#[inline]
unsafe fn set_uninit_len<T>(v: &mut Vec<T>, n: usize) {
    v.clear();
    if v.capacity() < n {
        v.reserve(n);
    }
    #[allow(clippy::uninit_vec)]
    v.set_len(n);
}

pub fn prep_seq(src: &[u8], fwd_upper: &mut Vec<u8>, rc_upper: &mut Vec<u8>, is_bad: &mut Vec<u8>) -> usize {
    let n = src.len();
    if n == 0 {
        fwd_upper.clear();
        rc_upper.clear();
        is_bad.clear();
        return 0;
    }
    unsafe {
        set_uninit_len(fwd_upper, n);
        set_uninit_len(rc_upper, n);
        set_uninit_len(is_bad, n);
        fastani_prep_seq(
            src.as_ptr(),
            n,
            fwd_upper.as_mut_ptr(),
            rc_upper.as_mut_ptr(),
            is_bad.as_mut_ptr(),
        )
    }
}

pub fn hash_kmers(fwd_upper: &[u8], rc_upper: &[u8], k: u32, out_hashes: &mut Vec<u32>) {
    debug_assert_eq!(fwd_upper.len(), rc_upper.len());
    let len = fwd_upper.len();
    if len < k as usize || k == 0 || k > 16 {
        out_hashes.clear();
        return;
    }
    let n = len - k as usize + 1;
    unsafe {
        set_uninit_len(out_hashes, n);
        fastani_hash_kmers(
            fwd_upper.as_ptr(),
            rc_upper.as_ptr(),
            len,
            k,
            out_hashes.as_mut_ptr(),
        );
    }
}

pub fn winnow_u32(
    hashes: &[u32],
    w: u32,
    base_pos: u32,
    out_hash: &mut Vec<u32>,
    out_pos: &mut Vec<u32>,
) -> usize {
    if w == 0 || hashes.len() < w as usize {
        out_hash.clear();
        out_pos.clear();
        return 0;
    }
    unsafe {
        out_hash.clear();
        out_pos.clear();
        out_hash.reserve(hashes.len());
        out_pos.reserve(hashes.len());
        let emitted = fastani_winnow_u32(
            hashes.as_ptr(),
            hashes.len(),
            w,
            base_pos,
            out_hash.as_mut_ptr(),
            out_pos.as_mut_ptr(),
        );
        out_hash.set_len(emitted);
        out_pos.set_len(emitted);
        emitted
    }
}

pub fn winnow_hashes_only_u32(hashes: &[u32], w: u32, out_hash: &mut Vec<u32>) -> usize {
    if w == 0 || hashes.len() < w as usize {
        out_hash.clear();
        return 0;
    }
    unsafe {
        out_hash.clear();
        out_hash.reserve(hashes.len());
        let emitted = fastani_winnow_hashes_only_u32(
            hashes.as_ptr(),
            hashes.len(),
            w,
            out_hash.as_mut_ptr(),
        );
        out_hash.set_len(emitted);
        emitted
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prep_and_hash_rc_invariance() {
        let seq = b"ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTacgtacgtTTGGCCAATTGGCCAA";
        let mut fwd = Vec::new();
        let mut rc = Vec::new();
        let mut bad = Vec::new();
        let nb = prep_seq(seq, &mut fwd, &mut rc, &mut bad);
        assert_eq!(nb, 0);
        let mut h1 = Vec::new();
        hash_kmers(&fwd, &rc, 16, &mut h1);

        // Reverse complement sequence must yield exact reversed hash array
        let mut fwd2 = Vec::new();
        let mut rc2 = Vec::new();
        let mut bad2 = Vec::new();
        let nb2 = prep_seq(&rc, &mut fwd2, &mut rc2, &mut bad2);
        assert_eq!(nb2, 0);
        let mut h2 = Vec::new();
        hash_kmers(&fwd2, &rc2, 16, &mut h2);
        h2.reverse();
        assert_eq!(h1, h2);
    }
}
