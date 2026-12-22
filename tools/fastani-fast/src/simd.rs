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
}

pub fn simd_level_name() -> &'static str {
    match unsafe { fastani_simd_level() } {
        2 => "AVX-512",
        1 => "AVX2",
        _ => "scalar",
    }
}

pub fn prep_seq(src: &[u8], fwd_upper: &mut Vec<u8>, rc_upper: &mut Vec<u8>, is_bad: &mut Vec<u8>) -> usize {
    let n = src.len();
    fwd_upper.resize(n, 0);
    rc_upper.resize(n, 0);
    is_bad.resize(n, 0);
    if n == 0 {
        return 0;
    }
    unsafe {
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
    out_hashes.resize(n, 0);
    unsafe {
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
    out_hash.resize(hashes.len(), 0);
    out_pos.resize(hashes.len(), 0);
    let n = unsafe {
        fastani_winnow_u32(
            hashes.as_ptr(),
            hashes.len(),
            w,
            base_pos,
            out_hash.as_mut_ptr(),
            out_pos.as_mut_ptr(),
        )
    };
    out_hash.truncate(n);
    out_pos.truncate(n);
    n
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
