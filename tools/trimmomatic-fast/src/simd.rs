use std::ffi::CStr;
use std::os::raw::c_char;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct SeedHit {
    pub offset: i32,
    pub adapter_idx: u32,
}

extern "C" {
    fn tm_simd_level() -> i32;
    fn tm_simd_name() -> *const c_char;
    fn tm_pack_external(seq: *const u8, len: usize, out: *mut u64);
    fn tm_pack_palindrome(
        prefix: *const u8,
        plen: usize,
        seq: *const u8,
        slen: usize,
        reverse: i32,
        out: *mut u64,
    );
    fn tm_scan_seeds_masked(
        read_pack: *const u64,
        read_len: usize,
        max_i: usize,
        adapt_pack: *const u64,
        num_seeds: usize,
        fixed_mask: u64,
        stride: i32,
        max_bits: i32,
        out_offsets: *mut i32,
        out_cap: usize,
    ) -> usize;
    fn tm_scan_pigeonhole_3x5(
        seq: *const u8,
        read_len: usize,
        max_i: usize,
        lut0: *const u64,
        lut1: *const u64,
        lut2: *const u64,
        seed_ascii16: *const u8,
        seed_j_off: *const i32,
        seed_adapter_idx: *const u32,
        num_seeds: usize,
        seed_max_miss: i32,
        out_hits: *mut SeedHit,
        out_cap: usize,
    ) -> i64;
    fn tm_scan_pigeonhole_3x5_packed(
        seq: *const u8,
        read_len: usize,
        max_i: usize,
        lut_packed: *const u64,
        seed_ascii16: *const u8,
        seed_j_off: *const i32,
        seed_adapter_idx: *const u32,
        num_seeds: usize,
        seed_max_miss: i32,
        out_hits: *mut SeedHit,
        out_cap: usize,
    ) -> i64;
    fn tm_find_palindrome_hit(
        pack1: *const u64,
        len1: usize,
        pack2: *const u64,
        len2: usize,
        prefix_len: usize,
        start_count: i32,
        max_count: i32,
        max_bits: i32,
    ) -> i32;
    fn tm_find_palindrome_hit_ascii(
        p1: *const u8,
        plen1: usize,
        s1: *const u8,
        slen1: usize,
        p2: *const u8,
        plen2: usize,
        s2: *const u8,
        slen2: usize,
        start_count: i32,
        max_count: i32,
        seed_max_miss: i32,
    ) -> i32;
    fn tm_leading(
        seq: *const u8,
        qual: *const u8,
        len: usize,
        phred_offset: i32,
        min_qual: i32,
    ) -> usize;
    fn tm_trailing(
        seq: *const u8,
        qual: *const u8,
        len: usize,
        phred_offset: i32,
        min_qual: i32,
    ) -> usize;
    fn tm_avgqual_sum(seq: *const u8, qual: *const u8, len: usize, phred_offset: i32) -> i64;
    fn tm_compute_eff_qual_i16(
        seq: *const u8,
        qual: *const u8,
        len: usize,
        phred_offset: i32,
        out: *mut i16,
    );
    fn tm_sliding_window(
        seq: *const u8,
        qual: *const u8,
        len: usize,
        phred_offset: i32,
        win_len: i32,
        req_qual: f32,
    ) -> usize;
    fn tm_phred_shift(src: *const u8, dst: *mut u8, len: usize, delta: i32);
}

#[allow(dead_code)]
pub fn simd_level() -> i32 {
    unsafe { tm_simd_level() }
}

pub fn simd_name() -> &'static str {
    unsafe { CStr::from_ptr(tm_simd_name()).to_str().unwrap_or("scalar") }
}

#[inline]
pub fn pack_external(seq: &[u8], out: &mut Vec<u64>) {
    out.resize(seq.len(), 0);
    if !seq.is_empty() {
        unsafe {
            tm_pack_external(seq.as_ptr(), seq.len(), out.as_mut_ptr());
        }
    }
}

#[inline]
pub fn pack_palindrome(prefix: &[u8], seq: &[u8], reverse: bool, out: &mut Vec<u64>) {
    let total = prefix.len() + seq.len();
    if total < 16 {
        out.clear();
        return;
    }
    out.resize(total - 15, 0);
    unsafe {
        tm_pack_palindrome(
            prefix.as_ptr(),
            prefix.len(),
            seq.as_ptr(),
            seq.len(),
            if reverse { 1 } else { 0 },
            out.as_mut_ptr(),
        );
    }
}

pub struct SeedScan<'a> {
    pub adapt_pack: &'a [u64],
    pub fixed_mask: u64,
    pub stride: i32,
    pub max_bits: i32,
}

#[inline]
pub fn scan_seeds_masked(
    read_pack: &[u64],
    read_len: usize,
    max_i: usize,
    scan: SeedScan<'_>,
    out_offsets: &mut Vec<i32>,
) {
    out_offsets.clear();
    if max_i == 0 || scan.adapt_pack.is_empty() {
        return;
    }
    if out_offsets.capacity() < 256 {
        out_offsets.reserve(256);
    }
    let cap = out_offsets.capacity();
    let n = unsafe {
        tm_scan_seeds_masked(
            read_pack.as_ptr(),
            read_len,
            max_i,
            scan.adapt_pack.as_ptr(),
            scan.adapt_pack.len(),
            scan.fixed_mask,
            scan.stride,
            scan.max_bits,
            out_offsets.as_mut_ptr(),
            cap,
        )
    };
    if n <= cap {
        unsafe {
            out_offsets.set_len(n);
        }
    } else {
        out_offsets.reserve(n);
        let new_cap = out_offsets.capacity();
        let n2 = unsafe {
            tm_scan_seeds_masked(
                read_pack.as_ptr(),
                read_len,
                max_i,
                scan.adapt_pack.as_ptr(),
                scan.adapt_pack.len(),
                scan.fixed_mask,
                scan.stride,
                scan.max_bits,
                out_offsets.as_mut_ptr(),
                new_cap,
            )
        };
        unsafe {
            out_offsets.set_len(n2.min(new_cap));
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn scan_pigeonhole_3x5(
    seq: &[u8],
    max_i: usize,
    lut0: &[u64; 1024],
    lut1: &[u64; 1024],
    lut2: &[u64; 1024],
    seed_ascii16: &[u8],
    seed_j_off: &[i32],
    seed_adapter_idx: &[u32],
    seed_max_miss: i32,
    out_hits: &mut Vec<SeedHit>,
) -> Option<usize> {
    out_hits.clear();
    if max_i == 0 || seed_j_off.is_empty() {
        return Some(0);
    }
    if out_hits.capacity() < 256 {
        out_hits.reserve(256);
    }
    let cap = out_hits.capacity();
    let n = unsafe {
        tm_scan_pigeonhole_3x5(
            seq.as_ptr(),
            seq.len(),
            max_i,
            lut0.as_ptr(),
            lut1.as_ptr(),
            lut2.as_ptr(),
            seed_ascii16.as_ptr(),
            seed_j_off.as_ptr(),
            seed_adapter_idx.as_ptr(),
            seed_j_off.len(),
            seed_max_miss,
            out_hits.as_mut_ptr(),
            cap,
        )
    };
    if n < 0 {
        return None;
    }
    let n = n as usize;
    if n <= cap {
        unsafe {
            out_hits.set_len(n);
        }
    } else {
        out_hits.reserve(n);
        let new_cap = out_hits.capacity();
        let n2 = unsafe {
            tm_scan_pigeonhole_3x5(
                seq.as_ptr(),
                seq.len(),
                max_i,
                lut0.as_ptr(),
                lut1.as_ptr(),
                lut2.as_ptr(),
                seed_ascii16.as_ptr(),
                seed_j_off.as_ptr(),
                seed_adapter_idx.as_ptr(),
                seed_j_off.len(),
                seed_max_miss,
                out_hits.as_mut_ptr(),
                new_cap,
            )
        };
        if n2 < 0 {
            return None;
        }
        unsafe {
            out_hits.set_len((n2 as usize).min(new_cap));
        }
    }
    Some(out_hits.len())
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn scan_pigeonhole_3x5_packed(
    seq: &[u8],
    max_i: usize,
    lut_packed: &[u64; 1024],
    seed_ascii16: &[u8],
    seed_j_off: &[i32],
    seed_adapter_idx: &[u32],
    seed_max_miss: i32,
    out_hits: &mut Vec<SeedHit>,
) -> Option<usize> {
    out_hits.clear();
    if max_i == 0 || seed_j_off.is_empty() {
        return Some(0);
    }
    if out_hits.capacity() < 256 {
        out_hits.reserve(256);
    }
    let cap = out_hits.capacity();
    let n = unsafe {
        tm_scan_pigeonhole_3x5_packed(
            seq.as_ptr(),
            seq.len(),
            max_i,
            lut_packed.as_ptr(),
            seed_ascii16.as_ptr(),
            seed_j_off.as_ptr(),
            seed_adapter_idx.as_ptr(),
            seed_j_off.len(),
            seed_max_miss,
            out_hits.as_mut_ptr(),
            cap,
        )
    };
    if n < 0 {
        return None;
    }
    let n = n as usize;
    if n <= cap {
        unsafe {
            out_hits.set_len(n);
        }
    } else {
        out_hits.reserve(n);
        let new_cap = out_hits.capacity();
        let n2 = unsafe {
            tm_scan_pigeonhole_3x5_packed(
                seq.as_ptr(),
                seq.len(),
                max_i,
                lut_packed.as_ptr(),
                seed_ascii16.as_ptr(),
                seed_j_off.as_ptr(),
                seed_adapter_idx.as_ptr(),
                seed_j_off.len(),
                seed_max_miss,
                out_hits.as_mut_ptr(),
                new_cap,
            )
        };
        if n2 < 0 {
            return None;
        }
        unsafe {
            out_hits.set_len((n2 as usize).min(new_cap));
        }
    }
    Some(out_hits.len())
}

#[inline]
pub fn find_palindrome_hit(
    pack1: &[u64],
    pack2: &[u64],
    prefix_len: usize,
    start_count: i32,
    max_count: i32,
    max_bits: i32,
) -> i32 {
    unsafe {
        tm_find_palindrome_hit(
            pack1.as_ptr(),
            pack1.len(),
            pack2.as_ptr(),
            pack2.len(),
            prefix_len,
            start_count,
            max_count,
            max_bits,
        )
    }
}

#[inline]
pub fn find_palindrome_hit_ascii(
    p1: &[u8],
    s1: &[u8],
    p2: &[u8],
    s2: &[u8],
    start_count: i32,
    max_count: i32,
    seed_max_miss: i32,
) -> i32 {
    unsafe {
        tm_find_palindrome_hit_ascii(
            p1.as_ptr(),
            p1.len(),
            s1.as_ptr(),
            s1.len(),
            p2.as_ptr(),
            p2.len(),
            s2.as_ptr(),
            s2.len(),
            start_count,
            max_count,
            seed_max_miss,
        )
    }
}

#[inline]
pub fn leading(seq: &[u8], qual: &[u8], phred_offset: i32, min_qual: i32) -> usize {
    debug_assert_eq!(seq.len(), qual.len());
    unsafe { tm_leading(seq.as_ptr(), qual.as_ptr(), seq.len(), phred_offset, min_qual) }
}

#[inline]
pub fn trailing(seq: &[u8], qual: &[u8], phred_offset: i32, min_qual: i32) -> usize {
    debug_assert_eq!(seq.len(), qual.len());
    unsafe { tm_trailing(seq.as_ptr(), qual.as_ptr(), seq.len(), phred_offset, min_qual) }
}

#[inline]
pub fn avgqual_sum(seq: &[u8], qual: &[u8], phred_offset: i32) -> i64 {
    debug_assert_eq!(seq.len(), qual.len());
    unsafe { tm_avgqual_sum(seq.as_ptr(), qual.as_ptr(), seq.len(), phred_offset) }
}

#[inline]
pub fn compute_eff_qual_i16(seq: &[u8], qual: &[u8], phred_offset: i32, out: &mut Vec<i16>) {
    debug_assert_eq!(seq.len(), qual.len());
    out.resize(seq.len(), 0);
    if !seq.is_empty() {
        unsafe {
            tm_compute_eff_qual_i16(
                seq.as_ptr(),
                qual.as_ptr(),
                seq.len(),
                phred_offset,
                out.as_mut_ptr(),
            );
        }
    }
}

#[inline]
pub fn sliding_window(
    seq: &[u8],
    qual: &[u8],
    phred_offset: i32,
    win_len: i32,
    req_qual: f32,
) -> usize {
    debug_assert_eq!(seq.len(), qual.len());
    unsafe {
        tm_sliding_window(
            seq.as_ptr(),
            qual.as_ptr(),
            seq.len(),
            phred_offset,
            win_len,
            req_qual,
        )
    }
}

#[inline]
pub fn phred_shift_slice(src: &[u8], dst: &mut [u8], delta: i32) {
    debug_assert_eq!(src.len(), dst.len());
    if !src.is_empty() {
        unsafe {
            tm_phred_shift(src.as_ptr(), dst.as_mut_ptr(), src.len(), delta);
        }
    }
}

#[inline]
pub fn phred_shift_in_place(buf: &mut [u8], delta: i32) {
    if !buf.is_empty() {
        unsafe {
            tm_phred_shift(buf.as_ptr(), buf.as_mut_ptr(), buf.len(), delta);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    extern "C" {
        fn tm_pack_external_scalar(seq: *const u8, len: usize, out: *mut u64);
        fn tm_pack_palindrome_scalar(
            prefix: *const u8,
            plen: usize,
            seq: *const u8,
            slen: usize,
            reverse: i32,
            out: *mut u64,
        );
        fn tm_scan_seeds_masked_scalar(
            read_pack: *const u64,
            read_len: usize,
            max_i: usize,
            adapt_pack: *const u64,
            num_seeds: usize,
            fixed_mask: u64,
            stride: i32,
            max_bits: i32,
            out_offsets: *mut i32,
            out_cap: usize,
        ) -> usize;
        fn tm_scan_pigeonhole_3x5_scalar(
            seq: *const u8,
            read_len: usize,
            max_i: usize,
            lut0: *const u64,
            lut1: *const u64,
            lut2: *const u64,
            seed_ascii16: *const u8,
            seed_j_off: *const i32,
            seed_adapter_idx: *const u32,
            num_seeds: usize,
            seed_max_miss: i32,
            out_hits: *mut SeedHit,
            out_cap: usize,
        ) -> i64;
        fn tm_scan_pigeonhole_3x5_packed_scalar(
            seq: *const u8,
            read_len: usize,
            max_i: usize,
            lut_packed: *const u64,
            seed_ascii16: *const u8,
            seed_j_off: *const i32,
            seed_adapter_idx: *const u32,
            num_seeds: usize,
            seed_max_miss: i32,
            out_hits: *mut SeedHit,
            out_cap: usize,
        ) -> i64;
        fn tm_find_palindrome_hit_scalar(
            pack1: *const u64,
            len1: usize,
            pack2: *const u64,
            len2: usize,
            prefix_len: usize,
            start_count: i32,
            max_count: i32,
            max_bits: i32,
        ) -> i32;
        fn tm_leading_scalar(
            seq: *const u8,
            qual: *const u8,
            len: usize,
            phred_offset: i32,
            min_qual: i32,
        ) -> usize;
        fn tm_trailing_scalar(
            seq: *const u8,
            qual: *const u8,
            len: usize,
            phred_offset: i32,
            min_qual: i32,
        ) -> usize;
        fn tm_avgqual_sum_scalar(
            seq: *const u8,
            qual: *const u8,
            len: usize,
            phred_offset: i32,
        ) -> i64;
        fn tm_compute_eff_qual_i16_scalar(
            seq: *const u8,
            qual: *const u8,
            len: usize,
            phred_offset: i32,
            out: *mut i16,
        );
        fn tm_sliding_window_scalar(
            seq: *const u8,
            qual: *const u8,
            len: usize,
            phred_offset: i32,
            win_len: i32,
            req_qual: f32,
        ) -> usize;
        fn tm_phred_shift_scalar(src: *const u8, dst: *mut u8, len: usize, delta: i32);
    }

    fn lcg(state: &mut u64) -> u64 {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *state
    }

    #[test]
    fn simd_matches_scalar_all_kernels() {
        let mut st = 0x1234_5678_9abc_def0u64;
        let bases = b"ACGTN";
        let acgt = b"ACGT";

        for &len in &[0usize, 1, 4, 15, 16, 17, 31, 32, 33, 63, 64, 65, 150, 300, 1050] {
            let seq: Vec<u8> = (0..len)
                .map(|_| bases[(lcg(&mut st) as usize) % bases.len()])
                .collect();
            let qual: Vec<u8> = (0..len)
                .map(|_| 33 + ((lcg(&mut st) as u8) % 42))
                .collect();

            // pack_external
            let mut p_simd = Vec::new();
            pack_external(&seq, &mut p_simd);
            let mut p_scal = vec![0u64; len];
            if len > 0 {
                unsafe { tm_pack_external_scalar(seq.as_ptr(), len, p_scal.as_mut_ptr()); }
            }
            assert_eq!(p_simd, p_scal, "pack_external mismatch at len={}", len);

            // pack_palindrome
            let prefix = b"TACACTCTTTCCCTACACGACGCTCTTCCGATCT";
            for &rev in &[false, true] {
                let mut pp_simd = Vec::new();
                pack_palindrome(prefix, &seq, rev, &mut pp_simd);
                let mut pp_scal = if prefix.len() + len >= 16 {
                    vec![0u64; prefix.len() + len - 15]
                } else {
                    Vec::new()
                };
                if !pp_scal.is_empty() {
                    unsafe {
                        tm_pack_palindrome_scalar(
                            prefix.as_ptr(),
                            prefix.len(),
                            seq.as_ptr(),
                            len,
                            if rev { 1 } else { 0 },
                            pp_scal.as_mut_ptr(),
                        );
                    }
                }
                assert_eq!(pp_simd, pp_scal, "pack_palindrome mismatch rev={} len={}", rev, len);
            }

            // leading, trailing, avgqual, eff_qual, sliding_window, phred_shift
            for &min_q in &[-5, 0, 3, 15, 30, 50] {
                assert_eq!(
                    leading(&seq, &qual, 33, min_q),
                    unsafe { tm_leading_scalar(seq.as_ptr(), qual.as_ptr(), len, 33, min_q) },
                    "leading mismatch len={} min_q={}", len, min_q
                );
                assert_eq!(
                    trailing(&seq, &qual, 33, min_q),
                    unsafe { tm_trailing_scalar(seq.as_ptr(), qual.as_ptr(), len, 33, min_q) },
                    "trailing mismatch len={} min_q={}", len, min_q
                );
            }

            assert_eq!(
                avgqual_sum(&seq, &qual, 33),
                unsafe { tm_avgqual_sum_scalar(seq.as_ptr(), qual.as_ptr(), len, 33) }
            );

            let mut eq_simd = Vec::new();
            compute_eff_qual_i16(&seq, &qual, 33, &mut eq_simd);
            let mut eq_scal = vec![0i16; len];
            if len > 0 {
                unsafe {
                    tm_compute_eff_qual_i16_scalar(
                        seq.as_ptr(),
                        qual.as_ptr(),
                        len,
                        33,
                        eq_scal.as_mut_ptr(),
                    );
                }
            }
            assert_eq!(eq_simd, eq_scal);

            for &(w, rq) in &[(4, 15.0f32), (4, 20.5f32), (5, 18.25f32), (1, 10.0f32)] {
                assert_eq!(
                    sliding_window(&seq, &qual, 33, w, rq),
                    unsafe { tm_sliding_window_scalar(seq.as_ptr(), qual.as_ptr(), len, 33, w, rq) },
                    "sliding_window mismatch len={} w={} rq={}", len, w, rq
                );
            }

            let mut sh_simd = vec![0u8; len];
            let mut sh_scal = vec![0u8; len];
            phred_shift_slice(&qual, &mut sh_simd, 31);
            if len > 0 {
                unsafe { tm_phred_shift_scalar(qual.as_ptr(), sh_scal.as_mut_ptr(), len, 31); }
            }
            assert_eq!(sh_simd, sh_scal);

            // scan_seeds_masked & scan_pigeonhole_3x5 on clean ACGT
            if len >= 20 {
                let clean: Vec<u8> = (0..len)
                    .map(|_| acgt[(lcg(&mut st) as usize) % 4])
                    .collect();
                let mut rp = Vec::new();
                pack_external(&clean, &mut rp);
                let adapt_seeds = [rp[5], rp[len - 16] ^ 0x30];
                let mut o_simd = Vec::new();
                scan_seeds_masked(
                    &rp,
                    len,
                    len - 15,
                    SeedScan {
                        adapt_pack: &adapt_seeds,
                        fixed_mask: u64::MAX,
                        stride: 4,
                        max_bits: 4,
                    },
                    &mut o_simd,
                );
                let mut o_scal = vec![0i32; 2048];
                let n_scal = unsafe {
                    tm_scan_seeds_masked_scalar(
                        rp.as_ptr(),
                        len,
                        len - 15,
                        adapt_seeds.as_ptr(),
                        adapt_seeds.len(),
                        u64::MAX,
                        4,
                        4,
                        o_scal.as_mut_ptr(),
                        o_scal.len(),
                    )
                };
                o_scal.truncate(n_scal);
                assert_eq!(o_simd, o_scal, "scan_seeds_masked mismatch len={}", len);

                // Pigeonhole 3x5 scalar vs SIMD
                let s16 = &clean[5..21];
                let enc5 = |x: &[u8]| -> usize {
                    x.iter().fold(0usize, |acc, &b| {
                        (acc << 2)
                            | match b {
                                b'A' => 0,
                                b'C' => 1,
                                b'G' => 2,
                                _ => 3,
                            }
                    })
                };
                let mut lut0 = [0u64; 1024];
                let mut lut1 = [0u64; 1024];
                let mut lut2 = [0u64; 1024];
                lut0[enc5(&s16[0..5])] |= 1;
                lut1[enc5(&s16[5..10])] |= 1;
                lut2[enc5(&s16[10..15])] |= 1;
                let mut h_simd = Vec::new();
                let r_simd = scan_pigeonhole_3x5(
                    &clean,
                    len - 11,
                    &lut0,
                    &lut1,
                    &lut2,
                    s16,
                    &[0],
                    &[0],
                    2,
                    &mut h_simd,
                );
                let mut h_scal = vec![SeedHit { offset: 0, adapter_idx: 0 }; 256];
                let n_p_scal = unsafe {
                    tm_scan_pigeonhole_3x5_scalar(
                        clean.as_ptr(),
                        len,
                        len - 11,
                        lut0.as_ptr(),
                        lut1.as_ptr(),
                        lut2.as_ptr(),
                        s16.as_ptr(),
                        [0i32].as_ptr(),
                        [0u32].as_ptr(),
                        1,
                        2,
                        h_scal.as_mut_ptr(),
                        h_scal.len(),
                    )
                };
                if len <= 1024 {
                    assert_eq!(r_simd, Some(n_p_scal as usize));
                    assert_eq!(&h_simd[..], &h_scal[..n_p_scal as usize]);
                } else {
                    assert_eq!(r_simd, None);
                    assert_eq!(n_p_scal, -1);
                }

                // Packed single-table 3x5-mer scalar vs SIMD vs reference
                let enc5_fast = |x: &[u8]| -> usize {
                    x.iter()
                        .enumerate()
                        .fold(0usize, |acc, (idx, &b)| acc | ((((b >> 1) & 3) as usize) << (idx * 2)))
                };
                let mut lut_p = [0u64; 1024];
                lut_p[enc5_fast(&s16[0..5])] |= 1u64;
                lut_p[enc5_fast(&s16[5..10])] |= 1u64 << 21;
                lut_p[enc5_fast(&s16[10..15])] |= 1u64 << 42;
                let mut hp_simd = Vec::new();
                let rp_simd = scan_pigeonhole_3x5_packed(
                    &clean,
                    len - 11,
                    &lut_p,
                    s16,
                    &[0],
                    &[0],
                    2,
                    &mut hp_simd,
                );
                let mut hp_scal = vec![SeedHit { offset: 0, adapter_idx: 0 }; 2048];
                let np_scal = unsafe {
                    tm_scan_pigeonhole_3x5_packed_scalar(
                        clean.as_ptr(),
                        len,
                        len - 11,
                        lut_p.as_ptr(),
                        s16.as_ptr(),
                        [0i32].as_ptr(),
                        [0u32].as_ptr(),
                        1,
                        2,
                        hp_scal.as_mut_ptr(),
                        hp_scal.len(),
                    )
                };
                assert_eq!(rp_simd, Some(np_scal as usize));
                hp_simd.sort_unstable();
                hp_simd.dedup();
                hp_scal.truncate(np_scal as usize);
                hp_scal.sort_unstable();
                hp_scal.dedup();
                assert_eq!(hp_simd, hp_scal, "packed pigeonhole scalar vs simd mismatch len={}", len);
                if len <= 1024 {
                    let mut href = h_scal[..n_p_scal as usize].to_vec();
                    href.sort_unstable();
                    href.dedup();
                    assert_eq!(hp_simd, href, "packed pigeonhole vs 3-table mismatch len={}", len);
                }
            }
        }

        // Palindrome hit scanner scalar vs SIMD
        let p1 = b"TACACTCTTTCCCTACACGACGCTCTTCCGATCT";
        let p2 = b"GTGACTGGAGTTCAGACGTGTGCTCTTCCGATCT";
        let r1: Vec<u8> = (0..150).map(|_| acgt[(lcg(&mut st) as usize) % 4]).collect();
        let r2: Vec<u8> = (0..150).map(|_| acgt[(lcg(&mut st) as usize) % 4]).collect();
        let mut pk1 = Vec::new();
        let mut pk2 = Vec::new();
        pack_palindrome(p1, &r1, false, &mut pk1);
        pack_palindrome(p2, &r2, true, &mut pk2);
        // Inject a matching 16-mer at several offsets
        for &target_test in &[18usize, 19, 25, 40, 80] {
            let mut pk2_mod = pk2.clone();
            pk2_mod[target_test] = pk1[p1.len() + (target_test - 18)];
            for start_c in 18..90 {
                let a = find_palindrome_hit(&pk1, &pk2_mod, p1.len(), start_c, 160, 4);
                let b = unsafe {
                    tm_find_palindrome_hit_scalar(
                        pk1.as_ptr(),
                        pk1.len(),
                        pk2_mod.as_ptr(),
                        pk2_mod.len(),
                        p1.len(),
                        start_c,
                        160,
                        4,
                    )
                };
                assert_eq!(a, b, "palindrome hit mismatch at target={} start={}", target_test, start_c);
            }
        }

        // ASCII palindrome scanner must match packed 4-bit popcnt scanner on clean ACGT pairs
        for start_c in 18..90 {
            let a = find_palindrome_hit_ascii(p1, &r1, p2, &r2, start_c, 160, 2);
            let b = find_palindrome_hit(&pk1, &pk2, p1.len(), start_c, 160, 4);
            assert_eq!(a, b, "ascii palindrome mismatch at start={}", start_c);
        }
        // Inject a read-through palindrome hit (r2 = rc(r1[..50]))
        let comp = |b: u8| match b { b'A' => b'T', b'T' => b'A', b'C' => b'G', _ => b'C' };
        let r2_pal: Vec<u8> = r1[..50].iter().rev().map(|&b| comp(b)).chain(r2[50..].iter().copied()).collect();
        let mut pk2_pal = Vec::new();
        pack_palindrome(p2, &r2_pal, true, &mut pk2_pal);
        for start_c in 18..90 {
            let a = find_palindrome_hit_ascii(p1, &r1, p2, &r2_pal, start_c, 160, 2);
            let b = find_palindrome_hit(&pk1, &pk2_pal, p1.len(), start_c, 160, 4);
            assert_eq!(a, b, "ascii palindrome hit mismatch at start={}", start_c);
        }
    }

    #[test]
    fn trailing_v032_index0_quirk() {
        let seq = b"ACGT";
        let qual = b"I!!!"; // q = [40, 0, 0, 0]
        assert_eq!(trailing(seq, qual, 33, 3), 0);
        let qual2 = b"II!!"; // q = [40, 40, 0, 0]
        assert_eq!(trailing(seq, qual2, 33, 3), 2);
    }
}

