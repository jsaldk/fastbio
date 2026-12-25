//! 2-bit DNA k-mer encoding/decoding (`A=0, C=1, G=2, T=3`) for both `k <= 31` (`u64`)
//! and `32 <= k <= 64` (`u128`), plus fast 4-base LUT decoding, 2-digit ASCII formatting,
//! and single-pass-histogram SoA LSD radix sort with reusable scratch buffers.

/// 4-base lookup table: each byte `0..256` encodes 4 DNA bases (MSB-first 2-bit pairs).
pub const QUAD_LUT: [[u8; 4]; 256] = {
    const BASES: [u8; 4] = [b'A', b'C', b'G', b'T'];
    let mut lut = [[0u8; 4]; 256];
    let mut i = 0usize;
    while i < 256 {
        lut[i] = [
            BASES[(i >> 6) & 3],
            BASES[(i >> 4) & 3],
            BASES[(i >> 2) & 3],
            BASES[i & 3],
        ];
        i += 1;
    }
    lut
};

/// 2-digit decimal lookup table for fast integer formatting (2 digits per division).
const DIGITS2: [u8; 200] = {
    let mut lut = [0u8; 200];
    let mut i = 0usize;
    while i < 100 {
        lut[i * 2] = b'0' + (i / 10) as u8;
        lut[i * 2 + 1] = b'0' + (i % 10) as u8;
        i += 1;
    }
    lut
};

#[inline(always)]
pub fn base_to_bits(b: u8) -> Option<u8> {
    match b {
        b'A' | b'a' => Some(0),
        b'C' | b'c' => Some(1),
        b'G' | b'g' => Some(2),
        b'T' | b't' => Some(3),
        _ => None,
    }
}

#[inline(always)]
pub fn bits_to_base(bits: u64) -> u8 {
    match bits & 3 {
        0 => b'A',
        1 => b'C',
        2 => b'G',
        _ => b'T',
    }
}

/// Fast 4-bases-at-a-time decode of a `u64` k-mer (`1 <= k <= 32`) into `buf[..k]`.
#[inline(always)]
pub fn decode_kmer_u64(kmer: u64, k: usize, buf: &mut [u8]) {
    debug_assert!(k <= 32 && buf.len() >= k);
    let mut rem = k;
    let mut out_pos = 0usize;
    while rem >= 4 {
        rem -= 4;
        let byte = ((kmer >> (rem * 2)) & 0xFF) as usize;
        buf[out_pos..out_pos + 4].copy_from_slice(&QUAD_LUT[byte]);
        out_pos += 4;
    }
    while rem > 0 {
        rem -= 1;
        buf[out_pos] = bits_to_base(kmer >> (rem * 2));
        out_pos += 1;
    }
}

/// Fast 4-bases-at-a-time decode of a `u128` k-mer (`1 <= k <= 64`) into `buf[..k]`.
#[inline(always)]
pub fn decode_kmer_u128(kmer: u128, k: usize, buf: &mut [u8]) {
    debug_assert!(k <= 64 && buf.len() >= k);
    let mut rem = k;
    let mut out_pos = 0usize;
    while rem >= 4 {
        rem -= 4;
        let byte = ((kmer >> (rem * 2)) & 0xFF) as usize;
        buf[out_pos..out_pos + 4].copy_from_slice(&QUAD_LUT[byte]);
        out_pos += 4;
    }
    while rem > 0 {
        rem -= 1;
        buf[out_pos] = bits_to_base((kmer >> (rem * 2)) as u64);
        out_pos += 1;
    }
}

/// Fast 2-digits-at-a-time decimal integer formatting into `out`.
#[inline(always)]
pub fn write_u64_ascii(mut v: u64, out: &mut Vec<u8>) {
    if v < 10 {
        out.push(b'0' + v as u8);
        return;
    }
    if v < 100 {
        let i = (v as usize) * 2;
        out.push(DIGITS2[i]);
        out.push(DIGITS2[i + 1]);
        return;
    }
    let mut tmp = [0u8; 20];
    let mut idx = 20usize;
    while v >= 100 {
        let r = ((v % 100) as usize) * 2;
        v /= 100;
        idx -= 2;
        tmp[idx] = DIGITS2[r];
        tmp[idx + 1] = DIGITS2[r + 1];
    }
    if v < 10 {
        idx -= 1;
        tmp[idx] = b'0' + v as u8;
    } else {
        let r = (v as usize) * 2;
        idx -= 2;
        tmp[idx] = DIGITS2[r];
        tmp[idx + 1] = DIGITS2[r + 1];
    }
    out.extend_from_slice(&tmp[idx..]);
}

/// Reusable per-worker scratch buffers for SoA LSD radix sort.
#[derive(Default)]
pub struct RadixScratchU64U32 {
    keys: Vec<u64>,
    counts: Vec<u32>,
}

#[derive(Default)]
pub struct RadixScratchU64U64 {
    keys: Vec<u64>,
    counts: Vec<u64>,
}

#[derive(Default)]
pub struct RadixScratchU128U32 {
    keys: Vec<u128>,
    counts: Vec<u32>,
}

#[derive(Default)]
pub struct RadixScratchU128U64 {
    keys: Vec<u128>,
    counts: Vec<u64>,
}

#[inline(always)]
fn prefix_sums(hist: &[usize; 256]) -> [usize; 256] {
    let mut off = [0usize; 256];
    let mut sum = 0usize;
    for b in 0..256 {
        off[b] = sum;
        sum += hist[b];
    }
    off
}

/// Fast SoA LSD 8-bit radix sort of `(keys, counts)` using hoisted `scratch` and single-pass histograms.
pub fn radix_sort_soa_u64_u32_with_scratch(
    keys: &mut Vec<u64>,
    counts: &mut Vec<u32>,
    bits: u32,
    scratch: &mut RadixScratchU64U32,
) {
    let n = keys.len();
    debug_assert_eq!(n, counts.len());
    if n <= 1 {
        return;
    }
    if n <= 256 {
        let mut pairs: Vec<(u64, u32)> = keys
            .iter()
            .copied()
            .zip(counts.iter().copied())
            .collect();
        pairs.sort_unstable_by_key(|&(k, _)| k);
        for (i, (k, c)) in pairs.into_iter().enumerate() {
            keys[i] = k;
            counts[i] = c;
        }
        return;
    }
    let passes = bits.div_ceil(8).clamp(1, 8) as usize;
    let mut hists = [[0usize; 256]; 8];
    for &k in keys.iter() {
        for (p, h) in hists.iter_mut().enumerate().take(passes) {
            h[((k >> (p * 8)) & 0xFF) as usize] += 1;
        }
    }

    scratch.keys.clear();
    scratch.keys.reserve(n);
    scratch.counts.clear();
    scratch.counts.reserve(n);
    unsafe {
        scratch.keys.set_len(n);
        scratch.counts.set_len(n);
    }

    let mut src_is_orig = true;
    for (pass, hist) in hists.iter().enumerate().take(passes) {
        if hist.iter().any(|&c| c == n) {
            continue;
        }
        let shift = pass * 8;
        let mut off = prefix_sums(hist);
        if src_is_orig {
            for i in 0..n {
                let k = unsafe { *keys.get_unchecked(i) };
                let c = unsafe { *counts.get_unchecked(i) };
                let b = ((k >> shift) & 0xFF) as usize;
                let d = off[b];
                off[b] = d + 1;
                unsafe {
                    *scratch.keys.get_unchecked_mut(d) = k;
                    *scratch.counts.get_unchecked_mut(d) = c;
                }
            }
        } else {
            for i in 0..n {
                let k = unsafe { *scratch.keys.get_unchecked(i) };
                let c = unsafe { *scratch.counts.get_unchecked(i) };
                let b = ((k >> shift) & 0xFF) as usize;
                let d = off[b];
                off[b] = d + 1;
                unsafe {
                    *keys.get_unchecked_mut(d) = k;
                    *counts.get_unchecked_mut(d) = c;
                }
            }
        }
        src_is_orig = !src_is_orig;
    }

    if !src_is_orig {
        std::mem::swap(keys, &mut scratch.keys);
        std::mem::swap(counts, &mut scratch.counts);
    }
}

/// Fast SoA LSD 8-bit radix sort of `(keys: Vec<u64>, counts: Vec<u32>)` by ascending key.
pub fn radix_sort_soa_u64_u32(keys: &mut Vec<u64>, counts: &mut Vec<u32>, bits: u32) {
    let mut scratch = RadixScratchU64U32::default();
    radix_sort_soa_u64_u32_with_scratch(keys, counts, bits, &mut scratch);
}

/// Fast SoA LSD 8-bit radix sort of `(keys, counts: u64)` with hoisted scratch.
pub fn radix_sort_soa_u64_u64_with_scratch(
    keys: &mut Vec<u64>,
    counts: &mut Vec<u64>,
    bits: u32,
    scratch: &mut RadixScratchU64U64,
) {
    let n = keys.len();
    debug_assert_eq!(n, counts.len());
    if n <= 1 {
        return;
    }
    if n <= 256 {
        let mut pairs: Vec<(u64, u64)> = keys
            .iter()
            .copied()
            .zip(counts.iter().copied())
            .collect();
        pairs.sort_unstable_by_key(|&(k, _)| k);
        for (i, (k, c)) in pairs.into_iter().enumerate() {
            keys[i] = k;
            counts[i] = c;
        }
        return;
    }
    let passes = bits.div_ceil(8).clamp(1, 8) as usize;
    let mut hists = [[0usize; 256]; 8];
    for &k in keys.iter() {
        for (p, h) in hists.iter_mut().enumerate().take(passes) {
            h[((k >> (p * 8)) & 0xFF) as usize] += 1;
        }
    }

    scratch.keys.clear();
    scratch.keys.reserve(n);
    scratch.counts.clear();
    scratch.counts.reserve(n);
    unsafe {
        scratch.keys.set_len(n);
        scratch.counts.set_len(n);
    }

    let mut src_is_orig = true;
    for (pass, hist) in hists.iter().enumerate().take(passes) {
        if hist.iter().any(|&c| c == n) {
            continue;
        }
        let shift = pass * 8;
        let mut off = prefix_sums(hist);
        if src_is_orig {
            for i in 0..n {
                let k = unsafe { *keys.get_unchecked(i) };
                let c = unsafe { *counts.get_unchecked(i) };
                let b = ((k >> shift) & 0xFF) as usize;
                let d = off[b];
                off[b] = d + 1;
                unsafe {
                    *scratch.keys.get_unchecked_mut(d) = k;
                    *scratch.counts.get_unchecked_mut(d) = c;
                }
            }
        } else {
            for i in 0..n {
                let k = unsafe { *scratch.keys.get_unchecked(i) };
                let c = unsafe { *scratch.counts.get_unchecked(i) };
                let b = ((k >> shift) & 0xFF) as usize;
                let d = off[b];
                off[b] = d + 1;
                unsafe {
                    *keys.get_unchecked_mut(d) = k;
                    *counts.get_unchecked_mut(d) = c;
                }
            }
        }
        src_is_orig = !src_is_orig;
    }

    if !src_is_orig {
        std::mem::swap(keys, &mut scratch.keys);
        std::mem::swap(counts, &mut scratch.counts);
    }
}

/// Fast SoA LSD 8-bit radix sort of `(keys: Vec<u64>, counts: Vec<u64>)`.
pub fn radix_sort_soa_u64_u64(keys: &mut Vec<u64>, counts: &mut Vec<u64>, bits: u32) {
    let mut scratch = RadixScratchU64U64::default();
    radix_sort_soa_u64_u64_with_scratch(keys, counts, bits, &mut scratch);
}

/// Fast SoA LSD 8-bit radix sort of `(keys: u128, counts: u32)` with hoisted scratch.
pub fn radix_sort_soa_u128_u32_with_scratch(
    keys: &mut Vec<u128>,
    counts: &mut Vec<u32>,
    bits: u32,
    scratch: &mut RadixScratchU128U32,
) {
    let n = keys.len();
    debug_assert_eq!(n, counts.len());
    if n <= 1 {
        return;
    }
    if n <= 256 {
        let mut pairs: Vec<(u128, u32)> = keys
            .iter()
            .copied()
            .zip(counts.iter().copied())
            .collect();
        pairs.sort_unstable_by_key(|&(k, _)| k);
        for (i, (k, c)) in pairs.into_iter().enumerate() {
            keys[i] = k;
            counts[i] = c;
        }
        return;
    }
    let passes = bits.div_ceil(8).clamp(1, 16) as usize;
    let mut hists = [[0usize; 256]; 16];
    for &k in keys.iter() {
        for (p, h) in hists.iter_mut().enumerate().take(passes) {
            h[((k >> (p * 8)) & 0xFF) as usize] += 1;
        }
    }

    scratch.keys.clear();
    scratch.keys.reserve(n);
    scratch.counts.clear();
    scratch.counts.reserve(n);
    unsafe {
        scratch.keys.set_len(n);
        scratch.counts.set_len(n);
    }

    let mut src_is_orig = true;
    for (pass, hist) in hists.iter().enumerate().take(passes) {
        if hist.iter().any(|&c| c == n) {
            continue;
        }
        let shift = pass * 8;
        let mut off = prefix_sums(hist);
        if src_is_orig {
            for i in 0..n {
                let k = unsafe { *keys.get_unchecked(i) };
                let c = unsafe { *counts.get_unchecked(i) };
                let b = ((k >> shift) & 0xFF) as usize;
                let d = off[b];
                off[b] = d + 1;
                unsafe {
                    *scratch.keys.get_unchecked_mut(d) = k;
                    *scratch.counts.get_unchecked_mut(d) = c;
                }
            }
        } else {
            for i in 0..n {
                let k = unsafe { *scratch.keys.get_unchecked(i) };
                let c = unsafe { *scratch.counts.get_unchecked(i) };
                let b = ((k >> shift) & 0xFF) as usize;
                let d = off[b];
                off[b] = d + 1;
                unsafe {
                    *keys.get_unchecked_mut(d) = k;
                    *counts.get_unchecked_mut(d) = c;
                }
            }
        }
        src_is_orig = !src_is_orig;
    }

    if !src_is_orig {
        std::mem::swap(keys, &mut scratch.keys);
        std::mem::swap(counts, &mut scratch.counts);
    }
}

/// Fast SoA LSD 8-bit radix sort of `(keys: Vec<u128>, counts: Vec<u32>)`.
pub fn radix_sort_soa_u128_u32(keys: &mut Vec<u128>, counts: &mut Vec<u32>, bits: u32) {
    let mut scratch = RadixScratchU128U32::default();
    radix_sort_soa_u128_u32_with_scratch(keys, counts, bits, &mut scratch);
}

/// Fast SoA LSD 8-bit radix sort of `(keys: u128, counts: u64)` with hoisted scratch.
pub fn radix_sort_soa_u128_u64_with_scratch(
    keys: &mut Vec<u128>,
    counts: &mut Vec<u64>,
    bits: u32,
    scratch: &mut RadixScratchU128U64,
) {
    let n = keys.len();
    debug_assert_eq!(n, counts.len());
    if n <= 1 {
        return;
    }
    if n <= 256 {
        let mut pairs: Vec<(u128, u64)> = keys
            .iter()
            .copied()
            .zip(counts.iter().copied())
            .collect();
        pairs.sort_unstable_by_key(|&(k, _)| k);
        for (i, (k, c)) in pairs.into_iter().enumerate() {
            keys[i] = k;
            counts[i] = c;
        }
        return;
    }
    let passes = bits.div_ceil(8).clamp(1, 16) as usize;
    let mut hists = [[0usize; 256]; 16];
    for &k in keys.iter() {
        for (p, h) in hists.iter_mut().enumerate().take(passes) {
            h[((k >> (p * 8)) & 0xFF) as usize] += 1;
        }
    }

    scratch.keys.clear();
    scratch.keys.reserve(n);
    scratch.counts.clear();
    scratch.counts.reserve(n);
    unsafe {
        scratch.keys.set_len(n);
        scratch.counts.set_len(n);
    }

    let mut src_is_orig = true;
    for (pass, hist) in hists.iter().enumerate().take(passes) {
        if hist.iter().any(|&c| c == n) {
            continue;
        }
        let shift = pass * 8;
        let mut off = prefix_sums(hist);
        if src_is_orig {
            for i in 0..n {
                let k = unsafe { *keys.get_unchecked(i) };
                let c = unsafe { *counts.get_unchecked(i) };
                let b = ((k >> shift) & 0xFF) as usize;
                let d = off[b];
                off[b] = d + 1;
                unsafe {
                    *scratch.keys.get_unchecked_mut(d) = k;
                    *scratch.counts.get_unchecked_mut(d) = c;
                }
            }
        } else {
            for i in 0..n {
                let k = unsafe { *scratch.keys.get_unchecked(i) };
                let c = unsafe { *scratch.counts.get_unchecked(i) };
                let b = ((k >> shift) & 0xFF) as usize;
                let d = off[b];
                off[b] = d + 1;
                unsafe {
                    *keys.get_unchecked_mut(d) = k;
                    *counts.get_unchecked_mut(d) = c;
                }
            }
        }
        src_is_orig = !src_is_orig;
    }

    if !src_is_orig {
        std::mem::swap(keys, &mut scratch.keys);
        std::mem::swap(counts, &mut scratch.counts);
    }
}

/// Fast SoA LSD 8-bit radix sort of `(keys: Vec<u128>, counts: Vec<u64>)`.
pub fn radix_sort_soa_u128_u64(keys: &mut Vec<u128>, counts: &mut Vec<u64>, bits: u32) {
    let mut scratch = RadixScratchU128U64::default();
    radix_sort_soa_u128_u64_with_scratch(keys, counts, bits, &mut scratch);
}

/// Rolling 2-bit k-mer extractor state for wide k-mers (`32 <= k <= 64`).
#[derive(Clone, Copy, Debug, Default)]
pub struct WideKmerState {
    pub fwd: u128,
    pub rev: u128,
    pub run: u32,
}

impl WideKmerState {
    #[inline]
    pub fn reset(&mut self) {
        self.fwd = 0;
        self.rev = 0;
        self.run = 0;
    }

    pub fn extract(&mut self, seq: &[u8], k: usize, canonical: bool, out: &mut Vec<u128>) -> usize {
        out.clear();
        let mask: u128 = if k == 64 {
            u128::MAX
        } else {
            (1u128 << (2 * k)) - 1
        };
        let rev_shift = (2 * (k - 1)) as u32;
        let uk = k as u32;
        let mut fwd = self.fwd;
        let mut rev = self.rev;
        let mut run = self.run;

        if canonical {
            for &b in seq {
                let c = match base_to_bits(b) {
                    Some(v) => v as u128,
                    None => {
                        run = 0;
                        fwd = 0;
                        rev = 0;
                        continue;
                    }
                };
                fwd = ((fwd << 2) | c) & mask;
                rev = (rev >> 2) | ((c ^ 3) << rev_shift);
                run += 1;
                if run >= uk {
                    out.push(if fwd < rev { fwd } else { rev });
                }
            }
        } else {
            for &b in seq {
                let c = match base_to_bits(b) {
                    Some(v) => v as u128,
                    None => {
                        run = 0;
                        fwd = 0;
                        continue;
                    }
                };
                fwd = ((fwd << 2) | c) & mask;
                run += 1;
                if run >= uk {
                    out.push(fwd);
                }
            }
        }

        self.fwd = fwd;
        self.rev = rev;
        self.run = run;
        out.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_u64_and_u128_roundtrip() {
        let s = b"ACGTACGTACGTACGTACGTACGTA";
        let mut v = 0u64;
        for &b in s {
            v = (v << 2) | (base_to_bits(b).unwrap() as u64);
        }
        let mut buf = [0u8; 25];
        decode_kmer_u64(v, 25, &mut buf);
        assert_eq!(&buf, s);

        let s35 = b"ACGTACGTACGTACGTACGTACGTACGTACGTACG";
        let mut v128 = 0u128;
        for &b in s35 {
            v128 = (v128 << 2) | (base_to_bits(b).unwrap() as u128);
        }
        let mut buf35 = [0u8; 35];
        decode_kmer_u128(v128, 35, &mut buf35);
        assert_eq!(&buf35, s35);
    }

    #[test]
    fn write_u64_ascii_roundtrip() {
        let mut buf = Vec::new();
        for v in [0u64, 1, 9, 10, 42, 99, 100, 255, 1000, 1234567890, u64::MAX] {
            buf.clear();
            write_u64_ascii(v, &mut buf);
            assert_eq!(std::str::from_utf8(&buf).unwrap(), v.to_string());
        }
    }

    #[test]
    fn radix_sort_u64_matches_std() {
        let mut keys: Vec<u64> = (0..4000u64)
            .map(|i| i.wrapping_mul(0x9E37_79B9_7F4A_7C15) & ((1u64 << 50) - 1))
            .collect();
        let mut counts: Vec<u32> = (0..4000u32).map(|i| i + 1).collect();
        let mut exp: Vec<(u64, u32)> = keys.iter().copied().zip(counts.iter().copied()).collect();
        exp.sort_unstable_by_key(|&(k, _)| k);
        radix_sort_soa_u64_u32(&mut keys, &mut counts, 50);
        let got: Vec<(u64, u32)> = keys.into_iter().zip(counts).collect();
        assert_eq!(got, exp);
    }
}
