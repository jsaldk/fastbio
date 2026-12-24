//! 2-bit DNA k-mer encoding/decoding (`A=0, C=1, G=2, T=3`) for both `k <= 31` (`u64`)
//! and `32 <= k <= 64` (`u128`), plus fast 4-base LUT decoding and SoA LSD radix sort.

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
        let q = QUAD_LUT[byte];
        buf[out_pos] = q[0];
        buf[out_pos + 1] = q[1];
        buf[out_pos + 2] = q[2];
        buf[out_pos + 3] = q[3];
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
        let q = QUAD_LUT[byte];
        buf[out_pos] = q[0];
        buf[out_pos + 1] = q[1];
        buf[out_pos + 2] = q[2];
        buf[out_pos + 3] = q[3];
        out_pos += 4;
    }
    while rem > 0 {
        rem -= 1;
        buf[out_pos] = bits_to_base((kmer >> (rem * 2)) as u64);
        out_pos += 1;
    }
}

/// Fast decimal integer formatting into `out` (returns slice length written).
#[inline(always)]
pub fn write_u64_ascii(mut v: u64, out: &mut Vec<u8>) {
    if v < 10 {
        out.push(b'0' + v as u8);
        return;
    }
    let mut tmp = [0u8; 20];
    let mut idx = 20usize;
    while v > 0 {
        idx -= 1;
        tmp[idx] = b'0' + (v % 10) as u8;
        v /= 10;
    }
    out.extend_from_slice(&tmp[idx..]);
}

/// Fast SoA LSD 8-bit radix sort of `(keys: Vec<u64>, counts: Vec<u32>)` by ascending key.
pub fn radix_sort_soa_u64_u32(keys: &mut Vec<u64>, counts: &mut Vec<u32>, bits: u32) {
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
    let passes = ((bits + 7) / 8).clamp(1, 8);
    let mut sk = vec![0u64; n];
    let mut sc = vec![0u32; n];
    let mut src_is_orig = true;

    for pass in 0..passes {
        let shift = pass * 8;
        let mut hist = [0usize; 256];
        let ksrc: &[u64] = if src_is_orig { keys } else { &sk };
        for &k in ksrc {
            hist[((k >> shift) & 0xFF) as usize] += 1;
        }
        if hist.iter().any(|&c| c == n) {
            continue;
        }
        let mut off = [0usize; 256];
        let mut sum = 0usize;
        for b in 0..256 {
            off[b] = sum;
            sum += hist[b];
        }
        if src_is_orig {
            for i in 0..n {
                let k = unsafe { *keys.get_unchecked(i) };
                let c = unsafe { *counts.get_unchecked(i) };
                let b = ((k >> shift) & 0xFF) as usize;
                let d = off[b];
                off[b] = d + 1;
                unsafe {
                    *sk.get_unchecked_mut(d) = k;
                    *sc.get_unchecked_mut(d) = c;
                }
            }
        } else {
            for i in 0..n {
                let k = unsafe { *sk.get_unchecked(i) };
                let c = unsafe { *sc.get_unchecked(i) };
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
        std::mem::swap(keys, &mut sk);
        std::mem::swap(counts, &mut sc);
    }
}

/// Fast SoA LSD 8-bit radix sort of `(keys: Vec<u64>, counts: Vec<u64>)`.
pub fn radix_sort_soa_u64_u64(keys: &mut Vec<u64>, counts: &mut Vec<u64>, bits: u32) {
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
    let passes = ((bits + 7) / 8).clamp(1, 8);
    let mut sk = vec![0u64; n];
    let mut sc = vec![0u64; n];
    let mut src_is_orig = true;

    for pass in 0..passes {
        let shift = pass * 8;
        let mut hist = [0usize; 256];
        let ksrc: &[u64] = if src_is_orig { keys } else { &sk };
        for &k in ksrc {
            hist[((k >> shift) & 0xFF) as usize] += 1;
        }
        if hist.iter().any(|&c| c == n) {
            continue;
        }
        let mut off = [0usize; 256];
        let mut sum = 0usize;
        for b in 0..256 {
            off[b] = sum;
            sum += hist[b];
        }
        if src_is_orig {
            for i in 0..n {
                let k = unsafe { *keys.get_unchecked(i) };
                let c = unsafe { *counts.get_unchecked(i) };
                let b = ((k >> shift) & 0xFF) as usize;
                let d = off[b];
                off[b] = d + 1;
                unsafe {
                    *sk.get_unchecked_mut(d) = k;
                    *sc.get_unchecked_mut(d) = c;
                }
            }
        } else {
            for i in 0..n {
                let k = unsafe { *sk.get_unchecked(i) };
                let c = unsafe { *sc.get_unchecked(i) };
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
        std::mem::swap(keys, &mut sk);
        std::mem::swap(counts, &mut sc);
    }
}

/// Fast SoA LSD 8-bit radix sort of `(keys: Vec<u128>, counts: Vec<u32>)`.
pub fn radix_sort_soa_u128_u32(keys: &mut Vec<u128>, counts: &mut Vec<u32>, bits: u32) {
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
    let passes = ((bits + 7) / 8).clamp(1, 16);
    let mut sk = vec![0u128; n];
    let mut sc = vec![0u32; n];
    let mut src_is_orig = true;

    for pass in 0..passes {
        let shift = pass * 8;
        let mut hist = [0usize; 256];
        let ksrc: &[u128] = if src_is_orig { keys } else { &sk };
        for &k in ksrc {
            hist[((k >> shift) & 0xFF) as usize] += 1;
        }
        if hist.iter().any(|&c| c == n) {
            continue;
        }
        let mut off = [0usize; 256];
        let mut sum = 0usize;
        for b in 0..256 {
            off[b] = sum;
            sum += hist[b];
        }
        if src_is_orig {
            for i in 0..n {
                let k = unsafe { *keys.get_unchecked(i) };
                let c = unsafe { *counts.get_unchecked(i) };
                let b = ((k >> shift) & 0xFF) as usize;
                let d = off[b];
                off[b] = d + 1;
                unsafe {
                    *sk.get_unchecked_mut(d) = k;
                    *sc.get_unchecked_mut(d) = c;
                }
            }
        } else {
            for i in 0..n {
                let k = unsafe { *sk.get_unchecked(i) };
                let c = unsafe { *sc.get_unchecked(i) };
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
        std::mem::swap(keys, &mut sk);
        std::mem::swap(counts, &mut sc);
    }
}

/// Fast SoA LSD 8-bit radix sort of `(keys: Vec<u128>, counts: Vec<u64>)`.
pub fn radix_sort_soa_u128_u64(keys: &mut Vec<u128>, counts: &mut Vec<u64>, bits: u32) {
    let n = keys.len();
    debug_assert_eq!(n, counts.len());
    if n <= 1 {
        return;
    }
    let mut pairs: Vec<(u128, u64)> = keys
        .iter()
        .copied()
        .zip(counts.iter().copied())
        .collect();
    if n <= 512 {
        pairs.sort_unstable_by_key(|&(k, _)| k);
    } else {
        let passes = ((bits + 7) / 8).clamp(1, 16);
        let mut scratch = vec![(0u128, 0u64); n];
        let mut src_is_orig = true;
        for pass in 0..passes {
            let shift = pass * 8;
            let mut hist = [0usize; 256];
            let src = if src_is_orig { &pairs } else { &scratch };
            for &(k, _) in src {
                hist[((k >> shift) & 0xFF) as usize] += 1;
            }
            if hist.iter().any(|&c| c == n) {
                continue;
            }
            let mut off = [0usize; 256];
            let mut sum = 0usize;
            for b in 0..256 {
                off[b] = sum;
                sum += hist[b];
            }
            if src_is_orig {
                for &e in &pairs {
                    let b = ((e.0 >> shift) & 0xFF) as usize;
                    scratch[off[b]] = e;
                    off[b] += 1;
                }
            } else {
                for &e in &scratch {
                    let b = ((e.0 >> shift) & 0xFF) as usize;
                    pairs[off[b]] = e;
                    off[b] += 1;
                }
            }
            src_is_orig = !src_is_orig;
        }
        if !src_is_orig {
            std::mem::swap(&mut pairs, &mut scratch);
        }
    }
    for (i, (k, c)) in pairs.into_iter().enumerate() {
        keys[i] = k;
        counts[i] = c;
    }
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
