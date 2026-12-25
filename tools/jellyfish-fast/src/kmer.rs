/// 2-bit DNA k-mer helpers matching Jellyfish lexicographic order:
/// A = 0 (00), C = 1 (01), G = 2 (10), T = 3 (11).

#[inline(always)]
pub fn base_to_bits(b: u8) -> Option<u64> {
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

/// Encode a DNA k-mer string of length `k` (1..=31).
/// Returns `None` if length != k or any invalid base is present.
#[inline]
pub fn encode_kmer(s: &[u8], k: usize) -> Option<u64> {
    if s.len() != k || k == 0 || k > 31 {
        return None;
    }
    let mut val = 0u64;
    for &b in s {
        let c = base_to_bits(b)?;
        val = (val << 2) | c;
    }
    Some(val)
}

/// Encode a DNA k-mer string, mapping any non-ACGT base to 'A' (0),
/// matching stock Jellyfish `query` behavior on ambiguous positional k-mers.
#[inline]
pub fn encode_kmer_lossy(s: &[u8], k: usize) -> Option<u64> {
    if s.len() != k || k == 0 || k > 31 {
        return None;
    }
    let mut val = 0u64;
    for &b in s {
        let c = base_to_bits(b).unwrap_or(0);
        val = (val << 2) | c;
    }
    Some(val)
}

/// Reverse complement of a 2-bit encoded k-mer of length `k`.
#[inline]
pub fn revcomp_kmer(mut kmer: u64, k: usize) -> u64 {
    let mut rc = 0u64;
    for _ in 0..k {
        rc = (rc << 2) | ((kmer & 3) ^ 3);
        kmer >>= 2;
    }
    rc
}

#[inline]
pub fn canonical_kmer(kmer: u64, k: usize) -> u64 {
    let rc = revcomp_kmer(kmer, k);
    if rc < kmer {
        rc
    } else {
        kmer
    }
}

const fn build_decode4_lut() -> [[u8; 4]; 256] {
    let bases = [b'A', b'C', b'G', b'T'];
    let mut lut = [[b'A'; 4]; 256];
    let mut i = 0usize;
    while i < 256 {
        lut[i] = [
            bases[(i >> 6) & 3],
            bases[(i >> 4) & 3],
            bases[(i >> 2) & 3],
            bases[i & 3],
        ];
        i += 1;
    }
    lut
}

static DECODE4_LUT: [[u8; 4]; 256] = build_decode4_lut();

/// Decode a 2-bit encoded k-mer into `buf[0..k]`.
#[inline]
pub fn decode_kmer(kmer: u64, k: usize, buf: &mut [u8]) {
    debug_assert!(buf.len() >= k);
    let mut i = 0usize;
    while i + 4 <= k {
        let shift = 2 * (k - 4 - i);
        let idx = ((kmer >> shift) & 0xFF) as usize;
        let q = DECODE4_LUT[idx];
        unsafe {
            *buf.get_unchecked_mut(i) = q[0];
            *buf.get_unchecked_mut(i + 1) = q[1];
            *buf.get_unchecked_mut(i + 2) = q[2];
            *buf.get_unchecked_mut(i + 3) = q[3];
        }
        i += 4;
    }
    while i < k {
        let shift = 2 * (k - 1 - i);
        unsafe {
            *buf.get_unchecked_mut(i) = bits_to_base(kmer >> shift);
        }
        i += 1;
    }
}

/// Append decimal ASCII representation of `v` into `out` without `std::fmt`.
#[inline(always)]
pub fn push_u64_ascii(mut v: u64, out: &mut Vec<u8>) {
    if v < 10 {
        out.push(b'0' + (v as u8));
        return;
    }
    let mut tmp = [0u8; 20];
    let mut pos = 20usize;
    while v >= 100 {
        let rem = (v % 100) as usize;
        v /= 100;
        pos -= 2;
        tmp[pos] = b'0' + (rem / 10) as u8;
        tmp[pos + 1] = b'0' + (rem % 10) as u8;
    }
    if v >= 10 {
        let rem = v as usize;
        pos -= 2;
        tmp[pos] = b'0' + (rem / 10) as u8;
        tmp[pos + 1] = b'0' + (rem % 10) as u8;
    } else {
        pos -= 1;
        tmp[pos] = b'0' + (v as u8);
    }
    out.extend_from_slice(&tmp[pos..]);
}

/// Fast SoA LSD 8-bit radix sort of `(keys: Vec<u64>, counts: Vec<u32>)` by ascending key.
/// Computes all pass histograms in a single scan over `keys` (cutting DRAM read traffic)
/// and moves 12B/entry instead of 16B.
pub fn radix_sort_soa_u32(keys: &mut Vec<u64>, counts: &mut Vec<u32>, bits: u32) {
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
        if hist.contains(&n) {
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

/// Fast LSD 8-bit radix sort of `(u64, u64)` entries by ascending `u64` key.
pub fn radix_sort_pairs(items: &mut Vec<(u64, u64)>, bits: u32) {
    let n = items.len();
    if n <= 1 {
        return;
    }
    if n <= 512 {
        items.sort_unstable_by_key(|&(k, _)| k);
        return;
    }
    let passes = bits.div_ceil(8).clamp(1, 8);
    let mut scratch = vec![(0u64, 0u64); n];
    let mut src_is_items = true;

    for pass in 0..passes {
        let shift = pass * 8;
        let mut counts = [0usize; 256];
        let src: &[(u64, u64)] = if src_is_items { items } else { &scratch };
        for &(k, _) in src {
            counts[((k >> shift) & 0xFF) as usize] += 1;
        }
        // Skip pass if all keys fall in a single bucket
        if counts.contains(&n) {
            continue;
        }
        let mut offsets = [0usize; 256];
        let mut sum = 0usize;
        for b in 0..256 {
            offsets[b] = sum;
            sum += counts[b];
        }
        if src_is_items {
            for &entry in items.iter() {
                let b = ((entry.0 >> shift) & 0xFF) as usize;
                let dst = offsets[b];
                offsets[b] = dst + 1;
                scratch[dst] = entry;
            }
        } else {
            for &entry in scratch.iter() {
                let b = ((entry.0 >> shift) & 0xFF) as usize;
                let dst = offsets[b];
                offsets[b] = dst + 1;
                items[dst] = entry;
            }
        }
        src_is_items = !src_is_items;
    }

    if !src_is_items {
        std::mem::swap(items, &mut scratch);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encode_decode_revcomp_roundtrip() {
        let s = b"ACGTTGCAA";
        let k = s.len();
        let km = encode_kmer(s, k).unwrap();
        let mut out = [0u8; 9];
        decode_kmer(km, k, &mut out);
        assert_eq!(&out, s);
        let rc = revcomp_kmer(km, k);
        decode_kmer(rc, k, &mut out);
        assert_eq!(&out, b"TTGCAACGT");
        assert_eq!(canonical_kmer(km, k), km);
        assert_eq!(canonical_kmer(rc, k), km);
    }

    #[test]
    fn radix_sort_matches_std() {
        let mut v: Vec<(u64, u64)> = (0..5000u64)
            .map(|i| (i.wrapping_mul(0x9E3779B97F4A7C15) & ((1u64 << 42) - 1), i + 1))
            .collect();
        let mut expected = v.clone();
        expected.sort_unstable_by_key(|&(k, _)| k);
        radix_sort_pairs(&mut v, 42);
        assert_eq!(v, expected);
    }
}
