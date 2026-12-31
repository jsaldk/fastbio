//! Canonical 2-bit k-mer and bidirected de Bruijn edge helpers (odd k in 11..=31).

#[inline(always)]
pub fn kmer_mask(k: u32) -> u64 {
    if k >= 32 {
        u64::MAX
    } else {
        (1u64 << (2 * k)) - 1
    }
}

/// Bit-parallel 2-bit reverse-complement of a k-mer packed in LSB `2*k` bits.
#[inline(always)]
pub fn revcomp_u64(mut x: u64, k: u32) -> u64 {
    x = !x;
    x = ((x & 0x3333_3333_3333_3333) << 2) | ((x >> 2) & 0x3333_3333_3333_3333);
    x = ((x & 0x0F0F_0F0F_0F0F_0F0F) << 4) | ((x >> 4) & 0x0F0F_0F0F_0F0F_0F0F);
    x = x.swap_bytes();
    if k >= 32 {
        x
    } else {
        x >> (64 - (k << 1))
    }
}

/// Fast canonical k-mer + strand flag.
/// Returns `(canonical_key, is_fwd)` where `is_fwd == true` means `fwd <= rc`.
#[inline(always)]
pub fn canonicalize(fwd: u64, rc: u64) -> (u64, bool) {
    if fwd <= rc {
        (fwd, true)
    } else {
        (rc, false)
    }
}

/// Deterministic shard hash for lock-free partitioning across threads.
#[inline(always)]
pub fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline(always)]
pub fn base_to_char(b: u8) -> u8 {
    match b & 3 {
        0 => b'A',
        1 => b'C',
        2 => b'G',
        _ => b'T',
    }
}

#[inline(always)]
pub fn comp_base(b: u8) -> u8 {
    3 - (b & 3)
}

pub fn decode_kmer(mut key: u64, k: u32) -> Vec<u8> {
    let mut out = vec![0u8; k as usize];
    for i in (0..k as usize).rev() {
        out[i] = base_to_char((key & 3) as u8);
        key >>= 2;
    }
    out
}

pub fn decode_kmer_codes(mut key: u64, k: u32) -> Vec<u8> {
    let mut out = vec![0u8; k as usize];
    for i in (0..k as usize).rev() {
        out[i] = (key & 3) as u8;
        key >>= 2;
    }
    out
}

/// Given oriented k-mer `(key, is_fwd)` and outgoing base `b` (0..3),
/// returns the successor oriented k-mer `(next_key, next_is_fwd)` and the
/// incoming base `in_b` on the reverse strand of the successor.
#[inline(always)]
pub fn step_fwd(key: u64, is_fwd: bool, b: u8, k: u32, mask: u64) -> (u64, bool, u8) {
    let cur = if is_fwd { key } else { revcomp_u64(key, k) };
    let first_base = (cur >> (2 * (k - 1))) as u8 & 3;
    let next = ((cur << 2) | (b as u64 & 3)) & mask;
    let next_rc = revcomp_u64(next, k);
    let (nkey, n_fwd) = canonicalize(next, next_rc);
    let back_b = comp_base(first_base);
    (nkey, n_fwd, back_b)
}
