//! Hash helpers used by the k-mer matcher: XXH64 of one little-endian u64 and `Util::hash`.

const P1: u64 = 0x9E37_79B1_85EB_CA87;
const P2: u64 = 0xC2B2_AE3D_27D4_EB4F;
const P3: u64 = 0x1656_67B1_9E37_79F9;
const P4: u64 = 0x85EB_CA77_C2B2_AE63;
const P5: u64 = 0x27D4_EB2F_1656_67C5;

/// `XXH64(&in, 8, seed)` (upstream `hashUInt64`).
#[inline]
pub fn xxh64_u64(input: u64, seed: u64) -> u64 {
    let mut h = seed.wrapping_add(P5).wrapping_add(8);
    let k1 = input.wrapping_mul(P2).rotate_left(31).wrapping_mul(P1);
    h ^= k1;
    h = h.rotate_left(27).wrapping_mul(P1).wrapping_add(P4);
    h ^= h >> 33;
    h = h.wrapping_mul(P2);
    h ^= h >> 29;
    h = h.wrapping_mul(P3);
    h ^= h >> 32;
    h
}

/// `Util::hash`: h = h * 31 + x over the encoded residues.
#[inline]
pub fn seq_hash(x: &[u8]) -> u64 {
    let mut h = 0u64;
    for &c in x {
        h = h.wrapping_mul(31).wrapping_add(c as u64);
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn xxh64_known_values() {
        // XXH64 of 8 zero bytes with seed 0 (reference value of the xxHash library).
        assert_eq!(xxh64_u64(0, 0), 0x34C9_6ACD_CADB_1BBB);
    }
}
