//! Unified protein alphabet mappings:
//! - Compact `0..25` (Stage-2 PSSM-to-protein search, matching `STD_AA_ORDER`: ARNDCQEGHILKMFPSTWYV)
//! - NCBIstdaa `0..27` (Stage-1 RPS-BLAST & `.rps`/`.wcounts`/`.psq` files)

/// Number of standard amino acids (`0..20`).
pub const NUM_STD_AA: usize = 20;
/// Total compact protein alphabet size including ambiguity, stop, and sentinel (`0..26`).
pub const ALPHABET_SIZE: usize = 26;
/// Padded PSSM row stride for 32-byte SIMD/GPU alignment.
pub const PSSM_STRIDE: usize = 32;
/// NCBIstdaa alphabet width (used by RPS `.rps`/`.wcounts`/`.freq`).
pub const RPS_AA_SIZE: usize = 28;

pub const AA_X: u8 = 20;
pub const AA_B: u8 = 21;
pub const AA_Z: u8 = 22;
pub const AA_U: u8 = 23;
pub const AA_STOP: u8 = 24;
pub const AA_SENTINEL: u8 = 25;

/// Standard 26-character lookup for compact AA codes `0..26`.
pub const COMPACT_TO_ASCII: [u8; ALPHABET_SIZE] = [
    b'A', b'R', b'N', b'D', b'C', b'Q', b'E', b'G', b'H', b'I',
    b'L', b'K', b'M', b'F', b'P', b'S', b'T', b'W', b'Y', b'V',
    b'X', b'B', b'Z', b'U', b'*', b'-',
];

/// Map compact AA index `0..20` -> NCBIstdaa index `1..22`.
pub const COMPACT_TO_NCBISTDAA: [u8; ALPHABET_SIZE] = [
    1,  // 0: A
    16, // 1: R
    13, // 2: N
    4,  // 3: D
    3,  // 4: C
    15, // 5: Q
    5,  // 6: E
    7,  // 7: G
    8,  // 8: H
    9,  // 9: I
    11, // 10: L
    10, // 11: K
    12, // 12: M
    6,  // 13: F
    14, // 14: P
    17, // 15: S
    18, // 16: T
    20, // 17: W
    22, // 18: Y
    19, // 19: V
    21, // 20: X
    2,  // 21: B
    23, // 22: Z
    24, // 23: U
    25, // 24: *
    0,  // 25: - (sentinel)
];

/// Map NCBIstdaa byte (as stored in `.psq` files) to compact AA code `0..25`.
pub const NCBISTDAA_TO_COMPACT: [u8; RPS_AA_SIZE] = [
    AA_SENTINEL, // 0: -
    0,           // 1: A
    AA_B,        // 2: B
    4,           // 3: C
    3,           // 4: D
    6,           // 5: E
    13,          // 6: F
    7,           // 7: G
    8,           // 8: H
    9,           // 9: I
    11,          // 10: K
    10,          // 11: L
    12,          // 12: M
    2,           // 13: N
    14,          // 14: P
    5,           // 15: Q
    1,           // 16: R
    15,          // 17: S
    16,          // 18: T
    19,          // 19: V
    17,          // 20: W
    AA_X,        // 21: X
    18,          // 22: Y
    AA_Z,        // 23: Z
    AA_U,        // 24: U
    AA_STOP,     // 25: *
    11,          // 26: O -> K
    10,          // 27: J -> L
];

/// NCBIstdaa -> ASCII character lookup.
pub const NCBISTDAA_TO_ASCII: [u8; RPS_AA_SIZE] = [
    b'-', b'A', b'B', b'C', b'D', b'E', b'F', b'G', b'H', b'I',
    b'K', b'L', b'M', b'N', b'P', b'Q', b'R', b'S', b'T', b'V',
    b'W', b'X', b'Y', b'Z', b'U', b'*', b'O', b'J',
];

/// The 20 standard amino acid codes in NCBIstdaa order.
pub const STD_AA_NCAA: [u8; 20] = [
    1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 22,
];

/// Robinson & Robinson (1991) standard protein background frequencies indexed by NCBIstdaa `0..28`.
#[allow(clippy::excessive_precision)]
pub const STD_AA_PROBS_NCAA: [f64; RPS_AA_SIZE] = [
    0.0,
    0.07804728231572947, // 1: A
    0.0,                 // 2: B
    0.01924614198666647, // 3: C
    0.05363961775647589, // 4: D
    0.06294890524837502, // 5: E
    0.03855622974789262, // 6: F
    0.07377174600405751, // 7: G
    0.02199228397333294, // 8: H
    0.05142000000000000, // 9: I
    0.05743782834000000, // 10: K
    0.09019081353000000, // 11: L
    0.02242500000000000, // 12: M
    0.04487290000000000, // 13: N
    0.05202800000000000, // 14: P
    0.04264400000000000, // 15: Q
    0.05129500000000000, // 16: R
    0.07119500000000000, // 17: S
    0.05841300000000000, // 18: T
    0.06440900000000000, // 19: V
    0.01329800000000000, // 20: W
    0.0,                 // 21: X
    0.03216500000000000, // 22: Y
    0.0,                 // 23: Z
    0.0,                 // 24: U
    0.0,                 // 25: *
    0.0,                 // 26: O
    0.0,                 // 27: J
];

/// Map ASCII amino acid character to compact code `0..25`.
#[inline]
pub fn ascii_to_aa(c: u8) -> u8 {
    match c.to_ascii_uppercase() {
        b'A' => 0,
        b'R' => 1,
        b'N' => 2,
        b'D' => 3,
        b'C' => 4,
        b'Q' => 5,
        b'E' => 6,
        b'G' => 7,
        b'H' => 8,
        b'I' => 9,
        b'L' => 10,
        b'K' => 11,
        b'M' => 12,
        b'F' => 13,
        b'P' => 14,
        b'S' => 15,
        b'T' => 16,
        b'W' => 17,
        b'Y' => 18,
        b'V' => 19,
        b'B' => AA_B,
        b'Z' => AA_Z,
        b'U' => AA_U,
        b'J' => 10,
        b'O' => 11,
        b'*' => AA_STOP,
        _ => AA_X,
    }
}

#[inline]
pub fn ncbistdaa_to_aa(b: u8) -> u8 {
    if (b as usize) < NCBISTDAA_TO_COMPACT.len() {
        NCBISTDAA_TO_COMPACT[b as usize]
    } else {
        AA_X
    }
}

#[inline]
pub fn aa_to_ncbistdaa(code: u8) -> u8 {
    if (code as usize) < COMPACT_TO_NCBISTDAA.len() {
        COMPACT_TO_NCBISTDAA[code as usize]
    } else {
        21
    }
}

#[inline]
pub fn aa_to_ascii(code: u8) -> u8 {
    if (code as usize) < ALPHABET_SIZE {
        COMPACT_TO_ASCII[code as usize]
    } else {
        b'X'
    }
}

#[inline]
pub fn ncbistdaa_to_ascii(code: u8) -> u8 {
    if (code as usize) < RPS_AA_SIZE {
        NCBISTDAA_TO_ASCII[code as usize]
    } else {
        b'X'
    }
}

#[inline]
pub fn is_std_ncaa(aa: u8) -> bool {
    matches!(
        aa,
        1 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 | 20 | 22
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_standard_aa() {
        let std_aas = b"ARNDCQEGHILKMFPSTWYVXBZU*";
        for (i, &ch) in std_aas.iter().enumerate() {
            assert_eq!(ascii_to_aa(ch), i as u8);
            assert_eq!(aa_to_ascii(i as u8), ch);
            let ncaa = aa_to_ncbistdaa(i as u8);
            assert_eq!(ncbistdaa_to_aa(ncaa), i as u8);
        }
    }
}
