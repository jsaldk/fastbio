//! Compact protein and nucleotide alphabets with exact ASCII and NCBIstdaa mappings.

/// Number of standard amino acids used for k-mer indexing (`0..20`).
pub const NUM_STD_AA: usize = 20;
/// Total protein alphabet size including ambiguity, stop, and sentinel (`0..26`).
pub const ALPHABET_SIZE: usize = 26;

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
        b'J' => 10, // L/I -> L
        b'O' => 11, // Pyrrolysine -> K
        b'*' => AA_STOP,
        _ => AA_X,
    }
}

/// Map NCBIstdaa byte (as stored in `.psq` files) to compact AA code `0..25`.
/// NCBIstdaa order: 0=-, 1=A, 2=B, 3=C, 4=D, 5=E, 6=F, 7=G, 8=H, 9=I, 10=K,
/// 11=L, 12=M, 13=N, 14=P, 15=Q, 16=R, 17=S, 18=T, 19=V, 20=W, 21=X, 22=Y,
/// 23=Z, 24=U, 25=*, 26=O, 27=J.
pub const NCBISTDAA_TO_COMPACT: [u8; 28] = [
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

#[inline]
pub fn ncbistdaa_to_aa(b: u8) -> u8 {
    if (b as usize) < NCBISTDAA_TO_COMPACT.len() {
        NCBISTDAA_TO_COMPACT[b as usize]
    } else {
        AA_X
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

/// Map ASCII nucleotide base to compact 0..4 code: A=0, C=1, G=2, T/U=3, N/ambig=4.
#[inline]
pub fn ascii_to_nt(c: u8) -> u8 {
    match c {
        b'A' | b'a' => 0,
        b'C' | b'c' => 1,
        b'G' | b'g' => 2,
        b'T' | b't' | b'U' | b'u' => 3,
        _ => 4,
    }
}

/// Complement of compact 0..4 nucleotide code (A<->T, C<->G, N->N).
#[inline]
pub fn nt_complement(b: u8) -> u8 {
    if b < 4 {
        3 - b
    } else {
        4
    }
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
        }
    }

    #[test]
    fn ncbistdaa_matches_ascii() {
        let pairs: &[(u8, u8)] = &[
            (1, b'A'), (2, b'B'), (3, b'C'), (4, b'D'), (5, b'E'),
            (6, b'F'), (7, b'G'), (8, b'H'), (9, b'I'), (10, b'K'),
            (11, b'L'), (12, b'M'), (13, b'N'), (14, b'P'), (15, b'Q'),
            (16, b'R'), (17, b'S'), (18, b'T'), (19, b'V'), (20, b'W'),
            (21, b'X'), (22, b'Y'), (23, b'Z'), (24, b'U'), (25, b'*'),
        ];
        for &(nc, ch) in pairs {
            assert_eq!(ncbistdaa_to_aa(nc), ascii_to_aa(ch));
        }
    }
}
