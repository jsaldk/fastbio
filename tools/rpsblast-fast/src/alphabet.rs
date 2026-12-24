//! NCBIstdaa 28-letter protein alphabet and background frequencies.

pub const AA_SIZE: usize = 28;
pub const SENTINEL_SCORE: i32 = -32767;

/// NCBIstdaa index -> ASCII letter.
/// 0='-', 1='A', 2='B', 3='C', 4='D', 5='E', 6='F', 7='G', 8='H', 9='I',
/// 10='K', 11='L', 12='M', 13='N', 14='P', 15='Q', 16='R', 17='S', 18='T',
/// 19='V', 20='W', 21='X', 22='Y', 23='Z', 24='U', 25='*', 26='O', 27='J'
pub const NCBISTDAA_TO_ASCII: [u8; AA_SIZE] = *b"-ABCDEFGHIKLMNPQRSTVWXYZU*OJ";

/// The 20 standard amino acid indices in NCBIstdaa order.
pub const STD_AA: [u8; 20] = [
    1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 22,
];

/// Robinson & Robinson (1991) standard amino acid background probabilities
/// indexed by NCBIstdaa (used by NCBI BLAST+ for PSSM statistics).
pub const STD_AA_PROBS: [f64; AA_SIZE] = [
    0.0,        // 0: -
    0.0780472,  // 1: A
    0.0,        // 2: B
    0.0192461,  // 3: C
    0.0536396,  // 4: D
    0.0629486,  // 5: E
    0.0385560,  // 6: F
    0.0737717,  // 7: G
    0.0219925,  // 8: H
    0.0514174,  // 9: I
    0.0574383,  // 10: K
    0.0901909,  // 11: L
    0.0224252,  // 12: M
    0.0448729,  // 13: N
    0.0520282,  // 14: P
    0.0426444,  // 15: Q
    0.0512954,  // 16: R
    0.0711983,  // 17: S
    0.0584126,  // 18: T
    0.0644092,  // 19: V
    0.0132980,  // 20: W
    0.0,        // 21: X
    0.0321647,  // 22: Y
    0.0,        // 23: Z
    0.0,        // 24: U
    0.0,        // 25: *
    0.0,        // 26: O
    0.0,        // 27: J
];

/// Map ASCII byte (upper or lowercase) to NCBIstdaa [0..27], defaulting unknown to 21 ('X').
#[inline]
pub fn ascii_to_ncbistdaa(b: u8) -> u8 {
    match b.to_ascii_uppercase() {
        b'-' => 0,
        b'A' => 1,
        b'B' => 2,
        b'C' => 3,
        b'D' => 4,
        b'E' => 5,
        b'F' => 6,
        b'G' => 7,
        b'H' => 8,
        b'I' => 9,
        b'K' => 10,
        b'L' => 11,
        b'M' => 12,
        b'N' => 13,
        b'P' => 14,
        b'Q' => 15,
        b'R' => 16,
        b'S' => 17,
        b'T' => 18,
        b'V' => 19,
        b'W' => 20,
        b'X' => 21,
        b'Y' => 22,
        b'Z' => 23,
        b'U' => 24,
        b'*' => 25,
        b'O' => 26,
        b'J' => 27,
        _ => 21,
    }
}

#[inline]
pub fn ncbistdaa_to_ascii(code: u8) -> u8 {
    if (code as usize) < AA_SIZE {
        NCBISTDAA_TO_ASCII[code as usize]
    } else {
        b'X'
    }
}

#[inline]
pub fn is_std_aa(code: u8) -> bool {
    matches!(
        code,
        1 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 | 20 | 22
    )
}
