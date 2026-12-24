//! Compact protein and nucleotide alphabets with exact ASCII mappings.

pub const NUM_STD_AA: usize = 20;
pub const ALPHABET_SIZE: usize = 26;

pub const AA_X: u8 = 20;
pub const AA_B: u8 = 21;
pub const AA_Z: u8 = 22;
pub const AA_U: u8 = 23;
pub const AA_STOP: u8 = 24;
pub const AA_SENTINEL: u8 = 25;

pub const COMPACT_TO_ASCII: [u8; ALPHABET_SIZE] = [
    b'A', b'R', b'N', b'D', b'C', b'Q', b'E', b'G', b'H', b'I',
    b'L', b'K', b'M', b'F', b'P', b'S', b'T', b'W', b'Y', b'V',
    b'X', b'B', b'Z', b'U', b'*', b'-',
];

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_aa() {
        let std_aas = b"ARNDCQEGHILKMFPSTWYVXBZU*";
        for (i, &ch) in std_aas.iter().enumerate() {
            assert_eq!(ascii_to_aa(ch), i as u8);
            assert_eq!(aa_to_ascii(i as u8), ch);
        }
    }
}
