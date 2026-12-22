//! RNA/DNA 4-letter alphabet (A=0, C=1, G=2, U/T=3, ambiguous/N=4).

pub const SYM_A: u8 = 0;
pub const SYM_C: u8 = 1;
pub const SYM_G: u8 = 2;
pub const SYM_U: u8 = 3;
pub const SYM_N: u8 = 4;

/// Encode an ASCII nucleotide character to 0..=4 (A=0, C=1, G=2, U/T=3, other IUPAC=4).
/// Returns `None` for whitespace or non-alphabetic control bytes.
#[inline]
pub fn encode_rna(b: u8) -> Option<u8> {
    match b {
        b'A' | b'a' => Some(SYM_A),
        b'C' | b'c' => Some(SYM_C),
        b'G' | b'g' => Some(SYM_G),
        b'U' | b'u' | b'T' | b't' => Some(SYM_U),
        b'N' | b'n' | b'R' | b'r' | b'Y' | b'y' | b'M' | b'm' | b'K' | b'k' | b'S' | b's'
        | b'W' | b'w' | b'H' | b'h' | b'B' | b'b' | b'V' | b'v' | b'D' | b'd' | b'X' | b'x' => {
            Some(SYM_N)
        }
        _ => None,
    }
}

/// Complement a single digital RNA residue (0<->3, 1<->2, 4->4).
#[inline]
pub fn complement_sym(sym: u8) -> u8 {
    match sym {
        SYM_A => SYM_U,
        SYM_C => SYM_G,
        SYM_G => SYM_C,
        SYM_U => SYM_A,
        _ => SYM_N,
    }
}

/// Compute the reverse complement of a digital RNA sequence.
pub fn reverse_complement(seq: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(seq.len());
    for &b in seq.iter().rev() {
        out.push(complement_sym(b));
    }
    out
}

/// Compute GC fraction over a digital RNA slice (counting only canonical A/C/G/U; ambiguous N splits 0.5 or excluded like Infernal).
/// Infernal reports GC = (nC + nG) / (nA + nC + nG + nU) (or 0.0 if empty).
#[inline]
pub fn gc_fraction(slice: &[u8]) -> f32 {
    let mut gc = 0usize;
    let mut total = 0usize;
    for &b in slice {
        match b {
            SYM_C | SYM_G => {
                gc += 1;
                total += 1;
            }
            SYM_A | SYM_U => {
                total += 1;
            }
            _ => {}
        }
    }
    if total == 0 {
        0.0
    } else {
        gc as f32 / total as f32
    }
}

#[inline]
pub fn decode_rna(sym: u8) -> u8 {
    match sym {
        SYM_A => b'A',
        SYM_C => b'C',
        SYM_G => b'G',
        SYM_U => b'U',
        _ => b'N',
    }
}
