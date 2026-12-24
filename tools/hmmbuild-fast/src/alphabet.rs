/// Biological sequence alphabets and background frequencies matching HMMER3 defaults.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Alphabet {
    Amino,
    Dna,
    Rna,
}

/// Standard Robinson-Robinson amino acid background frequencies used by HMMER3.
pub const AMINO_BG: [f64; 20] = [
    0.0787945, // A
    0.0151600, // C
    0.0535222, // D
    0.0668298, // E
    0.0397062, // F
    0.0695071, // G
    0.0229198, // H
    0.0590092, // I
    0.0594422, // K
    0.0963728, // L
    0.0237718, // M
    0.0414386, // N
    0.0482904, // P
    0.0395639, // Q
    0.0540978, // R
    0.0683364, // S
    0.0540687, // T
    0.0673417, // V
    0.0114135, // W
    0.0304133, // Y
];

pub const AMINO_CHARS: [u8; 20] = *b"ACDEFGHIKLMNPQRSTVWY";
pub const DNA_CHARS: [u8; 4] = *b"ACGT";
pub const RNA_CHARS: [u8; 4] = *b"ACGU";

impl Alphabet {
    #[inline]
    pub fn k(self) -> usize {
        match self {
            Alphabet::Amino => 20,
            Alphabet::Dna | Alphabet::Rna => 4,
        }
    }

    #[inline]
    pub fn name(self) -> &'static str {
        match self {
            Alphabet::Amino => "amino",
            Alphabet::Dna => "DNA",
            Alphabet::Rna => "RNA",
        }
    }

    pub fn from_name(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "amino" | "protein" => Some(Alphabet::Amino),
            "dna" => Some(Alphabet::Dna),
            "rna" => Some(Alphabet::Rna),
            _ => None,
        }
    }

    #[inline]
    pub fn chars(self) -> &'static [u8] {
        match self {
            Alphabet::Amino => &AMINO_CHARS,
            Alphabet::Dna => &DNA_CHARS,
            Alphabet::Rna => &RNA_CHARS,
        }
    }

    #[inline]
    pub fn any_char(self) -> u8 {
        match self {
            Alphabet::Amino => b'X',
            Alphabet::Dna | Alphabet::Rna => b'N',
        }
    }

    #[inline]
    pub fn bg(self) -> &'static [f64] {
        match self {
            Alphabet::Amino => &AMINO_BG,
            Alphabet::Dna | Alphabet::Rna => &[0.25, 0.25, 0.25, 0.25],
        }
    }

    /// Encode ASCII residue to `0..K-1`, or `K` for gap/ambiguous/unknown.
    #[inline]
    pub fn encode(self, b: u8) -> u8 {
        let u = b.to_ascii_uppercase();
        match self {
            Alphabet::Amino => match u {
                b'A' => 0,
                b'C' => 1,
                b'D' => 2,
                b'E' => 3,
                b'F' => 4,
                b'G' => 5,
                b'H' => 6,
                b'I' => 7,
                b'K' => 8,
                b'L' => 9,
                b'M' => 10,
                b'N' => 11,
                b'P' => 12,
                b'Q' => 13,
                b'R' => 14,
                b'S' => 15,
                b'T' => 16,
                b'V' => 17,
                b'W' => 18,
                b'Y' => 19,
                _ => 20,
            },
            Alphabet::Dna => match u {
                b'A' => 0,
                b'C' => 1,
                b'G' => 2,
                b'T' | b'U' => 3,
                _ => 4,
            },
            Alphabet::Rna => match u {
                b'A' => 0,
                b'C' => 1,
                b'G' => 2,
                b'U' | b'T' => 3,
                _ => 4,
            },
        }
    }

    #[inline]
    pub fn is_gap(b: u8) -> bool {
        matches!(b, b'-' | b'.' | b'_')
    }

    /// Guess alphabet from sequence bytes (matches standard nucleic fraction heuristic).
    pub fn guess(seqs: &[&[u8]]) -> Self {
        let mut total = 0u64;
        let mut acgtu = 0u64;
        let mut u_cnt = 0u64;
        let mut t_cnt = 0u64;
        for seq in seqs {
            for &b in *seq {
                let u = b.to_ascii_uppercase();
                if u.is_ascii_alphabetic() {
                    total += 1;
                    if matches!(u, b'A' | b'C' | b'G' | b'T' | b'U' | b'N') {
                        acgtu += 1;
                    }
                    if u == b'U' {
                        u_cnt += 1;
                    } else if u == b'T' {
                        t_cnt += 1;
                    }
                }
                if total >= 10_000 {
                    break;
                }
            }
            if total >= 10_000 {
                break;
            }
        }
        if total == 0 {
            return Alphabet::Amino;
        }
        if (acgtu as f64) / (total as f64) > 0.85 {
            if u_cnt > t_cnt {
                Alphabet::Rna
            } else {
                Alphabet::Dna
            }
        } else {
            Alphabet::Amino
        }
    }
}
