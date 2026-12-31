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

const fn build_amino_lut() -> [u8; 256] {
    let mut lut = [20u8; 256];
    let mut i = 0usize;
    while i < 256 {
        let b = i as u8;
        let u = if b >= b'a' && b <= b'z' { b - 32 } else { b };
        lut[i] = match u {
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
        };
        i += 1;
    }
    lut
}

const fn build_nuc_lut() -> [u8; 256] {
    let mut lut = [4u8; 256];
    let mut i = 0usize;
    while i < 256 {
        let b = i as u8;
        let u = if b >= b'a' && b <= b'z' { b - 32 } else { b };
        lut[i] = match u {
            b'A' => 0,
            b'C' => 1,
            b'G' => 2,
            b'T' | b'U' => 3,
            _ => 4,
        };
        i += 1;
    }
    lut
}

const fn build_gap_lut() -> [u8; 256] {
    let mut lut = [0u8; 256];
    lut[b'-' as usize] = 1;
    lut[b'.' as usize] = 1;
    lut[b'_' as usize] = 1;
    lut
}

pub const ENCODE_AMINO_LUT: [u8; 256] = build_amino_lut();
pub const ENCODE_NUC_LUT: [u8; 256] = build_nuc_lut();
pub const IS_GAP_LUT: [u8; 256] = build_gap_lut();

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

    /// 256-byte encoding LUT mapping ASCII byte -> `0..K-1` or `K` (gap/ambiguous/unknown).
    #[inline]
    pub fn encode_lut(self) -> &'static [u8; 256] {
        match self {
            Alphabet::Amino => &ENCODE_AMINO_LUT,
            Alphabet::Dna | Alphabet::Rna => &ENCODE_NUC_LUT,
        }
    }

    /// Encode ASCII residue to `0..K-1`, or `K` for gap/ambiguous/unknown.
    #[inline]
    pub fn encode(self, b: u8) -> u8 {
        self.encode_lut()[b as usize]
    }

    #[inline]
    pub fn is_gap(b: u8) -> bool {
        IS_GAP_LUT[b as usize] != 0
    }

    /// Guess alphabet from a flat contiguous byte slice (matches `guess`).
    pub fn guess_flat(data: &[u8]) -> Self {
        Self::guess(&[data])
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
