//! NCBI genetic code tables (1-6, 9-16, 21-31) and exact 6-frame nucleotide coordinate mapping.

use crate::alphabet::{ascii_to_aa, AA_X};

#[derive(Clone, Copy, Debug)]
pub struct GeneticCode {
    pub id: u32,
    pub name: &'static str,
    /// Maps 6-bit codon `(b0<<4)|(b1<<2)|b2` (A=0,C=1,G=2,T=3) -> compact AA `0..24`.
    pub table: [u8; 64],
}

fn from_ncbieaa(id: u32, name: &'static str, ncbieaa: &str) -> GeneticCode {
    let bytes = ncbieaa.as_bytes();
    assert_eq!(bytes.len(), 64);
    const ACGT_TO_TCAG: [usize; 4] = [2, 1, 3, 0];
    let mut table = [AA_X; 64];
    for (b0, &t0) in ACGT_TO_TCAG.iter().enumerate() {
        for (b1, &t1) in ACGT_TO_TCAG.iter().enumerate() {
            for (b2, &t2) in ACGT_TO_TCAG.iter().enumerate() {
                let tcag_idx = t0 * 16 + t1 * 4 + t2;
                let acgt_idx = (b0 << 4) | (b1 << 2) | b2;
                table[acgt_idx] = ascii_to_aa(bytes[tcag_idx]);
            }
        }
    }
    GeneticCode { id, name, table }
}

pub fn genetic_code(id: u32) -> Result<GeneticCode, String> {
    let (name, ncbieaa) = match id {
        1 => ("Standard", "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"),
        2 => ("Vertebrate Mitochondrial", "FFLLSSSSYY**CCWWLLLLPPPPHHQQRRRRIIMMTTTTNNKKSS**VVVVAAAADDEEGGGG"),
        3 => ("Yeast Mitochondrial", "FFLLSSSSYY**CCWWTTTTPPPPHHQQRRRRIIMMTTTTNNKKSSRRVVVVAAAADDEEGGGG"),
        4 => ("Mold/Protozoan/Coelenterate Mitochondrial", "FFLLSSSSYY**CCWWLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"),
        5 => ("Invertebrate Mitochondrial", "FFLLSSSSYY**CCWWLLLLPPPPHHQQRRRRIIMMTTTTNNKKSSSSVVVVAAAADDEEGGGG"),
        6 => ("Ciliate/Dasycladacean/Hexamita Nuclear", "FFLLSSSSYYQQCC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"),
        9 => ("Echinoderm/Flatworm Mitochondrial", "FFLLSSSSYY**CCWWLLLLPPPPHHQQRRRRIIIMTTTTNNNKSSSSVVVVAAAADDEEGGGG"),
        10 => ("Euplotid Nuclear", "FFLLSSSSYY**CCCWLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"),
        11 => ("Bacterial, Archaeal and Plant Plastid", "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"),
        12 => ("Alternative Yeast Nuclear", "FFLLSSSSYY**CC*WLLLSPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"),
        13 => ("Ascidian Mitochondrial", "FFLLSSSSYY**CCWWLLLLPPPPHHQQRRRRIIMMTTTTNNKKSSGGVVVVAAAADDEEGGGG"),
        14 => ("Alternative Flatworm Mitochondrial", "FFLLSSSSYYY*CCWWLLLLPPPPHHQQRRRRIIIMTTTTNNNKSSSSVVVVAAAADDEEGGGG"),
        15 => ("Blepharisma Macronuclear", "FFLLSSSSYY*QCC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"),
        16 => ("Chlorophycean Mitochondrial", "FFLLSSSSYY*LCC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"),
        21 => ("Trematode Mitochondrial", "FFLLSSSSYY**CCWWLLLLPPPPHHQQRRRRIIMMTTTTNNNKSSSSVVVVAAAADDEEGGGG"),
        22 => ("Scenedesmus obliquus Mitochondrial", "FFLLSS*SYY*LCC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"),
        23 => ("Thraustochytrium Mitochondrial", "FF*LSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"),
        24 => ("Rhabdopleuridae Mitochondrial", "FFLLSSSSYY**CCWWLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSSKVVVVAAAADDEEGGGG"),
        25 => ("Candidate Division SR1 and Gracilibacteria", "FFLLSSSSYY**CCGWLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"),
        26 => ("Pachysolen tannophilus Nuclear", "FFLLSSSSYY**CC*WLLLAPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"),
        27 => ("Karyorelict Nuclear", "FFLLSSSSYYQQCCWWLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"),
        28 => ("Condylostoma Nuclear", "FFLLSSSSYYQQCCWWLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"),
        29 => ("Mesodinium Nuclear", "FFLLSSSSYYYYCC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"),
        30 => ("Peritrich Nuclear", "FFLLSSSSYYEECC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"),
        31 => ("Blastocrithidia Nuclear", "FFLLSSSSYYEECCWWLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"),
        _ => {
            return Err(format!(
                "Unsupported genetic code {}. Valid NCBI genetic codes: 1-6, 9-16, 21-31.",
                id
            ));
        }
    };
    Ok(from_ncbieaa(id, name, ncbieaa))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Strand {
    Both,
    Plus,
    Minus,
}

impl Strand {
    pub fn frames(self) -> &'static [i8] {
        match self {
            Strand::Both => &[1, 2, 3, -1, -2, -3],
            Strand::Plus => &[1, 2, 3],
            Strand::Minus => &[-1, -2, -3],
        }
    }
}

/// Convert 0-based half-open translated AA coordinates `[aa_start, aa_end)` in reading `frame`
/// (`+1,+2,+3,-1,-2,-3`) of a nucleotide sequence of length `nt_len` into exact NCBI BLAST+
/// 1-based inclusive nucleotide coordinates `(nt_start, nt_end)` (reversed for minus frames).
#[inline]
pub fn aa_to_nt_coords(nt_len: usize, frame: i8, aa_start: usize, aa_end: usize) -> (usize, usize) {
    let phase = (frame.unsigned_abs() - 1) as usize;
    if frame > 0 {
        let start = phase + 3 * aa_start + 1;
        let end = phase + 3 * aa_end;
        (start, end)
    } else {
        let start = nt_len - (phase + 3 * aa_start);
        let end = nt_len - (phase + 3 * aa_end) + 1;
        (start, end)
    }
}

/// Return 0-based strand-oriented nucleotide start/end `[s_beg, s_end)` for co-linear HSP chaining.
/// For plus strand: `[phase + 3*aa_start, phase + 3*aa_end)`.
/// For minus strand: `[phase + 3*aa_start, phase + 3*aa_end)` along the reverse-complement coordinate!
#[inline]
pub fn aa_to_strand_nt_span(frame: i8, aa_start: usize, aa_end: usize) -> (usize, usize) {
    let phase = (frame.unsigned_abs() - 1) as usize;
    (phase + 3 * aa_start, phase + 3 * aa_end)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_6frame_coords_match_blast_oracle() {
        // Verified against stock tblastx 2.9.0 on 396 nt sequence
        assert_eq!(aa_to_nt_coords(396, 1, 0, 132), (1, 396));
        assert_eq!(aa_to_nt_coords(396, 2, 0, 131), (2, 394));
        assert_eq!(aa_to_nt_coords(396, 3, 0, 131), (3, 395));
        assert_eq!(aa_to_nt_coords(396, -1, 0, 132), (396, 1));
        assert_eq!(aa_to_nt_coords(396, -2, 0, 131), (395, 3));
        assert_eq!(aa_to_nt_coords(396, -3, 0, 131), (394, 2));
        // Shifted 398 nt sequence, frame -3
        assert_eq!(aa_to_nt_coords(398, -3, 0, 131), (396, 4));
    }

    #[test]
    fn standard_and_bacterial_codes() {
        let g1 = genetic_code(1).unwrap();
        let g11 = genetic_code(11).unwrap();
        assert_eq!(g1.table, g11.table);
        assert!(genetic_code(7).is_err());
        assert!(genetic_code(99).is_err());
    }
}
