//! NCBI genetic code tables and exact 6-frame nucleotide-to-protein coordinate mapping.

use crate::alphabet::{ascii_to_aa, nt_complement, AA_X};

/// Standard NCBI codon order (TCAG x TCAG x TCAG) converted into ACGT-indexed 64-entry table
/// where codon index = `(b0 << 4) | (b1 << 2) | b2` with `A=0, C=1, G=2, T=3`.
#[derive(Clone, Copy, Debug)]
pub struct GeneticCode {
    pub id: u32,
    pub name: &'static str,
    /// Maps 6-bit codon `(b0<<4)|(b1<<2)|b2` (A=0,C=1,G=2,T=3) -> compact AA `0..24`.
    pub table: [u8; 64],
}

/// Build an ACGT-indexed `[u8; 64]` table from NCBI's standard 64-char `ncbieaa` string
/// (indexed in `T,C,A,G` order for base1, base2, base3).
fn from_ncbieaa(id: u32, name: &'static str, ncbieaa: &str) -> GeneticCode {
    let bytes = ncbieaa.as_bytes();
    assert_eq!(bytes.len(), 64);
    // NCBI order: 0=T, 1=C, 2=A, 3=G -> map from ACGT (A=0,C=1,G=2,T=3) to TCAG index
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

/// Look up an NCBI genetic code by numeric ID (matches NCBI BLAST+ 2.9.0 supported IDs).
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

/// Strand selection for translated search.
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

/// Reference translation of one frame from compact 0..4 nucleotide array (`A=0,C=1,G=2,T=3,N=4`).
pub fn translate_frame_scalar(nt: &[u8], frame: i8, gcode: &GeneticCode, out: &mut Vec<u8>) {
    out.clear();
    let n = nt.len();
    let phase = (frame.unsigned_abs() - 1) as usize;
    if n < phase + 3 {
        return;
    }
    let n_codons = (n - phase) / 3;
    out.reserve(n_codons);
    if frame > 0 {
        let mut p = phase;
        for _ in 0..n_codons {
            let b0 = nt[p];
            let b1 = nt[p + 1];
            let b2 = nt[p + 2];
            if (b0 | b1 | b2) < 4 {
                out.push(gcode.table[((b0 as usize) << 4) | ((b1 as usize) << 2) | (b2 as usize)]);
            } else {
                out.push(AA_X);
            }
            p += 3;
        }
    } else {
        // Reverse complement frame: rc[j] = comp(nt[n - 1 - j])
        let mut p = n - 1 - phase;
        for _ in 0..n_codons {
            let b0 = nt[p];
            let b1 = nt[p - 1];
            let b2 = nt[p - 2];
            if (b0 | b1 | b2) < 4 {
                let c0 = nt_complement(b0) as usize;
                let c1 = nt_complement(b1) as usize;
                let c2 = nt_complement(b2) as usize;
                out.push(gcode.table[(c0 << 4) | (c1 << 2) | c2]);
            } else {
                out.push(AA_X);
            }
            p = p.wrapping_sub(3);
        }
    }
}

/// Convert 0-based translated AA interval `[aa_start, aa_end)` (exclusive end) in `frame`
/// back to 1-based genomic coordinates `(nt_start, nt_end)` following NCBI BLAST+ conventions:
/// - Plus frames (`+1,+2,+3`): `nt_start < nt_end`
/// - Minus frames (`-1,-2,-3`): `nt_start > nt_end`
#[inline]
pub fn frame_aa_to_nt_coords(nt_len: usize, frame: i8, aa_start: usize, aa_end: usize) -> (usize, usize) {
    let phase = (frame.unsigned_abs() - 1) as usize;
    if frame > 0 {
        let s = 3 * aa_start + phase + 1;
        let e = 3 * aa_end + phase;
        (s, e)
    } else {
        let s = nt_len - (3 * aa_start + phase);
        let e = nt_len - (3 * aa_end + phase) + 1;
        (s, e)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::alphabet::{aa_to_ascii, ascii_to_nt};

    #[test]
    fn standard_code_codons() {
        let gc = genetic_code(1).unwrap();
        let dna: Vec<u8> = b"ATGAAAACCCTGTAA".iter().map(|&c| ascii_to_nt(c)).collect();
        let mut aa = Vec::new();
        translate_frame_scalar(&dna, 1, &gc, &mut aa);
        let s: String = aa.iter().map(|&c| aa_to_ascii(c) as char).collect();
        assert_eq!(s, "MKTL*");
    }

    #[test]
    fn six_frame_coords_match_blast_oracle() {
        // Verified against black-box NCBI tblastn/blastx 2.9.0 probe:
        assert_eq!(frame_aa_to_nt_coords(114, 1, 0, 37), (1, 111));
        assert_eq!(frame_aa_to_nt_coords(117, 2, 0, 37), (2, 112));
        assert_eq!(frame_aa_to_nt_coords(117, 3, 0, 37), (3, 113));
        assert_eq!(frame_aa_to_nt_coords(116, -1, 0, 37), (116, 6));
        assert_eq!(frame_aa_to_nt_coords(116, -2, 0, 37), (115, 5));
        assert_eq!(frame_aa_to_nt_coords(116, -3, 0, 37), (114, 4));
    }

    #[test]
    fn invalid_gencode_fails_closed() {
        assert!(genetic_code(0).is_err());
        assert!(genetic_code(7).is_err());
        assert!(genetic_code(99).is_err());
        assert!(genetic_code(11).is_ok());
    }
}
