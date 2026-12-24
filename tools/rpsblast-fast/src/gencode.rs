//! NCBI genetic codes (1-6, 9-16, 21-31) and 6-frame DNA translation for rpstblastn.

use crate::alphabet::ascii_to_ncbistdaa;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Strand {
    Both,
    Plus,
    Minus,
}

#[derive(Clone, Debug)]
pub struct TranslatedFrame {
    pub frame: i8,            // +1, +2, +3, -1, -2, -3
    pub aa_stdaa: Vec<u8>,    // NCBIstdaa encoded translated protein
    pub dna_len: usize,
}

pub fn is_valid_gencode(gc: u32) -> bool {
    matches!(gc, 1..=6 | 9..=16 | 21..=31)
}

/// 64-entry codon table in NCBI order: T=0, C=1, A=2, G=3 -> index = b0*16 + b1*4 + b2.
pub fn gencode_table(gc: u32) -> Result<[u8; 64], String> {
    // Standard code (1)
    let base: &[u8; 64] = b"FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG";
    let mut t = *base;
    let set = |tbl: &mut [u8; 64], codon: &[u8; 3], aa: u8| {
        let idx = base2(codon[0]) * 16 + base2(codon[1]) * 4 + base2(codon[2]);
        tbl[idx] = aa;
    };
    match gc {
        1 => {}
        2 => {
            // Vertebrate Mitochondrial
            set(&mut t, b"AGA", b'*');
            set(&mut t, b"AGG", b'*');
            set(&mut t, b"ATA", b'M');
            set(&mut t, b"TGA", b'W');
        }
        3 => {
            // Yeast Mitochondrial
            set(&mut t, b"ATA", b'M');
            set(&mut t, b"CTT", b'T');
            set(&mut t, b"CTC", b'T');
            set(&mut t, b"CTA", b'T');
            set(&mut t, b"CTG", b'T');
            set(&mut t, b"TGA", b'W');
        }
        4 => {
            // Mold, Protozoan, Coelenterate Mitochondrial / Mycoplasma
            set(&mut t, b"TGA", b'W');
        }
        5 => {
            // Invertebrate Mitochondrial
            set(&mut t, b"AGA", b'S');
            set(&mut t, b"AGG", b'S');
            set(&mut t, b"ATA", b'M');
            set(&mut t, b"TGA", b'W');
        }
        6 => {
            // Ciliate, Dasycladacean and Hexamita Nuclear
            set(&mut t, b"TAA", b'Q');
            set(&mut t, b"TAG", b'Q');
        }
        9 => {
            // Echinoderm and Flatworm Mitochondrial
            set(&mut t, b"AAA", b'N');
            set(&mut t, b"AGA", b'S');
            set(&mut t, b"AGG", b'S');
            set(&mut t, b"TGA", b'W');
        }
        10 => {
            // Euplotid Nuclear
            set(&mut t, b"TGA", b'C');
        }
        11 => {
            // Bacterial, Archaeal and Plant Plastid (same sense codons as 1)
        }
        12 => {
            // Alternative Yeast Nuclear
            set(&mut t, b"CTG", b'S');
        }
        13 => {
            // Ascidian Mitochondrial
            set(&mut t, b"AGA", b'G');
            set(&mut t, b"AGG", b'G');
            set(&mut t, b"ATA", b'M');
            set(&mut t, b"TGA", b'W');
        }
        14 => {
            // Alternative Flatworm Mitochondrial
            set(&mut t, b"AAA", b'N');
            set(&mut t, b"AGA", b'S');
            set(&mut t, b"AGG", b'S');
            set(&mut t, b"TAA", b'Y');
            set(&mut t, b"TGA", b'W');
        }
        15 => {
            // Blepharisma Nuclear
            set(&mut t, b"TAG", b'Q');
        }
        16 => {
            // Chlorophycean Mitochondrial
            set(&mut t, b"TAG", b'L');
        }
        21 => {
            // Trematode Mitochondrial
            set(&mut t, b"TGA", b'W');
            set(&mut t, b"ATA", b'M');
            set(&mut t, b"AGA", b'S');
            set(&mut t, b"AGG", b'S');
            set(&mut t, b"AAA", b'N');
        }
        22 => {
            // Scenedesmus obliquus Mitochondrial
            set(&mut t, b"TCA", b'*');
            set(&mut t, b"TAG", b'L');
        }
        23 => {
            // Thraustochytrium Mitochondrial
            set(&mut t, b"TTA", b'*');
        }
        24 => {
            // Rhabdopleuridae Mitochondrial
            set(&mut t, b"AGA", b'S');
            set(&mut t, b"AGG", b'K');
            set(&mut t, b"TGA", b'W');
        }
        25 => {
            // Candidate Division SR1 and Gracilibacteria
            set(&mut t, b"TGA", b'G');
        }
        26 => {
            // Pachysolen tannophilus Nuclear
            set(&mut t, b"CTG", b'A');
        }
        27 => {
            // Karyorelict Nuclear
            set(&mut t, b"TAG", b'Q');
            set(&mut t, b"TAA", b'Q');
            set(&mut t, b"TGA", b'W');
        }
        28 => {
            // Condylostoma Nuclear
            set(&mut t, b"TAA", b'Q');
            set(&mut t, b"TAG", b'Q');
            set(&mut t, b"TGA", b'W');
        }
        29 => {
            // Mesodinium Nuclear
            set(&mut t, b"TAA", b'Y');
            set(&mut t, b"TAG", b'Y');
        }
        30 => {
            // Peritrich Nuclear
            set(&mut t, b"TAA", b'E');
            set(&mut t, b"TAG", b'E');
        }
        31 => {
            // Blastocrithidia Nuclear
            set(&mut t, b"TGA", b'W');
            set(&mut t, b"TAA", b'E');
            set(&mut t, b"TAG", b'E');
        }
        _ => {
            return Err(format!(
                "invalid genetic code {gc} (valid: 1-6, 9-16, 21-31)"
            ));
        }
    }
    Ok(t)
}

#[inline]
fn base2(b: u8) -> usize {
    match b.to_ascii_uppercase() {
        b'T' | b'U' => 0,
        b'C' => 1,
        b'A' => 2,
        b'G' => 3,
        _ => 4,
    }
}

#[inline]
fn rc_base(b: u8) -> u8 {
    match b.to_ascii_uppercase() {
        b'A' => b'T',
        b'T' | b'U' => b'A',
        b'C' => b'G',
        b'G' => b'C',
        b'R' => b'Y',
        b'Y' => b'R',
        b'S' => b'S',
        b'W' => b'W',
        b'K' => b'M',
        b'M' => b'K',
        b'B' => b'V',
        b'V' => b'B',
        b'D' => b'H',
        b'H' => b'D',
        _ => b'N',
    }
}

pub fn translate_dna(dna: &[u8], gencode: u32, strand: Strand) -> Result<Vec<TranslatedFrame>, String> {
    let tbl = gencode_table(gencode)?;
    let dna_len = dna.len();
    let mut frames = Vec::with_capacity(6);

    let translate_one = |seq: &[u8], shift: usize| -> Vec<u8> {
        if seq.len() < shift + 3 {
            return Vec::new();
        }
        let n_codons = (seq.len() - shift) / 3;
        let mut out = Vec::with_capacity(n_codons);
        for i in 0..n_codons {
            let p = shift + i * 3;
            let b0 = base2(seq[p]);
            let b1 = base2(seq[p + 1]);
            let b2 = base2(seq[p + 2]);
            let aa = if b0 < 4 && b1 < 4 && b2 < 4 {
                tbl[b0 * 16 + b1 * 4 + b2]
            } else {
                b'X'
            };
            out.push(ascii_to_ncbistdaa(aa));
        }
        out
    };

    if matches!(strand, Strand::Both | Strand::Plus) {
        for shift in 0..3 {
            frames.push(TranslatedFrame {
                frame: (shift + 1) as i8,
                aa_stdaa: translate_one(dna, shift),
                dna_len,
            });
        }
    }

    if matches!(strand, Strand::Both | Strand::Minus) {
        let rc: Vec<u8> = dna.iter().rev().map(|&b| rc_base(b)).collect();
        for shift in 0..3 {
            frames.push(TranslatedFrame {
                frame: -((shift + 1) as i8),
                aa_stdaa: translate_one(&rc, shift),
                dna_len,
            });
        }
    }

    Ok(frames)
}

/// Convert 0-based inclusive protein coordinates `[aa_start..=aa_end]` in `frame`
/// into 1-based BLAST nucleotide coordinates `(qstart, qend)`.
/// Minus strand returns `qstart > qend` matching NCBI BLAST+ rpstblastn.
#[inline]
pub fn frame_aa_to_dna_coords(
    frame: i8,
    dna_len: usize,
    aa_start: usize,
    aa_end: usize,
) -> (usize, usize) {
    if frame > 0 {
        let shift = (frame - 1) as usize;
        let qstart = shift + aa_start * 3 + 1;
        let qend = shift + aa_end * 3 + 3;
        (qstart, qend)
    } else {
        let shift = ((-frame) - 1) as usize;
        let qstart = dna_len - (shift + aa_start * 3);
        let qend = dna_len - (shift + aa_end * 3 + 2);
        (qstart, qend)
    }
}
