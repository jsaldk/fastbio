use crate::types::{
    Gene, GeneType, ATBOND, BASE_AMBIG, BASE_C, BASE_G, BASE_NOBASE, BASE_T, NAMINOACID, NGENECODE,
};

pub const PHE: usize = 0;
pub const VAL: usize = 1;
pub const LEU: usize = 2;
pub const ILE: usize = 3;
pub const CYS: usize = 4;
pub const GLY: usize = 5;
pub const ARG: usize = 6;
pub const SER: usize = 7;
pub const ALA: usize = 8;
pub const PRO: usize = 9;
pub const THR: usize = 10;
pub const TYR: usize = 11;
pub const ASP: usize = 12;
pub const HIS: usize = 13;
pub const ASN: usize = 14;
pub const MET: usize = 15;
pub const TRP: usize = 16;
pub const GLU: usize = 17;
pub const GLN: usize = 18;
pub const LYS: usize = 19;
pub const STOP: usize = 20;
pub const SEC: usize = 21;
pub const PYL: usize = 22;

pub const AAPOLARITY: &[u8; NAMINOACID] = b"NNNNPNPPNNPNPPPNNPPP***????";
pub const AALETTER: &[u8; NAMINOACID] = b"FVLICGRSAPTYDHNMWEQK***????";

pub const AANAME: [&str; NAMINOACID] = [
    "Phe",
    "Val",
    "Leu",
    "Ile",
    "Cys",
    "Gly",
    "Arg",
    "Ser",
    "Ala",
    "Pro",
    "Thr",
    "Tyr",
    "Asp",
    "His",
    "Asn",
    "Met",
    "Trp",
    "Glu",
    "Gln",
    "Lys",
    "Stop",
    "seC",
    "Pyl",
    "(Arg|Stop|Ser|Gly)",
    "(Ile|Met)",
    "(Stop|Trp)",
    "(Lys|Asn)",
];

pub const GENECODE_NAME: [&str; NGENECODE] = [
    "composite Metazoan Mitochondrial",
    "standard",
    "Vertebrate Mitochondrial",
    "Yeast Mitochondrial",
    "Mold/Protozoan/Coelenterate Mitochondrial",
    "Invertebrate Mitochondrial",
    "Ciliate",
    "deleted -> standard",
    "deleted -> standard",
    "Echinoderm/Flatworm Mitochondrial",
    "Euplotid",
    "Bacterial/Plant Chloroplast",
    "Alternative Yeast",
    "Ascidian Mitochondrial",
    "Alternative Flatworm Mitochondrial",
    "Blepharisma",
    "Chlorophycean Mitochondrial",
    "deleted -> standard",
    "deleted -> standard",
    "deleted -> standard",
    "deleted -> standard",
    "Trematode Mitochondrial",
    "Scenedesmus obliquus Mitochondrial",
    "Thraustochytrium Mitochondrial",
];

pub const GENECODE_TAG: [&str; NGENECODE] = [
    "MET", "STD", "VERT", "YEAST", "PROT", "INVERT", "CILIATE", "DELETED", "DELETED", "FLATWORM",
    "EUPLOT", "BACT", "ALTYEAST", "ASCID", "ALTFLAT", "BLEP", "CHLOROPH", "DELETED", "DELETED",
    "DELETED", "DELETED", "TREM", "SCEN", "THRAUST",
];

pub const DEFAULT_AAMAP: [[usize; 64]; NGENECODE] = [
    // 0: composite metazoan mt
    [
        PHE, VAL, LEU, ILE, CYS, GLY, ARG, SER, SER, ALA, PRO, THR, TYR, ASP, HIS, ASN, LEU, VAL,
        LEU, MET, TRP, GLY, ARG, 23, SER, ALA, PRO, THR, PYL, GLU, GLN, LYS, PHE, VAL, LEU, ILE,
        CYS, GLY, ARG, SER, SER, ALA, PRO, THR, TYR, ASP, HIS, ASN, LEU, VAL, LEU, 24, 25, GLY,
        ARG, 23, SER, ALA, PRO, THR, STOP, GLU, GLN, 26,
    ],
    // 1: standard
    [
        PHE, VAL, LEU, ILE, CYS, GLY, ARG, SER, SER, ALA, PRO, THR, TYR, ASP, HIS, ASN, LEU, VAL,
        LEU, MET, TRP, GLY, ARG, ARG, SER, ALA, PRO, THR, PYL, GLU, GLN, LYS, PHE, VAL, LEU, ILE,
        CYS, GLY, ARG, SER, SER, ALA, PRO, THR, TYR, ASP, HIS, ASN, LEU, VAL, LEU, ILE, SEC, GLY,
        ARG, ARG, SER, ALA, PRO, THR, STOP, GLU, GLN, LYS,
    ],
    // 2: vertebrate mt
    [
        PHE, VAL, LEU, ILE, CYS, GLY, ARG, SER, SER, ALA, PRO, THR, TYR, ASP, HIS, ASN, LEU, VAL,
        LEU, MET, TRP, GLY, ARG, STOP, SER, ALA, PRO, THR, PYL, GLU, GLN, LYS, PHE, VAL, LEU, ILE,
        CYS, GLY, ARG, SER, SER, ALA, PRO, THR, TYR, ASP, HIS, ASN, LEU, VAL, LEU, MET, TRP, GLY,
        ARG, STOP, SER, ALA, PRO, THR, STOP, GLU, GLN, LYS,
    ],
    // 3: yeast mt
    [
        PHE, VAL, THR, ILE, CYS, GLY, ARG, SER, SER, ALA, PRO, THR, TYR, ASP, HIS, ASN, LEU, VAL,
        THR, MET, TRP, GLY, ARG, ARG, SER, ALA, PRO, THR, PYL, GLU, GLN, LYS, PHE, VAL, THR, ILE,
        CYS, GLY, ARG, SER, SER, ALA, PRO, THR, TYR, ASP, HIS, ASN, LEU, VAL, THR, MET, TRP, GLY,
        ARG, ARG, SER, ALA, PRO, THR, STOP, GLU, GLN, LYS,
    ],
    // 4: mold, protozoan, coelenterate mt
    [
        PHE, VAL, LEU, ILE, CYS, GLY, ARG, SER, SER, ALA, PRO, THR, TYR, ASP, HIS, ASN, LEU, VAL,
        LEU, MET, TRP, GLY, ARG, ARG, SER, ALA, PRO, THR, PYL, GLU, GLN, LYS, PHE, VAL, LEU, ILE,
        CYS, GLY, ARG, SER, SER, ALA, PRO, THR, TYR, ASP, HIS, ASN, LEU, VAL, LEU, ILE, TRP, GLY,
        ARG, ARG, SER, ALA, PRO, THR, STOP, GLU, GLN, LYS,
    ],
    // 5: invertebrate mt
    [
        PHE, VAL, LEU, ILE, CYS, GLY, ARG, SER, SER, ALA, PRO, THR, TYR, ASP, HIS, ASN, LEU, VAL,
        LEU, MET, TRP, GLY, ARG, SER, SER, ALA, PRO, THR, PYL, GLU, GLN, LYS, PHE, VAL, LEU, ILE,
        CYS, GLY, ARG, SER, SER, ALA, PRO, THR, TYR, ASP, HIS, ASN, LEU, VAL, LEU, MET, TRP, GLY,
        ARG, SER, SER, ALA, PRO, THR, STOP, GLU, GLN, LYS,
    ],
    // 6: ciliate
    [
        PHE, VAL, LEU, ILE, CYS, GLY, ARG, SER, SER, ALA, PRO, THR, TYR, ASP, HIS, ASN, LEU, VAL,
        LEU, MET, TRP, GLY, ARG, ARG, SER, ALA, PRO, THR, GLN, GLU, GLN, LYS, PHE, VAL, LEU, ILE,
        CYS, GLY, ARG, SER, SER, ALA, PRO, THR, TYR, ASP, HIS, ASN, LEU, VAL, LEU, ILE, SEC, GLY,
        ARG, ARG, SER, ALA, PRO, THR, GLN, GLU, GLN, LYS,
    ],
    // 7: deleted -> standard
    [
        PHE, VAL, LEU, ILE, CYS, GLY, ARG, SER, SER, ALA, PRO, THR, TYR, ASP, HIS, ASN, LEU, VAL,
        LEU, MET, TRP, GLY, ARG, ARG, SER, ALA, PRO, THR, PYL, GLU, GLN, LYS, PHE, VAL, LEU, ILE,
        CYS, GLY, ARG, SER, SER, ALA, PRO, THR, TYR, ASP, HIS, ASN, LEU, VAL, LEU, ILE, SEC, GLY,
        ARG, ARG, SER, ALA, PRO, THR, STOP, GLU, GLN, LYS,
    ],
    // 8: deleted -> standard
    [
        PHE, VAL, LEU, ILE, CYS, GLY, ARG, SER, SER, ALA, PRO, THR, TYR, ASP, HIS, ASN, LEU, VAL,
        LEU, MET, TRP, GLY, ARG, ARG, SER, ALA, PRO, THR, PYL, GLU, GLN, LYS, PHE, VAL, LEU, ILE,
        CYS, GLY, ARG, SER, SER, ALA, PRO, THR, TYR, ASP, HIS, ASN, LEU, VAL, LEU, ILE, SEC, GLY,
        ARG, ARG, SER, ALA, PRO, THR, STOP, GLU, GLN, LYS,
    ],
    // 9: echinoderm and flatworm mt
    [
        PHE, VAL, LEU, ILE, CYS, GLY, ARG, SER, SER, ALA, PRO, THR, TYR, ASP, HIS, ASN, LEU, VAL,
        LEU, MET, TRP, GLY, ARG, SER, SER, ALA, PRO, THR, PYL, GLU, GLN, LYS, PHE, VAL, LEU, ILE,
        CYS, GLY, ARG, SER, SER, ALA, PRO, THR, TYR, ASP, HIS, ASN, LEU, VAL, LEU, ILE, TRP, GLY,
        ARG, SER, SER, ALA, PRO, THR, STOP, GLU, GLN, ASN,
    ],
    // 10: euplotid
    [
        PHE, VAL, LEU, ILE, CYS, GLY, ARG, SER, SER, ALA, PRO, THR, TYR, ASP, HIS, ASN, LEU, VAL,
        LEU, MET, TRP, GLY, ARG, ARG, SER, ALA, PRO, THR, PYL, GLU, GLN, LYS, PHE, VAL, LEU, ILE,
        CYS, GLY, ARG, SER, SER, ALA, PRO, THR, TYR, ASP, HIS, ASN, LEU, VAL, LEU, ILE, CYS, GLY,
        ARG, ARG, SER, ALA, PRO, THR, STOP, GLU, GLN, LYS,
    ],
    // 11: bacterial and plant chloroplast
    [
        PHE, VAL, LEU, ILE, CYS, GLY, ARG, SER, SER, ALA, PRO, THR, TYR, ASP, HIS, ASN, LEU, VAL,
        SER, MET, TRP, GLY, ARG, ARG, SER, ALA, PRO, THR, PYL, GLU, GLN, LYS, PHE, VAL, LEU, ILE,
        CYS, GLY, ARG, SER, SER, ALA, PRO, THR, TYR, ASP, HIS, ASN, LEU, VAL, LEU, ILE, SEC, GLY,
        ARG, ARG, SER, ALA, PRO, THR, STOP, GLU, GLN, LYS,
    ],
    // 12: alternate yeast
    [
        PHE, VAL, LEU, ILE, CYS, GLY, ARG, SER, SER, ALA, PRO, THR, TYR, ASP, HIS, ASN, LEU, VAL,
        SER, MET, TRP, GLY, ARG, ARG, SER, ALA, PRO, THR, PYL, GLU, GLN, LYS, PHE, VAL, LEU, ILE,
        CYS, GLY, ARG, SER, SER, ALA, PRO, THR, TYR, ASP, HIS, ASN, LEU, VAL, LEU, ILE, SEC, GLY,
        ARG, ARG, SER, ALA, PRO, THR, STOP, GLU, GLN, LYS,
    ],
    // 13: ascidian mt
    [
        PHE, VAL, LEU, ILE, CYS, GLY, ARG, SER, SER, ALA, PRO, THR, TYR, ASP, HIS, ASN, LEU, VAL,
        LEU, MET, TRP, GLY, ARG, GLY, SER, ALA, PRO, THR, PYL, GLU, GLN, LYS, PHE, VAL, LEU, ILE,
        CYS, GLY, ARG, SER, SER, ALA, PRO, THR, TYR, ASP, HIS, ASN, LEU, VAL, LEU, MET, TRP, GLY,
        ARG, GLY, SER, ALA, PRO, THR, STOP, GLU, GLN, LYS,
    ],
    // 14: alternate flatworm mt
    [
        PHE, VAL, LEU, ILE, CYS, GLY, ARG, SER, SER, ALA, PRO, THR, TYR, ASP, HIS, ASN, LEU, VAL,
        LEU, MET, TRP, GLY, ARG, SER, SER, ALA, PRO, THR, PYL, GLU, GLN, LYS, PHE, VAL, LEU, ILE,
        CYS, GLY, ARG, SER, SER, ALA, PRO, THR, TYR, ASP, HIS, ASN, LEU, VAL, LEU, ILE, TRP, GLY,
        ARG, SER, SER, ALA, PRO, THR, TYR, GLU, GLN, ASN,
    ],
    // 15: blepharisma
    [
        PHE, VAL, LEU, ILE, CYS, GLY, ARG, SER, SER, ALA, PRO, THR, TYR, ASP, HIS, ASN, LEU, VAL,
        LEU, MET, TRP, GLY, ARG, ARG, SER, ALA, PRO, THR, GLN, GLU, GLN, LYS, PHE, VAL, LEU, ILE,
        CYS, GLY, ARG, SER, SER, ALA, PRO, THR, TYR, ASP, HIS, ASN, LEU, VAL, LEU, ILE, SEC, GLY,
        ARG, ARG, SER, ALA, PRO, THR, STOP, GLU, GLN, LYS,
    ],
    // 16: chlorophycean mt
    [
        PHE, VAL, LEU, ILE, CYS, GLY, ARG, SER, SER, ALA, PRO, THR, TYR, ASP, HIS, ASN, LEU, VAL,
        LEU, MET, TRP, GLY, ARG, ARG, SER, ALA, PRO, THR, LEU, GLU, GLN, LYS, PHE, VAL, LEU, ILE,
        CYS, GLY, ARG, SER, SER, ALA, PRO, THR, TYR, ASP, HIS, ASN, LEU, VAL, LEU, ILE, SEC, GLY,
        ARG, ARG, SER, ALA, PRO, THR, STOP, GLU, GLN, LYS,
    ],
    // 17..20: deleted -> standard
    [
        PHE, VAL, LEU, ILE, CYS, GLY, ARG, SER, SER, ALA, PRO, THR, TYR, ASP, HIS, ASN, LEU, VAL,
        LEU, MET, TRP, GLY, ARG, ARG, SER, ALA, PRO, THR, PYL, GLU, GLN, LYS, PHE, VAL, LEU, ILE,
        CYS, GLY, ARG, SER, SER, ALA, PRO, THR, TYR, ASP, HIS, ASN, LEU, VAL, LEU, ILE, SEC, GLY,
        ARG, ARG, SER, ALA, PRO, THR, STOP, GLU, GLN, LYS,
    ],
    [
        PHE, VAL, LEU, ILE, CYS, GLY, ARG, SER, SER, ALA, PRO, THR, TYR, ASP, HIS, ASN, LEU, VAL,
        LEU, MET, TRP, GLY, ARG, ARG, SER, ALA, PRO, THR, PYL, GLU, GLN, LYS, PHE, VAL, LEU, ILE,
        CYS, GLY, ARG, SER, SER, ALA, PRO, THR, TYR, ASP, HIS, ASN, LEU, VAL, LEU, ILE, SEC, GLY,
        ARG, ARG, SER, ALA, PRO, THR, STOP, GLU, GLN, LYS,
    ],
    [
        PHE, VAL, LEU, ILE, CYS, GLY, ARG, SER, SER, ALA, PRO, THR, TYR, ASP, HIS, ASN, LEU, VAL,
        LEU, MET, TRP, GLY, ARG, ARG, SER, ALA, PRO, THR, PYL, GLU, GLN, LYS, PHE, VAL, LEU, ILE,
        CYS, GLY, ARG, SER, SER, ALA, PRO, THR, TYR, ASP, HIS, ASN, LEU, VAL, LEU, ILE, SEC, GLY,
        ARG, ARG, SER, ALA, PRO, THR, STOP, GLU, GLN, LYS,
    ],
    [
        PHE, VAL, LEU, ILE, CYS, GLY, ARG, SER, SER, ALA, PRO, THR, TYR, ASP, HIS, ASN, LEU, VAL,
        LEU, MET, TRP, GLY, ARG, ARG, SER, ALA, PRO, THR, PYL, GLU, GLN, LYS, PHE, VAL, LEU, ILE,
        CYS, GLY, ARG, SER, SER, ALA, PRO, THR, TYR, ASP, HIS, ASN, LEU, VAL, LEU, ILE, SEC, GLY,
        ARG, ARG, SER, ALA, PRO, THR, STOP, GLU, GLN, LYS,
    ],
    // 21: trematode mt
    [
        PHE, VAL, LEU, ILE, CYS, GLY, ARG, SER, SER, ALA, PRO, THR, TYR, ASP, HIS, ASN, LEU, VAL,
        LEU, MET, TRP, GLY, ARG, SER, SER, ALA, PRO, THR, PYL, GLU, GLN, LYS, PHE, VAL, LEU, ILE,
        CYS, GLY, ARG, SER, SER, ALA, PRO, THR, TYR, ASP, HIS, ASN, LEU, VAL, LEU, MET, TRP, GLY,
        ARG, SER, SER, ALA, PRO, THR, STOP, GLU, GLN, LYS,
    ],
    // 22: scenedesmus obliquus mt
    [
        PHE, VAL, LEU, ILE, CYS, GLY, ARG, SER, SER, ALA, PRO, THR, TYR, ASP, HIS, ASN, LEU, VAL,
        LEU, MET, TRP, GLY, ARG, ARG, SER, ALA, PRO, THR, LEU, GLU, GLN, LYS, PHE, VAL, LEU, ILE,
        CYS, GLY, ARG, SER, SER, ALA, PRO, THR, TYR, ASP, HIS, ASN, LEU, VAL, LEU, ILE, SEC, GLY,
        ARG, ARG, STOP, ALA, PRO, THR, STOP, GLU, GLN, LYS,
    ],
    // 23: thraustochytrium mt
    [
        PHE, VAL, LEU, ILE, CYS, GLY, ARG, SER, SER, ALA, PRO, THR, TYR, ASP, HIS, ASN, LEU, VAL,
        SER, MET, TRP, GLY, ARG, ARG, SER, ALA, PRO, THR, PYL, GLU, GLN, LYS, PHE, VAL, LEU, ILE,
        CYS, GLY, ARG, SER, SER, ALA, PRO, THR, TYR, ASP, HIS, ASN, STOP, VAL, LEU, ILE, SEC, GLY,
        ARG, ARG, SER, ALA, PRO, THR, STOP, GLU, GLN, LYS,
    ],
];

pub const BP: [[i32; 6]; 6] = [
    [0, 0, 0, 1, 1, 0],
    [0, 0, 1, 0, 1, 0],
    [0, 1, 0, 1, 1, 0],
    [1, 0, 1, 0, 1, 0],
    [1, 1, 1, 1, 1, 0],
    [0, 0, 0, 0, 0, 0],
];

pub const VBP: [[u32; 6]; 6] = [
    [0, 0, 1, 4, 4, 0],
    [0, 0, 4, 0, 4, 0],
    [1, 4, 0, 2, 4, 0],
    [4, 0, 2, 0, 4, 0],
    [4, 4, 4, 4, 4, 0],
    [0, 0, 0, 0, 0, 0],
];

pub const BEM: [[f64; 6]; 6] = [
    [-2.144, -0.428, -2.144, ATBOND, 0.000, 0.000],
    [-0.428, -2.144, 3.000, -2.144, 0.000, 0.000],
    [-2.144, 3.000, -2.144, 1.286, 0.000, 0.000],
    [ATBOND, -2.144, 1.286, -0.428, 0.000, 0.000],
    [0.000, 0.000, 0.000, 0.000, 0.000, 0.000],
    [0.000, 0.000, 0.000, 0.000, 0.000, 0.000],
];

pub const DFEM: [[f64; 6]; 6] = [
    [-4.000, -4.000, -4.000, ATBOND, 0.000, 0.000],
    [-4.000, -4.000, 3.000, -4.000, 0.000, 0.000],
    [-4.000, 3.000, -4.000, 1.286, 0.000, 0.000],
    [ATBOND, -4.000, 1.286, -4.000, 0.000, 0.000],
    [0.000, 0.000, 0.000, 0.000, 0.000, 0.000],
    [0.000, 0.000, 0.000, 0.000, 0.000, 0.000],
];

pub const CBEM: [[f64; 6]; 6] = [
    [-1.072, -0.214, -1.072, 2.0 * ATBOND, 0.000, 0.000],
    [-0.214, -1.072, 6.000, -1.072, 0.000, 0.000],
    [-1.072, 6.000, -1.072, 3.400, 0.000, 0.000],
    [2.0 * ATBOND, -1.072, 3.400, -0.214, 0.000, 0.000],
    [0.000, 0.000, 0.000, 0.000, 0.000, 0.000],
    [0.000, 0.000, 0.000, 0.000, 0.000, 0.000],
];

pub const TMBEM: [[f64; 6]; 6] = [
    [-1.072, -0.214, -1.072, ATBOND, 0.000, 0.000],
    [-0.214, -1.072, 3.000, -1.072, 0.000, 0.000],
    [-1.072, 3.000, -1.072, 1.286, 0.000, 0.000],
    [ATBOND, -1.072, 1.286, -0.214, 0.000, 0.000],
    [0.000, 0.000, 0.000, 0.000, 0.000, 0.000],
    [0.000, 0.000, 0.000, 0.000, 0.000, 0.000],
];

#[inline]
pub fn cbase(c: i8) -> char {
    const BASE: [char; 6] = ['a', 'c', 'g', 't', '.', '.'];
    if c < 0 {
        '#'
    } else if (c as u8) > BASE_NOBASE {
        (c as u8) as char
    } else {
        BASE[c as usize]
    }
}

#[inline]
pub fn cpbase(c: i8) -> char {
    const BASE: [char; 6] = ['A', 'C', 'G', 'T', '.', '.'];
    if c < 0 {
        '#'
    } else if (c as u8) > BASE_NOBASE {
        (c as u8) as char
    } else {
        BASE[c as usize]
    }
}

#[inline]
pub fn aa_name<'a>(anticodon: &[i8], geneticcode: usize, aamap: &[[usize; 64]; NGENECODE]) -> &'a str {
    if anticodon.len() < 3 {
        return "???";
    }
    let p1 = anticodon[0];
    let p2 = anticodon[1];
    let p3 = anticodon[2];
    if p1 < 0 || p2 < 0 || p3 < 0 || p1 >= BASE_AMBIG as i8 || p2 >= BASE_AMBIG as i8 || p3 >= BASE_AMBIG as i8 {
        return "???";
    }
    let idx = ((p1 as usize) << 4) + ((p2 as usize) << 2) + (p3 as usize);
    AANAME[aamap[geneticcode][idx]]
}

#[inline]
pub fn translate_codon<'a>(codon: &[i8], geneticcode: usize, aamap: &[[usize; 64]; NGENECODE]) -> &'a str {
    if codon.len() < 3 {
        return "???";
    }
    let p1 = codon[0];
    let p2 = codon[1];
    let p3 = codon[2];
    if p1 < 0 || p2 < 0 || p3 < 0 || p1 >= BASE_AMBIG as i8 || p2 >= BASE_AMBIG as i8 || p3 >= BASE_AMBIG as i8 {
        return "???";
    }
    let idx = ((3 - p3 as usize) << 4) + ((3 - p2 as usize) << 2) + (3 - p1 as usize);
    let mut aa = aamap[geneticcode][idx];
    if aa == SEC || aa == PYL {
        aa = STOP;
    }
    AANAME[aa]
}

#[inline]
pub fn ltranslate_codon(codon: &[i8], g: &Gene, geneticcode: usize, aamap: &[[usize; 64]; NGENECODE]) -> char {
    let code = if g.genetype == GeneType::Cds {
        g.asst as usize
    } else {
        geneticcode
    };
    if codon.len() < 3 {
        return '?';
    }
    let p1 = codon[0];
    let p2 = codon[1];
    let p3 = codon[2];
    if p1 < 0 || p2 < 0 || p3 < 0 || p1 >= BASE_AMBIG as i8 || p2 >= BASE_AMBIG as i8 || p3 >= BASE_AMBIG as i8 {
        return '?';
    }
    let idx = ((3 - p3 as usize) << 4) + ((3 - p2 as usize) << 2) + (3 - p1 as usize);
    AALETTER[aamap[code][idx]] as char
}

#[inline]
pub fn ptranslate_codon(codon: &[i8], geneticcode: usize, aamap: &[[usize; 64]; NGENECODE]) -> char {
    if codon.len() < 3 {
        return '?';
    }
    let p1 = codon[0];
    let p2 = codon[1];
    let p3 = codon[2];
    if p1 < 0 || p2 < 0 || p3 < 0 || p1 >= BASE_AMBIG as i8 || p2 >= BASE_AMBIG as i8 || p3 >= BASE_AMBIG as i8 {
        return '?';
    }
    let idx = ((3 - p3 as usize) << 4) + ((3 - p2 as usize) << 2) + (3 - p1 as usize);
    AAPOLARITY[aamap[geneticcode][idx]] as char
}

pub fn gc_content(g: &Gene) -> f64 {
    let mut ngc = 0.0f64;
    if g.nintron > 0 && g.asst == 0 {
        let intron = g.intron as usize;
        let nintron = g.nintron as usize;
        for &b in &g.eseq[..intron.min(g.eseq.len())] {
            if b == BASE_C as i8 || b == BASE_G as i8 {
                ngc += 1.0;
            }
        }
        let s2 = intron + nintron;
        let e2 = (g.nbase + nintron).min(g.eseq.len());
        if s2 < e2 {
            for &b in &g.eseq[s2..e2] {
                if b == BASE_C as i8 || b == BASE_G as i8 {
                    ngc += 1.0;
                }
            }
        }
    } else {
        for &b in &g.seq[..g.nbase.min(g.seq.len())] {
            if b == BASE_C as i8 || b == BASE_G as i8 {
                ngc += 1.0;
            }
        }
    }
    ngc / (g.nbase as f64)
}

#[inline]
pub fn pseudogene(g: &Gene) -> bool {
    if g.energy < 100.0 {
        return true;
    }
    if g.genetype == GeneType::TRna && g.cloop != 7 {
        return true;
    }
    false
}

#[inline]
pub fn base_to_u8(b: i8) -> u8 {
    if b < 0 {
        BASE_NOBASE
    } else {
        (b as u8).min(BASE_NOBASE)
    }
}

#[inline]
pub fn is_valid_base(b: i8) -> bool {
    b >= 0 && (b as u8) <= BASE_T
}
