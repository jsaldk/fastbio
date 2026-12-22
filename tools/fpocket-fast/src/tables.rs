//! Chemistry tables used by fpocket 4.0 (periodic table, amino-acid scales,
//! residue classes), reproduced verbatim.

pub use crate::hetatm_table::KEEP_HETATM;

pub static PTE_SYMBOL: [&[u8]; 112] = [
    b"X", b"H", b"He", b"Li", b"Be", b"B", b"C", b"N", b"O", b"F", b"Ne", b"Na", b"Mg", b"Al",
    b"Si", b"P", b"S", b"Cl", b"Ar", b"K", b"Ca", b"Sc", b"Ti", b"V", b"Cr", b"Mn", b"Fe", b"Co",
    b"Ni", b"Cu", b"Zn", b"Ga", b"Ge", b"As", b"Se", b"Br", b"Kr", b"Rb", b"Sr", b"Y", b"Zr",
    b"Nb", b"Mo", b"Tc", b"Ru", b"Rh", b"Pd", b"Ag", b"Cd", b"In", b"Sn", b"Sb", b"Te", b"I",
    b"Xe", b"Cs", b"Ba", b"La", b"Ce", b"Pr", b"Nd", b"Pm", b"Sm", b"Eu", b"Gd", b"Tb", b"Dy",
    b"Ho", b"Er", b"Tm", b"Yb", b"Lu", b"Hf", b"Ta", b"W", b"Re", b"Os", b"Ir", b"Pt", b"Au",
    b"Hg", b"Tl", b"Pb", b"Bi", b"Po", b"At", b"Rn", b"Fr", b"Ra", b"Ac", b"Th", b"Pa", b"U",
    b"Np", b"Pu", b"Am", b"Cm", b"Bk", b"Cf", b"Es", b"Fm", b"Md", b"No", b"Lr", b"Rf", b"Db",
    b"Sg", b"Bh", b"Hs", b"Mt", b"Ds", b"Rg",
];

pub static PTE_ENEG: [f32; 112] = [
    0.0, 2.1, 0.98, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, -1.0, 0.9, 1.2, 1.5, 1.8, 2.1, 2.5, 3.0,
    -1.0, 0.8, 1.0, 1.3, 1.5, 1.6, 1.6, 1.5, 1.8, 1.8, 1.9, 1.9, 1.6, 1.8, 2.0, 2.2, 2.4, 2.9,
    -1.0, 0.8, 1.0, 1.2, 1.3, 1.6, 2.0, 1.9, 2.2, 2.2, 2.3, 1.9, 1.7, 1.7, 1.8, 2.0, 2.1, 2.6, 2.6,
    0.8, 0.9, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0,
    -1.0, 1.3, 1.5, 1.7, 1.9, 2.2, 2.2, 2.2, 2.4, 1.9, 1.8, 1.8, 1.9, 2.0, 2.2, -1.0, 0.7, 0.9,
    1.1, 1.3, 1.5, 1.7, 1.3, 1.3, 1.3, 1.3, 1.3, 1.3, 1.3, 1.3, 1.3, 1.3, -1.0, -1.0, -1.0, -1.0,
    -1.0, -1.0, -1.0, -1.0, -1.0,
];

pub static PTE_MASS: [f32; 112] = [
    0.00000, 1.00794, 4.00260, 6.941, 9.012182, 10.811, 12.0107, 14.0067, 15.9994, 18.9984032,
    20.1797, 22.989770, 24.3050, 26.981538, 28.0855, 30.973761, 32.065, 35.453, 39.948, 39.0983,
    40.078, 44.955910, 47.867, 50.9415, 51.9961, 54.938049, 55.845, 58.9332, 58.6934, 63.546,
    65.409, 69.723, 72.64, 74.92160, 78.96, 79.904, 83.798, 85.4678, 87.62, 88.90585, 91.224,
    92.90638, 95.94, 98.0, 101.07, 102.90550, 106.42, 107.8682, 112.411, 114.818, 118.710, 121.760,
    127.60, 126.90447, 131.293, 132.90545, 137.327, 138.9055, 140.116, 140.90765, 144.24, 145.0,
    150.36, 151.964, 157.25, 158.92534, 162.500, 164.93032, 167.259, 168.93421, 173.04, 174.967,
    178.49, 180.9479, 183.84, 186.207, 190.23, 192.217, 195.078, 196.96655, 200.59, 204.3833,
    207.2, 208.98038, 209.0, 210.0, 222.0, 223.0, 226.0, 227.0, 232.0381, 231.03588, 238.02891,
    237.0, 244.0, 243.0, 247.0, 247.0, 251.0, 252.0, 257.0, 258.0, 259.0, 262.0, 261.0, 262.0,
    266.0, 264.0, 269.0, 268.0, 271.0, 272.0,
];

pub static PTE_RVDW: [f32; 112] = [
    1.5, 1.2, 1.4, 1.82, 2.0, 2.0, 1.7, 1.55, 1.52, 1.47, 1.54, 2.27, 1.73, 2.0, 2.1, 1.8, 1.8,
    1.75, 1.88, 2.75, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 1.63, 1.4, 1.39, 1.07, 2.0, 1.85,
    1.9, 1.85, 2.02, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 1.63, 1.72, 1.58, 1.93, 2.17,
    2.0, 2.06, 1.98, 2.16, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0,
    2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 1.72, 1.66, 1.55, 1.96, 2.02, 2.0, 2.0, 2.0, 2.0,
    2.0, 2.0, 2.0, 2.0, 2.0, 1.86, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0,
    2.0, 2.0, 2.0, 2.0, 2.0, 2.0,
];

/// fpocket `pte_get_*`: match on toupper(s[0]), tolower(s[1]) against the
/// first two chars of each symbol (NUL padded).
pub fn pte_index(sym: &[u8]) -> Option<usize> {
    let c0 = sym.first().copied().unwrap_or(0).to_ascii_uppercase();
    let c1 = sym.get(1).copied().unwrap_or(0).to_ascii_lowercase();
    for (i, s) in PTE_SYMBOL.iter().enumerate() {
        let s0 = s[0];
        let s1 = if s.len() > 1 { s[1] } else { 0 };
        if s0 == c0 && s1 == c1 {
            return Some(i);
        }
    }
    None
}

pub fn pte_mass(sym: &[u8]) -> f32 {
    pte_index(sym).map(|i| PTE_MASS[i]).unwrap_or(-1.0)
}
pub fn pte_vdw(sym: &[u8]) -> f32 {
    pte_index(sym).map(|i| PTE_RVDW[i]).unwrap_or(-1.0)
}
pub fn pte_eneg(sym: &[u8]) -> f32 {
    pte_index(sym).map(|i| PTE_ENEG[i]).unwrap_or(-1.0)
}

/// Case-insensitive match of a trimmed string against an element list
/// (fpocket `is_valid_element`, full compare).
fn tolower2(s: &[u8]) -> Vec<u8> {
    let mut v = s.to_vec();
    if !v.is_empty() {
        v[0] = v[0].to_ascii_lowercase();
    }
    if v.len() > 1 {
        v[1] = v[1].to_ascii_lowercase();
    }
    v
}

fn trim_spaces(s: &[u8]) -> &[u8] {
    let mut a = 0;
    let mut b = s.len();
    while b > a && s[b - 1] == b' ' {
        b -= 1;
    }
    while a < b && s[a] == b' ' {
        a += 1;
    }
    &s[a..b]
}

pub fn is_valid_element(s: &[u8]) -> bool {
    if s.is_empty() {
        return false;
    }
    let t = tolower2(trim_spaces(s));
    PTE_SYMBOL.iter().any(|e| tolower2(e) == t)
}

fn first_char_in(s: &[u8], set: &[&[u8]]) -> bool {
    if s.is_empty() {
        return false;
    }
    let t = tolower2(trim_spaces(s));
    let c = t.first().copied().unwrap_or(0);
    set.iter().any(|e| e[0].to_ascii_lowercase() == c)
}

pub fn is_valid_prot_element(s: &[u8]) -> bool {
    first_char_in(s, &[b"H", b"C", b"N", b"O", b"S", b"P"])
}
pub fn is_valid_nucl_acid_element(s: &[u8]) -> bool {
    first_char_in(s, &[b"H", b"C", b"N", b"O", b"P"])
}

pub static STD_RES: [&[u8]; 26] = [
    b"GLY", b"LEU", b"ILE", b"TRP", b"MET", b"SER", b"THR", b"LYS", b"ARG", b"ASN", b"GLN", b"GLU",
    b"ASP", b"CYS", b"PRO", b"HIS", b"TYR", b"PHE", b"VAL", b"ALA", b"HIE", b"HID", b"HIP", b"HSD",
    b"HSE", b"HSP",
];
pub static NUCL_RES: [&[u8]; 9] = [b"dG", b"dC", b"dT", b"dA", b"A", b"C", b"T", b"G", b"U"];

/// C strncmp(a, b, 3) == 0 with NUL-terminated semantics.
pub fn strncmp3_eq(a: &[u8], b: &[u8]) -> bool {
    for i in 0..3 {
        let x = a.get(i).copied().unwrap_or(0);
        let y = b.get(i).copied().unwrap_or(0);
        if x != y {
            return false;
        }
        if x == 0 {
            return true;
        }
    }
    true
}

pub fn in_std_res(res: &[u8]) -> bool {
    STD_RES.iter().any(|r| strncmp3_eq(res, r))
}
pub fn in_nucl_acid(res: &[u8]) -> bool {
    NUCL_RES.iter().any(|r| strncmp3_eq(res, r))
}
pub fn in_kept_res(res: &[u8]) -> bool {
    KEEP_HETATM.iter().any(|r| strncmp3_eq(res, r))
}
/// rpdb: ST[i][0..3] == resb[0..3] (byte compare, NUL padded)
pub fn kept_hetatm_bytes(resb: &[u8]) -> bool {
    let g = |s: &[u8], i: usize| s.get(i).copied().unwrap_or(0);
    KEEP_HETATM
        .iter()
        .any(|r| g(r, 0) == g(resb, 0) && g(r, 1) == g(resb, 1) && g(r, 2) == g(resb, 2))
}

/// Amino-acid scale: (volume, hydrophobicity, charge, polarity)
pub static AA: [(f32, f32, i32, i32); 20] = [
    (2.0, 41.0, 0, 0),
    (7.0, -14.0, 1, 1),
    (3.0, -28.0, 0, 1),
    (3.0, -55.0, -1, 1),
    (3.0, 49.0, 0, 0),
    (4.0, -10.0, 0, 1),
    (4.0, -31.0, -1, 1),
    (1.0, 0.0, 0, 0),
    (4.0, 8.0, 1, 1),
    (5.0, 99.0, 0, 0),
    (5.0, 97.0, 0, 0),
    (6.0, -23.0, 1, 1),
    (5.0, 74.0, 0, 0),
    (6.0, 100.0, 0, 0),
    (3.0, -46.0, 0, 0),
    (2.0, -5.0, 0, 1),
    (3.0, 13.0, 0, 1),
    (8.0, 97.0, 0, 1),
    (7.0, 63.0, 0, 1),
    (4.0, 76.0, 0, 0),
];

/// fpocket `set_aa_desc` residue classification (first letters only).
pub fn aa_index(name: &[u8; 8]) -> Option<usize> {
    let (l1, l2, l3) = (name[0], name[1], name[2]);
    Some(match l1 {
        b'A' => {
            if l2 == b'L' {
                0
            } else if l2 == b'R' {
                1
            } else if l2 == b'S' && l3 == b'P' {
                3
            } else {
                2
            }
        }
        b'C' => 4,
        b'G' => {
            if l3 == b'U' {
                6
            } else if l3 == b'Y' {
                7
            } else {
                5
            }
        }
        b'H' => 8,
        b'I' => 9,
        b'L' => {
            if l2 == b'Y' {
                11
            } else {
                10
            }
        }
        b'M' => 12,
        b'P' => {
            if l2 == b'H' {
                13
            } else {
                14
            }
        }
        b'S' => 15,
        b'T' => {
            if l2 == b'H' {
                16
            } else if l2 == b'R' {
                17
            } else {
                18
            }
        }
        b'V' => 19,
        _ => return None,
    })
}

/// van der Waals radii used by the bundled mmCIF (pdbx) reader, indexed by
/// atomic number; these differ from `PTE_RVDW` for a few elements.
pub static PDBX_RVDW: [f32; 112] = [
    0.0, 1.0, 1.4, 1.82, 2.0, 2.0, 1.7, 1.55, 1.52, 1.47, 1.54, 1.36, 1.18, 2.0, 2.1, 1.8, 1.8,
    2.27, 1.88, 1.76, 1.37, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 1.63, 1.4, 1.39, 1.07, 2.0, 1.85,
    1.9, 1.85, 2.02, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 1.63, 1.72, 1.58, 1.93, 2.17,
    2.0, 2.06, 1.98, 2.16, 2.1, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0,
    2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 1.72, 1.66, 1.55, 1.96, 2.02, 2.0, 2.0, 2.0, 2.0,
    2.0, 2.0, 2.0, 2.0, 2.0, 1.86, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0,
    2.0, 2.0, 2.0, 2.0, 2.0, 2.0,
];

/// Case-insensitive element symbol -> atomic number (0 when unknown).
pub fn atomic_number(sym: &[u8]) -> usize {
    if sym.is_empty() || sym.len() > 2 {
        return 0;
    }
    for (i, s) in PTE_SYMBOL.iter().enumerate().skip(1) {
        if s.len() == sym.len() && s.iter().zip(sym).all(|(a, b)| a.eq_ignore_ascii_case(b)) {
            return i;
        }
    }
    0
}
