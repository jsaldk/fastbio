//! Standard FreeSASA 2.2.1 atomic radii & class tables:
//! ProtOr (default), NACCESS, and OONS, plus element-based VdW fallback
//! and tripeptide RSA reference areas.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClassifierKind {
    ProtOr,
    Naccess,
    Oons,
}

impl ClassifierKind {
    pub fn name(self) -> &'static str {
        match self {
            ClassifierKind::ProtOr => "ProtOr",
            ClassifierKind::Naccess => "NACCESS",
            ClassifierKind::Oons => "OONS",
        }
    }

    pub fn from_str(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "protor" => Some(ClassifierKind::ProtOr),
            "naccess" => Some(ClassifierKind::Naccess),
            "oons" => Some(ClassifierKind::Oons),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum AtomClass {
    Apolar = 0,
    Polar = 1,
    Unknown = 2,
}

impl AtomClass {
    pub fn as_str(self) -> &'static str {
        match self {
            AtomClass::Apolar => "Apolar",
            AtomClass::Polar => "Polar",
            AtomClass::Unknown => "Unknown",
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct AtomClassification {
    pub radius: f64,
    pub class: AtomClass,
    pub known: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct RsaRef {
    pub total: f64,
    pub main_chain: f64,
    pub side_chain: f64,
    pub polar: f64,
    pub apolar: f64,
}

/// Returns true if the trimmed atom name belongs to protein or nucleic-acid backbone.
#[inline]
pub fn is_mainchain_atom(atom: &str) -> bool {
    matches!(
        atom,
        "N" | "CA"
            | "C"
            | "O"
            | "OXT"
            | "P"
            | "OP1"
            | "OP2"
            | "OP3"
            | "O1P"
            | "O2P"
            | "O3P"
            | "O5'"
            | "C5'"
            | "C4'"
            | "O4'"
            | "C3'"
            | "O3'"
            | "C2'"
            | "C1'"
            | "O5*"
            | "C5*"
            | "C4*"
            | "O4*"
            | "C3*"
            | "O3*"
            | "C2*"
            | "C1*"
    )
}

#[inline]
fn is_std_aa(res: &str) -> bool {
    matches!(
        res,
        "ALA"
            | "ARG"
            | "ASN"
            | "ASP"
            | "CYS"
            | "GLN"
            | "GLU"
            | "GLY"
            | "HIS"
            | "ILE"
            | "LEU"
            | "LYS"
            | "MET"
            | "PHE"
            | "PRO"
            | "SER"
            | "THR"
            | "TRP"
            | "TYR"
            | "VAL"
            | "SEC"
            | "PYL"
            | "ASX"
            | "GLX"
            | "MSE"
            | "CSE"
    )
}

#[inline]
fn is_nucleic(res: &str) -> bool {
    matches!(
        res,
        "A" | "C" | "G" | "T" | "U" | "I" | "DA" | "DC" | "DG" | "DT" | "DU" | "DI"
    )
}

/// Lookup atom radius and polar/apolar class in the specified classifier.
/// Falls back to element-symbol VdW radius (with `known = false` and `AtomClass::Unknown`)
/// when not found in the residue/atom table.
pub fn classify_atom(
    kind: ClassifierKind,
    res_trimmed: &str,
    atom_trimmed: &str,
    element_trimmed: &str,
) -> AtomClassification {
    let found = match kind {
        ClassifierKind::ProtOr => lookup_protor(res_trimmed, atom_trimmed),
        ClassifierKind::Naccess => lookup_naccess(res_trimmed, atom_trimmed),
        ClassifierKind::Oons => lookup_oons(res_trimmed, atom_trimmed),
    };
    if let Some((r, c)) = found {
        return AtomClassification {
            radius: r,
            class: c,
            known: true,
        };
    }

    // Fallback: guess radius by element symbol (matching FreeSASA's element table).
    let guessed = guess_element_radius(element_trimmed, atom_trimmed);
    AtomClassification {
        radius: guessed,
        class: AtomClass::Unknown,
        known: false,
    }
}

fn lookup_protor(res: &str, atom: &str) -> Option<(f64, AtomClass)> {
    // Special caps / solvent
    match res {
        "ACE" => {
            return match atom {
                "C" => Some((1.76, AtomClass::Apolar)),
                "O" => Some((1.42, AtomClass::Polar)),
                "CH3" => Some((1.88, AtomClass::Apolar)),
                _ => None,
            };
        }
        "NH2" => {
            return if atom == "N" {
                Some((1.64, AtomClass::Polar))
            } else {
                None
            };
        }
        "HOH" => {
            return if atom == "O" {
                Some((1.46, AtomClass::Polar))
            } else {
                None
            };
        }
        _ => {}
    }

    if is_std_aa(res) {
        // Common peptide backbone
        match atom {
            "N" => return Some((1.64, AtomClass::Polar)),
            "CA" => return Some((1.88, AtomClass::Apolar)),
            "C" => return Some((1.61, AtomClass::Apolar)),
            "O" => return Some((1.42, AtomClass::Polar)),
            "OXT" => return Some((1.46, AtomClass::Polar)),
            _ => {}
        }
        // Residue-specific sidechain
        return match (res, atom) {
            ("ALA", "CB") => Some((1.88, AtomClass::Apolar)),

            ("ARG", "CB" | "CG" | "CD") => Some((1.88, AtomClass::Apolar)),
            ("ARG", "CZ") => Some((1.61, AtomClass::Apolar)),
            ("ARG", "NE" | "NH1" | "NH2") => Some((1.64, AtomClass::Polar)),

            ("ASN", "CB") => Some((1.88, AtomClass::Apolar)),
            ("ASN", "CG") => Some((1.61, AtomClass::Apolar)),
            ("ASN", "ND2") => Some((1.64, AtomClass::Polar)),
            ("ASN", "OD1") => Some((1.42, AtomClass::Polar)),

            ("ASP", "CB") => Some((1.88, AtomClass::Apolar)),
            ("ASP", "CG") => Some((1.61, AtomClass::Apolar)),
            ("ASP", "OD1") => Some((1.42, AtomClass::Polar)),
            ("ASP", "OD2") => Some((1.46, AtomClass::Polar)),

            ("CYS", "CB") => Some((1.88, AtomClass::Apolar)),
            ("CYS", "SG") => Some((1.77, AtomClass::Polar)),

            ("GLN", "CB" | "CG") => Some((1.88, AtomClass::Apolar)),
            ("GLN", "CD") => Some((1.61, AtomClass::Apolar)),
            ("GLN", "NE2") => Some((1.64, AtomClass::Polar)),
            ("GLN", "OE1") => Some((1.42, AtomClass::Polar)),

            ("GLU", "CB" | "CG") => Some((1.88, AtomClass::Apolar)),
            ("GLU", "CD") => Some((1.61, AtomClass::Apolar)),
            ("GLU", "OE1") => Some((1.42, AtomClass::Polar)),
            ("GLU", "OE2") => Some((1.46, AtomClass::Polar)),

            ("HIS", "CB") => Some((1.88, AtomClass::Apolar)),
            ("HIS", "CG") => Some((1.61, AtomClass::Apolar)),
            ("HIS", "CD2" | "CE1") => Some((1.76, AtomClass::Apolar)),
            ("HIS", "ND1" | "NE2") => Some((1.64, AtomClass::Polar)),

            ("ILE", "CB" | "CG1" | "CG2" | "CD1") => Some((1.88, AtomClass::Apolar)),

            ("LEU", "CB" | "CG" | "CD1" | "CD2") => Some((1.88, AtomClass::Apolar)),

            ("LYS", "CB" | "CG" | "CD" | "CE") => Some((1.88, AtomClass::Apolar)),
            ("LYS", "NZ") => Some((1.64, AtomClass::Polar)),

            ("MET", "CB" | "CG" | "CE") => Some((1.88, AtomClass::Apolar)),
            ("MET", "SD") => Some((1.77, AtomClass::Polar)),

            ("PHE", "CB") => Some((1.88, AtomClass::Apolar)),
            ("PHE", "CG") => Some((1.61, AtomClass::Apolar)),
            ("PHE", "CD1" | "CD2" | "CE1" | "CE2" | "CZ") => Some((1.76, AtomClass::Apolar)),

            ("PRO", "CB" | "CG" | "CD") => Some((1.88, AtomClass::Apolar)),

            ("SER", "CB") => Some((1.88, AtomClass::Apolar)),
            ("SER", "OG") => Some((1.46, AtomClass::Polar)),

            ("THR", "CB" | "CG2") => Some((1.88, AtomClass::Apolar)),
            ("THR", "OG1") => Some((1.46, AtomClass::Polar)),

            ("TRP", "CB") => Some((1.88, AtomClass::Apolar)),
            ("TRP", "CG" | "CD2" | "CE2") => Some((1.61, AtomClass::Apolar)),
            ("TRP", "CD1" | "CE3" | "CZ2" | "CZ3" | "CH2") => Some((1.76, AtomClass::Apolar)),
            ("TRP", "NE1") => Some((1.64, AtomClass::Polar)),

            ("TYR", "CB") => Some((1.88, AtomClass::Apolar)),
            ("TYR", "CG" | "CZ") => Some((1.61, AtomClass::Apolar)),
            ("TYR", "CD1" | "CD2" | "CE1" | "CE2") => Some((1.76, AtomClass::Apolar)),
            ("TYR", "OH") => Some((1.46, AtomClass::Polar)),

            ("VAL", "CB" | "CG1" | "CG2") => Some((1.88, AtomClass::Apolar)),

            ("SEC" | "CSE", "CB") => Some((1.88, AtomClass::Apolar)),
            ("SEC" | "CSE", "SE") => Some((1.90, AtomClass::Polar)),

            ("MSE", "CB" | "CG" | "CE") => Some((1.88, AtomClass::Apolar)),
            ("MSE", "SE") => Some((1.90, AtomClass::Polar)),

            ("PYL", "CB" | "CG" | "CG2" | "CD" | "CD2" | "CE") => Some((1.88, AtomClass::Apolar)),
            ("PYL", "CE2") => Some((1.76, AtomClass::Apolar)),
            ("PYL", "C2") => Some((1.61, AtomClass::Apolar)),
            ("PYL", "NZ" | "N2") => Some((1.64, AtomClass::Polar)),
            ("PYL", "O2") => Some((1.42, AtomClass::Polar)),

            ("ASX", "CB") => Some((1.88, AtomClass::Apolar)),
            ("ASX", "CG") => Some((1.61, AtomClass::Apolar)),

            ("GLX", "CB" | "CG") => Some((1.88, AtomClass::Apolar)),
            ("GLX", "CD") => Some((1.61, AtomClass::Apolar)),

            _ => None,
        };
    }

    if is_nucleic(res) {
        // Sugar-phosphate backbone
        match atom {
            "P" => return Some((1.80, AtomClass::Polar)),
            "OP1" | "O1P" => return Some((1.42, AtomClass::Polar)),
            "OP2" | "OP3" | "O2P" | "O3P" | "O5'" | "O4'" | "O3'" => {
                return Some((1.46, AtomClass::Polar))
            }
            "O2'" if !res.starts_with('D') && res != "T" => {
                return Some((1.46, AtomClass::Polar))
            }
            "C5'" | "C4'" | "C3'" | "C2'" | "C1'" => return Some((1.88, AtomClass::Apolar)),
            _ => {}
        }
        return match (res, atom) {
            ("A" | "DA", "N9" | "N7" | "N6" | "N1" | "N3") => Some((1.64, AtomClass::Polar)),
            ("A" | "DA", "C8" | "C2") => Some((1.76, AtomClass::Apolar)),
            ("A" | "DA", "C5" | "C6" | "C4") => Some((1.61, AtomClass::Apolar)),

            ("C" | "DC", "N1" | "N3" | "N4") => Some((1.64, AtomClass::Polar)),
            ("C" | "DC", "O2") => Some((1.42, AtomClass::Polar)),
            ("C" | "DC", "C5" | "C6") => Some((1.76, AtomClass::Apolar)),
            ("C" | "DC", "C2" | "C4") => Some((1.61, AtomClass::Apolar)),

            ("G" | "DG", "N9" | "N7" | "N1" | "N3" | "N2") => Some((1.64, AtomClass::Polar)),
            ("G" | "DG", "O6") => Some((1.42, AtomClass::Polar)),
            ("G" | "DG", "C8") => Some((1.76, AtomClass::Apolar)),
            ("G" | "DG", "C5" | "C6" | "C2" | "C4") => Some((1.61, AtomClass::Apolar)),

            ("T" | "DT", "N1" | "N3") => Some((1.64, AtomClass::Polar)),
            ("T" | "DT", "O2" | "O4") => Some((1.42, AtomClass::Polar)),
            ("T" | "DT", "C6") => Some((1.76, AtomClass::Apolar)),
            ("T" | "DT", "C5" | "C2" | "C4") => Some((1.61, AtomClass::Apolar)),
            ("T" | "DT", "C7") => Some((1.88, AtomClass::Apolar)),

            ("U" | "DU", "N1" | "N3") => Some((1.64, AtomClass::Polar)),
            ("U" | "DU", "O2" | "O4") => Some((1.42, AtomClass::Polar)),
            ("U" | "DU", "C5" | "C6") => Some((1.76, AtomClass::Apolar)),
            ("U" | "DU", "C2" | "C4") => Some((1.61, AtomClass::Apolar)),

            ("I" | "DI", "N9" | "N7" | "N1" | "N3") => Some((1.64, AtomClass::Polar)),
            ("I" | "DI", "O6") => Some((1.42, AtomClass::Polar)),
            ("I" | "DI", "C8" | "C2") => Some((1.76, AtomClass::Apolar)),
            ("I" | "DI", "C5" | "C6" | "C4") => Some((1.61, AtomClass::Apolar)),
            _ => None,
        };
    }

    None
}

fn lookup_naccess(res: &str, atom: &str) -> Option<(f64, AtomClass)> {
    // Residue-specific overrides first
    let specific = match (res, atom) {
        ("ARG", "CG" | "CD") => Some((1.87, AtomClass::Apolar)),
        ("ARG", "CZ") => Some((1.76, AtomClass::Apolar)),
        ("ARG", "NE" | "NH1" | "NH2") => Some((1.65, AtomClass::Polar)),

        ("ASN", "CG") => Some((1.76, AtomClass::Apolar)),
        ("ASN", "ND2") => Some((1.65, AtomClass::Polar)),
        ("ASN", "OD1") => Some((1.40, AtomClass::Polar)),

        ("ASP", "CG") => Some((1.76, AtomClass::Apolar)),
        ("ASP", "OD1" | "OD2") => Some((1.40, AtomClass::Polar)),

        ("CYS", "SG") => Some((1.85, AtomClass::Apolar)),

        ("GLN", "CG") => Some((1.87, AtomClass::Apolar)),
        ("GLN", "CD") => Some((1.76, AtomClass::Apolar)),
        ("GLN", "NE2") => Some((1.65, AtomClass::Polar)),
        ("GLN", "OE1") => Some((1.40, AtomClass::Polar)),

        ("GLU", "CG") => Some((1.87, AtomClass::Apolar)),
        ("GLU", "CD") => Some((1.76, AtomClass::Apolar)),
        ("GLU", "OE1" | "OE2") => Some((1.40, AtomClass::Polar)),

        ("HIS", "CG" | "CD2" | "CE1") => Some((1.76, AtomClass::Apolar)),
        ("HIS", "ND1" | "NE2") => Some((1.65, AtomClass::Polar)),

        ("ILE", "CG1" | "CG2" | "CD1") => Some((1.87, AtomClass::Apolar)),
        ("LEU", "CG" | "CD1" | "CD2") => Some((1.87, AtomClass::Apolar)),

        ("LYS", "CG" | "CD" | "CE") => Some((1.87, AtomClass::Apolar)),
        ("LYS", "NZ") => Some((1.50, AtomClass::Polar)),

        ("MET", "CG" | "CE") => Some((1.87, AtomClass::Apolar)),
        ("MET", "SD") => Some((1.85, AtomClass::Apolar)),

        ("PHE", "CG" | "CD1" | "CD2" | "CE1" | "CE2" | "CZ") => Some((1.76, AtomClass::Apolar)),
        ("PRO", "CG" | "CD") => Some((1.87, AtomClass::Apolar)),
        ("SER", "OG") => Some((1.40, AtomClass::Polar)),
        ("THR", "CG2") => Some((1.87, AtomClass::Apolar)),
        ("THR", "OG1") => Some((1.40, AtomClass::Polar)),

        ("TRP", "CG" | "CD1" | "CD2" | "CE2" | "CE3" | "CZ2" | "CZ3" | "CH2") => {
            Some((1.76, AtomClass::Apolar))
        }
        ("TRP", "NE1") => Some((1.65, AtomClass::Polar)),

        ("TYR", "CG" | "CD1" | "CD2" | "CE1" | "CE2" | "CZ") => Some((1.76, AtomClass::Apolar)),
        ("TYR", "OH") => Some((1.40, AtomClass::Polar)),

        ("VAL", "CG1" | "CG2") => Some((1.87, AtomClass::Apolar)),

        ("SEC" | "CSE" | "MSE", "SE") => Some((1.80, AtomClass::Apolar)),
        ("MSE", "CG" | "CE") => Some((1.87, AtomClass::Apolar)),

        // Nucleic bases
        ("A" | "DA", "N9" | "N7" | "N6" | "N1" | "N3") => Some((1.60, AtomClass::Polar)),
        ("A" | "DA", "C8" | "C5" | "C6" | "C2" | "C4") => Some((1.80, AtomClass::Apolar)),

        ("C" | "DC", "N1" | "N3" | "N4") => Some((1.60, AtomClass::Polar)),
        ("C" | "DC", "O2") => Some((1.40, AtomClass::Polar)),
        ("C" | "DC", "C5" | "C6" | "C2" | "C4") => Some((1.80, AtomClass::Apolar)),

        ("G" | "DG", "N9" | "N7" | "N1" | "N3" | "N2") => Some((1.60, AtomClass::Polar)),
        ("G" | "DG", "O6") => Some((1.40, AtomClass::Polar)),
        ("G" | "DG", "C8" | "C5" | "C6" | "C2" | "C4") => Some((1.80, AtomClass::Apolar)),

        ("T" | "DT", "N1" | "N3") => Some((1.60, AtomClass::Polar)),
        ("T" | "DT", "O2" | "O4") => Some((1.40, AtomClass::Polar)),
        ("T" | "DT", "C5" | "C6" | "C2" | "C4" | "C7") => Some((1.80, AtomClass::Apolar)),

        ("U" | "DU", "N1" | "N3") => Some((1.60, AtomClass::Polar)),
        ("U" | "DU", "O2" | "O4") => Some((1.40, AtomClass::Polar)),
        ("U" | "DU", "C5" | "C6" | "C2" | "C4") => Some((1.80, AtomClass::Apolar)),

        ("I" | "DI", "N9" | "N7" | "N1" | "N3") => Some((1.60, AtomClass::Polar)),
        ("I" | "DI", "O6") => Some((1.40, AtomClass::Polar)),
        ("I" | "DI", "C8" | "C5" | "C6" | "C2" | "C4") => Some((1.80, AtomClass::Apolar)),
        _ => None,
    };
    if specific.is_some() {
        return specific;
    }

    // ANY fallback in NACCESS
    match atom {
        "N" => Some((1.65, AtomClass::Polar)),
        "CA" | "CB" => Some((1.87, AtomClass::Apolar)),
        "C" => Some((1.76, AtomClass::Apolar)),
        "O" | "OXT" | "OP1" | "OP2" | "OP3" | "O1P" | "O2P" | "O3P" | "O5'" | "O4'" | "O3'"
        | "O2'" => Some((1.40, AtomClass::Polar)),
        "P" => Some((1.90, AtomClass::Apolar)),
        "C5'" | "C4'" | "C3'" | "C2'" | "C1'" => Some((1.80, AtomClass::Apolar)),
        _ => None,
    }
}

fn lookup_oons(res: &str, atom: &str) -> Option<(f64, AtomClass)> {
    let specific = match (res, atom) {
        ("ARG", "CG" | "CD" | "CZ") => Some((2.00, AtomClass::Apolar)),
        ("ARG", "NE" | "NH1" | "NH2") => Some((1.55, AtomClass::Polar)),

        ("ASN", "CG" | "ND2") => Some((1.55, AtomClass::Polar)),
        ("ASN", "OD1") => Some((1.40, AtomClass::Polar)),

        ("ASP", "CG") => Some((1.55, AtomClass::Polar)),
        ("ASP", "OD1" | "OD2") => Some((1.40, AtomClass::Polar)),

        ("CYS", "SG") => Some((2.00, AtomClass::Polar)),

        ("GLN", "CG") => Some((2.00, AtomClass::Apolar)),
        ("GLN", "CD" | "NE2") => Some((1.55, AtomClass::Polar)),
        ("GLN", "OE1") => Some((1.40, AtomClass::Polar)),

        ("GLU", "CG") => Some((2.00, AtomClass::Apolar)),
        ("GLU", "CD") => Some((1.55, AtomClass::Polar)),
        ("GLU", "OE1" | "OE2") => Some((1.40, AtomClass::Polar)),

        ("HIS", "CG" | "CD2" | "CE1") => Some((1.75, AtomClass::Apolar)),
        ("HIS", "ND1" | "NE2") => Some((1.55, AtomClass::Polar)),

        ("ILE", "CG1" | "CG2" | "CD1") => Some((2.00, AtomClass::Apolar)),
        ("LEU", "CG" | "CD1" | "CD2") => Some((2.00, AtomClass::Apolar)),

        ("LYS", "CG" | "CD" | "CE") => Some((2.00, AtomClass::Apolar)),
        ("LYS", "NZ") => Some((1.55, AtomClass::Polar)),

        ("MET", "CG" | "CE") => Some((2.00, AtomClass::Apolar)),
        ("MET", "SD") => Some((2.00, AtomClass::Polar)),

        ("PHE", "CG" | "CD1" | "CD2" | "CE1" | "CE2" | "CZ") => Some((1.75, AtomClass::Apolar)),
        ("PRO", "CB" | "CG" | "CD") => Some((1.75, AtomClass::Apolar)),
        ("SER", "OG") => Some((1.40, AtomClass::Polar)),
        ("THR", "CG2") => Some((2.00, AtomClass::Apolar)),
        ("THR", "OG1") => Some((1.40, AtomClass::Polar)),

        ("TRP", "CG" | "CD1" | "CD2" | "CE2" | "CE3" | "CZ2" | "CZ3" | "CH2") => {
            Some((1.75, AtomClass::Apolar))
        }
        ("TRP", "NE1") => Some((1.55, AtomClass::Polar)),

        ("TYR", "CG" | "CD1" | "CD2" | "CE1" | "CE2" | "CZ") => Some((1.75, AtomClass::Apolar)),
        ("TYR", "OH") => Some((1.40, AtomClass::Polar)),

        ("VAL", "CG1" | "CG2") => Some((2.00, AtomClass::Apolar)),

        ("SEC" | "CSE" | "MSE", "SE") => Some((1.90, AtomClass::Polar)),
        ("MSE", "CG" | "CE") => Some((2.00, AtomClass::Apolar)),

        ("PYL", "CG" | "CD" | "CE") => Some((2.00, AtomClass::Apolar)),
        ("PYL", "CG2" | "CD2" | "CE2") => Some((1.75, AtomClass::Apolar)),
        ("PYL", "NZ" | "C2") => Some((1.55, AtomClass::Polar)),

        ("ASX", "CG") => Some((1.55, AtomClass::Polar)),
        ("ASX", "AD1" | "AD2") => Some((1.50, AtomClass::Polar)),

        ("GLX", "CG") => Some((2.00, AtomClass::Apolar)),
        ("GLX", "CD") => Some((1.55, AtomClass::Polar)),
        ("GLX", "AE1" | "AE2") => Some((1.50, AtomClass::Polar)),

        ("ACE", "CH3") => Some((2.00, AtomClass::Apolar)),
        ("NH2", "NH2") => Some((1.55, AtomClass::Polar)),
        _ => None,
    };
    if specific.is_some() {
        return specific;
    }

    // ANY fallback in OONS
    match atom {
        "N" | "C" | "N9" | "N7" | "N6" | "N1" | "N3" | "N2" | "N4" => {
            Some((1.55, AtomClass::Polar))
        }
        "CA" | "CB" | "C5'" => Some((2.00, AtomClass::Apolar)),
        "O" | "OXT" | "OP1" | "OP2" | "OP3" | "O1P" | "O2P" | "O3P" | "O5'" | "O4'" | "O3'"
        | "O2'" | "O6" | "O2" | "O4" => Some((1.40, AtomClass::Polar)),
        "P" => Some((1.80, AtomClass::Polar)),
        "C4'" | "C3'" | "C2'" | "C1'" | "C8" | "C5" | "C6" | "C2" | "C4" | "C7" => {
            Some((1.75, AtomClass::Apolar))
        }
        _ => None,
    }
}

/// Element-symbol Van der Waals radius table matching FreeSASA 2.2.1's fallback radii.
pub fn element_vdw_radius(sym: &str) -> f64 {
    match sym {
        "H" | "D" => 1.10,
        "HE" => 1.40,
        "LI" => 1.81,
        "BE" => 1.53,
        "B" => 1.92,
        "C" => 1.70,
        "N" => 1.55,
        "O" => 1.52,
        "F" => 1.47,
        "NE" => 1.54,
        "NA" => 2.27,
        "MG" => 1.73,
        "AL" => 1.84,
        "SI" => 2.10,
        "P" => 1.80,
        "S" => 1.80,
        "CL" => 1.75,
        "AR" => 1.88,
        "K" => 2.75,
        "CA" => 2.31,
        "SC" => 2.11,
        "TI" => 1.95,
        "V" => 1.06,
        "CR" => 1.13,
        "MN" => 1.19,
        "FE" => 1.26,
        "CO" => 1.13,
        "NI" => 1.63,
        "CU" => 1.40,
        "ZN" => 1.39,
        "GA" => 1.87,
        "GE" => 2.11,
        "AS" => 1.85,
        "SE" => 1.90,
        "BR" => 1.83,
        "KR" => 2.02,
        "RB" => 3.03,
        "SR" => 2.49,
        "Y" => 1.61,
        "ZR" => 1.42,
        "NB" => 1.33,
        "MO" => 1.75,
        "TC" => 2.00,
        "RU" => 1.20,
        "RH" => 1.22,
        "PD" => 1.63,
        "AG" => 1.72,
        "CD" => 1.58,
        "IN" => 1.93,
        "SN" => 2.17,
        "SB" => 2.06,
        "TE" => 2.06,
        "I" => 1.98,
        "XE" => 2.16,
        "CS" => 3.43,
        "BA" => 2.68,
        "LA" => 1.83,
        "CE" => 1.86,
        "PR" => 1.62,
        "ND" => 1.79,
        "PM" => 1.76,
        "SM" => 1.74,
        "EU" => 1.96,
        "GD" => 1.69,
        "TB" => 1.66,
        "DY" => 1.63,
        "HO" => 1.61,
        "ER" => 1.59,
        "TM" => 1.57,
        "YB" => 1.54,
        "LU" => 1.53,
        "HF" => 1.40,
        "TA" => 1.22,
        "W" => 1.26,
        "RE" => 1.30,
        "OS" => 1.58,
        "IR" => 1.22,
        "PT" => 1.75,
        "AU" => 1.66,
        "HG" => 1.55,
        "TL" => 1.96,
        "PB" => 2.02,
        "BI" => 2.07,
        "PO" => 1.97,
        "AT" => 2.02,
        "RN" => 2.20,
        "FR" => 3.48,
        "RA" => 2.83,
        "U" => 1.86,
        _ => 0.0,
    }
}

fn guess_element_radius(element_trimmed: &str, atom_trimmed: &str) -> f64 {
    if !element_trimmed.is_empty() {
        let up = element_trimmed.to_ascii_uppercase();
        let r = element_vdw_radius(&up);
        if r > 0.0 {
            return r;
        }
    }
    // Derive element from atom name when PDB columns 77-78 are absent
    let s = atom_trimmed.trim_start_matches(|c: char| c.is_ascii_digit());
    if s.is_empty() {
        return 0.0;
    }
    let bytes = s.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1].is_ascii_alphabetic() {
        let two = [bytes[0].to_ascii_uppercase(), bytes[1].to_ascii_uppercase()];
        if let Ok(sym) = std::str::from_utf8(&two) {
            let r = element_vdw_radius(sym);
            if r > 0.0 {
                return r;
            }
        }
    }
    if bytes[0].is_ascii_alphabetic() {
        let one = [bytes[0].to_ascii_uppercase()];
        if let Ok(sym) = std::str::from_utf8(&one) {
            return element_vdw_radius(sym);
        }
    }
    0.0
}

/// Reference Ala-X-Ala tripeptide SASA values for relative solvent accessibility (RSA).
pub fn rsa_reference(kind: ClassifierKind, res: &str) -> Option<RsaRef> {
    let vals = match kind {
        ClassifierKind::ProtOr => match res {
            "ALA" => (108.76, 43.96, 64.80, 37.75, 71.01),
            "ARG" => (238.17, 42.00, 196.17, 165.00, 73.17),
            "ASN" => (145.01, 41.53, 103.48, 103.46, 41.55),
            "ASP" => (142.76, 42.29, 100.47, 100.27, 42.49),
            "CYS" => (132.20, 42.55, 89.66, 92.74, 39.47),
            "GLN" => (178.83, 42.00, 136.83, 131.85, 46.98),
            "GLU" => (174.18, 42.00, 132.18, 122.48, 51.70),
            "GLY" => (81.09, 81.09, 0.00, 44.65, 36.44),
            "HIS" => (182.97, 39.09, 143.87, 85.94, 97.03),
            "ILE" => (175.73, 41.49, 134.23, 36.85, 138.87),
            "LEU" => (179.56, 39.78, 139.78, 37.16, 142.39),
            "LYS" => (204.98, 42.00, 162.98, 93.88, 111.10),
            "MET" => (193.10, 42.00, 151.10, 75.48, 117.62),
            "PHE" => (199.88, 38.43, 161.45, 34.94, 164.94),
            "PRO" => (137.21, 27.51, 109.70, 16.09, 121.12),
            "SER" => (118.34, 43.41, 74.93, 71.38, 46.96),
            "THR" => (140.60, 41.96, 98.64, 66.15, 74.45),
            "TRP" => (249.19, 42.59, 206.60, 61.64, 187.55),
            "TYR" => (214.19, 38.43, 175.76, 81.12, 133.07),
            "VAL" => (151.97, 41.50, 110.46, 36.87, 115.09),
            _ => return None,
        },
        ClassifierKind::Naccess => match res {
            "ALA" => (107.89, 43.94, 63.94, 36.71, 71.17),
            "ARG" => (238.33, 41.72, 196.61, 161.10, 77.23),
            "ASN" => (143.97, 41.03, 102.94, 97.83, 46.14),
            "ASP" => (140.48, 41.76, 98.72, 91.19, 49.29),
            "CYS" => (134.24, 41.92, 92.33, 36.49, 97.75),
            "GLN" => (178.24, 41.72, 136.52, 126.35, 51.89),
            "GLU" => (172.09, 41.72, 130.37, 112.13, 59.96),
            "GLY" => (80.30, 80.30, 0.00, 42.62, 37.69),
            "HIS" => (182.75, 38.76, 143.99, 85.61, 97.14),
            "ILE" => (175.10, 41.16, 133.94, 36.10, 139.00),
            "LEU" => (178.40, 39.50, 138.90, 36.45, 141.95),
            "LYS" => (200.21, 41.72, 158.49, 84.31, 115.90),
            "MET" => (193.72, 41.72, 152.00, 36.45, 157.27),
            "PHE" => (199.40, 38.12, 161.27, 34.25, 165.14),
            "PRO" => (135.84, 27.09, 108.76, 15.17, 120.67),
            "SER" => (116.56, 43.38, 73.18, 68.03, 48.53),
            "THR" => (139.25, 41.70, 97.55, 63.50, 75.75),
            "TRP" => (248.97, 42.38, 206.59, 59.83, 189.14),
            "TYR" => (212.23, 38.13, 174.10, 76.34, 135.89),
            "VAL" => (151.40, 41.17, 110.23, 36.12, 115.28),
            _ => return None,
        },
        ClassifierKind::Oons => match res {
            "ARG" => (235.30, 38.31, 196.99, 125.27, 110.03),
            "ASN" => (143.47, 38.26, 105.21, 97.51, 45.97),
            "ASP" => (141.20, 38.87, 102.33, 95.17, 46.03),
            "CYS" => (140.29, 38.44, 101.85, 98.30, 41.99),
            "GLN" => (176.23, 38.31, 137.92, 122.17, 54.06),
            "GLU" => (172.43, 38.31, 134.11, 115.92, 56.51),
            "HIS" => (180.78, 36.04, 144.74, 73.26, 107.52),
            "ILE" => (182.12, 37.96, 144.16, 31.67, 150.45),
            "LEU" => (185.43, 35.34, 150.08, 31.73, 153.69),
            "LYS" => (205.80, 38.31, 167.49, 78.02, 127.78),
            "MET" => (201.66, 38.31, 163.35, 78.68, 122.98),
            "PHE" => (199.28, 35.20, 164.08, 30.08, 169.20),
            "PRO" => (128.18, 31.08, 97.10, 13.95, 114.23),
            "SER" => (118.43, 40.20, 78.23, 60.41, 58.02),
            "THR" => (142.41, 38.32, 104.08, 56.42, 85.99),
            "TRP" => (247.08, 39.43, 207.65, 52.90, 194.18),
            "TYR" => (212.31, 35.20, 177.11, 72.41, 139.90),
            "VAL" => (157.64, 37.96, 119.68, 31.70, 125.94),
            _ => return None,
        },
    };
    Some(RsaRef {
        total: vals.0,
        main_chain: vals.1,
        side_chain: vals.2,
        polar: vals.3,
        apolar: vals.4,
    })
}
