/// AutoDock Vina (X-Score / XS) atom typing mapped from AutoDock 4 (AD4) PDBQT atom types.
///
/// van der Waals radii follow Trott & Olson (2010), Table 1 / AutoDock Vina `atom_constants.h`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum XsType {
    /// Hydrophobic aliphatic/aromatic carbon
    CH = 0,
    /// Polar carbon (bonded to heteroatom)
    CP = 1,
    /// Nitrogen, non-H-bonding
    NP = 2,
    /// Nitrogen, H-bond donor
    ND = 3,
    /// Nitrogen, H-bond acceptor
    NA = 4,
    /// Nitrogen, H-bond donor and acceptor
    Nda = 5,
    /// Oxygen, H-bond acceptor
    OA = 6,
    /// Oxygen, H-bond donor and acceptor
    Oda = 7,
    /// Sulfur
    SP = 8,
    /// Phosphorus
    PP = 9,
    /// Fluorine (hydrophobic)
    F = 10,
    /// Chlorine (hydrophobic)
    Cl = 11,
    /// Bromine (hydrophobic)
    Br = 12,
    /// Iodine (hydrophobic)
    I = 13,
    /// Metal donor (Zn, Fe, Mg, Mn, Ca, etc.)
    MetD = 14,
    /// Generic non-interacting / hydrogen (ignored in Vina heavy-atom scoring)
    Skip = 15,
}

impl XsType {
    /// van der Waals radius in Angstroms (Trott & Olson 2010).
    #[inline]
    pub const fn vdw_radius(self) -> f64 {
        match self {
            XsType::CH | XsType::CP => 1.9,
            XsType::NP | XsType::ND | XsType::NA | XsType::Nda => 1.8,
            XsType::OA | XsType::Oda => 1.7,
            XsType::SP => 2.0,
            XsType::PP => 2.1,
            XsType::F => 1.5,
            XsType::Cl => 1.8,
            XsType::Br => 2.0,
            XsType::I => 2.2,
            XsType::MetD => 1.2,
            XsType::Skip => 0.0,
        }
    }

    #[inline]
    pub const fn is_hydrophobic(self) -> bool {
        matches!(
            self,
            XsType::CH | XsType::F | XsType::Cl | XsType::Br | XsType::I
        )
    }

    #[inline]
    pub const fn is_hbond_donor(self) -> bool {
        matches!(
            self,
            XsType::ND | XsType::Nda | XsType::Oda | XsType::MetD
        )
    }

    #[inline]
    pub const fn is_hbond_acceptor(self) -> bool {
        matches!(
            self,
            XsType::NA | XsType::Nda | XsType::OA | XsType::Oda
        )
    }

    #[inline]
    pub const fn is_active(self) -> bool {
        !matches!(self, XsType::Skip)
    }

    /// Map an AD4 atom type string (e.g. `"C"`, `"A"`, `"OA"`, `"HD"`, `"NA"`, `"SA"`, `"F"`)
    /// to a Vina `XsType`.
    pub fn from_ad4(ad4: &str) -> Self {
        let t = ad4.trim();
        match t {
            // Hydrogens are implicit in Vina heavy-atom scoring
            "H" | "HD" | "HS" => XsType::Skip,
            // Carbons
            "C" | "A" => XsType::CH,
            // Nitrogens
            "N" => XsType::NP,
            "NA" => XsType::NA,
            "NS" => XsType::Nda,
            "ND" => XsType::ND,
            // Oxygens
            "OA" | "O" => XsType::OA,
            "OS" | "OD" => XsType::Oda,
            // Sulfur / Phosphorus
            "S" | "SA" => XsType::SP,
            "P" => XsType::PP,
            // Halogens
            "F" => XsType::F,
            "Cl" | "CL" => XsType::Cl,
            "Br" | "BR" => XsType::Br,
            "I" => XsType::I,
            // Common catalytic / structural metals
            "Zn" | "ZN" | "Fe" | "FE" | "Mg" | "MG" | "Mn" | "MN" | "Ca" | "CA" | "Cu" | "CU"
            | "Co" | "CO" | "Ni" | "NI" | "Na" | "K" => XsType::MetD,
            // Silicon / Boron / fallback
            "Si" | "SI" => XsType::CP,
            "B" => XsType::CP,
            _ => {
                // Case-insensitive first-letter fallback
                let upper = t.to_ascii_uppercase();
                match upper.as_bytes().first().copied() {
                    Some(b'H') => XsType::Skip,
                    Some(b'C') => XsType::CH,
                    Some(b'N') => XsType::NP,
                    Some(b'O') => XsType::OA,
                    Some(b'S') => XsType::SP,
                    Some(b'P') => XsType::PP,
                    Some(b'F') => XsType::F,
                    Some(b'I') => XsType::I,
                    _ => XsType::Skip,
                }
            }
        }
    }
}

/// A single heavy/typed atom with coordinates, charge, and AD4/XS typing.
#[derive(Debug, Clone, Copy)]
pub struct Atom {
    pub pos: [f64; 3],
    pub _charge: f64,
    pub xs: XsType,
    pub serial: u32,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ad4_mapping_and_properties() {
        assert_eq!(XsType::from_ad4("C"), XsType::CH);
        assert_eq!(XsType::from_ad4("A"), XsType::CH);
        assert_eq!(XsType::from_ad4("HD"), XsType::Skip);
        assert_eq!(XsType::from_ad4("H"), XsType::Skip);
        assert_eq!(XsType::from_ad4("OA"), XsType::OA);
        assert_eq!(XsType::from_ad4("NA"), XsType::NA);
        assert_eq!(XsType::from_ad4("Zn"), XsType::MetD);
        assert!(XsType::CH.is_hydrophobic());
        assert!(XsType::F.is_hydrophobic());
        assert!(!XsType::OA.is_hydrophobic());
        assert!(XsType::OA.is_hbond_acceptor());
        assert!(!XsType::OA.is_hbond_donor());
        assert!(XsType::ND.is_hbond_donor());
        assert!(XsType::Oda.is_hbond_donor() && XsType::Oda.is_hbond_acceptor());
        assert!((XsType::CH.vdw_radius() - 1.9).abs() < 1e-12);
        assert!((XsType::OA.vdw_radius() - 1.7).abs() < 1e-12);
    }
}
