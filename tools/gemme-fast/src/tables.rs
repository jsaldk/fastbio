//! Amino acid alphabet, BLOSUM62 joint probability table, and reduced alphabets.
//! Matches upstream GEMME (`computePred.R`, `blosum62p.txt`, `alphabets/lz-bl.7.txt`) exactly.

/// 20 standard amino acids in alphabetical order (exact `aa` vector in `computePred.R`).
pub const AA: [u8; 20] = [
    b'a', b'c', b'd', b'e', b'f', b'g', b'h', b'i', b'k', b'l',
    b'm', b'n', b'p', b'q', b'r', b's', b't', b'v', b'w', b'y',
];

pub const GAP_IDX: u8 = 20;
pub const WS_IDX: u8 = 0xFF;

/// Build 256-byte LUT mapping ASCII byte (case-insensitive) to `0..20`, `GAP_IDX`, or `WS_IDX`.
const fn build_aa_parse_lut() -> [u8; 256] {
    let mut lut = [GAP_IDX; 256];
    let mut i = 0usize;
    while i < 256 {
        let b = i as u8;
        lut[i] = match b {
            b' ' | b'\t' | b'\r' | b'\n' | b'\x0b' | b'\x0c' => WS_IDX,
            b'a' | b'A' => 0,
            b'c' | b'C' => 1,
            b'd' | b'D' => 2,
            b'e' | b'E' => 3,
            b'f' | b'F' => 4,
            b'g' | b'G' => 5,
            b'h' | b'H' => 6,
            b'i' | b'I' => 7,
            b'k' | b'K' => 8,
            b'l' | b'L' => 9,
            b'm' | b'M' => 10,
            b'n' | b'N' => 11,
            b'p' | b'P' => 12,
            b'q' | b'Q' => 13,
            b'r' | b'R' => 14,
            b's' | b'S' => 15,
            b't' | b'T' => 16,
            b'v' | b'V' => 17,
            b'w' | b'W' => 18,
            b'y' | b'Y' => 19,
            _ => GAP_IDX,
        };
        i += 1;
    }
    lut
}

/// 256-byte lookup table: standard AA -> `0..20`, ASCII whitespace -> `WS_IDX` (255), else `GAP_IDX` (20).
pub const AA_PARSE_LUT: [u8; 256] = build_aa_parse_lut();

/// Map ASCII byte (case-insensitive) to 0..20 (`AA` order), or `GAP_IDX` (20) for gaps/other.
#[inline(always)]
pub fn aa_to_idx(b: u8) -> u8 {
    let v = AA_PARSE_LUT[b as usize];
    if v == WS_IDX {
        GAP_IDX
    } else {
        v
    }
}

/// Raw BLOSUM62 joint probability matrix in `blosum62p.txt` order:
/// `a r n d c q e g h i l k m f p s t w y v`
const RAW_ORDER: [u8; 20] = [
    b'a', b'r', b'n', b'd', b'c', b'q', b'e', b'g', b'h', b'i',
    b'l', b'k', b'm', b'f', b'p', b's', b't', b'w', b'y', b'v',
];

const RAW_BLOSUM62P: [[f64; 20]; 20] = [
    [0.0215, 0.0023, 0.0019, 0.0022, 0.0016, 0.0019, 0.0030, 0.0058, 0.0011, 0.0032, 0.0044, 0.0033, 0.0013, 0.0016, 0.0022, 0.0063, 0.0037, 0.0004, 0.0013, 0.0051],
    [0.0023, 0.0178, 0.0020, 0.0016, 0.0004, 0.0025, 0.0027, 0.0017, 0.0012, 0.0012, 0.0024, 0.0062, 0.0008, 0.0009, 0.0010, 0.0023, 0.0018, 0.0003, 0.0009, 0.0016],
    [0.0019, 0.0020, 0.0141, 0.0037, 0.0004, 0.0015, 0.0022, 0.0029, 0.0014, 0.0010, 0.0014, 0.0024, 0.0005, 0.0008, 0.0009, 0.0031, 0.0022, 0.0002, 0.0007, 0.0012],
    [0.0022, 0.0016, 0.0037, 0.0213, 0.0004, 0.0016, 0.0049, 0.0025, 0.0010, 0.0012, 0.0015, 0.0024, 0.0005, 0.0008, 0.0012, 0.0028, 0.0019, 0.0002, 0.0006, 0.0013],
    [0.0016, 0.0004, 0.0004, 0.0004, 0.0119, 0.0003, 0.0004, 0.0008, 0.0002, 0.0011, 0.0016, 0.0005, 0.0004, 0.0005, 0.0004, 0.0010, 0.0009, 0.0001, 0.0003, 0.0014],
    [0.0019, 0.0025, 0.0015, 0.0016, 0.0003, 0.0073, 0.0035, 0.0014, 0.0010, 0.0009, 0.0016, 0.0031, 0.0007, 0.0005, 0.0008, 0.0019, 0.0014, 0.0002, 0.0007, 0.0012],
    [0.0030, 0.0027, 0.0022, 0.0049, 0.0004, 0.0035, 0.0161, 0.0019, 0.0014, 0.0012, 0.0020, 0.0041, 0.0007, 0.0009, 0.0014, 0.0030, 0.0020, 0.0003, 0.0009, 0.0017],
    [0.0058, 0.0017, 0.0029, 0.0025, 0.0008, 0.0014, 0.0019, 0.0378, 0.0010, 0.0014, 0.0021, 0.0025, 0.0007, 0.0012, 0.0014, 0.0038, 0.0022, 0.0004, 0.0008, 0.0018],
    [0.0011, 0.0012, 0.0014, 0.0010, 0.0002, 0.0010, 0.0014, 0.0010, 0.0093, 0.0006, 0.0010, 0.0012, 0.0004, 0.0008, 0.0005, 0.0011, 0.0007, 0.0002, 0.0015, 0.0006],
    [0.0032, 0.0012, 0.0010, 0.0012, 0.0011, 0.0009, 0.0012, 0.0014, 0.0006, 0.0184, 0.0114, 0.0016, 0.0025, 0.0030, 0.0010, 0.0017, 0.0027, 0.0004, 0.0014, 0.0120],
    [0.0044, 0.0024, 0.0014, 0.0015, 0.0016, 0.0016, 0.0020, 0.0021, 0.0010, 0.0114, 0.0371, 0.0025, 0.0049, 0.0054, 0.0014, 0.0024, 0.0033, 0.0007, 0.0022, 0.0095],
    [0.0033, 0.0062, 0.0024, 0.0024, 0.0005, 0.0031, 0.0041, 0.0025, 0.0012, 0.0016, 0.0025, 0.0161, 0.0009, 0.0009, 0.0016, 0.0031, 0.0023, 0.0003, 0.0010, 0.0019],
    [0.0013, 0.0008, 0.0005, 0.0005, 0.0004, 0.0007, 0.0007, 0.0007, 0.0004, 0.0025, 0.0049, 0.0009, 0.0040, 0.0012, 0.0004, 0.0009, 0.0010, 0.0002, 0.0006, 0.0023],
    [0.0016, 0.0009, 0.0008, 0.0008, 0.0005, 0.0005, 0.0009, 0.0012, 0.0008, 0.0030, 0.0054, 0.0009, 0.0012, 0.0183, 0.0005, 0.0012, 0.0012, 0.0008, 0.0042, 0.0026],
    [0.0022, 0.0010, 0.0009, 0.0012, 0.0004, 0.0008, 0.0014, 0.0014, 0.0005, 0.0010, 0.0014, 0.0016, 0.0004, 0.0005, 0.0191, 0.0017, 0.0014, 0.0001, 0.0005, 0.0012],
    [0.0063, 0.0023, 0.0031, 0.0028, 0.0010, 0.0019, 0.0030, 0.0038, 0.0011, 0.0017, 0.0024, 0.0031, 0.0009, 0.0012, 0.0017, 0.0126, 0.0047, 0.0003, 0.0010, 0.0024],
    [0.0037, 0.0018, 0.0022, 0.0019, 0.0009, 0.0014, 0.0020, 0.0022, 0.0007, 0.0027, 0.0033, 0.0023, 0.0010, 0.0012, 0.0014, 0.0047, 0.0125, 0.0003, 0.0009, 0.0036],
    [0.0004, 0.0003, 0.0002, 0.0002, 0.0001, 0.0002, 0.0003, 0.0004, 0.0002, 0.0004, 0.0007, 0.0003, 0.0002, 0.0008, 0.0001, 0.0003, 0.0003, 0.0065, 0.0009, 0.0004],
    [0.0013, 0.0009, 0.0007, 0.0006, 0.0003, 0.0007, 0.0009, 0.0008, 0.0015, 0.0014, 0.0022, 0.0010, 0.0006, 0.0042, 0.0005, 0.0010, 0.0009, 0.0009, 0.0102, 0.0015],
    [0.0051, 0.0016, 0.0012, 0.0013, 0.0014, 0.0012, 0.0017, 0.0018, 0.0006, 0.0120, 0.0095, 0.0019, 0.0023, 0.0026, 0.0012, 0.0024, 0.0036, 0.0004, 0.0015, 0.0196],
];

/// Build `(bgp, bg)` sorted alphabetically by `AA` (matching `computePred.R` lines 15-16).
pub fn blosum62_sorted() -> ([[f64; 20]; 20], [f64; 20]) {
    // Map sorted AA index -> raw index
    let mut raw_idx = [0usize; 20];
    for (r, &ch) in RAW_ORDER.iter().enumerate() {
        let s = aa_to_idx(ch) as usize;
        raw_idx[s] = r;
    }
    let mut bgp = [[0.0f64; 20]; 20];
    let mut bg = [0.0f64; 20];
    for i in 0..20 {
        let mut row_sum = 0.0;
        for j in 0..20 {
            let v = RAW_BLOSUM62P[raw_idx[i]][raw_idx[j]];
            bgp[i][j] = v;
            row_sum += v;
        }
        bg[i] = row_sum;
    }
    (bgp, bg)
}

/// Reduced alphabet mapping: each AA index `0..20` -> class index `0..num_classes`.
#[derive(Clone, Debug)]
pub struct ReducedAlphabet {
    pub num_classes: usize,
    pub aa_class: [usize; 20],
}

impl ReducedAlphabet {
    /// Built-in default `lz-bl.7` alphabet from GEMME (`IMVL`, `FWY`, `G`, `P`, `CAST`, `NHQED`, `RK`).
    pub fn lz_bl_7() -> Self {
        Self::from_classes(&["IMVL", "FWY", "G", "P", "CAST", "NHQED", "RK"])
            .expect("valid built-in lz-bl.7")
    }

    pub fn from_classes(classes: &[&str]) -> Result<Self, String> {
        let mut aa_class = [usize::MAX; 20];
        for (cid, cls) in classes.iter().enumerate() {
            for b in cls.bytes() {
                let idx = aa_to_idx(b);
                if idx < 20 {
                    aa_class[idx as usize] = cid;
                }
            }
        }
        for (i, &c) in aa_class.iter().enumerate() {
            if c == usize::MAX {
                return Err(format!(
                    "reduced alphabet missing amino acid '{}'",
                    AA[i] as char
                ));
            }
        }
        Ok(Self {
            num_classes: classes.len(),
            aa_class,
        })
    }

    pub fn from_file(path: &std::path::Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("failed to read alphabet {}: {}", path.display(), e))?;
        let classes: Vec<&str> = text
            .lines()
            .map(|l| l.trim())
            .filter(|l| !l.is_empty())
            .collect();
        Self::from_classes(&classes)
    }
}
