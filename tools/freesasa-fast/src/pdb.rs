//! Fast zero-copy byte-slice PDB parser compatible with FreeSASA 2.2.1.

use crate::classifier::{classify_atom, is_mainchain_atom, AtomClass, ClassifierKind};
use std::fs;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct ParseOptions {
    pub hetatm: bool,
    pub hydrogen: bool,
    pub join_models: bool,
    pub separate_models: bool,
    pub separate_chains: bool,
    pub skip_unknown: bool,
    pub halt_at_unknown: bool,
    pub chain_groups: Vec<String>,
    pub classifier: ClassifierKind,
}

impl Default for ParseOptions {
    fn default() -> Self {
        Self {
            hetatm: false,
            hydrogen: false,
            join_models: false,
            separate_models: false,
            separate_chains: false,
            skip_unknown: false,
            halt_at_unknown: false,
            chain_groups: Vec::new(),
            classifier: ClassifierKind::ProtOr,
        }
    }
}

#[derive(Debug, Clone)]
pub struct AtomMeta {
    pub serial: i32,
    pub atom_name: [u8; 4],
    pub altloc: u8,
    pub res_name: [u8; 3],
    pub chain: u8,
    pub res_num: [u8; 5], // cols 23..27 (4-char resSeq + 1-char iCode)
    pub element: [u8; 2],
    pub is_hetatm: bool,
    pub class: AtomClass,
    pub is_mainchain: bool,
    pub residue_index: usize,
}

impl AtomMeta {
    #[inline]
    pub fn atom_name_str(&self) -> &str {
        std::str::from_utf8(&self.atom_name).unwrap_or("    ")
    }
    #[inline]
    pub fn res_name_str(&self) -> &str {
        std::str::from_utf8(&self.res_name).unwrap_or("   ")
    }
    #[inline]
    pub fn res_num_str(&self) -> &str {
        std::str::from_utf8(&self.res_num).unwrap_or("     ")
    }
    #[inline]
    pub fn element_str(&self) -> &str {
        std::str::from_utf8(&self.element).unwrap_or("  ")
    }
    #[inline]
    pub fn chain_char(&self) -> char {
        self.chain as char
    }
}

#[derive(Debug, Clone)]
pub struct ResidueInfo {
    pub res_name: [u8; 3],
    pub chain: u8,
    pub res_num: [u8; 5],
    pub first_atom: usize,
    pub last_atom: usize, // exclusive
}

impl ResidueInfo {
    #[inline]
    pub fn res_name_str(&self) -> &str {
        std::str::from_utf8(&self.res_name).unwrap_or("   ")
    }
    #[inline]
    pub fn res_num_str(&self) -> &str {
        std::str::from_utf8(&self.res_num).unwrap_or("     ")
    }
    #[inline]
    pub fn chain_char(&self) -> char {
        self.chain as char
    }
}

#[derive(Debug, Clone)]
pub struct Structure {
    pub label: String,
    pub model: i32,
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub z: Vec<f64>,
    pub radius: Vec<f64>,
    pub atoms: Vec<AtomMeta>,
    pub residues: Vec<ResidueInfo>,
    pub chains: Vec<u8>,
}

impl Structure {
    pub fn new(label: String, model: i32) -> Self {
        Self {
            label,
            model,
            x: Vec::new(),
            y: Vec::new(),
            z: Vec::new(),
            radius: Vec::new(),
            atoms: Vec::new(),
            residues: Vec::new(),
            chains: Vec::new(),
        }
    }

    #[inline]
    pub fn n_atoms(&self) -> usize {
        self.x.len()
    }

    pub fn from_coords(coords: &[[f64; 3]], radii: &[f64]) -> Self {
        assert_eq!(coords.len(), radii.len());
        let n = coords.len();
        let mut s = Self::new("coords".to_string(), 1);
        s.x.reserve(n);
        s.y.reserve(n);
        s.z.reserve(n);
        s.radius.reserve(n);
        s.atoms.reserve(n);
        for i in 0..n {
            s.x.push(coords[i][0]);
            s.y.push(coords[i][1]);
            s.z.push(coords[i][2]);
            s.radius.push(radii[i]);
            s.atoms.push(AtomMeta {
                serial: (i + 1) as i32,
                atom_name: *b" X  ",
                altloc: b' ',
                res_name: *b"UNK",
                chain: b'A',
                res_num: *b"   1 ",
                element: *b"  ",
                is_hetatm: false,
                class: AtomClass::Unknown,
                is_mainchain: false,
                residue_index: 0,
            });
        }
        if n > 0 {
            s.residues.push(ResidueInfo {
                res_name: *b"UNK",
                chain: b'A',
                res_num: *b"   1 ",
                first_atom: 0,
                last_atom: n,
            });
            s.chains.push(b'A');
        }
        s
    }

    fn push_atom(
        &mut self,
        x: f64,
        y: f64,
        z: f64,
        radius: f64,
        mut meta: AtomMeta,
    ) {
        let idx = self.x.len();
        let res_idx = match self.residues.last_mut() {
            Some(last)
                if last.chain == meta.chain
                    && last.res_num == meta.res_num
                    && last.res_name == meta.res_name =>
            {
                last.last_atom = idx + 1;
                self.residues.len() - 1
            }
            _ => {
                let ri = self.residues.len();
                self.residues.push(ResidueInfo {
                    res_name: meta.res_name,
                    chain: meta.chain,
                    res_num: meta.res_num,
                    first_atom: idx,
                    last_atom: idx + 1,
                });
                ri
            }
        };
        meta.residue_index = res_idx;
        if !self.chains.contains(&meta.chain) {
            self.chains.push(meta.chain);
        }
        self.x.push(x);
        self.y.push(y);
        self.z.push(z);
        self.radius.push(radius);
        self.atoms.push(meta);
    }

    /// Filter structure to a subset of chain labels.
    pub fn subset_chains(&self, chains_keep: &[u8], label_suffix: &str) -> Self {
        let mut out = Structure::new(format!("{}{}", self.label, label_suffix), self.model);
        for i in 0..self.n_atoms() {
            if chains_keep.contains(&self.atoms[i].chain) {
                out.push_atom(
                    self.x[i],
                    self.y[i],
                    self.z[i],
                    self.radius[i],
                    self.atoms[i].clone(),
                );
            }
        }
        out
    }
}

/// Fast ASCII float parser optimized for PDB fixed-width numeric fields (`%8.3f`),
/// falling back to `std::str::FromStr` for scientific notation.
#[inline]
fn parse_pdb_f64(bytes: &[u8]) -> Option<f64> {
    let mut i = 0;
    let len = bytes.len();
    while i < len && bytes[i] == b' ' {
        i += 1;
    }
    if i == len {
        return None;
    }
    let mut neg = false;
    if bytes[i] == b'-' {
        neg = true;
        i += 1;
    } else if bytes[i] == b'+' {
        i += 1;
    }

    let mut int_part: i64 = 0;
    let mut frac_part: i64 = 0;
    let mut frac_scale: f64 = 1.0;
    let mut seen_digit = false;
    let mut in_frac = false;

    while i < len {
        let b = bytes[i];
        if b.is_ascii_digit() {
            seen_digit = true;
            let d = (b - b'0') as i64;
            if in_frac {
                if frac_part < 1_000_000_000_000 {
                    frac_part = frac_part * 10 + d;
                    frac_scale *= 10.0;
                }
            } else {
                if int_part > 1_000_000_000_000 {
                    return std::str::from_utf8(bytes).ok()?.trim().parse::<f64>().ok();
                }
                int_part = int_part * 10 + d;
            }
        } else if b == b'.' && !in_frac {
            in_frac = true;
        } else if b == b' ' || b == b'\r' || b == b'\n' || b == b'\t' {
            break;
        } else {
            return std::str::from_utf8(bytes).ok()?.trim().parse::<f64>().ok();
        }
        i += 1;
    }

    if !seen_digit {
        return None;
    }
    let val = (int_part as f64) + (frac_part as f64) / frac_scale;
    Some(if neg { -val } else { val })
}

#[inline]
fn parse_pdb_i32(bytes: &[u8]) -> i32 {
    let mut i = 0;
    let len = bytes.len();
    while i < len && bytes[i] == b' ' {
        i += 1;
    }
    let mut neg = false;
    if i < len && bytes[i] == b'-' {
        neg = true;
        i += 1;
    }
    let mut v: i32 = 0;
    while i < len && bytes[i].is_ascii_digit() {
        v = v.saturating_mul(10).saturating_add((bytes[i] - b'0') as i32);
        i += 1;
    }
    if neg { -v } else { v }
}

#[inline]
fn is_hydrogen_record(atom_raw: &[u8; 4], elem_trimmed: &str) -> bool {
    if !elem_trimmed.is_empty() {
        return elem_trimmed.eq_ignore_ascii_case("H") || elem_trimmed.eq_ignore_ascii_case("D");
    }
    // PDB convention when columns 77-78 are missing:
    // Hydrogen has 'H'/'D' at col 13 (index 0) or col 14 (index 1) preceded by space or digit.
    let b0 = atom_raw[0];
    let b1 = atom_raw[1];
    if b0 == b'H' || b0 == b'D' {
        return true;
    }
    if (b0 == b' ' || b0.is_ascii_digit()) && (b1 == b'H' || b1 == b'D') {
        return true;
    }
    false
}

/// Parse a PDB file from disk into one or more `Structure`s according to `opts`.
pub fn parse_pdb_file(path: &Path, opts: &ParseOptions) -> Result<Vec<Structure>, String> {
    let data = fs::read(path).map_err(|e| format!("failed to read {}: {}", path.display(), e))?;
    let label = path.to_string_lossy().into_owned();
    parse_pdb_bytes(&data, &label, opts)
}

/// Parse PDB bytes into one or more `Structure`s.
pub fn parse_pdb_bytes(
    data: &[u8],
    label: &str,
    opts: &ParseOptions,
) -> Result<Vec<Structure>, String> {
    let mut models: Vec<Structure> = Vec::new();
    let est_atoms = (data.len() / 80).max(16);

    let mut current = Structure::new(label.to_string(), 1);
    current.x.reserve(est_atoms);
    current.y.reserve(est_atoms);
    current.z.reserve(est_atoms);
    current.radius.reserve(est_atoms);
    current.atoms.reserve(est_atoms);

    let mut model_num: i32 = 1;
    let mut seen_model_atoms = false;

    for line in data.split(|&b| b == b'\n') {
        let len = line.len();
        if len < 6 {
            continue;
        }
        let rec = &line[0..6];

        if rec == b"ENDMDL" {
            if !opts.join_models {
                if opts.separate_models {
                    if current.n_atoms() > 0 {
                        models.push(current);
                        model_num += 1;
                        current = Structure::new(label.to_string(), model_num);
                    }
                    seen_model_atoms = false;
                    continue;
                } else if seen_model_atoms {
                    break;
                }
            }
            continue;
        }

        if rec == b"MODEL " {
            if len >= 14 {
                let m = parse_pdb_i32(&line[6..len.min(14)]);
                if m > 0 {
                    model_num = m;
                    if current.n_atoms() == 0 {
                        current.model = model_num;
                    }
                }
            }
            continue;
        }

        let is_atom = rec == b"ATOM  ";
        let is_hetatm = rec == b"HETATM";
        if !is_atom && !(is_hetatm && opts.hetatm) {
            continue;
        }
        if len < 54 {
            continue;
        }

        // Altloc (column 17, 0-based index 16): FreeSASA keeps ' ', 'A', or '1'
        let altloc = line[16];
        if altloc != b' ' && altloc != b'A' && altloc != b'1' {
            continue;
        }

        let mut atom_name = [b' '; 4];
        atom_name.copy_from_slice(&line[12..16]);

        let mut element = [b' '; 2];
        if len >= 78 {
            element.copy_from_slice(&line[76..78]);
        } else if len == 77 {
            element[0] = line[76];
        }
        let elem_trimmed = std::str::from_utf8(&element).unwrap_or("").trim();

        if !opts.hydrogen && is_hydrogen_record(&atom_name, elem_trimmed) {
            continue;
        }

        let x = match parse_pdb_f64(&line[30..38]) {
            Some(v) => v,
            None => continue,
        };
        let y = match parse_pdb_f64(&line[38..46]) {
            Some(v) => v,
            None => continue,
        };
        let z = match parse_pdb_f64(&line[46..54]) {
            Some(v) => v,
            None => continue,
        };

        let mut res_name = [b' '; 3];
        res_name.copy_from_slice(&line[17..20]);
        let chain = line[21];
        let mut res_num = [b' '; 5];
        res_num.copy_from_slice(&line[22..27]);

        let res_trimmed = std::str::from_utf8(&res_name).unwrap_or("").trim();
        let atom_trimmed = std::str::from_utf8(&atom_name).unwrap_or("").trim();

        let clf = classify_atom(opts.classifier, res_trimmed, atom_trimmed, elem_trimmed);
        if !clf.known && clf.radius <= 0.0 {
            if opts.halt_at_unknown {
                return Err(format!(
                    "unknown atom '{}' in residue '{}' (halt-at-unknown enabled)",
                    atom_trimmed, res_trimmed
                ));
            }
            if opts.skip_unknown {
                continue;
            }
        } else if !clf.known && opts.skip_unknown {
            continue;
        } else if !clf.known && opts.halt_at_unknown {
            return Err(format!(
                "unknown atom '{}' in residue '{}' (halt-at-unknown enabled)",
                atom_trimmed, res_trimmed
            ));
        }

        let serial = parse_pdb_i32(&line[6..11]);
        let mainchain = is_mainchain_atom(atom_trimmed);

        current.push_atom(
            x,
            y,
            z,
            clf.radius,
            AtomMeta {
                serial,
                atom_name,
                altloc,
                res_name,
                chain,
                res_num,
                element,
                is_hetatm,
                class: clf.class,
                is_mainchain: mainchain,
                residue_index: 0,
            },
        );
        seen_model_atoms = true;
    }

    if current.n_atoms() > 0 || models.is_empty() {
        models.push(current);
    }

    // Apply --separate-chains or --chain-groups if requested
    let mut out = Vec::new();
    for st in models {
        if !opts.chain_groups.is_empty() {
            for grp in &opts.chain_groups {
                let keep: Vec<u8> = grp.bytes().collect();
                let sub = st.subset_chains(&keep, &format!(":{}", grp));
                if sub.n_atoms() > 0 {
                    out.push(sub);
                }
            }
        } else if opts.separate_chains && st.chains.len() > 1 {
            for &ch in &st.chains {
                let sub = st.subset_chains(&[ch], &format!(":{}", ch as char));
                if sub.n_atoms() > 0 {
                    out.push(sub);
                }
            }
        } else {
            out.push(st);
        }
    }

    Ok(out)
}
