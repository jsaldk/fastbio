use anyhow::{bail, Context, Result};
use flate2::read::GzDecoder;
use rustc_hash::{FxHashMap, FxHashSet};
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

/// 20 standard amino acids (indices 0..19). Non-standard / HETATM = 20.
pub const AA3_TABLE: [&[u8; 3]; 20] = [
    b"ALA", b"ARG", b"ASN", b"ASP", b"CYS", b"GLN", b"GLU", b"GLY", b"HIS", b"ILE",
    b"LEU", b"LYS", b"MET", b"PHE", b"PRO", b"SER", b"THR", b"TRP", b"TYR", b"VAL",
];

#[inline]
pub fn resname_to_aa_id(res: &[u8; 3]) -> u8 {
    match res {
        b"ALA" => 0,
        b"ARG" => 1,
        b"ASN" => 2,
        b"ASP" => 3,
        b"CYS" => 4,
        b"GLN" => 5,
        b"GLU" => 6,
        b"GLY" => 7,
        b"HIS" => 8,
        b"ILE" => 9,
        b"LEU" => 10,
        b"LYS" => 11,
        b"MET" => 12,
        b"PHE" => 13,
        b"PRO" => 14,
        b"SER" => 15,
        b"THR" => 16,
        b"TRP" => 17,
        b"TYR" => 18,
        b"VAL" => 19,
        _ => 20,
    }
}

/// Exact EnzyMM `PROTEINOGENIC_AMINO_ACIDS + SPECIAL_AMINO_ACIDS` check for `query_residue_count`.
/// Note: in EnzyMM 0.3.1 `utils.py` line 161, `"CSS" "CSO"` is implicitly concatenated to `"CSSCSO"`,
/// while all other 3-letter codes match directly. We check both exact parity and standard codes.
#[inline]
pub fn is_counted_amino_acid_raw(res: &[u8; 3]) -> bool {
    matches!(
        res,
        b"ALA"
            | b"ARG"
            | b"ASN"
            | b"ASP"
            | b"CYS"
            | b"GLN"
            | b"GLU"
            | b"GLY"
            | b"HIS"
            | b"ILE"
            | b"LEU"
            | b"LYS"
            | b"MET"
            | b"PHE"
            | b"PRO"
            | b"SER"
            | b"THR"
            | b"TRP"
            | b"TYR"
            | b"VAL"
            | b"ASX"
            | b"GLX"
            | b"LLP"
            | b"TPQ"
            | b"SEC"
            | b"PYL"
            | b"KCX"
            | b"NEP"
            | b"FGP"
            | b"UNK"
            | b"MSE"
            | b"SEP"
            | b"SMC"
            | b"TPO"
            | b"PTR"
            | b"HYP"
            | b"CME"
            | b"CSD"
            | b"PCA"
            | b"MLY"
            | b"DAL"
            | b"DAR"
            | b"DSG"
            | b"ORN"
            | b"PTM"
    )
}

#[inline]
pub fn is_counted_amino_acid(res_trimmed: &str) -> bool {
    matches!(
        res_trimmed,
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
            | "ASX"
            | "GLX"
            | "LLP"
            | "TPQ"
            | "SEC"
            | "PYL"
            | "KCX"
            | "NEP"
            | "FGP"
            | "UNK"
            | "MSE"
            | "SEP"
            | "SMC"
            | "TPO"
            | "PTR"
            | "HYP"
            | "CME"
            | "CSD"
            | "PCA"
            | "MLY"
            | "DAL"
            | "DAR"
            | "DSG"
            | "ORN"
            | "PTM"
    )
}

/// Encode raw 4-byte PDB atom field to PyJess `_`-padded `[u8; 4]`.
#[inline]
pub fn encode_pdb_atom_name(raw4: &[u8]) -> [u8; 4] {
    let mut out = [b'_'; 4];
    for i in 0..raw4.len().min(4) {
        out[i] = if raw4[i] == b' ' || raw4[i] == 0 {
            b'_'
        } else {
            raw4[i]
        };
    }
    out
}

/// Encode trimmed atom name (e.g. from mmCIF `label_atom_id`) using exact PyJess `Atom.__init__` rule:
/// if len < 4, prepend '_', then right-pad with '_'.
#[inline]
pub fn encode_trimmed_atom_name(name: &str) -> [u8; 4] {
    let b = name.as_bytes();
    let mut out = [b'_'; 4];
    if b.len() < 4 {
        for (i, &c) in b.iter().enumerate() {
            out[i + 1] = if c == b' ' || c == 0 { b'_' } else { c };
        }
    } else {
        for i in 0..4 {
            out[i] = if b[i] == b' ' || b[i] == 0 { b'_' } else { b[i] };
        }
    }
    out
}

/// Encode 3-byte residue name to PyJess `_`-padded `[u8; 3]` (left-aligned, right-padded with '_').
#[inline]
pub fn encode_res_name_raw(raw3: &[u8]) -> [u8; 3] {
    let mut out = [b'_'; 3];
    for i in 0..raw3.len().min(3) {
        out[i] = if raw3[i] == b' ' || raw3[i] == 0 {
            b'_'
        } else {
            raw3[i]
        };
    }
    out
}

#[inline]
pub fn encode_res_name_trimmed(s: &str) -> [u8; 3] {
    let b = s.as_bytes();
    let mut out = [b'_'; 3];
    for i in 0..b.len().min(3) {
        out[i] = if b[i] == b' ' || b[i] == 0 { b'_' } else { b[i] };
    }
    out
}

#[inline]
pub fn decode_res_name(r: &[u8; 3]) -> String {
    let mut s = String::with_capacity(3);
    for &c in r {
        if c != b'_' && c != b' ' && c != 0 {
            s.push(c as char);
        }
    }
    s
}

#[inline]
pub fn decode_atom_name_trimmed(a: &[u8; 4]) -> String {
    let mut s = String::with_capacity(4);
    for &c in a {
        if c != b'_' && c != b' ' && c != 0 {
            s.push(c as char);
        }
    }
    s
}

#[inline]
pub fn decode_atom_name_pdb4(a: &[u8; 4]) -> [u8; 4] {
    let mut out = [b' '; 4];
    for i in 0..4 {
        out[i] = if a[i] == b'_' || a[i] == 0 { b' ' } else { a[i] };
    }
    out
}

#[inline]
pub fn pack_chain_id(c1: u8, c2: u8) -> u16 {
    ((c1 as u16) << 8) | (c2 as u16)
}

#[inline]
pub fn unpack_chain_id(packed: u16) -> (u8, u8) {
    ((packed >> 8) as u8, (packed & 0xff) as u8)
}

#[inline]
pub fn chain_id_to_string(packed: u16) -> String {
    let (c1, c2) = unpack_chain_id(packed);
    let mut s = String::with_capacity(2);
    if c1 != b' ' && c1 != 0 {
        s.push(c1 as char);
    }
    if c2 != b' ' && c2 != 0 {
        s.push(c2 as char);
    }
    s
}

#[inline]
pub fn pack_chain_str(s: &str) -> u16 {
    let b = s.as_bytes();
    if b.len() >= 2 {
        pack_chain_id(b[0], b[1])
    } else if b.len() == 1 {
        pack_chain_id(b' ', b[0])
    } else {
        pack_chain_id(b' ', b'0')
    }
}

#[derive(Debug, Clone)]
pub struct Atom {
    pub serial: i32,
    pub name: [u8; 4],      // PyJess '_'-padded 4-byte atom name
    pub altloc: u8,
    pub res_name: [u8; 3],  // PyJess '_'-padded 3-byte res name
    pub chain_id: u16,      // packed (chainID1 << 8) | chainID2
    pub res_seq: i32,
    pub icode: u8,
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub occupancy: f64,
    pub temp_factor: f64,
    pub element: [u8; 2],   // right-aligned, '_'-padded or space-padded
    pub charge: i32,
}

/// Pre-indexed residue group for fast geometric search (all atoms sharing `(chain_id, res_seq)`).
#[derive(Debug, Clone)]
pub struct IndexedResidue {
    pub res_seq: i32,
    pub chain_id: u16,
    pub aa_id: u8,          // 0..19 standard AA (only if homogeneous), 20 = non-standard/mixed
    pub res_name: [u8; 3],  // primary residue name
    pub heterogeneous: bool,
    pub atom_indices: Vec<u32>,
}

#[derive(Debug, Clone)]
pub struct Molecule {
    pub id: String,
    pub path: String,
    pub atoms: Vec<Atom>,
    pub query_residue_count: usize,
    /// Residues grouped by `(chain_id, res_seq)` and bucketed by `aa_id` (0..=20)
    pub residues: Vec<IndexedResidue>,
    /// CSR bucket offsets into `residues`: `aa_res_off[aa]..aa_res_off[aa+1]` for aa in 0..=20
    pub aa_res_off: [usize; 22],
    /// Bitmask of non-empty AA buckets (bits 0..=20)
    pub aa_present_mask: u32,
    /// Indices into `residues` that contain atoms with multiple distinct `res_name` values (rare).
    pub heterogeneous_indices: Vec<usize>,
}

impl Molecule {
    pub fn from_atoms(id: String, path: String, atoms: Vec<Atom>) -> Self {
        let mut counted_res_seqs: FxHashSet<i32> = FxHashSet::default();
        for a in &atoms {
            if is_counted_amino_acid_raw(&a.res_name) {
                counted_res_seqs.insert(a.res_seq);
            }
        }
        let query_residue_count = counted_res_seqs.len();

        // Group atoms by (chain_id, res_seq) preserving first-seen order
        let mut map: FxHashMap<(u16, i32), usize> = FxHashMap::default();
        let mut raw_res: Vec<IndexedResidue> = Vec::with_capacity(atoms.len() / 7 + 16);
        for (idx, a) in atoms.iter().enumerate() {
            let key = (a.chain_id, a.res_seq);
            if let Some(&ridx) = map.get(&key) {
                let r = &mut raw_res[ridx];
                if a.res_name != r.res_name {
                    r.heterogeneous = true;
                    r.aa_id = 20;
                }
                r.atom_indices.push(idx as u32);
            } else {
                let ridx = raw_res.len();
                map.insert(key, ridx);
                let aa_id = resname_to_aa_id(&a.res_name);
                raw_res.push(IndexedResidue {
                    res_seq: a.res_seq,
                    chain_id: a.chain_id,
                    aa_id,
                    res_name: a.res_name,
                    heterogeneous: false,
                    atom_indices: vec![idx as u32],
                });
            }
        }

        // Bucket residues by aa_id in 0..=20
        let mut counts = [0usize; 21];
        for r in &raw_res {
            counts[r.aa_id as usize] += 1;
        }
        let mut aa_res_off = [0usize; 22];
        let mut aa_present_mask = 0u32;
        for aa in 0..21 {
            aa_res_off[aa + 1] = aa_res_off[aa] + counts[aa];
            if counts[aa] > 0 {
                aa_present_mask |= 1u32 << aa;
            }
        }
        let mut buckets: Vec<Vec<IndexedResidue>> = (0..21)
            .map(|aa| Vec::with_capacity(counts[aa]))
            .collect();
        for r in raw_res {
            buckets[r.aa_id as usize].push(r);
        }
        let mut residues = Vec::with_capacity(aa_res_off[21]);
        for mut b in buckets {
            residues.append(&mut b);
        }
        let heterogeneous_indices: Vec<usize> = residues
            .iter()
            .enumerate()
            .filter_map(|(i, r)| if r.heterogeneous { Some(i) } else { None })
            .collect();

        Self {
            id,
            path,
            atoms,
            query_residue_count,
            residues,
            aa_res_off,
            aa_present_mask,
            heterogeneous_indices,
        }
    }

    pub fn filter_conserved(self, cutoff: f64) -> Self {
        if cutoff <= 0.0 {
            return self;
        }
        let filtered: Vec<Atom> = self
            .atoms
            .into_iter()
            .filter(|a| a.temp_factor >= cutoff)
            .collect();
        Self::from_atoms(self.id, self.path, filtered)
    }
}

fn read_file_bytes_auto_gz(path: &Path) -> Result<Vec<u8>> {
    let f = File::open(path).with_context(|| format!("Failed to open {}", path.display()))?;
    let mut reader = BufReader::new(f);
    let mut raw = Vec::new();
    reader.read_to_end(&mut raw)?;
    if raw.len() >= 2 && raw[0] == 0x1f && raw[1] == 0x8b {
        let mut dec = GzDecoder::new(&raw[..]);
        let mut out = Vec::with_capacity(raw.len() * 4);
        dec.read_to_end(&mut out)
            .with_context(|| format!("Failed to decompress gzip {}", path.display()))?;
        Ok(out)
    } else {
        Ok(raw)
    }
}

#[inline]
fn parse_f64_slice(s: &[u8]) -> Option<f64> {
    std::str::from_utf8(s).ok()?.trim().parse::<f64>().ok()
}

#[inline]
fn parse_i32_slice(s: &[u8]) -> Option<i32> {
    std::str::from_utf8(s).ok()?.trim().parse::<i32>().ok()
}

/// Fast PDB parser matching PyJess `PDBMoleculeParser` + `Atom_parse` semantics.
fn parse_pdb_bytes(
    data: &[u8],
    path_str: &str,
    fallback_id: &str,
    skip_hetatm: bool,
    ignore_endmdl: bool,
) -> Result<(Option<String>, Vec<Atom>)> {
    let mut header_id: Option<String> = None;
    let mut atoms = Vec::with_capacity(data.len() / 80 + 64);

    for line in data.split(|&b| b == b'\n') {
        let line = if line.ends_with(b"\r") {
            &line[..line.len() - 1]
        } else {
            line
        };
        if line.len() < 6 {
            continue;
        }
        if line.starts_with(b"ATOM  ") || (!skip_hetatm && line.starts_with(b"HETATM")) {
            if line.len() < 54 {
                continue;
            }
            let serial = parse_i32_slice(&line[6..11]).unwrap_or(0);
            let name = encode_pdb_atom_name(&line[12..16]);
            let altloc = line[16];
            let res_name = encode_res_name_raw(&line[17..20]);
            let c1 = line[20];
            let c2 = line[21];
            let chain_id = if (c1 == b' ' || c1 == 0) && (c2 == b' ' || c2 == 0) {
                pack_chain_id(b' ', b'0')
            } else {
                pack_chain_id(c1, c2)
            };
            let res_seq = parse_i32_slice(&line[22..26]).unwrap_or(0);
            let icode = if line.len() > 26 { line[26] } else { b' ' };
            let x = match parse_f64_slice(&line[30..38]) {
                Some(v) => v,
                None => continue,
            };
            let y = match parse_f64_slice(&line[38..46]) {
                Some(v) => v,
                None => continue,
            };
            let z = match parse_f64_slice(&line[46..54]) {
                Some(v) => v,
                None => continue,
            };
            let occupancy = if line.len() >= 60 {
                parse_f64_slice(&line[54..60]).unwrap_or(0.0)
            } else {
                0.0
            };
            let temp_factor = if line.len() >= 66 {
                parse_f64_slice(&line[60..66]).unwrap_or(0.0)
            } else {
                0.0
            };
            let mut element = [b'_'; 2];
            if line.len() >= 78 {
                let e0 = line[76];
                let e1 = line[77];
                element[0] = if e0 == b' ' || e0 == 0 { b'_' } else { e0 };
                element[1] = if e1 == b' ' || e1 == 0 { b'_' } else { e1 };
            }
            atoms.push(Atom {
                serial,
                name,
                altloc,
                res_name,
                chain_id,
                res_seq,
                icode,
                x,
                y,
                z,
                occupancy,
                temp_factor,
                element,
                charge: 0,
            });
        } else if line.starts_with(b"HEADER") {
            if header_id.is_none() && line.len() >= 66 {
                if let Ok(s) = std::str::from_utf8(&line[62..66]) {
                    let trimmed = s.trim();
                    if !trimmed.is_empty() {
                        header_id = Some(trimmed.to_string());
                    }
                }
            }
        } else if line.starts_with(b"ENDMDL") && !ignore_endmdl {
            break;
        }
    }

    if atoms.is_empty() {
        bail!(
            "Received an empty molecule from {}. Is this file in PDB or CIF/mmCIF format?",
            path_str
        );
    }
    let _ = fallback_id;
    Ok((header_id, atoms))
}

/// Tokenize one mmCIF data line (handling single/double quotes and unquoted whitespace tokens).
fn split_cif_row<'a>(line: &'a str, out: &mut Vec<&'a str>) {
    out.clear();
    let b = line.as_bytes();
    let n = b.len();
    let mut i = 0;
    while i < n {
        while i < n && (b[i] == b' ' || b[i] == b'\t' || b[i] == b'\r') {
            i += 1;
        }
        if i >= n {
            break;
        }
        if b[i] == b'#' {
            break;
        }
        if b[i] == b'\'' || b[i] == b'"' {
            let quote = b[i];
            i += 1;
            let start = i;
            while i < n {
                if b[i] == quote && (i + 1 == n || b[i + 1] == b' ' || b[i + 1] == b'\t' || b[i + 1] == b'\r') {
                    break;
                }
                i += 1;
            }
            out.push(&line[start..i]);
            if i < n {
                i += 1;
            }
        } else {
            let start = i;
            while i < n && b[i] != b' ' && b[i] != b'\t' && b[i] != b'\r' {
                i += 1;
            }
            out.push(&line[start..i]);
        }
    }
}

/// Fast native mmCIF parser matching PyJess `CIFMoleculeParser` (`use_author=false` default).
fn parse_cif_bytes(
    data: &[u8],
    path_str: &str,
    use_author: bool,
    skip_hetatm: bool,
    ignore_endmdl: bool,
) -> Result<(Option<String>, Vec<Atom>)> {
    let text = std::str::from_utf8(data)
        .with_context(|| format!("Non-UTF8 mmCIF file {}", path_str))?;

    let mut block_id: Option<String> = None;
    let mut atoms = Vec::with_capacity(data.len() / 90 + 64);

    let mut lines = text.lines().peekable();
    let mut cols: Vec<&str> = Vec::with_capacity(32);
    let mut tokens: Vec<&str> = Vec::with_capacity(32);

    while let Some(line) = lines.next() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if block_id.is_none() && trimmed.len() > 5 && trimmed[..5].eq_ignore_ascii_case("data_") {
            let name = trimmed[5..].trim();
            if !name.is_empty() {
                block_id = Some(name.to_string());
            }
            continue;
        }
        if trimmed.eq_ignore_ascii_case("loop_") {
            cols.clear();
            let mut is_atom_site = false;
            while let Some(&next_line) = lines.peek() {
                let nt = next_line.trim();
                if nt.starts_with('_') {
                    lines.next();
                    if let Some(rest) = nt.strip_prefix("_atom_site.") {
                        is_atom_site = true;
                        cols.push(rest.split_whitespace().next().unwrap_or(rest));
                    } else {
                        cols.push(nt);
                    }
                } else {
                    break;
                }
            }
            if !is_atom_site {
                continue;
            }

            let find_col = |name: &str| cols.iter().position(|&c| c == name);
            let c_id = find_col("id");
            let c_type = find_col("type_symbol");
            let c_atom = find_col(if use_author { "auth_atom_id" } else { "label_atom_id" });
            let c_alt = find_col("label_alt_id");
            let c_comp = find_col(if use_author { "auth_comp_id" } else { "label_comp_id" });
            let c_asym = find_col(if use_author { "auth_asym_id" } else { "label_asym_id" });
            let c_seq = find_col(if use_author { "auth_seq_id" } else { "label_seq_id" });
            let c_ins = find_col("pdbx_PDB_ins_code");
            let c_x = find_col("Cartn_x");
            let c_y = find_col("Cartn_y");
            let c_z = find_col("Cartn_z");
            let c_occ = find_col("occupancy");
            let c_bfac = find_col("B_iso_or_equiv");
            let c_chg = find_col("pdbx_formal_charge");
            let c_grp = find_col("group_PDB");
            let c_mdl = find_col("pdbx_PDB_model_num");

            let (c_id, c_type, c_atom, c_alt, c_comp, c_asym, c_seq, c_x, c_y, c_z, c_occ, c_bfac, c_mdl) =
                match (c_id, c_type, c_atom, c_alt, c_comp, c_asym, c_seq, c_x, c_y, c_z, c_occ, c_bfac, c_mdl) {
                    (Some(a), Some(b), Some(c), Some(d), Some(e), Some(f), Some(g), Some(h), Some(i), Some(j), Some(k), Some(l), Some(m)) => {
                        (a, b, c, d, e, f, g, h, i, j, k, l, m)
                    }
                    _ => bail!("Missing required _atom_site columns in mmCIF {}", path_str),
                };

            let mut max_res_num: i32 = 0;
            let n_cols = cols.len();
            while let Some(&row_line) = lines.peek() {
                let rt = row_line.trim();
                if rt.is_empty() || rt.starts_with('#') {
                    lines.next();
                    continue;
                }
                if rt.starts_with('_')
                    || rt.eq_ignore_ascii_case("loop_")
                    || (rt.len() >= 5 && rt[..5].eq_ignore_ascii_case("data_"))
                    || rt.starts_with(";")
                {
                    break;
                }
                lines.next();
                split_cif_row(row_line, &mut tokens);
                if tokens.len() < n_cols {
                    continue;
                }

                if !ignore_endmdl && tokens[c_mdl] != "1" {
                    break;
                }
                let grp = c_grp.map(|i| tokens[i]).unwrap_or("ATOM");
                if grp != "ATOM" && (grp != "HETATM" || skip_hetatm) {
                    continue;
                }

                let res_seq = if tokens[c_seq] == "." && grp == "HETATM" {
                    let v = max_res_num;
                    max_res_num += 1;
                    v
                } else {
                    let v = tokens[c_seq].parse::<i32>().unwrap_or(0);
                    if v > max_res_num {
                        max_res_num = v;
                    }
                    v
                };

                let serial = tokens[c_id].parse::<i32>().unwrap_or(0);
                let name = encode_trimmed_atom_name(tokens[c_atom].trim_matches('"'));
                let altloc = if tokens[c_alt] == "." || tokens[c_alt].is_empty() {
                    b' '
                } else {
                    tokens[c_alt].as_bytes()[0]
                };
                let res_name = encode_res_name_trimmed(tokens[c_comp]);
                let chain_id = pack_chain_str(tokens[c_asym]);
                let icode = match c_ins {
                    Some(ci) if tokens[ci] != "?" && tokens[ci] != "." && !tokens[ci].is_empty() => {
                        tokens[ci].as_bytes()[0]
                    }
                    _ => b' ',
                };
                let x = tokens[c_x].parse::<f64>().unwrap_or(0.0);
                let y = tokens[c_y].parse::<f64>().unwrap_or(0.0);
                let z = tokens[c_z].parse::<f64>().unwrap_or(0.0);
                let occupancy = if tokens[c_occ] == "." || tokens[c_occ] == "?" {
                    0.0
                } else {
                    tokens[c_occ].parse::<f64>().unwrap_or(0.0)
                };
                let temp_factor = if tokens[c_bfac] == "." || tokens[c_bfac] == "?" {
                    0.0
                } else {
                    tokens[c_bfac].parse::<f64>().unwrap_or(0.0)
                };
                let charge = match c_chg {
                    Some(cc) if tokens[cc] != "?" && tokens[cc] != "." => {
                        tokens[cc].parse::<i32>().unwrap_or(0)
                    }
                    _ => 0,
                };
                let eb = tokens[c_type].as_bytes();
                let element = if eb.len() >= 2 {
                    [eb[0], eb[1]]
                } else if eb.len() == 1 {
                    [b'_', eb[0]]
                } else {
                    [b'_', b'_']
                };

                atoms.push(Atom {
                    serial,
                    name,
                    altloc,
                    res_name,
                    chain_id,
                    res_seq,
                    icode,
                    x,
                    y,
                    z,
                    occupancy,
                    temp_factor,
                    element,
                    charge,
                });
            }
            break;
        }
    }

    if atoms.is_empty() {
        bail!(
            "Received an empty molecule from {}. Is this file in PDB or CIF/mmCIF format?",
            path_str
        );
    }
    Ok((block_id, atoms))
}

fn detect_is_cif(data: &[u8]) -> bool {
    for line in data.split(|&b| b == b'\n').take(64) {
        let mut s = line;
        while !s.is_empty() && (s[0] == b' ' || s[0] == b'\t' || s[0] == b'\r') {
            s = &s[1..];
        }
        if s.is_empty() || s[0] == b'#' {
            continue;
        }
        if s.len() >= 5
            && (s[..5].eq_ignore_ascii_case(b"data_") || s[..5].eq_ignore_ascii_case(b"loop_"))
        {
            return true;
        }
        return false;
    }
    false
}

/// Extract stem matching Python `Path(p).stem` (also stripping `.pdb`/`.cif` before `.gz`).
pub fn file_stem_like_python(path: &Path) -> String {
    let fname = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("unknown");
    let stripped = if let Some(s) = fname.strip_suffix(".gz") {
        s
    } else {
        fname
    };
    Path::new(stripped)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(stripped)
        .to_string()
}

pub fn load_molecule_file(
    path: &Path,
    conservation_cutoff: f64,
    use_author: bool,
    skip_hetatm: bool,
    ignore_endmdl: bool,
) -> Result<(Option<String>, String, Molecule)> {
    let bytes = read_file_bytes_auto_gz(path)?;
    let stem = file_stem_like_python(path);
    let path_str = path.to_string_lossy().into_owned();
    let is_cif = detect_is_cif(&bytes);
    let (parsed_id, atoms) = if is_cif {
        parse_cif_bytes(&bytes, &path_str, use_author, skip_hetatm, ignore_endmdl)?
    } else {
        parse_pdb_bytes(&bytes, &path_str, &stem, skip_hetatm, ignore_endmdl)?
    };
    let mut mol = Molecule::from_atoms(
        parsed_id.clone().unwrap_or_else(|| stem.clone()),
        path_str,
        atoms,
    );
    if conservation_cutoff > 0.0 {
        mol = mol.filter_conserved(conservation_cutoff);
    }
    Ok((parsed_id, stem, mol))
}

/// Load a list of molecule files matching EnzyMM `load_molecules` ID deduplication semantics.
pub fn load_molecules(
    paths: &[std::path::PathBuf],
    conservation_cutoff: f64,
    use_author: bool,
    skip_hetatm: bool,
    ignore_endmdl: bool,
) -> Result<Vec<Molecule>> {
    use rayon::prelude::*;

    if paths.is_empty() {
        bail!("No input files were passed. Use -i and/or -l.");
    }

    // Parallel file read + parse across all cores
    let parsed: Result<Vec<(Option<String>, String, Molecule)>> = paths
        .par_iter()
        .map(|p| load_molecule_file(p, conservation_cutoff, use_author, skip_hetatm, ignore_endmdl))
        .collect();
    let mut parsed = parsed?;

    // Deterministic EnzyMM ID deduplication pass
    let mut stem_counter: FxHashMap<String, usize> = FxHashMap::default();
    let mut id_counter: FxHashMap<String, usize> = FxHashMap::default();
    let mut molecules = Vec::with_capacity(parsed.len());

    for (parsed_id, stem, mut mol) in parsed.drain(..) {
        let sc = stem_counter.entry(stem.clone()).or_insert(0);
        *sc += 1;
        let unique_id = if *sc > 1 {
            format!("{}_{}", stem, *sc)
        } else {
            stem.clone()
        };
        if let Some(pid) = parsed_id {
            let ic = id_counter.entry(pid.clone()).or_insert(0);
            *ic += 1;
            if *ic > 1 {
                mol.id = format!("{}_{}", stem, *ic);
            } else {
                mol.id = pid;
            }
        } else {
            mol.id = unique_id;
        }
        molecules.push(mol);
    }

    Ok(molecules)
}
