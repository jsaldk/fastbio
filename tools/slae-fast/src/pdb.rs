use anyhow::{bail, Context, Result};
use flate2::read::GzDecoder;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

pub const NUM_ATOM37: usize = 37;

#[derive(Debug, Clone)]
pub struct ParsedStructure {
    pub id: String,
    pub pos: Vec<[f32; 3]>,
    pub atom_type: Vec<u8>,
    pub residue_index: Vec<u32>,
    pub res_atom_ptr: Vec<u32>, // len = n_residues + 1
    pub plddt: Vec<f32>,        // len = n_residues (NaN if unavailable)
    pub sequence: String,       // 1-letter AA per residue
    pub n_residues: usize,
}

#[inline]
pub fn atom37_index(name: &[u8]) -> Option<u8> {
    match name {
        b"N" => Some(0),
        b"CA" => Some(1),
        b"C" => Some(2),
        b"O" => Some(3),
        b"CB" => Some(4),
        b"OG" => Some(5),
        b"CG" => Some(6),
        b"CD1" => Some(7),
        b"CD2" => Some(8),
        b"CE1" => Some(9),
        b"CE2" => Some(10),
        b"CZ" => Some(11),
        b"OD1" => Some(12),
        b"ND2" => Some(13),
        b"CG1" => Some(14),
        b"CG2" => Some(15),
        b"CD" => Some(16),
        b"CE" => Some(17),
        b"NZ" => Some(18),
        b"OD2" => Some(19),
        b"OE1" => Some(20),
        b"NE2" => Some(21),
        b"OE2" => Some(22),
        b"OH" => Some(23),
        b"NE" => Some(24),
        b"NH1" => Some(25),
        b"NH2" => Some(26),
        b"OG1" => Some(27),
        b"SD" => Some(28),
        b"ND1" => Some(29),
        b"SG" => Some(30),
        b"NE1" => Some(31),
        b"CE3" => Some(32),
        b"CZ2" => Some(33),
        b"CZ3" => Some(34),
        b"CH2" => Some(35),
        b"OXT" => Some(36),
        _ => None,
    }
}

#[inline]
pub fn resname_to_aa1(res: &[u8]) -> char {
    match res {
        b"ALA" => 'A',
        b"ARG" => 'R',
        b"ASN" => 'N',
        b"ASP" => 'D',
        b"CYS" => 'C',
        b"GLN" => 'Q',
        b"GLU" => 'E',
        b"GLY" => 'G',
        b"HIS" => 'H',
        b"ILE" => 'I',
        b"LEU" => 'L',
        b"LYS" => 'K',
        b"MET" | b"MSE" => 'M',
        b"PHE" => 'F',
        b"PRO" => 'P',
        b"SER" => 'S',
        b"THR" => 'T',
        b"TRP" => 'W',
        b"TYR" => 'Y',
        b"VAL" => 'V',
        _ => 'X',
    }
}

#[inline]
fn trim_ascii(bytes: &[u8]) -> &[u8] {
    let mut s = 0;
    let mut e = bytes.len();
    while s < e && bytes[s].is_ascii_whitespace() {
        s += 1;
    }
    while e > s && bytes[e - 1].is_ascii_whitespace() {
        e -= 1;
    }
    &bytes[s..e]
}

#[inline]
fn to_upper_buf<const N: usize>(src: &[u8], dst: &mut [u8; N]) -> usize {
    let len = src.len().min(N);
    for i in 0..len {
        dst[i] = src[i].to_ascii_uppercase();
    }
    len
}

#[inline]
fn is_hydrogen_pdb(line: &[u8], atom_name: &[u8]) -> bool {
    if line.len() >= 78 {
        let el = trim_ascii(&line[76..78]);
        if !el.is_empty() {
            let mut b = [0u8; 4];
            let n = to_upper_buf(el, &mut b);
            return &b[..n] == b"H" || &b[..n] == b"D";
        }
    }
    let mut i = 0;
    while i < atom_name.len() && (atom_name[i] >= b'1' && atom_name[i] <= b'9') {
        i += 1;
    }
    i < atom_name.len() && (atom_name[i] == b'H' || atom_name[i] == b'D')
}

#[inline]
fn parse_i32_fast(bytes: &[u8]) -> Option<i32> {
    let b = trim_ascii(bytes);
    if b.is_empty() {
        return None;
    }
    let mut neg = false;
    let mut idx = 0;
    if b[0] == b'-' {
        neg = true;
        idx = 1;
    } else if b[0] == b'+' {
        idx = 1;
    }
    if idx >= b.len() {
        return None;
    }
    let mut acc: i32 = 0;
    for &c in &b[idx..] {
        if !c.is_ascii_digit() {
            return None;
        }
        acc = acc.checked_mul(10)?.checked_add((c - b'0') as i32)?;
    }
    Some(if neg { -acc } else { acc })
}

#[inline]
fn parse_f32_fast(bytes: &[u8]) -> Option<f32> {
    let b = trim_ascii(bytes);
    if b.is_empty() {
        return None;
    }
    // Fast path for standard fixed-point PDB coordinates (e.g. " -12.345")
    let mut idx = 0;
    let neg = if b[0] == b'-' {
        idx = 1;
        true
    } else if b[0] == b'+' {
        idx = 1;
        false
    } else {
        false
    };
    if idx >= b.len() {
        return None;
    }
    let mut int_part: u64 = 0;
    let mut frac_part: u64 = 0;
    let mut frac_scale: f64 = 1.0;
    let mut seen_dot = false;
    let mut seen_digit = false;
    while idx < b.len() {
        let c = b[idx];
        if c.is_ascii_digit() {
            seen_digit = true;
            if !seen_dot {
                int_part = int_part.wrapping_mul(10).wrapping_add((c - b'0') as u64);
            } else {
                frac_part = frac_part.wrapping_mul(10).wrapping_add((c - b'0') as u64);
                frac_scale *= 10.0;
            }
            idx += 1;
        } else if c == b'.' && !seen_dot {
            seen_dot = true;
            idx += 1;
        } else {
            // Fall back to std parser for scientific notation etc.
            return std::str::from_utf8(b).ok()?.parse::<f32>().ok();
        }
    }
    if !seen_digit {
        return None;
    }
    let mut val = (int_part as f64) + (frac_part as f64) / frac_scale;
    if neg {
        val = -val;
    }
    Some(val as f32)
}

struct ResidueSlots {
    res_name: [u8; 3],
    coords: [[f32; 3]; NUM_ATOM37],
    present_mask: u64,
    altloc: [u8; NUM_ATOM37],
    ca_bfactor: f32,
    any_bfactor: f32,
}

impl ResidueSlots {
    fn new(res_name: [u8; 3]) -> Self {
        Self {
            res_name,
            coords: [[0.0; 3]; NUM_ATOM37],
            present_mask: 0,
            altloc: [0u8; NUM_ATOM37],
            ca_bfactor: f32::NAN,
            any_bfactor: f32::NAN,
        }
    }

    #[inline]
    fn insert_atom(&mut self, slot: usize, coord: [f32; 3], alt: u8, bfactor: f32) {
        let bit = 1u64 << slot;
        let already = (self.present_mask & bit) != 0;
        if already {
            // Keep blank or 'A' altloc if already set; otherwise match gemmi last-write-wins for same altloc
            let prev_alt = self.altloc[slot];
            let prev_primary = prev_alt == b' ' || prev_alt == 0 || prev_alt == b'A';
            let cur_primary = alt == b' ' || alt == 0 || alt == b'A';
            if prev_primary && !cur_primary {
                return;
            }
        }
        self.coords[slot] = coord;
        self.present_mask |= bit;
        self.altloc[slot] = alt;
        if bfactor.is_finite() {
            if slot == 1 {
                self.ca_bfactor = bfactor;
            }
            if !self.any_bfactor.is_finite() {
                self.any_bfactor = bfactor;
            }
        }
    }
}

fn finalize_residues(
    id: String,
    residues: BTreeMap<(String, i32), ResidueSlots>,
) -> Result<ParsedStructure> {
    if residues.is_empty() {
        bail!("no supported protein atoms found in {id}");
    }
    let n_residues = residues.len();
    let mut pos = Vec::with_capacity(n_residues * 8);
    let mut atom_type = Vec::with_capacity(n_residues * 8);
    let mut residue_index = Vec::with_capacity(n_residues * 8);
    let mut res_atom_ptr = Vec::with_capacity(n_residues + 1);
    let mut plddt = Vec::with_capacity(n_residues);
    let mut sequence = String::with_capacity(n_residues);

    res_atom_ptr.push(0);
    for (r_idx, (_key, r)) in residues.into_iter().enumerate() {
        sequence.push(resname_to_aa1(&r.res_name));
        let bf = if r.ca_bfactor.is_finite() {
            r.ca_bfactor
        } else {
            r.any_bfactor
        };
        plddt.push(bf);
        let mut mask = r.present_mask;
        while mask != 0 {
            let slot = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            pos.push(r.coords[slot]);
            atom_type.push(slot as u8);
            residue_index.push(r_idx as u32);
        }
        res_atom_ptr.push(pos.len() as u32);
    }
    if pos.is_empty() {
        bail!("structure {id} has zero protein atoms");
    }
    Ok(ParsedStructure {
        id,
        pos,
        atom_type,
        residue_index,
        res_atom_ptr,
        plddt,
        sequence,
        n_residues,
    })
}

pub fn parse_pdb_bytes(data: &[u8], id: String) -> Result<ParsedStructure> {
    let mut residues: BTreeMap<(String, i32), ResidueSlots> = BTreeMap::new();
    let mut seen_atom = false;

    for line in data.split(|&b| b == b'\n') {
        let line = if line.ends_with(b"\r") {
            &line[..line.len() - 1]
        } else {
            line
        };
        if line.len() < 6 {
            continue;
        }
        if line.starts_with(b"ENDMDL") {
            if seen_atom {
                break;
            }
            continue;
        }
        if !line.starts_with(b"ATOM  ") {
            continue;
        }
        if line.len() < 54 {
            continue;
        }
        let mut aname_buf = [0u8; 8];
        let aname_raw = trim_ascii(&line[12..16]);
        let aname_len = to_upper_buf(aname_raw, &mut aname_buf);
        let aname = &aname_buf[..aname_len];
        let slot = match atom37_index(aname) {
            Some(s) => s as usize,
            None => continue,
        };
        if is_hydrogen_pdb(line, aname) {
            continue;
        }
        let res_id = match parse_i32_fast(&line[22..26]) {
            Some(v) => v,
            None => continue,
        };
        let x = match parse_f32_fast(&line[30..38]) {
            Some(v) => v,
            None => continue,
        };
        let y = match parse_f32_fast(&line[38..46]) {
            Some(v) => v,
            None => continue,
        };
        let z = match parse_f32_fast(&line[46..54]) {
            Some(v) => v,
            None => continue,
        };
        let bfactor = if line.len() >= 66 {
            parse_f32_fast(&line[60..66]).unwrap_or(f32::NAN)
        } else {
            f32::NAN
        };
        let alt = line[16];
        let chain_bytes = trim_ascii(&line[21..22]);
        let chain = std::str::from_utf8(chain_bytes).unwrap_or("").to_string();
        let mut rname = [b' '; 3];
        let rraw = trim_ascii(&line[17..20]);
        for i in 0..rraw.len().min(3) {
            rname[i] = rraw[i].to_ascii_uppercase();
        }
        seen_atom = true;
        residues
            .entry((chain, res_id))
            .or_insert_with(|| ResidueSlots::new(rname))
            .insert_atom(slot, [x, y, z], alt, bfactor);
    }

    finalize_residues(id, residues)
}

/// Fast native mmCIF `_atom_site` parser (first model only, ATOM records).
pub fn parse_cif_bytes(data: &[u8], id: String) -> Result<ParsedStructure> {
    let text = std::str::from_utf8(data).context("mmCIF file is not valid UTF-8")?;
    let mut lines = text.lines().peekable();

    let mut col_group: Option<usize> = None;
    let mut col_atom: Option<usize> = None;
    let mut col_alt: Option<usize> = None;
    let mut col_comp: Option<usize> = None;
    let mut col_chain_auth: Option<usize> = None;
    let mut col_chain_label: Option<usize> = None;
    let mut col_seq_auth: Option<usize> = None;
    let mut col_seq_label: Option<usize> = None;
    let mut col_x: Option<usize> = None;
    let mut col_y: Option<usize> = None;
    let mut col_z: Option<usize> = None;
    let mut col_bfac: Option<usize> = None;
    let mut col_elem: Option<usize> = None;
    let mut col_model: Option<usize> = None;

    let mut residues: BTreeMap<(String, i32), ResidueSlots> = BTreeMap::new();
    let mut first_model: Option<String> = None;

    while let Some(line) = lines.next() {
        let trimmed = line.trim();
        if trimmed != "loop_" {
            continue;
        }
        // Check if this loop is _atom_site.
        let mut cols = Vec::new();
        while let Some(&next) = lines.peek() {
            let t = next.trim();
            if t.starts_with('_') {
                cols.push(t);
                lines.next();
            } else {
                break;
            }
        }
        if cols.is_empty() || !cols[0].starts_with("_atom_site.") {
            continue;
        }
        for (idx, &col) in cols.iter().enumerate() {
            match col {
                "_atom_site.group_PDB" => col_group = Some(idx),
                "_atom_site.label_atom_id" => col_atom = Some(idx),
                "_atom_site.auth_atom_id" if col_atom.is_none() => col_atom = Some(idx),
                "_atom_site.label_alt_id" => col_alt = Some(idx),
                "_atom_site.label_comp_id" => col_comp = Some(idx),
                "_atom_site.auth_comp_id" if col_comp.is_none() => col_comp = Some(idx),
                "_atom_site.auth_asym_id" => col_chain_auth = Some(idx),
                "_atom_site.label_asym_id" => col_chain_label = Some(idx),
                "_atom_site.auth_seq_id" => col_seq_auth = Some(idx),
                "_atom_site.label_seq_id" => col_seq_label = Some(idx),
                "_atom_site.Cartn_x" => col_x = Some(idx),
                "_atom_site.Cartn_y" => col_y = Some(idx),
                "_atom_site.Cartn_z" => col_z = Some(idx),
                "_atom_site.B_iso_or_equiv" => col_bfac = Some(idx),
                "_atom_site.type_symbol" => col_elem = Some(idx),
                "_atom_site.pdbx_PDB_model_num" => col_model = Some(idx),
                _ => {}
            }
        }
        let c_atom = col_atom.context("mmCIF missing atom_id")?;
        let c_chain = col_chain_auth.or(col_chain_label).context("mmCIF missing asym_id")?;
        let c_seq = col_seq_auth.or(col_seq_label).context("mmCIF missing seq_id")?;
        let c_x = col_x.context("mmCIF missing Cartn_x")?;
        let c_y = col_y.context("mmCIF missing Cartn_y")?;
        let c_z = col_z.context("mmCIF missing Cartn_z")?;
        let ncols = cols.len();

        let mut toks: Vec<&str> = Vec::with_capacity(ncols);
        while let Some(&next) = lines.peek() {
            let t = next.trim();
            if t.is_empty() || t.starts_with('#') || t.starts_with("loop_") || t.starts_with('_') || t.starts_with("data_") {
                break;
            }
            lines.next();
            toks.clear();
            tokenize_cif_line(t, &mut toks);
            if toks.len() < ncols {
                continue;
            }
            if let Some(cm) = col_model {
                let m = toks[cm];
                match &first_model {
                    None => first_model = Some(m.to_string()),
                    Some(fm) if fm != m => break,
                    _ => {}
                }
            }
            if let Some(cg) = col_group {
                if toks[cg] != "ATOM" {
                    continue;
                }
            }
            if let Some(ce) = col_elem {
                let el = toks[ce];
                if el.eq_ignore_ascii_case("H") || el.eq_ignore_ascii_case("D") {
                    continue;
                }
            }
            let mut aname_buf = [0u8; 8];
            let aname_len = to_upper_buf(toks[c_atom].as_bytes(), &mut aname_buf);
            let slot = match atom37_index(&aname_buf[..aname_len]) {
                Some(s) => s as usize,
                None => continue,
            };
            let res_id = match toks[c_seq].parse::<i32>() {
                Ok(v) => v,
                Err(_) => continue,
            };
            let x = match toks[c_x].parse::<f32>() {
                Ok(v) => v,
                Err(_) => continue,
            };
            let y = match toks[c_y].parse::<f32>() {
                Ok(v) => v,
                Err(_) => continue,
            };
            let z = match toks[c_z].parse::<f32>() {
                Ok(v) => v,
                Err(_) => continue,
            };
            let bfactor = col_bfac
                .and_then(|cb| toks[cb].parse::<f32>().ok())
                .unwrap_or(f32::NAN);
            let alt = col_alt
                .map(|ca| {
                    let s = toks[ca].as_bytes();
                    if s.is_empty() || s == b"." || s == b"?" {
                        b' '
                    } else {
                        s[0]
                    }
                })
                .unwrap_or(b' ');
            let chain = toks[c_chain].to_string();
            let mut rname = [b' '; 3];
            if let Some(cc) = col_comp {
                let b = toks[cc].as_bytes();
                for i in 0..b.len().min(3) {
                    rname[i] = b[i].to_ascii_uppercase();
                }
            }
            residues
                .entry((chain, res_id))
                .or_insert_with(|| ResidueSlots::new(rname))
                .insert_atom(slot, [x, y, z], alt, bfactor);
        }
        break;
    }

    finalize_residues(id, residues)
}

fn tokenize_cif_line<'a>(line: &'a str, out: &mut Vec<&'a str>) {
    let bytes = line.as_bytes();
    let mut i = 0;
    let n = bytes.len();
    while i < n {
        while i < n && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= n {
            break;
        }
        let b = bytes[i];
        if b == b'\'' || b == b'"' {
            let q = b;
            i += 1;
            let start = i;
            while i < n && bytes[i] != q {
                i += 1;
            }
            out.push(&line[start..i]);
            if i < n {
                i += 1;
            }
        } else {
            let start = i;
            while i < n && !bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            out.push(&line[start..i]);
        }
    }
}

pub fn parse_structure_file(path: &Path, custom_id: Option<String>) -> Result<ParsedStructure> {
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("unknown");
    let lower = name.to_ascii_lowercase();
    let is_gz = lower.ends_with(".gz");
    let stem_lower = if is_gz {
        &lower[..lower.len() - 3]
    } else {
        &lower[..]
    };
    let is_cif = stem_lower.ends_with(".cif") || stem_lower.ends_with(".mmcif");

    let id = custom_id.unwrap_or_else(|| {
        let mut s = name.to_string();
        for ext in [".pdb.gz", ".cif.gz", ".mmcif.gz", ".ent.gz", ".pdb", ".cif", ".mmcif", ".ent"] {
            if s.to_ascii_lowercase().ends_with(ext) {
                s.truncate(s.len() - ext.len());
                break;
            }
        }
        s
    });

    let file = File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
    let mut buf = Vec::new();
    if is_gz {
        let mut dec = GzDecoder::new(BufReader::new(file));
        dec.read_to_end(&mut buf)
            .with_context(|| format!("failed to gunzip {}", path.display()))?;
    } else {
        let mut reader = BufReader::new(file);
        reader
            .read_to_end(&mut buf)
            .with_context(|| format!("failed to read {}", path.display()))?;
    }

    if is_cif {
        parse_cif_bytes(&buf, id)
    } else {
        parse_pdb_bytes(&buf, id)
    }
}
