use crate::chem_tables::aa_index;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

#[derive(Clone, Debug)]
pub struct PdbAtom {
    pub chain: char,
    pub resseq: i32,
    pub icode: char,
    pub resname: [u8; 3],
    pub aa_idx: u8,
    pub atom_name: String,
    pub element: u8, // b'C', b'N', b'O', b'S'
    pub coord: [f32; 3],
    pub residue_uid: u32,
}

fn infer_element(elem_str: &str, atom_name: &str) -> Option<u8> {
    let e = elem_str.trim();
    if !e.is_empty() {
        let up = e.to_ascii_uppercase();
        return match up.as_str() {
            "C" => Some(b'C'),
            "N" => Some(b'N'),
            "O" => Some(b'O'),
            "S" => Some(b'S'),
            _ => None,
        };
    }
    // Fallback from atom name first alpha char
    for b in atom_name.bytes() {
        if b.is_ascii_alphabetic() {
            return match b.to_ascii_uppercase() {
                b'C' => Some(b'C'),
                b'N' => Some(b'N'),
                b'O' => Some(b'O'),
                b'S' => Some(b'S'),
                _ => None,
            };
        }
    }
    None
}

fn clean_resname(raw: &str) -> String {
    raw.chars()
        .filter(|c| c.is_ascii_alphabetic())
        .map(|c| c.to_ascii_uppercase())
        .collect()
}

pub fn parse_structure_file<P: AsRef<Path>>(path: P) -> Result<Vec<PdbAtom>, String> {
    let p = path.as_ref();
    let ext = p
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if ext == "cif" || ext == "mmcif" {
        parse_mmcif(p)
    } else {
        parse_pdb(p)
    }
}

pub fn parse_pdb<P: AsRef<Path>>(path: P) -> Result<Vec<PdbAtom>, String> {
    let file = File::open(path.as_ref())
        .map_err(|e| format!("Failed to open PDB {}: {e}", path.as_ref().display()))?;
    let mut reader = BufReader::new(file);
    let mut line = String::with_capacity(128);

    let mut atoms = Vec::with_capacity(2048);
    let mut in_model = false;
    let mut model_count = 0usize;
    let mut cur_res_key: Option<(char, i32, char)> = None;
    let mut res_uid = 0u32;

    loop {
        line.clear();
        let n = reader.read_line(&mut line).map_err(|e| format!("Read error: {e}"))?;
        if n == 0 {
            break;
        }
        let line = line.trim_end_matches(&['\n', '\r'][..]);
        if line.starts_with("MODEL ") || line == "MODEL" {
            model_count += 1;
            if model_count > 1 {
                break;
            }
            in_model = true;
            continue;
        }
        if line.starts_with("ENDMDL") && in_model {
            break;
        }
        if !line.starts_with("ATOM  ") {
            continue;
        }
        let b = line.as_bytes();
        if b.len() < 54 {
            continue;
        }
        let altloc = b[16] as char;
        if altloc != ' ' && altloc != 'A' && altloc != '1' {
            continue;
        }
        let atom_name = line[12..16].trim();
        let res_raw = line[17..20].trim();
        let res_clean = clean_resname(res_raw);
        let aa_idx = match aa_index(&res_clean) {
            Some(i) => i,
            None => continue,
        };
        let elem_field = if b.len() >= 78 {
            line[76..78].trim()
        } else {
            ""
        };
        let element = match infer_element(elem_field, atom_name) {
            Some(e) => e,
            None => continue,
        };

        let x: f32 = line[30..38]
            .trim()
            .parse()
            .map_err(|_| format!("Bad X coord: {}", &line[30..38]))?;
        let y: f32 = line[38..46]
            .trim()
            .parse()
            .map_err(|_| format!("Bad Y coord: {}", &line[38..46]))?;
        let z: f32 = line[46..54]
            .trim()
            .parse()
            .map_err(|_| format!("Bad Z coord: {}", &line[46..54]))?;

        let chain = b[21] as char;
        let resseq: i32 = line[22..26].trim().parse().unwrap_or(0);
        let icode = b[26] as char;

        let rkey = (chain, resseq, icode);
        if cur_res_key != Some(rkey) {
            if cur_res_key.is_some() {
                res_uid += 1;
            }
            cur_res_key = Some(rkey);
        }

        let mut resname = [b' '; 3];
        for (i, ch) in res_clean.bytes().take(3).enumerate() {
            resname[i] = ch;
        }

        atoms.push(PdbAtom {
            chain,
            resseq,
            icode,
            resname,
            aa_idx,
            atom_name: atom_name.to_string(),
            element,
            coord: [x, y, z],
            residue_uid: res_uid,
        });
    }

    if atoms.is_empty() {
        return Err(format!("No standard protein heavy atoms found in {}", path.as_ref().display()));
    }
    Ok(atoms)
}

fn split_cif_tokens(line: &str) -> Vec<&str> {
    let mut out = Vec::new();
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
        if bytes[i] == b'\'' || bytes[i] == b'"' {
            let q = bytes[i];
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
    out
}

pub fn parse_mmcif<P: AsRef<Path>>(path: P) -> Result<Vec<PdbAtom>, String> {
    let file = File::open(path.as_ref())
        .map_err(|e| format!("Failed to open mmCIF {}: {e}", path.as_ref().display()))?;
    let mut reader = BufReader::new(file);
    let mut line = String::with_capacity(160);

    let mut in_atom_site = false;
    let mut cols: Vec<String> = Vec::new();
    let mut atoms = Vec::with_capacity(2048);
    let mut cur_res_key: Option<(char, i32, char)> = None;
    let mut res_uid = 0u32;
    let mut first_model: Option<String> = None;

    let mut idx_group = None;
    let mut idx_atom = None;
    let mut idx_alt = None;
    let mut idx_comp = None;
    let mut idx_chain = None;
    let mut idx_seq = None;
    let mut idx_ins = None;
    let mut idx_x = None;
    let mut idx_y = None;
    let mut idx_z = None;
    let mut idx_elem = None;
    let mut idx_model = None;

    loop {
        line.clear();
        let n = reader.read_line(&mut line).map_err(|e| format!("Read error: {e}"))?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if trimmed == "loop_" {
            if in_atom_site && !atoms.is_empty() {
                break;
            }
            in_atom_site = false;
            cols.clear();
            continue;
        }
        if trimmed.starts_with("_atom_site.") {
            in_atom_site = true;
            let col = trimmed.split_whitespace().next().unwrap().to_string();
            let ci = cols.len();
            match col.as_str() {
                "_atom_site.group_PDB" => idx_group = Some(ci),
                "_atom_site.label_atom_id" => idx_atom = Some(ci),
                "_atom_site.label_alt_id" => idx_alt = Some(ci),
                "_atom_site.label_comp_id" => idx_comp = Some(ci),
                "_atom_site.auth_asym_id" => idx_chain = Some(ci),
                "_atom_site.label_asym_id" if idx_chain.is_none() => idx_chain = Some(ci),
                "_atom_site.auth_seq_id" => idx_seq = Some(ci),
                "_atom_site.label_seq_id" if idx_seq.is_none() => idx_seq = Some(ci),
                "_atom_site.pdbx_PDB_ins_code" => idx_ins = Some(ci),
                "_atom_site.Cartn_x" => idx_x = Some(ci),
                "_atom_site.Cartn_y" => idx_y = Some(ci),
                "_atom_site.Cartn_z" => idx_z = Some(ci),
                "_atom_site.type_symbol" => idx_elem = Some(ci),
                "_atom_site.pdbx_PDB_model_num" => idx_model = Some(ci),
                _ => {}
            }
            cols.push(col);
            continue;
        }
        if !in_atom_site {
            continue;
        }
        if trimmed.starts_with('_') {
            if !atoms.is_empty() {
                break;
            }
            in_atom_site = false;
            continue;
        }
        let toks = split_cif_tokens(trimmed);
        if toks.len() < cols.len() {
            continue;
        }
        if let Some(ig) = idx_group {
            if toks[ig] != "ATOM" {
                continue;
            }
        }
        if let Some(im) = idx_model {
            match &first_model {
                None => first_model = Some(toks[im].to_string()),
                Some(m0) if m0 != toks[im] => break,
                _ => {}
            }
        }
        if let Some(ia) = idx_alt {
            let a = toks[ia];
            if a != "." && a != "?" && a != "A" && a != "1" {
                continue;
            }
        }
        let res_clean = clean_resname(toks[idx_comp.ok_or("Missing label_comp_id")?]);
        let aa_idx = match aa_index(&res_clean) {
            Some(i) => i,
            None => continue,
        };
        let atom_name = toks[idx_atom.ok_or("Missing label_atom_id")?];
        let elem_s = idx_elem.map_or("", |i| toks[i]);
        let element = match infer_element(elem_s, atom_name) {
            Some(e) => e,
            None => continue,
        };
        let x: f32 = toks[idx_x.ok_or("Missing Cartn_x")?].parse().unwrap_or(0.0);
        let y: f32 = toks[idx_y.ok_or("Missing Cartn_y")?].parse().unwrap_or(0.0);
        let z: f32 = toks[idx_z.ok_or("Missing Cartn_z")?].parse().unwrap_or(0.0);
        let chain = idx_chain
            .and_then(|i| toks[i].chars().next())
            .unwrap_or('A');
        let resseq: i32 = idx_seq.and_then(|i| toks[i].parse().ok()).unwrap_or(0);
        let icode = idx_ins
            .and_then(|i| {
                let s = toks[i];
                if s == "?" || s == "." {
                    None
                } else {
                    s.chars().next()
                }
            })
            .unwrap_or(' ');

        let rkey = (chain, resseq, icode);
        if cur_res_key != Some(rkey) {
            if cur_res_key.is_some() {
                res_uid += 1;
            }
            cur_res_key = Some(rkey);
        }
        let mut resname = [b' '; 3];
        for (i, ch) in res_clean.bytes().take(3).enumerate() {
            resname[i] = ch;
        }
        atoms.push(PdbAtom {
            chain,
            resseq,
            icode,
            resname,
            aa_idx,
            atom_name: atom_name.to_string(),
            element,
            coord: [x, y, z],
            residue_uid: res_uid,
        });
    }

    if atoms.is_empty() {
        return Err(format!("No standard protein heavy atoms found in {}", path.as_ref().display()));
    }
    Ok(atoms)
}
