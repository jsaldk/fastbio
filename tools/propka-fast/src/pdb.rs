use std::collections::{HashMap, HashSet};

use crate::group::{Atom, AtomKey, Conformation, SmallBonds, TinyStr};
use crate::math::{decode_hybrid36, Vec3};
use crate::params::Parameters;

#[derive(Debug, Clone)]
pub struct ParsedMolecule {
    pub name: String,
    pub conformation_names: Vec<String>,
    pub conformations: Vec<Conformation>,
}

fn conformation_sort_key(conf: &str) -> i64 {
    let bytes = conf.as_bytes();
    if bytes.is_empty() {
        return 0;
    }
    let alt = bytes[bytes.len() - 1] as i64;
    let model: i64 = conf[..bytes.len() - 1].parse().unwrap_or(1);
    model * 100 + alt
}

#[inline]
fn slice_bytes(line: &[u8], start: usize, end: usize) -> &[u8] {
    let len = line.len();
    if start >= len {
        &[]
    } else {
        &line[start..end.min(len)]
    }
}

#[inline]
fn trim_ascii(mut b: &[u8]) -> &[u8] {
    while let Some(&first) = b.first() {
        if first.is_ascii_whitespace() {
            b = &b[1..];
        } else {
            break;
        }
    }
    while let Some(&last) = b.last() {
        if last.is_ascii_whitespace() {
            b = &b[..b.len() - 1];
        } else {
            break;
        }
    }
    b
}

#[inline]
fn parse_i32_fast(raw: &[u8]) -> Result<i32, String> {
    let b = trim_ascii(raw);
    if b.is_empty() {
        return Err("empty integer field".to_string());
    }
    let mut i = 0;
    let neg = if b[0] == b'-' {
        i = 1;
        true
    } else if b[0] == b'+' {
        i = 1;
        false
    } else {
        false
    };
    if i >= b.len() {
        return Err("invalid integer field".to_string());
    }
    let mut val: i32 = 0;
    while i < b.len() {
        let d = b[i].wrapping_sub(b'0');
        if d > 9 {
            return std::str::from_utf8(b)
                .unwrap_or("")
                .parse::<i32>()
                .map_err(|e| format!("bad int: {e}"));
        }
        val = val * 10 + (d as i32);
        i += 1;
    }
    Ok(if neg { -val } else { val })
}

const POW10_INV: [f64; 10] = [
    1.0, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9,
];

/// Fast ASCII fixed-point float parser for PDB coordinates (`-123.456`),
/// falling back to stdlib for exponents or long decimals.
#[inline]
fn parse_f64_fast(raw: &[u8]) -> Result<f64, String> {
    let b = trim_ascii(raw);
    if b.is_empty() {
        return Err("empty float field".to_string());
    }
    let mut i = 0;
    let neg = if b[0] == b'-' {
        i = 1;
        true
    } else if b[0] == b'+' {
        i = 1;
        false
    } else {
        false
    };
    let mut int_part: i64 = 0;
    let mut frac_part: i64 = 0;
    let mut frac_digits: usize = 0;
    let mut seen_dot = false;
    let mut any_digit = false;

    while i < b.len() {
        let c = b[i];
        if c.is_ascii_digit() {
            any_digit = true;
            let d = (c - b'0') as i64;
            if !seen_dot {
                int_part = int_part * 10 + d;
            } else {
                frac_part = frac_part * 10 + d;
                frac_digits += 1;
                if frac_digits >= POW10_INV.len() {
                    return std::str::from_utf8(b)
                        .unwrap_or("")
                        .parse::<f64>()
                        .map_err(|e| format!("bad float: {e}"));
                }
            }
        } else if c == b'.' && !seen_dot {
            seen_dot = true;
        } else {
            return std::str::from_utf8(b)
                .unwrap_or("")
                .parse::<f64>()
                .map_err(|e| format!("bad float: {e}"));
        }
        i += 1;
    }
    if !any_digit {
        return Err("invalid float field".to_string());
    }
    let v = (int_part as f64) + (frac_part as f64) * POW10_INV[frac_digits];
    Ok(if neg { -v } else { v })
}

#[inline]
fn parse_element_pdb(line: &[u8], atom_name: &TinyStr<8>) -> TinyStr<4> {
    let raw = trim_ascii(slice_bytes(line, 12, 14));
    let mut start = 0;
    let mut end = raw.len();
    while start < end && raw[start].is_ascii_digit() {
        start += 1;
    }
    while end > start && raw[end - 1].is_ascii_digit() {
        end -= 1;
    }
    let trimmed = &raw[start..end];
    if atom_name.len() == 4 {
        if let Some(&b0) = trimmed.first() {
            let s = [b0];
            return TinyStr::from_str_trunc(unsafe { std::str::from_utf8_unchecked(&s) });
        }
        return TinyStr::empty();
    }
    if trimmed.len() == 2 {
        let s = [trimmed[0], trimmed[1].to_ascii_lowercase()];
        return TinyStr::from_str_trunc(unsafe { std::str::from_utf8_unchecked(&s) });
    }
    TinyStr::from_str_trunc(std::str::from_utf8(trimmed).unwrap_or(""))
}

#[inline]
fn format_res3(raw: &[u8]) -> TinyStr<4> {
    let t = trim_ascii(raw);
    let mut buf = [b' '; 3];
    let copy_len = t.len().min(3);
    buf[..copy_len].copy_from_slice(&t[..copy_len]);
    TinyStr::from_str_trunc(std::str::from_utf8(&buf).unwrap_or("   "))
}

extern "C" {
    fn memchr(s: *const std::ffi::c_void, c: std::ffi::c_int, n: usize) -> *const std::ffi::c_void;
}

struct FastLines<'a> {
    d: &'a [u8],
    pos: usize,
    done: bool,
}

impl<'a> Iterator for FastLines<'a> {
    type Item = &'a [u8];
    #[inline]
    fn next(&mut self) -> Option<&'a [u8]> {
        if self.done {
            return None;
        }
        let s = self.pos;
        let rest = &self.d[s..];
        let p = unsafe { memchr(rest.as_ptr() as *const _, b'\n' as _, rest.len()) };
        if p.is_null() {
            self.done = true;
            return Some(rest);
        }
        let e = s + (p as usize - rest.as_ptr() as usize);
        self.pos = e + 1;
        Some(&self.d[s..e])
    }
}

fn parse_atom_line(line: &[u8], terminal: Option<&'static str>, is_hetatm_in: bool) -> Result<Atom, String> {
    let name_bytes = trim_ascii(&line[12..16]);
    let name = TinyStr::from_str_trunc(std::str::from_utf8(name_bytes).unwrap_or(""));
    let numb = match parse_i32_fast(&line[6..11]) {
        Ok(n) => n,
        Err(_) => decode_hybrid36(std::str::from_utf8(&line[6..11]).unwrap_or(""))?,
    };
    let x = parse_f64_fast(&line[30..38])?;
    let y = parse_f64_fast(&line[38..46])?;
    let z = parse_f64_fast(&line[46..54])?;
    let res_num = parse_i32_fast(&line[22..26])?;
    let res_name = format_res3(&line[17..20]);
    let ch_raw = line[21];
    let chain_id = if ch_raw == b' ' || ch_raw == b'\t' {
        b'_'
    } else {
        ch_raw
    };
    let mut is_hetatm = is_hetatm_in;
    if matches!(res_name.as_str(), "DA " | "DC " | "DG " | "DT ") {
        is_hetatm = true;
    }
    let icode = line[26] as char;
    let element = parse_element_pdb(line, &name);

    Ok(Atom {
        name,
        numb,
        pos: Vec3::new(x, y, z),
        res_num,
        res_name,
        chain_id,
        is_hetatm,
        element,
        icode,
        terminal,
        bonded: SmallBonds::new(),
        group_id: None,
        group_type_id: u16::MAX,
        cysteine_bridge: false,
        is_protonated: false,
        steric_num_lone_pairs_set: false,
        charge: 0.0,
        charge_set: false,
        steric_number: 0,
        number_of_lone_pairs: 0,
        number_of_protons_to_add: 0,
        num_pi_elec_2_3_bonds: 0,
        num_pi_elec_conj_2_3_bonds: 0,
        sybyl_type: TinyStr::empty(),
        sybyl_assigned: false,
    })
}

pub fn parse_structure(
    content: &str,
    name: &str,
    is_cif: bool,
    params: &Parameters,
    keep_protons: bool,
    chains_filter: Option<&[String]>,
) -> Result<ParsedMolecule, String> {
    if is_cif || content.trim_start().starts_with("data_") {
        parse_mmcif(content, name, params, keep_protons, chains_filter)
    } else {
        parse_pdb(content, name, params, keep_protons, chains_filter)
    }
}

pub fn parse_pdb(
    content: &str,
    name: &str,
    params: &Parameters,
    keep_protons: bool,
    chains_filter: Option<&[String]>,
) -> Result<ParsedMolecule, String> {
    let mut conf_indices: HashMap<(i32, u8), usize> = HashMap::new();
    let mut conformations: Vec<Conformation> = Vec::new();
    let est_atoms = (content.len() / 82).max(64);
    let mut last_ck: Option<(i32, u8)> = None;
    let mut last_ci: usize = 0;

    let mut nterm_residue: Option<[u8; 4]> = None;
    let mut old_residue: Option<[u8; 4]> = None;
    let mut model: i32 = 1;

    // Build a per-call snapshot from the live `params.ignore_residues` set so library
    // mutations after `Parameters::default_propka35()` are always honored without hashing per line.
    let mut ignore_res3: Vec<[u8; 3]> = Vec::with_capacity(params.ignore_residues.len());
    let mut ignore_has_non3 = false;
    for k in &params.ignore_residues {
        let b = k.as_bytes();
        if b.len() == 3 {
            ignore_res3.push([b[0], b[1], b[2]]);
        } else {
            ignore_has_non3 = true;
        }
    }

    for raw_line in (FastLines { d: content.as_bytes(), pos: 0, done: false }) {
        let line = match raw_line.last() {
            Some(&b'\r') => &raw_line[..raw_line.len() - 1],
            _ => raw_line,
        };
        if line.len() < 6 {
            continue;
        }
        let b0 = line[0];
        let is_atom_rec = if b0 == b'A' && &line[..6] == b"ATOM  " {
            true
        } else if b0 == b'H' && &line[..6] == b"HETATM" {
            false
        } else if b0 == b'M' && &line[..6] == b"MODEL " {
            if let Ok(m) = parse_i32_fast(&line[6..]) {
                model = m;
            }
            nterm_residue = None;
            continue;
        } else if b0 == b'T' && &line[..6] == b"TER   " {
            nterm_residue = None;
            continue;
        } else {
            continue;
        };
        if line.len() < 54 {
            continue;
        }

        let raw3 = &line[17..20];
        let key = [raw3[0], raw3[1], raw3[2]];
        if ignore_res3.contains(&key)
            || (ignore_has_non3 && params.ignore_residues.contains(std::str::from_utf8(raw3).unwrap_or("")))
        {
            continue;
        }
        if let Some(cf) = chains_filter {
            let ch = std::str::from_utf8(&line[21..22]).unwrap_or(" ");
            if !cf.iter().any(|c| c == ch) {
                continue;
            }
        }

        let mut alt_conf = line[16];
        let mut res_num_raw = [b' '; 4];
        res_num_raw.copy_from_slice(&line[22..26]);

        if nterm_residue.is_none() && is_atom_rec && old_residue != Some(res_num_raw) {
            nterm_residue = Some(res_num_raw);
            old_residue = None;
        }

        if matches!(alt_conf, b'1'..=b'9') {
            alt_conf += 16;
        }
        if alt_conf == b' ' {
            alt_conf = b'A';
        }

        let mut terminal: Option<&'static str> = None;
        if is_atom_rec {
            let trimmed_name = trim_ascii(&line[12..16]);
            if trimmed_name == b"N" && nterm_residue == Some(res_num_raw) {
                terminal = Some("N+");
            } else if trimmed_name == b"OXT" || trimmed_name == b"O''" {
                terminal = Some("C-");
                nterm_residue = None;
                old_residue = Some(res_num_raw);
            }
        }

        let atom = parse_atom_line(line, terminal, !is_atom_rec)?;
        if atom.element == "H" && !keep_protons {
            continue;
        }

        let ck = (model, alt_conf);
        let ci = if last_ck == Some(ck) {
            last_ci
        } else {
            let idx = match conf_indices.get(&ck) {
                Some(&i) => i,
                None => {
                    let i = conformations.len();
                    conf_indices.insert(ck, i);
                    let mut c = Conformation::new(format!("{model}{}", alt_conf as char));
                    if i == 0 {
                        c.atoms.reserve(est_atoms);
                    }
                    conformations.push(c);
                    i
                }
            };
            last_ck = Some(ck);
            last_ci = idx;
            idx
        };
        conformations[ci].add_atom(atom);
    }

    if conformations.is_empty() {
        return Err(
            "Error: The pdb file does not seem to contain any molecular conformations".to_string(),
        );
    }

    // Sort conformations by (model * 100 + altloc)
    let mut order: Vec<usize> = (0..conformations.len()).collect();
    order.sort_by_key(|&i| conformation_sort_key(&conformations[i].name));

    let mut slots: Vec<Option<Conformation>> = conformations.into_iter().map(Some).collect();
    let mut sorted_confs = Vec::with_capacity(order.len());
    let mut conformation_names = Vec::with_capacity(order.len());
    for i in order {
        let c = slots[i].take().unwrap();
        conformation_names.push(c.name.clone());
        sorted_confs.push(c);
    }

    top_up_conformations(&mut sorted_confs);

    Ok(ParsedMolecule {
        name: name.to_string(),
        conformation_names,
        conformations: sorted_confs,
    })
}

/// Native mmCIF `_atom_site.` parser supporting multi-model, altlocs, chains, and ligands.
pub fn parse_mmcif(
    content: &str,
    name: &str,
    params: &Parameters,
    keep_protons: bool,
    chains_filter: Option<&[String]>,
) -> Result<ParsedMolecule, String> {
    let mut cols: Vec<&str> = Vec::new();
    let mut in_atom_site = false;

    let mut idx_group = None;
    let mut idx_id = None;
    let mut idx_elem = None;
    let mut idx_atom = None;
    let mut idx_alt = None;
    let mut idx_comp = None;
    let mut idx_asym = None;
    let mut idx_seq = None;
    let mut idx_ins = None;
    let mut idx_x = None;
    let mut idx_y = None;
    let mut idx_z = None;
    let mut idx_model = None;

    let mut raw_rows: Vec<(i32, u8, bool, Atom)> = Vec::new();
    let mut lines_iter = content.lines().peekable();

    while let Some(raw_line) = lines_iter.next() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line == "loop_" {
            cols.clear();
            in_atom_site = false;
            while let Some(&next) = lines_iter.peek() {
                let nt = next.trim();
                if nt.starts_with("_atom_site.") {
                    in_atom_site = true;
                    cols.push(nt);
                    lines_iter.next();
                } else if nt.starts_with('_') {
                    in_atom_site = false;
                    break;
                } else {
                    break;
                }
            }
            if in_atom_site {
                for (i, &c) in cols.iter().enumerate() {
                    match c {
                        "_atom_site.group_PDB" => idx_group = Some(i),
                        "_atom_site.id" => idx_id = Some(i),
                        "_atom_site.type_symbol" => idx_elem = Some(i),
                        "_atom_site.auth_atom_id" => idx_atom = Some(i),
                        "_atom_site.label_atom_id" if idx_atom.is_none() => idx_atom = Some(i),
                        "_atom_site.label_alt_id" => idx_alt = Some(i),
                        "_atom_site.auth_comp_id" => idx_comp = Some(i),
                        "_atom_site.label_comp_id" if idx_comp.is_none() => idx_comp = Some(i),
                        "_atom_site.auth_asym_id" => idx_asym = Some(i),
                        "_atom_site.label_asym_id" if idx_asym.is_none() => idx_asym = Some(i),
                        "_atom_site.auth_seq_id" => idx_seq = Some(i),
                        "_atom_site.label_seq_id" if idx_seq.is_none() => idx_seq = Some(i),
                        "_atom_site.pdbx_PDB_ins_code" => idx_ins = Some(i),
                        "_atom_site.Cartn_x" => idx_x = Some(i),
                        "_atom_site.Cartn_y" => idx_y = Some(i),
                        "_atom_site.Cartn_z" => idx_z = Some(i),
                        "_atom_site.pdbx_PDB_model_num" => idx_model = Some(i),
                        _ => {}
                    }
                }
            }
            continue;
        }
        if in_atom_site {
            if line.starts_with('_') || line.starts_with("data_") || line == "#" {
                in_atom_site = false;
                continue;
            }
            let toks = split_cif_tokens(line);
            if toks.len() < cols.len() {
                continue;
            }
            let grp = idx_group.map(|i| toks[i]).unwrap_or("ATOM");
            let is_atom_rec = grp == "ATOM";
            if !is_atom_rec && grp != "HETATM" {
                continue;
            }
            let comp = idx_comp.map(|i| toks[i]).unwrap_or("UNK");
            if params.ignore_residues.contains(comp) {
                continue;
            }
            let chain_s = idx_asym.map(|i| toks[i]).unwrap_or("_");
            let chain_id = if chain_s == "." || chain_s == "?" || chain_s.is_empty() {
                b'_'
            } else {
                chain_s.as_bytes()[0]
            };
            if let Some(cf) = chains_filter {
                let ch_str = if chain_id == b'_' { " " } else { &chain_s[..1] };
                if !cf.iter().any(|c| c == ch_str) {
                    continue;
                }
            }
            let alt_s = idx_alt.map(|i| toks[i]).unwrap_or(".");
            let mut alt_conf = if alt_s == "." || alt_s == "?" || alt_s.is_empty() {
                b'A'
            } else {
                alt_s.as_bytes()[0]
            };
            if matches!(alt_conf, b'1'..=b'9') {
                alt_conf += 16;
            }
            let model: i32 = idx_model
                .and_then(|i| toks[i].parse().ok())
                .unwrap_or(1);
            let numb: i32 = idx_id.and_then(|i| toks[i].parse().ok()).unwrap_or(0);
            let atom_name_s = idx_atom.map(|i| toks[i]).unwrap_or("");
            let res_num: i32 = idx_seq.and_then(|i| toks[i].parse().ok()).unwrap_or(0);
            let ins_s = idx_ins.map(|i| toks[i]).unwrap_or(" ");
            let icode = if ins_s == "." || ins_s == "?" || ins_s.is_empty() {
                ' '
            } else {
                ins_s.chars().next().unwrap_or(' ')
            };
            let x: f64 = idx_x
                .and_then(|i| toks[i].parse().ok())
                .ok_or_else(|| "missing Cartn_x in mmCIF".to_string())?;
            let y: f64 = idx_y
                .and_then(|i| toks[i].parse().ok())
                .ok_or_else(|| "missing Cartn_y in mmCIF".to_string())?;
            let z: f64 = idx_z
                .and_then(|i| toks[i].parse().ok())
                .ok_or_else(|| "missing Cartn_z in mmCIF".to_string())?;
            let elem_raw = idx_elem.map(|i| toks[i]).unwrap_or("");
            let element = if elem_raw.len() == 2 {
                let b = elem_raw.as_bytes();
                let s = [b[0].to_ascii_uppercase(), b[1].to_ascii_lowercase()];
                TinyStr::from_str_trunc(unsafe { std::str::from_utf8_unchecked(&s) })
            } else {
                TinyStr::from_str_trunc(elem_raw)
            };
            if element == "H" && !keep_protons {
                continue;
            }
            let res_name = format_res3(comp.as_bytes());
            let mut is_hetatm = !is_atom_rec;
            if matches!(res_name.as_str(), "DA " | "DC " | "DG " | "DT ") {
                is_hetatm = true;
            }
            let atom = Atom {
                name: TinyStr::from_str_trunc(atom_name_s),
                numb,
                pos: Vec3::new(x, y, z),
                res_num,
                res_name,
                chain_id,
                is_hetatm,
                element,
                icode,
                terminal: None,
                bonded: SmallBonds::new(),
                group_id: None,
                group_type_id: u16::MAX,
                cysteine_bridge: false,
                is_protonated: false,
                steric_num_lone_pairs_set: false,
                charge: 0.0,
                charge_set: false,
                steric_number: 0,
                number_of_lone_pairs: 0,
                number_of_protons_to_add: 0,
                num_pi_elec_2_3_bonds: 0,
                num_pi_elec_conj_2_3_bonds: 0,
                sybyl_type: TinyStr::empty(),
                sybyl_assigned: false,
            };
            raw_rows.push((model, alt_conf, is_atom_rec, atom));
        }
    }

    if raw_rows.is_empty() {
        return Err("Error: The mmCIF file does not contain any _atom_site records".to_string());
    }

    // Assign N+ / C- termini per (model, chain)
    let mut first_res: HashMap<(i32, u8), i32> = HashMap::new();
    for &(model, _, is_atom_rec, ref atom) in &raw_rows {
        if is_atom_rec {
            first_res.entry((model, atom.chain_id)).or_insert(atom.res_num);
        }
    }

    let mut conf_indices: HashMap<(i32, u8), usize> = HashMap::new();
    let mut conformations: Vec<Conformation> = Vec::new();
    for (model, alt_conf, is_atom_rec, mut atom) in raw_rows {
        if is_atom_rec {
            if atom.name == "N" && first_res.get(&(model, atom.chain_id)) == Some(&atom.res_num) {
                atom.terminal = Some("N+");
            } else if atom.name == "OXT" || atom.name == "O''" {
                atom.terminal = Some("C-");
            }
        }
        let ck = (model, alt_conf);
        let ci = match conf_indices.get(&ck) {
            Some(&i) => i,
            None => {
                let i = conformations.len();
                conf_indices.insert(ck, i);
                conformations.push(Conformation::new(format!("{model}{}", alt_conf as char)));
                i
            }
        };
        conformations[ci].add_atom(atom);
    }

    let mut order: Vec<usize> = (0..conformations.len()).collect();
    order.sort_by_key(|&i| conformation_sort_key(&conformations[i].name));
    let mut slots: Vec<Option<Conformation>> = conformations.into_iter().map(Some).collect();
    let mut sorted_confs = Vec::with_capacity(order.len());
    let mut conformation_names = Vec::with_capacity(order.len());
    for i in order {
        let c = slots[i].take().unwrap();
        conformation_names.push(c.name.clone());
        sorted_confs.push(c);
    }
    top_up_conformations(&mut sorted_confs);

    Ok(ParsedMolecule {
        name: name.to_string(),
        conformation_names,
        conformations: sorted_confs,
    })
}

fn split_cif_tokens(line: &str) -> Vec<&str> {
    let mut out = Vec::with_capacity(24);
    let bytes = line.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let q = bytes[i];
        if q == b'\'' || q == b'"' {
            i += 1;
            let start = i;
            while i < bytes.len() {
                if bytes[i] == q && (i + 1 == bytes.len() || bytes[i + 1].is_ascii_whitespace()) {
                    break;
                }
                i += 1;
            }
            out.push(&line[start..i]);
            if i < bytes.len() {
                i += 1;
            }
        } else {
            let start = i;
            while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            out.push(&line[start..i]);
        }
    }
    out
}

#[derive(Default)]
struct FastHasher(u64);

impl std::hash::Hasher for FastHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        const K: u64 = 0x517c_c1b7_2722_0a95;
        let mut h = self.0;
        let mut i = 0;
        while i + 8 <= bytes.len() {
            let v = u64::from_ne_bytes(bytes[i..i + 8].try_into().unwrap());
            h = (h.rotate_left(5) ^ v).wrapping_mul(K);
            i += 8;
        }
        if i + 4 <= bytes.len() {
            let v = u32::from_ne_bytes(bytes[i..i + 4].try_into().unwrap()) as u64;
            h = (h.rotate_left(5) ^ v).wrapping_mul(K);
            i += 4;
        }
        while i < bytes.len() {
            h = (h.rotate_left(5) ^ bytes[i] as u64).wrapping_mul(K);
            i += 1;
        }
        self.0 = h;
    }
    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.0 = (self.0.rotate_left(5) ^ i as u64).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    #[inline]
    fn write_i32(&mut self, i: i32) {
        self.0 = (self.0.rotate_left(5) ^ i as u64).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

type FastMap<K, V> = HashMap<K, V, std::hash::BuildHasherDefault<FastHasher>>;
type FastSet<K> = HashSet<K, std::hash::BuildHasherDefault<FastHasher>>;

fn top_up_conformations(conformations: &mut [Conformation]) {
    if conformations.len() <= 1 {
        return;
    }
    let est = conformations[0].atoms.len();
    let mut ref_atoms: Vec<Atom> = Vec::with_capacity(est);
    let mut ref_idx: FastMap<AtomKey, usize> =
        FastMap::with_capacity_and_hasher(est * 2, Default::default());
    for conf in conformations.iter().rev() {
        for atom in &conf.atoms {
            let k = atom.key();
            if let Some(&pos) = ref_idx.get(&k) {
                ref_atoms[pos] = atom.clone_bare();
            } else {
                let pos = ref_atoms.len();
                ref_idx.insert(k, pos);
                ref_atoms.push(atom.clone_bare());
            }
        }
    }

    for conf in conformations.iter_mut() {
        let mut my_keys: FastSet<AtomKey> =
            FastSet::with_capacity_and_hasher(conf.atoms.len() * 2, Default::default());
        let mut res_names: FastMap<(u8, i32), TinyStr<4>> =
            FastMap::with_capacity_and_hasher(conf.atoms.len() / 4 + 16, Default::default());
        for a in &conf.atoms {
            my_keys.insert(a.key());
            res_names.insert((a.chain_id, a.res_num), a.res_name);
        }
        for atom in &ref_atoms {
            if !my_keys.contains(&atom.key()) {
                let key = (atom.chain_id, atom.res_num);
                let existing = res_names.entry(key).or_insert(atom.res_name);
                if *existing != atom.res_name {
                    continue;
                }
                conf.atoms.push(atom.clone_bare());
            }
        }
    }
}
