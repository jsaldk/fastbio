//! Parallel PDB / mmCIF / .gz / .tar[.gz] structure parser and 3Di encoder FFI.

use crate::inflate::{gunzip, read_tar_entries};
use crate::matrix::NUM2AA;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

extern "C" {
    fn fs_threedi_fma(len: i32, ca: *const f64, n: *const f64, c: *const f64, cb: *mut f64, states: *mut u8) -> i32;
    fn fs_threedi_nofma(len: i32, ca: *const f64, n: *const f64, c: *const f64, cb: *mut f64, states: *mut u8) -> i32;
    #[cfg(test)]
    fn fs_threedi_with_alloc_fma(
        len: i32,
        ca: *const f64,
        n: *const f64,
        c: *const f64,
        cb: *mut f64,
        states: *mut u8,
        alloc_fn: extern "C" fn(usize) -> *mut std::ffi::c_void,
    ) -> i32;
    #[cfg(test)]
    fn fs_threedi_with_alloc_nofma(
        len: i32,
        ca: *const f64,
        n: *const f64,
        c: *const f64,
        cb: *mut f64,
        states: *mut u8,
        alloc_fn: extern "C" fn(usize) -> *mut std::ffi::c_void,
    ) -> i32;
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Entity {
    Unknown,
    Polymer,
    NonPolymer,
    Water,
}

const NAN3: [f64; 3] = [f64::NAN, f64::NAN, f64::NAN];

#[derive(Clone)]
struct Residue {
    num: i32,
    icode: u8,
    name: String,
    segment: String,
    het: u8,
    entity: Entity,
    subchain: String,
    entity_id: String,
    ca: [f64; 3],
    cb: [f64; 3],
    n: [f64; 3],
    c: [f64; 3],
    bfactor: f32,
    has_ca: bool,
}

impl Residue {
    fn new(num: i32, icode: u8, name: &str, segment: &str) -> Residue {
        Residue {
            num,
            icode,
            name: name.to_string(),
            segment: segment.to_string(),
            het: 0,
            entity: Entity::Unknown,
            subchain: String::new(),
            entity_id: String::new(),
            ca: NAN3,
            cb: NAN3,
            n: NAN3,
            c: NAN3,
            bfactor: 100.0,
            has_ca: false,
        }
    }
    #[inline]
    fn add_atom(&mut self, name: &str, p: [f64; 3], bfactor: f32) {
        match name {
            "CA" => {
                self.ca = p;
                self.bfactor = bfactor;
                self.has_ca = true;
            }
            "CB" => self.cb = p,
            "N" => self.n = p,
            "C" => self.c = p,
            _ => {}
        }
    }
    fn is_water(&self) -> bool {
        self.name.len() == 3 && matches!(self.name.to_ascii_uppercase().as_str(), "HOH" | "DOD" | "WAT" | "H2O")
    }
}

struct Chain {
    name: String,
    residues: Vec<Residue>,
    resmap: HashMap<(i32, u8, String, String), usize>,
}

struct Model {
    name: String,
    chains: Vec<Chain>,
}

/// Parsed and 3Di-encoded protein chain.
pub struct EncodedChain {
    pub name: String,
    pub header: String,
    pub aa: Vec<u8>,
    pub ss: Vec<u8>,
    pub ca: Vec<[f32; 3]>,
}

#[derive(Clone, Copy, Debug)]
pub struct ParseOpts {
    pub chain_name_mode: u8,
    pub model_name_mode: u8,
    pub mask_bfactor_thr: f32,
}

impl Default for ParseOpts {
    fn default() -> Self {
        ParseOpts {
            chain_name_mode: 0,
            model_name_mode: 0,
            mask_bfactor_thr: 0.0,
        }
    }
}

pub fn three_to_one(three: &str) -> u8 {
    if three.len() != 3 {
        return b'X';
    }
    match three {
        "ALA" => b'A', "ARG" => b'R', "ASN" => b'N', "ABA" => b'A', "ASP" => b'D', "ASX" => b'B',
        "CYS" => b'C', "CSH" => b'S', "GLN" => b'Q', "GLU" => b'E', "GLX" => b'Z', "GLY" => b'G',
        "HIS" => b'H', "ILE" => b'I', "LEU" => b'L', "LYS" => b'K', "MET" => b'M', "MSE" => b'M',
        "ORN" => b'A', "PHE" => b'F', "PRO" => b'P', "SER" => b'S', "THR" => b'T', "TRY" => b'W',
        "TRP" => b'W', "TYR" => b'Y', "UNK" => b'X', "VAL" => b'V', "SEC" => b'C', "PYL" => b'O',
        "SEP" => b'S', "TPO" => b'T', "PCA" => b'E', "CSO" => b'C', "PTR" => b'Y', "KCX" => b'K',
        "CSD" => b'C', "LLP" => b'K', "CME" => b'C', "MLY" => b'K', "DAL" => b'A', "TYS" => b'Y',
        "OCS" => b'C', "M3L" => b'K', "FME" => b'M', "ALY" => b'K', "HYP" => b'P', "CAS" => b'C',
        "CRO" => b'T', "CSX" => b'C', "DPR" => b'P', "DGL" => b'E', "DVA" => b'V', "CSS" => b'C',
        "DPN" => b'F', "DSN" => b'S', "DLE" => b'L', "HIC" => b'H', "NLE" => b'L', "MVA" => b'V',
        "MLZ" => b'K', "CR2" => b'G', "SAR" => b'G', "DAR" => b'R', "DLY" => b'K', "YCM" => b'C',
        "NRQ" => b'M', "CGU" => b'E', "0TD" => b'D', "MLE" => b'L', "DAS" => b'D', "DTR" => b'W',
        "CXM" => b'M', "TPQ" => b'Y', "DCY" => b'C', "DSG" => b'N', "DTY" => b'Y', "DHI" => b'H',
        "MEN" => b'N', "DTH" => b'T', "SAC" => b'S', "DGN" => b'Q', "AIB" => b'A', "SMC" => b'C',
        "IAS" => b'D', "CIR" => b'R', "BMT" => b'T', "DIL" => b'I', "FGA" => b'E', "PHI" => b'F',
        "CRQ" => b'Q', "SME" => b'M', "GHP" => b'G', "MHO" => b'M', "NEP" => b'H', "TRQ" => b'W',
        "TOX" => b'W', "ALC" => b'A', "SCH" => b'C', "MDO" => b'A', "MAA" => b'A', "GYS" => b'S',
        "MK8" => b'L', "CR8" => b'H', "KPI" => b'K', "SCY" => b'C', "DHA" => b'S', "OMY" => b'Y',
        "CAF" => b'C', "0AF" => b'W', "SNN" => b'N', "MHS" => b'H', "MLU" => b'L', "SNC" => b'C',
        "PHD" => b'D', "B3E" => b'E', "MEA" => b'F', "MED" => b'M', "OAS" => b'S', "GL3" => b'G',
        "FVA" => b'V', "PHL" => b'F', "CRF" => b'T', "BFD" => b'D', "MEQ" => b'Q', "DAB" => b'A',
        "AGM" => b'R',
        _ => b'X',
    }
}

#[inline]
fn field(line: &[u8], a: usize, b: usize) -> &str {
    let e = b.min(line.len());
    if a >= e {
        return "";
    }
    std::str::from_utf8(&line[a..e]).unwrap_or("").trim()
}

#[inline]
fn parse_f64(s: &str) -> f64 {
    s.trim().parse::<f64>().unwrap_or(f64::NAN)
}

fn find_or_add_model(models: &mut Vec<Model>, name: &str) -> usize {
    if let Some(i) = models.iter().position(|m| m.name == name) {
        return i;
    }
    models.push(Model { name: name.to_string(), chains: Vec::new() });
    models.len() - 1
}

fn read_pdb(text: &[u8]) -> Result<(Vec<Model>, String), String> {
    let mut models: Vec<Model> = Vec::new();
    let mut title = String::new();
    let mut model: Option<usize> = None;
    let mut chain: Option<usize> = None;
    let mut resi: Option<usize> = None;
    let mut after_ter = false;
    for raw in text.split(|&c| c == b'\n') {
        let line = &raw[..raw.len().min(120)];
        let mut h = [0u8; 4];
        for (i, &c) in line.iter().take(4).enumerate() {
            h[i] = if c == b'\r' { 0 } else { c & !0x20 };
        }
        let id4 = |r: &[u8; 4]| h == r.map(|c| c & !0x20);
        let id3 = |r: &[u8; 3]| h[..3] == r.map(|c| c & !0x20) && (h[3] & !0x0f) == 0;
        if id4(b"ATOM") || id4(b"HETA") {
            if line.len() < 54 {
                return Err("short ATOM line in PDB".into());
            }
            let altloc = if line.len() > 16 { line[16] } else { b' ' };
            if altloc != b' ' && altloc != b'A' && altloc != b'1' {
                // Keep first conformer via add_atom check if no blank/A exists, still allow fallback
            }
            let chain_name = field(line, 20, 22).to_string();
            let num: i32 = field(line, 22, 26).parse().unwrap_or(0);
            let icode = if line.len() > 26 && line[26] != b' ' { line[26] } else { 0 };
            let resname = field(line, 17, 20).to_string();
            let segment = if line.len() > 72 { field(line, 72, 76).to_string() } else { String::new() };
            let new_chain = match (model, chain) {
                (Some(m), Some(c)) => models[m].chains[c].name != chain_name,
                _ => true,
            };
            if new_chain {
                if model.is_none() {
                    let name = (models.len() + 1).to_string();
                    models.push(Model { name, chains: Vec::new() });
                    model = Some(models.len() - 1);
                }
                let m = model.unwrap();
                let prev = models[m].chains.iter().find(|c| c.name == chain_name);
                after_ter = match prev {
                    Some(p) => !p.residues.is_empty() && p.residues[0].entity == Entity::Polymer,
                    None => false,
                };
                models[m].chains.push(Chain { name: chain_name.clone(), residues: Vec::new(), resmap: HashMap::new() });
                chain = Some(models[m].chains.len() - 1);
                resi = None;
            }
            let m = model.unwrap();
            let c = chain.unwrap();
            let ch = &mut models[m].chains[c];
            let matches = match resi {
                Some(r) => {
                    let rr = &ch.residues[r];
                    rr.num == num && rr.icode == icode && rr.name == resname && rr.segment == segment
                }
                None => false,
            };
            if !matches {
                let key = (num, icode, resname.clone(), segment.clone());
                if let Some(&idx) = ch.resmap.get(&key) {
                    resi = Some(idx);
                } else {
                    let mut r = Residue::new(num, icode, &resname, &segment);
                    r.het = line[0] & !0x20;
                    if after_ter {
                        r.entity = if r.is_water() { Entity::Water } else { Entity::NonPolymer };
                    }
                    ch.resmap.insert(key, ch.residues.len());
                    ch.residues.push(r);
                    resi = Some(ch.residues.len() - 1);
                }
            }
            let aname = field(line, 12, 16);
            let p = [parse_f64(field(line, 30, 38)), parse_f64(field(line, 38, 46)), parse_f64(field(line, 46, 54))];
            let bf = if line.len() >= 66 {
                field(line, 60, 66).parse::<f32>().unwrap_or(100.0)
            } else {
                100.0
            };
            ch.residues[resi.unwrap()].add_atom(aname, p, bf);
        } else if id4(b"TITL") && line.len() > 10 {
            let t = field(line, 10, 80);
            if !t.is_empty() {
                if !title.is_empty() {
                    title.push(' ');
                }
                title.push_str(t);
            }
        } else if id4(b"MODE") {
            let name = field(line, 10, 14).parse::<i64>().unwrap_or(0).to_string();
            model = Some(find_or_add_model(&mut models, &name));
            chain = None;
            resi = None;
        } else if id4(b"ENDM") {
            model = None;
            chain = None;
            resi = None;
        } else if id3(b"TER") {
            if chain.is_none() || after_ter {
                continue;
            }
            let (m, c) = (model.unwrap(), chain.unwrap());
            for r in models[m].chains[c].residues.iter_mut() {
                r.entity = Entity::Polymer;
            }
            after_ter = true;
        } else if id3(b"END") {
            break;
        }
    }
    Ok((models, title))
}

fn cif_tokens(text: &str) -> Vec<&str> {
    let b = text.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;
    let n = b.len();
    let mut line_start = true;
    while i < n {
        let c = b[i];
        if c == b'\n' {
            line_start = true;
            i += 1;
            continue;
        }
        if c == b' ' || c == b'\t' || c == b'\r' {
            line_start = false;
            i += 1;
            continue;
        }
        if c == b'#' {
            while i < n && b[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if c == b';' && line_start {
            let s = i + 1;
            let mut j = s;
            loop {
                while j < n && b[j] != b'\n' {
                    j += 1;
                }
                if j >= n || (j + 1 < n && b[j + 1] == b';') {
                    break;
                }
                j += 1;
            }
            out.push(text[s..j.min(n)].trim());
            i = (j + 2).min(n);
            line_start = false;
            continue;
        }
        line_start = false;
        if c == b'\'' || c == b'"' {
            let s = i + 1;
            let mut j = s;
            while j < n {
                if b[j] == c && (j + 1 >= n || matches!(b[j + 1], b' ' | b'\t' | b'\n' | b'\r')) {
                    break;
                }
                j += 1;
            }
            out.push(&text[s..j.min(n)]);
            i = j + 1;
            continue;
        }
        let s = i;
        while i < n && !matches!(b[i], b' ' | b'\t' | b'\n' | b'\r') {
            i += 1;
        }
        out.push(&text[s..i]);
    }
    out
}

struct CifTable<'a> {
    cols: Vec<String>,
    rows: Vec<Vec<&'a str>>,
}

fn cif_tables<'a>(toks: &[&'a str]) -> HashMap<String, CifTable<'a>> {
    let mut map: HashMap<String, CifTable<'a>> = HashMap::new();
    let mut i = 0;
    while i < toks.len() {
        let t = toks[i];
        if t.eq_ignore_ascii_case("loop_") {
            i += 1;
            let mut cols = Vec::new();
            let mut cat = String::new();
            while i < toks.len() && toks[i].starts_with('_') {
                let full = toks[i].to_ascii_lowercase();
                let (c, f) = match full.find('.') {
                    Some(p) => (full[..p].to_string(), full[p + 1..].to_string()),
                    None => (full.clone(), String::new()),
                };
                cat = c;
                cols.push(f);
                i += 1;
            }
            let mut vals = Vec::new();
            while i < toks.len() {
                let v = toks[i];
                if v.starts_with('_') || v.eq_ignore_ascii_case("loop_") || v.starts_with("data_") {
                    break;
                }
                vals.push(v);
                i += 1;
            }
            if !cols.is_empty() {
                let nc = cols.len();
                let rows = vals.chunks(nc).filter(|r| r.len() == nc).map(|r| r.to_vec()).collect();
                map.insert(cat, CifTable { cols, rows });
            }
            continue;
        }
        if t.starts_with('_') && i + 1 < toks.len() {
            let full = t.to_ascii_lowercase();
            if let Some(p) = full.find('.') {
                let cat = full[..p].to_string();
                let f = full[p + 1..].to_string();
                let e = map.entry(cat).or_insert(CifTable { cols: Vec::new(), rows: vec![Vec::new()] });
                if e.rows.len() == 1 {
                    e.cols.push(f);
                    e.rows[0].push(toks[i + 1]);
                }
            }
            i += 2;
            continue;
        }
        i += 1;
    }
    map
}

#[inline]
fn cif_str(v: &str) -> &str {
    if v == "?" || v == "." { "" } else { v }
}

fn read_cif(text: &str) -> Result<(Vec<Model>, String), String> {
    let toks = cif_tokens(text);
    let tables = cif_tables(&toks);
    let title = tables
        .get("_struct")
        .and_then(|st| {
            let kt = st.cols.iter().position(|c| c == "title")?;
            st.rows.first().map(|r| cif_str(r[kt]).replace('\n', " "))
        })
        .unwrap_or_default();
    let at = tables.get("_atom_site").ok_or("mmCIF missing _atom_site")?;
    let col = |n: &str| at.cols.iter().position(|c| c == n);
    let k_asym = col("auth_asym_id").or(col("label_asym_id")).ok_or("mmCIF missing asym id")?;
    let k_comp = col("auth_comp_id").or(col("label_comp_id")).ok_or("mmCIF missing comp id")?;
    let k_atom = col("auth_atom_id").or(col("label_atom_id")).ok_or("mmCIF missing atom id")?;
    let k_seq = col("auth_seq_id").or(col("label_seq_id")).ok_or("mmCIF missing seq id")?;
    let k_ins = col("pdbx_pdb_ins_code");
    let k_label_asym = col("label_asym_id");
    let k_ent = col("label_entity_id");
    let k_group = col("group_pdb");
    let k_model = col("pdbx_pdb_model_num");
    let k_bfac = col("b_iso_or_equiv");
    let (kx, ky, kz) = (
        col("cartn_x").ok_or("mmCIF missing cartn_x")?,
        col("cartn_y").ok_or("mmCIF missing cartn_y")?,
        col("cartn_z").ok_or("mmCIF missing cartn_z")?,
    );
    let mut models: Vec<Model> = Vec::new();
    if at.rows.is_empty() {
        return Ok((models, title));
    }
    let first_model = k_model.map(|k| at.rows[0][k].to_string()).unwrap_or_else(|| "1".into());
    let mut m = find_or_add_model(&mut models, &first_model);
    let mut chain: Option<usize> = None;
    let mut resi: Option<usize> = None;
    for row in &at.rows {
        if let Some(k) = k_model {
            if row[k] != models[m].name {
                m = find_or_add_model(&mut models, row[k]);
                chain = None;
            }
        }
        let asym = cif_str(row[k_asym]);
        let new_chain = match chain {
            Some(c) => models[m].chains[c].name != asym,
            None => true,
        };
        if new_chain {
            models[m].chains.push(Chain { name: asym.to_string(), residues: Vec::new(), resmap: HashMap::new() });
            chain = Some(models[m].chains.len() - 1);
            resi = None;
        }
        let ch = &mut models[m].chains[chain.unwrap()];
        let comp = cif_str(row[k_comp]);
        let num: i32 = cif_str(row[k_seq]).parse().unwrap_or(i32::MIN);
        let icode = k_ins.map(|k| cif_str(row[k]).bytes().next().unwrap_or(0)).unwrap_or(0);
        let matches = match resi {
            Some(r) => {
                let rr = &ch.residues[r];
                rr.num == num && rr.icode == icode && rr.name == comp
            }
            None => false,
        };
        if !matches {
            let key = (num, icode, comp.to_string(), String::new());
            let idx = match ch.resmap.get(&key) {
                Some(&i) => i,
                None => {
                    let mut r = Residue::new(num, icode, comp, "");
                    r.subchain = k_label_asym.map(|k| row[k].to_string()).unwrap_or_default();
                    r.entity_id = k_ent.map(|k| cif_str(row[k]).to_string()).unwrap_or_default();
                    if let Some(k) = k_group {
                        for &c in row[k].as_bytes().iter().take(2) {
                            let u = c.to_ascii_uppercase();
                            if u == b'A' || u == b'H' {
                                r.het = u;
                            }
                        }
                    } else {
                        r.het = b'A';
                    }
                    ch.resmap.insert(key, ch.residues.len());
                    ch.residues.push(r);
                    ch.residues.len() - 1
                }
            };
            resi = Some(idx);
        }
        let p = [parse_f64(row[kx]), parse_f64(row[ky]), parse_f64(row[kz])];
        let bf = k_bfac.and_then(|k| cif_str(row[k]).parse::<f32>().ok()).unwrap_or(100.0);
        ch.residues[resi.unwrap()].add_atom(cif_str(row[k_atom]), p, bf);
    }
    let mut ent_type: HashMap<String, Entity> = HashMap::new();
    if let Some(et) = tables.get("_entity") {
        if let (Some(ki), Some(kt)) = (et.cols.iter().position(|c| c == "id"), et.cols.iter().position(|c| c == "type")) {
            for r in &et.rows {
                let e = match r[kt].to_ascii_lowercase().as_str() {
                    "polymer" => Entity::Polymer,
                    "non-polymer" | "branched" | "macrolide" => Entity::NonPolymer,
                    "water" => Entity::Water,
                    _ => Entity::Unknown,
                };
                ent_type.insert(r[ki].to_string(), e);
            }
        }
    }
    for model in models.iter_mut() {
        for ch in model.chains.iter_mut() {
            let n = ch.residues.len();
            let mut s = 0;
            while s < n {
                let mut e = s + 1;
                while e < n && ch.residues[e].subchain == ch.residues[s].subchain {
                    e += 1;
                }
                let mut et = ent_type.get(&ch.residues[s].entity_id).copied().unwrap_or(Entity::Unknown);
                if et == Entity::Unknown {
                    et = if ch.residues[s].is_water() {
                        Entity::Water
                    } else if e - s > 1 {
                        Entity::Polymer
                    } else {
                        Entity::NonPolymer
                    };
                }
                for r in &mut ch.residues[s..e] {
                    r.entity = et;
                }
                s = e;
            }
        }
    }
    Ok((models, title))
}

fn remove_extension(s: &str) -> &str {
    match s.rfind('.') {
        Some(p) => &s[..p],
        None => s,
    }
}

pub fn try_encode_3di(ca: &[[f64; 3]], n: &[[f64; 3]], c: &[[f64; 3]], cb_in: &[[f64; 3]]) -> Result<Vec<u8>, String> {
    let len = ca.len();
    if n.len() != len || c.len() != len || cb_in.len() != len {
        return Err(format!(
            "3Di coordinate slice length mismatch: ca={len} n={} c={} cb={}",
            n.len(),
            c.len(),
            cb_in.len()
        ));
    }
    let len_i32 = i32::try_from(len).map_err(|_| format!("3Di chain length {len} exceeds i32::MAX"))?;
    let mut states = vec![2u8; len];
    if len == 0 {
        return Ok(states);
    }
    let mut cb = cb_in.to_vec();
    let use_fma = crate::util::has_fma();
    // SAFETY: contiguous `[f64; 3]` slices have identical layout to packed `double[3*len]`.
    let rc = unsafe {
        if use_fma {
            fs_threedi_fma(
                len_i32,
                ca.as_ptr() as *const f64,
                n.as_ptr() as *const f64,
                c.as_ptr() as *const f64,
                cb.as_mut_ptr() as *mut f64,
                states.as_mut_ptr(),
            )
        } else {
            fs_threedi_nofma(
                len_i32,
                ca.as_ptr() as *const f64,
                n.as_ptr() as *const f64,
                c.as_ptr() as *const f64,
                cb.as_mut_ptr() as *mut f64,
                states.as_mut_ptr(),
            )
        }
    };
    if rc != 0 {
        return Err(format!("3Di encoder failed for chain length {len} (rc={rc})"));
    }
    Ok(states)
}

pub fn encode_3di(ca: &[[f64; 3]], n: &[[f64; 3]], c: &[[f64; 3]], cb_in: &[[f64; 3]]) -> Vec<u8> {
    try_encode_3di(ca, n, c, cb_in).expect("3Di encoding failed")
}

pub fn parse_structure_bytes(fname: &str, raw_in: &[u8], opts: ParseOpts) -> Result<Vec<EncodedChain>, String> {
    let data: std::borrow::Cow<[u8]> = if raw_in.len() >= 2 && raw_in[0] == 0x1f && raw_in[1] == 0x8b {
        std::borrow::Cow::Owned(gunzip(raw_in).map_err(|e| format!("{fname}: {e}"))?)
    } else {
        std::borrow::Cow::Borrowed(raw_in)
    };
    let leaf = Path::new(fname).file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_else(|| fname.to_string());
    let base = if leaf.ends_with(".gz") { remove_extension(&leaf).to_string() } else { leaf.clone() };
    let lower = base.to_ascii_lowercase();
    let is_cif = lower.ends_with(".cif")
        || lower.ends_with(".mmcif")
        || data.starts_with(b"data_");
    let (models, title) = if is_cif {
        let s = std::str::from_utf8(&data).map_err(|_| format!("{fname}: not valid UTF-8"))?;
        read_cif(s)?
    } else {
        read_pdb(&data)?
    };
    let header_base = if lower.ends_with(".pdb") || lower.ends_with(".ent") || lower.ends_with(".cif") || lower.ends_with(".mmcif") {
        remove_extension(&base).to_string()
    } else {
        base
    };
    let model_count = models.len();
    let nchains_total: usize = models.iter().map(|m| m.chains.len()).sum();
    let mut out = Vec::new();
    for (mi, model) in models.iter().enumerate() {
        let model_idx = match model.name.trim().parse::<u32>() {
            Ok(v) => v.to_string(),
            Err(_) => (mi + 1).to_string(),
        };
        for ch in &model.chains {
            let mut aa = Vec::new();
            let mut ca64 = Vec::new();
            let mut n64 = Vec::new();
            let mut c64 = Vec::new();
            let mut cb64 = Vec::new();
            let mut bfacs = Vec::new();
            let mut prev: Option<(i32, u8)> = None;
            for r in &ch.residues {
                if prev == Some((r.num, r.icode)) {
                    continue;
                }
                prev = Some((r.num, r.icode));
                if r.entity != Entity::Polymer && r.entity != Entity::Unknown {
                    continue;
                }
                if r.het == 0 || !r.has_ca {
                    continue;
                }
                aa.push(three_to_one(&r.name));
                ca64.push(r.ca);
                n64.push(r.n);
                c64.push(r.c);
                cb64.push(r.cb);
                bfacs.push(r.bfactor);
            }
            if aa.len() <= 3 || aa.iter().all(|&a| a == b'X' || a == b'x') {
                continue;
            }
            let states = try_encode_3di(&ca64, &n64, &c64, &cb64)
                .map_err(|e| format!("{fname} chain {}: {e}", ch.name))?;
            let mut ss = Vec::with_capacity(states.len());
            for (i, &st) in states.iter().enumerate() {
                let mut ch_3di = NUM2AA[st as usize];
                if opts.mask_bfactor_thr > 0.0 && bfacs[i] < opts.mask_bfactor_thr {
                    ch_3di = ch_3di.to_ascii_lowercase();
                }
                ss.push(ch_3di);
            }
            let mut name = header_base.clone();
            if model_count > 1 || opts.model_name_mode == 1 {
                name.push_str("_MODEL_");
                name.push_str(&model_idx);
            }
            if (nchains_total > 1 || opts.chain_name_mode == 1) && !ch.name.is_empty() {
                name.push('_');
                name.push_str(&ch.name);
            }
            let header = if title.is_empty() {
                name.clone()
            } else {
                format!("{name} {title}")
            };
            let ca = ca64.iter().map(|p| [p[0] as f32, p[1] as f32, p[2] as f32]).collect();
            out.push(EncodedChain { name, header, aa, ss, ca });
        }
    }
    Ok(out)
}

/// Read all structure chains from a file (PDB, mmCIF, .gz, .tar, .tar.gz).
pub fn read_structure_file(path: &Path, opts: ParseOpts) -> Result<Vec<EncodedChain>, String> {
    let fname = path.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
    let lower = fname.to_ascii_lowercase();
    let raw = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if lower.ends_with(".tar") || lower.ends_with(".tar.gz") || lower.ends_with(".tgz") {
        let tar_bytes: std::borrow::Cow<[u8]> = if raw.len() >= 2 && raw[0] == 0x1f && raw[1] == 0x8b {
            std::borrow::Cow::Owned(gunzip(&raw).map_err(|e| format!("{}: {e}", path.display()))?)
        } else {
            std::borrow::Cow::Borrowed(&raw)
        };
        let mut all = Vec::new();
        for (entry_name, entry_data) in read_tar_entries(&tar_bytes) {
            if let Ok(chains) = parse_structure_bytes(&entry_name, entry_data, opts) {
                all.extend(chains);
            }
        }
        return Ok(all);
    }
    parse_structure_bytes(&fname, &raw, opts)
}

/// Collect structure files from paths (files, directories recursively, or `.tsv` lists), sorted deterministically.
pub fn collect_input_files(paths: &[String]) -> Result<Vec<PathBuf>, String> {
    let mut files = Vec::new();
    for ps in paths {
        let p = Path::new(ps);
        if !p.exists() {
            return Err(format!("input path does not exist: {ps}"));
        }
        if p.is_dir() {
            let mut stack = vec![p.to_path_buf()];
            while let Some(d) = stack.pop() {
                let rd = std::fs::read_dir(&d).map_err(|e| format!("{}: {e}", d.display()))?;
                for e in rd.flatten() {
                    let path = e.path();
                    if path.is_dir() {
                        stack.push(path);
                    } else if path.is_file() {
                        let name = path.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
                        if !name.starts_with('.') && !name.ends_with(".m8") && !name.ends_with(".tsv") && !name.ends_with(".json") {
                            files.push(path);
                        }
                    }
                }
            }
        } else if p.extension().map(|e| e == "tsv").unwrap_or(false) {
            let text = std::fs::read_to_string(p).map_err(|e| format!("{ps}: {e}"))?;
            for line in text.lines() {
                let l = line.trim();
                if !l.is_empty() {
                    let fp = PathBuf::from(l);
                    if !fp.exists() {
                        return Err(format!("file listed in {ps} does not exist: {l}"));
                    }
                    files.push(fp);
                }
            }
        } else {
            files.push(p.to_path_buf());
        }
    }
    files.sort();
    Ok(files)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::c_void;

    extern "C" fn null_alloc(_size: usize) -> *mut c_void {
        std::ptr::null_mut()
    }

    type BackboneCoords = (Vec<[f64; 3]>, Vec<[f64; 3]>, Vec<[f64; 3]>, Vec<[f64; 3]>);

    fn make_helix_coords(len: usize) -> BackboneCoords {
        let mut ca = Vec::with_capacity(len);
        let mut n = Vec::with_capacity(len);
        let mut c = Vec::with_capacity(len);
        let mut cb = Vec::with_capacity(len);
        for i in 0..len {
            let t = i as f64 * 1.7453292519943295; // ~100 deg per residue
            let z = i as f64 * 1.5;
            let r = 2.3 + 0.15 * ((i as f64 * 0.07).sin());
            let cai = [r * t.cos(), r * t.sin(), z];
            let ni = [cai[0] - 0.8 * t.sin(), cai[1] + 0.8 * t.cos(), z - 0.6];
            let ci = [cai[0] + 0.7 * t.sin(), cai[1] - 0.7 * t.cos(), z + 0.7];
            ca.push(cai);
            n.push(ni);
            c.push(ci);
            // Exercise both explicit CB and NaN-approximated CB
            if i % 4 == 0 {
                cb.push([f64::NAN, f64::NAN, f64::NAN]);
            } else {
                cb.push([cai[0] + 1.2 * t.cos(), cai[1] + 1.2 * t.sin(), z + 0.1]);
            }
        }
        (ca, n, c, cb)
    }

    #[test]
    fn threedi_stack_and_heap_boundaries_and_fma_variants() {
        for len in [0usize, 1, 2, 3, 16, 511, 512, 513, 1023, 1024, 1025] {
            let (ca, n, c, cb) = make_helix_coords(len);
            let st_auto = try_encode_3di(&ca, &n, &c, &cb).expect("try_encode_3di failed");
            assert_eq!(st_auto.len(), len);
            if len >= 2 {
                assert_eq!(st_auto[0], 2, "N-terminus must default to state 2");
                assert_eq!(st_auto[len - 1], 2, "C-terminus must default to state 2");
            }
            for &s in &st_auto {
                assert!(s < 20, "state out of 3Di alphabet: {s}");
            }

            let mut cb_nofma = cb.clone();
            let mut st_nofma = vec![255u8; len];
            let rc_nofma = unsafe {
                fs_threedi_nofma(
                    len as i32,
                    ca.as_ptr() as *const f64,
                    n.as_ptr() as *const f64,
                    c.as_ptr() as *const f64,
                    cb_nofma.as_mut_ptr() as *mut f64,
                    st_nofma.as_mut_ptr(),
                )
            };
            assert_eq!(rc_nofma, 0, "nofma failed at len={len}");
            if len > 0 {
                assert!(st_nofma.iter().all(|&s| s < 20));
            }
            if crate::util::has_fma() {
                let mut cb_fma = cb.clone();
                let mut st_fma = vec![255u8; len];
                let rc_fma = unsafe {
                    fs_threedi_fma(
                        len as i32,
                        ca.as_ptr() as *const f64,
                        n.as_ptr() as *const f64,
                        c.as_ptr() as *const f64,
                        cb_fma.as_mut_ptr() as *mut f64,
                        st_fma.as_mut_ptr(),
                    )
                };
                assert_eq!(rc_fma, 0, "fma failed at len={len}");
                assert_eq!(st_fma, st_auto, "dispatch must match fma on FMA host");
                let diffs = st_fma.iter().zip(&st_nofma).filter(|(a, b)| a != b).count();
                assert!(diffs <= 2, "unexpected FMA vs non-FMA divergence at len={len}: {diffs}");
            } else {
                assert_eq!(st_nofma, st_auto);
            }
        }
    }

    #[test]
    fn threedi_missing_coordinates_and_degenerate_geometry() {
        let len = 32;
        let (mut ca, mut n, mut c, cb) = make_helix_coords(len);
        // Missing CA/N/C coordinates at interior positions
        ca[5] = [f64::NAN; 3];
        n[12] = [f64::NAN; 3];
        c[20] = [f64::NAN; 3];
        let st = try_encode_3di(&ca, &n, &c, &cb).expect("missing coords should encode cleanly");
        assert_eq!(st.len(), len);
        for &idx in &[4usize, 5, 6, 11, 12, 13, 19, 20, 21] {
            assert_eq!(st[idx], 2, "residue {idx} adjacent to missing atom must be masked to 'D'");
        }
        assert!(st.iter().all(|&s| s < 20));

        // Coincident / collinear degenerate geometry (zero-length CA differences -> NaN norms)
        let deg_ca = vec![[1.0, 2.0, 3.0]; 16];
        let deg_n = vec![[1.0, 2.0, 3.0]; 16];
        let deg_c = vec![[1.0, 2.0, 3.0]; 16];
        let deg_cb = vec![[f64::NAN; 3]; 16];
        let st_deg = try_encode_3di(&deg_ca, &deg_n, &deg_c, &deg_cb).expect("degenerate geometry must not fail");
        assert_eq!(st_deg.len(), 16);
        assert!(st_deg.iter().all(|&s| s < 20));
    }

    #[test]
    fn threedi_oom_and_invalid_inputs_return_error() {
        // Stack path (len == 512) succeeds even with failing heap allocator
        let (ca512, n512, c512, cb512) = make_helix_coords(512);
        let mut cb_tmp = cb512.clone();
        let mut st_tmp = vec![99u8; 512];
        let rc_stack = unsafe {
            fs_threedi_with_alloc_nofma(
                512,
                ca512.as_ptr() as *const f64,
                n512.as_ptr() as *const f64,
                c512.as_ptr() as *const f64,
                cb_tmp.as_mut_ptr() as *mut f64,
                st_tmp.as_mut_ptr(),
                null_alloc,
            )
        };
        assert_eq!(rc_stack, 0, "len=512 must use stack scratch and succeed without heap");

        // Heap path (len == 513 and 1025) must return -1 on malloc failure (both FMA and non-FMA)
        for &heap_len in &[513usize, 1025] {
            let (ca, n, c, cb) = make_helix_coords(heap_len);
            let mut cb_oom = cb.clone();
            let mut st_oom = vec![99u8; heap_len];
            let rc_nofma = unsafe {
                fs_threedi_with_alloc_nofma(
                    heap_len as i32,
                    ca.as_ptr() as *const f64,
                    n.as_ptr() as *const f64,
                    c.as_ptr() as *const f64,
                    cb_oom.as_mut_ptr() as *mut f64,
                    st_oom.as_mut_ptr(),
                    null_alloc,
                )
            };
            assert_eq!(rc_nofma, -1, "nofma must return -1 on heap OOM at len={heap_len}");
            assert!(st_oom.iter().all(|&s| s == 99), "OOM must not silently overwrite states with defaults");

            if crate::util::has_fma() {
                let mut cb_oom2 = cb.clone();
                let mut st_oom2 = vec![99u8; heap_len];
                let rc_fma = unsafe {
                    fs_threedi_with_alloc_fma(
                        heap_len as i32,
                        ca.as_ptr() as *const f64,
                        n.as_ptr() as *const f64,
                        c.as_ptr() as *const f64,
                        cb_oom2.as_mut_ptr() as *mut f64,
                        st_oom2.as_mut_ptr(),
                        null_alloc,
                    )
                };
                assert_eq!(rc_fma, -1, "fma must return -1 on heap OOM at len={heap_len}");
            }
        }

        // Negative length and mismatched slice lengths return explicit errors
        let (ca, n, c, cb) = make_helix_coords(16);
        let mut cb_oom = cb.clone();
        let mut st_oom = vec![99u8; 16];
        let rc_neg = unsafe {
            fs_threedi_nofma(-5, ca.as_ptr() as *const f64, n.as_ptr() as *const f64, c.as_ptr() as *const f64, cb_oom.as_mut_ptr() as *mut f64, st_oom.as_mut_ptr())
        };
        assert_eq!(rc_neg, -1);
        assert!(try_encode_3di(&ca[..10], &n[..9], &c[..10], &cb[..10]).is_err());
    }
}
