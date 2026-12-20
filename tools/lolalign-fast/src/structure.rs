//! PDB / mmCIF reading with the chain/residue rules of the reference createdb step:
//! polymer (or unknown-entity) residues with a C-alpha atom, one entry per chain and model.

use std::collections::HashMap;
use std::path::Path;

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
    has_ca: bool,
    natoms: usize,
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
            has_ca: false,
            natoms: 0,
        }
    }
    fn add_atom(&mut self, name: &str, p: [f64; 3]) {
        self.natoms += 1;
        match name {
            "CA" => {
                self.ca = p;
                self.has_ca = true;
            }
            "CB" => self.cb = p,
            "N" => self.n = p,
            "C" => self.c = p,
            _ => {}
        }
    }
    fn is_water(&self) -> bool {
        let u = self.name.to_ascii_uppercase();
        self.name.len() == 3 && matches!(u.as_str(), "HOH" | "DOD" | "WAT" | "H2O")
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

/// One protein chain ready for alignment.
pub struct ChainData {
    pub name: String,
    pub seq: Vec<u8>,
    pub ca: Vec<[f64; 3]>,
    pub n: Vec<[f64; 3]>,
    pub c: Vec<[f64; 3]>,
    pub cb: Vec<[f64; 3]>,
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

fn field(line: &[u8], a: usize, b: usize) -> &str {
    let e = b.min(line.len());
    if a >= e {
        return "";
    }
    std::str::from_utf8(&line[a..e]).unwrap_or("").trim()
}

fn parse_f64(s: &str) -> f64 {
    s.trim().parse::<f64>().unwrap_or(f64::NAN)
}

fn find_or_add_model<'a>(models: &'a mut Vec<Model>, name: &str) -> usize {
    if let Some(i) = models.iter().position(|m| m.name == name) {
        return i;
    }
    models.push(Model { name: name.to_string(), chains: Vec::new() });
    models.len() - 1
}

fn read_pdb(text: &[u8]) -> Result<Vec<Model>, String> {
    let mut models: Vec<Model> = Vec::new();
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
            if line.len() < 55 {
                return Err("short ATOM line".into());
            }
            let chain_name = field(line, 20, 22).to_string();
            let num_s = field(line, 22, 26);
            let num: i32 = num_s.parse().unwrap_or(0);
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
            ch.residues[resi.unwrap()].add_atom(aname, p);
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
    Ok(models)
}

// ---------------- mmCIF ----------------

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
                if j >= n {
                    break;
                }
                if j + 1 < n && b[j + 1] == b';' {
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

fn cif_str(v: &str) -> &str {
    if v == "?" || v == "." {
        ""
    } else {
        v
    }
}

fn read_cif(text: &str) -> Result<Vec<Model>, String> {
    let toks = cif_tokens(text);
    let tables = cif_tables(&toks);
    let at = tables.get("_atom_site").ok_or("no _atom_site")?;
    let col = |n: &str| at.cols.iter().position(|c| c == n);
    let k_asym = col("auth_asym_id").or(col("label_asym_id")).ok_or("no asym id")?;
    let k_comp = col("auth_comp_id").or(col("label_comp_id")).ok_or("no comp id")?;
    let k_atom = col("auth_atom_id").or(col("label_atom_id")).ok_or("no atom id")?;
    let k_seq = col("auth_seq_id").or(col("label_seq_id")).ok_or("no seq id")?;
    let k_ins = col("pdbx_pdb_ins_code");
    let k_label_asym = col("label_asym_id");
    let k_ent = col("label_entity_id");
    let k_group = col("group_pdb");
    let k_model = col("pdbx_pdb_model_num");
    let (kx, ky, kz) = (col("cartn_x").ok_or("no x")?, col("cartn_y").ok_or("no y")?, col("cartn_z").ok_or("no z")?);
    let mut models: Vec<Model> = Vec::new();
    if at.rows.is_empty() {
        return Ok(models);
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
                        let g = row[k].as_bytes();
                        for &c in g.iter().take(2) {
                            let u = c.to_ascii_uppercase();
                            if u == b'A' || u == b'H' {
                                r.het = u;
                            }
                        }
                    }
                    ch.resmap.insert(key, ch.residues.len());
                    ch.residues.push(r);
                    ch.residues.len() - 1
                }
            };
            resi = Some(idx);
        }
        let p = [parse_f64(row[kx]), parse_f64(row[ky]), parse_f64(row[kz])];
        ch.residues[resi.unwrap()].add_atom(cif_str(row[k_atom]), p);
    }
    // entity types
    let mut ent_type: HashMap<String, Entity> = HashMap::new();
    if let Some(et) = tables.get("_entity") {
        let ki = et.cols.iter().position(|c| c == "id");
        let kt = et.cols.iter().position(|c| c == "type");
        if let (Some(ki), Some(kt)) = (ki, kt) {
            for r in &et.rows {
                let t = r[kt].to_ascii_lowercase();
                let e = match t.as_str() {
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
    Ok(models)
}

fn remove_extension(s: &str) -> &str {
    match s.rfind('.') {
        Some(p) => &s[..p],
        None => s,
    }
}

pub fn read_bytes(path: &Path) -> Result<Vec<u8>, String> {
    let data = std::fs::read(path).map_err(|e| format!("{}: {}", path.display(), e))?;
    if data.len() >= 2 && data[0] == 0x1f && data[1] == 0x8b {
        return crate::inflate::gunzip(&data).map_err(|e| format!("{}: {}", path.display(), e));
    }
    Ok(data)
}

/// Read every chain of a structure file. Chains with <= 3 residues or only unknown residues are dropped.
pub fn read_structure(path: &Path) -> Result<Vec<ChainData>, String> {
    let fname = path.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
    let compressed = fname.ends_with(".gz") || fname.ends_with(".zst") || fname.ends_with(".zstd");
    let base = if compressed { remove_extension(&fname).to_string() } else { fname.clone() };
    let lower = base.to_ascii_lowercase();
    let is_cif = lower.ends_with(".cif") || lower.ends_with(".mmcif");
    let data = read_bytes(path)?;
    let models = if is_cif {
        read_cif(std::str::from_utf8(&data).map_err(|_| format!("{}: not UTF-8", path.display()))?)?
    } else {
        read_pdb(&data)?
    };
    let header = remove_extension(&base).to_string();
    let model_count = models.len();
    let nchains_total: usize = models.iter().map(|m| m.chains.len()).sum();
    let mut out = Vec::new();
    for (mi, model) in models.iter().enumerate() {
        let model_idx: String = match model.name.trim().parse::<u32>() {
            Ok(v) => v.to_string(),
            Err(_) => (mi + 1).to_string(),
        };
        for ch in &model.chains {
            let mut cd = ChainData { name: String::new(), seq: Vec::new(), ca: Vec::new(), n: Vec::new(), c: Vec::new(), cb: Vec::new() };
            let mut prev: Option<(i32, u8)> = None;
            for r in &ch.residues {
                // first conformer: skip residues sharing the sequence id of the previous one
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
                cd.seq.push(three_to_one(&r.name));
                cd.ca.push(r.ca);
                cd.n.push(r.n);
                cd.c.push(r.c);
                cd.cb.push(r.cb);
            }
            if cd.seq.len() <= 3 {
                continue;
            }
            if cd.seq.iter().all(|&a| a == b'X' || a == b'x') {
                continue;
            }
            let mut name = header.clone();
            if model_count > 1 {
                name.push_str("_MODEL_");
                name.push_str(&model_idx);
            }
            if nchains_total > 1 {
                name.push('_');
                name.push_str(&ch.name);
            }
            cd.name = name;
            out.push(cd);
        }
    }
    Ok(out)
}

/// Expand a path (file, directory -> recursive, or .tsv list of files) into files, sorted.
pub fn collect_inputs(p: &Path) -> Vec<std::path::PathBuf> {
    let mut files = Vec::new();
    if p.is_dir() {
        let mut stack = vec![p.to_path_buf()];
        while let Some(d) = stack.pop() {
            if let Ok(rd) = std::fs::read_dir(&d) {
                for e in rd.flatten() {
                    let path = e.path();
                    if path.is_dir() {
                        stack.push(path);
                    } else {
                        files.push(path);
                    }
                }
            }
        }
    } else if p.extension().map(|e| e == "tsv").unwrap_or(false) {
        if let Ok(t) = std::fs::read_to_string(p) {
            for l in t.lines() {
                let l = l.trim();
                if !l.is_empty() {
                    files.push(std::path::PathBuf::from(l));
                }
            }
        }
    } else {
        files.push(p.to_path_buf());
    }
    files.sort();
    files
}
