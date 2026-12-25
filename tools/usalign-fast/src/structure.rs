//! Clean-room PDB and PDBx/mmCIF parser for proteins, RNA/DNA, and multimers.
//! Supports plain and `.gz` inputs via `crate::gzip`, `-mol auto|prot|RNA`,
//! `-ter 0|1|2|3`, `-split 0|1|2`, `-het 0|1|2`, `-atom`, `-mirror`, and `-infmt`.

use crate::gzip::read_maybe_gz;
use std::collections::HashSet;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MolType {
    Auto,
    Prot,
    Rna,
}

#[derive(Clone, Debug)]
pub struct ParseOpts {
    pub mol: MolType,
    pub ter: i32,          // 0=all models+chains, 1=first model all chains, 2=first chain, 3=first chain/TER segment
    pub split: i32,        // 0=whole as 1 chain, 1=each MODEL as chain, 2=each chain separate
    pub het: i32,          // 0=ATOM only, 1=ATOM+HETATM, 2=ATOM+MSE
    pub atom_override: Option<String>,
    pub mirror: bool,
    pub infmt: i32,        // -1=auto, 0=PDB, 3=mmCIF
}

impl Default for ParseOpts {
    fn default() -> Self {
        Self {
            mol: MolType::Auto,
            ter: 2,
            split: 2,
            het: 0,
            atom_override: None,
            mirror: false,
            infmt: -1,
        }
    }
}

/// One backbone chain (1-based indexing: index 0 is dummy).
#[derive(Clone, Default)]
pub struct Chain {
    pub n: usize,
    pub x: Vec<f32>,
    pub y: Vec<f32>,
    pub z: Vec<f32>,
    pub resi: Vec<i32>,
    pub ins: Vec<u8>,
    pub resn: Vec<[u8; 3]>,
    pub seq: Vec<u8>,
    pub chain_id: String,
    pub model_num: i32,
    pub is_rna: bool,
}

impl Chain {
    pub fn new(chain_id: String, model_num: i32, is_rna: bool) -> Self {
        Self {
            n: 0,
            x: vec![0.0],
            y: vec![0.0],
            z: vec![0.0],
            resi: vec![0],
            ins: vec![b' '],
            resn: vec![[b' '; 3]],
            seq: vec![b' '],
            chain_id,
            model_num,
            is_rna,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn push(&mut self, x: f32, y: f32, z: f32, resi: i32, ins: u8, resn: [u8; 3], seq_ch: u8) {
        self.x.push(x);
        self.y.push(y);
        self.z.push(z);
        self.resi.push(resi);
        self.ins.push(ins);
        self.resn.push(resn);
        self.seq.push(seq_ch);
        self.n += 1;
    }

    pub fn label_suffix(&self, include_model: bool) -> String {
        if include_model {
            if self.chain_id.is_empty() {
                format!(":{}", self.model_num)
            } else {
                format!(":{},{}", self.model_num, self.chain_id)
            }
        } else if self.chain_id.is_empty() {
            String::new()
        } else {
            format!(":{}", self.chain_id)
        }
    }
}

/// Parsed structure containing one or more chains (for monomer or multimer mode).
#[derive(Clone, Default)]
pub struct Structure {
    pub chains: Vec<Chain>,
    pub is_cif: bool,
}

impl Structure {
    pub fn total_len(&self) -> usize {
        self.chains.iter().map(|c| c.n).sum()
    }
}

fn aa3_to_1(r: &str) -> Option<u8> {
    match r {
        "ALA" => Some(b'A'), "ARG" => Some(b'R'), "ASN" => Some(b'N'), "ASP" => Some(b'D'),
        "CYS" | "CYX" | "CSO" => Some(b'C'), "GLN" => Some(b'Q'), "GLU" => Some(b'E'),
        "GLY" => Some(b'G'), "HIS" | "HID" | "HIE" | "HIP" => Some(b'H'),
        "ILE" => Some(b'I'), "LEU" => Some(b'L'), "LYS" => Some(b'K'),
        "MET" | "MSE" => Some(b'M'), "PHE" => Some(b'F'), "PRO" => Some(b'P'),
        "SER" | "SEP" => Some(b'S'), "THR" | "TPO" => Some(b'T'), "TRP" => Some(b'W'),
        "TYR" | "PTR" => Some(b'Y'), "VAL" => Some(b'V'), "SEC" => Some(b'U'),
        "PYL" => Some(b'O'), "ASX" => Some(b'B'), "GLX" => Some(b'Z'),
        "UNK" => Some(b'X'),
        _ => None,
    }
}

fn nt_to_1(r: &str) -> Option<u8> {
    match r {
        "A" | "DA" | "ADE" | "1MA" | "M2A" | "A2M" => Some(b'a'),
        "C" | "DC" | "CYT" | "5MC" | "OMC" => Some(b'c'),
        "G" | "DG" | "GUA" | "2MG" | "7MG" | "OMG" | "M2G" => Some(b'g'),
        "U" | "URA" | "PSU" | "H2U" | "5MU" | "4SU" | "OMU" => Some(b'u'),
        "T" | "DT" | "THY" => Some(b't'),
        "I" | "DI" => Some(b'i'),
        "N" | "DN" => Some(b'n'),
        _ => None,
    }
}

#[inline]
fn col(s: &[u8], i: usize) -> u8 {
    if i < s.len() { s[i] } else { b' ' }
}

fn trim_str(s: &[u8]) -> &str {
    std::str::from_utf8(s).unwrap_or("").trim()
}

fn parse_f32_slice(s: &[u8]) -> Option<f32> {
    trim_str(s).parse::<f32>().ok()
}

fn parse_i32_slice(s: &[u8]) -> i32 {
    trim_str(s).parse::<i32>().unwrap_or(0)
}

fn to_resn3(s: &str) -> [u8; 3] {
    let b = s.as_bytes();
    let mut out = [b' '; 3];
    let n = b.len().min(3);
    out[..n].copy_from_slice(&b[..n]);
    out
}

fn detect_cif(lines: &[&[u8]]) -> bool {
    for &l in lines {
        let t = trim_str(l);
        if t.is_empty() { continue; }
        if t.starts_with("data_") || t.starts_with("_atom_site.") || t.starts_with("loop_") {
            return true;
        }
        if t.starts_with("HEADER") || t.starts_with("ATOM") || t.starts_with("HETATM")
            || t.starts_with("REMARK") || t.starts_with("MODEL") || t.starts_with("TITLE")
        {
            return false;
        }
    }
    false
}

/// Parse a PDB or mmCIF structure (plain or `.gz`) according to `opts`.
pub fn read_structure(path: &str, opts: &ParseOpts) -> Result<Structure, String> {
    let raw = read_maybe_gz(path)?;
    if raw.is_empty() {
        return Err(format!("Empty structure file: {}", path));
    }
    let lines: Vec<&[u8]> = raw
        .split(|&b| b == b'\n')
        .map(|l| if l.last() == Some(&b'\r') { &l[..l.len() - 1] } else { l })
        .collect();

    let is_cif = match opts.infmt {
        0 => false,
        3 => true,
        _ => detect_cif(&lines),
    };

    let mut st = if is_cif {
        parse_cif(&lines, opts)?
    } else {
        parse_pdb(&lines, opts)?
    };
    st.is_cif = is_cif;

    if opts.mirror {
        for c in &mut st.chains {
            for i in 1..=c.n {
                c.z[i] = -c.z[i];
            }
        }
    }

    // Apply -ter and -split filtering cleanly
    st.chains.retain(|c| c.n > 0);
    if st.chains.is_empty() {
        return Err(format!("No valid backbone atoms found in '{}'", path));
    }

    if opts.split == 0 && st.chains.len() > 1 {
        // Merge all chains into a single chain
        let is_rna = st.chains[0].is_rna;
        let chid = st.chains[0].chain_id.clone();
        let mnum = st.chains[0].model_num;
        let mut merged = Chain::new(chid, mnum, is_rna);
        for c in &st.chains {
            for i in 1..=c.n {
                merged.push(c.x[i], c.y[i], c.z[i], c.resi[i], c.ins[i], c.resn[i], c.seq[i]);
            }
        }
        st.chains = vec![merged];
    } else if opts.split == 1 && st.chains.len() > 1 {
        // Merge chains belonging to the same model
        let mut by_model: Vec<Chain> = Vec::new();
        for c in st.chains {
            if let Some(last) = by_model.last_mut() {
                if last.model_num == c.model_num {
                    for i in 1..=c.n {
                        last.push(c.x[i], c.y[i], c.z[i], c.resi[i], c.ins[i], c.resn[i], c.seq[i]);
                    }
                    continue;
                }
            }
            by_model.push(c);
        }
        st.chains = by_model;
    }

    Ok(st)
}

#[inline]
fn want_atom(atom_trimmed: &str, resn: &str, opts: &ParseOpts) -> Option<(bool, u8)> {
    if let Some(ref ov) = opts.atom_override {
        if atom_trimmed == ov.trim() {
            if let Some(nt) = nt_to_1(resn) {
                return Some((true, nt));
            }
            let aa = aa3_to_1(resn).unwrap_or(b'X');
            return Some((opts.mol == MolType::Rna, aa));
        }
        return None;
    }
    match opts.mol {
        MolType::Prot => {
            if atom_trimmed == "CA" {
                Some((false, aa3_to_1(resn).unwrap_or(b'X')))
            } else {
                None
            }
        }
        MolType::Rna => {
            if atom_trimmed == "C3'" || atom_trimmed == "C3*" {
                Some((true, nt_to_1(resn).unwrap_or(b'n')))
            } else {
                None
            }
        }
        MolType::Auto => {
            if atom_trimmed == "CA" {
                Some((false, aa3_to_1(resn).unwrap_or(b'X')))
            } else if atom_trimmed == "C3'" || atom_trimmed == "C3*" {
                Some((true, nt_to_1(resn).unwrap_or(b'n')))
            } else {
                None
            }
        }
    }
}

fn parse_pdb(lines: &[&[u8]], opts: &ParseOpts) -> Result<Structure, String> {
    let mut chains: Vec<Chain> = Vec::new();
    let mut cur: Option<Chain> = None;
    let mut cur_key: Option<(i32, u8)> = None;
    let mut seen: HashSet<(i32, u8)> = HashSet::new();
    let mut model_num: i32 = 1;
    let mut seen_first_model = false;
    let mut first_model_num: i32 = 1;

    for &line in lines {
        if line.len() >= 5 && &line[..5] == b"MODEL" {
            let m = parse_i32_slice(&line[5..]);
            if m > 0 {
                model_num = m;
            } else if seen_first_model {
                model_num += 1;
            }
            if !seen_first_model {
                seen_first_model = true;
                first_model_num = model_num;
            } else if opts.ter >= 1 && model_num != first_model_num {
                break;
            }
            continue;
        }
        if line.len() >= 6 && &line[..6] == b"ENDMDL" {
            if let Some(c) = cur.take() {
                if c.n > 0 { chains.push(c); }
            }
            cur_key = None;
            seen.clear();
            if opts.ter >= 1 {
                break;
            }
            continue;
        }
        if line.len() >= 3 && &line[..3] == b"TER" {
            if let Some(c) = cur.take() {
                if c.n > 0 {
                    chains.push(c);
                    if opts.ter == 3 {
                        break;
                    }
                }
            }
            cur_key = None;
            seen.clear();
            continue;
        }
        if line.len() >= 3 && &line[..3] == b"END" && (line.len() == 3 || line[3] == b' ') {
            break;
        }
        let is_atom = line.len() >= 6 && &line[..6] == b"ATOM  ";
        let is_het = line.len() >= 6 && &line[..6] == b"HETATM";
        if !is_atom && !is_het {
            continue;
        }
        if line.len() < 54 {
            continue;
        }
        let resn_str = trim_str(&line[17..20]);
        if is_het {
            if opts.het == 0 {
                continue;
            }
            if opts.het == 2 && resn_str != "MSE" {
                continue;
            }
        }
        let atom_str = trim_str(&line[12..16]);
        let (is_rna, seq_ch) = match want_atom(atom_str, resn_str, opts) {
            Some(v) => v,
            None => continue,
        };
        let alt = col(line, 16);
        if alt != b' ' && alt != b'A' && alt != b'1' {
            // Skip secondary altLocs if primary already present; we also dedup by (resi, icode) below.
        }
        let ch_b = col(line, 21);
        let resi = parse_i32_slice(&line[22..26]);
        let ins = col(line, 26);

        let key = (model_num, ch_b);
        if cur_key != Some(key) {
            if let Some(c) = cur.take() {
                if c.n > 0 {
                    chains.push(c);
                    if opts.ter >= 2 {
                        break;
                    }
                }
            }
            seen.clear();
            let ch_str = if ch_b == b' ' { String::new() } else { (ch_b as char).to_string() };
            cur = Some(Chain::new(ch_str, model_num, is_rna));
            cur_key = Some(key);
        }

        if !seen.insert((resi, ins)) {
            continue;
        }

        let x = match parse_f32_slice(&line[30..38]) { Some(v) => v, None => continue };
        let y = match parse_f32_slice(&line[38..46]) { Some(v) => v, None => continue };
        let z = match parse_f32_slice(&line[46..54]) { Some(v) => v, None => continue };

        if let Some(c) = cur.as_mut() {
            c.push(x, y, z, resi, ins, to_resn3(resn_str), seq_ch);
        }
    }

    if let Some(c) = cur.take() {
        if c.n > 0 {
            if opts.ter >= 2 && !chains.is_empty() {
                // already have first chain
            } else {
                chains.push(c);
            }
        }
    }

    Ok(Structure { chains, is_cif: false })
}

fn cif_split_tokens(line: &[u8]) -> Vec<&str> {
    let s = match std::str::from_utf8(line) {
        Ok(v) => v,
        Err(_) => return Vec::new(),
    };
    let bytes = s.as_bytes();
    let n = bytes.len();
    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        while i < n && (bytes[i] == b' ' || bytes[i] == b'\t') {
            i += 1;
        }
        if i >= n { break; }
        if bytes[i] == b'\'' || bytes[i] == b'"' {
            let q = bytes[i];
            i += 1;
            let st = i;
            while i < n {
                if bytes[i] == q && (i + 1 == n || bytes[i + 1] == b' ' || bytes[i + 1] == b'\t') {
                    break;
                }
                i += 1;
            }
            out.push(&s[st..i]);
            if i < n { i += 1; }
        } else {
            let st = i;
            while i < n && bytes[i] != b' ' && bytes[i] != b'\t' {
                i += 1;
            }
            out.push(&s[st..i]);
        }
    }
    out
}

fn parse_cif(lines: &[&[u8]], opts: &ParseOpts) -> Result<Structure, String> {
    let mut col_group: Option<usize> = None;
    let mut col_atom: Option<usize> = None;
    let mut col_alt: Option<usize> = None;
    let mut col_comp: Option<usize> = None;
    let mut col_asym: Option<usize> = None;
    let mut col_auth_asym: Option<usize> = None;
    let mut col_seq: Option<usize> = None;
    let mut col_auth_seq: Option<usize> = None;
    let mut col_ins: Option<usize> = None;
    let mut col_x: Option<usize> = None;
    let mut col_y: Option<usize> = None;
    let mut col_z: Option<usize> = None;
    let mut col_model: Option<usize> = None;

    let mut in_atom_site = false;
    let mut col_idx = 0usize;
    let mut chains: Vec<Chain> = Vec::new();
    let mut cur: Option<Chain> = None;
    let mut cur_key: Option<(i32, String)> = None;
    let mut seen: HashSet<(i32, u8)> = HashSet::new();
    let mut first_model: Option<i32> = None;

    for &line in lines {
        let t = trim_str(line);
        if t.is_empty() { continue; }
        if t.starts_with("_atom_site.") {
            in_atom_site = true;
            match t {
                "_atom_site.group_PDB" => col_group = Some(col_idx),
                "_atom_site.label_atom_id" => col_atom = Some(col_idx),
                "_atom_site.auth_atom_id" if col_atom.is_none() => col_atom = Some(col_idx),
                "_atom_site.label_alt_id" => col_alt = Some(col_idx),
                "_atom_site.label_comp_id" => col_comp = Some(col_idx),
                "_atom_site.auth_comp_id" if col_comp.is_none() => col_comp = Some(col_idx),
                "_atom_site.label_asym_id" => col_asym = Some(col_idx),
                "_atom_site.auth_asym_id" => col_auth_asym = Some(col_idx),
                "_atom_site.label_seq_id" => col_seq = Some(col_idx),
                "_atom_site.auth_seq_id" => col_auth_seq = Some(col_idx),
                "_atom_site.pdbx_PDB_ins_code" => col_ins = Some(col_idx),
                "_atom_site.Cartn_x" => col_x = Some(col_idx),
                "_atom_site.Cartn_y" => col_y = Some(col_idx),
                "_atom_site.Cartn_z" => col_z = Some(col_idx),
                "_atom_site.pdbx_PDB_model_num" => col_model = Some(col_idx),
                _ => {}
            }
            col_idx += 1;
            continue;
        }
        if !in_atom_site {
            continue;
        }
        if t.starts_with('#') || t.starts_with("loop_") || t.starts_with('_') {
            if !chains.is_empty() || cur.as_ref().map(|c| c.n > 0).unwrap_or(false) {
                break;
            }
            in_atom_site = false;
            col_idx = 0;
            continue;
        }
        if !t.starts_with("ATOM") && !t.starts_with("HETATM") {
            continue;
        }
        let toks = cif_split_tokens(line);
        let grp = col_group.and_then(|c| toks.get(c)).copied().unwrap_or("ATOM");
        let is_het = grp == "HETATM";
        if grp != "ATOM" && !is_het {
            continue;
        }
        let resn_str = col_comp.and_then(|c| toks.get(c)).copied().unwrap_or("");
        if is_het {
            if opts.het == 0 { continue; }
            if opts.het == 2 && resn_str != "MSE" { continue; }
        }
        let atom_str = col_atom.and_then(|c| toks.get(c)).copied().unwrap_or("");
        let (is_rna, seq_ch) = match want_atom(atom_str, resn_str, opts) {
            Some(v) => v,
            None => continue,
        };
        let alt = col_alt.and_then(|c| toks.get(c)).copied().unwrap_or(".");
        if alt != "." && alt != "?" && alt != "A" && alt != "1" {
            continue;
        }
        let model_num = col_model
            .and_then(|c| toks.get(c))
            .and_then(|s| s.parse::<i32>().ok())
            .unwrap_or(1);
        if let Some(fm) = first_model {
            if opts.ter >= 1 && model_num != fm {
                break;
            }
        } else {
            first_model = Some(model_num);
        }
        let ch_col = col_auth_asym.or(col_asym);
        let ch_str = ch_col.and_then(|c| toks.get(c)).copied().unwrap_or("").to_string();
        let seq_col = col_auth_seq.or(col_seq);
        let resi = seq_col.and_then(|c| toks.get(c)).and_then(|s| s.parse::<i32>().ok()).unwrap_or(0);
        let ins_s = col_ins.and_then(|c| toks.get(c)).copied().unwrap_or("?");
        let ins = if ins_s == "?" || ins_s == "." || ins_s.is_empty() { b' ' } else { ins_s.as_bytes()[0] };

        let key = (model_num, ch_str.clone());
        if cur_key.as_ref() != Some(&key) {
            if let Some(c) = cur.take() {
                if c.n > 0 {
                    chains.push(c);
                    if opts.ter >= 2 {
                        break;
                    }
                }
            }
            seen.clear();
            cur = Some(Chain::new(ch_str, model_num, is_rna));
            cur_key = Some(key);
        }
        if !seen.insert((resi, ins)) {
            continue;
        }
        let x = match col_x.and_then(|c| toks.get(c)).and_then(|s| s.parse::<f32>().ok()) { Some(v) => v, None => continue };
        let y = match col_y.and_then(|c| toks.get(c)).and_then(|s| s.parse::<f32>().ok()) { Some(v) => v, None => continue };
        let z = match col_z.and_then(|c| toks.get(c)).and_then(|s| s.parse::<f32>().ok()) { Some(v) => v, None => continue };
        if let Some(c) = cur.as_mut() {
            c.push(x, y, z, resi, ins, to_resn3(resn_str), seq_ch);
        }
    }

    if let Some(c) = cur.take() {
        if c.n > 0 && (opts.ter < 2 || chains.is_empty()) {
            chains.push(c);
        }
    }
    Ok(Structure { chains, is_cif: true })
}

/// Read a FASTA alignment file (`-i` / `-I`, two aligned sequences) into an `invmap[1..=n2]`.
pub fn read_user_alignment_invmap(path: &str, n1: usize, n2: usize) -> Result<Vec<i32>, String> {
    let raw = read_maybe_gz(path)?;
    let text = String::from_utf8_lossy(&raw);
    let mut seqs: Vec<Vec<u8>> = Vec::new();
    for line in text.lines() {
        let t = line.trim();
        if t.starts_with('>') {
            seqs.push(Vec::new());
            if seqs.len() > 2 { break; }
        } else if let Some(cur) = seqs.last_mut() {
            cur.extend_from_slice(t.as_bytes());
        }
    }
    if seqs.len() < 2 {
        return Err(format!("FASTA alignment file '{}' must contain two sequences", path));
    }
    let s1 = &seqs[0];
    let s2 = &seqs[1];
    let len = s1.len().min(s2.len());
    let mut invmap = vec![-1i32; n2 + 1];
    let mut i1 = 0usize;
    let mut i2 = 0usize;
    for k in 0..len {
        let a = s1[k];
        let b = s2[k];
        if a != b'-' && a != b'*' { i1 += 1; }
        if b != b'-' && b != b'*' { i2 += 1; }
        if a != b'-' && a != b'*' && b != b'-' && b != b'*' && i1 <= n1 && i2 <= n2 {
            invmap[i2] = i1 as i32;
        }
    }
    Ok(invmap)
}
