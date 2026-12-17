//! Native Rust PDB / .pdb.gz / mmCIF / .cif.gz parser matching
//! `alphasurf.io.atoms.load_structure` (biotite) atom order, filtering,
//! altloc="first", blank-element guessing, float32->float64 coordinates,
//! Bondi/Rowland-Taylor vdW radii, and residue segmentation.

use crate::ccd_aa::is_ccd_amino_acid;
use anyhow::{bail, Context, Result};
use flate2::read::GzDecoder;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

pub const DEFAULT_PROBE_RADIUS: f64 = 1.4;

/// Bondi (1964) + Rowland-Taylor (1996) van der Waals radii matching `alphasurf.io.atoms.VDW_RADII`.
#[inline]
pub fn vdw_radius(elem: &str) -> f64 {
    match elem {
        "H" => 1.20,
        "C" => 1.70,
        "N" => 1.55,
        "O" => 1.52,
        "S" => 1.80,
        "P" => 1.80,
        "SE" => 1.90,
        "F" => 1.47,
        "CL" => 1.75,
        "BR" => 1.85,
        "I" => 1.98,
        "FE" => 1.80,
        "ZN" => 1.39,
        "MG" => 1.73,
        "CA" => 1.95,
        "MN" => 1.80,
        "CU" => 1.40,
        "NA" => 2.27,
        "K" => 2.75,
        "CO" => 1.80,
        "NI" => 1.63,
        "MO" => 2.10,
        "W" => 2.10,
        "CD" => 1.58,
        "HG" => 1.55,
        _ => 1.70,
    }
}

/// Element class index matching `alphasurf.surface.features._ELEMENTS = ("C","N","O","S","P")`,
/// plus 5 = other.
#[inline]
pub fn elem_class(elem: &str) -> u8 {
    match elem {
        "C" => 0,
        "N" => 1,
        "O" => 2,
        "S" => 3,
        "P" => 4,
        _ => 5,
    }
}

/// Kyte-Doolittle hydropathy / 4.5 matching `alphasurf.surface.features._HYDROPATHY`.
#[inline]
pub fn residue_hydropathy(res_name: &str) -> f64 {
    let raw = match res_name {
        "ALA" => 1.8,
        "ARG" => -4.5,
        "ASN" => -3.5,
        "ASP" => -3.5,
        "CYS" => 2.5,
        "GLN" => -3.5,
        "GLU" => -3.5,
        "GLY" => -0.4,
        "HIS" => -3.2,
        "ILE" => 4.5,
        "LEU" => 3.8,
        "LYS" => -3.9,
        "MET" => 1.9,
        "PHE" => 2.8,
        "PRO" => -1.6,
        "SER" => -0.8,
        "THR" => -0.7,
        "TRP" => -0.9,
        "TYR" => -1.3,
        "VAL" => 4.2,
        _ => 0.0,
    };
    raw / 4.5
}

/// Formal-charge proxy matching `alphasurf.surface.features.chemical_features`.
#[inline]
pub fn residue_charge(res_name: &str) -> f64 {
    match res_name {
        "ARG" | "LYS" | "HIS" => 1.0,
        "ASP" | "GLU" => -1.0,
        _ => 0.0,
    }
}

/// One-letter AA code matching `alphasurf.runtime.alphasurf._ONE_LETTER`.
#[inline]
pub fn residue_one_letter(res_name: &str) -> char {
    match res_name {
        "ALA" => 'A',
        "ARG" => 'R',
        "ASN" => 'N',
        "ASP" => 'D',
        "CYS" => 'C',
        "GLN" => 'Q',
        "GLU" => 'E',
        "GLY" => 'G',
        "HIS" => 'H',
        "ILE" => 'I',
        "LEU" => 'L',
        "LYS" => 'K',
        "MET" => 'M',
        "PHE" => 'F',
        "PRO" => 'P',
        "SER" => 'S',
        "THR" => 'T',
        "TRP" => 'W',
        "TYR" => 'Y',
        "VAL" => 'V',
        _ => 'X',
    }
}

/// Periodic table abbreviations used by biotite `_guess_element`.
const PERIODIC_ELEMENTS: &[&str] = &[
    "H", "HE", "LI", "BE", "B", "C", "N", "O", "F", "NE", "NA", "MG", "AL", "SI", "P", "S", "CL",
    "AR", "K", "CA", "SC", "TI", "V", "CR", "MN", "FE", "CO", "NI", "CU", "ZN", "GA", "GE", "AS",
    "SE", "BR", "KR", "RB", "SR", "Y", "ZR", "NB", "MO", "TC", "RU", "RH", "PD", "AG", "CD", "IN",
    "SN", "SB", "TE", "I", "XE", "CS", "BA", "LA", "CE", "PR", "ND", "PM", "SM", "EU", "GD", "TB",
    "DY", "HO", "ER", "TM", "YB", "LU", "HF", "TA", "W", "RE", "OS", "IR", "PT", "AU", "HG", "TL",
    "PB", "BI", "PO", "AT", "RN", "FR", "RA", "AC", "TH", "PA", "U", "NP", "PU", "AM", "CM", "BK",
    "CF", "ES", "FM", "MD", "NO", "LR", "RF", "DB", "SG", "BH", "HS", "MT", "DS", "RG", "CN", "NH",
    "FL", "MC", "LV", "TS", "OG",
];

fn guess_element(atom_name: &str) -> String {
    let elem: String = atom_name
        .chars()
        .filter(|c| !c.is_ascii_digit())
        .map(|c| c.to_ascii_uppercase())
        .collect();
    if elem.is_empty() {
        return String::new();
    }
    let first = elem.as_bytes()[0];
    if matches!(first, b'C' | b'N' | b'O' | b'S' | b'H') {
        return (first as char).to_string();
    }
    if elem.len() >= 2 {
        let two = &elem[..2];
        if PERIODIC_ELEMENTS.contains(&two) {
            return two.to_string();
        }
    }
    let one = &elem[..1];
    if PERIODIC_ELEMENTS.contains(&one) {
        return one.to_string();
    }
    String::new()
}

#[derive(Debug, Clone)]
pub struct Atoms {
    /// Atom coordinates `[n_atoms * 3]` (x, y, z) as f64 (upcast from f32 matching biotite).
    pub coords: Vec<f64>,
    /// Van der Waals radii `[n_atoms]` (f64).
    pub radii: Vec<f64>,
    /// Element class index `[n_atoms]` (0=C, 1=N, 2=O, 3=S, 4=P, 5=other).
    pub elem_classes: Vec<u8>,
    /// Contiguous 0-based residue index per atom `[n_atoms]`.
    pub residue_index: Vec<i32>,
    /// Per-residue metadata (length = `n_residues`).
    pub residue_names: Vec<String>,
    pub chain_ids: Vec<String>,
    pub residue_ids: Vec<i32>,
    /// Mean B-factor / pLDDT per residue (for optional `--min-plddt` masking).
    pub residue_plddt: Vec<f32>,
    /// Chain-joined one-letter sequence matching `alphasurf.runtime.alphasurf._residue_inputs`.
    pub sequence: String,
    /// Structure identifier (filename stem).
    pub name: String,
}

impl Atoms {
    #[inline]
    pub fn n_atoms(&self) -> usize {
        self.radii.len()
    }

    #[inline]
    pub fn n_residues(&self) -> usize {
        self.residue_names.len()
    }

    pub fn sas_radii(&self, probe_radius: f64) -> Vec<f64> {
        self.radii.iter().map(|&r| r + probe_radius).collect()
    }
}

#[derive(Debug, Clone)]
struct RawAtom {
    x: f32,
    y: f32,
    z: f32,
    bfactor: f32,
    res_id: i32,
    chain_id: String,
    ins_code: String,
    res_name: String,
    altloc: char,
    element: String,
}

#[derive(Debug, Clone, Copy)]
pub struct LoadOptions {
    pub model: i32,
    pub include_hydrogen: bool,
    pub include_hetero: bool,
}

impl Default for LoadOptions {
    fn default() -> Self {
        Self {
            model: 1,
            include_hydrogen: false,
            include_hetero: false,
        }
    }
}

pub fn structure_id_from_path(path: &Path) -> String {
    let fname = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("unknown");
    let stripped = fname.strip_suffix(".gz").unwrap_or(fname);
    for ext in [".pdb", ".cif", ".mmcif", ".ent", ".PDB", ".CIF", ".MMCIF"] {
        if let Some(stem) = stripped.strip_suffix(ext) {
            return stem.to_string();
        }
    }
    path.file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("unknown")
        .to_string()
}

pub fn load_structure(path: &Path, opts: LoadOptions) -> Result<Atoms> {
    if opts.model <= 0 {
        bail!("Model index must be >= 1, got {}", opts.model);
    }
    let file = File::open(path)
        .with_context(|| format!("failed to open structure file {}", path.display()))?;
    let is_gz = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.eq_ignore_ascii_case("gz"))
        .unwrap_or(false);

    let mut content = String::new();
    if is_gz {
        let mut dec = GzDecoder::new(BufReader::new(file));
        dec.read_to_string(&mut content)
            .with_context(|| format!("failed to decompress {}", path.display()))?;
    } else {
        let mut rdr = BufReader::new(file);
        rdr.read_to_string(&mut content)
            .with_context(|| format!("failed to read {}", path.display()))?;
    }

    let name = structure_id_from_path(path);
    let lower_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let is_cif = lower_name.ends_with(".cif")
        || lower_name.ends_with(".mmcif")
        || lower_name.ends_with(".cif.gz")
        || lower_name.ends_with(".mmcif.gz")
        || content.trim_start().starts_with("data_");

    let raw = if is_cif {
        parse_mmcif(&content, opts.model)?
    } else {
        parse_pdb(&content, opts.model)?
    };

    finalize_atoms(raw, name, opts)
}

fn parse_pdb(content: &str, target_model: i32) -> Result<Vec<RawAtom>> {
    let mut raw = Vec::with_capacity(4096);
    let mut current_model = 0i32;
    let mut seen_model_record = false;
    let mut in_target_model = true;

    for line in content.lines() {
        let b = line.as_bytes();
        if b.len() < 4 {
            continue;
        }
        if b.starts_with(b"MODEL ") || line.trim() == "MODEL" {
            seen_model_record = true;
            current_model += 1;
            in_target_model = current_model == target_model;
            continue;
        }
        if b.starts_with(b"ENDMDL") {
            if seen_model_record && current_model == target_model {
                break;
            }
            in_target_model = false;
            continue;
        }
        if !in_target_model {
            continue;
        }
        let is_atom = b.len() >= 54 && (b.starts_with(b"ATOM  ") || b.starts_with(b"HETATM"));
        if !is_atom {
            continue;
        }
        let slice = |s: usize, e: usize| -> &str {
            if s >= line.len() {
                ""
            } else {
                &line[s..e.min(line.len())]
            }
        };

        let atom_name = slice(12, 16).trim();
        let altloc = slice(16, 17).chars().next().unwrap_or(' ');
        let res_name = slice(17, 20).trim().to_ascii_uppercase();
        let chain_id = slice(21, 22).trim().to_string();
        let res_id: i32 = slice(22, 26)
            .trim()
            .parse()
            .with_context(|| format!("invalid PDB res_id in line: {line}"))?;
        let ins_code = slice(26, 27).trim().to_string();
        let x: f32 = slice(30, 38)
            .trim()
            .parse()
            .with_context(|| format!("invalid PDB x coord in line: {line}"))?;
        let y: f32 = slice(38, 46)
            .trim()
            .parse()
            .with_context(|| format!("invalid PDB y coord in line: {line}"))?;
        let z: f32 = slice(46, 54)
            .trim()
            .parse()
            .with_context(|| format!("invalid PDB z coord in line: {line}"))?;
        let bfactor: f32 = slice(60, 66).trim().parse().unwrap_or(f32::NAN);

        let elem_raw = slice(76, 78).trim();
        let element = if elem_raw.is_empty() {
            guess_element(atom_name)
        } else {
            elem_raw.to_ascii_uppercase()
        };

        raw.push(RawAtom {
            x,
            y,
            z,
            bfactor,
            res_id,
            chain_id,
            ins_code,
            res_name,
            altloc,
            element,
        });
    }

    if seen_model_record && current_model < target_model {
        bail!(
            "PDB has {current_model} models, requested model {target_model}"
        );
    }
    if !seen_model_record && target_model > 1 {
        bail!("PDB has 1 model, requested model {target_model}");
    }
    Ok(raw)
}

/// Tokenize one mmCIF data line (handles single/double-quoted tokens).
fn tokenize_cif_line<'a>(line: &'a str, out: &mut Vec<&'a str>) {
    out.clear();
    let bytes = line.as_bytes();
    let n = bytes.len();
    let mut i = 0;
    while i < n {
        while i < n && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= n || bytes[i] == b'#' {
            break;
        }
        if bytes[i] == b'\'' || bytes[i] == b'"' {
            let q = bytes[i];
            i += 1;
            let start = i;
            while i < n {
                if bytes[i] == q && (i + 1 == n || bytes[i + 1].is_ascii_whitespace()) {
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
            while i < n && !bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            out.push(&line[start..i]);
        }
    }
}

fn parse_mmcif(content: &str, target_model: i32) -> Result<Vec<RawAtom>> {
    let lines: Vec<&str> = content.lines().collect();
    let mut i = 0;
    let n = lines.len();

    while i < n {
        let trimmed = lines[i].trim();
        if trimmed == "loop_" {
            i += 1;
            let mut cols: Vec<&str> = Vec::new();
            while i < n {
                let t = lines[i].trim();
                if t.starts_with('_') {
                    cols.push(t);
                    i += 1;
                } else {
                    break;
                }
            }
            let is_atom_site = cols.first().map(|c| c.starts_with("_atom_site.")).unwrap_or(false);
            if !is_atom_site {
                continue;
            }

            let find_col = |name: &str| cols.iter().position(|&c| c == name);
            let idx_group = find_col("_atom_site.group_PDB");
            let idx_elem = find_col("_atom_site.type_symbol");
            let idx_atom_name = find_col("_atom_site.auth_atom_id")
                .or_else(|| find_col("_atom_site.label_atom_id"));
            let idx_altloc = find_col("_atom_site.label_alt_id");
            // biotite default use_author_fields=True
            let idx_res_name = find_col("_atom_site.auth_comp_id")
                .or_else(|| find_col("_atom_site.label_comp_id"));
            let idx_chain = find_col("_atom_site.auth_asym_id")
                .or_else(|| find_col("_atom_site.label_asym_id"));
            let idx_res_id = find_col("_atom_site.auth_seq_id")
                .or_else(|| find_col("_atom_site.label_seq_id"));
            let idx_ins = find_col("_atom_site.pdbx_PDB_ins_code");
            let idx_x = find_col("_atom_site.Cartn_x");
            let idx_y = find_col("_atom_site.Cartn_y");
            let idx_z = find_col("_atom_site.Cartn_z");
            let idx_b = find_col("_atom_site.B_iso_or_equiv");
            let idx_model = find_col("_atom_site.pdbx_PDB_model_num");

            let (ix, iy, iz) = match (idx_x, idx_y, idx_z) {
                (Some(a), Some(b), Some(c)) => (a, b, c),
                _ => bail!("mmCIF _atom_site missing Cartn_x/y/z"),
            };

            let ncols = cols.len();
            let mut raw = Vec::with_capacity(4096);
            let mut tokens: Vec<&str> = Vec::with_capacity(ncols + 4);
            let mut row_buf: Vec<&str> = Vec::with_capacity(ncols);
            let mut first_model_num: Option<i32> = None;
            let mut model_ordinal = 0i32;
            let mut last_model_num: Option<i32> = None;

            while i < n {
                let t = lines[i].trim();
                if t.is_empty() || t.starts_with('#') {
                    i += 1;
                    continue;
                }
                if t == "loop_"
                    || t.starts_with('_')
                    || t.starts_with("data_")
                    || t.starts_with("save_")
                    || t == "stop_"
                {
                    break;
                }
                tokenize_cif_line(t, &mut tokens);
                i += 1;
                if tokens.is_empty() {
                    continue;
                }
                row_buf.extend_from_slice(&tokens);
                while row_buf.len() < ncols && i < n {
                    let t2 = lines[i].trim();
                    if t2.is_empty() || t2.starts_with('#') {
                        i += 1;
                        continue;
                    }
                    if t2 == "loop_" || t2.starts_with('_') || t2.starts_with("data_") {
                        break;
                    }
                    tokenize_cif_line(t2, &mut tokens);
                    row_buf.extend_from_slice(&tokens);
                    i += 1;
                }
                if row_buf.len() < ncols {
                    row_buf.clear();
                    break;
                }

                // Track model number (biotite indexes models 1..M in order of appearance)
                if let Some(im) = idx_model {
                    let mnum: i32 = row_buf[im].parse().unwrap_or(1);
                    if last_model_num != Some(mnum) {
                        model_ordinal += 1;
                        last_model_num = Some(mnum);
                        if first_model_num.is_none() {
                            first_model_num = Some(mnum);
                        }
                    }
                    if model_ordinal != target_model {
                        row_buf.clear();
                        continue;
                    }
                } else if target_model != 1 {
                    row_buf.clear();
                    continue;
                }

                if let Some(ig) = idx_group {
                    let grp = row_buf[ig];
                    if grp != "ATOM" && grp != "HETATM" {
                        row_buf.clear();
                        continue;
                    }
                }

                let x: f32 = row_buf[ix].parse().unwrap_or(f32::NAN);
                let y: f32 = row_buf[iy].parse().unwrap_or(f32::NAN);
                let z: f32 = row_buf[iz].parse().unwrap_or(f32::NAN);
                if !x.is_finite() || !y.is_finite() || !z.is_finite() {
                    row_buf.clear();
                    continue;
                }
                let bfactor: f32 = idx_b
                    .and_then(|ib| row_buf[ib].parse().ok())
                    .unwrap_or(f32::NAN);
                let res_id: i32 = idx_res_id
                    .and_then(|ir| row_buf[ir].parse().ok())
                    .unwrap_or(0);
                let chain_id = idx_chain
                    .map(|ic| {
                        let s = row_buf[ic];
                        if s == "." || s == "?" { "" } else { s }
                    })
                    .unwrap_or("")
                    .to_string();
                let ins_code = idx_ins
                    .map(|ii| {
                        let s = row_buf[ii];
                        if s == "." || s == "?" { "" } else { s }
                    })
                    .unwrap_or("")
                    .to_string();
                let res_name = idx_res_name
                    .map(|irn| row_buf[irn].to_ascii_uppercase())
                    .unwrap_or_default();
                let altloc = idx_altloc
                    .and_then(|ia| row_buf[ia].chars().next())
                    .unwrap_or('.');
                let elem_raw = idx_elem
                    .map(|ie| {
                        let s = row_buf[ie];
                        if s == "." || s == "?" { "" } else { s }
                    })
                    .unwrap_or("");
                let element = if elem_raw.is_empty() {
                    let an = idx_atom_name.map(|ia| row_buf[ia]).unwrap_or("");
                    guess_element(an)
                } else {
                    elem_raw.to_ascii_uppercase()
                };

                raw.push(RawAtom {
                    x,
                    y,
                    z,
                    bfactor,
                    res_id,
                    chain_id,
                    ins_code,
                    res_name,
                    altloc,
                    element,
                });
                row_buf.clear();
            }
            return Ok(raw);
        }
        i += 1;
    }

    bail!("no _atom_site loop found in mmCIF")
}

/// Apply biotite's exact `filter_first_altloc`, `filter_amino_acids`, `element != "H"`,
/// and `get_residue_starts` segmentation.
fn finalize_atoms(raw: Vec<RawAtom>, name: String, opts: LoadOptions) -> Result<Atoms> {
    let n_raw = raw.len();
    if n_raw == 0 {
        bail!("no atoms parsed from structure {name}");
    }

    // 1. Find raw residue starts on (chain_id, res_id, ins_code) matching biotite `get_residue_starts`.
    let mut raw_starts = Vec::with_capacity(n_raw / 7 + 2);
    raw_starts.push(0usize);
    for idx in 1..n_raw {
        let prev = &raw[idx - 1];
        let curr = &raw[idx];
        if curr.chain_id != prev.chain_id
            || curr.res_id != prev.res_id
            || curr.ins_code != prev.ins_code
        {
            raw_starts.push(idx);
        }
    }
    raw_starts.push(n_raw);

    // 2. Apply biotite `filter_first_altloc` per residue, then amino-acid & hydrogen filters.
    let mut keep_indices = Vec::with_capacity(n_raw);
    for w in raw_starts.windows(2) {
        let (start, stop) = (w[0], w[1]);
        let first_alpha = raw[start..stop]
            .iter()
            .find(|a| a.altloc.is_ascii_alphabetic())
            .map(|a| a.altloc);
        for idx in start..stop {
            let a = &raw[idx];
            let alt_ok = matches!(a.altloc, '.' | '?' | ' ' | '\0')
                || first_alpha.map(|f| a.altloc == f).unwrap_or(false);
            if !alt_ok {
                continue;
            }
            if !opts.include_hetero && !is_ccd_amino_acid(&a.res_name) {
                continue;
            }
            if !opts.include_hydrogen && a.element == "H" {
                continue;
            }
            keep_indices.push(idx);
        }
    }

    if keep_indices.is_empty() {
        bail!("no atoms left after filtering: {name}");
    }

    // 3. Recompute contiguous residue starts on the filtered atom array (exact biotite behavior).
    let n_atoms = keep_indices.len();
    let mut coords = Vec::with_capacity(n_atoms * 3);
    let mut radii = Vec::with_capacity(n_atoms);
    let mut elem_classes = Vec::with_capacity(n_atoms);
    let mut residue_index = Vec::with_capacity(n_atoms);
    let mut residue_names: Vec<String> = Vec::new();
    let mut chain_ids: Vec<String> = Vec::new();
    let mut residue_ids: Vec<i32> = Vec::new();
    let mut res_bf_sum: Vec<f64> = Vec::new();
    let mut res_bf_cnt: Vec<u32> = Vec::new();

    let mut cur_res = -1i32;
    for (k, &ri) in keep_indices.iter().enumerate() {
        let a = &raw[ri];
        let new_res = if k == 0 {
            true
        } else {
            let p = &raw[keep_indices[k - 1]];
            a.chain_id != p.chain_id || a.res_id != p.res_id || a.ins_code != p.ins_code
        };
        if new_res {
            cur_res += 1;
            residue_names.push(a.res_name.clone());
            chain_ids.push(a.chain_id.clone());
            residue_ids.push(a.res_id);
            res_bf_sum.push(0.0);
            res_bf_cnt.push(0);
        }
        coords.push(a.x as f64);
        coords.push(a.y as f64);
        coords.push(a.z as f64);
        radii.push(vdw_radius(&a.element));
        elem_classes.push(elem_class(&a.element));
        residue_index.push(cur_res);
        if a.bfactor.is_finite() {
            let r = cur_res as usize;
            res_bf_sum[r] += a.bfactor as f64;
            res_bf_cnt[r] += 1;
        }
    }

    let residue_plddt: Vec<f32> = res_bf_sum
        .iter()
        .zip(res_bf_cnt.iter())
        .map(|(&s, &c)| if c > 0 { (s / c as f64) as f32 } else { f32::NAN })
        .collect();

    // Build chain-joined sequence matching `alphasurf.runtime.alphasurf._residue_inputs`.
    let mut unique_chains: Vec<&str> = Vec::new();
    for ch in &chain_ids {
        if !unique_chains.contains(&ch.as_str()) {
            unique_chains.push(ch.as_str());
        }
    }
    let mut seq_parts: Vec<String> = Vec::with_capacity(unique_chains.len());
    for ch in unique_chains {
        let mut s = String::new();
        for (cid, rname) in chain_ids.iter().zip(residue_names.iter()) {
            if cid == ch {
                s.push(residue_one_letter(rname));
            }
        }
        seq_parts.push(s);
    }
    let sequence = seq_parts.join("|");

    Ok(Atoms {
        coords,
        radii,
        elem_classes,
        residue_index,
        residue_names,
        chain_ids,
        residue_ids,
        residue_plddt,
        sequence,
        name,
    })
}
