//! Input parsers for .xyzr, .xyzrn, .pdb, .cif (plus .gz compressed variants).
//! Direct PDB/mmCIF inputs assign standard Connolly united-atom van der Waals
//! radii matching MSMS's pdb_to_xyzr convention.

use crate::gzip::read_file_maybe_gz;
use std::path::Path;

pub struct AtomSet {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub z: Vec<f64>,
    pub r: Vec<f64>,
    pub names: Vec<String>,
    pub has_names: bool,
    pub r_min: f64,
    pub r_max: f64,
}

impl AtomSet {
    pub fn len(&self) -> usize {
        self.x.len()
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum InputKind {
    Xyzr,
    Pdb,
    Cif,
}

fn detect_kind(path: &Path, text: &str) -> InputKind {
    let mut name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if name.ends_with(".gz") {
        name.truncate(name.len() - 3);
    }
    if name.ends_with(".pdb") || name.ends_with(".ent") {
        return InputKind::Pdb;
    }
    if name.ends_with(".cif") || name.ends_with(".mmcif") {
        return InputKind::Cif;
    }
    if name.ends_with(".xyzr") || name.ends_with(".xyzrn") {
        return InputKind::Xyzr;
    }
    for line in text.lines().take(50) {
        let t = line.trim_start();
        if t.starts_with("data_") || t.starts_with("_atom_site.") {
            return InputKind::Cif;
        }
        if t.starts_with("ATOM  ") || t.starts_with("HETATM") || t.starts_with("HEADER") {
            return InputKind::Pdb;
        }
    }
    InputKind::Xyzr
}

/// Connolly united-atom radius assignment matching standard MSMS pdb_to_xyzr.
pub fn connolly_united_radius(resname: &str, raw_aname: &str) -> f64 {
    let res = resname.trim();
    let mut aname = raw_aname.trim();

    // Hydrogens (including PDB names starting with digits like 1HB or 2HD1).
    let b = raw_aname.as_bytes();
    if b.len() >= 2
        && (b[0] == b' ' || b[0].is_ascii_digit())
        && (b[1] == b'H' || b[1] == b'h' || b[1] == b'D' || b[1] == b'd')
    {
        return 1.20;
    }
    if aname.starts_with('H') && !aname.starts_with("HG") && !aname.starts_with("HE") {
        return 1.20;
    }
    if aname == "H" || aname == "D" || aname.starts_with('D') && aname.len() <= 3 && !aname.starts_with("DU") {
        if aname == "H" || aname == "D" {
            return 1.20;
        }
    }
    // Strip leading digit if present for hydrogen check
    if aname.as_bytes().first().map(|c| c.is_ascii_digit()).unwrap_or(false) {
        let rest = &aname[1..];
        if rest.starts_with('H') || rest.starts_with('D') {
            return 1.20;
        }
    }
    let _ = aname;
    aname = raw_aname.trim();

    // Waters
    if matches!(res, "WAT" | "HOH" | "H2O" | "DOD" | "DIS") && aname.starts_with('O') {
        return 1.60;
    }
    if res == "CA" && aname == "CA" { return 1.97; }
    if res == "CD" && aname == "CD" { return 1.49; }
    if res == "ACE" && aname == "CA" { return 2.00; }

    // Mainchain atoms
    match aname {
        "N" => return 1.70,
        "CA" => return 2.00,
        "C" => return 1.74,
        "O" => return 1.40,
        "P" => return 1.80,
        "OXT" => return 1.40,
        _ => {}
    }

    // CB
    if aname == "CB" {
        return 2.00;
    }
    // CG
    if aname == "CG" {
        return match res {
            "ASN" | "ASP" | "ASX" | "HIS" | "HIP" | "HIE" | "HID" | "HISN" | "HISL"
            | "PHE" | "TRP" | "TYR" => 1.74,
            _ => 2.00,
        };
    }

    // Residue-specific sidechains
    match (res, aname) {
        ("ARG", "NE") => return 1.70,
        ("ARG", "CZ") => return 1.74,
        ("ARG", a) if a.starts_with("NH") => return 1.80,
        ("ASN", "OD1") | ("GLN", "OE1") => return 1.40,
        ("ASN", "ND2") | ("GLN", "NE2") => return 1.80,
        ("ASP", a) if a.starts_with("OD") => return 1.40,
        ("GLU", a) if a.starts_with("OE") => return 1.40,
        ("GLU" | "GLN" | "GLX", "CD") => return 1.74,
        ("CYS" | "CYX" | "CYM", "SG") => return 1.80,
        ("CYH", "SG") => return 1.85,
        ("HIS" | "HID" | "HIE" | "HIP" | "HISL", "CE1" | "CD2") => return 1.86,
        ("HIS" | "HIE" | "HISL", "ND1") => return 1.54,
        ("HID" | "HIP", "ND1") => return 1.70,
        ("HIS" | "HIE" | "HIP", "NE2") => return 1.70,
        ("HID" | "HISL", "NE2") => return 1.54,
        ("LYS", "NZ") => return 2.00,
        ("MET", "SD") => return 1.80,
        ("PHE", "CD1" | "CD2" | "CE1" | "CE2" | "CZ") => return 1.86,
        ("SER", "OG") | ("THR", "OG1") | ("TYR", "OH") => return 1.60,
        ("TRP", "CD1" | "CE3" | "CZ2" | "CZ3" | "CH2") => return 1.86,
        ("TRP", "CD2" | "CE2") => return 1.74,
        ("TRP", "NE1") => return 1.70,
        ("TYR", "CD1" | "CD2" | "CE1" | "CE2") => return 1.86,
        ("TYR", "CZ") => return 1.74,
        ("HEM", "FE") => return 1.30,
        _ => {}
    }

    // Metals & catch-alls
    match aname {
        "CU" | "ZN" => 1.40,
        "FE" => 1.24,
        "MG" => 1.60,
        "MN" => 1.24,
        "CO" => 1.25,
        "SE" => 2.15,
        _ if aname.starts_with('C') => 2.00,
        _ if aname.starts_with('N') => 1.70,
        _ if aname.starts_with('O') => 1.40,
        _ if aname.starts_with('S') || aname.starts_with('P') => 1.80,
        _ if aname.starts_with('H') => 1.20,
        _ => 1.70,
    }
}

pub fn load_atoms(path: &Path, noh: bool) -> Result<AtomSet, String> {
    let raw = read_file_maybe_gz(path)?;
    let text = String::from_utf8(raw)
        .map_err(|_| format!("input '{}' is not valid UTF-8", path.display()))?;
    let kind = detect_kind(path, &text);
    let mut x = Vec::new();
    let mut y = Vec::new();
    let mut z = Vec::new();
    let mut r = Vec::new();
    let mut names = Vec::new();
    let mut has_names = false;

    match kind {
        InputKind::Xyzr => {
            for (lno, line) in text.lines().enumerate() {
                let t = line.trim();
                if t.is_empty() || t.starts_with('#') {
                    continue;
                }
                let mut it = t.split_whitespace();
                let sx = it.next().ok_or_else(|| format!("malformed xyzr at line {}", lno + 1))?;
                let sy = it.next().ok_or_else(|| format!("malformed xyzr at line {}", lno + 1))?;
                let sz = it.next().ok_or_else(|| format!("malformed xyzr at line {}", lno + 1))?;
                let sr = it.next().ok_or_else(|| format!("malformed xyzr at line {}", lno + 1))?;
                let px: f64 = sx.parse().map_err(|_| format!("invalid x at line {}", lno + 1))?;
                let py: f64 = sy.parse().map_err(|_| format!("invalid y at line {}", lno + 1))?;
                let pz: f64 = sz.parse().map_err(|_| format!("invalid z at line {}", lno + 1))?;
                let pr: f64 = sr.parse().map_err(|_| format!("invalid radius at line {}", lno + 1))?;
                if !px.is_finite() || !py.is_finite() || !pz.is_finite() || !pr.is_finite() || pr <= 0.0 {
                    return Err(format!("invalid sphere coordinates/radius at line {}", lno + 1));
                }
                if noh && (pr - 1.2).abs() < 1e-4 {
                    continue;
                }
                let nm = it.next().unwrap_or("");
                if !nm.is_empty() {
                    has_names = true;
                }
                x.push(px);
                y.push(py);
                z.push(pz);
                r.push(pr);
                names.push(nm.to_string());
            }
        }
        InputKind::Pdb => {
            has_names = true;
            for line in text.lines() {
                if !(line.starts_with("ATOM  ") || line.starts_with("HETATM")) {
                    continue;
                }
                if line.len() < 54 {
                    continue;
                }
                let alt = line.as_bytes()[16];
                if alt != b' ' && alt != b'A' && alt != b'1' {
                    continue;
                }
                let px: f64 = match line[30..38].trim().parse() {
                    Ok(v) => v,
                    Err(_) => continue,
                };
                let py: f64 = match line[38..46].trim().parse() {
                    Ok(v) => v,
                    Err(_) => continue,
                };
                let pz: f64 = match line[46..54].trim().parse() {
                    Ok(v) => v,
                    Err(_) => continue,
                };
                let raw_aname = &line[12..16];
                let resname = line[17..20].trim();
                let resnum = line[22..26].trim();
                let pr = connolly_united_radius(resname, raw_aname);
                if noh && (pr - 1.2).abs() < 1e-4 {
                    continue;
                }
                x.push(px);
                y.push(py);
                z.push(pz);
                r.push(pr);
                names.push(format!("{}_{}_{}", raw_aname.trim(), resname, resnum));
            }
        }
        InputKind::Cif => {
            has_names = true;
            let mut cols: Vec<String> = Vec::new();
            let mut in_atom_loop = false;
            let mut idx_x = None;
            let mut idx_y = None;
            let mut idx_z = None;
            let mut idx_atom = None;
            let mut idx_comp = None;
            let mut idx_seq = None;
            let mut idx_alt = None;
            let mut idx_grp = None;

            for line in text.lines() {
                let t = line.trim();
                if t.is_empty() || t.starts_with('#') {
                    continue;
                }
                if t == "loop_" {
                    cols.clear();
                    in_atom_loop = false;
                    continue;
                }
                if t.starts_with("_atom_site.") {
                    in_atom_loop = true;
                    let col_idx = cols.len();
                    cols.push(t.to_string());
                    match t {
                        "_atom_site.Cartn_x" => idx_x = Some(col_idx),
                        "_atom_site.Cartn_y" => idx_y = Some(col_idx),
                        "_atom_site.Cartn_z" => idx_z = Some(col_idx),
                        "_atom_site.label_atom_id" => idx_atom = Some(col_idx),
                        "_atom_site.label_comp_id" => idx_comp = Some(col_idx),
                        "_atom_site.auth_seq_id" | "_atom_site.label_seq_id" => {
                            if idx_seq.is_none() { idx_seq = Some(col_idx); }
                        }
                        "_atom_site.label_alt_id" => idx_alt = Some(col_idx),
                        "_atom_site.group_PDB" => idx_grp = Some(col_idx),
                        _ => {}
                    }
                    continue;
                }
                if in_atom_loop {
                    if t.starts_with('_') || t.starts_with("data_") {
                        in_atom_loop = false;
                        continue;
                    }
                    let toks: Vec<&str> = t.split_whitespace().collect();
                    if toks.len() < cols.len() {
                        continue;
                    }
                    if let Some(ig) = idx_grp {
                        if toks[ig] != "ATOM" && toks[ig] != "HETATM" {
                            continue;
                        }
                    }
                    if let Some(ia) = idx_alt {
                        if toks[ia] != "." && toks[ia] != "?" && toks[ia] != "A" {
                            continue;
                        }
                    }
                    let (Some(ix), Some(iy), Some(iz)) = (idx_x, idx_y, idx_z) else {
                        continue;
                    };
                    let (Ok(px), Ok(py), Ok(pz)) = (
                        toks[ix].parse::<f64>(),
                        toks[iy].parse::<f64>(),
                        toks[iz].parse::<f64>(),
                    ) else {
                        continue;
                    };
                    let aname = idx_atom.map(|k| toks[k].trim_matches('"')).unwrap_or("C");
                    let comp = idx_comp.map(|k| toks[k]).unwrap_or("UNK");
                    let seq = idx_seq.map(|k| toks[k]).unwrap_or("0");
                    let pr = connolly_united_radius(comp, aname);
                    if noh && (pr - 1.2).abs() < 1e-4 {
                        continue;
                    }
                    x.push(px);
                    y.push(py);
                    z.push(pz);
                    r.push(pr);
                    names.push(format!("{}_{}_{}", aname, comp, seq));
                }
            }
        }
    }

    if x.is_empty() {
        return Err(format!("no valid spheres found in '{}'", path.display()));
    }
    let mut r_min = f64::INFINITY;
    let mut r_max = 0.0f64;
    for &ri in &r {
        if ri < r_min { r_min = ri; }
        if ri > r_max { r_max = ri; }
    }
    Ok(AtomSet { x, y, z, r, names, has_names, r_min, r_max })
}
