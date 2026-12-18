use std::fs;
use std::path::Path;

#[derive(Clone, Debug)]
pub struct Atom {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub name: String,
    pub resname: String,
    pub chain: String,
    pub resid: i32,
    #[allow(dead_code)]
    pub element: String,
    pub vdw_radius: f64,
    pub chan_mask: u8,
}

#[derive(Clone, Debug)]
pub struct Protein {
    pub atoms: Vec<Atom>,
}

pub fn is_protein_resname(res: &str) -> bool {
    matches!(
        res,
        "ALA" | "ARG" | "ASN" | "ASP" | "CYS" | "GLN" | "GLU" | "GLY" | "HIS" | "ILE"
            | "LEU" | "LYS" | "MET" | "PHE" | "PRO" | "SER" | "THR" | "TRP" | "TYR" | "VAL"
            | "MSE" | "SEC" | "HID" | "HIE" | "HIP" | "HSD" | "HSE" | "HSP" | "CYX" | "CYM"
            | "ASH" | "GLH" | "LYN" | "LSN" | "AR0" | "MLZ" | "MLY"
    )
}

fn is_hydrogen(element: &str, atom_name: &str) -> bool {
    if element == "H" || element == "D" {
        return true;
    }
    if element.is_empty() {
        let b = atom_name.as_bytes();
        if !b.is_empty() && b[0] == b'H' {
            return true;
        }
        if b.len() >= 2 && b[0].is_ascii_digit() && b[1] == b'H' {
            return true;
        }
    }
    false
}

fn infer_element(raw_el: &str, atom_name: &str, resname: &str) -> String {
    let el = raw_el.trim().to_ascii_uppercase();
    if !el.is_empty() {
        return el;
    }
    if resname == "MSE" && atom_name == "SE" {
        return "SE".to_string();
    }
    for ch in atom_name.chars() {
        if ch.is_ascii_alphabetic() {
            return ch.to_ascii_uppercase().to_string();
        }
    }
    "C".to_string()
}

pub fn vdw_radius_for_element(el: &str) -> f64 {
    match el {
        "C" => 1.70,
        "N" => 1.55,
        "O" => 1.52,
        "S" => 1.80,
        "SE" => 1.90,
        "P" => 1.80,
        "H" => 1.10,
        "F" => 1.47,
        "CL" => 1.75,
        "BR" => 1.85,
        "I" => 1.98,
        "ZN" => 2.01,
        "MG" => 1.73,
        "CA" => 2.31,
        "FE" => 2.04,
        _ => 1.70,
    }
}

/// Exact 8-channel bitmask matching AllMetal3D 0.7.3 voxelizationNew.py
pub fn compute_channel_mask(resname: &str, name: &str, element: &str) -> u8 {
    let mut mask = 0u8;
    // ch 0: hydrophobic = element C
    if element == "C" {
        mask |= 1 << 0;
    }
    // ch 1: aromatic = resname HIS TRP TYR PHE and sidechain and not name CB and not hydrogen
    if matches!(resname, "HIS" | "TRP" | "TYR" | "PHE" | "HID" | "HIE" | "HIP" | "HSD" | "HSE" | "HSP")
        && !matches!(name, "N" | "CA" | "C" | "O" | "OXT" | "CB")
    {
        mask |= 1 << 1;
    }
    // ch 2: metalcoordination = (name ND1 NE2 SG OE1 OE2 OD2) or (protein and name O N)
    if matches!(name, "ND1" | "NE2" | "SG" | "OE1" | "OE2" | "OD2" | "O" | "N") {
        mask |= 1 << 2;
    }
    // ch 3: hbondacceptor = (resname ASP GLU HIS SER THR MSE CYS MET and name ND2 NE2 OE1 OE2 OD1 OD2 OG OG1 SE SG) or name O
    if name == "O"
        || (matches!(
            resname,
            "ASP" | "GLU" | "HIS" | "SER" | "THR" | "MSE" | "CYS" | "MET"
                | "HID" | "HIE" | "HIP" | "HSD" | "HSE" | "HSP" | "ASH" | "GLH" | "CYX" | "CYM"
        ) && matches!(
            name,
            "ND2" | "NE2" | "OE1" | "OE2" | "OD1" | "OD2" | "OG" | "OG1" | "SE" | "SG"
        ))
    {
        mask |= 1 << 3;
    }
    // ch 4: hbonddonor = (resname ASN GLN TRP MSE SER THR MET CYS and name ND2 NE2 NE1 SG SE OG OG1) or name N
    if name == "N"
        || (matches!(
            resname,
            "ASN" | "GLN" | "TRP" | "MSE" | "SER" | "THR" | "MET" | "CYS" | "CYX" | "CYM"
        ) && matches!(name, "ND2" | "NE2" | "NE1" | "SG" | "SE" | "OG" | "OG1"))
    {
        mask |= 1 << 4;
    }
    // ch 5: positive = resname LYS ARG HIS and name NZ NH1 NH2 ND1 NE2 NE
    if matches!(
        resname,
        "LYS" | "ARG" | "HIS" | "HID" | "HIE" | "HIP" | "HSD" | "HSE" | "HSP" | "LYN" | "LSN" | "AR0"
    ) && matches!(name, "NZ" | "NH1" | "NH2" | "ND1" | "NE2" | "NE")
    {
        mask |= 1 << 5;
    }
    // ch 6: negative = resname ASP GLU and name OD1 OD2 OE1 OE2
    if matches!(resname, "ASP" | "GLU" | "ASH" | "GLH")
        && matches!(name, "OD1" | "OD2" | "OE1" | "OE2")
    {
        mask |= 1 << 6;
    }
    // ch 7: occupancy = protein and not hydrogen (all filtered atoms)
    mask |= 1 << 7;
    mask
}

pub fn load_structure(path: &Path) -> Result<Protein, String> {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let content = fs::read_to_string(path)
        .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    if ext == "cif" || ext == "mmcif" {
        parse_mmcif(&content)
    } else {
        parse_pdb(&content)
    }
}

fn parse_pdb(content: &str) -> Result<Protein, String> {
    let mut atoms = Vec::with_capacity(2048);
    for line in content.lines() {
        if line.starts_with("ENDMDL") {
            break;
        }
        let is_atom = line.starts_with("ATOM  ");
        let is_het = line.starts_with("HETATM");
        if (!is_atom && !is_het) || line.len() < 54 {
            continue;
        }
        let altloc = line.as_bytes()[16] as char;
        if altloc != ' ' && altloc != 'A' && altloc != '1' {
            continue;
        }
        let resname = line[17..20].trim().to_ascii_uppercase();
        if !is_protein_resname(&resname) {
            continue;
        }
        let name = line[12..16].trim().to_ascii_uppercase();
        let chain = line[21..22].trim().to_string();
        let resid: i32 = line[22..26].trim().parse().unwrap_or(0);
        let x: f32 = line[30..38]
            .trim()
            .parse()
            .map_err(|_| format!("invalid x coord in line: {line}"))?;
        let y: f32 = line[38..46]
            .trim()
            .parse()
            .map_err(|_| format!("invalid y coord in line: {line}"))?;
        let z: f32 = line[46..54]
            .trim()
            .parse()
            .map_err(|_| format!("invalid z coord in line: {line}"))?;
        let raw_el = if line.len() >= 78 {
            &line[76..78]
        } else {
            ""
        };
        let element = infer_element(raw_el, &name, &resname);
        if is_hydrogen(&element, &name) {
            continue;
        }
        let vdw_radius = vdw_radius_for_element(&element);
        let chan_mask = compute_channel_mask(&resname, &name, &element);
        atoms.push(Atom {
            x,
            y,
            z,
            name,
            resname,
            chain,
            resid,
            element,
            vdw_radius,
            chan_mask,
        });
    }
    if atoms.is_empty() {
        return Err("no protein heavy atoms found in PDB".to_string());
    }
    Ok(Protein { atoms })
}

fn tokenize_cif_line(line: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let bytes = line.as_bytes();
    let n = bytes.len();
    let mut i = 0;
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

fn parse_mmcif(content: &str) -> Result<Protein, String> {
    let mut atoms = Vec::with_capacity(2048);
    let mut cols: Vec<String> = Vec::new();
    let mut in_atom_site = false;
    let mut first_model: Option<String> = None;

    for raw_line in content.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line == "loop_" {
            cols.clear();
            in_atom_site = false;
            continue;
        }
        if line.starts_with("_atom_site.") {
            cols.push(line.to_string());
            in_atom_site = true;
            continue;
        }
        if in_atom_site && line.starts_with('_') {
            in_atom_site = false;
            continue;
        }
        if !in_atom_site || cols.is_empty() {
            continue;
        }
        let toks = tokenize_cif_line(line);
        if toks.len() < cols.len() {
            in_atom_site = false;
            continue;
        }

        let idx = |name: &str| cols.iter().position(|c| c == name);
        let i_grp = idx("_atom_site.group_PDB");
        let i_atom = idx("_atom_site.auth_atom_id").or_else(|| idx("_atom_site.label_atom_id"));
        let i_res = idx("_atom_site.auth_comp_id").or_else(|| idx("_atom_site.label_comp_id"));
        let i_chain = idx("_atom_site.auth_asym_id").or_else(|| idx("_atom_site.label_asym_id"));
        let i_seq = idx("_atom_site.auth_seq_id").or_else(|| idx("_atom_site.label_seq_id"));
        let i_x = idx("_atom_site.Cartn_x");
        let i_y = idx("_atom_site.Cartn_y");
        let i_z = idx("_atom_site.Cartn_z");
        let i_el = idx("_atom_site.type_symbol");
        let i_alt = idx("_atom_site.label_alt_id");
        let i_mod = idx("_atom_site.pdbx_PDB_model_num");

        if let Some(im) = i_mod {
            let m = toks[im];
            if let Some(ref fm) = first_model {
                if m != fm {
                    break;
                }
            } else {
                first_model = Some(m.to_string());
            }
        }
        if let Some(ig) = i_grp {
            if toks[ig] != "ATOM" && toks[ig] != "HETATM" {
                continue;
            }
        }
        if let Some(ia) = i_alt {
            let alt = toks[ia];
            if alt != "." && alt != "?" && alt != "A" && alt != "1" {
                continue;
            }
        }
        let (Some(ia), Some(ir), Some(ix), Some(iy), Some(iz)) = (i_atom, i_res, i_x, i_y, i_z) else {
            continue;
        };
        let resname = toks[ir].to_ascii_uppercase();
        if !is_protein_resname(&resname) {
            continue;
        }
        let name = toks[ia].to_ascii_uppercase();
        let raw_el = i_el.map(|i| toks[i]).unwrap_or("");
        let element = infer_element(raw_el, &name, &resname);
        if is_hydrogen(&element, &name) {
            continue;
        }
        let x: f32 = toks[ix].parse().unwrap_or(0.0);
        let y: f32 = toks[iy].parse().unwrap_or(0.0);
        let z: f32 = toks[iz].parse().unwrap_or(0.0);
        let chain = i_chain.map(|i| toks[i].to_string()).unwrap_or_default();
        let resid: i32 = i_seq.and_then(|i| toks[i].parse().ok()).unwrap_or(0);
        let vdw_radius = vdw_radius_for_element(&element);
        let chan_mask = compute_channel_mask(&resname, &name, &element);
        atoms.push(Atom {
            x,
            y,
            z,
            name,
            resname,
            chain,
            resid,
            element,
            vdw_radius,
            chan_mask,
        });
    }
    if atoms.is_empty() {
        return Err("no protein heavy atoms found in mmCIF".to_string());
    }
    Ok(Protein { atoms })
}

impl Protein {
    pub fn ca_coords(&self) -> Vec<[f32; 3]> {
        self.atoms
            .iter()
            .filter(|a| a.name == "CA")
            .map(|a| [a.x, a.y, a.z])
            .collect()
    }

    pub fn ca_coords_within_residues(&self, resids: &[i32], radius: f32) -> Vec<[f32; 3]> {
        let r2 = radius * radius;
        let targets: Vec<[f32; 3]> = self
            .atoms
            .iter()
            .filter(|a| resids.contains(&a.resid))
            .map(|a| [a.x, a.y, a.z])
            .collect();
        self.atoms
            .iter()
            .filter(|a| a.name == "CA")
            .filter(|a| {
                targets.iter().any(|t| {
                    let dx = a.x - t[0];
                    let dy = a.y - t[1];
                    let dz = a.z - t[2];
                    dx * dx + dy * dy + dz * dz <= r2
                })
            })
            .map(|a| [a.x, a.y, a.z])
            .collect()
    }
}
