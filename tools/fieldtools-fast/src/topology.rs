use std::collections::HashMap;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct Topology {
    pub atom_names: Vec<String>,
    pub res_names: Vec<String>,
    pub res_ids: Vec<String>,
    pub charges: Vec<f64>,
}

#[derive(Debug, Clone)]
pub struct Target {
    pub name: String,
    pub atoms: Vec<usize>, // len 1 = point, len 2 = vector
    pub excluded_atoms: Vec<bool>,
}

#[derive(Debug, Clone)]
pub struct QmChargesData {
    /// Per-frame updates: frames[frame_idx] = Vec<(atom_idx, new_charge)>
    pub frame_updates: Vec<Vec<(usize, f64)>>,
}

impl Topology {
    pub fn n_atoms(&self) -> usize {
        self.atom_names.len()
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let content = fs::read_to_string(path)
            .map_err(|e| format!("Failed to read topology {}: {}", path.display(), e))?;
        if ext == "pqr" {
            Self::parse_pqr(&content)
        } else if ext == "pdb" || ext == "ent" {
            Self::parse_pdb(&content)
        } else if content.starts_with("%VERSION") || content.starts_with("%FLAG") || content.contains("%FLAG") {
            Self::parse_prmtop(&content)
        } else if content.lines().take(200).any(|l| l.starts_with("ATOM  ") || l.starts_with("HETATM")) {
            Self::parse_pdb(&content)
        } else {
            Self::parse_prmtop(&content)
        }
    }

    /// Parse Amber prmtop / parm7 topology file.
    /// Matches MDAnalysis TOPParser: charges parsed as f32 and divided by 18.2223_f32.
    /// Early-exits once all 5 required sections (POINTERS, ATOM_NAME, CHARGE,
    /// RESIDUE_LABEL, RESIDUE_POINTER) are read, skipping ~75% of bonded/LJ tables.
    pub fn parse_prmtop(content: &str) -> Result<Self, String> {
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum Sec {
            None,
            Pointers,
            AtomName,
            Charge,
            ResLabel,
            ResPtr,
        }

        let mut sec = Sec::None;
        let mut seen_mask: u8 = 0;
        let mut pointers: Vec<usize> = Vec::with_capacity(32);
        let mut atom_name_lines: Vec<&str> = Vec::new();
        let mut charges: Vec<f64> = Vec::new();
        let mut res_label_lines: Vec<&str> = Vec::new();
        let mut res_ptrs: Vec<usize> = Vec::new();

        for line in content.lines() {
            if let Some(rest) = line.strip_prefix("%FLAG") {
                if seen_mask == 0b1_1111 {
                    break;
                }
                sec = match rest.trim() {
                    "POINTERS" => {
                        seen_mask |= 1 << 0;
                        Sec::Pointers
                    }
                    "ATOM_NAME" => {
                        seen_mask |= 1 << 1;
                        Sec::AtomName
                    }
                    "CHARGE" => {
                        seen_mask |= 1 << 2;
                        if let Some(&n_atoms) = pointers.first() {
                            charges.reserve(n_atoms);
                        }
                        Sec::Charge
                    }
                    "RESIDUE_LABEL" => {
                        seen_mask |= 1 << 3;
                        Sec::ResLabel
                    }
                    "RESIDUE_POINTER" => {
                        seen_mask |= 1 << 4;
                        if let Some(&n_res) = pointers.get(11) {
                            res_ptrs.reserve(n_res + 1);
                        }
                        Sec::ResPtr
                    }
                    _ => Sec::None,
                };
                continue;
            }
            if sec == Sec::None
                || line.starts_with("%FORMAT")
                || line.starts_with("%VERSION")
                || line.starts_with("%COMMENT")
            {
                continue;
            }
            match sec {
                Sec::Pointers => {
                    for tok in line.split_whitespace() {
                        pointers.push(
                            tok.parse::<usize>()
                                .map_err(|_| format!("Invalid POINTERS value '{}'", tok))?,
                        );
                    }
                }
                Sec::AtomName => atom_name_lines.push(line),
                Sec::Charge => {
                    for tok in line.split_whitespace() {
                        let raw: f32 = tok
                            .parse()
                            .map_err(|e| format!("Invalid charge '{}': {}", tok, e))?;
                        charges.push((raw / 18.2223_f32) as f64);
                    }
                }
                Sec::ResLabel => res_label_lines.push(line),
                Sec::ResPtr => {
                    for tok in line.split_whitespace() {
                        let p: usize = tok
                            .parse()
                            .map_err(|e| format!("Invalid RESIDUE_POINTER '{}': {}", tok, e))?;
                        res_ptrs.push(p.saturating_sub(1));
                    }
                }
                Sec::None => {}
            }
        }

        if pointers.len() < 12 {
            return Err("Invalid Amber prmtop: POINTERS section missing or too short".to_string());
        }
        let n_atoms = pointers[0];
        let n_res = pointers[11];

        // Fixed-width 4-char fields (20a4) for ATOM_NAME
        let mut atom_names = Vec::with_capacity(n_atoms);
        for line in atom_name_lines {
            let bytes = line.as_bytes();
            let mut pos = 0;
            while pos < bytes.len() && atom_names.len() < n_atoms {
                let end = (pos + 4).min(bytes.len());
                let s = std::str::from_utf8(&bytes[pos..end])
                    .unwrap_or("")
                    .trim()
                    .to_string();
                atom_names.push(s);
                pos += 4;
            }
        }
        if atom_names.len() != n_atoms {
            return Err(format!(
                "ATOM_NAME count mismatch: expected {}, got {}",
                n_atoms,
                atom_names.len()
            ));
        }

        if charges.len() < n_atoms {
            return Err(format!(
                "CHARGE count mismatch: expected {}, got {}",
                n_atoms,
                charges.len()
            ));
        }
        charges.truncate(n_atoms);

        // Fixed-width 4-char fields (20a4) for RESIDUE_LABEL
        let mut res_labels = Vec::with_capacity(n_res);
        for line in res_label_lines {
            let bytes = line.as_bytes();
            let mut pos = 0;
            while pos < bytes.len() && res_labels.len() < n_res {
                let end = (pos + 4).min(bytes.len());
                let s = std::str::from_utf8(&bytes[pos..end])
                    .unwrap_or("")
                    .trim()
                    .to_string();
                res_labels.push(s);
                pos += 4;
            }
        }
        if res_labels.len() != n_res {
            return Err(format!(
                "RESIDUE_LABEL count mismatch: expected {}, got {}",
                n_res,
                res_labels.len()
            ));
        }

        if res_ptrs.len() < n_res {
            return Err(format!(
                "RESIDUE_POINTER count mismatch: expected {}, got {}",
                n_res,
                res_ptrs.len()
            ));
        }
        res_ptrs.truncate(n_res);
        res_ptrs.push(n_atoms);

        let mut res_names = vec![String::new(); n_atoms];
        let mut res_ids = vec![String::new(); n_atoms];
        for r in 0..n_res {
            let start = res_ptrs[r];
            let end = res_ptrs[r + 1].min(n_atoms);
            let rname = &res_labels[r];
            let rid = (r + 1).to_string();
            for a in start..end {
                res_names[a] = rname.clone();
                res_ids[a] = rid.clone();
            }
        }

        Ok(Topology {
            atom_names,
            res_names,
            res_ids,
            charges,
        })
    }

    /// Parse PQR file as topology (charges from column 9/8).
    pub fn parse_pqr(content: &str) -> Result<Self, String> {
        let mut atom_names = Vec::new();
        let mut res_names = Vec::new();
        let mut res_ids = Vec::new();
        let mut charges = Vec::new();
        for line in content.lines() {
            if !(line.starts_with("ATOM") || line.starts_with("HETATM")) {
                continue;
            }
            let toks: Vec<&str> = line.split_whitespace().collect();
            if toks.len() < 10 {
                continue;
            }
            // Standard PQR: ATOM serial name resname [chain] resid x y z charge radius
            let (name, resname, resid, charge_str) = if toks.len() >= 11 {
                (toks[2], toks[3], toks[5], toks[9])
            } else {
                (toks[2], toks[3], toks[4], toks[8])
            };
            let q: f64 = charge_str.parse().unwrap_or(0.0);
            atom_names.push(name.to_string());
            res_names.push(resname.to_string());
            res_ids.push(resid.to_string());
            charges.push(q);
        }
        if atom_names.is_empty() {
            return Err("No ATOM/HETATM records found in PQR".to_string());
        }
        Ok(Topology {
            atom_names,
            res_names,
            res_ids,
            charges,
        })
    }

    /// Parse PDB file as topology (charges default to 0.0 unless updated via QM charges).
    pub fn parse_pdb(content: &str) -> Result<Self, String> {
        let mut atom_names = Vec::new();
        let mut res_names = Vec::new();
        let mut res_ids = Vec::new();
        let mut charges = Vec::new();
        for line in content.lines() {
            if line.starts_with("ENDMDL") {
                break;
            }
            if !(line.starts_with("ATOM  ") || line.starts_with("HETATM")) {
                continue;
            }
            if line.len() < 26 {
                continue;
            }
            let name = line[12..16].trim().to_string();
            let resname = line[17..20].trim().to_string();
            let resid = line[22..26].trim().to_string();
            atom_names.push(name);
            res_names.push(resname);
            res_ids.push(resid);
            charges.push(0.0);
        }
        if atom_names.is_empty() {
            return Err("No ATOM/HETATM records found in PDB".to_string());
        }
        Ok(Topology {
            atom_names,
            res_names,
            res_ids,
            charges,
        })
    }

    /// Apply FieldTools `-TIP4P True` filtering:
    /// For every atom i where atom_name == "EPW" && res_name == "WAT", remove atom i - 3.
    /// Returns a boolean mask of kept atoms (length = original n_atoms) so trajectory frames
    /// can be filtered identically.
    pub fn apply_tip4p_filter(&mut self) -> Vec<bool> {
        let n = self.n_atoms();
        let mut keep = vec![true; n];
        for i in 0..n {
            if self.atom_names[i] == "EPW" && self.res_names[i] == "WAT" && i >= 3 {
                keep[i - 3] = false;
            }
        }
        let mut new_names = Vec::with_capacity(n);
        let mut new_res_names = Vec::with_capacity(n);
        let mut new_res_ids = Vec::with_capacity(n);
        let mut new_charges = Vec::with_capacity(n);
        for (i, &k) in keep.iter().enumerate().take(n) {
            if k {
                new_names.push(std::mem::take(&mut self.atom_names[i]));
                new_res_names.push(std::mem::take(&mut self.res_names[i]));
                new_res_ids.push(std::mem::take(&mut self.res_ids[i]));
                new_charges.push(self.charges[i]);
            }
        }
        self.atom_names = new_names;
        self.res_names = new_res_names;
        self.res_ids = new_res_ids;
        self.charges = new_charges;
        keep
    }

    pub fn resnr_from_resname(&self, resname: &str) -> Option<String> {
        for i in 0..self.n_atoms() {
            if self.res_names[i] == resname {
                return Some(self.res_ids[i].clone());
            }
        }
        None
    }

    pub fn resolve_mask(&self, mask: &str) -> Result<(usize, String), String> {
        let mut parts = mask.split('@');
        let res_part = parts
            .next()
            .ok_or_else(|| format!("Invalid mask '{}': missing '@'", mask))?;
        let atom_name = parts
            .next()
            .ok_or_else(|| format!("Invalid mask '{}': missing atom name", mask))?;
        let res_raw = res_part.strip_prefix(':').unwrap_or(res_part);
        let resid = if res_raw.chars().all(|c| c.is_ascii_digit()) && !res_raw.is_empty() {
            res_raw.to_string()
        } else {
            self.resnr_from_resname(res_raw)
                .ok_or_else(|| format!("Residue '{}' not found in topology", res_raw))?
        };
        for i in 0..self.n_atoms() {
            if self.res_ids[i] == resid && self.atom_names[i] == atom_name {
                return Ok((i, resid));
            }
        }
        Err(format!(
            "Atom '{}' in residue '{}' (from mask '{}') not found in topology",
            atom_name, resid, mask
        ))
    }

    pub fn parse_targets(
        &self,
        target_path: &Path,
        exclude_path: Option<&Path>,
    ) -> Result<Vec<Target>, String> {
        let target_text = fs::read_to_string(target_path)
            .map_err(|e| format!("Failed to read target file {}: {}", target_path.display(), e))?;
        let target_lines: Vec<Vec<&str>> = target_text
            .lines()
            .map(|l| l.split_whitespace().collect::<Vec<_>>())
            .filter(|v| !v.is_empty())
            .collect();
        if target_lines.is_empty() {
            return Err(format!("No targets found in {}", target_path.display()));
        }

        // Check exclude_atoms file: upstream treats empty or single-line "False" as disabled.
        let exclude_lines: Option<Vec<Vec<String>>> = if let Some(ep) = exclude_path {
            let ex_text = fs::read_to_string(ep)
                .map_err(|e| format!("Failed to read exclude_atoms {}: {}", ep.display(), e))?;
            let raw_lines: Vec<&str> = ex_text.lines().collect();
            if raw_lines.is_empty() || (raw_lines.len() == 1 && raw_lines[0].trim() == "False") {
                None
            } else {
                Some(
                    raw_lines
                        .into_iter()
                        .map(|l| l.split_whitespace().map(|s| s.to_string()).collect())
                        .collect(),
                )
            }
        } else {
            None
        };

        let n_atoms = self.n_atoms();
        let mut targets = Vec::with_capacity(target_lines.len());
        for (ti, toks) in target_lines.iter().enumerate() {
            if toks.len() != 1 && toks.len() != 2 {
                return Err(format!(
                    "Target line {} has {} tokens (expected 1 for point or 2 for bond vector)",
                    ti + 1,
                    toks.len()
                ));
            }
            let name = toks.join("_");
            let mut atom_indices = Vec::with_capacity(toks.len());
            let mut first_resid = String::new();
            for (ai, tok) in toks.iter().enumerate() {
                let (idx, resid) = self.resolve_mask(tok)?;
                if ai == 0 {
                    first_resid = resid;
                }
                atom_indices.push(idx);
            }

            let mut excluded = vec![false; n_atoms];
            if let Some(ref ex_lines) = exclude_lines {
                if let Some(ex_toks) = ex_lines.get(ti) {
                    for ex_tok in ex_toks {
                        let (idx, _) = self.resolve_mask(ex_tok)?;
                        excluded[idx] = true;
                    }
                }
            } else {
                // Default: exclude full residue of first target atom
                for (a, ex) in excluded.iter_mut().enumerate().take(n_atoms) {
                    if self.res_ids[a] == first_resid {
                        *ex = true;
                    }
                }
            }

            targets.push(Target {
                name,
                atoms: atom_indices,
                excluded_atoms: excluded,
            });
        }
        Ok(targets)
    }

    pub fn load_qm_charges(
        &self,
        qm_charges_path: &Path,
        qm_dict_path: &Path,
    ) -> Result<QmChargesData, String> {
        let charges_text = fs::read_to_string(qm_charges_path).map_err(|e| {
            format!(
                "Failed to read qm_charges {}: {}",
                qm_charges_path.display(),
                e
            )
        })?;
        let dict_text = fs::read_to_string(qm_dict_path)
            .map_err(|e| format!("Failed to read qm_dict {}: {}", qm_dict_path.display(), e))?;

        let mut atom_lookup: HashMap<String, usize> = HashMap::with_capacity(self.n_atoms());
        for i in 0..self.n_atoms() {
            let key = format!("{}_{}_{}", self.atom_names[i], self.res_names[i], self.res_ids[i]);
            atom_lookup.entry(key).or_insert(i);
        }

        let mut dict_atom_indices: Vec<Option<usize>> = Vec::new();
        for line in dict_text.lines() {
            let key = line.trim();
            if key.is_empty() {
                continue;
            }
            dict_atom_indices.push(atom_lookup.get(key).copied());
        }

        let mut frame_updates: Vec<Vec<(usize, f64)>> = Vec::new();
        let mut current_frame: Option<Vec<(usize, f64)>> = None;
        let mut qm_idx = 0usize;

        for line in charges_text.lines() {
            let toks: Vec<&str> = line.split_whitespace().collect();
            if toks.len() == 2 {
                if let Some(prev) = current_frame.take() {
                    frame_updates.push(prev);
                }
                current_frame = Some(Vec::with_capacity(dict_atom_indices.len()));
                qm_idx = 0;
            } else if toks.len() >= 3 {
                if let Some(ref mut cur) = current_frame {
                    if let Some(Some(atom_idx)) = dict_atom_indices.get(qm_idx) {
                        if let Ok(q) = toks[2].parse::<f64>() {
                            cur.push((*atom_idx, q));
                        }
                    }
                    qm_idx += 1;
                }
            }
        }
        if let Some(last) = current_frame.take() {
            frame_updates.push(last);
        }

        Ok(QmChargesData { frame_updates })
    }
}
