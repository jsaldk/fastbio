use std::collections::HashMap;
use std::fs;
use std::path::Path;

use crate::atom::{Atom, XsType};
use crate::scoring::{is_hbond_pair, is_hydrophobic_pair, vina_terms, VINA_CUTOFF_SQ};

/// A rotatable branch in a ligand torsion tree.
#[derive(Debug, Clone)]
pub struct TorsionBranch {
    /// Atom index (into `Ligand::atoms`) of the parent anchor atom.
    pub parent_idx: usize,
    /// Atom index (into `Ligand::atoms`) of the child anchor atom.
    pub child_idx: usize,
    /// All atom indices (including descendants) that rotate with this branch.
    pub rotating_atoms: Vec<usize>,
}

/// Parsed receptor structure.
#[derive(Debug, Clone)]
pub struct Receptor {
    pub atoms: Vec<Atom>,
}

/// Parsed ligand structure with optional torsion tree and intramolecular pair list.
#[derive(Debug, Clone)]
pub struct Ligand {
    pub name: String,
    /// All active heavy atoms (`XsType != Skip`).
    pub atoms: Vec<Atom>,
    /// Number of rotatable bonds (`TORSDOF` if present, else `branches.len()`).
    pub num_rot: usize,
    /// Rotatable torsion branches in parent-before-child order.
    pub branches: Vec<TorsionBranch>,
    /// Precomputed intramolecular non-bonded heavy-atom pairs `(i, j)` with `i < j`.
    pub intra_pairs: Vec<(usize, usize)>,
}

impl Ligand {
    /// Compute geometric center of heavy atoms.
    pub fn center(&self) -> [f64; 3] {
        if self.atoms.is_empty() {
            return [0.0, 0.0, 0.0];
        }
        let mut s = [0.0, 0.0, 0.0];
        for a in &self.atoms {
            s[0] += a.pos[0];
            s[1] += a.pos[1];
            s[2] += a.pos[2];
        }
        let inv = 1.0 / self.atoms.len() as f64;
        [s[0] * inv, s[1] * inv, s[2] * inv]
    }

    /// Evaluate intramolecular Vina energy and optional gradients at `coords`.
    pub fn intra_energy_and_terms(
        &self,
        coords: &[[f64; 3]],
        mut grads: Option<&mut [[f64; 3]]>,
    ) -> (f64, crate::scoring::PairTerms) {
        let mut energy = 0.0;
        let mut terms = crate::scoring::PairTerms::default();
        for &(i, j) in &self.intra_pairs {
            let pi = coords[i];
            let pj = coords[j];
            let dx = pi[0] - pj[0];
            let dy = pi[1] - pj[1];
            let dz = pi[2] - pj[2];
            let r2 = dx * dx + dy * dy + dz * dz;
            if r2 >= VINA_CUTOFF_SQ {
                continue;
            }
            let r = r2.sqrt().max(0.01);
            let xi = self.atoms[i].xs;
            let xj = self.atoms[j].xs;
            let d = r - (xi.vdw_radius() + xj.vdw_radius());
            let hyd = is_hydrophobic_pair(xi, xj);
            let hb = is_hbond_pair(xi, xj);
            if grads.is_none() {
                let pt = vina_terms(d, hyd, hb);
                energy += pt.weighted_energy();
                terms.add_assign(&pt);
            } else {
                let (e, de_dd) = crate::scoring::vina_pair_energy_and_deriv(d, hyd, hb);
                energy += e;
                let scale = de_dd / r;
                let fx = dx * scale;
                let fy = dy * scale;
                let fz = dz * scale;
                if let Some(g) = grads.as_deref_mut() {
                    g[i][0] += fx;
                    g[i][1] += fy;
                    g[i][2] += fz;
                    g[j][0] -= fx;
                    g[j][1] -= fy;
                    g[j][2] -= fz;
                }
            }
        }
        (energy, terms)
    }

    /// Extract raw heavy-atom coordinates.
    pub fn coords(&self) -> Vec<[f64; 3]> {
        self.atoms.iter().map(|a| a.pos).collect()
    }
}

/// Parse an `ATOM` or `HETATM` PDBQT line into an `Atom`.
fn parse_atom_line(line: &str) -> Result<Atom, String> {
    if line.len() < 54 {
        return Err(format!("short PDBQT atom line: {}", line));
    }
    let serial_str = line.get(6..11).unwrap_or("").trim();
    let serial = serial_str
        .parse::<u32>()
        .map_err(|_| format!("invalid atom serial '{serial_str}' in line: {line}"))?;

    let x = parse_f64_slice(line, 30, 38, "x")?;
    let y = parse_f64_slice(line, 38, 46, "y")?;
    let z = parse_f64_slice(line, 46, 54, "z")?;

    // Partial charge sits in cols 70..76 (0-indexed); fall back to second-to-last token.
    let charge = line
        .get(70..76)
        .and_then(|s| s.trim().parse::<f64>().ok())
        .or_else(|| {
            let toks: Vec<&str> = line.split_whitespace().collect();
            if toks.len() >= 2 {
                toks[toks.len() - 2].parse::<f64>().ok()
            } else {
                None
            }
        })
        .unwrap_or(0.0);

    // AD4 atom type sits in cols 77..79 (0-indexed); fall back to last whitespace token.
    let ad4_type = line
        .get(77..line.len().min(80))
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| line.split_whitespace().last())
        .unwrap_or("C");

    let xs = XsType::from_ad4(ad4_type);

    Ok(Atom {
        pos: [x, y, z],
        _charge: charge,
        xs,
        serial,
    })
}

#[inline]
fn parse_f64_slice(line: &str, start: usize, end: usize, label: &str) -> Result<f64, String> {
    let s = line
        .get(start..end)
        .ok_or_else(|| format!("missing {label} field in line: {line}"))?
        .trim();
    s.parse::<f64>()
        .map_err(|_| format!("invalid {label} coordinate '{s}' in line: {line}"))
}

/// Parse a receptor PDBQT file from disk.
pub fn parse_receptor_file(path: &Path) -> Result<Receptor, String> {
    let text = fs::read_to_string(path)
        .map_err(|e| format!("failed to read receptor {}: {e}", path.display()))?;
    let name = path
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "receptor".to_string());
    parse_receptor_str(&name, &text)
}

/// Parse a receptor PDBQT string.
pub fn parse_receptor_str(name: &str, text: &str) -> Result<Receptor, String> {
    let mut atoms = Vec::new();
    for line in text.lines() {
        if line.starts_with("ATOM  ") || line.starts_with("HETATM") {
            let atom = parse_atom_line(line)?;
            if atom.xs.is_active() {
                atoms.push(atom);
            }
        }
    }
    if atoms.is_empty() {
        return Err(format!("receptor '{name}' contains no heavy atoms"));
    }
    Ok(Receptor { atoms })
}

/// Parse one or more ligands from a PDBQT file (supports multi-`MODEL` files).
pub fn parse_ligands_file(path: &Path) -> Result<Vec<Ligand>, String> {
    let text = fs::read_to_string(path)
        .map_err(|e| format!("failed to read ligand {}: {e}", path.display()))?;
    let base = path
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "ligand".to_string());
    parse_ligands_str(&base, &text)
}

/// Parse one or more ligands from a PDBQT string.
pub fn parse_ligands_str(base_name: &str, text: &str) -> Result<Vec<Ligand>, String> {
    let mut blocks: Vec<(String, String)> = Vec::new();
    let mut has_model = false;
    let mut in_model = false;
    let mut model_idx = 0usize;
    let mut current = String::new();

    for line in text.lines() {
        if line.starts_with("MODEL") {
            has_model = true;
            in_model = true;
            model_idx += 1;
            current.clear();
            continue;
        }
        if line.starts_with("ENDMDL") {
            if in_model {
                blocks.push((format!("{base_name}_m{model_idx}"), std::mem::take(&mut current)));
                in_model = false;
            }
            continue;
        }
        if !has_model || in_model {
            current.push_str(line);
            current.push('\n');
        }
    }
    if !has_model && !current.trim().is_empty() {
        blocks.push((base_name.to_string(), current));
    }

    let mut ligands = Vec::with_capacity(blocks.len());
    for (name, block) in blocks {
        let lig = parse_single_ligand(&name, &block)?;
        ligands.push(lig);
    }
    if ligands.is_empty() {
        return Err(format!("no ligands parsed from '{base_name}'"));
    }
    Ok(ligands)
}

struct RawBranch {
    parent_serial: u32,
    child_serial: u32,
    start_atom_len: usize,
    end_atom_len: usize,
}

fn parse_single_ligand(name: &str, text: &str) -> Result<Ligand, String> {
    let mut atoms: Vec<Atom> = Vec::new();
    let mut serial_to_idx: HashMap<u32, usize> = HashMap::new();
    let mut group_id: Vec<usize> = Vec::new();
    let mut current_group = 0usize;
    let mut next_group = 1usize;
    let mut group_stack: Vec<usize> = vec![0];
    let mut branch_stack: Vec<usize> = Vec::new();
    let mut raw_branches: Vec<RawBranch> = Vec::new();
    let mut torsdof: Option<usize> = None;

    for line in text.lines() {
        if line.starts_with("ATOM  ") || line.starts_with("HETATM") {
            let atom = parse_atom_line(line)?;
            if atom.xs.is_active() {
                let idx = atoms.len();
                serial_to_idx.insert(atom.serial, idx);
                atoms.push(atom);
                group_id.push(current_group);
            }
        } else if line.starts_with("ROOT") {
            current_group = 0;
            group_stack.clear();
            group_stack.push(0);
        } else if line.starts_with("ENDROOT") {
            current_group = 0;
        } else if line.starts_with("BRANCH") {
            let mut it = line.split_whitespace();
            let _ = it.next();
            let p_ser = it
                .next()
                .and_then(|s| s.parse::<u32>().ok())
                .ok_or_else(|| format!("invalid BRANCH parent in line: {line}"))?;
            let c_ser = it
                .next()
                .and_then(|s| s.parse::<u32>().ok())
                .ok_or_else(|| format!("invalid BRANCH child in line: {line}"))?;
            let rb_idx = raw_branches.len();
            raw_branches.push(RawBranch {
                parent_serial: p_ser,
                child_serial: c_ser,
                start_atom_len: atoms.len(),
                end_atom_len: atoms.len(),
            });
            branch_stack.push(rb_idx);
            current_group = next_group;
            next_group += 1;
            group_stack.push(current_group);
        } else if line.starts_with("ENDBRANCH") {
            if let Some(rb_idx) = branch_stack.pop() {
                raw_branches[rb_idx].end_atom_len = atoms.len();
            }
            let _ = group_stack.pop();
            current_group = *group_stack.last().unwrap_or(&0);
        } else if line.starts_with("TORSDOF") {
            if let Some(val) = line.split_whitespace().nth(1) {
                if let Ok(n) = val.parse::<usize>() {
                    torsdof = Some(n);
                }
            }
        }
    }

    // Close any unclosed branches gracefully.
    while let Some(rb_idx) = branch_stack.pop() {
        raw_branches[rb_idx].end_atom_len = atoms.len();
    }

    if atoms.is_empty() {
        return Err(format!("ligand '{name}' contains no heavy atoms"));
    }

    let mut branches = Vec::new();
    let mut hinge_pairs: Vec<(usize, usize)> = Vec::new();
    for rb in raw_branches {
        let (Some(&p_idx), Some(&c_idx)) = (
            serial_to_idx.get(&rb.parent_serial),
            serial_to_idx.get(&rb.child_serial),
        ) else {
            continue;
        };
        if p_idx == c_idx || rb.start_atom_len >= rb.end_atom_len {
            continue;
        }
        hinge_pairs.push((p_idx.min(c_idx), p_idx.max(c_idx)));
        branches.push(TorsionBranch {
            parent_idx: p_idx,
            child_idx: c_idx,
            rotating_atoms: (rb.start_atom_len..rb.end_atom_len).collect(),
        });
    }

    let num_rot = torsdof.unwrap_or(branches.len());

    // Build intramolecular non-bonded pairs:
    // Exclude pairs in the same rigid fragment and directly bonded hinge pairs (or r0 < 1.85 A).
    let mut intra_pairs = Vec::new();
    let n = atoms.len();
    for i in 0..n {
        for j in (i + 1)..n {
            if group_id[i] == group_id[j] {
                continue;
            }
            if hinge_pairs.contains(&(i, j)) {
                continue;
            }
            let dx = atoms[i].pos[0] - atoms[j].pos[0];
            let dy = atoms[i].pos[1] - atoms[j].pos[1];
            let dz = atoms[i].pos[2] - atoms[j].pos[2];
            let r2 = dx * dx + dy * dy + dz * dz;
            if r2 < 1.85 * 1.85 {
                continue;
            }
            intra_pairs.push((i, j));
        }
    }

    Ok(Ligand {
        name: name.to_string(),
        atoms,
        num_rot,
        branches,
        intra_pairs,
    })
}

/// Brute-force O(N_rec * N_lig) reference scoring for parity validation against spatial grid.
#[cfg(test)]
pub fn brute_force_score(
    receptor: &Receptor,
    ligand: &Ligand,
    coords: &[[f64; 3]],
) -> crate::scoring::ScoreBreakdown {
    let mut inter_terms = crate::scoring::PairTerms::default();
    let mut inter = 0.0;
    for (li, latom) in ligand.atoms.iter().enumerate() {
        let lp = coords[li];
        let lx = latom.xs;
        for ratom in &receptor.atoms {
            let dx = lp[0] - ratom.pos[0];
            let dy = lp[1] - ratom.pos[1];
            let dz = lp[2] - ratom.pos[2];
            let r2 = dx * dx + dy * dy + dz * dz;
            if r2 >= VINA_CUTOFF_SQ {
                continue;
            }
            let r = r2.sqrt().max(0.01);
            let d = r - (lx.vdw_radius() + ratom.xs.vdw_radius());
            let pt = vina_terms(
                d,
                is_hydrophobic_pair(lx, ratom.xs),
                is_hbond_pair(lx, ratom.xs),
            );
            inter += pt.weighted_energy();
            inter_terms.add_assign(&pt);
        }
    }
    let (intra, _) = ligand.intra_energy_and_terms(coords, None);
    let total_raw = inter + intra;
    let affinity = crate::scoring::apply_rot_penalty(inter, ligand.num_rot);
    crate::scoring::ScoreBreakdown {
        inter,
        intra,
        total_raw,
        affinity,
        num_rot: ligand.num_rot,
        terms: inter_terms,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_receptor_and_torsion_ligand() {
        let rec_txt = "\
ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00     0.000 C
ATOM      2  O   ALA A   1       3.500   0.000   0.000  1.00  0.00    -0.500 OA
ATOM      3  H   ALA A   1       0.500   0.000   0.000  1.00  0.00     0.100 HD
";
        let lig_txt = "\
ROOT
ATOM      1  C1  UNL     1       1.000   2.000   0.000  1.00  0.00     0.000 C
ATOM      2  O1  UNL     1       2.200   2.000   0.000  1.00  0.00    -0.300 OA
ENDROOT
BRANCH   2   3
ATOM      3  C2  UNL     1       3.200   2.500   0.000  1.00  0.00     0.000 C
ATOM      4  C3  UNL     1       4.500   2.500   0.500  1.00  0.00     0.000 C
ENDBRANCH   2   3
TORSDOF 1
";
        let rec = parse_receptor_str("r", rec_txt).unwrap();
        assert_eq!(rec.atoms.len(), 2); // HD skipped
        let ligs = parse_ligands_str("l", lig_txt).unwrap();
        assert_eq!(ligs.len(), 1);
        let lig = &ligs[0];
        assert_eq!(lig.atoms.len(), 4);
        assert_eq!(lig.num_rot, 1);
        assert_eq!(lig.branches.len(), 1);
        assert_eq!(lig.branches[0].rotating_atoms, vec![2, 3]);
        assert!(!lig.intra_pairs.is_empty());
    }
}
