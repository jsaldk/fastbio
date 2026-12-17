use crate::pdb::{
    chain_id_to_string, decode_atom_name_trimmed, decode_res_name, encode_pdb_atom_name,
    encode_res_name_raw, pack_chain_id, resname_to_aa_id,
};
use anyhow::{anyhow, bail, Context, Result};
use rustc_hash::{FxHashMap, FxHashSet};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

/// Single-letter amino acid code -> 3-letter PDB residue name (exact PyJess mapping).
#[inline]
pub fn aa1_to_aa3(c: u8) -> Option<[u8; 3]> {
    Some(match c {
        b'A' => *b"ALA",
        b'C' => *b"CYS",
        b'D' => *b"ASP",
        b'E' => *b"GLU",
        b'F' => *b"PHE",
        b'G' => *b"GLY",
        b'H' => *b"HIS",
        b'I' => *b"ILE",
        b'K' => *b"LYS",
        b'L' => *b"LEU",
        b'M' => *b"MET",
        b'N' => *b"ASN",
        b'P' => *b"PRO",
        b'Q' => *b"GLN",
        b'R' => *b"ARG",
        b'S' => *b"SER",
        b'T' => *b"THR",
        b'V' => *b"VAL",
        b'W' => *b"TRP",
        b'Y' => *b"TYR",
        b'X' => *b"XXX",
        _ => return None,
    })
}

#[inline]
pub fn aa3_to_aa1(r: &[u8; 3]) -> u8 {
    match r {
        b"ALA" => b'A',
        b"CYS" => b'C',
        b"ASP" => b'D',
        b"GLU" => b'E',
        b"PHE" => b'F',
        b"GLY" => b'G',
        b"HIS" => b'H',
        b"ILE" => b'I',
        b"LYS" => b'K',
        b"LEU" => b'L',
        b"MET" => b'M',
        b"ASN" => b'N',
        b"PRO" => b'P',
        b"GLN" => b'Q',
        b"ARG" => b'R',
        b"SER" => b'S',
        b"THR" => b'T',
        b"VAL" => b'V',
        b"TRP" => b'W',
        b"TYR" => b'Y',
        _ => b'X',
    }
}

/// Ranked argsort (1-indexed ranks of unique sorted values, matching `enzymm.utils.ranked_argsort`).
pub fn ranked_argsort(vals: &[i32]) -> Vec<usize> {
    let mut uniq: Vec<i32> = vals.to_vec();
    uniq.sort_unstable();
    uniq.dedup();
    vals.iter()
        .map(|v| uniq.binary_search(v).unwrap() + 1)
        .collect()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TemplateAtom {
    pub match_mode: i16,
    pub atom_name: [u8; 4], // PyJess '_'-encoded 4-byte name
    pub res_names: Vec<[u8; 3]>,
    pub chain_id: u16,
    pub res_seq: i32,
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub dist_weight: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TemplateResidue {
    pub atoms: [TemplateAtom; 3],
    pub orientation_vec: [f64; 3],
    /// `(first_idx, second_idx)` where `second_idx == 9` means midpoint of the other two atoms minus `first_idx`.
    pub orientation_indices: (u8, u8),
}

impl TemplateResidue {
    pub fn from_triplet(atoms: [TemplateAtom; 3]) -> Result<Self> {
        let (vec, indices) = calc_residue_orientation(&atoms)?;
        Ok(Self {
            atoms,
            orientation_vec: vec,
            orientation_indices: indices,
        })
    }

    #[inline]
    pub fn primary_name(&self) -> String {
        decode_res_name(&self.atoms[0].res_names[0])
    }

    #[inline]
    pub fn specific(&self) -> bool {
        self.atoms.iter().all(|a| a.match_mode < 100)
    }

    #[inline]
    pub fn backbone(&self) -> bool {
        self.atoms[0]
            .res_names
            .iter()
            .any(|r| r == b"ANY" || r == b"XXX")
    }

    #[inline]
    pub fn res_seq(&self) -> i32 {
        self.atoms[0].res_seq
    }

    #[inline]
    pub fn chain_id(&self) -> u16 {
        self.atoms[0].chain_id
    }
}

fn calc_residue_orientation(atoms: &[TemplateAtom; 3]) -> Result<([f64; 3], (u8, u8))> {
    let primary = decode_res_name(&atoms[0].res_names[0]);
    let (a_start, a_end): (&str, &str) = match primary.as_str() {
        "GLY" | "PRO" | "ANY" => ("C", "O"),
        "ALA" | "VAL" | "LEU" | "ILE" | "PTM" => ("CA", "CB"),
        "MET" => ("CG", "SD"),
        "PHE" => ("CZ", "mid"),
        "TYR" => ("CZ", "OH"),
        "TRP" => ("CZ2", "NE1"),
        "CYS" => ("CB", "SG"),
        "SER" => ("CB", "OG"),
        "THR" => ("CB", "OG1"),
        "ASN" => ("CG", "OD1"),
        "GLN" => ("CD", "OE1"),
        "LYS" => ("CE", "NZ"),
        "ARG" => ("CZ", "mid"),
        "HIS" => ("CG", "ND1"),
        "ASP" => ("CG", "mid"),
        "GLU" => ("CD", "mid"),
        _ => ("CA", "CB"),
    };

    if a_end == "mid" {
        let mid_idx = atoms
            .iter()
            .position(|a| decode_atom_name_trimmed(&a.atom_name) == a_start)
            .ok_or_else(|| anyhow!("Failed to find middle atom {} for {}", a_start, primary))?;
        let mut s1 = None;
        let mut s2 = None;
        for i in 0..3 {
            if i != mid_idx {
                if s1.is_none() {
                    s1 = Some(i);
                } else {
                    s2 = Some(i);
                }
            }
        }
        let i1 = s1.unwrap();
        let i2 = s2.unwrap();
        let mx = 0.5 * (atoms[i1].x + atoms[i2].x) - atoms[mid_idx].x;
        let my = 0.5 * (atoms[i1].y + atoms[i2].y) - atoms[mid_idx].y;
        let mz = 0.5 * (atoms[i1].z + atoms[i2].z) - atoms[mid_idx].z;
        Ok(([mx, my, mz], (mid_idx as u8, 9u8)))
    } else {
        let i1 = atoms
            .iter()
            .position(|a| decode_atom_name_trimmed(&a.atom_name) == a_start)
            .ok_or_else(|| anyhow!("Failed to find first atom {} for {}", a_start, primary))?;
        let i2 = atoms
            .iter()
            .position(|a| decode_atom_name_trimmed(&a.atom_name) == a_end)
            .ok_or_else(|| anyhow!("Failed to find second atom {} for {}", a_end, primary))?;
        Ok((
            [
                atoms[i2].x - atoms[i1].x,
                atoms[i2].y - atoms[i1].y,
                atoms[i2].z - atoms[i1].z,
            ],
            (i1 as u8, i2 as u8),
        ))
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
pub struct ClusterInfo {
    pub id: i32,
    pub member: i32,
    pub size: i32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McsaAnnotation {
    pub number_of_mutated_residues: i32,
    pub number_of_side_chain_residues: (i32, i32),
    pub number_of_metal_ligands: (i32, i32),
    pub number_of_ptm_residues: (i32, i32),
    pub total_reference_residues: i32,
    pub assembly: i32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Template {
    pub id: String,
    pub pdb_id: Option<String>,
    pub mcsa_id: Option<i32>,
    pub template_id_string: Option<String>,
    pub cluster: Option<ClusterInfo>,
    pub uniprot_id: Option<String>,
    pub organism: Option<String>,
    pub organism_id: Option<String>,
    pub resolution: Option<f64>,
    pub experimental_method: Option<String>,
    pub enzyme_description: Option<String>,
    pub represented_sites: Option<i32>,
    pub ec: Vec<String>,
    pub cath: Vec<String>,
    pub residues: Vec<TemplateResidue>,
    pub dimension: usize,
    pub effective_size: usize,
    pub multimeric: bool,
    pub relative_order: Vec<usize>,
    pub annotation: Option<McsaAnnotation>,
}

impl Template {
    pub fn pdb_chains_string(&self) -> String {
        let mut seen: Vec<String> = Vec::new();
        for r in &self.residues {
            let c = chain_id_to_string(r.chain_id());
            if !seen.contains(&c) {
                seen.push(c);
            }
        }
        seen.sort();
        seen.join(",")
    }

    pub fn atoms_flat(&self) -> Vec<&TemplateAtom> {
        let mut out = Vec::with_capacity(self.residues.len() * 3);
        for r in &self.residues {
            for a in &r.atoms {
                out.push(a);
            }
        }
        out
    }

    /// Precompute per-residue allowed AA bitmask (bits 0..19 standard AAs, bit 20 non-standard/wildcard)
    /// and any special non-standard 3-letter codes, intersecting across the 3 atoms of residue `r`.
    pub fn residue_match_spec(&self, r: usize) -> (u32, u8, Vec<[u8; 3]>) {
        let res = &self.residues[r];
        let mut all_wildcard = true;
        let mut allowed_mask: u32 = (1u32 << 21) - 1;
        let mut allowed_special: Option<Vec<[u8; 3]>> = None;

        for a in &res.atoms {
            if a.match_mode >= 100 {
                continue;
            }
            all_wildcard = false;
            let mut m = 0u32;
            let mut sp = Vec::new();
            for rn in &a.res_names {
                let id = resname_to_aa_id(rn);
                if id < 20 {
                    m |= 1u32 << id;
                } else {
                    m |= 1u32 << 20;
                    if !sp.contains(rn) {
                        sp.push(*rn);
                    }
                }
            }
            allowed_mask &= m;
            allowed_special = Some(match allowed_special {
                None => sp,
                Some(prev) => prev.into_iter().filter(|x| sp.contains(x)).collect(),
            });
        }

        if all_wildcard {
            return ((1u32 << 21) - 1, 2, Vec::new());
        }
        let sp = allowed_special.unwrap_or_default();
        if sp.is_empty() {
            allowed_mask &= !(1u32 << 20);
            (allowed_mask, 0, Vec::new())
        } else {
            (allowed_mask, 1, sp)
        }
    }
}

/// Logistic regression single model (exact `enzymm.jess_run.LogisticRegressionModel`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LogisticRegressionModel {
    pub coef: [f64; 2],
    pub intercept: f64,
    pub threshold: f64,
    pub logit_threshold: f64,
}

impl LogisticRegressionModel {
    pub fn new(coef: [f64; 2], intercept: f64, threshold: f64) -> Self {
        let logit_threshold = (threshold / (1.0 - threshold)).ln();
        Self {
            coef,
            intercept,
            threshold,
            logit_threshold,
        }
    }

    #[inline]
    pub fn predict(&self, rmsd: f64, orientation: f64) -> bool {
        let logit = self.intercept + self.coef[0] * rmsd + self.coef[1] * orientation;
        logit >= self.logit_threshold
    }
}

/// Logistic regression ensemble (exact `enzymm.jess_run.ModelEnsemble`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelEnsemble {
    /// Keyed by `(template_effective_size, distance_tenths)` where `distance_tenths = round(d * 10)`.
    pub models: FxHashMap<(usize, i32), Vec<LogisticRegressionModel>>,
    pub min_effective_size: usize,
    pub min_true_template_size: usize,
    pub known_distance_tenths: Vec<i32>,
}

impl ModelEnsemble {
    pub fn load_from_json(path: &Path) -> Result<Self> {
        let txt = fs::read_to_string(path)
            .with_context(|| format!("Failed to read {}", path.display()))?;
        let val: serde_json::Value = serde_json::from_str(&txt)?;
        let match_size = val
            .get("match_size")
            .and_then(|v| v.as_object())
            .ok_or_else(|| anyhow!("Missing match_size in logistic_regression_models.json"))?;

        let mut models: FxHashMap<(usize, i32), Vec<LogisticRegressionModel>> =
            FxHashMap::default();
        let mut sizes: Vec<usize> = Vec::new();
        let mut dists_set: BTreeSet<i32> = BTreeSet::new();

        for (size_str, size_obj) in match_size {
            let sz: usize = size_str.parse()?;
            sizes.push(sz);
            let pw = size_obj
                .get("pairwise_distance")
                .and_then(|v| v.as_object())
                .ok_or_else(|| anyhow!("Missing pairwise_distance"))?;
            for (d_str, m_obj) in pw {
                let d: f64 = d_str.parse()?;
                let dt = (d * 10.0).round() as i32;
                dists_set.insert(dt);
                let arr = m_obj
                    .get("model_list")
                    .and_then(|v| v.as_array())
                    .ok_or_else(|| anyhow!("Missing model_list"))?;
                let mut list = Vec::with_capacity(arr.len());
                for item in arr {
                    let c = item["coef"].as_array().ok_or_else(|| anyhow!("coef"))?;
                    let coef = [
                        c[0].as_f64().ok_or_else(|| anyhow!("coef[0]"))?,
                        c[1].as_f64().ok_or_else(|| anyhow!("coef[1]"))?,
                    ];
                    let intercept = item["intercept"].as_f64().ok_or_else(|| anyhow!("intercept"))?;
                    let threshold = item["threshold"].as_f64().ok_or_else(|| anyhow!("threshold"))?;
                    list.push(LogisticRegressionModel::new(coef, intercept, threshold));
                }
                models.insert((sz, dt), list);
            }
        }

        let min_effective_size = *sizes.iter().min().unwrap_or(&3);
        let min_true_template_size = *sizes.iter().max().unwrap_or(&4) + 1;
        let known_distance_tenths: Vec<i32> = dists_set.into_iter().collect();

        Ok(Self {
            models,
            min_effective_size,
            min_true_template_size,
            known_distance_tenths,
        })
    }

    pub fn has_distance(&self, distance: f64) -> bool {
        let dt = (distance * 10.0).round() as i32;
        (distance * 10.0 - dt as f64).abs() < 1e-6 && self.known_distance_tenths.contains(&dt)
    }

    pub fn predict(
        &self,
        effective_size: usize,
        pairwise_distance: f64,
        rmsd: f64,
        orientation: f64,
    ) -> Option<bool> {
        if effective_size >= self.min_true_template_size {
            return Some(true);
        }
        let dt = (pairwise_distance * 10.0).round() as i32;
        if !self.known_distance_tenths.contains(&dt) {
            return None;
        }
        let sz = if effective_size < self.min_effective_size {
            3
        } else {
            effective_size
        };
        let list = self.models.get(&(sz, dt))?;
        let votes = list
            .iter()
            .filter(|m| m.predict(rmsd, orientation))
            .count();
        Some(votes >= (list.len() + 1) / 2)
    }
}

/// Annotation data loaded from EnzyMM's `data/` directory.
pub struct AnnotationDb {
    cath_mapping: FxHashMap<i32, Vec<String>>,
    ec_mapping: FxHashMap<i32, String>,
    pdb_sifts: FxHashMap<String, SiftsEntry>,
    homologs: FxHashMap<i32, FxHashMap<String, HomologPdb>>,
}

struct SiftsEntry {
    ec: Vec<String>,
    cath: Vec<String>,
}

struct HomologResidue {
    name: String,
    number: i32,
    auth_number: i32,
    is_reference: bool,
    function_location_abv: Option<String>,
    ptm: Option<String>,
    roles_summary: Vec<String>,
    reference_pdbchain: Option<String>,
}

struct HomologPdb {
    assembly: i32,
    residues: FxHashMap<i32, HomologResidue>,
    residue_order: Vec<i32>,
}

impl AnnotationDb {
    pub fn load_from_dir(data_dir: &Path) -> Result<Self> {
        // 1. MCSA_CATH_mapping.json
        let cath_txt = fs::read_to_string(data_dir.join("MCSA_CATH_mapping.json"))?;
        let cath_raw: FxHashMap<String, Vec<String>> = serde_json::from_str(&cath_txt)?;
        let mut cath_mapping = FxHashMap::default();
        for (k, v) in cath_raw {
            if let Ok(id) = k.parse::<i32>() {
                cath_mapping.insert(id, v);
            }
        }

        // 2. MCSA_EC_mapping.json
        let ec_txt = fs::read_to_string(data_dir.join("MCSA_EC_mapping.json"))?;
        let ec_raw: FxHashMap<String, String> = serde_json::from_str(&ec_txt)?;
        let mut ec_mapping = FxHashMap::default();
        for (k, v) in ec_raw {
            if let Ok(id) = k.parse::<i32>() {
                ec_mapping.insert(id, v);
            }
        }

        // 3. pdb_sifts.json
        let sifts_txt = fs::read_to_string(data_dir.join("pdb_sifts.json"))?;
        let sifts_val: serde_json::Value = serde_json::from_str(&sifts_txt)?;
        let mut pdb_sifts = FxHashMap::default();
        if let Some(obj) = sifts_val.as_object() {
            for (k, v) in obj {
                if let Some(sub) = v.as_object() {
                    let ec = sub
                        .get("ec")
                        .and_then(|x| x.as_array())
                        .map(|arr| {
                            arr.iter()
                                .filter_map(|s| s.as_str())
                                .filter(|&s| s != "?")
                                .map(|s| s.to_string())
                                .collect()
                        })
                        .unwrap_or_default();
                    let cath = sub
                        .get("cath")
                        .and_then(|x| x.as_array())
                        .map(|arr| {
                            arr.iter()
                                .filter_map(|s| s.as_str())
                                .filter(|&s| s != "?")
                                .map(|s| s.to_string())
                                .collect()
                        })
                        .unwrap_or_default();
                    pdb_sifts.insert(k.clone(), SiftsEntry { ec, cath });
                }
            }
        }

        // 4. catalytic_residue_homologs_information.json
        let hom_txt =
            fs::read_to_string(data_dir.join("catalytic_residue_homologs_information.json"))?;
        let hom_val: serde_json::Value = serde_json::from_str(&hom_txt)?;
        let mut homologs: FxHashMap<i32, FxHashMap<String, HomologPdb>> = FxHashMap::default();
        if let Some(root) = hom_val.as_object() {
            for (mcsa_str, pdb_map_val) in root {
                let mcsa_id: i32 = match mcsa_str.parse() {
                    Ok(v) => v,
                    Err(_) => continue,
                };
                let mut inner = FxHashMap::default();
                if let Some(pdb_map) = pdb_map_val.as_object() {
                    for (pdbchain_key, pdata) in pdb_map {
                        let is_ref_pdb = pdata["is_reference"].as_bool().unwrap_or(false);
                        let assembly = pdata["assembly"].as_i64().unwrap_or(1) as i32;
                        let mut residues = FxHashMap::default();
                        let mut residue_order = Vec::new();
                        if let Some(res_obj) = pdata["residues"].as_object() {
                            for (idx_str, rval) in res_obj {
                                let idx: i32 = match idx_str.parse() {
                                    Ok(v) => v,
                                    Err(_) => continue,
                                };
                                let code = rval["code"]
                                    .as_str()
                                    .unwrap_or("")
                                    .to_ascii_uppercase();
                                let number = rval["resid"].as_i64().unwrap_or(0) as i32;
                                let auth_number = rval["auth_resid"].as_i64().unwrap_or(0) as i32;
                                let is_ref_res =
                                    is_ref_pdb && rval.get("function_location_abv").is_some();
                                let (func_loc, ptm, roles_summary, ref_pc) = if is_ref_res {
                                    let fl = rval["function_location_abv"]
                                        .as_str()
                                        .map(|s| s.to_string());
                                    let ptm = rval["ptm"].as_str().map(|s| s.to_string());
                                    let rs = rval["roles_summary"]
                                        .as_array()
                                        .map(|arr| {
                                            arr.iter()
                                                .filter_map(|x| x.as_str().map(|s| s.to_string()))
                                                .collect()
                                        })
                                        .unwrap_or_default();
                                    (fl, ptm, rs, None)
                                } else {
                                    let rpc = rval["reference"]
                                        .as_array()
                                        .and_then(|arr| arr.get(1))
                                        .and_then(|v| v.as_str())
                                        .map(|s| s.to_string());
                                    (None, None, Vec::new(), rpc)
                                };
                                residue_order.push(idx);
                                residues.insert(
                                    idx,
                                    HomologResidue {
                                        name: code,
                                        number,
                                        auth_number,
                                        is_reference: is_ref_res,
                                        function_location_abv: func_loc,
                                        ptm,
                                        roles_summary,
                                        reference_pdbchain: ref_pc,
                                    },
                                );
                            }
                        }
                        residue_order.sort_unstable();
                        inner.insert(
                            pdbchain_key.clone(),
                            HomologPdb {
                                assembly,
                                residues,
                                residue_order,
                            },
                        );
                    }
                }
                homologs.insert(mcsa_id, inner);
            }
        }

        Ok(Self {
            cath_mapping,
            ec_mapping,
            pdb_sifts,
            homologs,
        })
    }

    pub fn add_ec_cath(&self, tpl: &mut Template) {
        let mut ec_set: BTreeSet<String> = tpl.ec.iter().cloned().collect();
        let mut cath_set: BTreeSet<String> = tpl.cath.iter().cloned().collect();

        if let Some(mcsa_id) = tpl.mcsa_id {
            if let Some(ec) = self.ec_mapping.get(&mcsa_id) {
                ec_set.insert(ec.clone());
            }
            if let Some(caths) = self.cath_mapping.get(&mcsa_id) {
                for c in caths {
                    cath_set.insert(c.clone());
                }
            }
        }

        if let Some(ref pdb_id) = tpl.pdb_id {
            let mut chains: FxHashSet<String> = FxHashSet::default();
            for r in &tpl.residues {
                chains.insert(format!("{}{}", pdb_id, chain_id_to_string(r.chain_id())));
            }
            for pc in chains {
                if let Some(entry) = self.pdb_sifts.get(&pc) {
                    for e in &entry.ec {
                        ec_set.insert(e.clone());
                    }
                    for c in &entry.cath {
                        cath_set.insert(c.clone());
                    }
                }
            }
        }

        tpl.ec = ec_set.into_iter().collect();
        tpl.cath = cath_set.into_iter().collect();
    }

    pub fn derive_mcsa_annotation(&self, tpl: &Template) -> Result<McsaAnnotation> {
        let mcsa_id = tpl
            .mcsa_id
            .ok_or_else(|| anyhow!("Missing mcsa_id for annotation"))?;
        let pdb_id = tpl
            .pdb_id
            .as_deref()
            .ok_or_else(|| anyhow!("Missing pdb_id for annotation"))?;

        let mcsa_map = self
            .homologs
            .get(&mcsa_id)
            .ok_or_else(|| anyhow!("M-CSA id {} not in homologs DB", mcsa_id))?;

        let mut assembly_ids: FxHashSet<i32> = FxHashSet::default();
        let mut ref_pdbchains: Vec<String> = Vec::new();
        let mut ref_pdbchain_set: FxHashSet<String> = FxHashSet::default();

        let mut num_side_chain = 0i32;
        let mut num_metal = 0i32;
        let mut num_ptm = 0i32;
        let mut num_mutated = 0i32;

        for r in &tpl.residues {
            let chain_s = chain_id_to_string(r.chain_id());
            let key1 = format!("{}{}", pdb_id, chain_s);
            let (tpl_pc_key, tpl_pdbchain) = if let Some(h) = mcsa_map.get(&key1) {
                (key1, h)
            } else {
                let first_ch = chain_s.chars().next().unwrap_or('A');
                let key2 = format!("{}{}", pdb_id, first_ch);
                let h = mcsa_map.get(&key2).ok_or_else(|| {
                    anyhow!(
                        "Missing homolog pdbchain {} for M-CSA {}",
                        key1,
                        mcsa_id
                    )
                })?;
                (key2, h)
            };

            assembly_ids.insert(tpl_pdbchain.assembly);

            let res_num = r.res_seq();
            let found = tpl_pdbchain.residue_order.iter().find_map(|&idx| {
                let hr = tpl_pdbchain.residues.get(&idx)?;
                if res_num == hr.auth_number || res_num == hr.number {
                    Some((idx, hr))
                } else {
                    None
                }
            });
            let (idx, hom_res) = found.ok_or_else(|| {
                anyhow!(
                    "Missing comparison residue {} in {} (M-CSA {})",
                    res_num,
                    tpl_pc_key,
                    mcsa_id
                )
            })?;

            let (ref_pc_key, ref_res) = if hom_res.is_reference {
                (tpl_pc_key.clone(), hom_res)
            } else {
                let rpc = hom_res
                    .reference_pdbchain
                    .as_ref()
                    .ok_or_else(|| anyhow!("Non-reference residue missing reference link"))?;
                let rpdb = mcsa_map
                    .get(rpc)
                    .ok_or_else(|| anyhow!("Missing reference pdbchain {}", rpc))?;
                let rr = rpdb
                    .residues
                    .get(&idx)
                    .ok_or_else(|| anyhow!("Missing residue idx {} in ref {}", idx, rpc))?;
                (rpc.clone(), rr)
            };

            if ref_pdbchain_set.insert(ref_pc_key.clone()) {
                ref_pdbchains.push(ref_pc_key);
            }

            if r.specific() {
                num_side_chain += 1;
            }
            if ref_res.roles_summary.iter().any(|s| s == "metal ligand") {
                num_metal += 1;
            }
            if ref_res
                .ptm
                .as_deref()
                .map(|s| !s.is_empty())
                .unwrap_or(false)
            {
                num_ptm += 1;
            }
            let rname = r.primary_name();
            if rname != "ANY"
                && rname != "PTM"
                && r.specific()
                && ref_res.function_location_abv.is_some()
                && rname != ref_res.name
            {
                num_mutated += 1;
            }
        }

        let assembly = *assembly_ids
            .iter()
            .next()
            .ok_or_else(|| anyhow!("Empty assembly set"))?;

        let mut num_ref_total = 0i32;
        let mut num_ref_sc = 0i32;
        let mut num_ref_metal = 0i32;
        let mut num_ref_ptm = 0i32;

        for rpc in &ref_pdbchains {
            if let Some(rpdb) = mcsa_map.get(rpc) {
                for &idx in &rpdb.residue_order {
                    if let Some(rr) = rpdb.residues.get(&idx) {
                        if rr.is_reference && !rr.name.is_empty() {
                            num_ref_total += 1;
                            if rr
                                .function_location_abv
                                .as_deref()
                                .map(|s| s.is_empty())
                                .unwrap_or(true)
                            {
                                num_ref_sc += 1;
                            }
                            if rr.roles_summary.iter().any(|s| s == "metal ligand") {
                                num_ref_metal += 1;
                            }
                            if rr.ptm.as_deref().map(|s| !s.is_empty()).unwrap_or(false) {
                                num_ref_ptm += 1;
                            }
                        }
                    }
                }
            }
        }

        Ok(McsaAnnotation {
            number_of_mutated_residues: num_mutated,
            number_of_side_chain_residues: (num_side_chain, num_ref_sc),
            number_of_metal_ligands: (num_metal, num_ref_metal),
            number_of_ptm_residues: (num_ptm, num_ref_ptm),
            total_reference_residues: num_ref_total,
            assembly,
        })
    }
}

/// Parse one Jess template `ATOM` line (exact PyJess `TessAtom_create` column semantics).
pub fn parse_template_atom_line(line: &str) -> Result<TemplateAtom> {
    let b = line.as_bytes();
    if b.len() < 54 {
        bail!("Template ATOM line too short: {:?}", line);
    }
    let match_mode: i16 = std::str::from_utf8(&b[6..11])?.trim().parse()?;
    if !((-1..=8).contains(&match_mode) || (100..=107).contains(&match_mode)) {
        bail!("Invalid template match_mode {} in {:?}", match_mode, line);
    }
    let atom_name = encode_pdb_atom_name(&b[12..16]);
    let primary_res = encode_res_name_raw(&b[17..20]);
    let c1 = b[20];
    let c2 = b[21];
    let chain_id = if (c1 == b' ' || c1 == 0) && (c2 == b' ' || c2 == 0) {
        pack_chain_id(b' ', b'0')
    } else {
        pack_chain_id(c1, c2)
    };
    let res_seq: i32 = std::str::from_utf8(&b[22..26])?.trim().parse()?;
    let x: f64 = std::str::from_utf8(&b[30..38])?.trim().parse()?;
    let y: f64 = std::str::from_utf8(&b[38..46])?.trim().parse()?;
    let z: f64 = std::str::from_utf8(&b[46..54])?.trim().parse()?;

    let mut res_names = vec![primary_res];
    if b.len() > 54 {
        // Columns 55..61 (0-indexed 54..61): extra single-letter residue codes
        let end_letters = b.len().min(61);
        for &ch in &b[54..end_letters] {
            if ch.is_ascii_alphabetic() {
                if let Some(aa3) = aa1_to_aa3(ch.to_ascii_uppercase()) {
                    res_names.push(aa3);
                }
            }
        }
    }
    let dist_weight = if b.len() > 61 {
        let tail = std::str::from_utf8(&b[61..])?.trim();
        if let Some(tok) = tail.split_whitespace().next() {
            // PyJess parses distWeight as float (f32) then casts to double
            tok.parse::<f32>().unwrap_or(0.0) as f64
        } else {
            0.0
        }
    } else {
        0.0
    };

    Ok(TemplateAtom {
        match_mode,
        atom_name,
        res_names,
        chain_id,
        res_seq,
        x,
        y,
        z,
        dist_weight,
    })
}

fn extract_ec_tokens(s: &str, out: &mut Vec<String>) {
    // Match [1-7](\.(-|\d+|n\d+)){3}
    for part in s.split(|c: char| c == ',' || c == ';' || c.is_whitespace()) {
        let p = part.trim();
        let segs: Vec<&str> = p.split('.').collect();
        if segs.len() == 4
            && segs[0].len() == 1
            && matches!(segs[0].as_bytes()[0], b'1'..=b'7')
            && segs[1..].iter().all(|seg| {
                *seg == "-"
                    || (!seg.is_empty() && seg.bytes().all(|c| c.is_ascii_digit()))
                    || (seg.len() > 1
                        && seg.as_bytes()[0] == b'n'
                        && seg.as_bytes()[1..].iter().all(|c| c.is_ascii_digit()))
            })
        {
            if !out.iter().any(|x| x == p) {
                out.push(p.to_string());
            }
        }
    }
}

fn extract_cath_tokens(s: &str, out: &mut Vec<String>) {
    for part in s.split(|c: char| c == ',' || c == ';' || c.is_whitespace()) {
        let p = part.trim();
        let segs: Vec<&str> = p.split('.').collect();
        if segs.len() == 4
            && segs[0].len() == 1
            && matches!(segs[0].as_bytes()[0], b'1'..=b'4' | b'6')
            && segs[1..]
                .iter()
                .all(|seg| *seg == "-" || (!seg.is_empty() && seg.bytes().all(|c| c.is_ascii_digit())))
        {
            if !out.iter().any(|x| x == p) {
                out.push(p.to_string());
            }
        }
    }
}

pub fn load_template_file(
    path: &Path,
    ann_db: Option<&AnnotationDb>,
    with_annotations: bool,
) -> Result<Template> {
    let text = fs::read_to_string(path)
        .with_context(|| format!("Failed to read template {}", path.display()))?;
    parse_template_str(&text, ann_db, with_annotations)
        .with_context(|| format!("Failed to parse template {}", path.display()))
}

pub fn parse_template_str(
    text: &str,
    ann_db: Option<&AnnotationDb>,
    with_annotations: bool,
) -> Result<Template> {
    let mut pdb_id: Option<String> = None;
    let mut mcsa_id: Option<i32> = None;
    let mut template_id_string: Option<String> = None;
    let mut cluster: Option<ClusterInfo> = None;
    let mut uniprot_id: Option<String> = None;
    let mut organism: Option<String> = None;
    let mut organism_id: Option<String> = None;
    let mut resolution: Option<f64> = None;
    let mut experimental_method: Option<String> = None;
    let mut enzyme_description: Option<String> = None;
    let mut represented_sites: Option<i32> = None;
    let mut ec: Vec<String> = Vec::new();
    let mut cath: Vec<String> = Vec::new();
    let mut atoms: Vec<TemplateAtom> = Vec::new();
    let mut seen_lines: FxHashSet<&str> = FxHashSet::default();

    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.starts_with("REMARK") {
            let tokens: Vec<&str> = trimmed.split_whitespace().collect();
            if tokens.len() < 3 {
                continue;
            }
            let val_up = tokens[2].to_ascii_uppercase();
            if matches!(val_up.as_str(), "NONE" | "?" | "NAN" | "NA") {
                continue;
            }
            match tokens[1] {
                "ID" => template_id_string = Some(tokens[2].to_string()),
                "PDB_ID" => pdb_id = Some(tokens[2].to_ascii_lowercase()),
                "UNIPROT_ID" => uniprot_id = Some(tokens[2].to_string()),
                "MCSA_ID" => mcsa_id = tokens[2].parse().ok(),
                "CLUSTER" => {
                    let parts: Vec<i32> = tokens[2]
                        .split('_')
                        .filter_map(|s| s.parse().ok())
                        .collect();
                    if parts.len() == 3 {
                        cluster = Some(ClusterInfo {
                            id: parts[0],
                            member: parts[1],
                            size: parts[2],
                        });
                    }
                }
                "ORGANISM_NAME" => organism = Some(tokens[2..].join(" ")),
                "ORGANISM_ID" => organism_id = Some(tokens[2].to_string()),
                "RESOLUTION" => resolution = tokens[2].parse().ok(),
                "EXPERIMENTAL_METHOD" => experimental_method = Some(tokens[2..].join(" ")),
                "ENZYME" => enzyme_description = Some(tokens[2..].join(" ")),
                "REPRESENTING" => represented_sites = tokens[2].parse().ok(),
                "EC" => extract_ec_tokens(tokens[2], &mut ec),
                "CATH" => extract_cath_tokens(tokens[2], &mut cath),
                _ => {}
            }
        } else if trimmed.starts_with("ATOM") {
            if !seen_lines.insert(line) {
                bail!("Duplicate ATOM line in template");
            }
            atoms.push(parse_template_atom_line(line)?);
        } else if trimmed.starts_with("HETATM") {
            bail!("Template contains unsupported HETATM record");
        }
    }

    if atoms.is_empty() || atoms.len() % 3 != 0 {
        bail!("Template atom count {} is not a positive multiple of 3", atoms.len());
    }

    let mut residues = Vec::with_capacity(atoms.len() / 3);
    let mut it = atoms.into_iter();
    while let (Some(a0), Some(a1), Some(a2)) = (it.next(), it.next(), it.next()) {
        residues.push(TemplateResidue::from_triplet([a0, a1, a2])?);
    }

    // PyJess dimension = count of unique (resSeq, chainID)
    let mut uniq_res: FxHashSet<(i32, u16)> = FxHashSet::default();
    for r in &residues {
        for a in &r.atoms {
            uniq_res.insert((a.res_seq, a.chain_id));
        }
    }
    let dimension = uniq_res.len();
    let effective_size = residues
        .iter()
        .filter(|r| r.specific() && !r.backbone())
        .count();
    let first_chain = residues[0].chain_id();
    let multimeric = residues.iter().any(|r| r.chain_id() != first_chain);
    let relative_order = if multimeric {
        vec![0]
    } else {
        let nums: Vec<i32> = residues.iter().map(|r| r.res_seq()).collect();
        ranked_argsort(&nums)
    };

    let id = match (&template_id_string, &cluster) {
        (Some(tid), Some(cl)) => format!(
            "{}-residues-{}_cluster_{}-{}-{}",
            residues.len(),
            tid,
            cl.id,
            cl.member,
            cl.size
        ),
        _ => pdb_id.clone().unwrap_or_else(|| "template".to_string()),
    };

    let mut tpl = Template {
        id,
        pdb_id,
        mcsa_id,
        template_id_string,
        cluster,
        uniprot_id,
        organism,
        organism_id,
        resolution,
        experimental_method,
        enzyme_description,
        represented_sites,
        ec,
        cath,
        residues,
        dimension,
        effective_size,
        multimeric,
        relative_order,
        annotation: None,
    };

    if let Some(db) = ann_db {
        db.add_ec_cath(&mut tpl);
        if with_annotations && tpl.pdb_id.is_some() && tpl.mcsa_id.is_some() {
            if let Ok(ann) = db.derive_mcsa_annotation(&tpl) {
                tpl.annotation = Some(ann);
            }
        }
    }

    Ok(tpl)
}

fn collect_pdb_files_recursive(dir: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    let mut entries: Vec<PathBuf> = fs::read_dir(dir)
        .with_context(|| format!("Failed to read directory {}", dir.display()))?
        .filter_map(|e| e.ok().map(|x| x.path()))
        .collect();
    entries.sort();
    for p in entries {
        if p.is_dir() {
            collect_pdb_files_recursive(&p, out)?;
        } else if p.extension().and_then(|s| s.to_str()) == Some("pdb") {
            out.push(p);
        }
    }
    Ok(())
}

/// Load all `.pdb` templates recursively in parallel with Rayon.
pub fn load_templates_from_dir(
    template_dir: &Path,
    data_dir: Option<&Path>,
    with_annotations: bool,
) -> Result<(Vec<Template>, ModelEnsemble)> {
    use rayon::prelude::*;

    if !template_dir.is_dir() {
        bail!(
            "Template directory {} does not exist or is not a directory",
            template_dir.display()
        );
    }
    let resolved_data_dir = data_dir
        .map(PathBuf::from)
        .unwrap_or_else(default_enzymm_data_dir);

    let ensemble =
        ModelEnsemble::load_from_json(&resolved_data_dir.join("logistic_regression_models.json"))?;
    let ann_db = if resolved_data_dir.join("MCSA_EC_mapping.json").is_file() {
        Some(AnnotationDb::load_from_dir(&resolved_data_dir)?)
    } else {
        None
    };

    let mut files = Vec::new();
    collect_pdb_files_recursive(template_dir, &mut files)?;

    let templates: Result<Vec<Template>> = files
        .par_iter()
        .map(|p| load_template_file(p, ann_db.as_ref(), with_annotations))
        .collect();

    Ok((templates?, ensemble))
}

pub fn default_enzymm_data_dir() -> PathBuf {
    if let Ok(d) = std::env::var("ENZYMM_DATA_DIR") {
        return PathBuf::from(d);
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent().and_then(|p| p.parent()) {
            let p = parent.join("data");
            if p.join("logistic_regression_models.json").is_file() {
                return p;
            }
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let p = PathBuf::from(home).join(".cache/fastbio/enzymm-fast/data");
        if p.join("logistic_regression_models.json").is_file() {
            return p;
        }
    }
    PathBuf::from("data")
}

pub fn default_enzymm_template_dir() -> PathBuf {
    if let Ok(d) = std::env::var("ENZYMM_TEMPLATE_DIR") {
        return PathBuf::from(d);
    }
    default_enzymm_data_dir().join("jess_templates_20230210")
}

pub fn default_pack_path() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("ENZYMM_FAST_PACK") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let p1 = dir.join("mcsa_templates.ezm");
            if p1.is_file() {
                return Some(p1);
            }
            if let Some(parent) = dir.parent() {
                let p2 = parent.join("data").join("mcsa_templates.ezm");
                if p2.is_file() {
                    return Some(p2);
                }
            }
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        for rel in [
            ".cache/fastbio/enzymm-fast/mcsa_templates.ezm",
            ".local/share/fastbio/enzymm-fast/data/mcsa_templates.ezm",
        ] {
            let p = PathBuf::from(&home).join(rel);
            if p.is_file() {
                return Some(p);
            }
        }
    }
    None
}
