pub mod bonds;
pub mod coupling;
pub mod determinants;
pub mod energy;
pub mod group;
pub mod ligand;
pub mod math;
pub mod output;
pub mod params;
pub mod pdb;
pub mod profile;
pub mod protonate;
pub mod spatial;

use std::path::{Path, PathBuf};

use crate::bonds::{add_pi_electron_info, find_bonds};
use crate::coupling::identify_non_covalently_coupled_groups;
use crate::determinants::calculate_conformation_pka;
use crate::group::{extract_groups, Conformation};
use crate::ligand::assign_all_ligand_sybyl_types;
use crate::output::format_pka_file;
use crate::params::Parameters;
use crate::pdb::parse_structure;
use crate::profile::average_of_conformations;
use crate::protonate::protonate_all;

#[derive(Debug, Clone)]
pub struct Options {
    pub reference: String,
    pub ph: f64,
    pub window: [f64; 3],
    pub grid: [f64; 3],
    pub chains: Option<Vec<String>>,
    pub titrate_only: Option<Vec<(String, i32, char)>>,
    pub display_coupled_residues: bool,
    pub keep_protons: bool,
    pub protonate_all: bool,
    pub quiet: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            reference: "neutral".to_string(),
            ph: 7.0,
            window: [0.0, 14.0, 1.0],
            grid: [0.0, 14.0, 0.1],
            chains: None,
            titrate_only: None,
            display_coupled_residues: false,
            keep_protons: false,
            protonate_all: false,
            quiet: false,
        }
    }
}

pub struct PkaResult {
    pub name: String,
    pub average: Conformation,
    pub pka_text: String,
    pub output_filename: String,
}

pub fn run_pdb_str(
    content: &str,
    name: &str,
    params: &Parameters,
    options: &Options,
) -> Result<PkaResult, String> {
    run_structure_str(content, name, false, params, options)
}

pub fn run_structure_str(
    content: &str,
    name: &str,
    is_cif: bool,
    params: &Parameters,
    options: &Options,
) -> Result<PkaResult, String> {
    let mut mol = parse_structure(
        content,
        name,
        is_cif,
        params,
        options.keep_protons,
        options.chains.as_deref(),
    )?;

    for conf in &mut mol.conformations {
        find_bonds(conf);
        assign_all_ligand_sybyl_types(&mut conf.atoms);
        add_pi_electron_info(&mut conf.atoms);
        if options.protonate_all {
            protonate_all(conf);
        }
        extract_groups(conf, params, options.titrate_only.as_deref());
        conf.sort_atoms();
        conf.find_covalently_coupled_groups(params);
    }

    for conf in &mut mol.conformations {
        calculate_conformation_pka(conf, params);
    }

    for conf in &mut mol.conformations {
        identify_non_covalently_coupled_groups(conf, params, options.display_coupled_residues);
    }

    let average = average_of_conformations(&mol.conformations);
    let pka_text = format_pka_file(
        &average,
        params,
        &options.reference,
        options.window,
        options.grid,
        options.display_coupled_residues,
    );

    let output_filename = if !params.output_file_tag.is_empty() {
        format!("{}_{}.pka", mol.name, params.output_file_tag)
    } else if options.display_coupled_residues {
        format!("{}_alt_state.pka", mol.name)
    } else {
        format!("{}.pka", mol.name)
    };

    Ok(PkaResult {
        name: mol.name,
        average,
        pka_text,
        output_filename,
    })
}

pub fn run_pdb_file(
    path: &Path,
    params: &Parameters,
    options: &Options,
    out_dir: Option<&Path>,
) -> Result<(PathBuf, PkaResult), String> {
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .ok_or_else(|| format!("invalid input path: {}", path.display()))?;
    let is_cif = path
        .extension()
        .and_then(|s| s.to_str())
        .map(|e| e.eq_ignore_ascii_case("cif") || e.eq_ignore_ascii_case("mmcif"))
        .unwrap_or(false);
    let content = std::fs::read_to_string(path)
        .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    let res = run_structure_str(&content, stem, is_cif, params, options)?;
    let out_path = match out_dir {
        Some(dir) => dir.join(&res.output_filename),
        None => PathBuf::from(&res.output_filename),
    };
    std::fs::write(&out_path, &res.pka_text)
        .map_err(|e| format!("failed to write {}: {e}", out_path.display()))?;
    Ok((out_path, res))
}

pub fn parse_titrate_only(spec: &str) -> Result<Vec<(String, i32, char)>, String> {
    let mut out = Vec::new();
    for item in spec.split(',') {
        let mut parts = item.split(':');
        let chain = parts
            .next()
            .ok_or_else(|| format!("invalid residue string: \"{item}\""))?;
        let res_str = parts
            .next()
            .ok_or_else(|| format!("invalid residue string: \"{item}\""))?;
        if parts.next().is_some() {
            return Err(format!("invalid residue string: \"{item}\""));
        }
        let (res_num, icode) = match res_str.parse::<i32>() {
            Ok(n) => (n, ' '),
            Err(_) => {
                if res_str.len() < 2 {
                    return Err(format!("invalid residue number: \"{item}\""));
                }
                let ic = res_str.chars().last().unwrap();
                let n: i32 = res_str[..res_str.len() - ic.len_utf8()]
                    .parse()
                    .map_err(|_| format!("invalid residue number: \"{item}\""))?;
                (n, ic)
            }
        };
        out.push((chain.to_string(), res_num, icode));
    }
    Ok(out)
}
