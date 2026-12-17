use crate::matcher::EvaluatedMatch;
use crate::pdb::{
    decode_atom_name_pdb4, decode_res_name, unpack_chain_id, Atom, Molecule,
};
use crate::template::{aa3_to_aa1, Template};
use anyhow::{Context, Result};
use rustc_hash::{FxHashMap, FxHashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::Path;

/// Format float rounded to `ndigits` decimal places matching Python's `str(round(x, 5))` (no trailing zeros except `.0`).
pub fn fmt_py_round(val: f64, ndigits: i32) -> String {
    let factor = 10f64.powi(ndigits);
    let rounded = (val * factor).round() / factor;
    let rounded = if rounded == 0.0 { 0.0 } else { rounded };
    let s = format!("{:.*}", ndigits as usize, rounded);
    if s.contains('.') {
        let trimmed = s.trim_end_matches('0');
        if trimmed.ends_with('.') {
            format!("{}0", trimmed)
        } else {
            trimmed.to_string()
        }
    } else {
        s
    }
}

pub fn fmt_py_float(val: f64) -> String {
    if val.fract() == 0.0 {
        format!("{:.1}", val)
    } else {
        format!("{}", val)
    }
}

#[inline]
fn py_bool(b: bool) -> &'static str {
    if b {
        "True"
    } else {
        "False"
    }
}

/// Optional P2Rank / prank-rs pocket predictions for pocket-gated EnzyMM catalytic calls.
#[derive(Debug, Clone)]
pub struct PocketResidues {
    /// Map from `(chain, res_seq)` -> list of pocket ranks containing that residue.
    pub residue_to_pockets: FxHashMap<(String, i32), Vec<usize>>,
}

impl PocketResidues {
    /// Load a P2Rank / `prank-rs` `*_predictions.csv` file (`residue_ids` column formatted as `A_179 A_204 ...`).
    pub fn load_p2rank_csv(path: &Path) -> Result<Self> {
        let txt = fs::read_to_string(path)
            .with_context(|| format!("Failed to read P2Rank CSV {}", path.display()))?;
        let mut lines = txt.lines();
        let header = lines
            .next()
            .ok_or_else(|| anyhow::anyhow!("Empty P2Rank CSV {}", path.display()))?;
        let cols: Vec<&str> = header.split(',').map(|s| s.trim()).collect();
        let rank_col = cols.iter().position(|&c| c == "rank").unwrap_or(1);
        let res_col = cols
            .iter()
            .position(|&c| c == "residue_ids")
            .ok_or_else(|| anyhow::anyhow!("Missing residue_ids column in {}", path.display()))?;

        let mut map: FxHashMap<(String, i32), Vec<usize>> = FxHashMap::default();
        for line in lines {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let fields: Vec<&str> = trimmed.split(',').collect();
            if fields.len() <= res_col {
                continue;
            }
            let rank: usize = fields[rank_col].trim().parse().unwrap_or(0);
            for tok in fields[res_col].split_whitespace() {
                if let Some((ch, num_s)) = tok.rsplit_once('_') {
                    if let Ok(num) = num_s.parse::<i32>() {
                        map.entry((ch.to_string(), num)).or_default().push(rank);
                    }
                }
            }
        }
        Ok(Self {
            residue_to_pockets: map,
        })
    }

    pub fn count_in_pocket(&self, matched_residues: &[(String, String, i32)]) -> (usize, Vec<usize>) {
        let mut in_any = 0usize;
        let mut ranks: FxHashSet<usize> = FxHashSet::default();
        for (_, ch, res_seq) in matched_residues {
            if let Some(rs) = self.residue_to_pockets.get(&(ch.clone(), *res_seq)) {
                in_any += 1;
                for &r in rs {
                    ranks.insert(r);
                }
            }
        }
        let mut rank_list: Vec<usize> = ranks.into_iter().collect();
        rank_list.sort_unstable();
        (in_any, rank_list)
    }
}

pub const TSV_HEADER: &str = "query_id\tpairwise_distance\tmatch_index\ttemplate_pdb_id\ttemplate_pdb_chains\ttemplate_cluster_id\ttemplate_cluster_member\ttemplate_cluster_size\ttemplate_effective_size\ttemplate_dimension\ttemplate_mcsa_id\ttemplate_uniprot_id\ttemplate_ec\ttemplate_cath\ttemplate_multimeric\tquery_multimeric\tquery_atom_count\tquery_residue_count\trmsd\tlog_evalue\torientation\tpreserved_order\tcompleteness\tpredicted_correct\tmatched_residues\tnumber_of_mutated_residues\tnumber_of_side_chain_residues_(template,reference)\tnumber_of_metal_ligands_(template,reference)\tnumber_of_ptm_residues_(template, reference)\ttotal_reference_residues";

pub fn write_results_tsv(
    out_path: &Path,
    command_line: &str,
    molecules: &[Molecule],
    all_matches: &[Vec<EvaluatedMatch>],
    templates: &[Template],
    pockets: Option<&FxHashMap<String, PocketResidues>>,
    min_pocket_residues: usize,
) -> Result<usize> {
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let f = File::create(out_path)
        .with_context(|| format!("Failed to create output TSV {}", out_path.display()))?;
    let mut w = BufWriter::with_capacity(1 << 20, f);

    writeln!(w, "# Command: {}", command_line)?;
    let mut wrote_header = false;
    let mut total_written = 0usize;

    for (mol, matches) in molecules.iter().zip(all_matches.iter()) {
        let pocket_info = pockets.and_then(|pm| pm.get(&mol.id));
        let mut local_idx = 0usize;

        for m in matches {
            let pocket_cols = if let Some(pk) = pocket_info {
                let (cnt, ranks) = pk.count_in_pocket(&m.matched_residues);
                if cnt < min_pocket_residues {
                    continue;
                }
                let r_str: Vec<String> = ranks.iter().map(|r| r.to_string()).collect();
                Some((cnt, r_str.join(",")))
            } else {
                None
            };

            local_idx += 1;
            if !wrote_header {
                writeln!(w, "# Enzymm-Fast Version {} (EnzyMM 0.3.1 / PyJess 0.9.1 exact parity)", env!("CARGO_PKG_VERSION"))?;
                if pockets.is_some() {
                    writeln!(w, "{}\tin_pocket_residues\tpocket_ranks", TSV_HEADER)?;
                } else {
                    writeln!(w, "{}", TSV_HEADER)?;
                }
                wrote_header = true;
            }

            let tpl = &templates[m.tpl_idx];
            let (cl_id, cl_mem, cl_sz) = match tpl.cluster {
                Some(cl) => (cl.id.to_string(), cl.member.to_string(), cl.size.to_string()),
                None => (String::new(), String::new(), String::new()),
            };
            let mcsa_str = tpl.mcsa_id.map(|v| v.to_string()).unwrap_or_default();
            let pred_str = match m.predicted_correct {
                Some(b) => py_bool(b),
                None => "",
            };
            let matched_res_str: String = m
                .matched_residues
                .iter()
                .map(|(rn, ch, num)| format!("{}_{}_{}", rn, ch, num))
                .collect::<Vec<_>>()
                .join(",");

            write!(
                w,
                "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                mol.id,
                fmt_py_float(m.pairwise_distance),
                local_idx,
                tpl.pdb_id.as_deref().unwrap_or(""),
                tpl.pdb_chains_string(),
                cl_id,
                cl_mem,
                cl_sz,
                tpl.effective_size,
                tpl.dimension,
                mcsa_str,
                tpl.uniprot_id.as_deref().unwrap_or(""),
                tpl.ec.join(","),
                tpl.cath.join(","),
                py_bool(tpl.multimeric),
                py_bool(m.query_multimeric),
                mol.atoms.len(),
                mol.query_residue_count,
                fmt_py_round(m.superposition.rmsd, 5),
                fmt_py_round(m.log_evalue, 5),
                fmt_py_round(m.orientation, 5),
                py_bool(m.preserved_order),
                py_bool(m.complete),
                pred_str,
                matched_res_str,
            )?;

            if let Some(ref ann) = tpl.annotation {
                write!(
                    w,
                    "\t{}\t{},{}\t{},{}\t{},{}\t{}",
                    ann.number_of_mutated_residues,
                    ann.number_of_side_chain_residues.0,
                    ann.number_of_side_chain_residues.1,
                    ann.number_of_metal_ligands.0,
                    ann.number_of_metal_ligands.1,
                    ann.number_of_ptm_residues.0,
                    ann.number_of_ptm_residues.1,
                    ann.total_reference_residues,
                )?;
            } else {
                write!(w, "\t\t\t\t\t\t")?;
            }

            if let Some((cnt, ranks)) = pocket_cols {
                writeln!(w, "\t{}\t{}", cnt, ranks)?;
            } else {
                writeln!(w)?;
            }
            total_written += 1;
        }
    }

    w.flush()?;
    Ok(total_written)
}

fn write_pdb_atom(w: &mut impl Write, a: &Atom, coords: [f64; 3]) -> Result<()> {
    let name4 = decode_atom_name_pdb4(&a.name);
    let name_s = std::str::from_utf8(&name4).unwrap_or("    ");
    let res_s = decode_res_name(&a.res_name);
    let (c1, c2) = unpack_chain_id(a.chain_id);
    let elem = [
        if a.element[0] == b'_' { b' ' } else { a.element[0] },
        if a.element[1] == b'_' { b' ' } else { a.element[1] },
    ];
    let elem_s = std::str::from_utf8(&elem).unwrap_or("  ");
    writeln!(
        w,
        "ATOM  {:5} {:4}{}{:<3}{}{}{:4}{}   {:8.3}{:8.3}{:8.3}{:6.2}{:6.2}          {:>2}",
        a.serial,
        name_s,
        a.altloc as char,
        res_s,
        c1 as char,
        c2 as char,
        a.res_seq,
        a.icode as char,
        coords[0],
        coords[1],
        coords[2],
        a.occupancy,
        a.temp_factor,
        elem_s,
    )?;
    Ok(())
}

fn write_template_pdb(
    w: &mut impl Write,
    tpl: &Template,
    sup: Option<&crate::kabsch::Superposition>,
    transform_to_query: bool,
) -> Result<()> {
    writeln!(w, "REMARK TEMPLATE")?;
    if let Some(cl) = tpl.cluster {
        writeln!(w, "REMARK CLUSTER {}_{}_{}", cl.id, cl.member, cl.size)?;
    }
    if let Some(rs) = tpl.represented_sites {
        writeln!(w, "REMARK REPRESENTING {} CATALYTIC SITES", rs)?;
    }
    if let Some(ref tid) = tpl.template_id_string {
        writeln!(w, "REMARK ID {}", tid)?;
    }
    if let Some(mid) = tpl.mcsa_id {
        writeln!(w, "REMARK MCSA_ID {}", mid)?;
    }
    if let Some(ref pid) = tpl.pdb_id {
        writeln!(w, "REMARK PDB_ID {}", pid)?;
    }
    if let Some(ref uid) = tpl.uniprot_id {
        writeln!(w, "REMARK UNIPROT_ID {}", uid)?;
    }
    if !tpl.ec.is_empty() {
        writeln!(w, "REMARK EC {}", tpl.ec.join(","))?;
    }
    if !tpl.cath.is_empty() {
        writeln!(w, "REMARK CATH {}", tpl.cath.join(","))?;
    }
    if let Some(ref desc) = tpl.enzyme_description {
        writeln!(w, "REMARK ENZYME {}", desc)?;
    }
    if let Some(ref meth) = tpl.experimental_method {
        writeln!(w, "REMARK EXPERIMENTAL_METHOD {}", meth)?;
    }
    if let Some(res) = tpl.resolution {
        writeln!(w, "REMARK RESOLUTION {}", res)?;
    }
    if let Some(ref org) = tpl.organism {
        writeln!(w, "REMARK ORGANISM_NAME {}", org)?;
    }
    if let Some(ref oid) = tpl.organism_id {
        writeln!(w, "REMARK ORGANISM_ID {}", oid)?;
    }
    writeln!(w, "REMARK PDB_ID {}", tpl.id)?;

    for r in &tpl.residues {
        for a in &r.atoms {
            let coords = if transform_to_query {
                sup.unwrap().transform_tpl_to_query([a.x, a.y, a.z])
            } else {
                [a.x, a.y, a.z]
            };
            let name4 = decode_atom_name_pdb4(&a.atom_name);
            let name_s = std::str::from_utf8(&name4).unwrap_or("    ");
            let res_s = decode_res_name(&a.res_names[0]);
            let (c1, c2) = unpack_chain_id(a.chain_id);
            let mut extra = [b' '; 7];
            for (k, rn) in a.res_names.iter().skip(1).take(6).enumerate() {
                extra[k + 1] = aa3_to_aa1(rn);
            }
            let extra_s = std::str::from_utf8(&extra).unwrap_or("       ");
            writeln!(
                w,
                "ATOM  {:5} {:4} {:3}{}{}{:4}    {:8.3}{:8.3}{:8.3}{}{:4.2}",
                a.match_mode,
                name_s,
                res_s,
                c1 as char,
                c2 as char,
                a.res_seq,
                coords[0],
                coords[1],
                coords[2],
                extra_s,
                a.dist_weight
            )?;
        }
    }
    Ok(())
}

/// Write PDB match output files matching EnzyMM's `--pdbs`, `--include-query`, `--include-template`, `--transform`.
pub fn write_matches_pdbs(
    out_dir: &Path,
    molecules: &[Molecule],
    all_matches: &[Vec<EvaluatedMatch>],
    templates: &[Template],
    include_query: bool,
    include_template: bool,
    transform: bool,
) -> Result<()> {
    fs::create_dir(out_dir)
        .with_context(|| format!("Failed to create PDB output dir {}", out_dir.display()))?;

    let write_group = |filename: &str, mol: &Molecule, matches: &[&EvaluatedMatch]| -> Result<()> {
        if matches.is_empty() {
            return Ok(());
        }
        let f = OpenOptions::new()
            .create(true)
            .append(true)
            .open(out_dir.join(format!("{}_matches.pdb", filename)))?;
        let mut w = BufWriter::new(f);

        if include_query {
            writeln!(w, "MODEL        0")?;
            writeln!(w, "REMARK MOLECULE_ID {}", mol.id)?;
            if transform {
                writeln!(w, "REMARK TEMPLATE COORDINATE FRAME")?;
            } else {
                writeln!(w, "REMARK QUERY COORDINATE FRAME")?;
            }
            let sup0 = &matches[0].superposition;
            for a in &mol.atoms {
                let c = if transform {
                    sup0.transform_query_to_tpl([a.x, a.y, a.z])
                } else {
                    [a.x, a.y, a.z]
                };
                write_pdb_atom(&mut w, a, c)?;
            }
            writeln!(w, "ENDMDL\n")?;
        }

        let mut model_idx = 1usize;
        for m in matches {
            let tpl = &templates[m.tpl_idx];
            let pred_s = match m.predicted_correct {
                Some(b) => py_bool(b),
                None => "None",
            };
            writeln!(w, "MODEL        {}", model_idx)?;
            writeln!(w, "REMARK {} MATCH {} {}", pred_s, mol.id, m.match_index)?;
            if transform {
                writeln!(w, "REMARK TEMPLATE COORDINATE FRAME")?;
            } else {
                writeln!(w, "REMARK QUERY COORDINATE FRAME")?;
            }
            writeln!(
                w,
                "REMARK TEMPLATE_PDB {}_{}",
                tpl.pdb_id.as_deref().unwrap_or("None"),
                tpl.pdb_chains_string()
            )?;
            if let Some(cl) = tpl.cluster {
                writeln!(w, "REMARK TEMPLATE CLUSTER {}_{}_{}", cl.id, cl.member, cl.size)?;
            }
            if tpl.represented_sites.is_some() {
                if let Some(ref tid) = tpl.template_id_string {
                    writeln!(w, "REMARK TEMPLATE RESIDUES {}", tid)?;
                }
            }
            writeln!(w, "REMARK MOLECULE_ID {}", mol.id)?;
            writeln!(w, "REMARK MATCH INDEX {}", m.match_index)?;
            writeln!(
                w,
                "REMARK {} {:5.3} {} Det={:4.1} log(E)~ {:4.2}",
                mol.id,
                m.superposition.rmsd,
                tpl.id,
                m.superposition.determinant(),
                m.log_evalue
            )?;
            for &ai in &m.atom_indices {
                let a = &mol.atoms[ai as usize];
                let c = if transform {
                    m.superposition.transform_query_to_tpl([a.x, a.y, a.z])
                } else {
                    [a.x, a.y, a.z]
                };
                write_pdb_atom(&mut w, a, c)?;
            }
            writeln!(w, "ENDMDL\n")?;
            model_idx += 1;
        }

        if include_template {
            for m in matches {
                let tpl = &templates[m.tpl_idx];
                writeln!(w, "MODEL        {}", model_idx)?;
                if transform {
                    writeln!(w, "REMARK TEMPLATE COORDINATE FRAME")?;
                } else {
                    writeln!(w, "REMARK QUERY COORDINATE FRAME")?;
                }
                write_template_pdb(&mut w, tpl, Some(&m.superposition), !transform)?;
                writeln!(w, "ENDMDL\n")?;
                model_idx += 1;
            }
        }
        w.flush()?;
        Ok(())
    };

    if transform {
        let mut by_tpl_pdb: FxHashMap<String, Vec<(usize, Vec<&EvaluatedMatch>)>> =
            FxHashMap::default();
        for (mi, matches) in all_matches.iter().enumerate() {
            let mut per_pdb: FxHashMap<String, Vec<&EvaluatedMatch>> = FxHashMap::default();
            for m in matches {
                let pid = templates[m.tpl_idx]
                    .pdb_id
                    .clone()
                    .unwrap_or_else(|| "template".to_string());
                per_pdb.entry(pid).or_default().push(m);
            }
            for (pid, list) in per_pdb {
                by_tpl_pdb.entry(pid).or_default().push((mi, list));
            }
        }
        for (pid, groups) in by_tpl_pdb {
            for (mi, list) in groups {
                write_group(&pid, &molecules[mi], &list)?;
            }
        }
    } else {
        for (mol, matches) in molecules.iter().zip(all_matches.iter()) {
            let refs: Vec<&EvaluatedMatch> = matches.iter().collect();
            write_group(&mol.id, mol, &refs)?;
        }
    }

    Ok(())
}
