//! RAxML 8.2.12 compatible output writers (`RAxML_info`, `RAxML_bestTree`, `RAxML_result`,
//! `RAxML_bootstrap`, `RAxML_bipartitions`, `RAxML_bipartitionsBranchLabels`, `RAxML_log`,
//! `RAxML_distances`, `RAxML_parsimonyTree`).

use crate::aa_models::{AA_LETTERS, DNA_LETTERS};
use crate::alignment::{Alignment, DataType};
use crate::cli::{Algorithm, CliConfig, VERSION_BANNER};
use crate::search::SearchResult;
use crate::simd::SimdLevel;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

pub fn output_path(work_dir: &Path, kind: &str, run_id: &str) -> PathBuf {
    work_dir.join(format!("RAxML_{kind}.{run_id}"))
}

/// Fail-closed check matching RAxML 8.2.12: refuse to overwrite existing output files for `run_id`.
pub fn check_no_existing_outputs(work_dir: &Path, run_id: &str) -> Result<(), String> {
    let info = output_path(work_dir, "info", run_id);
    if info.exists() {
        return Err(format!(
            "RAxML output files with the run ID <{run_id}> already exist \nin directory {}/ ...... exiting",
            work_dir.display()
        ));
    }
    Ok(())
}

pub fn write_outputs(
    cfg: &CliConfig,
    aln: Option<&Alignment>,
    taxa: &[String],
    res: &SearchResult,
    simd: SimdLevel,
    elapsed_secs: f64,
) -> Result<(), String> {
    fs::create_dir_all(&cfg.work_dir).map_err(|e| {
        format!(
            "Error: cannot create output directory '{}': {e}",
            cfg.work_dir.display()
        )
    })?;
    let run_id = cfg.run_id.as_deref().unwrap();

    // Resolve outgroup taxon indices if requested
    let mut og_indices = Vec::new();
    for og_name in &cfg.outgroup {
        let idx = taxa
            .iter()
            .position(|t| t == og_name)
            .ok_or_else(|| format!("Error: outgroup taxon '{og_name}' not found in alignment"))?;
        og_indices.push(idx);
    }

    let mut info = String::new();
    info.push_str(VERSION_BANNER);
    let _ = writeln!(
        info,
        "Backend: {}",
        match &res.gpu_info {
            Some((dev, flav, vram)) => format!("CUDA ({dev}, {flav}, {vram:.1} MiB VRAM)"),
            None => format!("CPU ({}, {} thread(s), 0.0 MiB VRAM)", simd.name(), cfg.threads),
        }
    );
    if let Some(a) = aln {
        let _ = writeln!(
            info,
            "\nAlignment has {} distinct alignment patterns\n",
            a.n_patterns
        );
        let _ = writeln!(
            info,
            "Proportion of gaps and completely undetermined characters in this alignment: {:.2}%\n",
            a.gap_prop * 100.0
        );
    }
    let _ = writeln!(info, "RAxML was called as follows:\n\n{}\n", cfg.raw_cmdline);

    match cfg.algorithm {
        Algorithm::EvalFixedTree => {
            let p_res = output_path(&cfg.work_dir, "result", run_id);
            let p_log = output_path(&cfg.work_dir, "log", run_id);
            let nwk = format!("{}\n", res.best_tree.to_newick(taxa, &og_indices, None, false));
            fs::write(&p_res, &nwk)
                .map_err(|e| format!("Error writing '{}': {e}", p_res.display()))?;
            write_log_file(&p_log, &res.log_entries)?;

            let _ = writeln!(info, "Overall Time for Tree Evaluation {:.6}", elapsed_secs);
            let _ = writeln!(info, "Final GAMMA  likelihood: {:.6}", res.best_lnl);
            let _ = writeln!(info, "Final GAMMA-based Score of best tree {:.6}\n", res.best_lnl);
            write_model_summary(&mut info, res);
            let _ = writeln!(info, "Final tree written to:                 {}", p_res.display());
            let _ = writeln!(info, "Execution Log File written to:         {}", p_log.display());
        }

        Algorithm::RapidHillClimb => {
            let p_best = output_path(&cfg.work_dir, "bestTree", run_id);
            let p_res = output_path(&cfg.work_dir, "result", run_id);
            let p_log = output_path(&cfg.work_dir, "log", run_id);
            let nwk = format!("{}\n", res.best_tree.to_newick(taxa, &og_indices, None, false));
            fs::write(&p_best, &nwk)
                .map_err(|e| format!("Error writing '{}': {e}", p_best.display()))?;
            fs::write(&p_res, &nwk)
                .map_err(|e| format!("Error writing '{}': {e}", p_res.display()))?;
            write_log_file(&p_log, &res.log_entries)?;
            if let Some(ref pt) = res.parsimony_tree {
                let p_pars = output_path(&cfg.work_dir, "parsimonyTree", run_id);
                let pnwk = format!("{}\n", pt.to_newick(taxa, &og_indices, None, false));
                let _ = fs::write(&p_pars, pnwk);
            }

            let _ = writeln!(
                info,
                "Inference[0] final GAMMA-based Likelihood: {:.6} tree written to file {}\n",
                res.best_lnl,
                p_res.display()
            );
            let _ = writeln!(
                info,
                "Final GAMMA-based Score of best tree {:.6}\n",
                res.best_lnl
            );
            write_model_summary(&mut info, res);
            let _ = writeln!(
                info,
                "Best-scoring ML tree written to: {}",
                p_best.display()
            );
            let _ = writeln!(
                info,
                "\nOverall execution time: {:.6} secs",
                elapsed_secs
            );
        }

        Algorithm::RapidBootstrapMl => {
            let p_boot = output_path(&cfg.work_dir, "bootstrap", run_id);
            let p_best = output_path(&cfg.work_dir, "bestTree", run_id);
            let p_bip = output_path(&cfg.work_dir, "bipartitions", run_id);
            let p_bipl = output_path(&cfg.work_dir, "bipartitionsBranchLabels", run_id);
            let p_log = output_path(&cfg.work_dir, "log", run_id);

            let mut boot_buf = String::new();
            for bt in &res.bootstrap_trees {
                boot_buf.push_str(&bt.to_newick(taxa, &og_indices, None, false));
                boot_buf.push('\n');
            }
            fs::write(&p_boot, &boot_buf)
                .map_err(|e| format!("Error writing '{}': {e}", p_boot.display()))?;

            let best_nwk = format!("{}\n", res.best_tree.to_newick(taxa, &og_indices, None, false));
            fs::write(&p_best, &best_nwk)
                .map_err(|e| format!("Error writing '{}': {e}", p_best.display()))?;

            let bip_nwk = format!(
                "{}\n",
                res.best_tree
                    .to_newick(taxa, &og_indices, res.bipartition_support.as_ref(), false)
            );
            fs::write(&p_bip, &bip_nwk)
                .map_err(|e| format!("Error writing '{}': {e}", p_bip.display()))?;

            let bipl_nwk = format!(
                "{}\n",
                res.best_tree
                    .to_newick(taxa, &og_indices, res.bipartition_support.as_ref(), true)
            );
            fs::write(&p_bipl, &bipl_nwk)
                .map_err(|e| format!("Error writing '{}': {e}", p_bipl.display()))?;
            write_log_file(&p_log, &res.log_entries)?;

            let _ = writeln!(
                info,
                "Executing {} rapid bootstrap inferences and thereafter a thorough ML search\n",
                res.bootstrap_trees.len()
            );
            let _ = writeln!(info, "Final ML Optimization Likelihood: {:.6}", res.best_lnl);
            let _ = writeln!(
                info,
                "Final GAMMA-based Score of best tree {:.6}\n",
                res.best_lnl
            );
            write_model_summary(&mut info, res);
            let _ = writeln!(
                info,
                "All {} bootstrapped trees written to: {}",
                res.bootstrap_trees.len(),
                p_boot.display()
            );
            let _ = writeln!(info, "Best-scoring ML tree written to: {}", p_best.display());
            let _ = writeln!(
                info,
                "Best-scoring ML tree with support values written to: {}",
                p_bip.display()
            );
            let _ = writeln!(
                info,
                "Best-scoring ML tree with support values as branch labels written to: {}",
                p_bipl.display()
            );
            let _ = writeln!(
                info,
                "\nOverall execution time for full ML analysis: {:.6} secs",
                elapsed_secs
            );
        }

        Algorithm::DrawBipartitions => {
            let p_bip = output_path(&cfg.work_dir, "bipartitions", run_id);
            let p_bipl = output_path(&cfg.work_dir, "bipartitionsBranchLabels", run_id);
            let bip_nwk = format!(
                "{}\n",
                res.best_tree
                    .to_newick(taxa, &og_indices, res.bipartition_support.as_ref(), false)
            );
            let bipl_nwk = format!(
                "{}\n",
                res.best_tree
                    .to_newick(taxa, &og_indices, res.bipartition_support.as_ref(), true)
            );
            fs::write(&p_bip, &bip_nwk)
                .map_err(|e| format!("Error writing '{}': {e}", p_bip.display()))?;
            fs::write(&p_bipl, &bipl_nwk)
                .map_err(|e| format!("Error writing '{}': {e}", p_bipl.display()))?;
            let _ = writeln!(
                info,
                "Drew bipartition support from {} trees onto target tree.",
                res.bootstrap_trees.len()
            );
            let _ = writeln!(info, "Bipartitions written to: {}", p_bip.display());
            let _ = writeln!(
                info,
                "Bipartitions branch labels written to: {}",
                p_bipl.display()
            );
        }

        Algorithm::PairwiseDistances => {
            let p_dist = output_path(&cfg.work_dir, "distances", run_id);
            let mut dbuf = String::new();
            for &(i, j, d) in &res.distances {
                let _ = writeln!(dbuf, "{} {} \t {:.6}", taxa[i], taxa[j], d);
            }
            fs::write(&p_dist, &dbuf)
                .map_err(|e| format!("Error writing '{}': {e}", p_dist.display()))?;
            let _ = writeln!(
                info,
                "Pairwise ML distances ({} pairs) written to: {}",
                res.distances.len(),
                p_dist.display()
            );
            let _ = writeln!(info, "Overall execution time: {:.6} secs", elapsed_secs);
        }

        Algorithm::OnlyParsimony => {
            let p_pars = output_path(&cfg.work_dir, "parsimonyTree", run_id);
            let nwk = format!("{}\n", res.best_tree.to_newick(taxa, &og_indices, None, false));
            fs::write(&p_pars, &nwk)
                .map_err(|e| format!("Error writing '{}': {e}", p_pars.display()))?;
            let _ = writeln!(info, "Parsimony tree written to: {}", p_pars.display());
        }

        Algorithm::CheckAlignment => {
            let _ = writeln!(info, "Alignment check passed.");
        }
    }

    let p_info = output_path(&cfg.work_dir, "info", run_id);
    fs::write(&p_info, &info)
        .map_err(|e| format!("Error writing '{}': {e}", p_info.display()))?;

    if !cfg.silent {
        print!("{info}");
    }
    Ok(())
}

fn write_log_file(path: &Path, entries: &[(f64, f64)]) -> Result<(), String> {
    let mut s = String::new();
    for &(t, lnl) in entries {
        let _ = writeln!(s, "{t:.6} {lnl:.6}");
    }
    fs::write(path, s).map_err(|e| format!("Error writing '{}': {e}", path.display()))
}

fn write_model_summary(info: &mut String, res: &SearchResult) {
    let m = &res.model;
    let dt_str = match m.spec.data_type {
        DataType::Dna => "DNA",
        DataType::Protein => "AA",
    };
    let _ = writeln!(
        info,
        "Model Parameters of Partition 0, Name: No Name Provided, Type of Data: {dt_str}"
    );
    let _ = writeln!(info, "Substitution Matrix: {}", m.spec.matrix_label());
    if m.n_rates > 1 {
        let _ = writeln!(info, "alpha: {:.6}", m.alpha);
    }
    if m.spec.invar {
        let _ = writeln!(info, "invar: {:.6}", m.pinv);
    }
    let _ = writeln!(info, "Tree-Length: {:.6}", res.best_tree.tree_length());
    if m.spec.data_type == DataType::Dna {
        let _ = writeln!(info, "rate A <-> C: {:.6}", m.gtr_rates[0]);
        let _ = writeln!(info, "rate A <-> G: {:.6}", m.gtr_rates[1]);
        let _ = writeln!(info, "rate A <-> T: {:.6}", m.gtr_rates[2]);
        let _ = writeln!(info, "rate C <-> G: {:.6}", m.gtr_rates[3]);
        let _ = writeln!(info, "rate C <-> T: {:.6}", m.gtr_rates[4]);
        let _ = writeln!(info, "rate G <-> T: {:.6}\n", m.gtr_rates[5]);
        for (i, ch) in DNA_LETTERS.iter().enumerate() {
            let _ = writeln!(info, "freq pi({ch}): {:.6}", m.pi[i]);
        }
    } else {
        for (i, ch) in AA_LETTERS.iter().enumerate() {
            let _ = writeln!(info, "freq pi({ch}): {:.6}", m.pi[i]);
        }
    }
    info.push('\n');
}
