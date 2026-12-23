use crate::alignment::{Alignment, SeqType};
use crate::cli::{CliArgs, VERSION_STR};
use crate::likelihood::BackendInfo;
use crate::model::{BaseModel, FreqMode, SubstModel};
use crate::search::ModelFinderEntry;
use crate::tree::UnrootedTree;
use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;

pub struct RunReport<'a> {
    pub args: &'a CliArgs,
    pub aln: &'a Alignment,
    pub model: &'a SubstModel,
    pub tree: &'a UnrootedTree,
    pub lnl: f64,
    pub backend: &'a BackendInfo,
    pub elapsed_secs: f64,
    pub mf_table: Option<&'a [ModelFinderEntry]>,
}

pub fn format_iqtree_report(r: &RunReport) -> String {
    let mut s = String::new();
    let n_branches = 2 * r.aln.n_taxa - 3;
    let k_free = n_branches + r.model.spec.num_free_params();
    let aic = -2.0 * r.lnl + 2.0 * (k_free as f64);
    let aicc = if r.aln.n_sites > k_free + 1 {
        aic + (2.0 * (k_free as f64) * ((k_free + 1) as f64))
            / ((r.aln.n_sites - k_free - 1) as f64)
    } else {
        aic
    };
    let bic = -2.0 * r.lnl + (k_free as f64) * (r.aln.n_sites as f64).ln();

    let _ = writeln!(s, "{} (clean-room Rust + SIMD + CUDA)", VERSION_STR);
    let _ = writeln!(s);
    let _ = writeln!(s, "Input file name: {}", r.args.alignment.display());
    if let Some(ref te) = r.args.fixed_tree {
        let _ = writeln!(s, "User tree file name: {}", te.display());
    }
    let _ = writeln!(
        s,
        "Type of analysis: {}",
        if r.args.fixed_tree.is_some() {
            "fixed tree evaluation"
        } else {
            "tree reconstruction"
        }
    );
    let _ = writeln!(s, "Compute backend: {}", r.backend.label);
    let _ = writeln!(s, "Random seed number: {}", r.args.seed);
    let _ = writeln!(s);
    let _ = writeln!(s, "REFERENCES");
    let _ = writeln!(s, "----------");
    let _ = writeln!(s, "Original IQ-TREE:");
    let _ = writeln!(
        s,
        "Bui Quang Minh, Heiko A. Schmidt, Olga Chernomor, Dominik Schrempf,"
    );
    let _ = writeln!(
        s,
        "Michael D. Woodhams, Arndt von Haeseler, and Robert Lanfear (2020)"
    );
    let _ = writeln!(
        s,
        "IQ-TREE 2: New models and efficient methods for phylogenetic inference"
    );
    let _ = writeln!(s, "in the genomic era. Mol. Biol. Evol., 37:1530-1534.");
    let _ = writeln!(s);

    let _ = writeln!(s, "SEQUENCE ALIGNMENT");
    let _ = writeln!(s, "------------------");
    let _ = writeln!(s);
    let dtype_str = match r.aln.seq_type {
        SeqType::Dna => "nucleotide",
        SeqType::Aa => "amino-acid",
    };
    let _ = writeln!(
        s,
        "Input data: {} sequences with {} {} sites",
        r.aln.n_taxa, r.aln.n_sites, dtype_str
    );
    let pct_const = 100.0 * (r.aln.n_constant_sites as f64) / (r.aln.n_sites.max(1) as f64);
    let _ = writeln!(
        s,
        "Number of constant sites: {} (= {:.2}% of all sites)",
        r.aln.n_constant_sites, pct_const
    );
    let _ = writeln!(
        s,
        "Number of invariant (constant or ambiguous constant) sites: {}",
        r.aln.n_invar_sites
    );
    let _ = writeln!(
        s,
        "Number of parsimony informative sites: {}",
        r.aln.n_parsimony_inf_sites
    );
    let _ = writeln!(s, "Number of distinct site patterns: {}", r.aln.n_patterns);
    let _ = writeln!(s);

    if let Some(table) = r.mf_table {
        let _ = writeln!(s, "MODELFINDER");
        let _ = writeln!(s, "-----------");
        let _ = writeln!(s, "Best-fit model according to BIC: {}", r.model.spec.display_name());
        let _ = writeln!(s);
        let _ = writeln!(s, "{:<18} {:>14} {:>8} {:>14} {:>14}", "Model", "LogL", "df", "AIC", "BIC");
        for e in table.iter().take(12) {
            let _ = writeln!(
                s,
                "{:<18} {:>14.4} {:>8} {:>14.4} {:>14.4}",
                e.spec.display_name(),
                e.lnl,
                e.k_params,
                e.aic,
                e.bic
            );
        }
        let _ = writeln!(s);
    }

    let _ = writeln!(s, "SUBSTITUTION PROCESS");
    let _ = writeln!(s, "--------------------");
    let _ = writeln!(s);
    let _ = writeln!(s, "Model of substitution: {}", r.model.spec.display_name());
    let _ = writeln!(s);

    match r.model.spec.base {
        BaseModel::K2p | BaseModel::Hky => {
            let _ = writeln!(s, "Transition/transversion ratio (kappa): {:.6}", r.model.rates[0]);
            let _ = writeln!(s);
        }
        BaseModel::Tn => {
            let _ = writeln!(s, "Purine ts/tv (kappa_R):     {:.6}", r.model.rates[0]);
            let _ = writeln!(s, "Pyrimidine ts/tv (kappa_Y): {:.6}", r.model.rates[1]);
            let _ = writeln!(s);
        }
        BaseModel::Gtr => {
            let _ = writeln!(s, "Rate parameter R:");
            let _ = writeln!(s, "  A-C: {:.6}", r.model.rates[0]);
            let _ = writeln!(s, "  A-G: {:.6}", r.model.rates[1]);
            let _ = writeln!(s, "  A-T: {:.6}", r.model.rates[2]);
            let _ = writeln!(s, "  C-G: {:.6}", r.model.rates[3]);
            let _ = writeln!(s, "  C-T: {:.6}", r.model.rates[4]);
            let _ = writeln!(s, "  G-T: 1.000000");
            let _ = writeln!(s);
        }
        _ => {}
    }

    let freq_desc = match r.model.spec.freq_mode {
        FreqMode::Equal => "(equal frequencies)",
        FreqMode::Empirical => "(empirical counts from alignment)",
        FreqMode::Optimized => "(maximum likelihood optimized)",
        FreqMode::ModelBuiltIn => "(empirical model built-in)",
    };
    let _ = writeln!(s, "State frequencies: {}", freq_desc);
    let chars = r.aln.seq_type.state_chars();
    for (i, &p) in r.model.pi.iter().enumerate() {
        let _ = writeln!(s, "  pi({}) = {:.6}", chars[i] as char, p);
    }
    let _ = writeln!(s);

    if r.model.spec.has_invar {
        let _ = writeln!(s, "Proportion of invariable sites: {:.6}", r.model.p_inv);
    }
    if r.model.k > 1 {
        let _ = writeln!(s, "Gamma shape alpha: {:.6}", r.model.alpha);
        let _ = writeln!(s, " Category  Relative_rate  Proportion");
        if r.model.spec.has_invar {
            let _ = writeln!(s, "  {:>2}        {:>10.6}     {:>10.6}", 0, 0.0, r.model.p_inv);
        }
        for c in 0..r.model.k {
            let idx = if r.model.spec.has_invar { c + 1 } else { c + 1 };
            let _ = writeln!(
                s,
                "  {:>2}        {:>10.6}     {:>10.6}",
                idx, r.model.cat_rates[c], r.model.cat_weights[c]
            );
        }
    }
    let _ = writeln!(s);

    let _ = writeln!(s, "MAXIMUM LIKELIHOOD TREE");
    let _ = writeln!(s, "-----------------------");
    let _ = writeln!(s);
    let _ = writeln!(s, "Log-likelihood of the tree: {:.6}", r.lnl);
    let _ = writeln!(s, "Number of free parameters (#branches + #model parameters): {}", k_free);
    let _ = writeln!(s, "Akaike information criterion (AIC) score: {:.6}", aic);
    let _ = writeln!(s, "Corrected Akaike information criterion (AICc) score: {:.6}", aicc);
    let _ = writeln!(s, "Bayesian information criterion (BIC) score: {:.6}", bic);
    let _ = writeln!(s);
    let _ = writeln!(
        s,
        "Total tree length (sum of branch lengths): {:.6}",
        r.tree.total_length()
    );
    let _ = writeln!(
        s,
        "Sum of internal branch lengths: {:.6}",
        r.tree.internal_length()
    );
    let _ = writeln!(s);
    let _ = writeln!(s, "Tree in newick format:");
    let _ = writeln!(s);
    let _ = writeln!(s, "{}", r.tree.to_newick(r.args.outgroup.as_deref()));
    let _ = writeln!(s);
    let _ = writeln!(s, "TIME STAMP");
    let _ = writeln!(s, "----------");
    let _ = writeln!(s, "Total wall-clock time used: {:.4} sec", r.elapsed_secs);
    s
}

pub fn write_outputs(r: &RunReport, log_text: &str) -> Result<(PathBuf, PathBuf, PathBuf), String> {
    let prefix = r.args.effective_prefix();
    let pfx = prefix.to_string_lossy();
    let treefile = PathBuf::from(format!("{}.treefile", pfx));
    let iqfile = PathBuf::from(format!("{}.iqtree", pfx));
    let logfile = PathBuf::from(format!("{}.log", pfx));

    let nwk = format!("{}\n", r.tree.to_newick(r.args.outgroup.as_deref()));
    fs::write(&treefile, nwk)
        .map_err(|e| format!("Failed to write '{}': {}", treefile.display(), e))?;
    let report = format_iqtree_report(r);
    fs::write(&iqfile, report)
        .map_err(|e| format!("Failed to write '{}': {}", iqfile.display(), e))?;
    fs::write(&logfile, log_text)
        .map_err(|e| format!("Failed to write '{}': {}", logfile.display(), e))?;

    Ok((treefile, iqfile, logfile))
}
