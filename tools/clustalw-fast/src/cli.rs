use crate::params::{
    Action, BootstrapLabels, ClusterAlg, IterationMode, OutputFormat, OutputOrder, UserParams,
    REVISION_LEVEL,
};

#[allow(clippy::large_enum_variant)]
pub enum CliResult {
    Run(UserParams),
    ExitOk(String),
}

pub fn help_text() -> String {
    format!(
        "CLUSTAL {REVISION_LEVEL} Multiple Sequence Alignments (clustalw-fast)\n\n\
Usage: clustalw-fast [infile] [options]\n\n\
Input / Output:\n\
  -INFILE=<file>            Input sequence file (FASTA, CLUSTAL, PIR, GDE, or .gz)\n\
  -OUTFILE=<file>           Alignment output filename\n\
  -OUTPUT=CLUSTAL|FASTA|GCG|GDE|PHYLIP|PIR|NEXUS\n\
  -OUTORDER=ALIGNED|INPUT   Sequence output order (default: ALIGNED)\n\
  -NEWTREE=<file>           Output guide tree (.dnd) only\n\
  -USETREE=<file>           Align using existing guide tree\n\
  -STATS=<file>             Write alignment statistics file\n\
  -QUIET                    Suppress progress output\n\n\
Actions:\n\
  -ALIGN                    Full multiple sequence alignment (default)\n\
  -TREE                     Calculate phylogenetic tree from alignment\n\
  -BOOTSTRAP[=<n>]          Bootstrap NJ tree (default: 1000)\n\
  -CONVERT                  Convert sequence file format\n\n\
Alignment / Scoring:\n\
  -TYPE=PROTEIN|DNA         Override automatic sequence type detection\n\
  -QUICKTREE                Fast k-tuple pairwise distances\n\
  -MATRIX=GONNET|BLOSUM|PAM|ID\n\
  -PWMATRIX=GONNET|BLOSUM|PAM|ID\n\
  -DNAMATRIX=IUB|CLUSTALW\n\
  -PWDNAMATRIX=IUB|CLUSTALW\n\
  -GAPOPEN=<f>  -GAPEXT=<f>  -PWGAPOPEN=<f>  -PWGAPEXT=<f>\n\
  -KTUPLE=<n>   -TOPDIAGS=<n>  -WINDOW=<n>   -PAIRGAP=<n>\n\
  -SCORE=PERCENT|ABSOLUTE   -TRANSWEIGHT=<f>\n\
  -ENDGAPS  -NOPGAP  -NOHGAP  -NOVGAP  -NEGATIVE  -NOWEIGHTS\n\
  -HGAPRESIDUES=<str>  -GAPDIST=<n>  -MAXDIV=<n>\n\
  -ITERATION=NONE|TREE|ALIGNMENT  -NUMITER=<n>\n\
  -CLUSTERING=NJ|UPGMA  -KIMURA  -TOSSGAPS  -SEED=<n>\n\
  -OUTPUTTREE=NJ|PHYLIP|DIST|NEXUS  -PIM  -BOOTLABELS=BRANCH|NODE\n\
  -SEQNOS=ON|OFF  -CASE=LOWER|UPPER  -MAXSEQLEN=<n>\n\n\
Parallelism (extension):\n\
  -THREADS=<n> / --threads <n>  Worker threads (or CLUSTALW_THREADS; default: auto <=16)\n\
  -HELP / --help                Show this help\n\
  -VERSION / --version          Show version\n"
    )
}

fn match_prefix(val: &str, options: &[&str]) -> Option<usize> {
    let v = val.to_ascii_lowercase();
    for (idx, opt) in options.iter().enumerate() {
        if opt.starts_with(&v) && !v.is_empty() {
            return Some(idx);
        }
    }
    None
}

pub fn parse_args(args: &[String]) -> Result<CliResult, String> {
    if args.is_empty() {
        return Err("No input file(s) specified (use -HELP for usage)".to_string());
    }

    let mut params = UserParams::default();

    // Deferred options that depend on final dna_flag (auto-detected after reading input)
    let mut set_gap_open: Option<f32> = None;
    let mut set_gap_ext: Option<f32> = None;
    let mut set_pw_gap_open: Option<f32> = None;
    let mut set_pw_gap_ext: Option<f32> = None;
    let mut set_ktuple: Option<i32> = None;
    let mut set_pairgap: Option<i32> = None;
    let mut set_topdiags: Option<i32> = None;
    let mut set_window: Option<i32> = None;

    let mut do_align = false;
    let mut do_convert = false;
    let mut do_use_tree = false;
    let mut do_guide_tree_only = false;
    let mut do_tree_from_align = false;
    let mut do_bootstrap = false;

    let mut i = 0usize;
    while i < args.len() {
        let raw = &args[i];

        // Handle --threads N / -threads N (space-separated)
        if raw.eq_ignore_ascii_case("--threads") || raw.eq_ignore_ascii_case("-threads") {
            i += 1;
            let val = args
                .get(i)
                .ok_or_else(|| "Error: parameter required for --threads".to_string())?;
            let n: usize = val
                .parse()
                .map_err(|_| format!("Error: invalid thread count '{val}'"))?;
            if n == 0 {
                return Err("Error: thread count must be >= 1".to_string());
            }
            params.threads = n;
            params.threads_explicit = true;
            i += 1;
            continue;
        }

        if raw.eq_ignore_ascii_case("--help") || raw.eq_ignore_ascii_case("-help") || raw.eq_ignore_ascii_case("-h") || raw.eq_ignore_ascii_case("-check") || raw.eq_ignore_ascii_case("-fullhelp") {
            return Ok(CliResult::ExitOk(help_text()));
        }
        if raw.eq_ignore_ascii_case("--version") || raw.eq_ignore_ascii_case("-version") || raw.eq_ignore_ascii_case("-v") {
            return Ok(CliResult::ExitOk(format!(
                "CLUSTAL {REVISION_LEVEL} (clustalw-fast {})\n",
                env!("CARGO_PKG_VERSION")
            )));
        }

        // First positional argument without '-' or '/' is input filename (exact ClustalW 2.1 behavior)
        if i == 0 && !raw.starts_with('-') && !raw.starts_with('/') {
            params.infile = raw.clone();
            i += 1;
            continue;
        }

        let stripped = if let Some(s) = raw.strip_prefix("--") {
            s
        } else if let Some(s) = raw.strip_prefix('-') {
            s
        } else if let Some(s) = raw.strip_prefix('/') {
            s
        } else {
            return Err(format!("Error: unknown option {raw}"));
        };

        let (key_raw, val_opt) = match stripped.find('=') {
            Some(pos) => (&stripped[..pos], Some(&stripped[pos + 1..])),
            None => (stripped, None),
        };
        let key = key_raw.to_ascii_lowercase();

        let need_val = |opt_name: &str| -> Result<&str, String> {
            match val_opt {
                Some(v) if !v.is_empty() => Ok(v),
                _ => Err(format!("Error: parameter required for -{opt_name}")),
            }
        };

        match key.as_str() {
            "infile" => params.infile = need_val("infile")?.to_string(),
            "outfile" => params.outfile = need_val("outfile")?.to_string(),
            "newtree" => {
                params.newtree = need_val("newtree")?.to_string();
                do_guide_tree_only = true;
            }
            "usetree" => {
                params.usetree = need_val("usetree")?.to_string();
                do_use_tree = true;
            }
            "stats" => params.stats_file = Some(need_val("stats")?.to_string()),
            "threads" => {
                let v = need_val("threads")?;
                let n: usize = v
                    .parse()
                    .map_err(|_| format!("Error: invalid thread count '{v}'"))?;
                if n == 0 {
                    return Err("Error: thread count must be >= 1".to_string());
                }
                params.threads = n;
                params.threads_explicit = true;
            }
            "align" => do_align = true,
            "convert" => do_convert = true,
            "tree" => do_tree_from_align = true,
            "bootstrap" => {
                if let Some(v) = val_opt {
                    if !v.is_empty() {
                        let n: usize = v
                            .parse()
                            .map_err(|_| format!("Bad option for bootstrap: expected integer, got '{v}'"))?;
                        if n > 0 {
                            params.boot_num_trials = n;
                        }
                    }
                }
                do_bootstrap = true;
            }
            "quicktree" => params.quick_pair_align = true,
            "quiet" => params.quiet = true,
            "batch" => {}
            "type" => {
                let v = need_val("type")?;
                match match_prefix(v, &["protein", "dna"]) {
                    Some(0) => {
                        params.dna_flag = false;
                        params.explicit_dna_flag = true;
                    }
                    Some(1) => {
                        params.dna_flag = true;
                        params.explicit_dna_flag = true;
                    }
                    _ => return Err(format!("Unknown sequence type: {v}")),
                }
            }
            "output" => {
                let v = need_val("output")?;
                match match_prefix(
                    v,
                    &["gcg", "gde", "pir", "phylip", "nexus", "fasta", "clustal"],
                ) {
                    Some(0) => params.output_format = OutputFormat::Gcg,
                    Some(1) => params.output_format = OutputFormat::Gde,
                    Some(2) => params.output_format = OutputFormat::Pir,
                    Some(3) => params.output_format = OutputFormat::Phylip,
                    Some(4) => params.output_format = OutputFormat::Nexus,
                    Some(5) => params.output_format = OutputFormat::Fasta,
                    Some(6) => params.output_format = OutputFormat::Clustal,
                    _ => return Err(format!("Unknown OUTPUT type: {v}")),
                }
            }
            "outorder" => {
                let v = need_val("outorder")?;
                match match_prefix(v, &["input", "aligned"]) {
                    Some(0) => params.output_order = OutputOrder::Input,
                    Some(1) => params.output_order = OutputOrder::Aligned,
                    _ => return Err(format!("Unknown OUTPUT ORDER type: {v}")),
                }
            }
            "clustering" => {
                let v = need_val("clustering")?;
                match match_prefix(v, &["nj", "upgma"]) {
                    Some(0) => params.cluster_alg = ClusterAlg::Nj,
                    Some(1) => params.cluster_alg = ClusterAlg::Upgma,
                    _ => params.cluster_alg = ClusterAlg::Nj,
                }
            }
            "iteration" => {
                let v = need_val("iteration")?;
                match match_prefix(v, &["tree", "alignment", "none"]) {
                    Some(0) => params.iteration = IterationMode::Tree,
                    Some(1) => params.iteration = IterationMode::Alignment,
                    _ => params.iteration = IterationMode::None,
                }
            }
            "numiter" => {
                let v = need_val("numiter")?;
                let n: i32 = v
                    .parse()
                    .map_err(|_| format!("Bad option for numiter: '{v}'"))?;
                if n <= 0 {
                    return Err("Cannot use a negative value for number of iterations.".to_string());
                }
                params.num_iterations = n as usize;
            }
            "matrix" => {
                let v = need_val("matrix")?.to_ascii_lowercase();
                params.matrix_name = v;
            }
            "pwmatrix" => {
                let v = need_val("pwmatrix")?.to_ascii_lowercase();
                params.pw_matrix_name = v;
            }
            "dnamatrix" => {
                let v = need_val("dnamatrix")?.to_ascii_lowercase();
                params.dna_matrix_name = v;
            }
            "pwdnamatrix" => {
                let v = need_val("pwdnamatrix")?.to_ascii_lowercase();
                params.pw_dna_matrix_name = v;
            }
            "gapopen" => {
                let v = need_val("gapopen")?;
                let f: f32 = v
                    .parse()
                    .map_err(|_| format!("Bad option for gapopen: '{v}'"))?;
                if f >= 0.0 {
                    set_gap_open = Some(f);
                }
            }
            "gapext" => {
                let v = need_val("gapext")?;
                let f: f32 = v
                    .parse()
                    .map_err(|_| format!("Bad option for gapext: '{v}'"))?;
                if f >= 0.0 {
                    set_gap_ext = Some(f);
                }
            }
            "pwgapopen" => {
                let v = need_val("pwgapopen")?;
                let f: f32 = v
                    .parse()
                    .map_err(|_| format!("Bad option for pwgapopen: '{v}'"))?;
                if f >= 0.0 {
                    set_pw_gap_open = Some(f);
                }
            }
            "pwgapext" => {
                let v = need_val("pwgapext")?;
                let f: f32 = v
                    .parse()
                    .map_err(|_| format!("Bad option for pwgapext: '{v}'"))?;
                if f >= 0.0 {
                    set_pw_gap_ext = Some(f);
                }
            }
            "ktuple" => {
                let v = need_val("ktuple")?;
                let n: i32 = v
                    .parse()
                    .map_err(|_| format!("Bad option for ktuple: '{v}'"))?;
                set_ktuple = Some(n);
            }
            "pairgap" => {
                let v = need_val("pairgap")?;
                let n: i32 = v
                    .parse()
                    .map_err(|_| format!("Bad option for pairgap: '{v}'"))?;
                set_pairgap = Some(n);
            }
            "topdiags" => {
                let v = need_val("topdiags")?;
                let n: i32 = v
                    .parse()
                    .map_err(|_| format!("Bad option for topdiags: '{v}'"))?;
                set_topdiags = Some(n);
            }
            "window" => {
                let v = need_val("window")?;
                let n: i32 = v
                    .parse()
                    .map_err(|_| format!("Bad option for window: '{v}'"))?;
                set_window = Some(n);
            }
            "score" => {
                let v = need_val("score")?;
                match match_prefix(v, &["percent", "absolute"]) {
                    Some(0) => params.percent = true,
                    Some(1) => params.percent = false,
                    _ => return Err(format!("Unknown SCORE type: {v}")),
                }
            }
            "transweight" => {
                let v = need_val("transweight")?;
                params.transition_weight = v
                    .parse()
                    .map_err(|_| format!("Bad option for transweight: '{v}'"))?;
            }
            "endgaps" => {
                // Match exact ClustalW 2.1 CommandLineParser.cpp line 2394
                params.use_end_gaps = false;
            }
            "nopgap" => params.no_pref_penalties = true,
            "nohgap" => params.no_hyd_penalties = true,
            "novgap" => params.no_var_penalties = false,
            "hgapresidues" => params.hyd_residues = need_val("hgapresidues")?.to_ascii_uppercase(),
            "negative" => params.neg_matrix = true,
            "noweights" => params.no_weights = true,
            "maxdiv" => {
                let v = need_val("maxdiv")?;
                let n: i32 = v
                    .parse()
                    .map_err(|_| format!("Bad option for maxdiv: '{v}'"))?;
                if n >= 0 {
                    params.divergence_cutoff = n;
                }
            }
            "gapdist" => {
                let v = need_val("gapdist")?;
                let n: i32 = v
                    .parse()
                    .map_err(|_| format!("Bad option for gapdist: '{v}'"))?;
                if n >= 0 {
                    params.gap_dist = n;
                }
            }
            "kimura" => params.kimura = true,
            "tossgaps" => params.toss_gaps = true,
            "seed" => {
                let v = need_val("seed")?;
                let n: i32 = v
                    .parse()
                    .map_err(|_| format!("Bad option for seed: '{v}'"))?;
                if n > 0 {
                    params.boot_ran_seed = n as u64;
                }
            }
            "bootlabels" => {
                let v = need_val("bootlabels")?;
                match match_prefix(v, &["node", "branch"]) {
                    Some(0) => params.bootstrap_labels = BootstrapLabels::Node,
                    Some(1) => params.bootstrap_labels = BootstrapLabels::Branch,
                    _ => return Err(format!("Unknown bootlabels type: {v}")),
                }
            }
            "outputtree" => {
                let v = need_val("outputtree")?;
                match match_prefix(v, &["nj", "phylip", "dist", "nexus"]) {
                    Some(0) => params.output_tree_clustal = true,
                    Some(1) => params.output_tree_phylip = true,
                    Some(2) => params.output_tree_distances = true,
                    Some(3) => params.output_tree_nexus = true,
                    _ => return Err(format!("Unknown OUTPUT TREE type: {v}")),
                }
            }
            "pim" => params.output_pim = true,
            "case" => {
                let v = need_val("case")?;
                match match_prefix(v, &["lower", "upper"]) {
                    Some(0) => params.lowercase = true,
                    Some(1) => params.lowercase = false,
                    _ => return Err(format!("Unknown case: {v}")),
                }
            }
            "seqnos" => {
                let v = need_val("seqnos")?;
                match match_prefix(v, &["off", "on"]) {
                    Some(0) => params.cl_seq_numbers = false,
                    Some(1) => params.cl_seq_numbers = true,
                    _ => return Err(format!("Unknown SEQNO option: {v}")),
                }
            }
            "seqno_range" => {
                let v = need_val("seqno_range")?;
                match match_prefix(v, &["off", "on"]) {
                    Some(0) => params.seq_range = false,
                    Some(1) => params.seq_range = true,
                    _ => return Err(format!("Unknown seqno_range option: {v}")),
                }
            }
            "maxseqlen" => {
                let v = need_val("maxseqlen")?;
                let n: i32 = v
                    .parse()
                    .map_err(|_| format!("Bad option for maxseqlen: '{v}'"))?;
                if n > 0 {
                    params.max_allowed_seq_len = n as usize;
                }
            }
            "debug" => {
                let _ = need_val("debug")?;
            }
            _ => return Err(format!("Error: unknown option -{key}")),
        }

        i += 1;
    }

    if params.infile.is_empty() {
        return Err("No input file(s) specified".to_string());
    }

    // Store deferred options in both AA and DNA fields so whichever type is detected picks them up
    if let Some(f) = set_gap_open {
        params.aa_gap_open = f;
        params.dna_gap_open = f;
    }
    if let Some(f) = set_gap_ext {
        params.aa_gap_ext = f;
        params.dna_gap_ext = f;
    }
    if let Some(f) = set_pw_gap_open {
        params.aa_pw_gap_open = f;
        params.dna_pw_gap_open = f;
    }
    if let Some(f) = set_pw_gap_ext {
        params.aa_pw_gap_ext = f;
        params.dna_pw_gap_ext = f;
    }
    if let Some(k) = set_ktuple {
        if k > 0 && k <= 2 {
            params.aa_ktup = k;
            params.aa_window_gap = k + 3;
        }
        if k > 0 && k <= 4 {
            params.dna_ktup = k;
            params.dna_window_gap = k + 4;
        }
    }
    if let Some(pg) = set_pairgap {
        if pg > params.aa_ktup {
            params.aa_window_gap = pg;
        }
        if pg > params.dna_ktup {
            params.dna_window_gap = pg;
        }
    }
    if let Some(td) = set_topdiags {
        if td > params.aa_ktup {
            params.aa_signif = td;
        }
        if td > params.dna_ktup {
            params.dna_signif = td;
        }
    }
    if let Some(w) = set_window {
        if w > params.aa_ktup {
            params.aa_window = w;
        }
        if w > params.dna_ktup {
            params.dna_window = w;
        }
    }

    params.action = if do_convert {
        Action::Convert
    } else if do_use_tree {
        Action::AlignUseOldTree
    } else if do_align {
        Action::Align
    } else if do_guide_tree_only {
        Action::GuideTreeOnly
    } else if do_tree_from_align {
        Action::TreeFromAlign
    } else if do_bootstrap {
        Action::Bootstrap
    } else {
        Action::Align
    };

    Ok(CliResult::Run(params))
}
