mod bgzf;
mod bias;
mod cuda_shim;
mod cxb;
mod gtf;
mod output;
mod quant;
mod sam_bam;
mod stats;

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process;
use std::thread;

use bias::GenomeFasta;
use cuda_shim::CudaBackend;
use cxb::SampleAbundance;
use gtf::load_reference;
use output::{
    write_count_tracking, write_cuffnorm_tables, write_exp_diff, write_fpkm_tracking,
    write_read_group_tracking, write_run_info, write_splicing_diff,
};
use quant::{
    assemble_sample_abundance, load_or_build_sample, select_simd, solve_loci_cpu,
    solve_samples_gpu, LocusEC, QuantConfig,
};
use stats::{
    compute_dispersion_models, normalize_samples, run_de_tests, run_splicing_tests,
    summarize_condition_features,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ToolMode {
    Cuffdiff,
    Cuffquant,
    Cuffnorm,
}

struct CliArgs {
    mode: ToolMode,
    output_dir: PathBuf,
    labels: Vec<String>,
    fdr: f64,
    num_threads: usize,
    library_type: String,
    dispersion_method: String,
    norm_method: String,
    use_total_hits: bool,
    no_diff: bool,
    no_js_tests: bool,
    time_series: bool,
    frag_len_mean: f64,
    frag_len_std: f64,
    min_align_count: f64,
    max_mle_iterations: u32,
    num_frag_count_draws: u32,
    no_eff_len_correction: bool,
    no_length_correction: bool,
    seed: u64,
    quiet: bool,
    frag_bias_fasta: Option<PathBuf>,
    device: String,
    simd: String,
    positionals: Vec<String>,
}

impl CliArgs {
    fn default_for(mode: ToolMode) -> Self {
        Self {
            mode,
            output_dir: PathBuf::from("."),
            labels: Vec::new(),
            fdr: 0.05,
            num_threads: 1,
            library_type: "fr-unstranded".to_string(),
            dispersion_method: "pooled".to_string(),
            norm_method: "geometric".to_string(),
            use_total_hits: false,
            no_diff: false,
            no_js_tests: false,
            time_series: false,
            frag_len_mean: 200.0,
            frag_len_std: 80.0,
            min_align_count: 10.0,
            max_mle_iterations: 5000,
            num_frag_count_draws: 100,
            no_eff_len_correction: false,
            no_length_correction: false,
            seed: 0,
            quiet: false,
            frag_bias_fasta: None,
            device: "cpu".to_string(),
            simd: "auto".to_string(),
            positionals: Vec::new(),
        }
    }
}

fn print_version(mode: ToolMode) {
    let name = match mode {
        ToolMode::Cuffdiff => "cuffdiff",
        ToolMode::Cuffquant => "cuffquant",
        ToolMode::Cuffnorm => "cuffnorm",
    };
    println!("{name} v2.2.1 (cuffdiff-fast 0.2.0)");
}

fn print_usage(mode: ToolMode) {
    let name = match mode {
        ToolMode::Cuffdiff => "cuffdiff",
        ToolMode::Cuffquant => "cuffquant",
        ToolMode::Cuffnorm => "cuffnorm",
    };
    eprintln!("{name} v2.2.1 (cuffdiff-fast 0.2.0)");
    eprintln!("Usage:");
    match mode {
        ToolMode::Cuffdiff => {
            eprintln!("  cuffdiff [options] <transcripts.gtf> <s1_r1.sam|bam|cxb[,...]> <s2_r1...>");
        }
        ToolMode::Cuffquant => {
            eprintln!("  cuffquant [options] <transcripts.gtf> <sample_hits.sam|bam>");
        }
        ToolMode::Cuffnorm => {
            eprintln!("  cuffnorm [options] <transcripts.gtf> <s1_r1.cxb|sam|bam[,...]> <s2_r1...>");
        }
    }
    eprintln!("Options:");
    eprintln!("  -o/--output-dir <dir>         Output directory [default: ./]");
    eprintln!("  -L/--labels <l1,l2,...>       Comma-separated condition labels");
    eprintln!("  -p/--num-threads <int>        Worker threads [default: 1]");
    eprintln!("  --FDR <float>                 False discovery rate threshold [default: 0.05]");
    eprintln!("  --library-type <type>         Library prep type [default: fr-unstranded]");
    eprintln!("  --dispersion-method <method>  pooled|per-condition|blind|poisson [default: pooled]");
    eprintln!("  --library-norm-method <m>     geometric|quartile|classic-fpkm [default: geometric]");
    eprintln!("  -c/--min-alignment-count <n>  Min alignments to test [default: 10]");
    eprintln!("  --no-diff                     Skip differential expression files");
    eprintln!("  --no-js-tests                 Skip isoform switching JS tests");
    eprintln!("  -T/--time-series              Compare adjacent conditions only");
    eprintln!("  --compatible-hits-norm        Normalize by compatible hits [default]");
    eprintln!("  --total-hits-norm             Normalize by total mapped hits");
    eprintln!("  --max-mle-iterations <int>    Max EM iterations [default: 5000]");
    eprintln!("  --num-frag-count-draws <int>  Bootstrap draws for uncertainty [default: 100]");
    eprintln!("  --seed <int>                  RNG seed [default: 0]");
    eprintln!("  --no-effective-length-correction");
    eprintln!("  --no-length-correction");
    eprintln!("  -b/--frag-bias-correct <fa>   Fragment sequence bias correction");
    eprintln!("  -q/--quiet                    Suppress progress logs");
    eprintln!("  --no-update-check             Accepted no-op");
    eprintln!("  --device <cpu|gpu|cuda|auto>  Compute backend [default: cpu]");
    eprintln!("  --simd <auto|avx512|avx2|scalar>");
    eprintln!("  --version / -h / --help");
}

fn take_val(args: &[String], i: &mut usize, flag: &str) -> String {
    if *i + 1 >= args.len() {
        eprintln!("error: missing value for {flag}");
        process::exit(2);
    }
    *i += 1;
    args[*i].clone()
}

fn split_opt<'a>(s: &'a str) -> (&'a str, Option<&'a str>) {
    if let Some((k, v)) = s.split_once('=') {
        (k, Some(v))
    } else {
        (s, None)
    }
}

fn parse_cli() -> CliArgs {
    let raw: Vec<String> = env::args().collect();
    let prog = Path::new(&raw[0])
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("cuffdiff-fast");

    let mut start = 1usize;
    let mode = if prog.contains("cuffquant") {
        ToolMode::Cuffquant
    } else if prog.contains("cuffnorm") {
        ToolMode::Cuffnorm
    } else if prog.contains("cuffdiff-fast") {
        if raw.len() >= 2 {
            match raw[1].as_str() {
                "cuffdiff" => {
                    start = 2;
                    ToolMode::Cuffdiff
                }
                "cuffquant" => {
                    start = 2;
                    ToolMode::Cuffquant
                }
                "cuffnorm" => {
                    start = 2;
                    ToolMode::Cuffnorm
                }
                _ => ToolMode::Cuffdiff,
            }
        } else {
            ToolMode::Cuffdiff
        }
    } else {
        ToolMode::Cuffdiff
    };

    let mut cli = CliArgs::default_for(mode);
    let mut i = start;
    let mut after_dd = false;

    while i < raw.len() {
        let tok = &raw[i];
        if after_dd || !tok.starts_with('-') || tok == "-" {
            cli.positionals.push(tok.clone());
            i += 1;
            continue;
        }
        if tok == "--" {
            after_dd = true;
            i += 1;
            continue;
        }
        let (flag, eq_val) = split_opt(tok);
        let get_v = |idx: &mut usize| -> String {
            if let Some(v) = eq_val {
                v.to_string()
            } else {
                take_val(&raw, idx, flag)
            }
        };

        match flag {
            "-h" | "--help" => {
                print_usage(mode);
                process::exit(0);
            }
            "--version" => {
                print_version(mode);
                process::exit(0);
            }
            "-o" | "--output-dir" => cli.output_dir = PathBuf::from(get_v(&mut i)),
            "-L" | "--labels" => {
                let v = get_v(&mut i);
                cli.labels = v.split(',').map(|s| s.trim().to_string()).collect();
            }
            "-p" | "--num-threads" => {
                let v = get_v(&mut i);
                cli.num_threads = v.parse().unwrap_or(1).max(1);
            }
            "--FDR" => cli.fdr = get_v(&mut i).parse().unwrap_or(0.05),
            "--library-type" => cli.library_type = get_v(&mut i),
            "--dispersion-method" => cli.dispersion_method = get_v(&mut i),
            "--library-norm-method" => cli.norm_method = get_v(&mut i),
            "-N" | "--upper-quartile-norm" => cli.norm_method = "quartile".to_string(),
            "--geometric-norm" => cli.norm_method = "geometric".to_string(),
            "--raw-mapped-norm" => cli.norm_method = "classic-fpkm".to_string(),
            "--poisson-dispersion" => cli.dispersion_method = "poisson".to_string(),
            "--compatible-hits-norm" => cli.use_total_hits = false,
            "--total-hits-norm" => cli.use_total_hits = true,
            "--no-diff" => cli.no_diff = true,
            "--no-js-tests" => cli.no_js_tests = true,
            "-T" | "--time-series" => cli.time_series = true,
            "-m" | "--frag-len-mean" => cli.frag_len_mean = get_v(&mut i).parse().unwrap_or(200.0),
            "-s" | "--frag-len-std-dev" => cli.frag_len_std = get_v(&mut i).parse().unwrap_or(80.0),
            "-c" | "--min-alignment-count" => cli.min_align_count = get_v(&mut i).parse().unwrap_or(10.0),
            "--max-mle-iterations" => cli.max_mle_iterations = get_v(&mut i).parse().unwrap_or(5000),
            "--num-frag-count-draws" => cli.num_frag_count_draws = get_v(&mut i).parse().unwrap_or(100),
            "--num-frag-assign-draws" => {
                let _ = get_v(&mut i);
            }
            "--seed" => cli.seed = get_v(&mut i).parse().unwrap_or(0),
            "--no-effective-length-correction" => cli.no_eff_len_correction = true,
            "--no-length-correction" => cli.no_length_correction = true,
            "-q" | "--quiet" => cli.quiet = true,
            "-v" | "--verbose" => {
                if eq_val.is_none() && i + 1 == raw.len() {
                    print_version(mode);
                    process::exit(0);
                }
            }
            "--no-update-check" | "-u" | "--multi-read-correct" | "--no-scv-correction"
            | "--emit-count-tables" | "--no-read-pairs" => {}
            "-b" | "--frag-bias-correct" => {
                cli.frag_bias_fasta = Some(PathBuf::from(get_v(&mut i)));
            }
            "-M" | "--mask-file" | "-C" | "--contrast-file"
            | "--max-bundle-frags" | "--max-frag-multihits" | "--min-outlier-p"
            | "--min-reps-for-js-test" | "--read-skip-fraction" | "--trim-read-length"
            | "--norm-standards-file" | "--output-format" => {
                let _ = get_v(&mut i);
            }
            "--device" => cli.device = get_v(&mut i).to_ascii_lowercase(),
            "--gpu" => {
                let v = get_v(&mut i);
                cli.device = if v == "0" || v.eq_ignore_ascii_case("false") {
                    "cpu".to_string()
                } else {
                    "gpu".to_string()
                };
            }
            "--simd" => cli.simd = get_v(&mut i).to_ascii_lowercase(),
            other => {
                eprintln!("warning: ignoring unrecognized option {other}");
            }
        }
        i += 1;
    }

    cli
}

fn load_and_solve_samples(
    reference: &gtf::Reference,
    sample_paths: &[String],
    cfg: &QuantConfig,
    bias_fasta: Option<&GenomeFasta>,
    use_gpu: bool,
    quiet: bool,
) -> Result<(Vec<SampleAbundance>, String), String> {
    let n_s = sample_paths.len();
    let load_threads = cfg.num_threads.max(1).min(n_s.max(1));

    let mut loaded: Vec<Option<(Option<(Vec<LocusEC>, f64, f64, f64, f64)>, Option<SampleAbundance>)>> =
        (0..n_s).map(|_| None).collect();

    if load_threads <= 1 || n_s <= 1 {
        for (si, p) in sample_paths.iter().enumerate() {
            loaded[si] = Some(load_or_build_sample(Path::new(p), reference, cfg, bias_fasta)?);
        }
    } else {
        let mut results: Vec<Result<(usize, _), String>> = Vec::with_capacity(n_s);
        thread::scope(|scope| {
            let chunk = (n_s + load_threads - 1) / load_threads;
            let mut handles = Vec::new();
            for t in 0..load_threads {
                let beg = t * chunk;
                let end = (beg + chunk).min(n_s);
                if beg >= end {
                    continue;
                }
                handles.push(scope.spawn(move || {
                    let mut local = Vec::with_capacity(end - beg);
                    for si in beg..end {
                        match load_or_build_sample(
                            Path::new(&sample_paths[si]),
                            reference,
                            cfg,
                            bias_fasta,
                        ) {
                            Ok(v) => local.push(Ok((si, v))),
                            Err(e) => local.push(Err(e)),
                        }
                    }
                    local
                }));
            }
            for h in handles {
                results.extend(h.join().unwrap());
            }
        });
        for r in results {
            let (si, v) = r?;
            loaded[si] = Some(v);
        }
    }

    let mut pending_indices = Vec::new();
    let mut pending_loci = Vec::new();
    let mut pending_meta = Vec::new();
    let mut final_samples: Vec<Option<SampleAbundance>> = (0..n_s).map(|_| None).collect();

    for (si, item) in loaded.into_iter().enumerate() {
        match item.unwrap() {
            (None, Some(ab)) => final_samples[si] = Some(ab),
            (Some((loci, tot, compat, fmean, fstd)), None) => {
                pending_indices.push(si);
                pending_loci.push(loci);
                pending_meta.push((tot, compat, fmean, fstd));
            }
            _ => unreachable!(),
        }
    }

    let mut backend_desc = "cpu".to_string();

    if !pending_loci.is_empty() {
        let mut solved_all: Option<Vec<Vec<(Vec<f64>, Vec<f64>, Vec<f64>)>>> = None;

        if use_gpu {
            match CudaBackend::try_load(0) {
                Ok(cuda) => {
                    let info_str = format!(
                        "cuda:{} ({}, sm_{}{})",
                        cuda.info.flavor_str(),
                        cuda.info.device_name_str(),
                        cuda.info.cc_major,
                        cuda.info.cc_minor
                    );
                    if !quiet {
                        eprintln!("[cuffdiff-fast] using {info_str}");
                    }
                    match solve_samples_gpu(&pending_loci, cfg, &cuda) {
                        Ok(s) => {
                            backend_desc = info_str;
                            solved_all = Some(s);
                        }
                        Err(rc) => {
                            eprintln!(
                                "[cuffdiff-fast] GPU EM failed (rc={rc}), falling back to CPU"
                            );
                        }
                    }
                }
                Err(e) => {
                    eprintln!("[cuffdiff-fast] CUDA unavailable ({e}), falling back to CPU");
                }
            }
        }

        let solved_vec = match solved_all {
            Some(s) => s,
            None => pending_loci
                .iter()
                .map(|loci| solve_loci_cpu(loci, cfg, 0))
                .collect(),
        };

        for (pi, si) in pending_indices.into_iter().enumerate() {
            let (tot, compat, fmean, fstd) = pending_meta[pi];
            let ab = assemble_sample_abundance(
                reference,
                &pending_loci[pi],
                &solved_vec[pi],
                tot,
                compat,
                fmean,
                fstd,
            );
            final_samples[si] = Some(ab);
        }
    }

    Ok((
        final_samples.into_iter().map(|s| s.unwrap()).collect(),
        backend_desc,
    ))
}

fn run() -> Result<(), String> {
    let cli = parse_cli();
    let simd_name = select_simd(&cli.simd)?;

    let use_gpu = matches!(cli.device.as_str(), "gpu" | "cuda" | "auto");
    if !matches!(cli.device.as_str(), "cpu" | "gpu" | "cuda" | "auto") {
        return Err(format!(
            "unknown --device '{}': expected cpu|gpu|cuda|auto",
            cli.device
        ));
    }

    if cli.positionals.len() < 2 {
        print_usage(cli.mode);
        return Err("missing required positional arguments".to_string());
    }

    let gtf_path = Path::new(&cli.positionals[0]);
    let reference =
        load_reference(gtf_path).map_err(|e| format!("failed to read GTF {}: {e}", gtf_path.display()))?;

    let bias_fasta = match &cli.frag_bias_fasta {
        Some(p) => Some(
            GenomeFasta::load(p)
                .map_err(|e| format!("failed to read bias FASTA {}: {e}", p.display()))?,
        ),
        None => None,
    };

    fs::create_dir_all(&cli.output_dir)
        .map_err(|e| format!("failed to create {}: {e}", cli.output_dir.display()))?;

    let qcfg = QuantConfig {
        library_type: cli.library_type.clone(),
        frag_len_mean: cli.frag_len_mean,
        frag_len_std: cli.frag_len_std,
        max_mle_iterations: cli.max_mle_iterations,
        min_intron: 50,
        max_intron: 300_000,
        no_eff_len_correction: cli.no_eff_len_correction,
        no_length_correction: cli.no_length_correction,
        num_frag_count_draws: cli.num_frag_count_draws,
        seed: cli.seed,
        num_threads: cli.num_threads,
        em_tol: 1e-7,
    };

    if !cli.quiet {
        eprintln!(
            "[cuffdiff-fast] simd={simd_name} threads={} genes={} isoforms={}",
            cli.num_threads,
            reference.genes.len(),
            reference.transcripts.len()
        );
    }

    match cli.mode {
        ToolMode::Cuffquant => {
            let sample_paths = vec![cli.positionals[1].clone()];
            let (samples, backend) = load_and_solve_samples(
                &reference,
                &sample_paths,
                &qcfg,
                bias_fasta.as_ref(),
                use_gpu,
                cli.quiet,
            )?;
            let out_cxb = cli.output_dir.join("abundances.cxb");
            samples[0]
                .write_cxb(&out_cxb)
                .map_err(|e| format!("failed to write {}: {e}", out_cxb.display()))?;
            if !cli.quiet {
                eprintln!(
                    "[cuffdiff-fast] cuffquant wrote {} (backend={backend})",
                    out_cxb.display()
                );
            }
            return Ok(());
        }
        ToolMode::Cuffdiff | ToolMode::Cuffnorm => {}
    }

    // Parse condition groups (comma-separated replicates per positional arg).
    let cond_args = &cli.positionals[1..];
    let n_conds = cond_args.len();
    let labels: Vec<String> = if cli.labels.len() == n_conds {
        cli.labels.clone()
    } else {
        (0..n_conds).map(|i| format!("q{}", i + 1)).collect()
    };

    let mut flat_paths = Vec::new();
    let mut cond_samples: Vec<Vec<usize>> = Vec::with_capacity(n_conds);
    for arg in cond_args {
        let mut reps = Vec::new();
        for part in arg.split(',') {
            let p = part.trim();
            if p.is_empty() {
                continue;
            }
            reps.push(flat_paths.len());
            flat_paths.push(p.to_string());
        }
        cond_samples.push(reps);
    }

    let (samples, backend) = load_and_solve_samples(
        &reference,
        &flat_paths,
        &qcfg,
        bias_fasta.as_ref(),
        use_gpu,
        cli.quiet,
    )?;

    let norm = normalize_samples(&reference, &samples, &cli.norm_method, cli.use_total_hits);

    if cli.mode == ToolMode::Cuffnorm {
        write_cuffnorm_tables(
            &cli.output_dir,
            &reference,
            &labels,
            &cond_samples,
            &flat_paths,
            &samples,
            &norm,
        )
        .map_err(|e| format!("failed to write cuffnorm tables: {e}"))?;
        if !cli.quiet {
            eprintln!(
                "[cuffdiff-fast] cuffnorm finished in {} (backend={backend})",
                cli.output_dir.display()
            );
        }
        return Ok(());
    }

    // Cuffdiff full outputs.
    let gene_boot_refs: Vec<&[f64]> = samples.iter().map(|s| s.gene_boot_var.as_slice()).collect();
    let tx_boot_refs: Vec<&[f64]> = samples.iter().map(|s| s.tx_boot_var.as_slice()).collect();

    let gene_disp = compute_dispersion_models(
        n_conds,
        &cond_samples,
        &norm.gene_norm,
        reference.genes.len(),
        &cli.dispersion_method,
    );
    let tx_disp = compute_dispersion_models(
        n_conds,
        &cond_samples,
        &norm.tx_norm,
        reference.transcripts.len(),
        &cli.dispersion_method,
    );

    let gene_stats = summarize_condition_features(
        reference.genes.len(),
        &cond_samples,
        &norm.gene_norm,
        &norm.gene_fpkm,
        &gene_boot_refs,
        &norm.size_factors,
        &gene_disp,
        cli.min_align_count,
    );
    let tx_stats = summarize_condition_features(
        reference.transcripts.len(),
        &cond_samples,
        &norm.tx_norm,
        &norm.tx_fpkm,
        &tx_boot_refs,
        &norm.size_factors,
        &tx_disp,
        cli.min_align_count,
    );

    let gene_ids: Vec<String> = reference.genes.iter().map(|g| g.gene_id.clone()).collect();
    let gene_track_meta: Vec<(String, String, String, String, String, String)> = reference
        .genes
        .iter()
        .map(|g| {
            let tss = g
                .tx_indices
                .first()
                .map(|&ti| reference.transcripts[ti].tss_id.clone())
                .unwrap_or_else(|| "-".to_string());
            (
                g.gene_id.clone(),
                g.gene_id.clone(),
                g.gene_name.clone(),
                tss,
                g.locus_str(),
                "-".to_string(),
            )
        })
        .collect();
    let tx_ids: Vec<String> = reference
        .transcripts
        .iter()
        .map(|t| t.transcript_id.clone())
        .collect();
    let tx_track_meta: Vec<(String, String, String, String, String, String)> = reference
        .transcripts
        .iter()
        .map(|t| {
            let (s, e) = t.span();
            (
                t.transcript_id.clone(),
                t.gene_id.clone(),
                t.gene_name.clone(),
                t.tss_id.clone(),
                format!("{}:{s}-{e}", t.chrom),
                t.length().to_string(),
            )
        })
        .collect();

    write_fpkm_tracking(
        &cli.output_dir.join("genes.fpkm_tracking"),
        &labels,
        &gene_stats,
        &gene_track_meta,
    )
    .map_err(|e| format!("write genes.fpkm_tracking: {e}"))?;
    write_fpkm_tracking(
        &cli.output_dir.join("isoforms.fpkm_tracking"),
        &labels,
        &tx_stats,
        &tx_track_meta,
    )
    .map_err(|e| format!("write isoforms.fpkm_tracking: {e}"))?;

    write_count_tracking(
        &cli.output_dir.join("genes.count_tracking"),
        &labels,
        &gene_stats,
        &gene_ids,
    )
    .map_err(|e| format!("write genes.count_tracking: {e}"))?;
    write_count_tracking(
        &cli.output_dir.join("isoforms.count_tracking"),
        &labels,
        &tx_stats,
        &tx_ids,
    )
    .map_err(|e| format!("write isoforms.count_tracking: {e}"))?;

    write_read_group_tracking(
        &cli.output_dir.join("genes.read_group_tracking"),
        &labels,
        &cond_samples,
        &gene_ids,
        &samples,
        &norm,
        true,
    )
    .map_err(|e| format!("write genes.read_group_tracking: {e}"))?;
    write_read_group_tracking(
        &cli.output_dir.join("isoforms.read_group_tracking"),
        &labels,
        &cond_samples,
        &tx_ids,
        &samples,
        &norm,
        false,
    )
    .map_err(|e| format!("write isoforms.read_group_tracking: {e}"))?;

    if !cli.no_diff {
        let gene_diff_meta: Vec<(String, String, String, String)> = reference
            .genes
            .iter()
            .map(|g| {
                (
                    g.gene_id.clone(),
                    g.gene_id.clone(),
                    g.gene_name.clone(),
                    g.locus_str(),
                )
            })
            .collect();
        let tx_diff_meta: Vec<(String, String, String, String)> = reference
            .transcripts
            .iter()
            .map(|t| {
                let (s, e) = t.span();
                (
                    t.transcript_id.clone(),
                    t.gene_id.clone(),
                    t.gene_name.clone(),
                    format!("{}:{s}-{e}", t.chrom),
                )
            })
            .collect();

        let gene_diff = run_de_tests(
            &labels,
            &cond_samples,
            &gene_stats,
            &gene_diff_meta,
            cli.time_series,
            cli.min_align_count,
            cli.fdr,
        );
        let iso_diff = run_de_tests(
            &labels,
            &cond_samples,
            &tx_stats,
            &tx_diff_meta,
            cli.time_series,
            cli.min_align_count,
            cli.fdr,
        );

        write_exp_diff(&cli.output_dir.join("gene_exp.diff"), &gene_diff)
            .map_err(|e| format!("write gene_exp.diff: {e}"))?;
        write_exp_diff(&cli.output_dir.join("isoform_exp.diff"), &iso_diff)
            .map_err(|e| format!("write isoform_exp.diff: {e}"))?;

        if !cli.no_js_tests {
            let splicing = run_splicing_tests(
                &reference,
                &labels,
                &cond_samples,
                &tx_stats,
                cli.time_series,
                cli.min_align_count,
                cli.fdr,
            );
            write_splicing_diff(&cli.output_dir.join("splicing.diff"), &splicing)
                .map_err(|e| format!("write splicing.diff: {e}"))?;
        }
    }

    let cmd_line = env::args().collect::<Vec<_>>().join(" ");
    let params = vec![
        ("cmd_line", cmd_line),
        ("version", "2.2.1 (cuffdiff-fast 0.2.0)".to_string()),
        ("SVN_revision", "4237".to_string()),
        ("boost_version", "clean-room-std".to_string()),
        ("simd_backend", simd_name),
        ("compute_backend", backend.clone()),
        ("frag_bias_correct", if bias_fasta.is_some() { "on" } else { "off" }.to_string()),
        ("dispersion_method", cli.dispersion_method.clone()),
        ("library_norm_method", cli.norm_method.clone()),
        ("library_type", cli.library_type.clone()),
    ];
    write_run_info(&cli.output_dir.join("run.info"), &params)
        .map_err(|e| format!("write run.info: {e}"))?;

    if !cli.quiet {
        eprintln!(
            "[cuffdiff-fast] cuffdiff finished in {} (backend={backend})",
            cli.output_dir.display()
        );
    }
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        process::exit(1);
    }
}
