use anyhow::{bail, Context, Result};
use clap::{Parser, ValueEnum};
use enzymm_fast::matcher::{cpu_isa_name, IgnoreChain, JessParams};
use enzymm_fast::output::{write_matches_pdbs, write_results_tsv, PocketResidues};
use enzymm_fast::pack::save_pack;
use enzymm_fast::pdb::{file_stem_like_python, load_molecules};
use enzymm_fast::template::{default_enzymm_template_dir, default_pack_path, load_templates_from_dir};
use enzymm_fast::{DeviceMode, EngineConfig, EnzymmEngine};
use rustc_hash::FxHashMap;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Clone, Copy, ValueEnum, Debug)]
enum DeviceArg {
    Auto,
    Cuda,
    Cpu,
}

#[derive(Clone, Copy, ValueEnum, Debug)]
enum IgnoreChainArg {
    Residues,
    None,
    Atoms,
}

/// EnzyMM-Fast: Pure Rust + C + CUDA SIMD-accelerated M-CSA 3D geometric catalytic motif matcher.
#[derive(Parser, Debug)]
#[command(
    name = "enzymm-fast",
    version,
    about = "Pure Rust + C + CUDA SIMD rewrite of EnzyMM (M-CSA 3D catalytic motif matching)"
)]
struct Cli {
    /// Output TSV file path (required for standard search mode)
    #[arg(short = 'o', long = "output")]
    output: Option<PathBuf>,

    /// Input PDB / .pdb.gz / mmCIF / .cif.gz structure file(s) (repeatable)
    #[arg(short = 'i', long = "input", action = clap::ArgAction::Append)]
    inputs: Vec<PathBuf>,

    /// File containing a list of structure paths (one per line)
    #[arg(short = 'l', long = "list", action = clap::ArgAction::Append)]
    lists: Vec<PathBuf>,

    /// Number of CPU threads (0 = all available, negative = leave |N| free)
    #[arg(short = 'j', long = "jobs", alias = "threads", default_value_t = 0)]
    jobs: i32,

    /// Compute device: auto (CUDA GPU if visible, else multithreaded SIMD CPU), cuda, or cpu
    #[arg(long = "device", value_enum, default_value_t = DeviceArg::Auto)]
    device: DeviceArg,

    /// CUDA GPU index
    #[arg(long = "gpu", default_value_t = 0)]
    gpu: i32,

    /// Output directory for matched PDB coordinate files
    #[arg(long = "pdbs")]
    pdbs: Option<PathBuf>,

    /// Fixed Jess parameters for all templates: RMSD DISTANCE MAX_DYNAMIC_DISTANCE
    #[arg(short = 'p', long = "parameters", num_args = 3, value_names = ["RMSD", "DIST", "MAX_DYN"])]
    parameters: Option<Vec<f64>>,

    /// Path to directory containing Jess template .pdb files (searched recursively)
    #[arg(short = 't', long = "template-dir")]
    template_dir: Option<PathBuf>,

    /// Path to pre-compiled binary template pack (.ezm)
    #[arg(long = "pack", env = "ENZYMM_FAST_PACK")]
    pack: Option<PathBuf>,

    /// Path to EnzyMM annotation JSON data directory
    #[arg(long = "data-dir")]
    data_dir: Option<PathBuf>,

    /// Exclude atoms with B-factor / pLDDT below this cutoff
    #[arg(short = 'c', long = "conservation-cutoff", default_value_t = 0.0)]
    conservation_cutoff: f64,

    /// Print progress and stage timing to stderr
    #[arg(short = 'v', long = "verbose")]
    verbose: bool,

    /// Enable warnings
    #[arg(short = 'w', long = "warn")]
    warn: bool,

    /// Include query structure in --pdbs output
    #[arg(short = 'q', long = "include-query")]
    include_query: bool,

    /// Include template structure in --pdbs output
    #[arg(long = "include-template")]
    include_template: bool,

    /// Retain matches predicted as false by the logistic regression ensemble
    #[arg(short = 'u', long = "unfiltered")]
    unfiltered: bool,

    /// Write PDB matches transformed into the template coordinate frame
    #[arg(long = "transform")]
    transform: bool,

    /// Stop searching smaller templates once a larger effective-size template matches
    #[arg(long = "skip-smaller-hits")]
    skip_smaller_hits: bool,

    /// Also search templates with effective_size < 3
    #[arg(long = "match-small-templates")]
    match_small_templates: bool,

    /// Do not attach M-CSA homolog residue annotations
    #[arg(long = "skip-annotation")]
    skip_annotation: bool,

    /// Chain handling mode (EnzyMM default: residues)
    #[arg(long = "ignore-chain", value_enum, default_value_t = IgnoreChainArg::Residues)]
    ignore_chain: IgnoreChainArg,

    /// Optional P2Rank/prank-rs predictions CSV file or directory for pocket-gated calls
    #[arg(long = "pockets")]
    pockets: Option<PathBuf>,

    /// Minimum number of matched catalytic residues required inside a P2Rank pocket
    #[arg(long = "min-pocket-residues", default_value_t = 2)]
    min_pocket_residues: usize,

    /// Build a binary .ezm template+annotation pack at this path and exit
    #[arg(long = "build-pack")]
    build_pack: Option<PathBuf>,

    /// Benchmark mode: run N search repeats (after loading) and report median timing
    #[arg(long = "bench-repeats", default_value_t = 0)]
    bench_repeats: usize,

    /// Print CPU/GPU capabilities and template library info, then exit
    #[arg(long = "info")]
    info: bool,
}

fn configure_threads(jobs: i32) {
    let avail = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let n = if jobs > 0 {
        jobs as usize
    } else if jobs < 0 {
        avail.saturating_sub((-jobs) as usize).max(1)
    } else if let Ok(s) = std::env::var("SLURM_CPUS_PER_TASK") {
        s.parse::<usize>().unwrap_or(avail)
    } else {
        avail
    };
    let _ = rayon::ThreadPoolBuilder::new().num_threads(n).build_global();
}

fn collect_input_paths(inputs: &[PathBuf], lists: &[PathBuf]) -> Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    for p in inputs {
        files.push(p.clone());
    }
    for lp in lists {
        let txt = fs::read_to_string(lp)
            .with_context(|| format!("Failed to read list file {}", lp.display()))?;
        for line in txt.lines() {
            let t = line.trim();
            if !t.is_empty() && !t.starts_with('#') {
                files.push(PathBuf::from(t));
            }
        }
    }
    Ok(files)
}

fn load_pockets_map(
    pockets_path: &std::path::Path,
    molecules: &[enzymm_fast::pdb::Molecule],
) -> Result<FxHashMap<String, PocketResidues>> {
    let mut map = FxHashMap::default();
    if pockets_path.is_file() {
        let pk = PocketResidues::load_p2rank_csv(pockets_path)?;
        for m in molecules {
            map.insert(m.id.clone(), pk.clone());
        }
    } else if pockets_path.is_dir() {
        for m in molecules {
            let stem = file_stem_like_python(std::path::Path::new(&m.path));
            let cands = [
                pockets_path.join(format!("{}.pdb_predictions.csv", stem)),
                pockets_path.join(format!("{}.cif_predictions.csv", stem)),
                pockets_path.join(format!("{}_predictions.csv", stem)),
                pockets_path.join(format!("{}.pdb_predictions.csv", m.id)),
                pockets_path.join(format!("{}_predictions.csv", m.id)),
            ];
            for c in cands {
                if c.is_file() {
                    map.insert(m.id.clone(), PocketResidues::load_p2rank_csv(&c)?);
                    break;
                }
            }
        }
    } else {
        bail!("Pockets path {} not found", pockets_path.display());
    }
    Ok(map)
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    configure_threads(cli.jobs);

    // Build-pack utility mode
    if let Some(ref pack_out) = cli.build_pack {
        let t0 = Instant::now();
        let tdir = cli
            .template_dir
            .clone()
            .unwrap_or_else(default_enzymm_template_dir);
        let (tpls, ens) = load_templates_from_dir(
            &tdir,
            cli.data_dir.as_deref(),
            !cli.skip_annotation,
        )?;
        save_pack(pack_out, &tpls, &ens)?;
        eprintln!(
            "Packed {} templates from {} -> {} in {:.3}s",
            tpls.len(),
            tdir.display(),
            pack_out.display(),
            t0.elapsed().as_secs_f64()
        );
        return Ok(());
    }

    // Info diagnostic mode
    if cli.info {
        println!("enzymm-fast {}", env!("CARGO_PKG_VERSION"));
        println!("CPU SIMD ISA : {}", cpu_isa_name());
        println!("CPU threads  : {}", rayon::current_num_threads());
        println!(
            "Default pack : {}",
            default_pack_path()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| "(none; falls back to template dir)".to_string())
        );
        let probe = EnzymmEngine::load_library(
            cli.template_dir.as_deref(),
            cli.pack.as_deref(),
            cli.data_dir.as_deref(),
            true,
        );
        if let Ok((tpls, ens, src)) = probe {
            println!("Templates    : {} ({})", tpls.len(), src);
            match EnzymmEngine::new(
                tpls,
                ens,
                EngineConfig {
                    device: DeviceMode::Auto,
                    gpu_id: cli.gpu,
                    fixed_params: None,
                    ignore_chain: IgnoreChain::Residues,
                    filter_matches: true,
                    skip_smaller_hits: false,
                    match_small_templates: false,
                },
            ) {
                Ok(eng) => println!("Auto backend : {}", eng.backend_label),
                Err(e) => println!("Auto backend : error ({e})"),
            }
        }
        return Ok(());
    }

    let t_total = Instant::now();
    let files = collect_input_paths(&cli.inputs, &cli.lists)?;
    if files.is_empty() {
        bail!("No input files were passed. Use -i and/or -l.");
    }
    if cli.bench_repeats == 0 && cli.output.is_none() {
        bail!("--output (-o) is required unless --bench-repeats is set.");
    }

    let t_load_mol = Instant::now();
    let molecules = load_molecules(&files, cli.conservation_cutoff, false, false, false)?;
    let dt_mol = t_load_mol.elapsed().as_secs_f64();

    let t_load_tpl = Instant::now();
    let (templates, ensemble, tpl_src) = EnzymmEngine::load_library(
        cli.template_dir.as_deref(),
        cli.pack.as_deref(),
        cli.data_dir.as_deref(),
        !cli.skip_annotation,
    )?;
    let dt_tpl = t_load_tpl.elapsed().as_secs_f64();

    let fixed_params = cli.parameters.as_ref().map(|p| JessParams {
        rmsd: p[0],
        distance: p[1],
        max_dynamic_distance: p[2],
    });
    let device = match cli.device {
        DeviceArg::Auto => DeviceMode::Auto,
        DeviceArg::Cuda => DeviceMode::Cuda,
        DeviceArg::Cpu => DeviceMode::Cpu,
    };
    let ignore_chain = match cli.ignore_chain {
        IgnoreChainArg::Residues => IgnoreChain::Residues,
        IgnoreChainArg::None => IgnoreChain::None,
        IgnoreChainArg::Atoms => IgnoreChain::Atoms,
    };

    let t_init = Instant::now();
    let mut engine = EnzymmEngine::new(
        templates,
        ensemble,
        EngineConfig {
            device,
            gpu_id: cli.gpu,
            fixed_params,
            ignore_chain,
            filter_matches: !cli.unfiltered,
            skip_smaller_hits: cli.skip_smaller_hits,
            match_small_templates: cli.match_small_templates,
        },
    )?;
    let dt_init = t_init.elapsed().as_secs_f64();

    if cli.bench_repeats > 0 {
        let mut times = Vec::with_capacity(cli.bench_repeats);
        let mut last_hits = 0usize;
        let mut last_ov = 0usize;
        for _ in 0..cli.bench_repeats {
            let t0 = Instant::now();
            let (res, ov) = engine.search(&molecules)?;
            let dt = t0.elapsed().as_secs_f64();
            last_hits = res.iter().map(|v| v.len()).sum();
            last_ov = ov;
            times.push(dt);
        }
        times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med = times[times.len() / 2];
        let min = times[0];
        println!(
            "BENCH backend=\"{}\" mols={} active_tpls={} hits={} overflows={} load_mol_s={:.4} load_tpl_s={:.4} init_s={:.4} search_med_s={:.4} search_min_s={:.4} struct_per_s={:.1}",
            engine.backend_label,
            molecules.len(),
            engine.prepared_lib.templates.len(),
            last_hits,
            last_ov,
            dt_mol,
            dt_tpl,
            dt_init,
            med,
            min,
            (molecules.len() as f64) / med,
        );
        return Ok(());
    }

    let t_search = Instant::now();
    let (all_matches, overflows) = engine.search(&molecules)?;
    let dt_search = t_search.elapsed().as_secs_f64();

    let pockets_map = match &cli.pockets {
        Some(p) => Some(load_pockets_map(p, &molecules)?),
        None => None,
    };

    let cmd_line: String = std::env::args().collect::<Vec<_>>().join(" ");
    let out_tsv = cli.output.as_ref().unwrap();
    let n_written = write_results_tsv(
        out_tsv,
        &cmd_line,
        &molecules,
        &all_matches,
        &engine.templates,
        pockets_map.as_ref(),
        cli.min_pocket_residues,
    )?;

    if let Some(ref pdbs_dir) = cli.pdbs {
        write_matches_pdbs(
            pdbs_dir,
            &molecules,
            &all_matches,
            &engine.templates,
            cli.include_query,
            cli.include_template,
            cli.transform,
        )?;
    }

    if cli.verbose {
        eprintln!(
            "enzymm-fast: backend={} | templates={} ({}) | mols={} | matches={} | overflows={} | load_mol={:.3}s load_tpl={:.3}s init={:.3}s search={:.3}s total={:.3}s",
            engine.backend_label,
            engine.prepared_lib.templates.len(),
            tpl_src,
            molecules.len(),
            n_written,
            overflows,
            dt_mol,
            dt_tpl,
            dt_init,
            dt_search,
            t_total.elapsed().as_secs_f64(),
        );
    }

    Ok(())
}
