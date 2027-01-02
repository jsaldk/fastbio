use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::atomic::{AtomicUsize, Ordering};

use propka_fast::energy::CpuSimd;
use propka_fast::output::PROPKA_COMPAT_VERSION;
use propka_fast::params::Parameters;
use propka_fast::{parse_titrate_only, run_pdb_file, Options};

struct CliArgs {
    files: Vec<PathBuf>,
    params_path: Option<PathBuf>,
    out_dir: Option<PathBuf>,
    threads: usize,
    options: Options,
    show_help: bool,
    show_version: bool,
    show_info: bool,
}

fn print_help(prog: &str) {
    println!(
        "usage: {prog} [OPTIONS] <pdb> [pdb2 ...]\n\
\n\
PROPKA 3.5.1 compatible zero-Python native Rust pKa predictor (propka-fast).\n\
\n\
Options:\n\
  -f, --file <FILE>              Add input PDB file (repeatable)\n\
  -F, --file-list <LIST>         Batch mode: file with one PDB path per line\n\
  -o, --pH <FLOAT>               pH value for stability calculations [7.0]\n\
  -r, --reference <REF>          Reference state [neutral|low-pH] [neutral]\n\
  -c, --chain <CHAIN>            Include only specified chain (repeatable)\n\
  -i, --titrate_only <LIST>      Comma-separated chain:resnum list\n\
  -p, --parameters <FILE>        Custom propka.cfg parameter file\n\
  -w, --window <MIN MAX STEP>    pH window for folding profile [0.0 14.0 1.0]\n\
  -g, --grid <MIN MAX STEP>      pH grid for profiles [0.0 14.0 0.1]\n\
  -d, --display-coupled-residues Output alternative state for coupled residues\n\
  -k, --keep-protons             Keep protons present in input PDB\n\
      --protonate-all            Protonate all heavy atoms\n\
  -q, --quiet                    Suppress informational stdout output\n\
      --log-level <LEVEL>        Logging level (DEBUG|INFO|WARNING|ERROR|CRITICAL)\n\
      --threads <N>              Worker threads for multi-file batches [1]\n\
      --out-dir <DIR>            Directory for output .pka files [cwd]\n\
      --version                  Print version and exit\n\
      --info                     Print implementation details and exit\n\
  -h, --help                     Print this help message and exit"
    );
}

fn print_info() {
    println!(
        "propka-fast {} (PROPKA {} algorithm compatible)\n\
Runtime:   zero-Python native Rust (zero external crate dependencies)\n\
CPU SIMD:  {}\n\
Algorithm: Olsson et al. JCTC 2011; Sondergaard et al. JCTC 2011 (VersionA)\n\
Features:  flat counting-sort spatial grid, runtime-dispatched AVX-512/AVX2\n\
           radial-volume desolvation, VSEPR protonation, ligand SYBYL typing,\n\
           iterative & coupled pKa solver, multi-threaded batch processing (--threads / -F)\n\
License:   LGPL-2.1",
        env!("CARGO_PKG_VERSION"),
        PROPKA_COMPAT_VERSION,
        CpuSimd::active().name()
    );
}

fn next_val(args: &[String], idx: &mut usize, flag: &str) -> Result<String, String> {
    *idx += 1;
    args.get(*idx)
        .cloned()
        .ok_or_else(|| format!("missing value for {flag}"))
}

fn split_eq(arg: &str) -> (&str, Option<&str>) {
    match arg.find('=') {
        Some(pos) => (&arg[..pos], Some(&arg[pos + 1..])),
        None => (arg, None),
    }
}

fn parse_args(args: &[String]) -> Result<CliArgs, String> {
    let mut cli = CliArgs {
        files: Vec::new(),
        params_path: None,
        out_dir: None,
        threads: 1,
        options: Options::default(),
        show_help: false,
        show_version: false,
        show_info: false,
    };
    let mut chains: Vec<String> = Vec::new();
    let mut idx = 1;
    while idx < args.len() {
        let raw = &args[idx];
        if raw == "--" {
            for rest in &args[idx + 1..] {
                cli.files.push(PathBuf::from(rest));
            }
            break;
        }
        let (flag, inline_val) = if raw.starts_with("--") {
            split_eq(raw)
        } else {
            (raw.as_str(), None)
        };

        let take_val = |idx: &mut usize| -> Result<String, String> {
            if let Some(v) = inline_val {
                Ok(v.to_string())
            } else {
                next_val(args, idx, flag)
            }
        };

        match flag {
            "-h" | "--help" => {
                cli.show_help = true;
                return Ok(cli);
            }
            "--version" => {
                cli.show_version = true;
                return Ok(cli);
            }
            "--info" => {
                cli.show_info = true;
                return Ok(cli);
            }
            "-f" | "--file" => {
                let v = take_val(&mut idx)?;
                cli.files.push(PathBuf::from(v));
            }
            "-F" | "--file-list" => {
                let v = take_val(&mut idx)?;
                let list_txt = std::fs::read_to_string(&v)
                    .map_err(|e| format!("failed to read file list {v}: {e}"))?;
                for line in list_txt.lines() {
                    let t = line.trim();
                    if !t.is_empty() && !t.starts_with('#') {
                        cli.files.push(PathBuf::from(t));
                    }
                }
            }
            "-o" | "--pH" => {
                let v = take_val(&mut idx)?;
                cli.options.ph = v
                    .parse::<f64>()
                    .map_err(|_| format!("invalid --pH value: {v}"))?;
            }
            "-r" | "--reference" => {
                cli.options.reference = take_val(&mut idx)?;
            }
            "-c" | "--chain" => {
                chains.push(take_val(&mut idx)?);
            }
            "-i" | "--titrate_only" => {
                let v = take_val(&mut idx)?;
                cli.options.titrate_only = Some(parse_titrate_only(&v)?);
            }
            "-p" | "--parameters" => {
                let v = take_val(&mut idx)?;
                cli.params_path = Some(PathBuf::from(v));
            }
            "-w" | "--window" => {
                let a: f64 = next_val(args, &mut idx, flag)?
                    .parse()
                    .map_err(|_| "invalid --window min".to_string())?;
                let b: f64 = next_val(args, &mut idx, flag)?
                    .parse()
                    .map_err(|_| "invalid --window max".to_string())?;
                let c: f64 = next_val(args, &mut idx, flag)?
                    .parse()
                    .map_err(|_| "invalid --window step".to_string())?;
                cli.options.window = [a, b, c];
            }
            "-g" | "--grid" => {
                let a: f64 = next_val(args, &mut idx, flag)?
                    .parse()
                    .map_err(|_| "invalid --grid min".to_string())?;
                let b: f64 = next_val(args, &mut idx, flag)?
                    .parse()
                    .map_err(|_| "invalid --grid max".to_string())?;
                let c: f64 = next_val(args, &mut idx, flag)?
                    .parse()
                    .map_err(|_| "invalid --grid step".to_string())?;
                cli.options.grid = [a, b, c];
            }
            "-d" | "--display-coupled-residues" => {
                cli.options.display_coupled_residues = true;
            }
            "-k" | "--keep-protons" => {
                cli.options.keep_protons = true;
            }
            "--protonate-all" => {
                cli.options.protonate_all = true;
            }
            "-q" | "--quiet" => {
                cli.options.quiet = true;
            }
            "--log-level" => {
                let lvl = take_val(&mut idx)?;
                if matches!(lvl.as_str(), "WARNING" | "ERROR" | "CRITICAL") {
                    cli.options.quiet = true;
                }
            }
            "--threads" | "-j" => {
                let v = take_val(&mut idx)?;
                cli.threads = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --threads value: {v}"))?
                    .max(1);
            }
            "--out-dir" => {
                cli.out_dir = Some(PathBuf::from(take_val(&mut idx)?));
            }
            "-l" | "--reuse-ligand-mol2-files" => {}
            other if other.starts_with('-') => {
                return Err(format!("unrecognized argument: {other}"));
            }
            pos => {
                cli.files.push(PathBuf::from(pos));
            }
        }
        idx += 1;
    }

    if !chains.is_empty() {
        cli.options.chains = Some(chains);
    }
    Ok(cli)
}

fn main() -> ExitCode {
    if let Ok(v) = std::env::var("PROPKA_FAST_SIMD") {
        let req = match v.as_str() {
            "scalar" => Some(CpuSimd::Scalar),
            "avx2" => Some(CpuSimd::Avx2),
            "avx512" => Some(CpuSimd::Avx512),
            _ => None,
        };
        CpuSimd::set_forced(req);
    }
    let args: Vec<String> = std::env::args().collect();
    let prog = args.first().map(|s| s.as_str()).unwrap_or("propka-fast");

    let cli = match parse_args(&args) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(2);
        }
    };

    if cli.show_help {
        print_help(prog);
        return ExitCode::SUCCESS;
    }
    if cli.show_version {
        println!("propka3 {PROPKA_COMPAT_VERSION} (propka-fast {})", env!("CARGO_PKG_VERSION"));
        return ExitCode::SUCCESS;
    }
    if cli.show_info {
        print_info();
        return ExitCode::SUCCESS;
    }
    if cli.files.is_empty() {
        eprintln!("error: at least one input PDB file is required (try --help)");
        return ExitCode::from(2);
    }

    let params = match &cli.params_path {
        Some(p) => match std::fs::read_to_string(p)
            .map_err(|e| format!("failed to read parameter file {}: {e}", p.display()))
            .and_then(|s| Parameters::from_cfg_str(&s))
        {
            Ok(p) => p,
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::FAILURE;
            }
        },
        None => Parameters::default_propka35(),
    };

    if let Some(dir) = &cli.out_dir {
        if let Err(e) = std::fs::create_dir_all(dir) {
            eprintln!("error: failed to create output directory {}: {e}", dir.display());
            return ExitCode::FAILURE;
        }
    }

    let n_files = cli.files.len();
    let workers = cli.threads.min(n_files).max(1);

    if workers == 1 {
        for path in &cli.files {
            match run_pdb_file(path, &params, &cli.options, cli.out_dir.as_deref()) {
                Ok((out_path, _)) => {
                    if !cli.options.quiet {
                        println!("Writing {}", out_path.display());
                    }
                }
                Err(e) => {
                    eprintln!("error processing {}: {e}", path.display());
                    return ExitCode::FAILURE;
                }
            }
        }
        return ExitCode::SUCCESS;
    }

    // Largest-first scheduling eliminates multi-thread tail stragglers in batches.
    let mut order: Vec<usize> = (0..n_files).collect();
    let sizes: Vec<u64> = cli
        .files
        .iter()
        .map(|p| std::fs::metadata(p).map(|m| m.len()).unwrap_or(0))
        .collect();
    order.sort_by(|&a, &b| sizes[b].cmp(&sizes[a]).then(a.cmp(&b)));

    let next_idx = AtomicUsize::new(0);
    let errors: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
    let files_ref = &cli.files;
    let order_ref = &order;
    let params_ref = &params;
    let opts_ref = &cli.options;
    let out_dir_ref = cli.out_dir.as_deref();

    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| loop {
                let k = next_idx.fetch_add(1, Ordering::Relaxed);
                if k >= order_ref.len() {
                    break;
                }
                let path = &files_ref[order_ref[k]];
                match run_pdb_file(path, params_ref, opts_ref, out_dir_ref) {
                    Ok((out_path, _)) => {
                        if !opts_ref.quiet {
                            println!("Writing {}", out_path.display());
                        }
                    }
                    Err(e) => {
                        errors
                            .lock()
                            .unwrap()
                            .push(format!("{}: {e}", path.display()));
                    }
                }
            });
        }
    });

    let errs = errors.into_inner().unwrap();
    if !errs.is_empty() {
        for e in errs {
            eprintln!("error: {e}");
        }
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}
