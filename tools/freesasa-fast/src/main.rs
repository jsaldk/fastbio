//! Command-line drop-in replacement for FreeSASA 2.2.1 (`freesasa`).

use freesasa_fast::backend::{detected_isa_name, ComputeBackend, SimdIsa};
use freesasa_fast::classifier::ClassifierKind;
use freesasa_fast::output::{format_result, format_tsv_header, OutputFormat};
use freesasa_fast::pdb::{parse_pdb_bytes, parse_pdb_file, ParseOptions};
use freesasa_fast::sasa::{calc_structure, Algorithm, Parameters};
use std::env;
use std::fs::{self, File};
use std::io::{self, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::process;
use std::sync::atomic::{AtomicUsize, Ordering};

struct CliConfig {
    params: Parameters,
    parse_opts: ParseOptions,
    formats: Vec<OutputFormat>,
    output_path: Option<PathBuf>,
    file_list: Option<PathBuf>,
    inputs: Vec<String>,
    resolution_set: bool,
    json_atoms: bool,
    no_log: bool,
    show_help: bool,
    show_version: bool,
    show_info: bool,
}

impl Default for CliConfig {
    fn default() -> Self {
        Self {
            params: Parameters::default(),
            parse_opts: ParseOptions::default(),
            formats: Vec::new(),
            output_path: None,
            file_list: None,
            inputs: Vec::new(),
            resolution_set: false,
            json_atoms: false,
            no_log: false,
            show_help: false,
            show_version: false,
            show_info: false,
        }
    }
}

fn print_help() {
    println!(
        "\
freesasa-fast {} (FreeSASA 2.2.1 compatible drop-in)

USAGE:
  freesasa-fast [OPTIONS] [PDB_FILE...]
  freesasa-fast [OPTIONS] -F <file_list.txt>

ALGORITHM & PRECISION:
  -L, --lee-richards          Use Lee & Richards algorithm (default)
  -S, --shrake-rupley         Use Shrake & Rupley algorithm
  -p, --probe-radius <R>      Probe radius in Angstrom [default: 1.4]
  -n, --resolution <N>        Slices per atom (L&R, default 20) or test points (S&R, default 100)
  -t, --n-threads <T>         Number of worker threads [default: 1]
  -c, --config-file <NAME>    Classifier: protor (default), naccess, oons
      --classifier <NAME>     Alias for --config-file

INPUT OPTIONS:
  -H, --hetatm                Include HETATM records
  -Y, --hydrogen              Include hydrogen atoms
  -M, --join-models           Join all MODELs into one structure
  -m, --separate-models       Calculate each MODEL separately
  -C, --separate-chains       Calculate each chain separately
  -g, --chain-groups <SPEC>   Calculate specific chain groups (e.g. AB+CD)
      --unknown <MODE>        Unknown atom handling: guess (default), skip, halt
      --skip-unknown          Skip atoms not in classifier
      --halt-at-unknown       Abort on atoms not in classifier
  -F, --file-list <FILE>      Batch mode: read one PDB path per line

OUTPUT OPTIONS:
  -f, --format <FMT>          Output format: log (default), res, seq, pdb, rsa, json, tsv
                              (supports --format=<FMT> and comma-separated lists)
  -o, --output <FILE>         Write output to file instead of stdout
      --depth <LEVEL>         JSON detail level: structure, residue (default), atom
      --no-log                Suppress default log output when other formats are given

DIAGNOSTICS:
      --isa <ISA>             Force SIMD path: auto (default), scalar, avx2, avx512
      --info                  Print build, SIMD ISA, and default parameter info
  -v, --version               Print version information
  -h, --help                  Show this help message",
        freesasa_fast::VERSION
    );
}

fn print_info() {
    println!("freesasa-fast {}", freesasa_fast::VERSION);
    println!("compatible-with : FreeSASA 2.2.1");
    println!("backend         : cpu-simd");
    println!("detected-isa    : {}", detected_isa_name());
    println!("algorithms      : lee-richards (default, n=20), shrake-rupley (n=100)");
    println!("classifiers     : protor (default), naccess, oons");
    println!("probe-radius    : 1.400 A");
    println!(
        "available-cpus  : {}",
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    );
}

fn parse_args() -> Result<CliConfig, String> {
    let mut cfg = CliConfig::default();
    let args: Vec<String> = env::args().skip(1).collect();
    let mut i = 0;
    let mut resolution_val: Option<usize> = None;

    let take_val = |idx: &mut usize, flag: &str, inline: Option<&str>| -> Result<String, String> {
        if let Some(v) = inline {
            return Ok(v.to_string());
        }
        *idx += 1;
        if *idx >= args.len() {
            return Err(format!("missing value for {}", flag));
        }
        Ok(args[*idx].clone())
    };

    while i < args.len() {
        let arg = args[i].as_str();
        if arg == "--" {
            i += 1;
            while i < args.len() {
                cfg.inputs.push(args[i].clone());
                i += 1;
            }
            break;
        }

        // Split --flag=value if present
        let (flag, inline_val) = if arg.starts_with("--") {
            match arg.split_once('=') {
                Some((k, v)) => (k, Some(v)),
                None => (arg, None),
            }
        } else {
            (arg, None)
        };

        match flag {
            "-h" | "--help" => cfg.show_help = true,
            "-v" | "--version" => cfg.show_version = true,
            "--info" => cfg.show_info = true,
            "-L" | "--lee-richards" => cfg.params.algorithm = Algorithm::LeeRichards,
            "-S" | "--shrake-rupley" => cfg.params.algorithm = Algorithm::ShrakeRupley,
            "-p" | "--probe-radius" => {
                let v = take_val(&mut i, flag, inline_val)?;
                let r: f64 = v
                    .parse()
                    .map_err(|_| format!("invalid probe radius '{}'", v))?;
                if r < 0.0 || !r.is_finite() {
                    return Err(format!("probe radius must be non-negative: {}", r));
                }
                cfg.params.probe_radius = r;
            }
            "-n" | "--resolution" => {
                let v = take_val(&mut i, flag, inline_val)?;
                let n: usize = v
                    .parse()
                    .map_err(|_| format!("invalid resolution '{}'", v))?;
                if n == 0 {
                    return Err("resolution must be >= 1".to_string());
                }
                resolution_val = Some(n);
                cfg.resolution_set = true;
            }
            "-t" | "--n-threads" | "--threads" => {
                let v = take_val(&mut i, flag, inline_val)?;
                let t: usize = v
                    .parse()
                    .map_err(|_| format!("invalid thread count '{}'", v))?;
                if t == 0 {
                    return Err("n-threads must be >= 1".to_string());
                }
                cfg.params.n_threads = t;
            }
            "-c" | "--config-file" | "--classifier" => {
                let v = take_val(&mut i, flag, inline_val)?;
                let kind = ClassifierKind::from_str(&v).ok_or_else(|| {
                    format!(
                        "unsupported classifier '{}' (expected protor, naccess, or oons)",
                        v
                    )
                })?;
                cfg.parse_opts.classifier = kind;
            }
            "-H" | "--hetatm" => cfg.parse_opts.hetatm = true,
            "-Y" | "--hydrogen" => cfg.parse_opts.hydrogen = true,
            "-M" | "--join-models" => cfg.parse_opts.join_models = true,
            "-m" | "--separate-models" => cfg.parse_opts.separate_models = true,
            "-C" | "--separate-chains" => cfg.parse_opts.separate_chains = true,
            "-g" | "--chain-groups" => {
                let v = take_val(&mut i, flag, inline_val)?;
                for grp in v.split('+') {
                    let g = grp.trim();
                    if !g.is_empty() {
                        cfg.parse_opts.chain_groups.push(g.to_string());
                    }
                }
            }
            "--skip-unknown" => {
                cfg.parse_opts.skip_unknown = true;
                cfg.parse_opts.halt_at_unknown = false;
            }
            "--halt-at-unknown" => {
                cfg.parse_opts.halt_at_unknown = true;
                cfg.parse_opts.skip_unknown = false;
            }
            "--unknown" => {
                let v = take_val(&mut i, flag, inline_val)?;
                match v.to_ascii_lowercase().as_str() {
                    "guess" => {
                        cfg.parse_opts.skip_unknown = false;
                        cfg.parse_opts.halt_at_unknown = false;
                    }
                    "skip" => {
                        cfg.parse_opts.skip_unknown = true;
                        cfg.parse_opts.halt_at_unknown = false;
                    }
                    "halt" => {
                        cfg.parse_opts.halt_at_unknown = true;
                        cfg.parse_opts.skip_unknown = false;
                    }
                    _ => {
                        return Err(format!(
                            "invalid --unknown mode '{}' (expected guess, skip, or halt)",
                            v
                        ))
                    }
                }
            }
            "-f" | "--format" => {
                let v = take_val(&mut i, flag, inline_val)?;
                for part in v.split(',') {
                    let fmt = OutputFormat::from_str(part).ok_or_else(|| {
                        format!(
                            "unknown format '{}' (expected log, res, seq, pdb, rsa, json, or tsv)",
                            part
                        )
                    })?;
                    cfg.formats.push(fmt);
                }
            }
            "-o" | "--output" => {
                let v = take_val(&mut i, flag, inline_val)?;
                cfg.output_path = Some(PathBuf::from(v));
            }
            "-F" | "--file-list" => {
                let v = take_val(&mut i, flag, inline_val)?;
                cfg.file_list = Some(PathBuf::from(v));
            }
            "--depth" => {
                let v = take_val(&mut i, flag, inline_val)?;
                cfg.json_atoms = v.eq_ignore_ascii_case("atom");
            }
            "--no-log" => cfg.no_log = true,
            "--isa" => {
                let v = take_val(&mut i, flag, inline_val)?;
                let isa = match v.to_ascii_lowercase().as_str() {
                    "auto" => SimdIsa::Auto,
                    "scalar" => SimdIsa::Scalar,
                    "avx2" => SimdIsa::Avx2,
                    "avx512" | "avx512f" => SimdIsa::Avx512,
                    _ => {
                        return Err(format!(
                            "invalid --isa '{}' (expected auto, scalar, avx2, or avx512)",
                            v
                        ))
                    }
                };
                cfg.params.backend = ComputeBackend::CpuSimd(isa);
            }
            "--no-warnings" | "--radii" => {
                // Accepted for FreeSASA CLI compatibility
                if flag == "--radii" {
                    let v = take_val(&mut i, flag, inline_val)?;
                    let kind = ClassifierKind::from_str(&v).ok_or_else(|| {
                        format!("unsupported radii set '{}' (protor, naccess, oons)", v)
                    })?;
                    cfg.parse_opts.classifier = kind;
                }
            }
            s if s.starts_with('-') && s.len() > 1 => {
                return Err(format!("unrecognized option '{}'", s));
            }
            _ => {
                cfg.inputs.push(arg.to_string());
            }
        }
        i += 1;
    }

    if let Some(n) = resolution_val {
        match cfg.params.algorithm {
            Algorithm::LeeRichards => cfg.params.n_slices = n,
            Algorithm::ShrakeRupley => cfg.params.n_points = n,
        }
    }

    if cfg.formats.is_empty() {
        if cfg.file_list.is_some() {
            cfg.formats.push(OutputFormat::Tsv);
        } else {
            cfg.formats.push(OutputFormat::Log);
        }
    }

    Ok(cfg)
}

fn process_one_file(
    path_str: &str,
    params: &Parameters,
    parse_opts: &ParseOptions,
    formats: &[OutputFormat],
    json_atoms: bool,
) -> Result<String, String> {
    let structures = if path_str == "-" {
        let mut buf = Vec::new();
        io::stdin()
            .read_to_end(&mut buf)
            .map_err(|e| format!("failed to read stdin: {}", e))?;
        parse_pdb_bytes(&buf, "stdin", parse_opts)?
    } else {
        parse_pdb_file(Path::new(path_str), parse_opts)?
    };

    let mut out = String::new();
    for st in &structures {
        let res = calc_structure(st, params, parse_opts.classifier);
        for &fmt in formats {
            out.push_str(&format_result(
                fmt,
                st,
                &res,
                params,
                parse_opts.classifier,
                json_atoms,
            ));
        }
    }
    Ok(out)
}

fn run(cfg: CliConfig) -> Result<(), String> {
    if cfg.show_help {
        print_help();
        return Ok(());
    }
    if cfg.show_version {
        println!("freesasa-fast {} (FreeSASA 2.2.1 compatible)", freesasa_fast::VERSION);
        return Ok(());
    }
    if cfg.show_info {
        print_info();
        return Ok(());
    }

    let mut files = cfg.inputs.clone();
    if let Some(ref list_path) = cfg.file_list {
        let content = fs::read_to_string(list_path)
            .map_err(|e| format!("failed to read file list {}: {}", list_path.display(), e))?;
        for line in content.lines() {
            let trimmed = line.trim();
            if !trimmed.is_empty() && !trimmed.starts_with('#') {
                files.push(trimmed.to_string());
            }
        }
    }
    if files.is_empty() {
        files.push("-".to_string());
    }

    let n_files = files.len();
    let total_threads = cfg.params.n_threads.max(1);

    let results: Vec<Result<String, String>> = if n_files == 1 || total_threads == 1 {
        files
            .iter()
            .map(|f| {
                process_one_file(
                    f,
                    &cfg.params,
                    &cfg.parse_opts,
                    &cfg.formats,
                    cfg.json_atoms,
                )
            })
            .collect()
    } else {
        // Multi-file parallel dispatch: parallelize across files with 1 thread/file
        // (or share threads if fewer files than threads).
        let workers = total_threads.min(n_files);
        let per_file_threads = (total_threads / workers).max(1);
        let mut file_params = cfg.params;
        file_params.n_threads = per_file_threads;

        let mut slots: Vec<Option<Result<String, String>>> = (0..n_files).map(|_| None).collect();
        let next = AtomicUsize::new(0);
        let slots_ptr = slots.as_mut_ptr() as usize;

        std::thread::scope(|scope| {
            for _ in 0..workers {
                let files_ref = &files;
                let opts_ref = &cfg.parse_opts;
                let fmts_ref = &cfg.formats;
                let counter = &next;
                let json_atoms = cfg.json_atoms;
                scope.spawn(move || {
                    let base = slots_ptr as *mut Option<Result<String, String>>;
                    loop {
                        let idx = counter.fetch_add(1, Ordering::Relaxed);
                        if idx >= n_files {
                            break;
                        }
                        let r = process_one_file(
                            &files_ref[idx],
                            &file_params,
                            opts_ref,
                            fmts_ref,
                            json_atoms,
                        );
                        unsafe {
                            *base.add(idx) = Some(r);
                        }
                    }
                });
            }
        });

        slots.into_iter().map(|s| s.unwrap()).collect()
    };

    let stdout = io::stdout();
    let mut writer: Box<dyn Write> = match &cfg.output_path {
        Some(p) => {
            let f = File::create(p)
                .map_err(|e| format!("failed to create output {}: {}", p.display(), e))?;
            Box::new(BufWriter::new(f))
        }
        None => Box::new(BufWriter::new(stdout.lock())),
    };

    if cfg.formats.len() == 1 && cfg.formats[0] == OutputFormat::Tsv {
        writer
            .write_all(format_tsv_header().as_bytes())
            .map_err(|e| format!("write error: {}", e))?;
    }

    for r in results {
        let text = r?;
        writer
            .write_all(text.as_bytes())
            .map_err(|e| format!("write error: {}", e))?;
    }
    writer.flush().map_err(|e| format!("flush error: {}", e))?;
    Ok(())
}

fn main() {
    let cfg = match parse_args() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("freesasa-fast: error: {}", e);
            process::exit(2);
        }
    };
    if let Err(e) = run(cfg) {
        eprintln!("freesasa-fast: error: {}", e);
        process::exit(1);
    }
}
