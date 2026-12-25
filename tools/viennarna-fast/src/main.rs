use std::env;
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use viennarna_fast::eval::eval_structure;
use viennarna_fast::fold::{fold_mfe_with_ws, FoldResult, MfeWorkspace};
use viennarna_fast::gpu::{get_cuda_backend, gpu_fold_mfe_batch, gpu_pf_batch};
use viennarna_fast::io::{parse_eval_records, parse_fold_records, read_file_maybe_gz, read_stdin_all};
use viennarna_fast::params::{normalize_rna_seq, EnergyParams, FoldConfig};
use viennarna_fast::pf::{compute_pf_with_ws, PfResult, PfWorkspace};
use viennarna_fast::simd::backend_name;

const VERSION_STR: &str = "0.2.0";

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode {
    Fold,
    Eval,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum DeviceMode {
    Cpu,
    Gpu,
    Auto,
}

fn default_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
}

fn print_fold_help() {
    println!(
        "viennarna-fast {VERSION_STR} (RNAfold drop-in, ViennaRNA 2.5.1 compatible; SIMD={})\n\
         Usage: RNAfold [OPTIONS] [<input0.fa>] ...\n\n\
         General Options:\n\
         \x20 -h, --help                Print help and exit\n\
         \x20 -V, --version             Print version and exit\n\
         \x20 -v, --verbose             Be verbose\n\
         \x20 -j, --jobs[=N], --threads N  Number of CPU threads (default: 1; 0 = all cores)\n\
         \x20 -i, --infile=<file>       Read input from file (supports .gz)\n\
         \x20 -o, --outfile[=<file>]    Write output to file\n\
         \x20     --noPS                  Do not produce PostScript structure plot\n\
         \x20     --noDP                  Do not produce PostScript dot plot\n\
         \x20     --noconv                Do not substitute T with U\n\
         \x20     --maxBPspan=INT         Maximum base pair span (default: -1)\n\n\
         Algorithms:\n\
         \x20 -p, --partfunc[=INT]      Calculate partition function, centroid, and diversity\n\
         \x20     --MEA[=gamma]           Calculate Maximum Expected Accuracy structure (default gamma=1.0)\n\
         \x20 -c, --circ                Assume circular RNA molecule\n\n\
         Model Details (Turner 2004):\n\
         \x20 -T, --temp=DOUBLE         Rescale energy parameters to temp C (default: 37.0)\n\
         \x20 -4, --noTetra             Disable special tri-, tetra-, and hexaloop energies\n\
         \x20 -d, --dangles=0|1|2       Dangling end treatment (default: 2)\n\
         \x20     --noLP                  Forbid lonely base pairs\n\
         \x20     --noGU                  Forbid G-U pairs\n\
         \x20     --noClosingGU           Forbid G-U closing pairs\n\n\
         Acceleration Options:\n\
         \x20     --device cpu|gpu|auto   Compute backend (default: cpu; 0 MiB VRAM)\n\
         \x20     --gpu 0|1               Shortcut for --device cpu / --device gpu",
        backend_name()
    );
}

fn print_eval_help() {
    println!(
        "viennarna-fast {VERSION_STR} (RNAeval drop-in, ViennaRNA 2.5.1 compatible; SIMD={})\n\
         Usage: RNAeval [OPTIONS] [<input0>] ...\n\n\
         Options:\n\
         \x20 -h, --help                Print help and exit\n\
         \x20 -V, --version             Print version and exit\n\
         \x20 -v, --verbose             Print per-loop energy breakdown\n\
         \x20 -j, --jobs[=N], --threads N  Number of CPU threads (default: 1; 0 = all cores)\n\
         \x20 -i, --infile=<file>       Read input from file (supports .gz)\n\
         \x20     --noconv                Do not substitute T with U\n\
         \x20 -T, --temp=DOUBLE         Rescale energy parameters to temp C (default: 37.0)\n\
         \x20 -4, --noTetra             Disable special tri-, tetra-, and hexaloop energies\n\
         \x20 -d, --dangles=0|1|2       Dangling end treatment (default: 2)\n\
         \x20 -c, --circ                Assume circular RNA molecule",
        backend_name()
    );
}

fn format_vienna_energy(dcal: i32) -> String {
    format!("{:6.2}", (dcal as f64) / 100.0)
}

fn format_vienna_f64(val: f64) -> String {
    format!("{:6.2}", val)
}

fn format_freq(v: f64) -> String {
    // Match printf("%g", v) formatting closely
    let s = format!("{:.7}", v);
    if v == 0.0 {
        return "0".to_string();
    }
    if (1e-4..1e6).contains(&v) {
        // 6 significant digits like C %g
        let prec = if v >= 1.0 {
            5
        } else {
            let exp = v.log10().floor() as i32;
            (5 - exp).max(0) as usize
        };
        let raw = format!("{:.*}", prec, v);
        let trimmed = raw.trim_end_matches('0').trim_end_matches('.');
        trimmed.to_string()
    } else {
        let _ = s;
        format!("{:.5e}", v)
    }
}

fn validate_seq_chars(seq: &str) -> Result<(), String> {
    if seq.is_empty() {
        return Err("empty sequence".into());
    }
    for (i, b) in seq.bytes().enumerate() {
        if !b.is_ascii_alphabetic() {
            return Err(format!(
                "invalid character '{}' in sequence at position {}",
                b as char,
                i + 1
            ));
        }
    }
    Ok(())
}

fn run_fold(args: &[String]) -> Result<(), String> {
    let mut cfg = FoldConfig::default();
    let mut device = DeviceMode::Cpu; // STRICT DEFAULT: pure CPU, 0 MiB VRAM
    let mut threads: usize = 1;
    let mut infiles: Vec<PathBuf> = Vec::new();
    let mut outfile: Option<PathBuf> = None;
    let mut verbose = false;

    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "-h" | "--help" | "--detailed-help" | "--full-help" => {
                print_fold_help();
                return Ok(());
            }
            "-V" | "--version" => {
                println!("RNAfold 2.5.1 (viennarna-fast {VERSION_STR})");
                return Ok(());
            }
            "-v" | "--verbose" => verbose = true,
            "--noPS" => cfg.no_ps = true,
            "--noDP" => cfg.no_dp = true,
            "--noconv" => cfg.no_conv = true,
            "--noLP" => cfg.no_lp = true,
            "--noGU" => cfg.no_gu = true,
            "--noClosingGU" => cfg.no_closing_gu = true,
            "-4" | "--noTetra" => cfg.no_tetra = true,
            "-c" | "--circ" => cfg.circ = true,
            "-p" | "--partfunc" => {
                cfg.partfunc = true;
                if i + 1 < args.len() {
                    if let Ok(v) = args[i + 1].parse::<i32>() {
                        if v == 0 {
                            cfg.partfunc = false;
                        }
                        i += 1;
                    }
                }
            }
            "--MEA" => {
                cfg.mea = true;
                cfg.partfunc = true;
            }
            "-T" | "--temp" => {
                i += 1;
                if i >= args.len() {
                    return Err("missing argument for -T/--temp".into());
                }
                cfg.temp_c = args[i]
                    .parse::<f64>()
                    .map_err(|_| format!("invalid temperature '{}'", args[i]))?;
            }
            "-d" | "--dangles" => {
                i += 1;
                if i >= args.len() {
                    return Err("missing argument for -d/--dangles".into());
                }
                let d = args[i]
                    .parse::<i32>()
                    .map_err(|_| format!("invalid dangles '{}'", args[i]))?;
                if d != 0 && d != 1 && d != 2 {
                    return Err(format!("unsupported dangles mode -d {d} (supported: 0, 1, 2)"));
                }
                cfg.dangles = d;
            }
            "-j" | "--jobs" | "--threads" => {
                if i + 1 < args.len() && !args[i + 1].starts_with('-') {
                    if let Ok(n) = args[i + 1].parse::<usize>() {
                        threads = if n == 0 { default_threads() } else { n };
                        i += 1;
                    } else if a == "--threads" {
                        return Err(format!("invalid thread count '{}'", args[i + 1]));
                    } else {
                        threads = default_threads();
                    }
                } else {
                    threads = default_threads();
                }
            }
            "-i" | "--infile" => {
                i += 1;
                if i >= args.len() {
                    return Err("missing argument for -i/--infile".into());
                }
                infiles.push(PathBuf::from(&args[i]));
            }
            "-o" | "--outfile" => {
                if i + 1 < args.len() && !args[i + 1].starts_with('-') {
                    outfile = Some(PathBuf::from(&args[i + 1]));
                    i += 1;
                } else {
                    outfile = Some(PathBuf::from("RNAfold_output.fold"));
                }
            }
            "--device" => {
                i += 1;
                if i >= args.len() {
                    return Err("missing argument for --device".into());
                }
                device = match args[i].to_ascii_lowercase().as_str() {
                    "cpu" => DeviceMode::Cpu,
                    "gpu" | "cuda" => DeviceMode::Gpu,
                    "auto" => DeviceMode::Auto,
                    other => return Err(format!("invalid --device '{other}' (expected cpu|gpu|auto)")),
                };
            }
            "--gpu" => {
                i += 1;
                if i >= args.len() {
                    return Err("missing argument for --gpu".into());
                }
                device = match args[i].as_str() {
                    "0" | "false" | "off" => DeviceMode::Cpu,
                    "1" | "true" | "on" => DeviceMode::Gpu,
                    other => return Err(format!("invalid --gpu '{other}' (expected 0|1)")),
                };
            }
            "--maxBPspan" => {
                i += 1;
                if i >= args.len() {
                    return Err("missing argument for --maxBPspan".into());
                }
                cfg.max_bp_span = args[i]
                    .parse::<i32>()
                    .map_err(|_| format!("invalid --maxBPspan '{}'", args[i]))?;
            }
            _ => {
                if let Some(v) = a.strip_prefix("--temp=") {
                    cfg.temp_c = v.parse::<f64>().map_err(|_| format!("invalid temperature '{v}'"))?;
                } else if let Some(v) = a.strip_prefix("-T") {
                    cfg.temp_c = v.parse::<f64>().map_err(|_| format!("invalid temperature '{v}'"))?;
                } else if let Some(v) = a.strip_prefix("--dangles=") {
                    let d = v.parse::<i32>().map_err(|_| format!("invalid dangles '{v}'"))?;
                    if d != 0 && d != 1 && d != 2 {
                        return Err(format!("unsupported dangles mode -d {d} (supported: 0, 1, 2)"));
                    }
                    cfg.dangles = d;
                } else if let Some(v) = a.strip_prefix("-d") {
                    let d = v.parse::<i32>().map_err(|_| format!("invalid dangles '{v}'"))?;
                    if d != 0 && d != 1 && d != 2 {
                        return Err(format!("unsupported dangles mode -d {d} (supported: 0, 1, 2)"));
                    }
                    cfg.dangles = d;
                } else if let Some(v) = a.strip_prefix("--jobs=").or_else(|| a.strip_prefix("--threads=")) {
                    let n = v.parse::<usize>().map_err(|_| format!("invalid jobs '{v}'"))?;
                    threads = if n == 0 { default_threads() } else { n };
                } else if let Some(v) = a.strip_prefix("-j") {
                    let n = v.parse::<usize>().map_err(|_| format!("invalid jobs '{v}'"))?;
                    threads = if n == 0 { default_threads() } else { n };
                } else if let Some(v) = a.strip_prefix("--infile=") {
                    infiles.push(PathBuf::from(v));
                } else if let Some(v) = a.strip_prefix("--outfile=") {
                    outfile = Some(PathBuf::from(v));
                } else if let Some(v) = a.strip_prefix("--partfunc=") {
                    let pv = v.parse::<i32>().map_err(|_| format!("invalid --partfunc '{v}'"))?;
                    cfg.partfunc = pv != 0;
                } else if let Some(v) = a.strip_prefix("-p") {
                    let pv = v.parse::<i32>().map_err(|_| format!("invalid -p '{v}'"))?;
                    cfg.partfunc = pv != 0;
                } else if let Some(v) = a.strip_prefix("--MEA=") {
                    cfg.mea = true;
                    cfg.partfunc = true;
                    cfg.mea_gamma = v.parse::<f64>().map_err(|_| format!("invalid --MEA gamma '{v}'"))?;
                } else if let Some(v) = a.strip_prefix("--device=") {
                    device = match v.to_ascii_lowercase().as_str() {
                        "cpu" => DeviceMode::Cpu,
                        "gpu" | "cuda" => DeviceMode::Gpu,
                        "auto" => DeviceMode::Auto,
                        other => return Err(format!("invalid --device '{other}'")),
                    };
                } else if let Some(v) = a.strip_prefix("--gpu=") {
                    device = match v {
                        "0" | "false" | "off" => DeviceMode::Cpu,
                        "1" | "true" | "on" => DeviceMode::Gpu,
                        other => return Err(format!("invalid --gpu '{other}'")),
                    };
                } else if let Some(v) = a.strip_prefix("--maxBPspan=") {
                    cfg.max_bp_span = v.parse::<i32>().map_err(|_| format!("invalid --maxBPspan '{v}'"))?;
                } else if a.starts_with('-') {
                    // Fail-closed on unsupported ViennaRNA flags (-C, --shape, -g, -P, etc.)
                    return Err(format!("unsupported option: {a}"));
                } else {
                    infiles.push(PathBuf::from(a));
                }
            }
        }
        i += 1;
    }

    // Read inputs
    let mut records = Vec::new();
    if infiles.is_empty() {
        let data = read_stdin_all().map_err(|e| format!("failed reading stdin: {e}"))?;
        records.extend(parse_fold_records(&data)?);
    } else {
        for p in &infiles {
            let data = read_file_maybe_gz(p)
                .map_err(|e| format!("failed reading '{}': {e}", p.display()))?;
            records.extend(parse_fold_records(&data)?);
        }
    }

    let mut norm_seqs = Vec::with_capacity(records.len());
    for rec in &records {
        let s = normalize_rna_seq(&rec.seq, cfg.no_conv);
        validate_seq_chars(&s)?;
        norm_seqs.push(s);
    }

    let params = EnergyParams::new(cfg.temp_c);
    let n_rec = norm_seqs.len();

    // Determine backend (STRICT: never touch CUDA/dlopen when DeviceMode::Cpu!)
    let cuda_backend = match device {
        DeviceMode::Cpu => None,
        DeviceMode::Gpu => {
            let b = get_cuda_backend().ok_or_else(|| {
                "GPU requested (--device gpu / --gpu 1) but CUDA backend could not be loaded or no GPU is visible".to_string()
            })?;
            if verbose {
                eprintln!(
                    "[viennarna-fast] GPU backend: {} (CUDA {}, {})",
                    b.device_name, b.cuda_version, b.lib_path
                );
            }
            Some(b)
        }
        DeviceMode::Auto => {
            let b = get_cuda_backend();
            if verbose {
                if let Some(cb) = b {
                    eprintln!("[viennarna-fast] auto selected GPU: {}", cb.device_name);
                } else {
                    eprintln!("[viennarna-fast] auto selected CPU (SIMD={})", backend_name());
                }
            }
            b
        }
    };

    // Execute MFE (and optional PF)
    let mut mfe_results: Vec<Option<FoldResult>> = vec![None; n_rec];
    let mut pf_results: Vec<Option<PfResult>> = vec![None; n_rec];

    let mut did_gpu_mfe = false;
    if let Some(cb) = cuda_backend {
        if let Some(gpu_mfe) = gpu_fold_mfe_batch(cb, &norm_seqs, &params, &cfg) {
            for (idx, r) in gpu_mfe.into_iter().enumerate() {
                mfe_results[idx] = Some(r);
            }
            did_gpu_mfe = true;
        }
    }

    if !did_gpu_mfe {
        // Pure CPU execution with LPT (longest-processing-time-first) dynamic scheduling and per-worker reusable workspace.
        if n_rec == 1 {
            let mut ws = MfeWorkspace::new();
            let r = fold_mfe_with_ws(&norm_seqs[0], &params, &cfg, threads, &mut ws);
            mfe_results[0] = Some(r);
        } else if threads <= 1 {
            let mut ws = MfeWorkspace::new();
            for idx in 0..n_rec {
                mfe_results[idx] = Some(fold_mfe_with_ws(&norm_seqs[idx], &params, &cfg, 1, &mut ws));
            }
        } else {
            let mut order: Vec<usize> = (0..n_rec).collect();
            order.sort_by(|&a, &b| norm_seqs[b].len().cmp(&norm_seqs[a].len()).then(a.cmp(&b)));
            let next_idx = AtomicUsize::new(0);
            let out_lock = Mutex::new(mfe_results);
            let n_workers = threads.min(n_rec);
            let intra = (threads / n_workers).max(1);
            std::thread::scope(|s| {
                for _ in 0..n_workers {
                    s.spawn(|| {
                        let mut ws = MfeWorkspace::new();
                        let mut local = Vec::new();
                        loop {
                            let k = next_idx.fetch_add(1, Ordering::Relaxed);
                            if k >= n_rec {
                                break;
                            }
                            let idx = order[k];
                            let r = fold_mfe_with_ws(&norm_seqs[idx], &params, &cfg, intra, &mut ws);
                            local.push((idx, r));
                        }
                        let mut guard = out_lock.lock().unwrap();
                        for (idx, r) in local {
                            guard[idx] = Some(r);
                        }
                    });
                }
            });
            mfe_results = out_lock.into_inner().unwrap();
        }
    }

    if cfg.partfunc {
        let mfe_e: Vec<i32> = mfe_results
            .iter()
            .map(|r| r.as_ref().unwrap().energy_dcal)
            .collect();
        let mut did_gpu_pf = false;
        if let Some(cb) = cuda_backend {
            if let Some(gpu_pf) = gpu_pf_batch(cb, &norm_seqs, &mfe_e, &params, &cfg) {
                for (idx, r) in gpu_pf.into_iter().enumerate() {
                    pf_results[idx] = Some(r);
                }
                did_gpu_pf = true;
            }
        }
        if !did_gpu_pf {
            if threads <= 1 || n_rec == 1 {
                let mut ws = PfWorkspace::new();
                for idx in 0..n_rec {
                    pf_results[idx] =
                        Some(compute_pf_with_ws(&norm_seqs[idx], mfe_e[idx], &params, &cfg, &mut ws));
                }
            } else {
                let mut order: Vec<usize> = (0..n_rec).collect();
                order.sort_by(|&a, &b| norm_seqs[b].len().cmp(&norm_seqs[a].len()).then(a.cmp(&b)));
                let next_idx = AtomicUsize::new(0);
                let out_lock = Mutex::new(pf_results);
                let n_workers = threads.min(n_rec);
                std::thread::scope(|s| {
                    for _ in 0..n_workers {
                        s.spawn(|| {
                            let mut ws = PfWorkspace::new();
                            let mut local = Vec::new();
                            loop {
                                let k = next_idx.fetch_add(1, Ordering::Relaxed);
                                if k >= n_rec {
                                    break;
                                }
                                let idx = order[k];
                                let r =
                                    compute_pf_with_ws(&norm_seqs[idx], mfe_e[idx], &params, &cfg, &mut ws);
                                local.push((idx, r));
                            }
                            let mut guard = out_lock.lock().unwrap();
                            for (idx, r) in local {
                                guard[idx] = Some(r);
                            }
                        });
                    }
                });
                pf_results = out_lock.into_inner().unwrap();
            }
        }
    }

    // Write output in exact ViennaRNA 2.5.1 format
    let mut writer: Box<dyn Write> = if let Some(ref p) = outfile {
        let f = File::create(p).map_err(|e| format!("failed creating '{}': {e}", p.display()))?;
        Box::new(BufWriter::new(f))
    } else {
        Box::new(BufWriter::new(io::stdout().lock()))
    };

    for idx in 0..n_rec {
        if let Some(ref h) = records[idx].header {
            writeln!(writer, "{h}").map_err(|e| e.to_string())?;
        }
        writeln!(writer, "{}", norm_seqs[idx]).map_err(|e| e.to_string())?;
        let mfe = mfe_results[idx].as_ref().unwrap();
        writeln!(
            writer,
            "{} ({})",
            mfe.structure,
            format_vienna_energy(mfe.energy_dcal)
        )
        .map_err(|e| e.to_string())?;

        if let Some(ref pf) = pf_results[idx] {
            writeln!(
                writer,
                "{} [{}]",
                pf.prob_summary,
                format_vienna_f64(pf.ensemble_kcal)
            )
            .map_err(|e| e.to_string())?;
            writeln!(
                writer,
                "{} {{{} d={:.2}}}",
                pf.centroid_struct,
                format_vienna_energy(pf.centroid_dcal),
                pf.centroid_dist
            )
            .map_err(|e| e.to_string())?;
            if let (Some(ref ms), Some(md), Some(score)) =
                (&pf.mea_struct, pf.mea_dcal, pf.mea_score)
            {
                writeln!(
                    writer,
                    "{} {{{} MEA={:.2}}}",
                    ms,
                    format_vienna_energy(md),
                    score
                )
                .map_err(|e| e.to_string())?;
            }
            writeln!(
                writer,
                " frequency of mfe structure in ensemble {}; ensemble diversity {:<6.2}",
                format_freq(pf.mfe_freq),
                pf.diversity
            )
            .map_err(|e| e.to_string())?;
        }
    }
    writer.flush().map_err(|e| e.to_string())?;
    Ok(())
}

fn run_eval(args: &[String]) -> Result<(), String> {
    let mut cfg = FoldConfig::default();
    let mut threads: usize = 1;
    let mut infiles: Vec<PathBuf> = Vec::new();
    let mut verbose = false;

    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "-h" | "--help" | "--detailed-help" | "--full-help" => {
                print_eval_help();
                return Ok(());
            }
            "-V" | "--version" => {
                println!("RNAeval 2.5.1 (viennarna-fast {VERSION_STR})");
                return Ok(());
            }
            "-v" | "--verbose" => verbose = true,
            "--noconv" => cfg.no_conv = true,
            "-4" | "--noTetra" => cfg.no_tetra = true,
            "-c" | "--circ" => cfg.circ = true,
            "-T" | "--temp" => {
                i += 1;
                if i >= args.len() {
                    return Err("missing argument for -T/--temp".into());
                }
                cfg.temp_c = args[i]
                    .parse::<f64>()
                    .map_err(|_| format!("invalid temperature '{}'", args[i]))?;
            }
            "-d" | "--dangles" => {
                i += 1;
                if i >= args.len() {
                    return Err("missing argument for -d/--dangles".into());
                }
                let d = args[i]
                    .parse::<i32>()
                    .map_err(|_| format!("invalid dangles '{}'", args[i]))?;
                if d != 0 && d != 1 && d != 2 {
                    return Err(format!("unsupported dangles mode -d {d} (supported: 0, 1, 2)"));
                }
                cfg.dangles = d;
            }
            "-j" | "--jobs" | "--threads" => {
                if i + 1 < args.len() && !args[i + 1].starts_with('-') {
                    if let Ok(n) = args[i + 1].parse::<usize>() {
                        threads = if n == 0 { default_threads() } else { n };
                        i += 1;
                    } else {
                        threads = default_threads();
                    }
                } else {
                    threads = default_threads();
                }
            }
            "-i" | "--infile" => {
                i += 1;
                if i >= args.len() {
                    return Err("missing argument for -i/--infile".into());
                }
                infiles.push(PathBuf::from(&args[i]));
            }
            "--device" | "--gpu" => {
                // Accept silently for CLI uniformity (RNAeval is O(L) pure CPU)
                i += 1;
                if i >= args.len() {
                    return Err(format!("missing argument for {a}"));
                }
            }
            _ => {
                if let Some(v) = a.strip_prefix("--temp=") {
                    cfg.temp_c = v.parse::<f64>().map_err(|_| format!("invalid temperature '{v}'"))?;
                } else if let Some(v) = a.strip_prefix("-T") {
                    cfg.temp_c = v.parse::<f64>().map_err(|_| format!("invalid temperature '{v}'"))?;
                } else if let Some(v) = a.strip_prefix("--dangles=") {
                    let d = v.parse::<i32>().map_err(|_| format!("invalid dangles '{v}'"))?;
                    if d != 0 && d != 1 && d != 2 {
                        return Err(format!("unsupported dangles mode -d {d}"));
                    }
                    cfg.dangles = d;
                } else if let Some(v) = a.strip_prefix("-d") {
                    let d = v.parse::<i32>().map_err(|_| format!("invalid dangles '{v}'"))?;
                    if d != 0 && d != 1 && d != 2 {
                        return Err(format!("unsupported dangles mode -d {d}"));
                    }
                    cfg.dangles = d;
                } else if let Some(v) = a.strip_prefix("--jobs=").or_else(|| a.strip_prefix("--threads=")) {
                    let n = v.parse::<usize>().map_err(|_| format!("invalid jobs '{v}'"))?;
                    threads = if n == 0 { default_threads() } else { n };
                } else if let Some(v) = a.strip_prefix("-j") {
                    let n = v.parse::<usize>().map_err(|_| format!("invalid jobs '{v}'"))?;
                    threads = if n == 0 { default_threads() } else { n };
                } else if let Some(v) = a.strip_prefix("--infile=") {
                    infiles.push(PathBuf::from(v));
                } else if a.starts_with('-') {
                    return Err(format!("unsupported option: {a}"));
                } else {
                    infiles.push(PathBuf::from(a));
                }
            }
        }
        i += 1;
    }

    let mut records = Vec::new();
    if infiles.is_empty() {
        let data = read_stdin_all().map_err(|e| format!("failed reading stdin: {e}"))?;
        records.extend(parse_eval_records(&data)?);
    } else {
        for p in &infiles {
            let data = read_file_maybe_gz(p)
                .map_err(|e| format!("failed reading '{}': {e}", p.display()))?;
            records.extend(parse_eval_records(&data)?);
        }
    }

    let params = EnergyParams::new(cfg.temp_c);
    let n_rec = records.len();
    let mut results: Vec<Result<(String, viennarna_fast::eval::EvalResult), String>> =
        Vec::with_capacity(n_rec);

    if threads <= 1 || n_rec < 64 {
        for rec in &records {
            let seq = normalize_rna_seq(&rec.seq, cfg.no_conv);
            validate_seq_chars(&seq)?;
            let r = eval_structure(&seq, &rec.structure, &params, &cfg, verbose)?;
            results.push(Ok((seq, r)));
        }
    } else {
        let next_idx = AtomicUsize::new(0);
        type EvalSlot = Option<Result<(String, viennarna_fast::eval::EvalResult), String>>;
        let slots: Mutex<Vec<EvalSlot>> =
            Mutex::new((0..n_rec).map(|_| None).collect());
        let nw = threads.min(n_rec);
        std::thread::scope(|s| {
            for _ in 0..nw {
                s.spawn(|| {
                    loop {
                        let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                        if idx >= n_rec {
                            break;
                        }
                        let rec = &records[idx];
                        let seq = normalize_rna_seq(&rec.seq, cfg.no_conv);
                        let res = validate_seq_chars(&seq).and_then(|_| {
                            eval_structure(&seq, &rec.structure, &params, &cfg, verbose)
                                .map(|r| (seq, r))
                        });
                        slots.lock().unwrap()[idx] = Some(res);
                    }
                });
            }
        });
        for item in slots.into_inner().unwrap() {
            results.push(item.unwrap());
        }
    }

    let mut out = BufWriter::new(io::stdout().lock());
    for (idx, res) in results.into_iter().enumerate() {
        let (seq, ev) = res?;
        if let Some(ref h) = records[idx].header {
            writeln!(out, "{h}").map_err(|e| e.to_string())?;
        }
        if verbose {
            for vl in &ev.verbose_lines {
                writeln!(out, "{vl}").map_err(|e| e.to_string())?;
            }
        }
        writeln!(out, "{seq}").map_err(|e| e.to_string())?;
        writeln!(
            out,
            "{} ({})",
            records[idx].structure,
            format_vienna_energy(ev.energy_dcal)
        )
        .map_err(|e| e.to_string())?;
    }
    out.flush().map_err(|e| e.to_string())?;
    Ok(())
}

fn main() {
    let raw_args: Vec<String> = env::args().collect();
    let prog = Path::new(raw_args.first().map(|s| s.as_str()).unwrap_or("viennarna-fast"))
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("viennarna-fast");

    let (mode, sub_args): (Mode, &[String]) = if prog.eq_ignore_ascii_case("RNAeval")
        || prog.eq_ignore_ascii_case("RNAeval-fast")
        || prog.eq_ignore_ascii_case("RNAeval_fast")
    {
        (Mode::Eval, &raw_args[1..])
    } else if prog.eq_ignore_ascii_case("RNAfold")
        || prog.eq_ignore_ascii_case("RNAfold-fast")
        || prog.eq_ignore_ascii_case("RNAfold_fast")
    {
        (Mode::Fold, &raw_args[1..])
    } else if let Some(first) = raw_args.get(1) {
        if first.eq_ignore_ascii_case("RNAeval") {
            (Mode::Eval, &raw_args[2..])
        } else if first.eq_ignore_ascii_case("RNAfold") {
            (Mode::Fold, &raw_args[2..])
        } else if first == "--version" || first == "-V" {
            println!("viennarna-fast {VERSION_STR} (ViennaRNA 2.5.1 drop-in; SIMD={})", backend_name());
            return;
        } else if first == "--help" || first == "-h" {
            println!(
                "viennarna-fast {VERSION_STR} (SIMD={})\n\
                 Usage:\n\
                 \x20 viennarna-fast RNAfold [OPTIONS]\n\
                 \x20 viennarna-fast RNAeval [OPTIONS]\n\
                 Or invoke via symlinked RNAfold / RNAeval wrappers.",
                backend_name()
            );
            return;
        } else {
            (Mode::Fold, &raw_args[1..])
        }
    } else {
        (Mode::Fold, &raw_args[1..])
    };

    let res = match mode {
        Mode::Fold => run_fold(sub_args),
        Mode::Eval => run_eval(sub_args),
    };
    if let Err(e) = res {
        eprintln!("ERROR: {e}");
        process::exit(1);
    }
}
