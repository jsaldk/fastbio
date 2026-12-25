//! Multi-call CLI dispatcher for `psipred-fast` (`psipred`, `psipass2`, `seq2mtx`, `chkparse`, `predict`).

use std::fs;
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};

use crate::chkparse::parse_checkpoint_file;
use crate::cuda::{DeviceMode, OwnedCudaSession};
use crate::mtx::{build_stage1_feat_slab, parse_mtx_file};
use crate::pipeline::{run_predict_pipeline, run_stage1_batch_cmd, PredictConfig};
use crate::seq2mtx::{format_mtx, read_multi_fasta, read_single_sequence, seq_to_mtx_profile};
use crate::simd::SimdMode;
use crate::stage1::{format_ss, run_stage1_cpu, run_stage1_gpu};
use crate::stage2::{
    format_horiz, parse_ss_files, run_stage2_batch_gpu, run_stage2_single_cpu, write_ss2_file,
};
use crate::weights::{load_stage1_ensemble, load_stage2_weights};

const VERSION: &str = env!("CARGO_PKG_VERSION");

fn default_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(16)
}

fn print_main_help() {
    println!(
        "psipred-fast {VERSION} - Native Rust + C11 SIMD + dual CUDA 13/12 PSIPRED v4.0\n\
         \n\
         USAGE:\n\
         \x20 psipred-fast <subcommand> [options] ...\n\
         \x20 (or invoke via symlink/wrapper named psipred, psipass2, seq2mtx, or chkparse)\n\
         \n\
         SUBCOMMANDS:\n\
         \x20 psipred   <mtx-file> <weight-file1> [weight-file2 ...]  Stage-1 ensemble predictor\n\
         \x20 psipass2  <weight-file> <niter> <dca> <dcb> <ss2-out> <ss-in1> [ss-in2 ...]\n\
         \x20 seq2mtx   <seq-file>                                    Single sequence to .mtx\n\
         \x20 chkparse  <chk-or-pssm-file>                            BLAST+ checkpoint/PSSM to .mtx\n\
         \x20 predict   --weights-dir <dir> -i <multi.fasta> -o <out> Native batch proteome pipeline\n\
         \n\
         COMMON ACCELERATION FLAGS:\n\
         \x20 --device cpu|gpu|auto      Execution device (default: cpu; 0 CUDA libs opened)\n\
         \x20 --gpu 0|1                  Shortcut for --device cpu (0) or --device gpu (1)\n\
         \x20 --simd auto|avx512|avx2|scalar  CPU SIMD backend (default: auto)\n\
         \x20 -t, --threads N            CPU worker threads (default: min(cores, 16))\n\
         \x20 --weights-cache <dir>      Optional binary cache dir for parsed weights\n\
         \x20 -h, --help                 Show help\n\
         \x20 -V, --version              Show version"
    );
}

#[derive(Clone)]
struct CommonOpts {
    device: DeviceMode,
    simd: SimdMode,
    threads: usize,
    weights_cache: Option<PathBuf>,
}

impl Default for CommonOpts {
    fn default() -> Self {
        Self {
            device: DeviceMode::Cpu,
            simd: SimdMode::Auto,
            threads: default_threads(),
            weights_cache: None,
        }
    }
}

fn try_parse_common_flag(
    args: &[String],
    idx: &mut usize,
    opts: &mut CommonOpts,
) -> Result<bool, String> {
    let a = args[*idx].as_str();
    match a {
        "--device" => {
            *idx += 1;
            let v = args
                .get(*idx)
                .ok_or_else(|| "Missing value for --device".to_string())?;
            opts.device = DeviceMode::parse(v)?;
            Ok(true)
        }
        "--gpu" => {
            *idx += 1;
            let v = args
                .get(*idx)
                .ok_or_else(|| "Missing value for --gpu".to_string())?;
            opts.device = match v.as_str() {
                "0" | "false" | "off" => DeviceMode::Cpu,
                "1" | "true" | "on" => DeviceMode::Gpu,
                _ => return Err(format!("Invalid --gpu value '{v}' (expected 0 or 1)")),
            };
            Ok(true)
        }
        "--simd" => {
            *idx += 1;
            let v = args
                .get(*idx)
                .ok_or_else(|| "Missing value for --simd".to_string())?;
            opts.simd = SimdMode::parse(v)?;
            Ok(true)
        }
        "-t" | "--threads" => {
            *idx += 1;
            let v = args
                .get(*idx)
                .ok_or_else(|| "Missing value for --threads".to_string())?;
            let n: usize = v
                .parse()
                .map_err(|_| format!("Invalid --threads value '{v}'"))?;
            if n == 0 {
                return Err("--threads must be >= 1".to_string());
            }
            opts.threads = n;
            Ok(true)
        }
        "--weights-cache" => {
            *idx += 1;
            let v = args
                .get(*idx)
                .ok_or_else(|| "Missing value for --weights-cache".to_string())?;
            opts.weights_cache = Some(PathBuf::from(v));
            Ok(true)
        }
        _ => {
            if let Some(v) = a.strip_prefix("--device=") {
                opts.device = DeviceMode::parse(v)?;
                return Ok(true);
            }
            if let Some(v) = a.strip_prefix("--gpu=") {
                opts.device = match v {
                    "0" | "false" | "off" => DeviceMode::Cpu,
                    "1" | "true" | "on" => DeviceMode::Gpu,
                    _ => return Err(format!("Invalid --gpu value '{v}' (expected 0 or 1)")),
                };
                return Ok(true);
            }
            if let Some(v) = a.strip_prefix("--simd=") {
                opts.simd = SimdMode::parse(v)?;
                return Ok(true);
            }
            if let Some(v) = a.strip_prefix("--threads=") {
                let n: usize = v
                    .parse()
                    .map_err(|_| format!("Invalid --threads value '{v}'"))?;
                if n == 0 {
                    return Err("--threads must be >= 1".to_string());
                }
                opts.threads = n;
                return Ok(true);
            }
            if let Some(v) = a.strip_prefix("--weights-cache=") {
                opts.weights_cache = Some(PathBuf::from(v));
                return Ok(true);
            }
            Ok(false)
        }
    }
}

pub fn dispatch(raw_args: Vec<String>) -> Result<(), String> {
    if raw_args.is_empty() {
        print_main_help();
        return Err("Missing program name".to_string());
    }

    let argv0 = Path::new(&raw_args[0])
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("psipred-fast");

    let (cmd, rest): (&str, &[String]) = match argv0 {
        "psipred" => ("psipred", &raw_args[1..]),
        "psipass2" => ("psipass2", &raw_args[1..]),
        "seq2mtx" => ("seq2mtx", &raw_args[1..]),
        "chkparse" => ("chkparse", &raw_args[1..]),
        _ => {
            if raw_args.len() < 2 {
                print_main_help();
                return Err("No subcommand specified".to_string());
            }
            match raw_args[1].as_str() {
                "-h" | "--help" => {
                    print_main_help();
                    return Ok(());
                }
                "-V" | "--version" => {
                    println!("psipred-fast {VERSION}");
                    return Ok(());
                }
                "--program" => {
                    let p = raw_args
                        .get(2)
                        .ok_or_else(|| "Missing value for --program".to_string())?;
                    (p.as_str(), &raw_args[3..])
                }
                sub => (sub, &raw_args[2..]),
            }
        }
    };

    match cmd {
        "psipred" => cmd_psipred(rest),
        "psipass2" => cmd_psipass2(rest),
        "seq2mtx" => cmd_seq2mtx(rest),
        "chkparse" => cmd_chkparse(rest),
        "predict" => cmd_predict(rest),
        other => Err(format!(
            "Unknown subcommand '{other}' (expected psipred|psipass2|seq2mtx|chkparse|predict)"
        )),
    }
}

fn cmd_seq2mtx(args: &[String]) -> Result<(), String> {
    let mut opts = CommonOpts::default();
    let mut pos = Vec::new();
    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "-h" || a == "--help" {
            println!("Usage: seq2mtx <seq-file>");
            return Ok(());
        }
        if a == "-V" || a == "--version" {
            println!("seq2mtx (psipred-fast {VERSION})");
            return Ok(());
        }
        if try_parse_common_flag(args, &mut i, &mut opts)? {
            i += 1;
            continue;
        }
        if a.starts_with('-') {
            return Err(format!("Unknown option '{a}' for seq2mtx"));
        }
        pos.push(args[i].clone());
        i += 1;
    }
    if pos.len() != 1 {
        return Err("Usage: seq2mtx <seq-file>".to_string());
    }
    let seq = read_single_sequence(Path::new(&pos[0]))?;
    let mtx = format_mtx(&seq);
    let stdout = io::stdout();
    let mut w = BufWriter::new(stdout.lock());
    w.write_all(mtx.as_bytes())
        .map_err(|e| format!("Failed writing stdout: {e}"))?;
    w.flush().map_err(|e| format!("Failed flushing stdout: {e}"))
}

fn cmd_chkparse(args: &[String]) -> Result<(), String> {
    let mut opts = CommonOpts::default();
    let mut pos = Vec::new();
    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "-h" || a == "--help" {
            println!("Usage: chkparse <chk-or-pssm-file>");
            return Ok(());
        }
        if a == "-V" || a == "--version" {
            println!("chkparse (psipred-fast {VERSION})");
            return Ok(());
        }
        if try_parse_common_flag(args, &mut i, &mut opts)? {
            i += 1;
            continue;
        }
        if a.starts_with('-') {
            return Err(format!("Unknown option '{a}' for chkparse"));
        }
        pos.push(args[i].clone());
        i += 1;
    }
    if pos.len() != 1 {
        return Err("Usage: chkparse <chk-file>".to_string());
    }
    let mtx = parse_checkpoint_file(Path::new(&pos[0]))?;
    let stdout = io::stdout();
    let mut w = BufWriter::new(stdout.lock());
    w.write_all(mtx.as_bytes())
        .map_err(|e| format!("Failed writing stdout: {e}"))?;
    w.flush().map_err(|e| format!("Failed flushing stdout: {e}"))
}

fn cmd_psipred(args: &[String]) -> Result<(), String> {
    let mut opts = CommonOpts::default();
    let mut batch_dir: Option<PathBuf> = None;
    let mut fasta_batch: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut pos = Vec::new();
    let mut i = 0usize;

    while i < args.len() {
        let a = args[i].as_str();
        if a == "-h" || a == "--help" {
            println!(
                "Usage: psipred [options] <mtx-file> <weight-file1> [weight-file2 ...]\n\
                 \x20      psipred [options] --batch-dir <dir> [-o <out>] <weight-file1> ...\n\
                 \x20      psipred [options] --fasta-batch <multi.fasta> [-o <out>] <weight-file1> ..."
            );
            return Ok(());
        }
        if a == "-V" || a == "--version" {
            println!("psipred (psipred-fast {VERSION})");
            return Ok(());
        }
        if try_parse_common_flag(args, &mut i, &mut opts)? {
            i += 1;
            continue;
        }
        match a {
            "--batch-dir" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "Missing value for --batch-dir".to_string())?;
                batch_dir = Some(PathBuf::from(v));
            }
            "--fasta-batch" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "Missing value for --fasta-batch".to_string())?;
                fasta_batch = Some(PathBuf::from(v));
            }
            "-o" | "--out" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "Missing value for --out".to_string())?;
                out_path = Some(PathBuf::from(v));
            }
            _ if a.starts_with('-') => {
                return Err(format!("Unknown option '{a}' for psipred"));
            }
            _ => pos.push(args[i].clone()),
        }
        i += 1;
    }

    let simd_level = opts.simd.resolve()?;

    if let Some(ref bdir) = batch_dir {
        if pos.is_empty() {
            return Err("psipred --batch-dir requires at least one weight file".to_string());
        }
        let mut entries: Vec<PathBuf> = fs::read_dir(bdir)
            .map_err(|e| format!("Cannot read --batch-dir '{}': {e}", bdir.display()))?
            .filter_map(|e| e.ok().map(|x| x.path()))
            .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("mtx"))
            .collect();
        entries.sort();
        if entries.is_empty() {
            return Err(format!("No .mtx files found in '{}'", bdir.display()));
        }
        let mut ids = Vec::with_capacity(entries.len());
        let mut profiles = Vec::with_capacity(entries.len());
        for p in entries {
            let stem = p
                .file_stem()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| "seq".to_string());
            profiles.push(parse_mtx_file(&p)?);
            ids.push(stem);
        }
        let wpaths: Vec<PathBuf> = pos.iter().map(PathBuf::from).collect();
        return run_stage1_batch_cmd(
            &ids,
            &profiles,
            &wpaths,
            out_path.as_deref(),
            opts.device,
            simd_level,
            opts.threads,
            opts.weights_cache.as_deref(),
        );
    }

    if let Some(ref fa) = fasta_batch {
        if pos.is_empty() {
            return Err("psipred --fasta-batch requires at least one weight file".to_string());
        }
        let recs = read_multi_fasta(fa)?;
        let ids: Vec<String> = recs.iter().map(|r| r.id.clone()).collect();
        let profiles: Vec<_> = recs.into_iter().map(|r| seq_to_mtx_profile(r.seq)).collect();
        let wpaths: Vec<PathBuf> = pos.iter().map(PathBuf::from).collect();
        return run_stage1_batch_cmd(
            &ids,
            &profiles,
            &wpaths,
            out_path.as_deref(),
            opts.device,
            simd_level,
            opts.threads,
            opts.weights_cache.as_deref(),
        );
    }

    // Standard single-file stock CLI: psipred <mtx-file> <weight1> [weight2 ...]
    if pos.len() < 2 {
        return Err("usage : psipred mtx-file weight-file1 ... weight-filen".to_string());
    }
    let profile = parse_mtx_file(Path::new(&pos[0]))?;
    let wpaths: Vec<PathBuf> = pos[1..].iter().map(PathBuf::from).collect();
    let models = load_stage1_ensemble(&wpaths, opts.threads, opts.weights_cache.as_deref())?;
    let slab = build_stage1_feat_slab(std::slice::from_ref(&profile));

    let probs = match opts.device {
        DeviceMode::Cpu => run_stage1_cpu(&slab, &models, simd_level, opts.threads),
        DeviceMode::Gpu => {
            let session = OwnedCudaSession::open(&models, None)?;
            run_stage1_gpu(&slab, &session)?
        }
        DeviceMode::Auto => {
            if let Ok(session) = OwnedCudaSession::open(&models, None) {
                run_stage1_gpu(&slab, &session)?
            } else {
                run_stage1_cpu(&slab, &models, simd_level, opts.threads)
            }
        }
    };

    let ss = format_ss(&profile.seq, &probs);
    if let Some(op) = out_path {
        fs::write(&op, ss).map_err(|e| format!("Cannot write '{}': {e}", op.display()))
    } else {
        let stdout = io::stdout();
        let mut w = BufWriter::new(stdout.lock());
        w.write_all(ss.as_bytes())
            .map_err(|e| format!("Failed writing stdout: {e}"))?;
        w.flush().map_err(|e| format!("Failed flushing stdout: {e}"))
    }
}

fn cmd_psipass2(args: &[String]) -> Result<(), String> {
    let mut opts = CommonOpts::default();
    let mut pos = Vec::new();
    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "-h" || a == "--help" {
            println!("usage : psipass2 weight-file itercount DCA DCB outputfile ss-infile ...");
            return Ok(());
        }
        if a == "-V" || a == "--version" {
            println!("psipass2 (psipred-fast {VERSION})");
            return Ok(());
        }
        if try_parse_common_flag(args, &mut i, &mut opts)? {
            i += 1;
            continue;
        }
        if a.starts_with('-') && a.parse::<f64>().is_err() {
            return Err(format!("Unknown option '{a}' for psipass2"));
        }
        pos.push(args[i].clone());
        i += 1;
    }

    if pos.len() < 6 {
        return Err(
            "usage : psipass2 weight-file itercount DCA DCB outputfile ss-infile ...".to_string(),
        );
    }
    let simd_level = opts.simd.resolve()?;
    let w = load_stage2_weights(Path::new(&pos[0]), opts.weights_cache.as_deref())?;
    let niters: i32 = pos[1]
        .parse()
        .map_err(|_| format!("Invalid itercount '{}'", pos[1]))?;
    let dca: f32 = pos[2]
        .parse()
        .map_err(|_| format!("Invalid DCA '{}'", pos[2]))?;
    let dcb: f32 = pos[3]
        .parse()
        .map_err(|_| format!("Invalid DCB '{}'", pos[3]))?;
    let ss2_out = Path::new(&pos[4]);
    let ss_ins: Vec<PathBuf> = pos[5..].iter().map(PathBuf::from).collect();

    let (seq, profile) = parse_ss_files(&ss_ins)?;

    let res = match opts.device {
        DeviceMode::Cpu => run_stage2_single_cpu(&profile, &w, niters, dca, dcb, simd_level),
        DeviceMode::Gpu => {
            let session = OwnedCudaSession::open(&[], Some(&w))?;
            let offsets = [0usize, seq.len()];
            let mut v = run_stage2_batch_gpu(&profile, &offsets, niters, dca, dcb, &session)?;
            v.pop().unwrap()
        }
        DeviceMode::Auto => {
            if let Ok(session) = OwnedCudaSession::open(&[], Some(&w)) {
                let offsets = [0usize, seq.len()];
                run_stage2_batch_gpu(&profile, &offsets, niters, dca, dcb, &session)?
                    .pop()
                    .unwrap()
            } else {
                run_stage2_single_cpu(&profile, &w, niters, dca, dcb, simd_level)
            }
        }
    };

    write_ss2_file(ss2_out, &seq, &res)?;
    let horiz = format_horiz(&seq, &res);
    let stdout = io::stdout();
    let mut outw = BufWriter::new(stdout.lock());
    outw.write_all(horiz.as_bytes())
        .map_err(|e| format!("Failed writing stdout: {e}"))?;
    outw.flush()
        .map_err(|e| format!("Failed flushing stdout: {e}"))
}

fn cmd_predict(args: &[String]) -> Result<(), String> {
    let mut opts = CommonOpts::default();
    let mut weights_dir: Option<PathBuf> = None;
    let mut single = false;
    let mut stage1_weights: Vec<PathBuf> = Vec::new();
    let mut stage2_weight: Option<PathBuf> = None;
    let mut iters: i32 = 1;
    let mut dca: f32 = 1.0;
    let mut dcb: f32 = 1.0;
    let mut fasta_input: Option<PathBuf> = None;
    let mut mtx_list: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut format: Option<String> = None;

    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "-h" || a == "--help" {
            println!(
                "Usage: psipred-fast predict --weights-dir <dir> [--single] [--iters 1] [--dca 1.0] [--dcb 1.0]\n\
                 \x20                           (-i <multi.fasta> | --mtx-list <file>) -o <out_dir_or_file>\n\
                 \x20                           [--format dir|ss2|horiz|tsv] [--device cpu|gpu|auto]\n\
                 \x20                           [--gpu 0|1] [--simd auto|avx512|avx2|scalar] [-t N]"
            );
            return Ok(());
        }
        if try_parse_common_flag(args, &mut i, &mut opts)? {
            i += 1;
            continue;
        }
        match a {
            "--weights-dir" => {
                i += 1;
                weights_dir = Some(PathBuf::from(
                    args.get(i)
                        .ok_or_else(|| "Missing value for --weights-dir".to_string())?,
                ));
            }
            "--single" => single = true,
            "--weights" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "Missing value for --weights".to_string())?;
                for p in v.split(',') {
                    if !p.is_empty() {
                        stage1_weights.push(PathBuf::from(p));
                    }
                }
            }
            "--p2-weights" => {
                i += 1;
                stage2_weight = Some(PathBuf::from(
                    args.get(i)
                        .ok_or_else(|| "Missing value for --p2-weights".to_string())?,
                ));
            }
            "--iters" | "--niter" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "Missing value for --iters".to_string())?;
                iters = v
                    .parse()
                    .map_err(|_| format!("Invalid --iters value '{v}'"))?;
            }
            "--dca" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "Missing value for --dca".to_string())?;
                dca = v
                    .parse()
                    .map_err(|_| format!("Invalid --dca value '{v}'"))?;
            }
            "--dcb" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "Missing value for --dcb".to_string())?;
                dcb = v
                    .parse()
                    .map_err(|_| format!("Invalid --dcb value '{v}'"))?;
            }
            "-i" | "--input" => {
                i += 1;
                fasta_input = Some(PathBuf::from(
                    args.get(i)
                        .ok_or_else(|| "Missing value for -i/--input".to_string())?,
                ));
            }
            "--mtx-list" => {
                i += 1;
                mtx_list = Some(PathBuf::from(
                    args.get(i)
                        .ok_or_else(|| "Missing value for --mtx-list".to_string())?,
                ));
            }
            "-o" | "--out" | "--output" => {
                i += 1;
                output = Some(PathBuf::from(
                    args.get(i)
                        .ok_or_else(|| "Missing value for -o/--output".to_string())?,
                ));
            }
            "--format" => {
                i += 1;
                format = Some(
                    args.get(i)
                        .ok_or_else(|| "Missing value for --format".to_string())?
                        .clone(),
                );
            }
            other => {
                return Err(format!("Unknown argument '{other}' for predict"));
            }
        }
        i += 1;
    }

    let weights_dir = match weights_dir {
        Some(d) => d,
        None if !stage1_weights.is_empty() && stage2_weight.is_some() => PathBuf::new(),
        None => return Err("predict requires --weights-dir <dir>".to_string()),
    };
    let output = output.ok_or_else(|| "predict requires -o <out_dir_or_file>".to_string())?;
    let simd_level = opts.simd.resolve()?;

    let cfg = PredictConfig {
        weights_dir,
        single,
        stage1_weights,
        stage2_weight,
        iters,
        dca,
        dcb,
        fasta_input,
        mtx_list,
        output,
        format,
        device: opts.device,
        simd_level,
        threads: opts.threads,
        weights_cache: opts.weights_cache,
    };
    run_predict_pipeline(&cfg)
}
