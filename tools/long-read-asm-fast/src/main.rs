use std::env;
use std::fs::{self, File};
use std::io::BufWriter;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use long_read_asm_fast::adapters::flye::FlyeConfig;
use long_read_asm_fast::adapters::hifiasm::HifiasmConfig;
use long_read_asm_fast::checkpoint::{
    build_params_key, compute_input_fingerprint, read_checkpoint, verify_checkpoint,
    write_checkpoint_atomic, CheckpointRecord, CHECKPOINT_SCHEMA,
};
use long_read_asm_fast::device::DeviceChoice;
use long_read_asm_fast::fastq::{read_all_records, write_fastq_record, SeqFormat};
use long_read_asm_fast::profiler::{profile_reads, ProfileConfig, TriageStatus};

const VERSION: &str = env!("CARGO_PKG_VERSION");

fn print_help() {
    println!(
        "\
long-read-asm-fast {VERSION}
Clean-room MIT zero-dep Rust long-read overlap pre-profiler, read-stats/filter/unitig-graph QC utility,
and separate Flye (BSD-3-Clause) / hifiasm (MIT) pipeline manifest adapters.

USAGE:
  long-read-asm-fast profile [OPTIONS] <reads.fastq|reads.fasta>
  long-read-asm-fast filter  [OPTIONS] <reads.fastq|reads.fasta> --out-fastq <out.fastq>
  long-read-asm-fast flye-plan <flye-args...>
  long-read-asm-fast hifiasm-plan <hifiasm-args...>

PROFILE / FILTER OPTIONS:
  -k <int>                HPC minimizer k-mer length, 1..=31 (default: 15)
  -w <int>                HPC minimizer window size (default: 10)
  -t, --threads <int>     Worker thread count (default: 1)
  --min-len <int>         Minimum read length to keep (default: 0)
  --min-q <float>         Minimum per-read mean Phred Q to keep (default: 0.0)
  --min-shared <int>      Minimum shared HPC minimizers for overlap edge (default: 3)
  --max-bucket <int>      Repeat-hub bucket cap for overlap graph QC (default: 64)
  --device <cpu|gpu|auto> Compute device request; CPU fallback honestly reported (default: cpu)
  --json                  Emit machine-readable JSON report
  --out-tsv <path>        Write per-read triage & sketch metrics TSV
  --out-fastq <path>      Write kept reads in FASTQ format
  --checkpoint <path>     Write atomic checkpoint keyed by input SHA-256 + params
  --resume                Reuse matching checkpoint (fail closed on mismatch)
  --verify-checkpoint     Verify existing checkpoint without running profile
  -V, --version           Print version and exit
  -h, --help              Print help and exit"
    );
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        print_help();
        return ExitCode::from(2);
    }

    let result = match args[0].as_str() {
        "-h" | "--help" => {
            print_help();
            Ok(())
        }
        "-V" | "--version" => {
            println!("long-read-asm-fast {VERSION}");
            Ok(())
        }
        "profile" => run_profile_cmd(&args[1..], false),
        "filter" => run_profile_cmd(&args[1..], true),
        "flye-plan" => run_flye_plan(&args[1..]),
        "hifiasm-plan" => run_hifiasm_plan(&args[1..]),
        other => Err(format!(
            "unknown subcommand '{other}'. Use --help for usage."
        )),
    };

    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::from(2)
        }
    }
}

fn run_flye_plan(args: &[String]) -> Result<(), String> {
    let cfg = FlyeConfig::parse_args(args)?;
    print!("{}", cfg.render_manifest_json());
    Ok(())
}

fn run_hifiasm_plan(args: &[String]) -> Result<(), String> {
    let cfg = HifiasmConfig::parse_args(args)?;
    print!("{}", cfg.render_manifest_json());
    Ok(())
}

fn run_profile_cmd(args: &[String], require_out_fastq: bool) -> Result<(), String> {
    let mut cfg = ProfileConfig::default();
    let mut input: Option<PathBuf> = None;
    let mut emit_json = false;
    let mut out_tsv: Option<PathBuf> = None;
    let mut out_fastq: Option<PathBuf> = None;
    let mut checkpoint_path: Option<PathBuf> = None;
    let mut resume = false;
    let mut verify_only = false;

    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "-h" | "--help" => {
                print_help();
                return Ok(());
            }
            "-k" => {
                i += 1;
                let v = args.get(i).ok_or_else(|| "missing value for -k".to_string())?;
                cfg.k = v
                    .parse::<usize>()
                    .ok()
                    .filter(|&n| (1..=31).contains(&n))
                    .ok_or_else(|| format!("invalid -k '{v}': expected 1..=31"))?;
            }
            "-w" => {
                i += 1;
                let v = args.get(i).ok_or_else(|| "missing value for -w".to_string())?;
                cfg.w = v
                    .parse::<usize>()
                    .ok()
                    .filter(|&n| n >= 1)
                    .ok_or_else(|| format!("invalid -w '{v}': expected >= 1"))?;
            }
            "-t" | "--threads" => {
                i += 1;
                let v = args.get(i).ok_or_else(|| format!("missing value for {a}"))?;
                cfg.threads = v
                    .parse::<usize>()
                    .ok()
                    .filter(|&n| n >= 1)
                    .ok_or_else(|| format!("invalid thread count '{v}': expected >= 1"))?;
            }
            "--min-len" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "missing value for --min-len".to_string())?;
                cfg.min_len = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --min-len '{v}'"))?;
            }
            "--min-q" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "missing value for --min-q".to_string())?;
                cfg.min_q = v
                    .parse::<f64>()
                    .ok()
                    .filter(|x| x.is_finite() && *x >= 0.0)
                    .ok_or_else(|| format!("invalid --min-q '{v}'"))?;
            }
            "--min-shared" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "missing value for --min-shared".to_string())?;
                cfg.min_shared = v
                    .parse::<usize>()
                    .ok()
                    .filter(|&n| n >= 1)
                    .ok_or_else(|| format!("invalid --min-shared '{v}': expected >= 1"))?;
            }
            "--max-bucket" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "missing value for --max-bucket".to_string())?;
                cfg.max_bucket = v
                    .parse::<usize>()
                    .ok()
                    .filter(|&n| n >= 1)
                    .ok_or_else(|| format!("invalid --max-bucket '{v}': expected >= 1"))?;
            }
            "--device" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "missing value for --device".to_string())?;
                cfg.device = DeviceChoice::parse(v)?;
            }
            "--json" => {
                emit_json = true;
            }
            "--out-tsv" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "missing value for --out-tsv".to_string())?;
                out_tsv = Some(PathBuf::from(v));
            }
            "--out-fastq" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "missing value for --out-fastq".to_string())?;
                out_fastq = Some(PathBuf::from(v));
            }
            "--checkpoint" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "missing value for --checkpoint".to_string())?;
                checkpoint_path = Some(PathBuf::from(v));
            }
            "--resume" => {
                resume = true;
            }
            "--verify-checkpoint" => {
                verify_only = true;
            }
            other if other.starts_with('-') => {
                return Err(format!("unknown option '{other}'"));
            }
            positional => {
                if input.is_some() {
                    return Err(format!("unexpected extra positional argument '{positional}'"));
                }
                input = Some(PathBuf::from(positional));
            }
        }
        i += 1;
    }

    let input_path = input.ok_or_else(|| "missing input FASTQ/FASTA path".to_string())?;
    if require_out_fastq && out_fastq.is_none() {
        return Err("filter subcommand requires --out-fastq <path>".to_string());
    }
    if (resume || verify_only) && checkpoint_path.is_none() {
        return Err("--resume/--verify-checkpoint requires --checkpoint <path>".to_string());
    }

    let params_key = build_params_key(
        cfg.k,
        cfg.w,
        cfg.min_len,
        cfg.min_q,
        cfg.min_shared,
        cfg.max_bucket,
    );

    if let Some(cp_path) = &checkpoint_path {
        if verify_only || (resume && cp_path.exists()) {
            let input_sha = compute_input_fingerprint(&input_path)?;
            let rec = read_checkpoint(cp_path)?;
            verify_checkpoint(&rec, &input_sha, &params_key)?;
            if verify_only {
                println!("checkpoint ok: {} (sha256={})", cp_path.display(), input_sha);
                return Ok(());
            }
            if out_fastq.is_none() && out_tsv.is_none() {
                print!("{}", rec.report_json);
                return Ok(());
            }
        }
    }

    let (fmt, records) = read_all_records(&input_path)?;
    let fmt_str = match fmt {
        SeqFormat::Fastq => "fastq",
        SeqFormat::Fasta => "fasta",
    };
    let report = profile_reads(&input_path.to_string_lossy(), fmt_str, &records, &cfg);
    let report_json = report.to_json();

    if let Some(tsv_path) = &out_tsv {
        ensure_parent_dir(tsv_path)?;
        fs::write(tsv_path, report.to_read_tsv())
            .map_err(|e| format!("failed to write '{}': {e}", tsv_path.display()))?;
    }

    if let Some(fq_path) = &out_fastq {
        ensure_parent_dir(fq_path)?;
        let file = File::create(fq_path)
            .map_err(|e| format!("failed to create '{}': {e}", fq_path.display()))?;
        let mut writer = BufWriter::with_capacity(256 * 1024, file);
        for (rec, res) in records.iter().zip(report.per_read.iter()) {
            if res.status == TriageStatus::Keep {
                write_fastq_record(&mut writer, rec)
                    .map_err(|e| format!("failed to write '{}': {e}", fq_path.display()))?;
            }
        }
    }

    if let Some(cp_path) = &checkpoint_path {
        let input_sha = compute_input_fingerprint(&input_path)?;
        let cp = CheckpointRecord {
            schema: CHECKPOINT_SCHEMA.to_string(),
            input_sha256: input_sha,
            params_key,
            report_json: report_json.clone(),
        };
        write_checkpoint_atomic(cp_path, &cp)?;
    }

    if emit_json {
        print!("{report_json}");
    } else {
        print!("{}", report.to_text());
    }

    Ok(())
}

fn ensure_parent_dir(path: &Path) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create dir '{}': {e}", parent.display()))?;
        }
    }
    Ok(())
}
