mod checkpoint;
mod components;
mod manifest;
mod pipeline;
mod sha256;
mod smoke;

use std::env;
use std::path::PathBuf;
use std::process::ExitCode;

use components::{
    parse_qualified_set, plan_thread_budget, qualification_signature, resolve_components,
    DeviceRequest,
};
use manifest::{json_escape, validate_manifest_file, PipelineKind};
use smoke::run_smoke;

const VERSION: &str = env!("CARGO_PKG_VERSION");

fn print_help() {
    println!(
        "\
gtdbtk-checkm2-fast {VERSION}
Pinned GTDB-Tk and CheckM2 pipeline adapter, manifest validator, and smoke harness.

USAGE:
  gtdbtk-checkm2-fast validate-manifest --pipeline <gtdbtk|checkm2> --manifest <FILE> [OPTIONS]
  gtdbtk-checkm2-fast inspect-components [OPTIONS]
  gtdbtk-checkm2-fast smoke [--checkpoint-dir <DIR>] [--json]

OPTIONS:
  --pipeline <NAME>       gtdbtk or checkm2 (strictly separate manifest schemas)
  --manifest <FILE>       Path to KEY=VALUE release/data manifest
  --pin-data-version <V>  Require exact DATA_RELEASE (gtdbtk) or MODEL_VERSION (checkm2)
  --schema-only           Validate schema and keys without checking DATA_ROOT on disk
  --allow-fastbio <LIST>  Comma-separated qualified components (prodigal,hmmer,diamond,fastani,mash|all|none)
  --bin-dir <DIR>         Directory containing FastBio binaries to inspect
  --device <cpu|gpu|auto> Compute device request (default: cpu; pure-CPU build falls back safely)
  --threads <N>           Total CPU thread budget cap (default: min(24, host, SLURM, cgroup))
  --jobs <N>              Concurrent job slots sharing the thread budget (default: 1)
  --checkpoint-dir <DIR>  Optional directory to test atomic checkpoint/resume persistence in smoke
  --json                  Emit machine-readable JSON output
  -V, --version           Print version and exit
  -h, --help              Print help and exit"
    );
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help") {
        print_help();
        return ExitCode::SUCCESS;
    }
    if matches!(args[0].as_str(), "-V" | "--version") {
        println!("gtdbtk-checkm2-fast {VERSION}");
        return ExitCode::SUCCESS;
    }

    match args[0].as_str() {
        "validate-manifest" => cmd_validate_manifest(&args[1..]),
        "inspect-components" => cmd_inspect_components(&args[1..]),
        "smoke" => cmd_smoke(&args[1..]),
        other => {
            eprintln!("error: unknown subcommand '{other}' (try --help)");
            ExitCode::from(2)
        }
    }
}

fn cmd_validate_manifest(args: &[String]) -> ExitCode {
    let mut pipeline: Option<PipelineKind> = None;
    let mut manifest_path: Option<PathBuf> = None;
    let mut pin_version: Option<String> = None;
    let mut schema_only = false;
    let mut json = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--pipeline" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("error: --pipeline requires a value");
                    return ExitCode::from(2);
                };
                match PipelineKind::parse(val) {
                    Ok(k) => pipeline = Some(k),
                    Err(e) => {
                        eprintln!("error: {e}");
                        return ExitCode::from(2);
                    }
                }
            }
            "--manifest" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("error: --manifest requires a path");
                    return ExitCode::from(2);
                };
                manifest_path = Some(PathBuf::from(val));
            }
            "--pin-data-version" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("error: --pin-data-version requires a value");
                    return ExitCode::from(2);
                };
                pin_version = Some(val.clone());
            }
            "--schema-only" => schema_only = true,
            "--json" => json = true,
            other => {
                eprintln!("error: unknown option '{other}'");
                return ExitCode::from(2);
            }
        }
        i += 1;
    }

    let (Some(kind), Some(path)) = (pipeline, manifest_path) else {
        eprintln!("error: validate-manifest requires --pipeline and --manifest");
        return ExitCode::from(2);
    };

    match validate_manifest_file(kind, &path, !schema_only, pin_version.as_deref()) {
        Ok(m) => {
            if json {
                println!("{}", m.to_json());
            } else {
                println!(
                    "OK pipeline={} release={} data={} sha256={} fs_checked={}",
                    m.kind.as_str(),
                    m.release_version,
                    m.data_version,
                    m.manifest_sha256,
                    m.fs_checked
                );
            }
            ExitCode::SUCCESS
        }
        Err(e) => {
            if json {
                println!("{{\"ok\":false,\"error\":\"{}\"}}", json_escape(&e));
            } else {
                eprintln!("FAIL {e}");
            }
            ExitCode::from(1)
        }
    }
}

fn cmd_inspect_components(args: &[String]) -> ExitCode {
    let mut allow_spec = "none".to_string();
    let mut bin_dir: Option<PathBuf> = None;
    let mut device = DeviceRequest::Cpu;
    let mut requested_threads: Option<usize> = None;
    let mut requested_jobs: Option<usize> = None;
    let mut json = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--allow-fastbio" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("error: --allow-fastbio requires a value");
                    return ExitCode::from(2);
                };
                allow_spec = val.clone();
            }
            "--bin-dir" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("error: --bin-dir requires a path");
                    return ExitCode::from(2);
                };
                bin_dir = Some(PathBuf::from(val));
            }
            "--device" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("error: --device requires cpu|gpu|auto");
                    return ExitCode::from(2);
                };
                match DeviceRequest::parse(val) {
                    Ok(d) => device = d,
                    Err(e) => {
                        eprintln!("error: {e}");
                        return ExitCode::from(2);
                    }
                }
            }
            "--threads" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("error: --threads requires a positive integer");
                    return ExitCode::from(2);
                };
                match val.parse::<usize>() {
                    Ok(n) if n > 0 => requested_threads = Some(n),
                    _ => {
                        eprintln!("error: invalid --threads '{val}' (expected positive integer)");
                        return ExitCode::from(2);
                    }
                }
            }
            "--jobs" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("error: --jobs requires a positive integer");
                    return ExitCode::from(2);
                };
                match val.parse::<usize>() {
                    Ok(n) if n > 0 => requested_jobs = Some(n),
                    _ => {
                        eprintln!("error: invalid --jobs '{val}' (expected positive integer)");
                        return ExitCode::from(2);
                    }
                }
            }
            "--json" => json = true,
            other => {
                eprintln!("error: unknown option '{other}'");
                return ExitCode::from(2);
            }
        }
        i += 1;
    }

    let qualified = match parse_qualified_set(&allow_spec) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(2);
        }
    };
    let (active_device, dev_note) = device.resolve_cpu_only();
    let budget = plan_thread_budget(requested_threads, requested_jobs);
    let rows = resolve_components(&qualified, bin_dir.as_deref());
    let sig = qualification_signature(&qualified);

    if json {
        let items: Vec<String> = rows
            .iter()
            .map(|r| {
                format!(
                    "{{\"component\":\"{}\",\"binary\":\"{}\",\"qualified\":{},\"mode\":\"{}\",\"found\":{},\"note\":\"{}\"}}",
                    r.id.key(),
                    r.id.fastbio_binary(),
                    r.qualified,
                    r.mode,
                    r.resolved_path.is_some(),
                    json_escape(&r.note)
                )
            })
            .collect();
        let note_json = dev_note
            .map(|n| format!("\"{}\"", json_escape(n)))
            .unwrap_or_else(|| "null".to_string());
        println!(
            "{{\"device\":\"{}\",\"device_note\":{},\"qualification_sig\":\"{}\",\"threads_budget\":{},\"jobs\":{},\"threads_per_job\":{},\"components\":[{}]}}",
            active_device,
            note_json,
            json_escape(&sig),
            budget.total_threads,
            budget.jobs,
            budget.threads_per_job,
            items.join(",")
        );
    } else {
        println!(
            "device={active_device} qualification_sig={sig} threads_budget={} jobs={} threads_per_job={}",
            budget.total_threads, budget.jobs, budget.threads_per_job
        );
        if let Some(n) = dev_note {
            println!("device_note={n}");
        }
        for r in &rows {
            println!(
                "{:<10} mode={:<14} qualified={:<5} found={:<5} {}",
                r.id.key(),
                r.mode,
                r.qualified,
                r.resolved_path.is_some(),
                r.note
            );
        }
    }
    ExitCode::SUCCESS
}

fn cmd_smoke(args: &[String]) -> ExitCode {
    let mut ckpt_dir: Option<PathBuf> = None;
    let mut json = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--checkpoint-dir" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("error: --checkpoint-dir requires a path");
                    return ExitCode::from(2);
                };
                ckpt_dir = Some(PathBuf::from(val));
            }
            "--json" => json = true,
            other => {
                eprintln!("error: unknown option '{other}'");
                return ExitCode::from(2);
            }
        }
        i += 1;
    }

    let report = run_smoke(ckpt_dir.as_deref());
    if json {
        let items: Vec<String> = report
            .details
            .iter()
            .map(|d| format!("\"{}\"", json_escape(d)))
            .collect();
        println!(
            "{{\"passed\":{},\"checks_passed\":{},\"checks_total\":{},\"details\":[{}]}}",
            report.passed,
            report.checks_passed,
            report.checks_total,
            items.join(",")
        );
    } else {
        for line in &report.details {
            println!("{line}");
        }
        println!(
            "SMOKE {} ({}/{})",
            if report.passed { "PASS" } else { "FAIL" },
            report.checks_passed,
            report.checks_total
        );
    }
    if report.passed {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}
