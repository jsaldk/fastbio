mod config;
mod contaminant;
mod math;
mod reader;
mod report;
mod simd;
mod stats;

use std::env;
use std::path::Path;
use std::process;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use config::{output_paths, parse_args, print_help};
use reader::analyze_file;
use report::write_reports;

fn main() {
    let cfg = match parse_args(env::args()) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("{}", e);
            process::exit(1);
        }
    };

    if cfg.show_help {
        print_help();
        return;
    }

    if cfg.show_version {
        println!("FastQC v0.11.2");
        return;
    }

    // Initialize SIMD dispatch once upfront
    let _ = simd::isa_name();

    if cfg.inputs.is_empty() {
        eprintln!("No input files specified. Run with --help for usage.");
        process::exit(1);
    }

    // Validate input files (skip nonexistent with message, matching OfflineRunner)
    let mut valid_inputs: Vec<String> = Vec::new();
    for inp in &cfg.inputs {
        if inp == "stdin" || inp == "-" {
            valid_inputs.push(inp.clone());
        } else if Path::new(inp).exists() {
            valid_inputs.push(inp.clone());
        } else {
            eprintln!("Skipping '{}' which didn't exist, or couldn't be read", inp);
        }
    }

    if valid_inputs.is_empty() {
        return;
    }

    let n_files = valid_inputs.len();
    let total_threads = cfg.threads.max(1);
    let file_concurrency = total_threads.min(n_files);
    // Split remaining threads cleanly across concurrent files for within-file parallelism!
    let threads_per_file = (total_threads / file_concurrency).max(1);

    let errors: Mutex<Vec<String>> = Mutex::new(Vec::new());

    if file_concurrency <= 1 {
        for inp in &valid_inputs {
            if let Err(e) = run_one(inp, &cfg, threads_per_file) {
                errors.lock().unwrap().push(e);
            }
        }
    } else {
        let next_file = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..file_concurrency {
                let next_ref = &next_file;
                let inputs_ref = &valid_inputs;
                let cfg_ref = &cfg;
                let errs_ref = &errors;
                scope.spawn(move || loop {
                    let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                    if idx >= inputs_ref.len() {
                        break;
                    }
                    if let Err(e) = run_one(&inputs_ref[idx], cfg_ref, threads_per_file) {
                        errs_ref.lock().unwrap().push(e);
                    }
                });
            }
        });
    }

    let errs = errors.into_inner().unwrap();
    if !errs.is_empty() {
        for e in errs {
            eprintln!("{}", e);
        }
        process::exit(1);
    }
}

fn run_one(input: &str, cfg: &config::Config, worker_threads: usize) -> Result<(), String> {
    let (display_name, base_path, folder_name) = output_paths(input, cfg.outdir.as_deref());
    if !cfg.quiet {
        eprintln!("Started analysis of {}", display_name);
    }
    let rep = analyze_file(input, display_name.clone(), cfg, worker_threads)?;
    write_reports(&rep, &base_path, &folder_name, cfg.extract)
        .map_err(|e| format!("Failed writing report for '{}': {}", display_name, e))?;
    if !cfg.quiet {
        println!("Analysis complete for {}", display_name);
    }
    Ok(())
}
