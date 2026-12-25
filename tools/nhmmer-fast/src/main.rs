//! Multi-call entry point for `nhmmer-fast` v0.2.0:
//! Dispatches by `argv[0]` basename (`nhmmer`, `nhmmer-fast`, `hmmbuild`, `hmmbuild-fast`,
//! `hmmalign`, `hmmalign-fast`) or explicit subcommand (`nhmmer-fast nhmmer|hmmbuild|hmmalign ...`).

use nhmmer_fast::{hmmalign, hmmbuild, nhmmer, simd};
use std::path::Path;
use std::process::ExitCode;

fn print_root_help() {
    println!(
"nhmmer-fast v0.2.0 — Clean-room pure-Rust AVX-512/AVX2 SIMD + optional dual CUDA 13/12
drop-in acceleration of HMMER 3.4 nhmmer, hmmbuild, and hmmalign (BSD-3-Clause).

Usage:
  nhmmer-fast nhmmer   [options] <query hmm|msa|seq> <target seqdb>
  nhmmer-fast hmmbuild [options] <hmmfile_out> <msafile>
  nhmmer-fast hmmalign [options] <hmmfile> <seqfile>

Or invoke directly via symlink/wrapper: nhmmer, hmmbuild, hmmalign.
Pure CPU is used by default (--device cpu, 0 MiB VRAM). Pass --device gpu or --gpu 1 for CUDA."
    );
}

fn main() -> ExitCode {
    simd::malloc_tune();
    simd::hmmer_fp_init();

    let raw: Vec<String> = std::env::args().collect();
    let argv0 = raw.first().map(|s| s.as_str()).unwrap_or("nhmmer-fast");
    let base = Path::new(argv0)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("nhmmer-fast")
        .to_ascii_lowercase();

    let (tool, rest): (&str, &[String]) = if base.starts_with("hmmbuild") {
        ("hmmbuild", &raw[1..])
    } else if base.starts_with("hmmalign") {
        ("hmmalign", &raw[1..])
    } else if raw.len() >= 2 {
        match raw[1].as_str() {
            "nhmmer" => ("nhmmer", &raw[2..]),
            "hmmbuild" => ("hmmbuild", &raw[2..]),
            "hmmalign" => ("hmmalign", &raw[2..]),
            "--version" | "-V" => {
                println!("nhmmer-fast 0.2.0 (HMMER 3.4 clean-room drop-in; ISA={})", simd::detect().name());
                return ExitCode::SUCCESS;
            }
            _ => ("nhmmer", &raw[1..]),
        }
    } else {
        if base.starts_with("nhmmer") && !base.contains("fast") {
            ("nhmmer", &raw[1..])
        } else {
            print_root_help();
            return ExitCode::SUCCESS;
        }
    };

    let res = match tool {
        "nhmmer" => nhmmer::run_nhmmer(rest),
        "hmmbuild" => hmmbuild::run_hmmbuild(rest),
        "hmmalign" => hmmalign::run_hmmalign(rest),
        _ => unreachable!(),
    };

    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("Error: {e}");
            ExitCode::FAILURE
        }
    }
}
