mod bai;
mod bam;
mod bgzf;
mod cmd;
mod io_util;
mod region;
mod sam;
mod simd;

use std::process;

fn print_version() {
    println!("samtools 1.7 (samtools-fast {})", env!("CARGO_PKG_VERSION"));
    println!("Using pure-Rust zlib-rs parallel BGZF + C11 SIMD ({})", simd::backend_name());
}

fn print_help() {
    eprintln!("Program: samtools (samtools-fast {}, drop-in for samtools 1.7)", env!("CARGO_PKG_VERSION"));
    eprintln!("Usage:   samtools <command> [options]");
    eprintln!();
    eprintln!("Commands:");
    eprintln!("  flagstat     simple stats");
    eprintln!("  idxstats     BAM index stats");
    eprintln!("  view         SAM<->BAM conversion, filtering, counting, region query");
    eprintln!("  sort         sort alignment file (coordinate or -n queryname)");
    eprintln!("  index        index alignment (BAI)");
    eprintln!("  depth        compute the depth");
    eprintln!("  fastq        converts a BAM/SAM to FASTQ");
    eprintln!("  fasta        converts a BAM/SAM to FASTA");
    eprintln!("  faidx        index/extract FASTA");
    eprintln!("  quickcheck   quickly check if SAM/BAM appears intact");
    eprintln!("  merge        merge sorted alignments");
    eprintln!();
    eprintln!("Options:");
    eprintln!("  --version          print version information");
    eprintln!("  --info             print runtime SIMD backend info");
    eprintln!("  --simd MODE        force SIMD backend: auto, avx512, avx2, scalar [auto]");
    eprintln!("  --device DEV       execution device: cpu [cpu]");
    eprintln!("  --help             print this help");
}

fn main() {
    let raw_args: Vec<String> = std::env::args().collect();
    let mut args: Vec<String> = Vec::with_capacity(raw_args.len());
    args.push(raw_args[0].clone());

    let mut i = 1;
    while i < raw_args.len() {
        let a = raw_args[i].as_str();
        if a == "--simd" {
            i += 1;
            let Some(mode) = raw_args.get(i) else {
                eprintln!("[main] option '--simd' requires an argument");
                process::exit(1);
            };
            if let Err(msg) = simd::set_mode(mode) {
                eprintln!("[main] --simd {}: {}", mode, msg);
                process::exit(1);
            }
        } else if let Some(mode) = a.strip_prefix("--simd=") {
            if let Err(msg) = simd::set_mode(mode) {
                eprintln!("[main] --simd {}: {}", mode, msg);
                process::exit(1);
            }
        } else if a == "--device" {
            i += 1;
            let Some(dev) = raw_args.get(i) else {
                eprintln!("[main] option '--device' requires an argument");
                process::exit(1);
            };
            if dev != "cpu" {
                eprintln!("[main] unsupported --device '{}' (samtools-fast is CPU-only)", dev);
                process::exit(1);
            }
        } else if let Some(dev) = a.strip_prefix("--device=") {
            if dev != "cpu" {
                eprintln!("[main] unsupported --device '{}' (samtools-fast is CPU-only)", dev);
                process::exit(1);
            }
        } else {
            args.push(raw_args[i].clone());
        }
        i += 1;
    }

    if args.len() < 2 {
        print_help();
        process::exit(0);
    }

    let sub = args[1].as_str();
    let rest = &args[2..];

    let result: std::io::Result<i32> = match sub {
        "--version" => {
            print_version();
            Ok(0)
        }
        "--version-only" => {
            println!("1.7");
            Ok(0)
        }
        "--info" => {
            println!("samtools-fast {} (samtools 1.7 drop-in)", env!("CARGO_PKG_VERSION"));
            println!("device: cpu");
            println!("simd_backend: {}", simd::backend_name());
            println!("bgzf_engine: zlib-rs (parallel block-level)");
            Ok(0)
        }
        "-h" | "--help" | "help" => {
            print_help();
            Ok(0)
        }
        "flagstat" => cmd::flagstat::run(rest).map(|()| 0),
        "idxstats" => cmd::idxstats::run(rest).map(|()| 0),
        "view" => cmd::view::run(rest).map(|()| 0),
        "sort" => cmd::sort::run(rest).map(|()| 0),
        "index" => cmd::index::run(rest).map(|()| 0),
        "depth" => cmd::depth::run(rest).map(|()| 0),
        "fastq" | "bam2fq" => cmd::fastq::run(rest, true).map(|()| 0),
        "fasta" => cmd::fastq::run(rest, false).map(|()| 0),
        "faidx" => cmd::faidx::run(rest).map(|()| 0),
        "quickcheck" => cmd::quickcheck::run(rest),
        "merge" => cmd::merge::run(rest).map(|()| 0),
        other => {
            eprintln!("[main] unrecognized command '{}'", other);
            process::exit(1);
        }
    };

    match result {
        Ok(code) => {
            if code != 0 {
                process::exit(code);
            }
        }
        Err(e) => {
            if e.kind() == std::io::ErrorKind::BrokenPipe {
                process::exit(0);
            }
            eprintln!("samtools {}: {}", sub, e);
            process::exit(1);
        }
    }
}
