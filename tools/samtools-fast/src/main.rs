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
    println!("samtools 1.7 (samtools-fast 0.1.0)");
    println!("Using pure-Rust zlib-rs parallel BGZF + C11 SIMD ({})", simd::backend_name());
}

fn print_help() {
    eprintln!("Program: samtools (samtools-fast 0.1.0, drop-in for samtools 1.7)");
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
    eprintln!("  --version    print version information");
    eprintln!("  --info       print runtime SIMD backend info");
    eprintln!("  --help       print this help");
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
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
            println!("samtools-fast 0.1.0 (samtools 1.7 drop-in)");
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
