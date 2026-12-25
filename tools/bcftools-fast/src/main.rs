#![allow(dead_code)]

mod bcf;
mod bgzf;
mod cmd;
mod expr;
mod index;
mod io;
mod region;
mod simd;
mod vcf;

use std::process;

const VERSION_STR: &str = "bcftools-fast 0.3.0 (drop-in for bcftools 1.13; pure-Rust + SIMD + parallel zlib-rs BGZF)";

fn print_usage() {
    eprintln!("Program: bcftools-fast (accelerated clean-room drop-in for bcftools 1.13)");
    eprintln!("Version: 0.3.0");
    eprintln!();
    eprintln!("Usage:   bcftools-fast [--version|--version-only] [--help] <command> <argument>");
    eprintln!();
    eprintln!("Supported commands:");
    eprintln!("    view         VCF/BCF conversion, view, subset and filter VCF/BCF files");
    eprintln!("    stats        produce VCF/BCF stats");
    eprintln!("    query        transform VCF/BCF into user-defined formats");
    eprintln!("    filter       filter VCF/BCF files using fixed thresholds");
    eprintln!("    sort         sort VCF/BCF file");
    eprintln!("    norm         left-align and normalize indels");
    eprintln!("    concat       concatenate VCF/BCF files from the same set of samples");
    eprintln!("    index        index VCF/BCF files (.csi / .tbi) and query index stats");
    eprintln!("    isec         intersections of VCF/BCF files");
    eprintln!("    reheader     modify VCF/BCF header, change sample names");
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        print_usage();
        process::exit(1);
    }

    let sub = args[1].as_str();
    let rest = &args[2..];

    match sub {
        "--version" | "-v" => {
            println!("bcftools 1.13");
            println!("Using pure-Rust zlib-rs BGZF (bcftools-fast 0.3.0)");
            return;
        }
        "--version-only" => {
            println!("1.13");
            return;
        }
        "--info" => {
            println!("{}", VERSION_STR);
            return;
        }
        "--help" | "-h" | "help" => {
            print_usage();
            return;
        }
        _ => {}
    }

    let res = match sub {
        "view" => cmd::view::run(rest),
        "stats" => cmd::stats::run(rest),
        "query" => cmd::query::run(rest),
        "filter" => cmd::filter::run(rest),
        "sort" => cmd::sort::run(rest),
        "norm" => cmd::norm::run(rest),
        "concat" => cmd::concat::run(rest),
        "index" => cmd::index::run(rest),
        "isec" => cmd::isec::run(rest),
        "reheader" => cmd::reheader::run(rest),
        other => {
            eprintln!(
                "[bcftools-fast] unsupported subcommand '{}' (supported: view, stats, query, filter, sort, norm, concat, index, isec, reheader)",
                other
            );
            process::exit(1);
        }
    };

    if let Err(e) = res {
        if e.kind() == std::io::ErrorKind::BrokenPipe {
            process::exit(0);
        }
        eprintln!("[bcftools-fast {}] error: {}", sub, e);
        process::exit(1);
    }
}
