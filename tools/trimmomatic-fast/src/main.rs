// trimmomatic-fast — Copyright (c) 2026 jsaldk
// Licensed under GPL-3.0-only. Clean-room native reimplementation of Trimmomatic v0.32.

mod cli;
mod fastq;
mod illuminaclip;
mod pipeline;
mod simd;
mod trimmers;

use cli::{parse_args, print_usage, CliAction};
use std::process;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match parse_args(&args) {
        Ok(CliAction::ExitOk) => {}
        Ok(CliAction::UsageError) => {
            print_usage();
            process::exit(1);
        }
        Ok(CliAction::Run(cfg)) => {
            if let Err(e) = pipeline::run(&cfg) {
                eprintln!("Error: {}", e);
                process::exit(1);
            }
        }
        Err(e) => {
            eprintln!("Error: {}", e);
            process::exit(1);
        }
    }
}
