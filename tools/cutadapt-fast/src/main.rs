mod adapter;
mod cli;
mod fastq;
mod pipeline;
mod report;
mod simd;
mod trim;

use cli::CliExit;
use std::process;
use std::time::Instant;

fn main() {
    let start = Instant::now();
    let cfg = match cli::parse_args() {
        Ok(Ok(c)) => c,
        Ok(Err(CliExit::Help)) => {
            cli::print_help();
            process::exit(0);
        }
        Ok(Err(CliExit::Version)) => {
            cli::print_version();
            process::exit(0);
        }
        Ok(Err(CliExit::Info)) => {
            cli::print_info();
            process::exit(0);
        }
        Err(msg) => {
            eprintln!("cutadapt: error: {}", msg);
            process::exit(2);
        }
    };

    match pipeline::run(&cfg) {
        Ok(stats) => {
            if let Err(e) = report::write_report(&cfg, &stats, start.elapsed()) {
                eprintln!("cutadapt: error writing report: {}", e);
                process::exit(1);
            }
        }
        Err(e) => {
            eprintln!("cutadapt: error: {}", e);
            process::exit(1);
        }
    }
}
