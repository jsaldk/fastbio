use jellyfish_fast::cli::{self, Command};
use jellyfish_fast::{counter, subcmd};
use std::process::ExitCode;

fn run() -> Result<(), String> {
    let argv: Vec<String> = std::env::args().collect();
    match cli::parse_args(&argv)? {
        Command::Help(msg) => {
            print!("{msg}");
            Ok(())
        }
        Command::Version => {
            println!("jellyfish-fast {} (Jellyfish 2.3.0 compatible)", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        Command::Count(opts) => {
            let _ = counter::run_count(&opts)?;
            Ok(())
        }
        Command::Dump(opts) => subcmd::run_dump(&opts),
        Command::Histo(opts) => subcmd::run_histo(&opts),
        Command::Stats(opts) => subcmd::run_stats(&opts),
        Command::Query(opts) => subcmd::run_query(&opts),
        Command::Merge(opts) => subcmd::run_merge(&opts),
        Command::Info(opts) => subcmd::run_info(&opts),
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("Error: {msg}");
            ExitCode::FAILURE
        }
    }
}
