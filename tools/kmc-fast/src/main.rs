use kmc_fast::cli::{parse_and_dispatch, Dispatch};
use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    match parse_and_dispatch(&args) {
        Ok(Dispatch::Help(msg)) => {
            println!("{msg}");
            ExitCode::SUCCESS
        }
        Ok(Dispatch::Version(msg)) => {
            println!("{msg}");
            ExitCode::SUCCESS
        }
        Ok(Dispatch::Kmc(opts)) => match kmc_fast::counter::run_kmc(&opts) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("kmc: error: {e}");
                ExitCode::from(1)
            }
        },
        Ok(Dispatch::KmcDump(opts)) => match kmc_fast::tools::run_dump(&opts) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("kmc_dump: error: {e}");
                ExitCode::from(1)
            }
        },
        Ok(Dispatch::KmcTools(cmd)) => match kmc_fast::tools::run_tools(&cmd) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("kmc_tools: error: {e}");
                ExitCode::from(1)
            }
        },
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::from(1)
        }
    }
}
