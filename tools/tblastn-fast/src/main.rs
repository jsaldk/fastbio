use std::process::ExitCode;

use tblastn_fast::cli::{parse_args, CliAction};
use tblastn_fast::engine;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    match parse_args(&args) {
        Ok(CliAction::PrintAndExit(msg)) => {
            print!("{msg}");
            ExitCode::SUCCESS
        }
        Ok(CliAction::Run(cfg)) => match engine::run(&cfg) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("Error: {e}");
                ExitCode::FAILURE
            }
        },
        Err(e) => {
            eprintln!("Error: {e}");
            ExitCode::FAILURE
        }
    }
}
