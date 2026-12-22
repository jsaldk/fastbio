use std::process::ExitCode;

use clustalw_fast::cli::{parse_args, CliResult};

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match parse_args(&args) {
        Ok(CliResult::ExitOk(msg)) => {
            print!("{msg}");
            ExitCode::SUCCESS
        }
        Ok(CliResult::Run(params)) => match clustalw_fast::run(params) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("ERROR: {e}");
                ExitCode::from(1)
            }
        },
        Err(e) => {
            eprintln!("ERROR: {e}");
            ExitCode::from(1)
        }
    }
}
