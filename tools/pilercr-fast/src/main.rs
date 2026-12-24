use pilercr_fast::cli::{parse_args, CliAction};
use pilercr_fast::engine::run;
use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match parse_args(&args) {
        Ok(CliAction::PrintHelp(msg)) => {
            println!("{msg}");
            ExitCode::SUCCESS
        }
        Ok(CliAction::PrintVersion(msg)) => {
            println!("{msg}");
            ExitCode::SUCCESS
        }
        Ok(CliAction::Run(cfg)) => match run(&cfg) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("pilercr-fast error: {e}");
                ExitCode::FAILURE
            }
        },
        Err(e) => {
            eprintln!("pilercr-fast error: {e}");
            ExitCode::FAILURE
        }
    }
}
