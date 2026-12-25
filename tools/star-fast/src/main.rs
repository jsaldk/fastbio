use std::process::ExitCode;

use star_fast::cli::{help_text, parse_args, CliAction};
use star_fast::engine;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    match parse_args(&args) {
        Ok(CliAction::PrintVersion) => {
            println!("star-fast 0.2.0 (STAR 2.7.1a)");
            ExitCode::SUCCESS
        }
        Ok(CliAction::PrintHelp) => {
            print!("{}", help_text());
            ExitCode::SUCCESS
        }
        Ok(CliAction::Run(cfg)) => match engine::run(&cfg) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("EXITING because of FATAL ERROR: {e}");
                ExitCode::from(1)
            }
        },
        Err(e) => {
            eprintln!("EXITING: FATAL INPUT ERROR: {e}");
            ExitCode::from(1)
        }
    }
}
