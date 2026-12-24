use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    match psiblast_fast::cli::parse_args(&args) {
        Ok(psiblast_fast::cli::CliAction::PrintAndExit(msg)) => {
            print!("{msg}");
            ExitCode::SUCCESS
        }
        Ok(psiblast_fast::cli::CliAction::Run(cfg)) => match psiblast_fast::engine::run(&cfg) {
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
