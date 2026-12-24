use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    match fasta3_fast::cli::parse_args(&args) {
        Ok(fasta3_fast::cli::CliAction::Help(msg)) => {
            print!("{msg}");
            ExitCode::SUCCESS
        }
        Ok(fasta3_fast::cli::CliAction::Version(msg)) => {
            println!("{msg}");
            ExitCode::SUCCESS
        }
        Ok(fasta3_fast::cli::CliAction::Run(cfg)) => {
            match fasta3_fast::engine::run(&cfg) {
                Ok(()) => ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("fasta3-fast: error: {e}");
                    ExitCode::from(1)
                }
            }
        }
        Err(e) => {
            eprintln!("fasta3-fast: error: {e}");
            ExitCode::from(2)
        }
    }
}
