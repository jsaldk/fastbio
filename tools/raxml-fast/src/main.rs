use std::process::ExitCode;

fn main() -> ExitCode {
    let cfg = match raxml_fast::cli::CliConfig::parse_from_env() {
        Ok(c) => c,
        Err(msg) => {
            eprintln!("{msg}");
            return ExitCode::from(255);
        }
    };
    match raxml_fast::run(cfg) {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("{msg}");
            ExitCode::from(255)
        }
    }
}
