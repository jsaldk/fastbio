use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match dialignt_fast::cli::parse_args(&args) {
        Ok(dialignt_fast::cli::Action::Help(text)) => {
            print!("{text}");
            ExitCode::SUCCESS
        }
        Ok(dialignt_fast::cli::Action::Version(text)) => {
            println!("{text}");
            ExitCode::SUCCESS
        }
        Ok(dialignt_fast::cli::Action::Run(cfg)) => match dialignt_fast::engine::run(&cfg) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("dialignt-fast: error: {e}");
                ExitCode::FAILURE
            }
        },
        Err(e) => {
            eprintln!("dialignt-fast: error: {e}");
            ExitCode::FAILURE
        }
    }
}
