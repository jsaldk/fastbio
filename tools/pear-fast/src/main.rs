use pear_fast::cli::{help_text, parse_args};
use pear_fast::engine::run;
use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        eprint!("{}", help_text());
        return ExitCode::from(1);
    }
    let cfg = match parse_args(args) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("pear-fast: error: {e}");
            return ExitCode::from(1);
        }
    };
    if cfg.show_help {
        print!("{}", help_text());
        return ExitCode::SUCCESS;
    }
    if cfg.show_version {
        println!("pear-fast v0.1.0");
        return ExitCode::SUCCESS;
    }
    if let Err(e) = run(&cfg) {
        eprintln!("pear-fast: error: {e}");
        return ExitCode::from(1);
    }
    ExitCode::SUCCESS
}
