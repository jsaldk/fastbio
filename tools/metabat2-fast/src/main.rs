use metabat2_fast::cli::{parse_args, print_help, print_version, CliAction};
use metabat2_fast::run_pipeline;
use std::env;
use std::process;

fn main() {
    let args: Vec<String> = env::args().collect();
    match parse_args(&args) {
        Ok(CliAction::Help) => {
            print_help();
        }
        Ok(CliAction::Version) => {
            print_version();
        }
        Ok(CliAction::Run(cfg)) => {
            if let Err(err) = run_pipeline(&cfg) {
                eprintln!("{err}");
                process::exit(1);
            }
        }
        Err(err) => {
            eprintln!("{err}");
            process::exit(1);
        }
    }
}
