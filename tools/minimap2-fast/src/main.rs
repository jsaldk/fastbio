use minimap2_fast::cli::{parse_args, print_help, CliAction, VERSION_STR};
use minimap2_fast::{print_info, run_pipeline};
use std::process;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let action = match parse_args(&args) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("{}", e);
            process::exit(1);
        }
    };

    match action {
        CliAction::Help => {
            print_help();
        }
        CliAction::Version => {
            println!("{}", VERSION_STR);
        }
        CliAction::Info(cfg) => {
            print_info(&cfg);
        }
        CliAction::Run(cfg) => {
            if let Err(e) = run_pipeline(&cfg) {
                eprintln!("{}", e);
                process::exit(1);
            }
        }
    }
}
