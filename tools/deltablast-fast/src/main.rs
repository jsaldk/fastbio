use std::env;
use std::process;

use deltablast_fast::cli::{parse_args, CliAction};
use deltablast_fast::engine;

fn main() {
    let args: Vec<String> = env::args().collect();
    let action = match parse_args(&args) {
        Ok(a) => a,
        Err(msg) => {
            eprintln!("deltablast-fast error: {msg}");
            process::exit(2);
        }
    };

    match action {
        CliAction::PrintAndExit(text) => {
            print!("{text}");
        }
        CliAction::Run(cfg) => {
            if let Err(msg) = engine::run(&cfg) {
                eprintln!("deltablast-fast error: {msg}");
                process::exit(1);
            }
        }
    }
}
