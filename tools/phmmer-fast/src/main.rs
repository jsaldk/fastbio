use std::env;
use std::path::Path;
use std::process::ExitCode;

use phmmer_fast::{hmmfetch_cmd, hmmstat_cmd, makehmmerdb_cmd, nhmmscan_cmd, phmmer_cmd};

fn print_usage() {
    println!(
        "phmmer-fast 0.3.0 :: clean-room drop-in for phmmer, nhmmscan, hmmfetch, hmmstat, makehmmerdb\n\
         Usage: phmmer-fast <subcommand> [options] ...\n\
         Subcommands: phmmer | nhmmscan | hmmfetch | hmmstat | makehmmerdb"
    );
}

fn dispatch(cmd: &str, args: &[String]) -> Result<(), String> {
    match cmd {
        "phmmer" | "phmmer-fast" => phmmer_cmd::run(args),
        "nhmmscan" | "nhmmscan-fast" => nhmmscan_cmd::run(args),
        "hmmfetch" | "hmmfetch-fast" => hmmfetch_cmd::run(args),
        "hmmstat" | "hmmstat-fast" => hmmstat_cmd::run(args),
        "makehmmerdb" | "makehmmerdb-fast" => makehmmerdb_cmd::run(args),
        "-V" | "--version" => {
            println!("phmmer-fast 0.3.0");
            Ok(())
        }
        "-h" | "--help" => {
            print_usage();
            Ok(())
        }
        other => Err(format!(
            "unknown subcommand '{other}' (expected phmmer|nhmmscan|hmmfetch|hmmstat|makehmmerdb)"
        )),
    }
}

fn main() -> ExitCode {
    let raw: Vec<String> = env::args().collect();
    let argv0 = raw
        .first()
        .and_then(|s| Path::new(s).file_name())
        .and_then(|s| s.to_str())
        .unwrap_or("phmmer-fast");

    let res = match argv0 {
        "phmmer" | "nhmmscan" | "hmmfetch" | "hmmstat" | "makehmmerdb" => {
            dispatch(argv0, &raw[1..])
        }
        _ => {
            if raw.len() < 2 {
                print_usage();
                Ok(())
            } else {
                dispatch(&raw[1], &raw[2..])
            }
        }
    };

    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
