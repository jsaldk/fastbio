use std::env;
use std::path::Path;
use std::process;

use gffread_fast::cli::{parse_cuffcompare, parse_gffread, CliAction, CUFFCOMPARE_HELP, GFFREAD_HELP};
use gffread_fast::cuffcompare::run_cuffcompare;
use gffread_fast::extract::run_gffread;

fn main() {
    let raw_args: Vec<String> = env::args().collect();
    let raw_cmdline = raw_args.join(" ");
    let prog_basename = raw_args
        .first()
        .and_then(|s| Path::new(s).file_name())
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();

    let mut rest = if raw_args.len() > 1 { &raw_args[1..] } else { &[] };
    let mut mode = if prog_basename.contains("cuffcompare") {
        "cuffcompare"
    } else {
        "gffread"
    };

    if rest.len() >= 2 && rest[0] == "--program" {
        match rest[1].as_str() {
            "gffread" => mode = "gffread",
            "cuffcompare" => mode = "cuffcompare",
            other => {
                eprintln!("Error: unknown --program '{other}' (expected gffread|cuffcompare)");
                process::exit(2);
            }
        }
        rest = &rest[2..];
    }

    if rest.is_empty() {
        eprint!("{}", if mode == "cuffcompare" { CUFFCOMPARE_HELP } else { GFFREAD_HELP });
        process::exit(1);
    }

    let parsed = if mode == "cuffcompare" {
        parse_cuffcompare(rest)
    } else {
        parse_gffread(rest)
    };

    let action = match parsed {
        Ok(a) => a,
        Err(e) => {
            eprintln!("Error: {e}");
            process::exit(1);
        }
    };

    match action {
        CliAction::PrintHelp(which) => {
            print!("{}", if which == "cuffcompare" { CUFFCOMPARE_HELP } else { GFFREAD_HELP });
        }
        CliAction::PrintVersion(which) => {
            if which == "cuffcompare" {
                println!("cuffcompare v2.2.1 (gffread-fast 0.2.0)");
            } else {
                println!("gffread-fast 0.2.0 (Cufflinks v2.2.1 compatible)");
            }
        }
        CliAction::Gffread(a) => {
            if let Err(e) = run_gffread(&a, &raw_cmdline) {
                eprintln!("Error: {e}");
                process::exit(1);
            }
        }
        CliAction::Cuffcompare(a) => {
            if let Err(e) = run_cuffcompare(&a, &raw_cmdline) {
                eprintln!("Error: {e}");
                process::exit(1);
            }
        }
    }
}
