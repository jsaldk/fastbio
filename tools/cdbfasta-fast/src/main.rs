use cdbfasta_fast::cli::{parse_cli, print_fasta_help, print_yank_help, ParsedCli, VERSION};
use cdbfasta_fast::index::run_cdbfasta;
use cdbfasta_fast::yank::run_cdbyank;
use std::process;

fn main() {
    let parsed = match parse_cli() {
        Ok(p) => p,
        Err(msg) => {
            if !msg.is_empty() {
                eprintln!("{msg}");
            }
            process::exit(1);
        }
    };

    let res = match parsed {
        ParsedCli::Fasta(args) => {
            if args.show_help {
                print_fasta_help();
                return;
            }
            if args.show_version {
                println!("cdbfasta-fast {VERSION} (cdbfasta 0.99 compatible)");
                return;
            }
            run_cdbfasta(&args)
        }
        ParsedCli::Yank(args) => {
            if args.show_help {
                print_yank_help();
                return;
            }
            if args.show_version {
                println!("cdbfasta-fast {VERSION} (cdbyank 0.981 compatible)");
                return;
            }
            run_cdbyank(&args)
        }
    };

    if let Err(msg) = res {
        if !msg.is_empty() {
            eprintln!("{msg}");
        }
        process::exit(1);
    }
}
