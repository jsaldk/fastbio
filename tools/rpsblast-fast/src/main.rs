use std::process;

use rpsblast_fast::cli::{parse_cli, CliAction};
use rpsblast_fast::engine::run_search;
use rpsblast_fast::fasta::{apply_query_loc, read_fasta};
use rpsblast_fast::makeprofiledb::run_makeprofiledb;
use rpsblast_fast::output::{parse_outfmt, write_results};
use rpsblast_fast::rpsdb::RpsDb;
use rpsblast_fast::simd::set_simd_mode;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if let Err(e) = dispatch(&args) {
        eprintln!("rpsblast-fast error: {e}");
        process::exit(1);
    }
}

fn dispatch(args: &[String]) -> Result<(), String> {
    match parse_cli(args)? {
        CliAction::PrintAndExit(text) => {
            print!("{text}");
            Ok(())
        }
        CliAction::MakeProfileDb { opts } => run_makeprofiledb(&opts),
        CliAction::Search { opts, simd_mode } => {
            set_simd_mode(simd_mode);
            let fmt = parse_outfmt(&opts.outfmt)?;
            let db = RpsDb::load(&opts.db_prefix)?;
            let mut queries = read_fasta(&opts.query_path, opts.parse_deflines)
                .map_err(|e| format!("failed to read query '{}': {e}", opts.query_path))?;
            if let Some((start, stop)) = opts.query_loc {
                for q in &mut queries {
                    apply_query_loc(q, start, stop)?;
                }
            }
            let (results, params) = run_search(&db, &queries, &opts)?;
            write_results(&db, &results, &opts, &params, &fmt)?;
            Ok(())
        }
    }
}
