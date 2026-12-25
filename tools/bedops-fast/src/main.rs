mod bedextract;
mod bedmap;
mod bedops;
mod closest_features;
mod io;
mod sort_bed;

use std::env;
use std::path::Path;
use std::process::ExitCode;

use crate::io::BedError;

pub const VERSION: &str = "0.2.0";

fn print_top_help() {
    println!(
        "bedops-fast {VERSION} - accelerated BEDOPS core suite\n\
         \n\
         Usage:\n\
         \x20 bedops-fast <subcommand> [options] <files...>\n\
         \x20 <subcommand> [options] <files...>   (via multi-call symlink)\n\
         \n\
         Subcommands:\n\
         \x20 sort-bed          Parallel lexicographic BED sorter\n\
         \x20 bedops            Streaming genomic interval set operations\n\
         \x20 bedmap            Sweep-line interval mapping and aggregation\n\
         \x20 closest-features  Nearest left/right genomic feature finder\n\
         \x20 bedextract        Indexed chromosome and overlap extractor\n\
         \n\
         Run '<subcommand> --help' for subcommand options."
    );
}

fn normalize_tool_name(raw: &str) -> &str {
    let base = Path::new(raw)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(raw);
    let stripped = base
        .strip_suffix("-fast")
        .or_else(|| base.strip_suffix("_fast"))
        .unwrap_or(base);
    stripped
}

fn dispatch(tool: &str, args: &[String]) -> Result<(), BedError> {
    match tool {
        "sort-bed" => sort_bed::run(args),
        "bedops" => bedops::run(args),
        "bedmap" => bedmap::run(args),
        "closest-features" => closest_features::run(args),
        "bedextract" => bedextract::run(args),
        other => Err(BedError::Usage(format!(
            "unknown subcommand '{other}'; expected one of: sort-bed, bedops, bedmap, closest-features, bedextract"
        ))),
    }
}

fn run_main() -> Result<(), BedError> {
    let all_args: Vec<String> = env::args().collect();
    if all_args.is_empty() {
        print_top_help();
        return Ok(());
    }

    let invoked = normalize_tool_name(&all_args[0]);
    let rest = &all_args[1..];

    // If invoked via specific multi-call symlink name (other than `bedops` / `bedops-fast` ambiguity):
    // Note: `bedops-fast` strips to `bedops`, so if first arg is an explicit subcommand name, dispatch to it!
    let is_explicit_subcmd = rest.first().map(|s| {
        matches!(
            s.as_str(),
            "sort-bed" | "bedops" | "bedmap" | "closest-features" | "bedextract"
        )
    }).unwrap_or(false);

    let raw_base = Path::new(&all_args[0])
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("");

    if (raw_base == "bedops-fast" || raw_base == "bedops_fast") && is_explicit_subcmd {
        return dispatch(&rest[0], &rest[1..]);
    }

    if (raw_base == "bedops-fast" || raw_base == "bedops_fast") && rest.is_empty() {
        print_top_help();
        return Ok(());
    }

    if (raw_base == "bedops-fast" || raw_base == "bedops_fast")
        && rest.len() == 1
        && (rest[0] == "--help" || rest[0] == "-h")
    {
        print_top_help();
        return Ok(());
    }

    if (raw_base == "bedops-fast" || raw_base == "bedops_fast")
        && rest.len() == 1
        && (rest[0] == "--version" || rest[0] == "-V")
    {
        println!("bedops-fast {VERSION}");
        return Ok(());
    }

    dispatch(invoked, rest)
}

fn main() -> ExitCode {
    match run_main() {
        Ok(()) => ExitCode::SUCCESS,
        Err(BedError::BrokenPipe) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("Error: {err}");
            ExitCode::FAILURE
        }
    }
}
