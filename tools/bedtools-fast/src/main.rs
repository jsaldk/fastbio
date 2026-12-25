mod bed;
mod cmd_closest;
mod cmd_coverage;
mod cmd_genomecov;
mod cmd_getfasta;
mod cmd_intersect;
mod cmd_merge;
mod cmd_misc;
mod cmd_sort;
mod cmd_subtract;
mod index;
mod io;
mod simd;

use std::env;
use std::process;

const VERSION_STR: &str = "bedtools v2.31.1";

fn print_help() {
    println!(
        "bedtools-fast (drop-in replacement for {})\n\
         \n\
         Usage: bedtools [--threads N] <subcommand> [options]\n\
         \n\
         Supported subcommands:\n\
           intersect   Find overlapping intervals (-wa, -wb, -wo, -wao, -loj, -u, -v, -c, -C, -f, -F, -r, -e, -s, -S, -sorted, -split, -header)\n\
           merge       Combine overlapping/nearby intervals (-d, -s, -S, -c, -o, -delim, -prec, -header)\n\
           sort        Order intervals (-g, -faidx, -sizeA/D, -chrThenSizeA/D, -chrThenScoreA/D, -header)\n\
           subtract    Remove overlapping portions (-A, -N, -f, -F, -r, -e, -s, -S, -sorted, -header)\n\
           closest     Find closest intervals (-d, -D, -io, -iu, -id, -fu, -fd, -s, -S, -t, -k, -mdb, -N, -header)\n\
           coverage    Compute depth and breadth of coverage (-hist, -d, -counts, -mean, -s, -S, -f, -F, -r, -e, -sorted, -header)\n\
           genomecov   Compute genome-wide coverage (-bg, -bga, -d, -dz, -strand, -split, -max, -scale, -5, -3)\n\
           slop        Extend intervals within chromosome bounds (-b, -l, -r, -s, -pct, -header)\n\
           flank       Create flanking intervals (-b, -l, -r, -s, -pct, -header)\n\
           complement  Extract uncovered genome intervals (-g, -L)\n\
           window      Find intervals within a window (-w, -l, -r, -sw, -sm, -Sm, -u, -c, -v, -header)\n\
           getfasta    Extract FASTA sequences (-fi, -bed, -fo, -name, -nameOnly, -s, -tab, -bedOut, -split, -fullHeader, -rna)\n\
           jaccard     Calculate Jaccard intersection/union statistic (-s, -S, -f, -F, -r, -e)\n\
         \n\
         Global options:\n\
           --threads N   Set worker thread count (also via BEDTOOLS_THREADS env var)\n\
           --simd MODE   Select SIMD backend: auto, avx512, avx2, or scalar\n\
           --version     Print compatible BEDTools version string\n\
           --info        Print engine and active SIMD backend info\n\
           --help        Print this help message",
        VERSION_STR
    );
}

fn print_info() {
    let threads = rayon::current_num_threads();
    println!(
        "bedtools-fast 0.3.0 (BEDTools v2.31.1 compatible)\n\
         simd_backend: {} (id={})\n\
         threads: {}",
        simd::backend_name(),
        simd::backend_id(),
        threads
    );
}

fn configure_threads(cli_threads: Option<usize>) {
    let n = cli_threads
        .or_else(|| {
            env::var("BEDTOOLS_THREADS")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
        })
        .unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map(|p| p.get().min(8))
                .unwrap_or(4)
        });
    if n > 0 {
        let _ = rayon::ThreadPoolBuilder::new().num_threads(n).build_global();
    }
}

fn main() {
    let raw_args: Vec<String> = env::args().skip(1).collect();
    if raw_args.is_empty() {
        print_help();
        return;
    }

    // Extract optional global --threads N anywhere in args so `bedtools intersect --threads 8 ...`
    // and `bedtools --threads 8 intersect ...` both work seamlessly!
    let mut threads: Option<usize> = None;
    let mut filtered: Vec<String> = Vec::with_capacity(raw_args.len());
    let mut i = 0;
    while i < raw_args.len() {
        if raw_args[i] == "--threads" {
            if let Some(val) = raw_args.get(i + 1) {
                if let Ok(n) = val.parse::<usize>() {
                    threads = Some(n);
                    i += 2;
                    continue;
                }
            }
            eprintln!("Error: --threads requires a positive integer");
            process::exit(1);
        } else if let Some(rest) = raw_args[i].strip_prefix("--threads=") {
            if let Ok(n) = rest.parse::<usize>() {
                threads = Some(n);
                i += 1;
                continue;
            }
            eprintln!("Error: invalid --threads value");
            process::exit(1);
        } else if raw_args[i] == "--simd" {
            if let Some(val) = raw_args.get(i + 1) {
                if let Err(msg) = simd::set_backend_by_name(val) {
                    eprintln!("Error: {}", msg);
                    process::exit(1);
                }
                i += 2;
                continue;
            }
            eprintln!("Error: --simd requires one of: auto, avx512, avx2, scalar");
            process::exit(1);
        } else if let Some(rest) = raw_args[i].strip_prefix("--simd=") {
            if let Err(msg) = simd::set_backend_by_name(rest) {
                eprintln!("Error: {}", msg);
                process::exit(1);
            }
            i += 1;
            continue;
        }
        filtered.push(raw_args[i].clone());
        i += 1;
    }

    configure_threads(threads);

    if filtered.is_empty() {
        print_help();
        return;
    }

    let sub = filtered[0].as_str();
    let rest = &filtered[1..];

    let res = match sub {
        "--version" | "-version" => {
            println!("{}", VERSION_STR);
            Ok(())
        }
        "--help" | "-h" | "help" => {
            print_help();
            Ok(())
        }
        "--info" => {
            print_info();
            Ok(())
        }
        "intersect" | "intersectBed" => {
            cmd_intersect::parse_intersect_args(rest).and_then(|c| cmd_intersect::run(&c))
        }
        "window" | "windowBed" => {
            cmd_intersect::parse_window_args(rest).and_then(|c| cmd_intersect::run(&c))
        }
        "merge" | "mergeBed" => {
            cmd_merge::parse_merge_args(rest).and_then(|c| cmd_merge::run(&c))
        }
        "sort" | "sortBed" => {
            cmd_sort::parse_sort_args(rest).and_then(|c| cmd_sort::run(&c))
        }
        "subtract" | "subtractBed" => {
            cmd_subtract::parse_subtract_args(rest).and_then(|c| cmd_subtract::run(&c))
        }
        "closest" | "closestBed" => {
            cmd_closest::parse_closest_args(rest).and_then(|c| cmd_closest::run(&c))
        }
        "coverage" | "coverageBed" => {
            cmd_coverage::parse_coverage_args(rest).and_then(|c| cmd_coverage::run(&c))
        }
        "genomecov" | "genomeCoverageBed" => {
            cmd_genomecov::parse_genomecov_args(rest).and_then(|c| cmd_genomecov::run(&c))
        }
        "slop" | "slopBed" => {
            cmd_misc::parse_slop_flank_args(rest, false).and_then(|c| cmd_misc::run_slop_flank(&c))
        }
        "flank" | "flankBed" => {
            cmd_misc::parse_slop_flank_args(rest, true).and_then(|c| cmd_misc::run_slop_flank(&c))
        }
        "complement" | "complementBed" => {
            cmd_misc::parse_complement_args(rest).and_then(|c| cmd_misc::run_complement(&c))
        }
        "jaccard" => {
            cmd_misc::parse_jaccard_args(rest).and_then(|c| cmd_misc::run_jaccard(&c))
        }
        "getfasta" | "fastaFromBed" => {
            cmd_getfasta::parse_getfasta_args(rest).and_then(|c| cmd_getfasta::run(&c))
        }
        other => {
            eprintln!(
                "Error: subcommand '{}' is not implemented in bedtools-fast (set BEDTOOLS_ORIG to fall back via wrapper).",
                other
            );
            process::exit(1);
        }
    };

    if let Err(e) = res {
        if e.kind() == std::io::ErrorKind::BrokenPipe {
            process::exit(0);
        }
        eprintln!("Error: {}", e);
        process::exit(1);
    }
}
