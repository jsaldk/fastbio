mod bam;
mod bgzf;
mod commands;
mod cuda;
mod simd;

use commands::{Device, GlobalOpts};
use simd::SimdLevel;
use std::env;
use std::process;

const VERSION_STR: &str = "bamtools 2.3.0 (bamtools-fast 0.1.0)\nPart of BamTools-compatible clean-room native toolkit (MIT License)\n";

const HELP_STR: &str = "\
usage: bamtools [--help] [--version] [--device cpu|gpu|cuda] [--simd auto|avx512|avx2|scalar] [--threads N] COMMAND [ARGS]

Available bamtools commands:
\tconvert         Converts between BAM and a number of other formats
\tcount           Prints number of alignments in BAM file(s)
\tcoverage        Prints coverage statistics from the input BAM file
\tfilter          Filters BAM file(s) by user-specified criteria
\theader          Prints BAM header information
\tmerge           Merge multiple BAM files into single file
\tsort            Sorts the BAM file according to some criteria
\tsplit           Splits a BAM file on user-specified property, creating a new BAM output file for each value found
\tstats           Prints some basic statistics from input BAM file(s)

See 'bamtools help COMMAND' for more information on a specific command.
";

fn print_cmd_help(cmd: &str) {
    let msg = match cmd {
        "stats" => "Usage: bamtools stats [-in <filename> ... | -list <filelist>] [-insert]\n",
        "count" => "Usage: bamtools count [-in <filename> ... | -list <filelist>] [-region <REGION>]\n",
        "header" => "Usage: bamtools header [-in <filename> ... | -list <filelist>]\n",
        "convert" => "Usage: bamtools convert -format <fasta|fastq|sam|bed|json|yaml|pileup> [-in <filename> ... | -list <filelist>] [-out <filename>] [-region <REGION>] [-noheader] [-fasta <FASTA>] [-mapqual]\n",
        "filter" => "Usage: bamtools filter [-in <filename> ... | -list <filelist>] [-out <filename> | -forceCompression] [-region <REGION>] [filterOptions]\n",
        "coverage" => "Usage: bamtools coverage [-in <filename>] [-out <filename>]\n",
        "sort" => "Usage: bamtools sort [-in <filename>] [-out <filename>] [-byname] [-n <count>] [-mem <Mb>]\n",
        "merge" => "Usage: bamtools merge [-in <filename> ... | -list <filelist>] [-out <filename> | -forceCompression] [-region <REGION>]\n",
        "split" => "Usage: bamtools split [-in <filename>] [-stub <stub>] <-mapped | -paired | -reference [-refPrefix <p>] | -tag <TAG> [-tagPrefix <p>]>\n",
        _ => HELP_STR,
    };
    print!("{}", msg);
}

fn main() {
    let raw_args: Vec<String> = env::args().skip(1).collect();
    if raw_args.is_empty() {
        print!("{}", HELP_STR);
        return;
    }

    let mut device = Device::Cpu;
    let mut simd_level = SimdLevel::detect();
    let mut threads: usize = 1;
    let mut subcmd: Option<String> = None;
    let mut sub_args: Vec<String> = Vec::new();

    let mut i = 0;
    while i < raw_args.len() {
        let a = raw_args[i].as_str();
        match a {
            "--version" | "-v" | "version" => {
                print!("{}", VERSION_STR);
                return;
            }
            "--help" | "-h" => {
                if let Some(ref c) = subcmd {
                    print_cmd_help(c);
                } else {
                    print!("{}", HELP_STR);
                }
                return;
            }
            "help" if subcmd.is_none() => {
                if let Some(c) = raw_args.get(i + 1) {
                    print_cmd_help(c);
                } else {
                    print!("{}", HELP_STR);
                }
                return;
            }
            "--device" | "-device" => {
                i += 1;
                let v = match raw_args.get(i) {
                    Some(x) => x.to_ascii_lowercase(),
                    None => {
                        eprintln!("bamtools-fast: missing value for --device");
                        process::exit(1);
                    }
                };
                device = match v.as_str() {
                    "cpu" => Device::Cpu,
                    "gpu" | "cuda" => Device::Gpu,
                    _ => {
                        eprintln!("bamtools-fast: invalid --device '{}' (expected cpu|gpu|cuda)", v);
                        process::exit(1);
                    }
                };
            }
            "--simd" | "-simd" => {
                i += 1;
                let v = match raw_args.get(i) {
                    Some(x) => x.as_str(),
                    None => {
                        eprintln!("bamtools-fast: missing value for --simd");
                        process::exit(1);
                    }
                };
                match SimdLevel::parse(v) {
                    Ok(lv) => simd_level = lv,
                    Err(e) => {
                        eprintln!("bamtools-fast: {}", e);
                        process::exit(1);
                    }
                }
            }
            "--threads" | "-threads" | "-t" | "-@" => {
                i += 1;
                let v = match raw_args.get(i) {
                    Some(x) => x.parse::<usize>().ok(),
                    None => None,
                };
                match v {
                    Some(n) if n >= 1 => threads = n,
                    _ => {
                        eprintln!("bamtools-fast: invalid thread count");
                        process::exit(1);
                    }
                }
            }
            _ if subcmd.is_none() => {
                subcmd = Some(a.to_string());
            }
            _ => {
                sub_args.push(a.to_string());
            }
        }
        i += 1;
    }

    let cmd = match subcmd {
        Some(c) => c,
        None => {
            print!("{}", HELP_STR);
            return;
        }
    };

    let g = GlobalOpts {
        device,
        simd: simd_level,
        threads,
    };

    let res = match cmd.as_str() {
        "stats" => commands::stats::run(&sub_args, &g),
        "count" => commands::count::run(&sub_args, &g),
        "header" => commands::header::run(&sub_args, &g),
        "convert" => commands::convert::run(&sub_args, &g),
        "filter" => commands::filter::run(&sub_args, &g),
        "coverage" => commands::coverage::run(&sub_args, &g),
        "sort" => commands::sort::run(&sub_args, &g),
        "merge" => commands::merge::run(&sub_args, &g),
        "split" => commands::split::run(&sub_args, &g),
        other => Err(format!("unknown command '{}' (run 'bamtools --help')", other)),
    };

    if let Err(e) = res {
        eprintln!("bamtools-fast error: {}", e);
        process::exit(1);
    }
}
