#![deny(unsafe_op_in_unsafe_fn)]

mod cli;
mod cmd;
mod fastgz;
mod fastx;
mod hot_kernel;
mod io;
mod pipeline;
mod seq_util;
mod simd;

use std::process::ExitCode;

const VERSION_STR: &str = concat!("seqkit-fast v", env!("CARGO_PKG_VERSION"), " (SeqKit v2.8.0 CLI compatible)");

fn root_help() -> &'static str {
    "seqkit-fast - high-throughput FASTA/FASTQ toolkit in Rust + C11 SIMD\n\n\
Usage:\n  seqkit-fast [command] [flags] [files...]\n\n\
Commands:\n\
  stats       summary statistics of FASTA/FASTQ files\n\
  seq         transform, filter, and reverse-complement sequences\n\
  grep        search records by ID, header, or sequence motif\n\
  fx2tab      convert FASTA/FASTQ to tabular format with metrics\n\
  tab2fx      convert tabular format to FASTA/FASTQ\n\
  rmdup       remove duplicate records by ID, header, or sequence\n\
  sort        sort records by ID, header, sequence, or length\n\
  subseq      extract subsequences by region, BED, or GTF\n\
  translate   translate DNA/RNA to protein sequences\n\
  fq2fa       convert FASTQ to FASTA\n\
  head        print the first N records\n\
  sample      sample records by proportion or count\n\
  sliding     extract sliding-window subsequences\n\
  locate      locate subsequences or motifs in records\n\
  replace     regex replacement on headers or sequences\n\
  common      find shared records across multiple files\n\
  version     print version information\n\n\
Global Flags:\n\
  -j, --threads int            worker threads (default 4 or $SEQKIT_THREADS)\n\
  -o, --out-file string        output path (\"-\" for stdout, .gz auto-compressed)\n\
  -w, --line-width int         FASTA wrap width (0 for unwrapped, default 60)\n\
  -t, --seq-type string        sequence type: dna|rna|protein|unlimit|auto\n\
      --id-regexp string       header ID regex (default \"^(\\\\S+)\\\\s?\")\n\
      --id-ncbi                parse NCBI-style header IDs\n\
  -X, --infile-list string     file listing input paths (one per line)\n\
      --compress-level int     gzip compression level 1-9 (default 5)\n\
      --quiet                  suppress informational messages\n\
  -h, --help                   show help\n"
}

fn dispatch(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        print!("{}", root_help());
        return Ok(());
    }

    // Locate the first non-flag token as subcommand (allowing global flags before or after).
    let mut subcmd_idx: Option<usize> = None;
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        if a == "--version" || a == "-V" {
            println!("{}", VERSION_STR);
            return Ok(());
        }
        if a == "-h" || a == "--help" {
            if subcmd_idx.is_none() {
                print!("{}", root_help());
                return Ok(());
            }
            break;
        }
        if a.starts_with('-') && a != "-" {
            // Skip value if this global flag consumes one
            if matches!(
                a.as_str(),
                "-j" | "--threads"
                    | "-o"
                    | "--out-file"
                    | "-w"
                    | "--line-width"
                    | "-t"
                    | "--seq-type"
                    | "--id-regexp"
                    | "--compress-level"
                    | "--alphabet-guess-seq-length"
                    | "-X"
                    | "--infile-list"
            ) {
                i += 2;
                continue;
            }
            i += 1;
            continue;
        }
        subcmd_idx = Some(i);
        break;
    }

    let Some(idx) = subcmd_idx else {
        print!("{}", root_help());
        return Ok(());
    };

    let sub = args[idx].as_str();
    let mut rest = Vec::with_capacity(args.len() - 1);
    rest.extend_from_slice(&args[..idx]);
    rest.extend_from_slice(&args[idx + 1..]);

    match sub {
        "stats" | "stat" => cmd::stats::run(&rest),
        "seq" => cmd::seq::run(&rest),
        "grep" => cmd::grep::run(&rest),
        "fx2tab" => cmd::fx2tab::run(&rest),
        "tab2fx" => cmd::tab2fx::run(&rest),
        "rmdup" => cmd::rmdup::run(&rest),
        "sort" => cmd::sort::run(&rest),
        "subseq" => cmd::subseq::run(&rest),
        "translate" => cmd::translate::run(&rest),
        "fq2fa" => cmd::fq2fa::run(&rest),
        "head" => cmd::head::run(&rest),
        "sample" => cmd::sample::run(&rest),
        "sliding" => cmd::sliding::run(&rest),
        "locate" => cmd::locate::run(&rest),
        "replace" => cmd::replace::run(&rest),
        "common" => cmd::common::run(&rest),
        "version" => {
            println!("{}", VERSION_STR);
            Ok(())
        }
        "help" => {
            print!("{}", root_help());
            Ok(())
        }
        other => Err(format!("unknown command: {}", other)),
    }
}

#[cfg(unix)]
fn reset_sigpipe() {
    extern "C" {
        fn signal(sig: i32, handler: usize) -> usize;
    }
    const SIGPIPE: i32 = 13;
    const SIG_DFL: usize = 0;
    // SAFETY: Restoring SIGPIPE to SIG_DFL matches stock Go seqkit and standard Unix CLI
    // semantics so downstream pipe closure (`| head`) exits cleanly with signal 13 (141)
    // and no spurious stderr error.
    unsafe {
        signal(SIGPIPE, SIG_DFL);
    }
}

fn main() -> ExitCode {
    #[cfg(unix)]
    reset_sigpipe();
    let args: Vec<String> = std::env::args().skip(1).collect();
    match dispatch(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("[ERRO] {}", e);
            ExitCode::FAILURE
        }
    }
}
