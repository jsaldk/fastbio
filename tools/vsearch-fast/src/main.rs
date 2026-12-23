mod align;
mod cli;
mod cluster;
mod derep;
mod dust;
mod fastq;
mod index;
mod io;
mod search;
mod simd;

use cli::{parse_args, print_help, Mode, VERSION_STR};
use cluster::ClusterOrder;
use std::process;

fn configure_threads(threads: usize) -> Result<(), String> {
    let n = if threads > 0 {
        threads
    } else {
        std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(1)
    };
    rayon::ThreadPoolBuilder::new()
        .num_threads(n)
        .build_global()
        .map_err(|e| format!("Failed to initialize thread pool: {}", e))
}

fn run() -> Result<(), String> {
    let opts = parse_args()?;
    let mode = opts
        .mode
        .clone()
        .ok_or_else(|| "No command specified".to_string())?;

    match mode {
        Mode::Help => {
            print_help();
            return Ok(());
        }
        Mode::Version => {
            println!("{}", VERSION_STR);
            return Ok(());
        }
        _ => {}
    }

    configure_threads(opts.threads)?;

    match mode {
        Mode::DerepFulllength(p) => derep::run_derep_fulllength(&p, &opts),
        Mode::DerepPrefix(p) => derep::run_derep_prefix(&p, &opts),
        Mode::FastxUniques(p) => derep::run_fastx_uniques(&p, &opts),
        Mode::Rereplicate(p) => derep::run_rereplicate(&p, &opts),
        Mode::SortByLength(p) => derep::run_sort(&p, false, &opts),
        Mode::SortBySize(p) => derep::run_sort(&p, true, &opts),
        Mode::FastqFilter(p) => fastq::run_fastq_filter(&p, false, &opts),
        Mode::FastxFilter(p) => fastq::run_fastq_filter(&p, true, &opts),
        Mode::FastqMergePairs(p) => fastq::run_fastq_mergepairs(&p, &opts),
        Mode::FastqStats(p) => fastq::run_fastq_stats(&p, &opts),
        Mode::FastxRevcomp(p) => fastq::run_fastx_revcomp(&p, &opts),
        Mode::FastxSubsample(p) => fastq::run_fastx_subsample(&p, &opts),
        Mode::SearchExact(p) => search::run_search_exact(&p, &opts),
        Mode::UsearchGlobal(p) => search::run_usearch_global(&p, &opts),
        Mode::ClusterFast(p) => cluster::run_cluster(&p, ClusterOrder::Fast, &opts),
        Mode::ClusterSize(p) => cluster::run_cluster(&p, ClusterOrder::Size, &opts),
        Mode::ClusterSmallmem(p) => cluster::run_cluster(&p, ClusterOrder::Smallmem, &opts),
        Mode::Help | Mode::Version => Ok(()),
    }
}

fn main() {
    if let Err(e) = run() {
        eprintln!("Fatal error: {}", e);
        process::exit(1);
    }
}
