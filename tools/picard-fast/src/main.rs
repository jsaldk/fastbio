mod bai;
mod bam;
mod bgzf;
mod cli;
mod cmd;
mod io_util;
mod metrics;
mod sam;
mod simd;
mod sort_util;

use std::env;
use std::io;
use std::process;

use cli::is_jvm_flag;

const VERSION: &str = "0.1.0";
const PICARD_COMPAT_VERSION: &str = "2.23.4";

fn print_usage() {
    println!(
        "picard-fast {} (Picard {} compatible, SIMD backend: {})\n\n\
         USAGE:\n\
           picard-fast <Command> [KEY=VALUE | --KEY VALUE ...]\n\n\
         SUPPORTED COMMANDS:\n\
           MarkDuplicates                  Identify and mark/remove duplicate reads\n\
           SortSam                         Sort SAM/BAM by coordinate, queryname, duplicate, or unsorted\n\
           AddOrReplaceReadGroups          Replace @RG header and RG:Z tags on all reads\n\
           BuildBamIndex                   Generate a binary .bai index for a coordinate-sorted BAM\n\
           CollectInsertSizeMetrics        Compute insert size statistics and histogram\n\
           CollectAlignmentSummaryMetrics  Compute alignment summary metrics and read-length histogram\n\
           FixMateInformation              Synchronize mate fields, TLEN, MC and MQ tags\n\
           MergeSamFiles                   Merge multiple SAM/BAM files with header merging\n\
           SamToFastq                      Extract paired/unpaired reads to FASTQ (.fq / .fq.gz)\n\n\
         GLOBAL OPTIONS:\n\
           THREADS=<n> | --THREADS <n> | -@ <n>   Worker threads for parallel BGZF & sorting\n\
           COMPRESSION_LEVEL=<0..9>               BGZF compression level (default: 5)\n\
           CREATE_INDEX=<true|false>              Build .bai index alongside coordinate BAM\n\
           MAX_RECORDS_IN_RAM=<n>                 Records buffered before external sort spill (default: 500000)\n\
           TMP_DIR=<dir>                          Temporary directory for sort spill files\n\
           VALIDATION_STRINGENCY=<STRICT|LENIENT|SILENT>\n\
           VERBOSITY=<ERROR|WARNING|INFO|DEBUG>   QUIET=<true|false>\n\
           --version                              Show version information\n\
           -h | --help                            Show this help message",
        VERSION,
        PICARD_COMPAT_VERSION,
        simd::backend_name()
    );
}

fn dispatch(args: &[String]) -> io::Result<()> {
    // Skip leading harmless JVM flags (e.g. -Xmx8g -jar picard.jar MarkDuplicates ...)
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        if is_jvm_flag(a) {
            i += 1;
            continue;
        }
        if a == "-jar" {
            i += 2;
            continue;
        }
        break;
    }

    if i >= args.len() {
        print_usage();
        return Ok(());
    }

    let sub = &args[i];
    if sub == "-h" || sub == "--help" || sub == "help" {
        print_usage();
        return Ok(());
    }
    if sub == "--version" || sub == "-version" || sub == "-V" {
        println!(
            "picard-fast {} (Picard {} compatible, SIMD: {})",
            VERSION,
            PICARD_COMPAT_VERSION,
            simd::backend_name()
        );
        return Ok(());
    }

    let rest = &args[i + 1..];
    if rest.iter().any(|a| a == "--version" || a == "-version") {
        println!("{}", PICARD_COMPAT_VERSION);
        return Ok(());
    }

    match sub.to_ascii_lowercase().as_str() {
        "markduplicates" => cmd::mark_duplicates::run(rest),
        "sortsam" => cmd::sort_sam::run(rest),
        "addorreplacereadgroups" => cmd::add_or_replace_read_groups::run(rest),
        "buildbamindex" => cmd::build_bam_index::run(rest),
        "collectinsertsizemetrics" => cmd::collect_insert_size_metrics::run(rest),
        "collectalignmentsummarymetrics" => cmd::collect_alignment_summary_metrics::run(rest),
        "fixmateinformation" => cmd::fix_mate_information::run(rest),
        "mergesamfiles" => cmd::merge_sam_files::run(rest),
        "samtofastq" => cmd::sam_to_fastq::run(rest),
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("unsupported command: '{}'", sub),
        )),
    }
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if let Err(e) = dispatch(&args) {
        eprintln!("picard-fast error: {}", e);
        process::exit(1);
    }
}
