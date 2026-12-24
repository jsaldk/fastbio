use crate::{assemble, correct, filter, index, overlap, preprocess, simd};

const VERSION: &str = env!("CARGO_PKG_VERSION");

fn print_main_help() {
    println!(
        "Program: sga (sga-fast v{})\n\
         Version: 0.10.13 (clean-room MIT acceleration)\n\
         Usage: sga <command> [options]\n\n\
         Commands:\n\
           preprocess            filter and quality-trim reads\n\
           index                 build the BWT and FM-index for a set of reads\n\
           correct               correct sequencing errors in a set of reads\n\
           filter                remove reads from a data set\n\
           overlap               compute overlaps between reads\n\
           assemble              generate contigs from an assembly graph\n\n\
         sga-fast options:\n\
           --device=cpu|gpu|cuda compute backend (default: cpu)\n\
           --simd=auto|avx512|avx2|scalar  CPU SIMD dispatch override (default: auto)\n\
           --version             print version and exit\n\
           --help                display this help and exit",
        VERSION
    );
}

fn next_val(args: &[String], i: &mut usize, flag: &str) -> Result<String, String> {
    if let Some((_, v)) = args[*i].split_once('=') {
        return Ok(v.to_string());
    }
    *i += 1;
    if *i >= args.len() {
        return Err(format!("missing value for {}", flag));
    }
    Ok(args[*i].clone())
}

fn parse_global_flags(args: &[String]) -> Result<(String, Vec<String>), String> {
    let mut device = "cpu".to_string();
    let mut rest = Vec::with_capacity(args.len());
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "--device" || a.starts_with("--device=") {
            let v = next_val(args, &mut i, "--device")?;
            let vl = v.to_ascii_lowercase();
            if vl != "cpu" && vl != "gpu" && vl != "cuda" {
                return Err(format!("invalid --device '{}' (expected cpu, gpu, cuda)", v));
            }
            device = vl;
        } else if a == "--simd" || a.starts_with("--simd=") {
            let v = next_val(args, &mut i, "--simd")?;
            simd::set_mode_str(&v)?;
        } else {
            rest.push(args[i].clone());
        }
        i += 1;
    }
    Ok((device, rest))
}

pub fn run(raw_args: &[String]) -> Result<(), String> {
    let (device, args) = parse_global_flags(raw_args)?;
    if args.is_empty() {
        print_main_help();
        return Ok(());
    }
    match args[0].as_str() {
        "--help" | "-h" => {
            print_main_help();
            Ok(())
        }
        "--version" | "-V" => {
            println!("String Graph Assembler (sga) Version 0.10.13");
            println!("sga-fast v{} (clean-room MIT; simd={})", VERSION, simd::active_name());
            Ok(())
        }
        "preprocess" => run_preprocess(&args[1..]),
        "index" => run_index(&args[1..]),
        "correct" => run_correct(&args[1..]),
        "filter" => run_filter(&args[1..]),
        "overlap" => run_overlap(&args[1..], &device),
        "assemble" => run_assemble(&args[1..]),
        other => Err(format!(
            "unrecognized command '{}' (try --help)",
            other
        )),
    }
}

fn run_preprocess(args: &[String]) -> Result<(), String> {
    let mut opts = preprocess::PreprocessOpts::default();
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "--help" {
            println!("Usage: sga preprocess [OPTION] READS1 READS2 ...");
            return Ok(());
        } else if a == "-v" || a == "--verbose" {
            opts.verbose = true;
        } else if a == "-o" || a == "--out" || a.starts_with("--out=") {
            opts.out = Some(next_val(args, &mut i, "-o")?);
        } else if a == "-p" || a == "--pe-mode" || a.starts_with("--pe-mode=") {
            opts.pe_mode = next_val(args, &mut i, "-p")?.parse().map_err(|_| "invalid --pe-mode")?;
        } else if a == "--pe-orphans" || a.starts_with("--pe-orphans=") {
            opts.pe_orphans = Some(next_val(args, &mut i, "--pe-orphans")?);
        } else if a == "--phred64" {
            opts.phred64 = true;
        } else if a == "-q" || a == "--quality-trim" || a.starts_with("--quality-trim=") {
            opts.quality_trim = next_val(args, &mut i, "-q")?.parse().map_err(|_| "invalid -q")?;
        } else if a == "-f" || a == "--quality-filter" || a.starts_with("--quality-filter=") {
            opts.quality_filter = Some(next_val(args, &mut i, "-f")?.parse().map_err(|_| "invalid -f")?);
        } else if a == "-m" || a == "--min-length" || a.starts_with("--min-length=") {
            opts.min_length = next_val(args, &mut i, "-m")?.parse().map_err(|_| "invalid -m")?;
        } else if a == "-h" || a == "--hard-clip" || a.starts_with("--hard-clip=") {
            opts.hard_clip = Some(next_val(args, &mut i, "-h")?.parse().map_err(|_| "invalid -h")?);
        } else if a == "--permute-ambiguous" {
            opts.permute_ambiguous = true;
        } else if a == "-s" || a == "--sample" || a.starts_with("--sample=") {
            opts.sample = Some(next_val(args, &mut i, "-s")?.parse().map_err(|_| "invalid -s")?);
        } else if a == "--dust" {
            opts.dust = true;
        } else if a == "--dust-threshold" || a.starts_with("--dust-threshold=") {
            opts.dust_threshold = next_val(args, &mut i, "--dust-threshold")?.parse().map_err(|_| "invalid --dust-threshold")?;
        } else if a == "--suffix" || a.starts_with("--suffix=") {
            opts.suffix = Some(next_val(args, &mut i, "--suffix")?);
        } else if a == "--no-primer-check" {
            // accepted
        } else if a == "-r" || a == "--remove-adapter-fwd" || a.starts_with("--remove-adapter-fwd=")
            || a == "-c" || a == "--remove-adapter-rev" || a.starts_with("--remove-adapter-rev=")
        {
            let _ = next_val(args, &mut i, a)?;
        } else if !a.starts_with('-') {
            opts.inputs.push(args[i].clone());
        } else {
            return Err(format!("preprocess: unknown option '{}'", a));
        }
        i += 1;
    }
    preprocess::run(&opts)
}

fn run_index(args: &[String]) -> Result<(), String> {
    let mut opts = index::IndexOpts::default();
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "--help" {
            println!("Usage: sga index [OPTION] ... READSFILE");
            return Ok(());
        } else if a == "-v" || a == "--verbose" {
            opts.verbose = true;
        } else if a == "-a" || a == "--algorithm" || a.starts_with("--algorithm=") {
            opts.algorithm = next_val(args, &mut i, "-a")?;
        } else if a == "-t" || a == "--threads" || a.starts_with("--threads=") {
            opts.threads = next_val(args, &mut i, "-t")?.parse().map_err(|_| "invalid -t")?;
        } else if a == "-p" || a == "--prefix" || a.starts_with("--prefix=") {
            opts.prefix = Some(next_val(args, &mut i, "-p")?);
        } else if a == "-d" || a == "--disk" || a.starts_with("--disk=")
            || a == "-g" || a == "--gap-array" || a.starts_with("--gap-array=")
        {
            let _ = next_val(args, &mut i, a)?;
        } else if a == "--no-reverse" {
            opts.no_reverse = true;
        } else if a == "--no-forward" {
            opts.no_forward = true;
        } else if a == "-c" || a == "--check" {
            opts.check = true;
        } else if !a.starts_with('-') {
            opts.reads_file = args[i].clone();
        } else {
            return Err(format!("index: unknown option '{}'", a));
        }
        i += 1;
    }
    index::run(&opts)
}

fn run_correct(args: &[String]) -> Result<(), String> {
    let mut opts = correct::CorrectOpts::default();
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "--help" {
            println!("Usage: sga correct [OPTION] ... READSFILE");
            return Ok(());
        } else if a == "-v" || a == "--verbose" {
            opts.verbose = true;
        } else if a == "-p" || a == "--prefix" || a.starts_with("--prefix=") {
            opts.prefix = Some(next_val(args, &mut i, "-p")?);
        } else if a == "-o" || a == "--outfile" || a.starts_with("--outfile=") || a == "--out" || a.starts_with("--out=") {
            opts.outfile = Some(next_val(args, &mut i, "-o")?);
        } else if a == "-t" || a == "--threads" || a.starts_with("--threads=") {
            opts.threads = next_val(args, &mut i, "-t")?.parse().map_err(|_| "invalid -t")?;
        } else if a == "--discard" {
            opts.discard = true;
        } else if a == "--learn" {
            opts.learn = true;
        } else if a == "-a" || a == "--algorithm" || a.starts_with("--algorithm=") {
            opts.algorithm = next_val(args, &mut i, "-a")?;
        } else if a == "--metrics" || a.starts_with("--metrics=") {
            opts.metrics = Some(next_val(args, &mut i, "--metrics")?);
        } else if a == "-k" || a == "--kmer-size" || a.starts_with("--kmer-size=") {
            opts.k = next_val(args, &mut i, "-k")?.parse().map_err(|_| "invalid -k")?;
        } else if a == "-x" || a == "--kmer-threshold" || a.starts_with("--kmer-threshold=") {
            opts.kmer_threshold = next_val(args, &mut i, "-x")?.parse().map_err(|_| "invalid -x")?;
        } else if a == "-i" || a == "--kmer-rounds" || a.starts_with("--kmer-rounds=") {
            opts.kmer_rounds = next_val(args, &mut i, "-i")?.parse().map_err(|_| "invalid -i")?;
        } else if a == "-d" || a == "--sample-rate" || a.starts_with("--sample-rate=")
            || a == "-e" || a == "--error-rate" || a.starts_with("--error-rate=")
            || a == "-m" || a == "--min-overlap" || a.starts_with("--min-overlap=")
            || a == "-c" || a == "--conflict" || a.starts_with("--conflict=")
            || a == "-l" || a == "--seed-length" || a.starts_with("--seed-length=")
            || a == "-s" || a == "--seed-stride" || a.starts_with("--seed-stride=")
            || a == "-b" || a == "--branch-cutoff" || a.starts_with("--branch-cutoff=")
            || a == "-r" || a == "--rounds" || a.starts_with("--rounds=")
        {
            let _ = next_val(args, &mut i, a)?;
        } else if !a.starts_with('-') {
            opts.reads_file = args[i].clone();
        } else {
            return Err(format!("correct: unknown option '{}'", a));
        }
        i += 1;
    }
    correct::run(&opts)
}

fn run_filter(args: &[String]) -> Result<(), String> {
    let mut opts = filter::FilterOpts::default();
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "--help" {
            println!("Usage: sga filter [OPTION] ... READSFILE");
            return Ok(());
        } else if a == "-v" || a == "--verbose" {
            opts.verbose = true;
        } else if a == "-p" || a == "--prefix" || a.starts_with("--prefix=") {
            opts.prefix = Some(next_val(args, &mut i, "-p")?);
        } else if a == "-o" || a == "--outfile" || a.starts_with("--outfile=") || a == "--out" || a.starts_with("--out=") {
            opts.outfile = Some(next_val(args, &mut i, "-o")?);
        } else if a == "-t" || a == "--threads" || a.starts_with("--threads=") {
            opts.threads = next_val(args, &mut i, "-t")?.parse().map_err(|_| "invalid -t")?;
        } else if a == "-d" || a == "--sample-rate" || a.starts_with("--sample-rate=") {
            let _ = next_val(args, &mut i, a)?;
        } else if a == "--no-duplicate-check" {
            opts.no_duplicate_check = true;
        } else if a == "--substring-only" {
            opts.substring_only = true;
        } else if a == "--no-kmer-check" {
            opts.no_kmer_check = true;
        } else if a == "--homopolymer-check" {
            opts.homopolymer_check = true;
        } else if a == "--low-complexity-check" {
            opts.low_complexity_check = true;
        } else if a == "-k" || a == "--kmer-size" || a.starts_with("--kmer-size=") {
            opts.k = next_val(args, &mut i, "-k")?.parse().map_err(|_| "invalid -k")?;
        } else if a == "-x" || a == "--kmer-threshold" || a.starts_with("--kmer-threshold=") {
            opts.kmer_threshold = next_val(args, &mut i, "-x")?.parse().map_err(|_| "invalid -x")?;
        } else if !a.starts_with('-') {
            opts.reads_file = args[i].clone();
        } else {
            return Err(format!("filter: unknown option '{}'", a));
        }
        i += 1;
    }
    filter::run(&opts)
}

fn run_overlap(args: &[String], device: &str) -> Result<(), String> {
    let mut opts = overlap::OverlapOpts::default();
    opts.device = device.to_string();
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "--help" {
            println!("Usage: sga overlap [OPTION] ... READSFILE");
            return Ok(());
        } else if a == "-v" || a == "--verbose" {
            opts.verbose = true;
        } else if a == "-t" || a == "--threads" || a.starts_with("--threads=") {
            opts.threads = next_val(args, &mut i, "-t")?.parse().map_err(|_| "invalid -t")?;
        } else if a == "-e" || a == "--error-rate" || a.starts_with("--error-rate=") {
            opts.error_rate = next_val(args, &mut i, "-e")?.parse().map_err(|_| "invalid -e")?;
        } else if a == "-m" || a == "--min-overlap" || a.starts_with("--min-overlap=") {
            opts.min_overlap = next_val(args, &mut i, "-m")?.parse().map_err(|_| "invalid -m")?;
        } else if a == "-x" || a == "--exhaustive" {
            opts.exhaustive = true;
        } else if a == "--exact" {
            opts.exact = true;
        } else if a == "-f" || a == "--target-file" || a.starts_with("--target-file=")
            || a == "-l" || a == "--seed-length" || a.starts_with("--seed-length=")
            || a == "-s" || a == "--seed-stride" || a.starts_with("--seed-stride=")
            || a == "-d" || a == "--sample-rate" || a.starts_with("--sample-rate=")
        {
            let _ = next_val(args, &mut i, a)?;
        } else if !a.starts_with('-') {
            opts.reads_file = args[i].clone();
        } else {
            return Err(format!("overlap: unknown option '{}'", a));
        }
        i += 1;
    }
    overlap::run(&opts)
}

fn run_assemble(args: &[String]) -> Result<(), String> {
    let mut opts = assemble::AssembleOpts::default();
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "--help" {
            println!("Usage: sga assemble [OPTION] ... ASQGFILE");
            return Ok(());
        } else if a == "-v" || a == "--verbose" {
            opts.verbose = true;
        } else if a == "-o" || a == "--out-prefix" || a.starts_with("--out-prefix=") || a == "--out" || a.starts_with("--out=") {
            opts.out_prefix = next_val(args, &mut i, "-o")?;
        } else if a == "-m" || a == "--min-overlap" || a.starts_with("--min-overlap=") {
            opts.min_overlap = Some(next_val(args, &mut i, "-m")?.parse().map_err(|_| "invalid -m")?);
        } else if a == "-t" || a == "--threads" || a.starts_with("--threads=") {
            opts.threads = next_val(args, &mut i, "-t")?.parse().map_err(|_| "invalid -t")?;
        } else if a == "--transitive-reduction" {
            opts.transitive_reduction = true;
        } else if a == "--max-edges" || a.starts_with("--max-edges=") {
            opts.max_edges = next_val(args, &mut i, "--max-edges")?.parse().map_err(|_| "invalid --max-edges")?;
        } else if a == "-b" || a == "--bubble" || a.starts_with("--bubble=") {
            opts.bubble_rounds = next_val(args, &mut i, "-b")?.parse().map_err(|_| "invalid -b")?;
        } else if a == "-d" || a == "--max-divergence" || a.starts_with("--max-divergence=") {
            opts.max_divergence = next_val(args, &mut i, "-d")?.parse().map_err(|_| "invalid -d")?;
        } else if a == "-x" || a == "--cut-terminal" || a.starts_with("--cut-terminal=") {
            opts.cut_terminal = next_val(args, &mut i, "-x")?.parse().map_err(|_| "invalid -x")?;
        } else if a == "-l" || a == "--min-branch-length" || a.starts_with("--min-branch-length=") {
            opts.min_branch_length = next_val(args, &mut i, "-l")?.parse().map_err(|_| "invalid -l")?;
        } else if a == "-g" || a == "--max-gap-divergence" || a.starts_with("--max-gap-divergence=")
            || a == "--max-indel" || a.starts_with("--max-indel=")
            || a == "-r" || a == "--resolve-small" || a.starts_with("--resolve-small=")
        {
            let _ = next_val(args, &mut i, a)?;
        } else if !a.starts_with('-') {
            opts.asqg_file = args[i].clone();
        } else {
            return Err(format!("assemble: unknown option '{}'", a));
        }
        i += 1;
    }
    assemble::run(&opts)
}
