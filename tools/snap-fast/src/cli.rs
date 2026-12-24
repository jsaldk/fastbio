use crate::simd::{DeviceMode, SimdMode};
use std::path::PathBuf;

pub const VERSION: &str = "0.3.0";

pub enum Command {
    Index(IndexArgs),
    Single(AlignArgs),
    Paired(AlignArgs),
    Help,
    Version,
}

pub struct IndexArgs {
    pub fasta: PathBuf,
    pub out_dir: PathBuf,
    pub seed_size: usize,
    pub slack: f64,
    pub threads: usize,
    pub padding: usize,
    pub term_chars: String,
    pub break_on_space: bool,
    pub simd: SimdMode,
    pub device: DeviceMode,
}

pub struct AlignArgs {
    pub index_dir: PathBuf,
    pub inputs: Vec<PathBuf>,
    pub output: Option<PathBuf>,
    pub max_dist: u32,
    pub num_seeds: Option<usize>,
    pub seed_coverage: f64,
    pub max_hits: usize,
    pub min_seed_matches: usize,
    pub threads: usize,
    pub min_read_len: usize,
    pub use_eq_x: bool,
    pub filter_aligned: bool,
    pub filter_single: bool,
    pub filter_unaligned: bool,
    pub first_match: bool,
    pub min_spacing: usize,
    pub max_spacing: usize,
    pub force_spacing: bool,
    pub max_hits_paired: usize,
    pub read_group: Option<String>,
    pub simd: SimdMode,
    pub device: DeviceMode,
}

fn default_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
}

fn parse_simd(val: &str) -> Result<SimdMode, String> {
    match val.to_ascii_lowercase().as_str() {
        "auto" => Ok(SimdMode::Auto),
        "scalar" => Ok(SimdMode::Scalar),
        "avx2" => Ok(SimdMode::Avx2),
        "avx512" | "avx-512" => Ok(SimdMode::Avx512),
        _ => Err(format!("invalid --simd value '{val}' (expected auto, avx512, avx2, scalar)")),
    }
}

fn parse_device(val: &str) -> Result<DeviceMode, String> {
    match val.to_ascii_lowercase().as_str() {
        "cpu" => Ok(DeviceMode::Cpu),
        "gpu" | "cuda" => Ok(DeviceMode::Gpu),
        _ => Err(format!("invalid --device value '{val}' (expected cpu, gpu, cuda)")),
    }
}

pub fn print_top_usage() {
    eprintln!(
        "Welcome to snap-fast version {VERSION} (SNAP 1.0beta.17 compatible).\n\n\
         Usage: snap <command> [<options>]\n\
         Commands:\n\
         \x20  index    build a genome index\n\
         \x20  single   align single-end reads\n\
         \x20  paired   align paired-end reads\n\
         Type a command without arguments to see its help."
    );
}

pub fn print_index_usage() {
    eprintln!(
        "Usage: snap index <input.fa> <output-dir> [<options>]\n\
         Options:\n\
         \x20 -s <int>         Seed size (default: 20)\n\
         \x20 -h <float>       Hash table slack (default: 0.3)\n\
         \x20 -t <int>         Number of threads (default: cores)\n\
         \x20 -B<chars>        Chromosome name terminator characters\n\
         \x20 -bSpace          Treat space as chromosome name terminator\n\
         \x20 -p <int>         Padding Ns between chromosomes (default: 500)\n\
         \x20 --simd <mode>    auto, avx512, avx2, scalar (default: auto)\n\
         \x20 --device <dev>   cpu, gpu, cuda (default: cpu)"
    );
}

pub fn print_align_usage(paired: bool) {
    if paired {
        eprintln!("Usage: snap paired <index-dir> <r1.fq> <r2.fq> [-o <out.sam>] [<options>]");
    } else {
        eprintln!("Usage: snap single <index-dir> <reads.fq> [-o <out.sam>] [<options>]");
    }
    eprintln!(
        "Options:\n\
         \x20 -o <file>        Output SAM file (default: stdout)\n\
         \x20 -d <int>         Maximum edit distance per read (default: 14)\n\
         \x20 -n <int>         Number of seeds per read\n\
         \x20 -sc <float>      Seed coverage (readSize/seedSize)\n\
         \x20 -h <int>         Max hits per seed (default: 300)\n\
         \x20 -ms <int>        Min seed matches per location (default: 1)\n\
         \x20 -t <int>         Number of threads (default: cores)\n\
         \x20 -mrl <int>       Min read length to align (default: 50)\n\
         \x20 -M               Use M in CIGAR (default)\n\
         \x20 -=               Use = and X in CIGAR\n\
         \x20 -F <flags>       Filter output (a=aligned, s=single, u=unaligned)\n\
         \x20 -f               Stop on first match within max edit distance\n\
         \x20 -s <min> <max>   Paired-end spacing range (default: 50 1000)\n\
         \x20 -fs              Force paired spacing within [min, max]\n\
         \x20 -H <int>         Max hits for intersecting paired aligner (default: 2000)\n\
         \x20 -R <rg>          Read group header/tag\n\
         \x20 --simd <mode>    auto, avx512, avx2, scalar (default: auto)\n\
         \x20 --device <dev>   cpu, gpu, cuda (default: cpu)"
    );
}

pub fn parse_args(args: &[String]) -> Result<Command, String> {
    if args.len() < 2 {
        return Ok(Command::Help);
    }
    match args[1].as_str() {
        "-h" | "--help" | "help" => Ok(Command::Help),
        "-v" | "--version" | "version" => Ok(Command::Version),
        "index" => parse_index(&args[2..]).map(Command::Index),
        "single" => parse_align(&args[2..], false).map(Command::Single),
        "paired" => parse_align(&args[2..], true).map(Command::Paired),
        other => Err(format!("unknown command '{other}' (expected index, single, paired)")),
    }
}

fn parse_index(args: &[String]) -> Result<IndexArgs, String> {
    if args.is_empty() {
        return Err("missing arguments for snap index".to_string());
    }
    let mut pos = Vec::new();
    let mut seed_size = 20usize;
    let mut slack = 0.3f64;
    let mut threads = default_threads();
    let mut padding = 500usize;
    let mut term_chars = String::new();
    let mut break_on_space = false;
    let mut simd = SimdMode::Auto;
    let mut device = DeviceMode::Cpu;

    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "--simd" {
            i += 1;
            simd = parse_simd(args.get(i).ok_or("missing value for --simd")?)?;
        } else if a == "--device" {
            i += 1;
            device = parse_device(args.get(i).ok_or("missing value for --device")?)?;
        } else if a == "-s" {
            i += 1;
            seed_size = args.get(i).ok_or("missing value for -s")?.parse().map_err(|_| "invalid -s")?;
        } else if a == "-h" {
            i += 1;
            slack = args.get(i).ok_or("missing value for -h")?.parse().map_err(|_| "invalid -h")?;
        } else if a == "-t" {
            i += 1;
            threads = args.get(i).ok_or("missing value for -t")?.parse().map_err(|_| "invalid -t")?;
        } else if let Some(rest) = a.strip_prefix("-t") {
            threads = rest.parse().map_err(|_| format!("invalid {a}"))?;
        } else if a == "-p" {
            i += 1;
            padding = args.get(i).ok_or("missing value for -p")?.parse().map_err(|_| "invalid -p")?;
        } else if let Some(rest) = a.strip_prefix("-p") {
            padding = rest.parse().map_err(|_| format!("invalid {a}"))?;
        } else if let Some(rest) = a.strip_prefix("-B") {
            term_chars = rest.to_string();
        } else if a == "-bSpace" {
            break_on_space = true;
        } else if a == "-H" {
            i += 1; // histogram file ignored cleanly
        } else if a == "-O" || a.starts_with("-O") || a == "-exact" || a == "-large" || a == "-hg19" {
            // Accepted upstream no-ops
        } else if a == "-keysize" || a == "-locationSize" {
            i += 1;
        } else if a.starts_with('-') {
            return Err(format!("unknown index option '{a}'"));
        } else {
            pos.push(PathBuf::from(a));
        }
        i += 1;
    }

    if pos.len() < 2 {
        return Err("snap index requires <input.fa> <output-dir>".to_string());
    }
    if !(8..=32).contains(&seed_size) {
        return Err(format!("seed size -s {seed_size} must be in 8..=32"));
    }
    if threads == 0 { threads = 1; }

    Ok(IndexArgs {
        fasta: pos[0].clone(),
        out_dir: pos[1].clone(),
        seed_size,
        slack,
        threads,
        padding,
        term_chars,
        break_on_space,
        simd,
        device,
    })
}

fn parse_align(args: &[String], paired: bool) -> Result<AlignArgs, String> {
    if args.is_empty() {
        return Err(format!("missing arguments for snap {}", if paired { "paired" } else { "single" }));
    }
    let mut pos = Vec::new();
    let mut output = None;
    let mut max_dist = 14u32;
    let mut num_seeds = None;
    let mut seed_coverage = 0.0f64;
    let mut max_hits = 300usize;
    let mut min_seed_matches = 1usize;
    let mut threads = default_threads();
    let mut min_read_len = 50usize;
    let mut use_eq_x = false;
    let mut filter_aligned = false;
    let mut filter_single = false;
    let mut filter_unaligned = false;
    let mut first_match = false;
    let mut min_spacing = 50usize;
    let mut max_spacing = 1000usize;
    let mut force_spacing = false;
    let mut max_hits_paired = 2000usize;
    let mut read_group = None;
    let mut simd = SimdMode::Auto;
    let mut device = DeviceMode::Cpu;

    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "--simd" => {
                i += 1;
                simd = parse_simd(args.get(i).ok_or("missing value for --simd")?)?;
            }
            "--device" => {
                i += 1;
                device = parse_device(args.get(i).ok_or("missing value for --device")?)?;
            }
            "-o" | "-sam" => {
                i += 1;
                output = Some(PathBuf::from(args.get(i).ok_or("missing value for -o")?));
            }
            "-d" => {
                i += 1;
                max_dist = args.get(i).ok_or("missing value for -d")?.parse().map_err(|_| "invalid -d")?;
            }
            "-n" => {
                i += 1;
                num_seeds = Some(args.get(i).ok_or("missing value for -n")?.parse().map_err(|_| "invalid -n")?);
            }
            "-sc" => {
                i += 1;
                seed_coverage = args.get(i).ok_or("missing value for -sc")?.parse().map_err(|_| "invalid -sc")?;
            }
            "-h" => {
                i += 1;
                max_hits = args.get(i).ok_or("missing value for -h")?.parse().map_err(|_| "invalid -h")?;
            }
            "-ms" => {
                i += 1;
                min_seed_matches = args.get(i).ok_or("missing value for -ms")?.parse().map_err(|_| "invalid -ms")?;
            }
            "-t" => {
                i += 1;
                threads = args.get(i).ok_or("missing value for -t")?.parse().map_err(|_| "invalid -t")?;
            }
            "-mrl" => {
                i += 1;
                min_read_len = args.get(i).ok_or("missing value for -mrl")?.parse().map_err(|_| "invalid -mrl")?;
            }
            "-M" => use_eq_x = false,
            "-=" => use_eq_x = true,
            "-f" => first_match = true,
            "-fs" => force_spacing = true,
            "-F" => {
                i += 1;
                let flags = args.get(i).ok_or("missing value for -F")?;
                for ch in flags.chars() {
                    match ch {
                        'a' => filter_aligned = true,
                        's' => filter_single = true,
                        'u' => filter_unaligned = true,
                        'b' => {}
                        _ => return Err(format!("invalid -F flag '{ch}'")),
                    }
                }
            }
            "-s" if paired => {
                i += 1;
                min_spacing = args.get(i).ok_or("missing min spacing for -s")?.parse().map_err(|_| "invalid -s min")?;
                i += 1;
                max_spacing = args.get(i).ok_or("missing max spacing for -s")?.parse().map_err(|_| "invalid -s max")?;
            }
            "-H" => {
                i += 1;
                max_hits_paired = args.get(i).ok_or("missing value for -H")?.parse().map_err(|_| "invalid -H")?;
            }
            "-R" => {
                i += 1;
                read_group = Some(args.get(i).ok_or("missing value for -R")?.clone());
            }
            // Upstream compatibility flags accepted as no-ops
            "-b" | "--b" | "-P" | "-x" | "-I" | "-so" | "-map" | "-pre" | "-nu" | "-no" | "-nt"
            | "-pc" | "-hdp" | "-ku" | "-fastq" | "-compressedFastq" | "-pairedFastq"
            | "-pairedCompressedFastq" | "-pairedInterleavedFastq" | "-pairedCompressedInterleavedFastq" => {}
            "-c" | "-a" | "-sm" | "-S" | "-G" | "-xf" | "-om" | "-omax" | "-mcp" => {
                i += 1;
            }
            other if other.starts_with("-C") => {}
            other if other.starts_with('-') => {
                return Err(format!("unknown option '{other}'"));
            }
            other => {
                pos.push(PathBuf::from(other));
            }
        }
        i += 1;
    }

    let min_pos = if paired { 3 } else { 2 };
    if pos.len() < min_pos {
        return Err(if paired {
            "snap paired requires <index-dir> <r1.fq> <r2.fq>".to_string()
        } else {
            "snap single requires <index-dir> <reads.fq>".to_string()
        });
    }
    if threads == 0 { threads = 1; }
    if max_hits == 0 { max_hits = 1; }

    Ok(AlignArgs {
        index_dir: pos[0].clone(),
        inputs: pos[1..].to_vec(),
        output,
        max_dist,
        num_seeds,
        seed_coverage,
        max_hits,
        min_seed_matches,
        threads,
        min_read_len,
        use_eq_x,
        filter_aligned,
        filter_single,
        filter_unaligned,
        first_match,
        min_spacing,
        max_spacing,
        force_spacing,
        max_hits_paired,
        read_group,
        simd,
        device,
    })
}
