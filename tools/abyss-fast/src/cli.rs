use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::PathBuf;

use crate::dbg::{assemble, AssembleStats};
use crate::gpu::GpuCtx;
use crate::seqio::{load_reads, ReadSet};
use crate::simd;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceMode {
    Cpu,
    Gpu,
    Auto,
}

#[derive(Clone, Debug)]
pub struct Config {
    pub k: usize,
    pub out_path: Option<PathBuf>,
    pub coverage: Option<f64>,
    pub erode: Option<u32>,
    pub erode_strand: Option<u32>,
    pub trim_length: Option<usize>,
    pub trim_quality: Option<u8>,
    pub mask_quality: Option<u8>,
    pub quality_offset: u8,
    pub bubbles: Option<usize>,
    pub no_bubbles: bool,
    pub min_align: Option<usize>,
    pub seed_length: Option<usize>,
    pub snp_path: Option<PathBuf>,
    pub cov_hist_path: Option<PathBuf>,
    pub graph_path: Option<PathBuf>,
    pub chastity: bool,
    pub trim_masked: bool,
    pub strand_specific: bool,
    pub mask_cov: bool,
    pub verbose: bool,
    pub device: DeviceMode,
    pub simd_mode: String,
    pub threads: usize,
    pub inputs: Vec<PathBuf>,
}

impl Default for Config {
    fn default() -> Self {
        let auto_threads = std::thread::available_parallelism()
            .map(|n| n.get().min(16))
            .unwrap_or(1);
        Self {
            k: 0,
            out_path: None,
            coverage: None,
            erode: None,
            erode_strand: None,
            trim_length: None,
            trim_quality: None,
            mask_quality: None,
            quality_offset: 33,
            bubbles: None,
            no_bubbles: false,
            min_align: None,
            seed_length: None,
            snp_path: None,
            cov_hist_path: None,
            graph_path: None,
            chastity: true,
            trim_masked: true,
            strand_specific: false,
            mask_cov: false,
            verbose: false,
            device: DeviceMode::Cpu,
            simd_mode: "auto".to_string(),
            threads: auto_threads,
            inputs: Vec::new(),
        }
    }
}

fn print_version() {
    println!("ABYSS (abyss-fast) 0.2.0");
    println!("Clean-room MIT accelerated drop-in compatible with ABySS 1.5.2.");
}

fn print_help() {
    println!(
        "Usage: ABYSS -k<kmer> -o<output.fa> [OPTION]... FILE...\n\
         Assemble short reads into unitigs using a canonical de Bruijn graph.\n\n\
         Options:\n\
         \x20 -k, --kmer=N            k-mer size (odd 13..=31 supported)\n\
         \x20 -o, --out=FILE          write contigs to FILE ('-' for stdout)\n\
         \x20 -c, --coverage=FLOAT    remove contigs with mean k-mer coverage < FLOAT\n\
         \x20 -e, --erode=N           erode blunt tips with coverage < N\n\
         \x20 -E, --erode-strand=N    erode blunt tips with either-strand coverage < N\n\
         \x20 -t, --trim-length=N     maximum length of dangling tips to trim [k]\n\
         \x20 -q, --trim-quality=N    trim low-quality bases from read ends\n\
         \x20 -Q, --mask-quality=N    mask low-quality bases as 'N'\n\
         \x20     --standard-quality  Phred+33 quality encoding [default]\n\
         \x20     --illumina-quality  Phred+64 quality encoding\n\
         \x20 -b, --bubbles=N         pop bubbles shorter than N bp [3*k]\n\
         \x20 -b0, --no-bubbles       do not pop bubbles\n\
         \x20 -m, --min-align=N       minimum alignment length / mask-cov compatibility\n\
         \x20     --mask-cov          compatibility flag\n\
         \x20 -s, --seed-length=N     minimum seed/unitig length\n\
         \x20     --snp=FILE          compatibility SNP output path\n\
         \x20     --coverage-hist=F   write k-mer coverage histogram to F\n\
         \x20     --chastity          discard unchaste Illumina reads [default]\n\
         \x20     --no-chastity       do not discard unchaste reads\n\
         \x20     --trim-masked       trim masked bases from ends [default]\n\
         \x20     --no-trim-masked    do not trim masked bases from ends\n\
         \x20     --SS / --no-SS      strand-specific mode flag\n\
         \x20 -v, --verbose           display verbose output\n\
         \x20     --version           output version information and exit\n\
         \x20 -h, --help              display this help and exit\n\n\
         FastBio options:\n\
         \x20     --device cpu|gpu|auto   execution backend [cpu]\n\
         \x20     --gpu 0|1               shorthand for --device cpu|gpu\n\
         \x20     --simd auto|avx512|avx2|scalar  SIMD kernel dispatch [auto]\n\
         \x20 -j, --threads N             worker threads [auto, max 16]"
    );
}

fn next_val<'a>(
    args: &'a [String],
    i: &mut usize,
    attached: Option<&'a str>,
    flag: &str,
) -> Result<&'a str, String> {
    if let Some(v) = attached {
        if !v.is_empty() {
            return Ok(v);
        }
    }
    *i += 1;
    if *i >= args.len() {
        return Err(format!("option {} requires a value", flag));
    }
    Ok(args[*i].as_str())
}

pub fn parse_args(raw: &[String]) -> Result<Option<Config>, String> {
    let mut cfg = Config::default();
    let mut i = 0usize;
    let mut positional_only = false;

    while i < raw.len() {
        let a = &raw[i];
        if positional_only {
            cfg.inputs.push(PathBuf::from(a));
            i += 1;
            continue;
        }
        if a == "--" {
            positional_only = true;
            i += 1;
            continue;
        }
        if a == "--help" || a == "-h" {
            print_help();
            return Ok(None);
        }
        if a == "--version" {
            print_version();
            return Ok(None);
        }
        if a == "--program" {
            let p = next_val(raw, &mut i, None, "--program")?;
            if p != "ABYSS" && p != "abyss-fast" {
                return Err(format!("unsupported --program value: {}", p));
            }
            i += 1;
            continue;
        }
        if a == "--chastity" {
            cfg.chastity = true;
        } else if a == "--no-chastity" {
            cfg.chastity = false;
        } else if a == "--trim-masked" {
            cfg.trim_masked = true;
        } else if a == "--no-trim-masked" {
            cfg.trim_masked = false;
        } else if a == "--standard-quality" {
            cfg.quality_offset = 33;
        } else if a == "--illumina-quality" {
            cfg.quality_offset = 64;
        } else if a == "--SS" {
            cfg.strand_specific = true;
        } else if a == "--no-SS" {
            cfg.strand_specific = false;
        } else if a == "--mask-cov" {
            cfg.mask_cov = true;
        } else if a == "--no-bubbles" || a == "-b0" {
            cfg.no_bubbles = true;
            cfg.bubbles = Some(0);
        } else if a == "-v" || a == "--verbose" {
            cfg.verbose = true;
        } else if let Some(rest) = a.strip_prefix("--kmer=") {
            cfg.k = rest.parse::<usize>().map_err(|_| format!("invalid -k/--kmer: {}", rest))?;
        } else if a == "--kmer" || a == "-k" || (a.starts_with("-k") && a.len() > 2) {
            let attached = if a.starts_with("-k") && a != "-k" { Some(&a[2..]) } else { None };
            let v = next_val(raw, &mut i, attached, "-k")?;
            cfg.k = v.parse::<usize>().map_err(|_| format!("invalid -k/--kmer: {}", v))?;
        } else if let Some(rest) = a.strip_prefix("--out=") {
            cfg.out_path = if rest == "-" { None } else { Some(PathBuf::from(rest)) };
        } else if a == "--out" || a == "-o" || (a.starts_with("-o") && a.len() > 2) {
            let attached = if a.starts_with("-o") && a != "-o" { Some(&a[2..]) } else { None };
            let v = next_val(raw, &mut i, attached, "-o")?;
            cfg.out_path = if v == "-" { None } else { Some(PathBuf::from(v)) };
        } else if let Some(rest) = a.strip_prefix("--coverage=") {
            cfg.coverage = Some(rest.parse::<f64>().map_err(|_| format!("invalid -c/--coverage: {}", rest))?);
        } else if a == "--coverage" || a == "-c" || (a.starts_with("-c") && a.len() > 2) {
            let attached = if a.starts_with("-c") && a != "-c" { Some(&a[2..]) } else { None };
            let v = next_val(raw, &mut i, attached, "-c")?;
            cfg.coverage = Some(v.parse::<f64>().map_err(|_| format!("invalid -c/--coverage: {}", v))?);
        } else if let Some(rest) = a.strip_prefix("--erode=") {
            cfg.erode = Some(rest.parse::<u32>().map_err(|_| format!("invalid -e/--erode: {}", rest))?);
        } else if a == "--erode" || a == "-e" || (a.starts_with("-e") && a.len() > 2) {
            let attached = if a.starts_with("-e") && a != "-e" { Some(&a[2..]) } else { None };
            let v = next_val(raw, &mut i, attached, "-e")?;
            cfg.erode = Some(v.parse::<u32>().map_err(|_| format!("invalid -e/--erode: {}", v))?);
        } else if let Some(rest) = a.strip_prefix("--erode-strand=") {
            cfg.erode_strand = Some(rest.parse::<u32>().map_err(|_| format!("invalid -E/--erode-strand: {}", rest))?);
        } else if a == "--erode-strand" || a == "-E" || (a.starts_with("-E") && a.len() > 2) {
            let attached = if a.starts_with("-E") && a != "-E" { Some(&a[2..]) } else { None };
            let v = next_val(raw, &mut i, attached, "-E")?;
            cfg.erode_strand = Some(v.parse::<u32>().map_err(|_| format!("invalid -E/--erode-strand: {}", v))?);
        } else if let Some(rest) = a.strip_prefix("--trim-length=") {
            cfg.trim_length = Some(rest.parse::<usize>().map_err(|_| format!("invalid -t/--trim-length: {}", rest))?);
        } else if a == "--trim-length" || a == "-t" || (a.starts_with("-t") && a.len() > 2) {
            let attached = if a.starts_with("-t") && a != "-t" { Some(&a[2..]) } else { None };
            let v = next_val(raw, &mut i, attached, "-t")?;
            cfg.trim_length = Some(v.parse::<usize>().map_err(|_| format!("invalid -t/--trim-length: {}", v))?);
        } else if let Some(rest) = a.strip_prefix("--trim-quality=") {
            cfg.trim_quality = Some(rest.parse::<u8>().map_err(|_| format!("invalid -q/--trim-quality: {}", rest))?);
        } else if a == "--trim-quality" || a == "-q" || (a.starts_with("-q") && a.len() > 2) {
            let attached = if a.starts_with("-q") && a != "-q" { Some(&a[2..]) } else { None };
            let v = next_val(raw, &mut i, attached, "-q")?;
            cfg.trim_quality = Some(v.parse::<u8>().map_err(|_| format!("invalid -q/--trim-quality: {}", v))?);
        } else if let Some(rest) = a.strip_prefix("--mask-quality=") {
            cfg.mask_quality = Some(rest.parse::<u8>().map_err(|_| format!("invalid -Q/--mask-quality: {}", rest))?);
        } else if a == "--mask-quality" || a == "-Q" || (a.starts_with("-Q") && a.len() > 2) {
            let attached = if a.starts_with("-Q") && a != "-Q" { Some(&a[2..]) } else { None };
            let v = next_val(raw, &mut i, attached, "-Q")?;
            cfg.mask_quality = Some(v.parse::<u8>().map_err(|_| format!("invalid -Q/--mask-quality: {}", v))?);
        } else if let Some(rest) = a.strip_prefix("--bubbles=") {
            let b = rest.parse::<usize>().map_err(|_| format!("invalid -b/--bubbles: {}", rest))?;
            cfg.bubbles = Some(b);
            cfg.no_bubbles = b == 0;
        } else if a == "--bubbles" || a == "-b" || (a.starts_with("-b") && a.len() > 2) {
            let attached = if a.starts_with("-b") && a != "-b" { Some(&a[2..]) } else { None };
            let v = next_val(raw, &mut i, attached, "-b")?;
            let b = v.parse::<usize>().map_err(|_| format!("invalid -b/--bubbles: {}", v))?;
            cfg.bubbles = Some(b);
            cfg.no_bubbles = b == 0;
        } else if let Some(rest) = a.strip_prefix("--min-align=") {
            cfg.min_align = Some(rest.parse::<usize>().map_err(|_| format!("invalid --min-align: {}", rest))?);
        } else if a == "--min-align" {
            let v = next_val(raw, &mut i, None, "--min-align")?;
            cfg.min_align = Some(v.parse::<usize>().map_err(|_| format!("invalid --min-align: {}", v))?);
        } else if a == "-m" {
            if i + 1 < raw.len() {
                if let Ok(m) = raw[i + 1].parse::<usize>() {
                    cfg.min_align = Some(m);
                    i += 1;
                } else {
                    cfg.mask_cov = true;
                }
            } else {
                cfg.mask_cov = true;
            }
        } else if let Some(rest) = a.strip_prefix("--seed-length=") {
            cfg.seed_length = Some(rest.parse::<usize>().map_err(|_| format!("invalid --seed-length: {}", rest))?);
        } else if a == "--seed-length" {
            let v = next_val(raw, &mut i, None, "--seed-length")?;
            cfg.seed_length = Some(v.parse::<usize>().map_err(|_| format!("invalid --seed-length: {}", v))?);
        } else if let Some(rest) = a.strip_prefix("--snp=") {
            cfg.snp_path = Some(PathBuf::from(rest));
        } else if a == "--snp" {
            let v = next_val(raw, &mut i, None, "--snp")?;
            cfg.snp_path = Some(PathBuf::from(v));
        } else if a == "-s" {
            let v = next_val(raw, &mut i, None, "-s")?;
            if let Ok(n) = v.parse::<usize>() {
                cfg.seed_length = Some(n);
            } else {
                cfg.snp_path = Some(PathBuf::from(v));
            }
        } else if let Some(rest) = a.strip_prefix("--coverage-hist=") {
            cfg.cov_hist_path = Some(PathBuf::from(rest));
        } else if a == "--coverage-hist" {
            let v = next_val(raw, &mut i, None, "--coverage-hist")?;
            cfg.cov_hist_path = Some(PathBuf::from(v));
        } else if let Some(rest) = a.strip_prefix("--graph=") {
            cfg.graph_path = Some(PathBuf::from(rest));
        } else if a == "--graph" || a == "-g" {
            let v = next_val(raw, &mut i, None, "-g")?;
            cfg.graph_path = Some(PathBuf::from(v));
        } else if let Some(rest) = a.strip_prefix("--device=") {
            cfg.device = parse_device(rest)?;
        } else if a == "--device" {
            let v = next_val(raw, &mut i, None, "--device")?;
            cfg.device = parse_device(v)?;
        } else if let Some(rest) = a.strip_prefix("--gpu=") {
            cfg.device = parse_gpu_flag(rest)?;
        } else if a == "--gpu" {
            let v = next_val(raw, &mut i, None, "--gpu")?;
            cfg.device = parse_gpu_flag(v)?;
        } else if let Some(rest) = a.strip_prefix("--simd=") {
            cfg.simd_mode = rest.to_string();
        } else if a == "--simd" {
            let v = next_val(raw, &mut i, None, "--simd")?;
            cfg.simd_mode = v.to_string();
        } else if let Some(rest) = a.strip_prefix("--threads=") {
            cfg.threads = parse_threads(rest)?;
        } else if a == "--threads" || a == "-j" || (a.starts_with("-j") && a.len() > 2) {
            let attached = if a.starts_with("-j") && a != "-j" { Some(&a[2..]) } else { None };
            let v = next_val(raw, &mut i, attached, "-j")?;
            cfg.threads = parse_threads(v)?;
        } else if a.starts_with('-') && a.len() > 1 {
            return Err(format!("unknown option: {}", a));
        } else {
            cfg.inputs.push(PathBuf::from(a));
        }
        i += 1;
    }

    validate_config(&cfg)?;
    Ok(Some(cfg))
}

fn parse_device(s: &str) -> Result<DeviceMode, String> {
    match s.to_ascii_lowercase().as_str() {
        "cpu" => Ok(DeviceMode::Cpu),
        "gpu" | "cuda" => Ok(DeviceMode::Gpu),
        "auto" => Ok(DeviceMode::Auto),
        other => Err(format!("invalid --device value: {} (expected cpu|gpu|auto)", other)),
    }
}

fn parse_gpu_flag(s: &str) -> Result<DeviceMode, String> {
    match s {
        "0" | "false" | "off" => Ok(DeviceMode::Cpu),
        "1" | "true" | "on" => Ok(DeviceMode::Gpu),
        other => Err(format!("invalid --gpu value: {} (expected 0|1)", other)),
    }
}

fn parse_threads(s: &str) -> Result<usize, String> {
    let n = s.parse::<usize>().map_err(|_| format!("invalid --threads: {}", s))?;
    if n == 0 {
        return Err("--threads must be >= 1".to_string());
    }
    Ok(n)
}

fn validate_config(cfg: &Config) -> Result<(), String> {
    if cfg.k == 0 {
        return Err("missing required -k/--kmer option".to_string());
    }
    if cfg.k < 13 || cfg.k > 31 || cfg.k % 2 == 0 {
        return Err(format!(
            "unsupported k-mer size k={} (abyss-fast supports odd k in 13..=31)",
            cfg.k
        ));
    }
    if let Some(c) = cfg.coverage {
        if !c.is_finite() || c < 0.0 {
            return Err(format!("invalid coverage threshold: {}", c));
        }
    }
    if cfg.inputs.is_empty() {
        return Err("no input FASTA/FASTQ files provided".to_string());
    }
    Ok(())
}

pub fn run() -> Result<(), String> {
    let argv: Vec<String> = std::env::args().collect();
    let raw = if argv.len() > 1 { &argv[1..] } else { &[] };
    let Some(cfg) = parse_args(raw)? else {
        return Ok(());
    };

    simd::set_mode(&cfg.simd_mode)?;

    if cfg.verbose {
        eprintln!(
            "abyss-fast 0.2.0 | k={} threads={} simd={} device={:?}",
            cfg.k,
            cfg.threads,
            simd::active_name(),
            cfg.device
        );
    }

    let gpu = match cfg.device {
        DeviceMode::Cpu => None,
        DeviceMode::Gpu => Some(GpuCtx::try_init().map_err(|e| format!("GPU init failed: {}", e))?),
        DeviceMode::Auto => match GpuCtx::try_init() {
            Ok(g) => Some(g),
            Err(e) => {
                if cfg.verbose {
                    eprintln!("abyss-fast: auto GPU unavailable ({}), falling back to CPU", e);
                }
                None
            }
        },
    };

    if cfg.verbose {
        if let Some(ref g) = gpu {
            eprintln!("abyss-fast: GPU backend active via {}", g.shim_name);
        }
    }

    let reads: ReadSet = load_reads(&cfg)?;
    if cfg.verbose {
        eprintln!(
            "abyss-fast: loaded {} reads ({} bp)",
            reads.offsets.len().saturating_sub(1),
            reads.data.len()
        );
    }

    let (unitigs, stats): (Vec<(String, u64)>, AssembleStats) =
        assemble(&reads, &cfg, gpu.as_ref())?;

    if let Some(ref hist_path) = cfg.cov_hist_path {
        let mut f = BufWriter::new(
            File::create(hist_path)
                .map_err(|e| format!("cannot create {}: {}", hist_path.display(), e))?,
        );
        for (cov, cnt) in &stats.cov_hist {
            if *cnt > 0 {
                writeln!(f, "{}\t{}", cov, cnt)
                    .map_err(|e| format!("write error: {}", e))?;
            }
        }
    }

    if let Some(ref snp_path) = cfg.snp_path {
        let mut f = File::create(snp_path)
            .map_err(|e| format!("cannot create {}: {}", snp_path.display(), e))?;
        let _ = f.write_all(b"");
    }

    let write_fasta = |w: &mut dyn Write| -> io::Result<()> {
        for (idx, (seq, cov_sum)) in unitigs.iter().enumerate() {
            writeln!(w, ">{} {} {}", idx, seq.len(), cov_sum)?;
            writeln!(w, "{}", seq)?;
        }
        Ok(())
    };

    if let Some(ref out_path) = cfg.out_path {
        let file = File::create(out_path)
            .map_err(|e| format!("cannot create {}: {}", out_path.display(), e))?;
        let mut bw = BufWriter::with_capacity(1 << 20, file);
        write_fasta(&mut bw).map_err(|e| format!("write error: {}", e))?;
        bw.flush().map_err(|e| format!("flush error: {}", e))?;
    } else {
        let stdout = io::stdout();
        let mut bw = BufWriter::with_capacity(1 << 20, stdout.lock());
        write_fasta(&mut bw).map_err(|e| format!("write error: {}", e))?;
        bw.flush().map_err(|e| format!("flush error: {}", e))?;
    }

    if cfg.verbose {
        eprintln!(
            "abyss-fast: {} unique k-mers | median_cov={} c={:.3} e={} E={} t={} b={}",
            stats.unique_kmers,
            stats.median_cov,
            stats.cov_thresh,
            stats.erode,
            stats.erode_strand,
            stats.trim_len,
            stats.bubble_len
        );
        eprintln!(
            "abyss-fast: eroded={} pruned={} low_cov_removed={} bubbles_popped={} unitigs={} total_bp={}",
            stats.eroded_kmers,
            stats.pruned_tips,
            stats.low_cov_removed,
            stats.bubbles_popped,
            unitigs.len(),
            unitigs.iter().map(|(s, _)| s.len()).sum::<usize>()
        );
    }

    Ok(())
}
