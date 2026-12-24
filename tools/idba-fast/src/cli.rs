use std::path::Path;

use crate::dbg::{self, IdbaConfig};
use crate::seqio;
use crate::simd;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DeviceMode {
    Cpu,
    Gpu,
    Auto,
}

#[derive(Clone, Debug)]
pub struct IdbaArgs {
    pub read_path: String,
    pub long_read_path: Option<String>,
    pub extra_read_levels: Vec<String>,
    pub out_dir: String,
    pub mink: usize,
    pub maxk: usize,
    pub step: usize,
    pub inner_mink: usize,
    pub inner_step: usize,
    pub prefix: usize,
    pub min_count: u32,
    pub min_support: u32,
    pub seed_kmer: usize,
    pub min_contig: usize,
    pub similar: f64,
    pub max_mismatch: usize,
    pub min_pairs: usize,
    pub no_bubble: bool,
    pub no_local: bool,
    pub no_coverage: bool,
    pub no_correct: bool,
    pub pre_correction: bool,
    pub num_threads: usize,
    pub device: DeviceMode,
    pub simd_mode: String,
}

impl Default for IdbaArgs {
    fn default() -> Self {
        Self {
            read_path: String::new(),
            long_read_path: None,
            extra_read_levels: Vec::new(),
            out_dir: "out".to_string(),
            mink: 20,
            maxk: 100,
            step: 20,
            inner_mink: 10,
            inner_step: 5,
            prefix: 3,
            min_count: 2,
            min_support: 1,
            seed_kmer: 30,
            min_contig: 200,
            similar: 0.95,
            max_mismatch: 3,
            min_pairs: 3,
            no_bubble: false,
            no_local: false,
            no_coverage: false,
            no_correct: false,
            pre_correction: false,
            num_threads: 0,
            device: DeviceMode::Cpu,
            simd_mode: "auto".to_string(),
        }
    }
}

pub fn dispatch(args: &[String]) -> Result<i32, String> {
    if args.is_empty() {
        return Err("missing argv[0]".to_string());
    }

    // Check explicit --program <name> override before argv[0] dispatch.
    let mut start_idx = 1usize;
    let mut prog_override: Option<&str> = None;
    if args.len() >= 3 && args[1] == "--program" {
        prog_override = Some(args[2].as_str());
        start_idx = 3;
    }

    let base = Path::new(&args[0])
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("idba-fast");

    let prog = prog_override.unwrap_or(base);
    let rest = &args[start_idx..];

    if prog == "fq2fa" || prog.starts_with("fq2fa-") {
        run_fq2fa_cli(rest)
    } else if prog == "idba_ud" || prog == "idba-fast" || prog == "idba_ud-fast" {
        run_idba_ud_cli(rest)
    } else {
        Err(format!(
            "unknown program '{}' (expected idba_ud or fq2fa)",
            prog
        ))
    }
}

fn run_fq2fa_cli(args: &[String]) -> Result<i32, String> {
    let mut merge = false;
    let mut paired = false;
    let mut filter = false;
    let mut pos: Vec<String> = Vec::new();
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--merge" => merge = true,
            "--paired" => paired = true,
            "--filter" => filter = true,
            "--help" | "-h" => {
                print_fq2fa_help();
                return Ok(0);
            }
            "--version" => {
                println!("idba-fast fq2fa 0.1.0");
                return Ok(0);
            }
            "--simd" => {
                i += 1;
                let v = args.get(i).ok_or("--simd requires a value")?;
                simd::set_mode(v)?;
            }
            "--device" => {
                i += 1;
                let _ = args.get(i).ok_or("--device requires a value")?;
            }
            "--gpu" => {
                i += 1;
                let _ = args.get(i).ok_or("--gpu requires 0 or 1")?;
            }
            s if s.starts_with('-') => {
                return Err(format!("unknown fq2fa option: {}", s));
            }
            s => pos.push(s.to_string()),
        }
        i += 1;
    }

    if pos.len() < 2 {
        return Err("fq2fa requires input file(s) and output file".to_string());
    }
    let out = pos.pop().unwrap();
    seqio::run_fq2fa(merge, paired, filter, &pos, &out)?;
    Ok(0)
}

fn run_idba_ud_cli(args: &[String]) -> Result<i32, String> {
    if args.is_empty() {
        print_idba_help();
        return Err("no arguments provided".to_string());
    }
    let mut cfg = IdbaArgs::default();
    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "-h" | "--help" => {
                print_idba_help();
                return Ok(0);
            }
            "--version" => {
                println!("idba-fast 0.1.0 (IDBA-UD v1.1.1 drop-in)");
                return Ok(0);
            }
            "-r" | "--read" => {
                cfg.read_path = next_val(args, &mut i, a)?;
            }
            "-l" | "--long_read" => {
                cfg.long_read_path = Some(next_val(args, &mut i, a)?);
            }
            "--read_level_2" | "--read_level_3" | "--read_level_4" | "--read_level_5" => {
                cfg.extra_read_levels.push(next_val(args, &mut i, a)?);
            }
            "-o" | "--out" => {
                cfg.out_dir = next_val(args, &mut i, a)?;
            }
            "--mink" => cfg.mink = parse_usize(&next_val(args, &mut i, a)?, a)?,
            "--maxk" => cfg.maxk = parse_usize(&next_val(args, &mut i, a)?, a)?,
            "--step" => cfg.step = parse_usize(&next_val(args, &mut i, a)?, a)?,
            "--inner_mink" => cfg.inner_mink = parse_usize(&next_val(args, &mut i, a)?, a)?,
            "--inner_step" => cfg.inner_step = parse_usize(&next_val(args, &mut i, a)?, a)?,
            "--prefix" => cfg.prefix = parse_usize(&next_val(args, &mut i, a)?, a)?,
            "--min_count" => cfg.min_count = parse_u32(&next_val(args, &mut i, a)?, a)?,
            "--min_support" => cfg.min_support = parse_u32(&next_val(args, &mut i, a)?, a)?,
            "--seed_kmer" => cfg.seed_kmer = parse_usize(&next_val(args, &mut i, a)?, a)?,
            "--min_contig" => cfg.min_contig = parse_usize(&next_val(args, &mut i, a)?, a)?,
            "--similar" => cfg.similar = parse_f64(&next_val(args, &mut i, a)?, a)?,
            "--max_mismatch" => cfg.max_mismatch = parse_usize(&next_val(args, &mut i, a)?, a)?,
            "--min_pairs" => cfg.min_pairs = parse_usize(&next_val(args, &mut i, a)?, a)?,
            "--num_threads" => cfg.num_threads = parse_usize(&next_val(args, &mut i, a)?, a)?,
            "--no_bubble" => cfg.no_bubble = true,
            "--no_local" => cfg.no_local = true,
            "--no_coverage" => cfg.no_coverage = true,
            "--no_correct" => cfg.no_correct = true,
            "--pre_correction" => cfg.pre_correction = true,
            "--device" => {
                let v = next_val(args, &mut i, a)?;
                cfg.device = match v.to_ascii_lowercase().as_str() {
                    "cpu" => DeviceMode::Cpu,
                    "gpu" | "cuda" => DeviceMode::Gpu,
                    "auto" => DeviceMode::Auto,
                    _ => return Err(format!("invalid --device '{}' (expected cpu|gpu|auto)", v)),
                };
            }
            "--gpu" => {
                let v = next_val(args, &mut i, a)?;
                cfg.device = match v.as_str() {
                    "0" | "false" | "off" => DeviceMode::Cpu,
                    "1" | "true" | "on" => DeviceMode::Gpu,
                    _ => return Err(format!("invalid --gpu '{}' (expected 0|1)", v)),
                };
            }
            "--simd" => {
                cfg.simd_mode = next_val(args, &mut i, a)?;
            }
            other => {
                return Err(format!("unknown option: {}", other));
            }
        }
        i += 1;
    }

    if cfg.read_path.is_empty() {
        return Err("missing required -r/--read <file>".to_string());
    }
    if cfg.mink < 11 || cfg.maxk > 124 || cfg.mink > cfg.maxk {
        return Err(format!(
            "invalid k range: mink={} maxk={} (must satisfy 11 <= mink <= maxk <= 124)",
            cfg.mink, cfg.maxk
        ));
    }
    if cfg.step == 0 {
        return Err("--step must be > 0".to_string());
    }
    if !(0.0..=1.0).contains(&cfg.similar) {
        return Err(format!("--similar {} must be in [0, 1]", cfg.similar));
    }

    simd::set_mode(&cfg.simd_mode)?;

    let threads = if cfg.num_threads == 0 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    } else {
        cfg.num_threads
    };

    let engine_cfg = IdbaConfig {
        read_path: cfg.read_path,
        long_read_path: cfg.long_read_path,
        out_dir: cfg.out_dir,
        mink: cfg.mink,
        maxk: cfg.maxk,
        step: cfg.step,
        min_count: cfg.min_count,
        min_support: cfg.min_support,
        seed_kmer: cfg.seed_kmer,
        min_contig: cfg.min_contig,
        similar: cfg.similar,
        min_pairs: cfg.min_pairs,
        no_bubble: cfg.no_bubble,
        no_coverage: cfg.no_coverage,
        num_threads: threads,
        device: cfg.device,
    };

    dbg::run_idba_ud(&engine_cfg)?;
    Ok(0)
}

fn next_val(args: &[String], i: &mut usize, flag: &str) -> Result<String, String> {
    *i += 1;
    args.get(*i)
        .cloned()
        .ok_or_else(|| format!("option {} requires an argument", flag))
}

fn parse_usize(s: &str, flag: &str) -> Result<usize, String> {
    s.parse::<usize>()
        .map_err(|_| format!("invalid integer '{}' for {}", s, flag))
}

fn parse_u32(s: &str, flag: &str) -> Result<u32, String> {
    s.parse::<u32>()
        .map_err(|_| format!("invalid unsigned integer '{}' for {}", s, flag))
}

fn parse_f64(s: &str, flag: &str) -> Result<f64, String> {
    s.parse::<f64>()
        .map_err(|_| format!("invalid float '{}' for {}", s, flag))
}

fn print_idba_help() {
    println!(
        "idba-fast 0.1.0 - IDBA-UD iterative multi-k de Bruijn graph assembler\n\
         Usage: idba_ud -r read.fa -o output_dir\n\
         Options:\n\
         \x20 -o, --out <dir>         output directory (default: out)\n\
         \x20 -r, --read <file>       FASTA/FASTQ(.gz) read file\n\
         \x20 -l, --long_read <file>  long read FASTA/FASTQ(.gz) file\n\
         \x20 --mink <int>            minimum k (default: 20, <=124)\n\
         \x20 --maxk <int>            maximum k (default: 100, <=124)\n\
         \x20 --step <int>            k increment (default: 20)\n\
         \x20 --min_count <int>       minimum edge multiplicity (default: 2)\n\
         \x20 --min_support <int>     minimum support per round (default: 1)\n\
         \x20 --seed_kmer <int>       seed k-mer size for scaffolding (default: 30)\n\
         \x20 --min_contig <int>      minimum contig length (default: 200)\n\
         \x20 --similar <float>       bubble merge similarity (default: 0.95)\n\
         \x20 --min_pairs <int>       minimum paired links for scaffolding (default: 3)\n\
         \x20 --no_bubble             disable bubble merging\n\
         \x20 --no_coverage           disable uneven-depth relative coverage pruning\n\
         \x20 --num_threads <int>     worker threads (default: 0 = auto)\n\
         \x20 --device cpu|gpu|auto   compute backend (default: cpu)\n\
         \x20 --gpu 0|1               shorthand for --device cpu|gpu\n\
         \x20 --simd auto|avx512|avx2|scalar"
    );
}

fn print_fq2fa_help() {
    println!(
        "idba-fast fq2fa 0.1.0 - Convert FASTQ sequences to FASTA\n\
         Usage: fq2fa [--filter] in.fq out.fa\n\
         \x20      fq2fa --paired [--filter] in.fq out.fa\n\
         \x20      fq2fa --merge [--filter] r1.fq r2.fq out.fa"
    );
}
