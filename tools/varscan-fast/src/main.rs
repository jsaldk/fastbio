//! `varscan-fast` v0.1.0 — Clean-room native drop-in replacement for VarScan 2 (v2.3.7).

mod caller;
mod gpu;
mod gzip;
mod mmap;
mod pileup;
mod post;
mod simd;
mod somatic;
mod stats;

use std::env;
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;
use std::process;

use caller::{CallConfig, CallMode};
use gpu::CudaBackend;
use mmap::InputBytes;
use post::{FilterConfig, ProcessSomaticConfig, ReadcountsConfig};
use somatic::SomaticConfig;

const VERSION: &str = "0.1.0";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DeviceMode {
    Cpu,
    Gpu,
    Auto,
}

fn print_main_help() {
    println!(
        "\
varscan-fast v{VERSION} (VarScan v2.3.7 compatible native drop-in)

USAGE: varscan-fast [COMMAND] [OPTIONS]

COMMANDS:
\tmpileup2snp       Identify SNPs from an mpileup file
\tmpileup2indel     Identify indels from an mpileup file
\tmpileup2cns       Call consensus and variants from an mpileup file
\tpileup2snp        Identify SNPs from a pileup file
\tpileup2indel      Identify indels from a pileup file
\tpileup2cns        Call consensus and variants from a pileup file
\tsomatic           Call germline/somatic/LOH variants from normal-tumor pileups or mpileup
\tfilter            Filter variants by coverage, reads2, strands, qual, frequency, p-value, indels
\tprocessSomatic    Split somatic calls into Somatic/Germline/LOH and high-confidence (.hc) sets
\treadcounts        Report per-position base and indel read counts from a pileup file

ACCELERATION OPTIONS (accepted by any subcommand):
\t--device cpu|gpu|auto      Execution backend [cpu]
\t--gpu 0|1                  Shortcut for --device cpu|gpu
\t--simd auto|avx512|avx2|scalar  CPU SIMD backend [auto]
\t-t, --threads N            Number of CPU worker threads [1]
\t--version                  Print version and exit
\t-h, --help                 Print this help message"
    );
}

fn default_threads() -> usize {
    1
}

fn parse_bool_01(val: &str, flag: &str) -> Result<bool, String> {
    match val {
        "1" | "true" | "TRUE" | "yes" => Ok(true),
        "0" | "false" | "FALSE" | "no" => Ok(false),
        _ => Err(format!("invalid value '{val}' for {flag} (expected 0 or 1)")),
    }
}

fn next_arg<'a>(args: &'a [String], i: &mut usize, flag: &str) -> Result<&'a str, String> {
    if *i + 1 >= args.len() {
        return Err(format!("missing value for {flag}"));
    }
    *i += 1;
    Ok(&args[*i])
}

fn init_device(device: DeviceMode) -> Result<Option<CudaBackend>, String> {
    match device {
        DeviceMode::Cpu => Ok(None),
        DeviceMode::Gpu => match CudaBackend::try_load() {
            Ok(b) => Ok(Some(b)),
            Err(e) => Err(format!("--device gpu requested but CUDA unavailable: {e}")),
        },
        DeviceMode::Auto => match CudaBackend::try_load() {
            Ok(b) => Ok(Some(b)),
            Err(_) => Ok(None),
        },
    }
}

fn load_input_or_stdin(path: Option<&str>) -> Result<InputBytes, String> {
    match path {
        Some("-") | None => InputBytes::from_stdin().map_err(|e| format!("failed to read stdin: {e}")),
        Some(p) => InputBytes::from_path(Path::new(p))
            .map_err(|e| format!("failed to open input '{p}': {e}")),
    }
}

fn parse_simd_mode(s: &str) -> Result<i32, String> {
    match s.to_ascii_lowercase().as_str() {
        "auto" => Ok(simd::VS_SIMD_AUTO),
        "scalar" => Ok(simd::VS_SIMD_SCALAR),
        "avx2" => Ok(simd::VS_SIMD_AVX2),
        "avx512" => Ok(simd::VS_SIMD_AVX512),
        _ => Err(format!(
            "invalid --simd mode '{s}' (expected auto|avx512|avx2|scalar)"
        )),
    }
}

fn parse_device_mode(s: &str) -> Result<DeviceMode, String> {
    match s.to_ascii_lowercase().as_str() {
        "cpu" => Ok(DeviceMode::Cpu),
        "gpu" => Ok(DeviceMode::Gpu),
        "auto" => Ok(DeviceMode::Auto),
        _ => Err(format!(
            "invalid --device mode '{s}' (expected cpu|gpu|auto)"
        )),
    }
}

fn run_caller_cmd(mode: CallMode, args: &[String]) -> Result<(), String> {
    let mut cfg = CallConfig::default_for(mode);
    cfg.threads = default_threads();
    let mut device = DeviceMode::Cpu;
    let mut simd_req = simd::VS_SIMD_AUTO;
    let mut input_path: Option<String> = None;

    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "-h" | "--help" => {
                print_main_help();
                return Ok(());
            }
            "--min-coverage" => {
                let v = next_arg(args, &mut i, a)?;
                cfg.min_coverage = v
                    .parse()
                    .map_err(|_| format!("invalid integer '{v}' for {a}"))?;
            }
            "--min-reads2" => {
                let v = next_arg(args, &mut i, a)?;
                cfg.min_reads2 = v
                    .parse()
                    .map_err(|_| format!("invalid integer '{v}' for {a}"))?;
            }
            "--min-avg-qual" => {
                let v = next_arg(args, &mut i, a)?;
                let q: u32 = v
                    .parse()
                    .map_err(|_| format!("invalid integer '{v}' for {a}"))?;
                cfg.min_avg_qual = q.min(93) as u8;
            }
            "--min-var-freq" => {
                let v = next_arg(args, &mut i, a)?;
                cfg.min_var_freq = v
                    .parse()
                    .map_err(|_| format!("invalid float '{v}' for {a}"))?;
            }
            "--min-freq-for-hom" => {
                let v = next_arg(args, &mut i, a)?;
                cfg.min_freq_for_hom = v
                    .parse()
                    .map_err(|_| format!("invalid float '{v}' for {a}"))?;
            }
            "--p-value" => {
                let v = next_arg(args, &mut i, a)?;
                cfg.p_value = v
                    .parse()
                    .map_err(|_| format!("invalid float '{v}' for {a}"))?;
                cfg.p_value_explicit = true;
            }
            "--strand-filter" => {
                let v = next_arg(args, &mut i, a)?;
                cfg.strand_filter = parse_bool_01(v, a)?;
            }
            "--output-vcf" => {
                let v = next_arg(args, &mut i, a)?;
                cfg.output_vcf = parse_bool_01(v, a)?;
            }
            "--variants" => {
                // VarScan allows both `--variants` (flag) and `--variants 1|0`
                if i + 1 < args.len() && (args[i + 1] == "0" || args[i + 1] == "1") {
                    let v = next_arg(args, &mut i, a)?;
                    cfg.variants_only = parse_bool_01(v, a)?;
                } else {
                    cfg.variants_only = true;
                }
            }
            "--vcf-sample-list" => {
                let v = next_arg(args, &mut i, a)?;
                let b = InputBytes::from_path(Path::new(v))
                    .map_err(|e| format!("failed to open --vcf-sample-list '{v}': {e}"))?;
                for raw in b.as_slice().split(|&c| c == b'\n') {
                    let t = std::str::from_utf8(pileup::trim_line(raw))
                        .map_err(|_| "non-UTF8 sample name".to_string())?
                        .trim();
                    if !t.is_empty() {
                        cfg.vcf_sample_names.push(t.to_string());
                    }
                }
            }
            "--device" => {
                let v = next_arg(args, &mut i, a)?;
                device = parse_device_mode(v)?;
            }
            "--gpu" => {
                let v = next_arg(args, &mut i, a)?;
                device = if parse_bool_01(v, a)? {
                    DeviceMode::Gpu
                } else {
                    DeviceMode::Cpu
                };
            }
            "--simd" => {
                let v = next_arg(args, &mut i, a)?;
                simd_req = parse_simd_mode(v)?;
            }
            "-t" | "--threads" => {
                let v = next_arg(args, &mut i, a)?;
                cfg.threads = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid thread count '{v}'"))?
                    .max(1);
            }
            _ if a.starts_with('-') && a != "-" => {
                return Err(format!("unknown option '{a}'"));
            }
            _ => {
                if input_path.is_none() {
                    input_path = Some(a.to_string());
                } else {
                    return Err(format!("unexpected positional argument '{a}'"));
                }
            }
        }
        i += 1;
    }

    simd::init_simd(simd_req);
    let gpu = init_device(device)?;
    let input = load_input_or_stdin(input_path.as_deref())?;

    let stdout = io::stdout();
    let mut w = BufWriter::with_capacity(256 * 1024, stdout.lock());
    let summary = caller::run_caller(input.as_slice(), &cfg, gpu.as_ref(), &mut w)?;
    w.flush().map_err(|e| format!("stdout flush error: {e}"))?;

    eprintln!("{} bases in pileup file", summary.bases_in_file);
    if cfg.mode.is_mpileup() {
        eprintln!(
            "{} variant positions ({} SNP, {} indel)",
            summary.var_positions, summary.snp_positions, summary.indel_positions
        );
        eprintln!("{} were failed by the strand-filter", summary.failed_strand);
        eprintln!(
            "{} variant positions reported ({} SNP, {} indel)",
            summary.reported_positions, summary.reported_snps, summary.reported_indels
        );
    }
    Ok(())
}

fn run_somatic_cmd(args: &[String]) -> Result<(), String> {
    let mut cfg = SomaticConfig::default();
    cfg.threads = default_threads();
    let mut device = DeviceMode::Cpu;
    let mut simd_req = simd::VS_SIMD_AUTO;
    let mut strand_explicit = false;
    let mut output_snp_explicit = false;
    let mut output_indel_explicit = false;
    let mut pos_args: Vec<String> = Vec::new();

    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "-h" | "--help" => {
                print_main_help();
                return Ok(());
            }
            "--mpileup" => {
                if i + 1 < args.len() && (args[i + 1] == "0" || args[i + 1] == "1") {
                    let v = next_arg(args, &mut i, a)?;
                    cfg.mpileup_mode = parse_bool_01(v, a)?;
                } else {
                    cfg.mpileup_mode = true;
                }
            }
            "--output-snp" => {
                cfg.output_snp = next_arg(args, &mut i, a)?.to_string();
                output_snp_explicit = true;
            }
            "--output-indel" => {
                cfg.output_indel = next_arg(args, &mut i, a)?.to_string();
                output_indel_explicit = true;
            }
            "--min-coverage" => {
                let v: u32 = next_arg(args, &mut i, a)?
                    .parse()
                    .map_err(|_| format!("invalid integer for {a}"))?;
                cfg.min_coverage_normal = v;
                cfg.min_coverage_tumor = v;
            }
            "--min-coverage-normal" => {
                cfg.min_coverage_normal = next_arg(args, &mut i, a)?
                    .parse()
                    .map_err(|_| format!("invalid integer for {a}"))?;
            }
            "--min-coverage-tumor" => {
                cfg.min_coverage_tumor = next_arg(args, &mut i, a)?
                    .parse()
                    .map_err(|_| format!("invalid integer for {a}"))?;
            }
            "--min-reads2" => {
                cfg.min_reads2 = next_arg(args, &mut i, a)?
                    .parse()
                    .map_err(|_| format!("invalid integer for {a}"))?;
            }
            "--min-avg-qual" => {
                let q: u32 = next_arg(args, &mut i, a)?
                    .parse()
                    .map_err(|_| format!("invalid integer for {a}"))?;
                cfg.min_avg_qual = q.min(93) as u8;
            }
            "--min-var-freq" => {
                cfg.min_var_freq = next_arg(args, &mut i, a)?
                    .parse()
                    .map_err(|_| format!("invalid float for {a}"))?;
            }
            "--min-freq-for-hom" => {
                cfg.min_freq_for_hom = next_arg(args, &mut i, a)?
                    .parse()
                    .map_err(|_| format!("invalid float for {a}"))?;
            }
            "--normal-purity" => {
                cfg.normal_purity = next_arg(args, &mut i, a)?
                    .parse()
                    .map_err(|_| format!("invalid float for {a}"))?;
            }
            "--tumor-purity" => {
                cfg.tumor_purity = next_arg(args, &mut i, a)?
                    .parse()
                    .map_err(|_| format!("invalid float for {a}"))?;
            }
            "--p-value" => {
                cfg.p_value = next_arg(args, &mut i, a)?
                    .parse()
                    .map_err(|_| format!("invalid float for {a}"))?;
            }
            "--somatic-p-value" => {
                cfg.somatic_p_value = next_arg(args, &mut i, a)?
                    .parse()
                    .map_err(|_| format!("invalid float for {a}"))?;
            }
            "--strand-filter" => {
                let v = next_arg(args, &mut i, a)?;
                cfg.strand_filter = parse_bool_01(v, a)?;
                strand_explicit = true;
            }
            "--validation" => {
                let v = next_arg(args, &mut i, a)?;
                cfg.validation = parse_bool_01(v, a)?;
            }
            "--output-vcf" => {
                let v = next_arg(args, &mut i, a)?;
                cfg.output_vcf = parse_bool_01(v, a)?;
            }
            "--device" => {
                device = parse_device_mode(next_arg(args, &mut i, a)?)?;
            }
            "--gpu" => {
                device = if parse_bool_01(next_arg(args, &mut i, a)?, a)? {
                    DeviceMode::Gpu
                } else {
                    DeviceMode::Cpu
                };
            }
            "--simd" => {
                simd_req = parse_simd_mode(next_arg(args, &mut i, a)?)?;
            }
            "-t" | "--threads" => {
                cfg.threads = next_arg(args, &mut i, a)?
                    .parse::<usize>()
                    .map_err(|_| "invalid thread count".to_string())?
                    .max(1);
            }
            _ if a.starts_with('-') && a != "-" => {
                return Err(format!("unknown option '{a}'"));
            }
            _ => pos_args.push(a.to_string()),
        }
        i += 1;
    }

    if !strand_explicit {
        cfg.strand_filter = cfg.mpileup_mode;
    }

    simd::init_simd(simd_req);
    let gpu = init_device(device)?;

    let vcf_ext = if cfg.output_vcf { ".vcf" } else { "" };

    let summary = if cfg.mpileup_mode {
        let (in_path, out_base) = match pos_args.len() {
            0 => (None, "output".to_string()),
            1 => {
                // VarScan `somatic output.base --mpileup 1 < stdin` OR `somatic file.mpileup --mpileup 1`
                if Path::new(&pos_args[0]).exists() && !output_snp_explicit {
                    (Some(pos_args[0].as_str()), "output".to_string())
                } else if Path::new(&pos_args[0]).exists() {
                    (Some(pos_args[0].as_str()), "output".to_string())
                } else {
                    (None, pos_args[0].clone())
                }
            }
            2 => (Some(pos_args[0].as_str()), pos_args[1].clone()),
            _ => {
                return Err(
                    "somatic --mpileup 1 expects at most [mpileup_file] [output_base]".to_string(),
                )
            }
        };
        if !output_snp_explicit {
            cfg.output_snp = format!("{out_base}.snp{vcf_ext}");
        }
        if !output_indel_explicit {
            cfg.output_indel = format!("{out_base}.indel{vcf_ext}");
        }
        let input = load_input_or_stdin(in_path)?;
        somatic::run_somatic_mpileup(input.as_slice(), &cfg, gpu.as_ref())?
    } else {
        if pos_args.len() < 2 || pos_args.len() > 3 {
            return Err(
                "somatic expects: somatic <normal.pileup> <tumor.pileup> [output_base] (or --mpileup 1)"
                    .to_string(),
            );
        }
        let out_base = if pos_args.len() == 3 {
            pos_args[2].as_str()
        } else {
            "output"
        };
        if !output_snp_explicit {
            cfg.output_snp = format!("{out_base}.snp{vcf_ext}");
        }
        if !output_indel_explicit {
            cfg.output_indel = format!("{out_base}.indel{vcf_ext}");
        }
        let norm_bytes = InputBytes::from_path(Path::new(&pos_args[0]))
            .map_err(|e| format!("failed to open normal pileup '{}': {e}", pos_args[0]))?;
        let tum_bytes = InputBytes::from_path(Path::new(&pos_args[1]))
            .map_err(|e| format!("failed to open tumor pileup '{}': {e}", pos_args[1]))?;
        somatic::run_somatic_two_files(norm_bytes.as_slice(), tum_bytes.as_slice(), &cfg)?
    };

    eprintln!("{} positions in input", summary.positions_in_input);
    eprintln!(
        "{} had sufficient coverage for comparison",
        summary.sufficient_coverage
    );
    eprintln!("{} were called Reference", summary.called_reference);
    eprintln!(
        "{} were removed by the strand filter",
        summary.strand_filtered
    );
    eprintln!("{} were called Germline", summary.called_germline);
    eprintln!("{} were called LOH", summary.called_loh);
    eprintln!("{} were called Somatic", summary.called_somatic);
    eprintln!("{} were called Unknown", summary.called_unknown);
    Ok(())
}

fn run_filter_cmd(args: &[String]) -> Result<(), String> {
    let mut cfg = FilterConfig::default();
    let mut input_path: Option<String> = None;
    let mut simd_req = simd::VS_SIMD_AUTO;
    let mut device = DeviceMode::Cpu;

    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "-h" | "--help" => {
                print_main_help();
                return Ok(());
            }
            "--min-coverage" => {
                cfg.min_coverage = next_arg(args, &mut i, a)?
                    .parse()
                    .map_err(|_| format!("invalid integer for {a}"))?;
            }
            "--min-reads2" => {
                cfg.min_reads2 = next_arg(args, &mut i, a)?
                    .parse()
                    .map_err(|_| format!("invalid integer for {a}"))?;
            }
            "--min-strands2" => {
                cfg.min_strands2 = next_arg(args, &mut i, a)?
                    .parse()
                    .map_err(|_| format!("invalid integer for {a}"))?;
            }
            "--min-avg-qual" => {
                cfg.min_avg_qual = next_arg(args, &mut i, a)?
                    .parse()
                    .map_err(|_| format!("invalid integer for {a}"))?;
            }
            "--min-var-freq" => {
                cfg.min_var_freq = next_arg(args, &mut i, a)?
                    .parse()
                    .map_err(|_| format!("invalid float for {a}"))?;
            }
            "--p-value" => {
                cfg.p_value = next_arg(args, &mut i, a)?
                    .parse()
                    .map_err(|_| format!("invalid float for {a}"))?;
            }
            "--indel-file" => {
                cfg.indel_file = Some(next_arg(args, &mut i, a)?.to_string());
            }
            "--output-file" => {
                cfg.output_file = Some(next_arg(args, &mut i, a)?.to_string());
            }
            "--device" => {
                device = parse_device_mode(next_arg(args, &mut i, a)?)?;
            }
            "--gpu" => {
                device = if parse_bool_01(next_arg(args, &mut i, a)?, a)? {
                    DeviceMode::Gpu
                } else {
                    DeviceMode::Cpu
                };
            }
            "--simd" => {
                simd_req = parse_simd_mode(next_arg(args, &mut i, a)?)?;
            }
            "-t" | "--threads" => {
                let _ = next_arg(args, &mut i, a)?;
            }
            _ if a.starts_with('-') && a != "-" => {
                return Err(format!("unknown option '{a}'"));
            }
            _ => {
                if input_path.is_none() {
                    input_path = Some(a.to_string());
                } else {
                    return Err(format!("unexpected argument '{a}'"));
                }
            }
        }
        i += 1;
    }

    simd::init_simd(simd_req);
    let _gpu = init_device(device)?;
    let input = load_input_or_stdin(input_path.as_deref())?;

    let summary = if let Some(ref out_p) = cfg.output_file {
        let f = File::create(out_p).map_err(|e| format!("failed to create '{out_p}': {e}"))?;
        let mut w = BufWriter::with_capacity(256 * 1024, f);
        let s = post::run_filter(input.as_slice(), &cfg, &mut w)?;
        w.flush().map_err(|e| format!("flush error: {e}"))?;
        s
    } else {
        let stdout = io::stdout();
        let mut w = BufWriter::with_capacity(256 * 1024, stdout.lock());
        let s = post::run_filter(input.as_slice(), &cfg, &mut w)?;
        w.flush().map_err(|e| format!("flush error: {e}"))?;
        s
    };

    eprintln!("{} entries in input stream", summary.entries);
    eprintln!("{} passed filters", summary.passed);
    Ok(())
}

fn run_process_somatic_cmd(args: &[String]) -> Result<(), String> {
    let mut cfg = ProcessSomaticConfig::default();
    let mut input_path: Option<String> = None;
    let mut device = DeviceMode::Cpu;
    let mut simd_req = simd::VS_SIMD_AUTO;

    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "-h" | "--help" => {
                print_main_help();
                return Ok(());
            }
            "--min-tumor-freq" => {
                cfg.min_tumor_freq = next_arg(args, &mut i, a)?
                    .parse()
                    .map_err(|_| format!("invalid float for {a}"))?;
            }
            "--max-normal-freq" => {
                cfg.max_normal_freq = next_arg(args, &mut i, a)?
                    .parse()
                    .map_err(|_| format!("invalid float for {a}"))?;
            }
            "--p-value" => {
                cfg.p_value = next_arg(args, &mut i, a)?
                    .parse()
                    .map_err(|_| format!("invalid float for {a}"))?;
            }
            "--device" => {
                device = parse_device_mode(next_arg(args, &mut i, a)?)?;
            }
            "--gpu" => {
                device = if parse_bool_01(next_arg(args, &mut i, a)?, a)? {
                    DeviceMode::Gpu
                } else {
                    DeviceMode::Cpu
                };
            }
            "--simd" => {
                simd_req = parse_simd_mode(next_arg(args, &mut i, a)?)?;
            }
            "-t" | "--threads" => {
                let _ = next_arg(args, &mut i, a)?;
            }
            _ if a.starts_with('-') => return Err(format!("unknown option '{a}'")),
            _ => {
                if input_path.is_none() {
                    input_path = Some(a.to_string());
                } else {
                    return Err(format!("unexpected argument '{a}'"));
                }
            }
        }
        i += 1;
    }

    let path = input_path.ok_or_else(|| "processSomatic requires a somatic status file".to_string())?;
    simd::init_simd(simd_req);
    let _gpu = init_device(device)?;
    let bytes = InputBytes::from_path(Path::new(&path))
        .map_err(|e| format!("failed to open '{path}': {e}"))?;
    post::run_process_somatic(&path, bytes.as_slice(), &cfg)
}

fn run_readcounts_cmd(args: &[String]) -> Result<(), String> {
    let mut cfg = ReadcountsConfig::default();
    let mut input_path: Option<String> = None;
    let mut device = DeviceMode::Cpu;
    let mut simd_req = simd::VS_SIMD_AUTO;

    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "-h" | "--help" => {
                print_main_help();
                return Ok(());
            }
            "--variants-file" => {
                cfg.variants_file = Some(next_arg(args, &mut i, a)?.to_string());
            }
            "--output-file" => {
                cfg.output_file = Some(next_arg(args, &mut i, a)?.to_string());
            }
            "--min-coverage" => {
                cfg.min_coverage = next_arg(args, &mut i, a)?
                    .parse()
                    .map_err(|_| format!("invalid integer for {a}"))?;
            }
            "--min-base-qual" => {
                let q: u32 = next_arg(args, &mut i, a)?
                    .parse()
                    .map_err(|_| format!("invalid integer for {a}"))?;
                cfg.min_base_qual = q.min(93) as u8;
            }
            "--device" => {
                device = parse_device_mode(next_arg(args, &mut i, a)?)?;
            }
            "--gpu" => {
                device = if parse_bool_01(next_arg(args, &mut i, a)?, a)? {
                    DeviceMode::Gpu
                } else {
                    DeviceMode::Cpu
                };
            }
            "--simd" => {
                simd_req = parse_simd_mode(next_arg(args, &mut i, a)?)?;
            }
            "-t" | "--threads" => {
                let _ = next_arg(args, &mut i, a)?;
            }
            _ if a.starts_with('-') && a != "-" => return Err(format!("unknown option '{a}'")),
            _ => {
                if input_path.is_none() {
                    input_path = Some(a.to_string());
                } else {
                    return Err(format!("unexpected argument '{a}'"));
                }
            }
        }
        i += 1;
    }

    simd::init_simd(simd_req);
    let _gpu = init_device(device)?;
    let input = load_input_or_stdin(input_path.as_deref())?;

    let (tot, rep) = if let Some(ref out_p) = cfg.output_file {
        let f = File::create(out_p).map_err(|e| format!("failed to create '{out_p}': {e}"))?;
        let mut w = BufWriter::with_capacity(256 * 1024, f);
        let r = post::run_readcounts(input.as_slice(), &cfg, &mut w)?;
        w.flush().map_err(|e| format!("flush error: {e}"))?;
        r
    } else {
        let stdout = io::stdout();
        let mut w = BufWriter::with_capacity(256 * 1024, stdout.lock());
        let r = post::run_readcounts(input.as_slice(), &cfg, &mut w)?;
        w.flush().map_err(|e| format!("flush error: {e}"))?;
        r
    };

    eprintln!("{tot} positions in pileup file");
    eprintln!("{rep} met minimum coverage");
    Ok(())
}

fn dispatch(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        print_main_help();
        return Ok(());
    }
    match args[0].as_str() {
        "-h" | "--help" | "help" => {
            print_main_help();
            Ok(())
        }
        "-V" | "--version" | "version" => {
            simd::init_simd(simd::VS_SIMD_AUTO);
            println!("varscan-fast {VERSION} (simd={})", simd::active_simd_name());
            Ok(())
        }
        "mpileup2snp" => run_caller_cmd(CallMode::Mpileup2Snp, &args[1..]),
        "mpileup2indel" => run_caller_cmd(CallMode::Mpileup2Indel, &args[1..]),
        "mpileup2cns" => run_caller_cmd(CallMode::Mpileup2Cns, &args[1..]),
        "pileup2snp" => run_caller_cmd(CallMode::Pileup2Snp, &args[1..]),
        "pileup2indel" => run_caller_cmd(CallMode::Pileup2Indel, &args[1..]),
        "pileup2cns" => run_caller_cmd(CallMode::Pileup2Cns, &args[1..]),
        "somatic" => run_somatic_cmd(&args[1..]),
        "filter" => run_filter_cmd(&args[1..]),
        "processSomatic" => run_process_somatic_cmd(&args[1..]),
        "readcounts" => run_readcounts_cmd(&args[1..]),
        other => Err(format!(
            "unknown VarScan command '{other}' (run with --help for supported commands)"
        )),
    }
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if let Err(msg) = dispatch(&args) {
        eprintln!("varscan-fast: error: {msg}");
        process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_simd_scalar_avx2_parity_on_edge_cases() {
        let cases: &[(&[u8], &[u8], u8)] = &[
            (b"..........,,,,,,,,,,", b"IIIIIIIIIIIIIIIIIIII", 48),
            (
                b"^].^].^].....$,,,,,^]G$GGGGggggg$",
                b"IIIIIIIIIIIIIIIIIIIIIIIIIIIIII",
                48,
            ),
            (
                &[b'.'; 137],
                &[b'I'; 137],
                48,
            ),
            (
                b".....,,,,,AAAAaaaaCCCCccccGGGGggggTTTTtttt****NNNNnnnn..........,,,,,,,,,,AAAAAaaaaaCCCCCcccccGGGGGgggggTTTTTttttt",
                b"IIIIIIIIII5555!!!!IIII5555!!!!IIII5555!!!!IIII5555!!!!IIIIIIIIIIIIIIIIIIII55555!!!!!55555!!!!!55555!!!!!55555!!!!!",
                48,
            ),
            (
                b".....,,,,,..+2AT.+2AT,+2at",
                b"IIIIIIIIIIIIIIIIII",
                48,
            ),
        ];

        for &(b, q, mq) in cases {
            let s = simd::scan_pileup_scalar(b, q, mq);
            #[cfg(target_arch = "x86_64")]
            {
                if simd::init_simd(simd::VS_SIMD_AVX2) >= simd::VS_SIMD_AVX2 {
                    let a2 = simd::scan_pileup_avx2(b, q, mq);
                    assert_eq!(s, a2, "AVX2 mismatch on {:?}", std::str::from_utf8(b));
                }
            }
            simd::init_simd(simd::VS_SIMD_AUTO);
            let auto = simd::scan_pileup_fast(b, q, mq);
            assert_eq!(s, auto, "AUTO SIMD mismatch on {:?}", std::str::from_utf8(b));
        }
    }

    #[test]
    fn test_fisher_exact_values() {
        simd::init_simd(simd::VS_SIMD_AUTO);
        let p1 = simd::fisher_var_pval(10, 10);
        assert!((p1 - 2.1795989537924546e-4).abs() < 1e-12, "p1={p1}");
        let p2 = simd::fisher_var_pval(0, 20);
        assert!((p2 - 7.254444626e-12).abs() < 1e-17, "p2={p2}");
        let p3 = simd::fisher_var_pval(5, 10);
        assert!((p3 - 9.995002498750624e-5).abs() < 1e-12, "p3={p3}");
        let pr = simd::fisher_right_tail(10, 10, 10, 10);
        assert!((pr - 0.6238144327180386).abs() < 1e-12, "pr={pr}");
        let pl = simd::fisher_left_tail(10, 10, 19, 1);
        assert!((pl - 0.0016710258645742156).abs() < 1e-12, "pl={pl}");
        let psf = simd::fisher_left_tail(15, 15, 15, 0);
        assert!((psf - 4.497888e-4).abs() < 1e-7, "psf={psf}");
    }

    #[test]
    fn test_formatters_and_iupac() {
        assert_eq!(stats::format_pct(0.5), "50%");
        assert_eq!(stats::format_pct(1.0), "100%");
        assert_eq!(stats::format_pct(0.0), "0%");
        assert_eq!(stats::format_pct(1.0 / 3.0), "33.33%");
        assert_eq!(stats::format_pct(8.0 / 21.0), "38.1%");
        assert_eq!(stats::format_sci(1.0), "1E0");
        assert_eq!(stats::format_sci(2.17959895e-4), "2.1796E-4");
        assert_eq!(stats::format_sci(9.9950025e-5), "9.995E-5");
        assert_eq!(stats::iupac_code(b'A', b'G'), b'R');
        assert_eq!(stats::iupac_code(b'C', b'T'), b'Y');
        assert_eq!(stats::iupac_code(b'G', b'T'), b'K');
        assert_eq!(stats::iupac_code(b'A', b'C'), b'M');
        assert_eq!(stats::iupac_code(b'C', b'G'), b'S');
        assert_eq!(stats::iupac_code(b'A', b'T'), b'W');
        assert_eq!(stats::wt_gq(8, 0), 14);
        assert_eq!(stats::wt_gq(10, 0), 17);
        assert_eq!(stats::wt_gq(20, 0), 36);
        assert_eq!(stats::wt_gq(21, 0), 40);
        assert_eq!(stats::wt_gq(50, 0), 92);
        assert_eq!(stats::wt_gq(43, 10), 33);
        assert_eq!(stats::wt_gq(12, 2), 12);
    }

    #[test]
    fn test_pileup_indel_parser() {
        simd::init_simd(simd::VS_SIMD_AUTO);
        let t = pileup::parse_sample(
            20,
            b'A',
            b".....,,,,,..+2AT.+2AT.+2AT,+2at,+2at,+2at.+2AT,+2at..",
            b"IIIIIIIIIIIIIIIIIIIII",
            15,
        );
        let bv = t.best_variant();
        assert_eq!(bv.reads1, 13);
        assert_eq!(bv.reads2, 8);
        assert_eq!(bv.allele.format_var(), "+AT");
        assert_eq!(bv.reads2_plus, 4);
        assert_eq!(bv.reads2_minus, 4);
    }

    #[test]
    fn test_gzip_decompressor() {
        // Minimal valid gzip of "hello\n" (stored/fixed deflate)
        let gz: &[u8] = &[
            0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x03, 0xcb, 0x48, 0xcd, 0xc9,
            0xc9, 0xe7, 0x02, 0x00, 0x20, 0x30, 0x3a, 0x36, 0x06, 0x00, 0x00, 0x00,
        ];
        assert!(gzip::is_gzip(gz));
        let dec = gzip::decompress_gzip(gz).expect("valid gzip");
        assert_eq!(dec, b"hello\n");
        assert!(gzip::decompress_gzip(&gz[..gz.len() - 4]).is_err());
    }
}
