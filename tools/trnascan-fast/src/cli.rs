//! Full upstream tRNAscan-SE CLI parser + FastBio extensions (--device, --gpu, --simd, --thread).
//! Strictly fail-closed on invalid/missing arguments, conflicting domain flags, or invalid cutoffs.

use crate::simd::SimdMode;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DomainMode {
    Eukaryotic,
    Bacterial,
    Archaeal,
    Organellar,
    General,
}

impl DomainMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::Eukaryotic => "Eukaryotic",
            Self::Bacterial => "Bacterial",
            Self::Archaeal => "Archaeal",
            Self::Organellar => "Organellar",
            Self::General => "General",
        }
    }

    pub fn model_name(self) -> &'static str {
        match self {
            Self::Eukaryotic => "trnascan-fast-euk",
            Self::Bacterial => "trnascan-fast-bact",
            Self::Archaeal => "trnascan-fast-arch",
            Self::Organellar => "trnascan-fast-org",
            Self::General => "trnascan-fast-gen",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceMode {
    Cpu,
    Gpu,
    Auto,
}

#[derive(Debug, Clone)]
pub struct CliConfig {
    pub input_files: Vec<String>,
    pub domain: DomainMode,
    pub domain_explicit: bool,
    pub cov_only: bool,
    pub legacy_mode: bool,
    pub show_hmm_2str: bool,
    pub disable_pseudo: bool,
    pub out_file: Option<String>,
    pub struct_file: Option<String>,
    pub stats_file: Option<String>,
    pub log_file: Option<String>,
    pub missed_file: Option<String>,
    pub first_pass_file: Option<String>,
    pub false_pos_file: Option<String>,
    pub acedb_format: bool,
    pub brief: bool,
    pub quiet: bool,
    pub overwrite_quiet: bool,
    pub show_codons: bool,
    pub show_origin: bool,
    pub prefix: Option<String>,
    pub score_cutoff: f64,
    pub max_intron_len: usize,
    pub padding: usize,
    pub gcode_file: Option<String>,
    pub cm_file: Option<String>,
    pub name_filter: Option<String>,
    pub start_from: Option<String>,
    pub threads: usize,
    pub device: DeviceMode,
    pub gpu_id: i32,
    pub simd: SimdMode,
    pub show_help: bool,
    pub show_version: bool,
}

impl Default for CliConfig {
    fn default() -> Self {
        Self {
            input_files: Vec::new(),
            domain: DomainMode::Eukaryotic,
            domain_explicit: false,
            cov_only: false,
            legacy_mode: false,
            show_hmm_2str: false,
            disable_pseudo: false,
            out_file: None,
            struct_file: None,
            stats_file: None,
            log_file: None,
            missed_file: None,
            first_pass_file: None,
            false_pos_file: None,
            acedb_format: false,
            brief: false,
            quiet: false,
            overwrite_quiet: false,
            show_codons: false,
            show_origin: false,
            prefix: None,
            score_cutoff: 20.0,
            max_intron_len: 116,
            padding: 7,
            gcode_file: None,
            cm_file: None,
            name_filter: None,
            start_from: None,
            threads: 1,
            device: DeviceMode::Cpu,
            gpu_id: 0,
            simd: SimdMode::Auto,
            show_help: false,
            show_version: false,
        }
    }
}

pub fn help_text() -> &'static str {
    "trnascan-fast v0.2.0 (clean-room drop-in acceleration for tRNAscan-SE)\n\
\n\
Usage: trnascan-fast [options] <FASTA file(s)>\n\
\n\
Search Mode options:\n\
  -E              : search for eukaryotic tRNAs (default)\n\
  -B or -P        : search for bacterial tRNAs\n\
  -A              : search for archaeal tRNAs\n\
  -O              : search for organellar (mitochondrial/chloroplast) tRNAs\n\
  -G              : use general tRNA model (all 3 domains)\n\
  -C              : high-sensitivity covariance scan mode\n\
  -H              : show both primary (HMM) and secondary (2'Str) score components\n\
  -D              : disable pseudogene checking\n\
  -L [length]     : set max intron+variable length (default=116) or legacy scan mode\n\
\n\
Output options:\n\
  -o <file>       : save final results in <file> (default: stdout)\n\
  -f <file>       : save tRNA secondary structures to <file>\n\
  -m <file>       : save statistics summary for run in <file>\n\
  -a              : output results in ACeDB format instead of tabular format\n\
  -b              : brief output format (no column headers)\n\
  -q              : quiet mode (suppress banner/progress)\n\
  -Q              : overwrite pre-existing output files without prompting\n\
  -N              : output corresponding codons instead of tRNA anticodons\n\
  -y              : show origin of first-pass hits\n\
  -p <label>      : use <label> prefix for '#' default output file names\n\
  -l <file>       : save progress log to <file>\n\
  -M <file/model> : save sequences with no tRNA hits or load custom .cm model\n\
\n\
Cutoffs & Filters:\n\
  -X <score>      : set cutoff score (in bits) for reporting tRNAs (default=20.0)\n\
  -g <file>       : use alternate genetic code table in <file>\n\
  -c <file>       : use alternate covariance model file (.cm)\n\
  -z <number>     : candidate window padding (default=7)\n\
  -n <EXPR>       : search only sequences with names matching wildcard <EXPR>\n\
  -s <EXPR>       : start searching at sequence matching wildcard <EXPR>\n\
\n\
Acceleration & Runtime options:\n\
  --thread <N>, -t <N>     : number of CPU worker threads (default=1)\n\
  --device cpu|gpu|auto    : execution backend (default=cpu, 0 MiB VRAM)\n\
  --gpu 0|1                : enable (1) or disable (0) GPU Stage 1 scanning\n\
  --gpu-id <ID>            : CUDA device index (default=0)\n\
  --simd auto|avx512|avx2|scalar : force CPU SIMD backend\n\
  -h, --help               : print this help message\n\
  --version                : print version information\n"
}

fn set_domain(cfg: &mut CliConfig, mode: DomainMode) -> Result<(), String> {
    if cfg.domain_explicit && cfg.domain != mode {
        return Err(format!(
            "conflicting domain mode flags: cannot combine {} and {}",
            cfg.domain.label(),
            mode.label()
        ));
    }
    cfg.domain = mode;
    cfg.domain_explicit = true;
    Ok(())
}

fn require_arg(args: &[String], i: &mut usize, flag: &str) -> Result<String, String> {
    if *i + 1 >= args.len() {
        return Err(format!("option '{flag}' requires an argument"));
    }
    *i += 1;
    Ok(args[*i].clone())
}

pub fn parse_args(args: &[String]) -> Result<CliConfig, String> {
    let mut cfg = CliConfig::default();
    if args.is_empty() {
        return Err("missing input FASTA file (use -h for help)".into());
    }

    let mut i = 0usize;
    let mut stop_flags = false;
    while i < args.len() {
        let a = &args[i];
        if !stop_flags && a == "--" {
            stop_flags = true;
            i += 1;
            continue;
        }
        if !stop_flags && a.starts_with("--") {
            if a == "--help" {
                cfg.show_help = true;
                return Ok(cfg);
            } else if a == "--version" {
                cfg.show_version = true;
                return Ok(cfg);
            } else if a == "--thread" || a == "--threads" {
                let v = require_arg(args, &mut i, a)?;
                let n: usize = v
                    .parse()
                    .map_err(|_| format!("invalid thread count '{v}' for {a}"))?;
                if n == 0 {
                    return Err(format!("thread count for {a} must be >= 1"));
                }
                cfg.threads = n;
            } else if let Some(v) = a.strip_prefix("--thread=").or_else(|| a.strip_prefix("--threads=")) {
                let n: usize = v
                    .parse()
                    .map_err(|_| format!("invalid thread count '{v}'"))?;
                if n == 0 {
                    return Err("thread count must be >= 1".into());
                }
                cfg.threads = n;
            } else if a == "--device" {
                let v = require_arg(args, &mut i, a)?;
                cfg.device = parse_device(&v)?;
            } else if let Some(v) = a.strip_prefix("--device=") {
                cfg.device = parse_device(v)?;
            } else if a == "--gpu" {
                let v = require_arg(args, &mut i, a)?;
                cfg.device = parse_gpu_flag(&v)?;
            } else if let Some(v) = a.strip_prefix("--gpu=") {
                cfg.device = parse_gpu_flag(v)?;
            } else if a == "--gpu-id" {
                let v = require_arg(args, &mut i, a)?;
                let id: i32 = v
                    .parse()
                    .map_err(|_| format!("invalid --gpu-id '{v}'"))?;
                if id < 0 {
                    return Err("--gpu-id must be >= 0".into());
                }
                cfg.gpu_id = id;
            } else if let Some(v) = a.strip_prefix("--gpu-id=") {
                let id: i32 = v
                    .parse()
                    .map_err(|_| format!("invalid --gpu-id '{v}'"))?;
                if id < 0 {
                    return Err("--gpu-id must be >= 0".into());
                }
                cfg.gpu_id = id;
            } else if a == "--simd" {
                let v = require_arg(args, &mut i, a)?;
                cfg.simd = SimdMode::parse(&v)?;
            } else if let Some(v) = a.strip_prefix("--simd=") {
                cfg.simd = SimdMode::parse(v)?;
            } else if a == "--brief" {
                cfg.brief = true;
            } else if a == "--quiet" {
                cfg.quiet = true;
            } else if a == "--forceow" {
                cfg.overwrite_quiet = true;
            } else if a == "--detail" {
                cfg.show_hmm_2str = true;
            } else if a == "--nopseudo" {
                cfg.disable_pseudo = true;
            } else if a == "--legacy" {
                cfg.legacy_mode = true;
            } else if a == "--bact" {
                set_domain(&mut cfg, DomainMode::Bacterial)?;
            } else if a == "--arch" {
                set_domain(&mut cfg, DomainMode::Archaeal)?;
            } else if a == "--euk" {
                set_domain(&mut cfg, DomainMode::Eukaryotic)?;
            } else if a == "--general" {
                set_domain(&mut cfg, DomainMode::General)?;
            } else if a == "--organellar" {
                set_domain(&mut cfg, DomainMode::Organellar)?;
            } else {
                return Err(format!("unrecognized option '{a}'"));
            }
            i += 1;
            continue;
        }

        if !stop_flags && a.starts_with('-') && a.len() >= 2 {
            match a.as_str() {
                "-h" => {
                    cfg.show_help = true;
                    return Ok(cfg);
                }
                "-B" | "-P" => set_domain(&mut cfg, DomainMode::Bacterial)?,
                "-A" => set_domain(&mut cfg, DomainMode::Archaeal)?,
                "-E" => set_domain(&mut cfg, DomainMode::Eukaryotic)?,
                "-G" => set_domain(&mut cfg, DomainMode::General)?,
                "-O" => set_domain(&mut cfg, DomainMode::Organellar)?,
                "-C" => cfg.cov_only = true,
                "-H" => cfg.show_hmm_2str = true,
                "-D" => cfg.disable_pseudo = true,
                "-a" => cfg.acedb_format = true,
                "-b" => cfg.brief = true,
                "-q" => cfg.quiet = true,
                "-Q" => cfg.overwrite_quiet = true,
                "-N" => cfg.show_codons = true,
                "-y" => cfg.show_origin = true,
                "-d" | "-T" | "-K" => {}
                "-L" => {
                    // Support both `-L <max_intron_len>` (1.23) and `-L` (2.0 legacy)
                    if i + 1 < args.len() {
                        if let Ok(len) = args[i + 1].parse::<usize>() {
                            if len == 0 || len > 2000 {
                                return Err(format!(
                                    "invalid -L max intron length '{len}' (expected 1..=2000)"
                                ));
                            }
                            cfg.max_intron_len = len;
                            i += 1;
                        } else {
                            cfg.legacy_mode = true;
                        }
                    } else {
                        cfg.legacy_mode = true;
                    }
                }
                "-t" => {
                    let v = require_arg(args, &mut i, "-t")?;
                    if matches!(v.as_str(), "R" | "r" | "S" | "s") {
                        // Legacy tRNAscan 1.3 relaxed/strict mode parameter
                    } else {
                        let n: usize = v.parse().map_err(|_| {
                            format!("invalid argument '{v}' for -t (expected thread count >= 1 or R/S)")
                        })?;
                        if n == 0 {
                            return Err("thread count for -t must be >= 1".into());
                        }
                        cfg.threads = n;
                    }
                }
                "-o" => cfg.out_file = Some(require_arg(args, &mut i, "-o")?),
                "-f" => cfg.struct_file = Some(require_arg(args, &mut i, "-f")?),
                "-m" => cfg.stats_file = Some(require_arg(args, &mut i, "-m")?),
                "-l" => cfg.log_file = Some(require_arg(args, &mut i, "-l")?),
                "-p" => cfg.prefix = Some(require_arg(args, &mut i, "-p")?),
                "-g" => cfg.gcode_file = Some(require_arg(args, &mut i, "-g")?),
                "-c" => cfg.cm_file = Some(require_arg(args, &mut i, "-c")?),
                "-r" => cfg.first_pass_file = Some(require_arg(args, &mut i, "-r")?),
                "-F" => cfg.false_pos_file = Some(require_arg(args, &mut i, "-F")?),
                "-M" => {
                    let v = require_arg(args, &mut i, "-M")?;
                    if v.ends_with(".cm") {
                        cfg.cm_file = Some(v);
                    } else if matches!(v.to_ascii_lowercase().as_str(), "mammal" | "vert") {
                        set_domain(&mut cfg, DomainMode::Organellar)?;
                    } else {
                        cfg.missed_file = Some(v);
                    }
                }
                "-X" => {
                    let v = require_arg(args, &mut i, "-X")?;
                    let sc: f64 = v
                        .parse()
                        .map_err(|_| format!("invalid score cutoff '{v}' for -X"))?;
                    if !sc.is_finite() || !(-100.0..=500.0).contains(&sc) {
                        return Err(format!("score cutoff '{sc}' out of valid range [-100, 500]"));
                    }
                    cfg.score_cutoff = sc;
                }
                "-z" => {
                    let v = require_arg(args, &mut i, "-z")?;
                    let pad: usize = v
                        .parse()
                        .map_err(|_| format!("invalid padding '{v}' for -z"))?;
                    cfg.padding = pad;
                }
                "-I" => {
                    let v = require_arg(args, &mut i, "-I")?;
                    let _: f64 = v
                        .parse()
                        .map_err(|_| format!("invalid intermediate cutoff '{v}' for -I"))?;
                }
                "-n" => cfg.name_filter = Some(require_arg(args, &mut i, "-n")?),
                "-s" => cfg.start_from = Some(require_arg(args, &mut i, "-s")?),
                "-e" | "-V" | "-u" | "-v" => {
                    let _ = require_arg(args, &mut i, a)?;
                }
                _ => {
                    // Support bundled boolean short flags such as `-BqQ` or `-Aqb`
                    let chars: Vec<char> = a[1..].chars().collect();
                    if chars.len() > 1
                        && chars
                            .iter()
                            .all(|c| matches!(c, 'B' | 'P' | 'A' | 'E' | 'G' | 'O' | 'C' | 'H' | 'D' | 'a' | 'b' | 'q' | 'Q' | 'N' | 'y' | 'd' | 'T' | 'K'))
                    {
                        for c in chars {
                            match c {
                                'B' | 'P' => set_domain(&mut cfg, DomainMode::Bacterial)?,
                                'A' => set_domain(&mut cfg, DomainMode::Archaeal)?,
                                'E' => set_domain(&mut cfg, DomainMode::Eukaryotic)?,
                                'G' => set_domain(&mut cfg, DomainMode::General)?,
                                'O' => set_domain(&mut cfg, DomainMode::Organellar)?,
                                'C' => cfg.cov_only = true,
                                'H' => cfg.show_hmm_2str = true,
                                'D' => cfg.disable_pseudo = true,
                                'a' => cfg.acedb_format = true,
                                'b' => cfg.brief = true,
                                'q' => cfg.quiet = true,
                                'Q' => cfg.overwrite_quiet = true,
                                'N' => cfg.show_codons = true,
                                'y' => cfg.show_origin = true,
                                'd' | 'T' | 'K' => {}
                                _ => {}
                            }
                        }
                    } else {
                        return Err(format!("unrecognized option '{a}'"));
                    }
                }
            }
            i += 1;
            continue;
        }

        cfg.input_files.push(a.clone());
        i += 1;
    }

    if cfg.input_files.is_empty() {
        return Err("missing input FASTA file (use -h for help)".into());
    }

    // Resolve `#` automatic output file naming
    let base_prefix = cfg.prefix.clone().unwrap_or_else(|| {
        let p = Path::new(&cfg.input_files[0]);
        p.file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "trnascan".to_string())
    });
    if cfg.out_file.as_deref() == Some("#") {
        cfg.out_file = Some(format!("{base_prefix}.out"));
    }
    if cfg.struct_file.as_deref() == Some("#") {
        cfg.struct_file = Some(format!("{base_prefix}.ss"));
    }
    if cfg.stats_file.as_deref() == Some("#") {
        cfg.stats_file = Some(format!("{base_prefix}.stats"));
    }
    if cfg.log_file.as_deref() == Some("#") {
        cfg.log_file = Some(format!("{base_prefix}.log"));
    }

    Ok(cfg)
}

fn parse_device(v: &str) -> Result<DeviceMode, String> {
    match v.to_ascii_lowercase().as_str() {
        "cpu" => Ok(DeviceMode::Cpu),
        "gpu" | "cuda" => Ok(DeviceMode::Gpu),
        "auto" => Ok(DeviceMode::Auto),
        _ => Err(format!(
            "invalid --device '{v}' (expected cpu|gpu|auto)"
        )),
    }
}

fn parse_gpu_flag(v: &str) -> Result<DeviceMode, String> {
    match v {
        "0" | "false" | "off" => Ok(DeviceMode::Cpu),
        "1" | "true" | "on" => Ok(DeviceMode::Gpu),
        _ => Err(format!("invalid --gpu value '{v}' (expected 0|1)")),
    }
}
