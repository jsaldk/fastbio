//! Drop-in CLI parser for NCBI BLAST+ 2.9.0 `segmasker` and `dustmasker` + FastBio controls.

use crate::simd::SimdLevel;
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Program {
    Segmasker,
    Dustmasker,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutFmt {
    Interval,
    Fasta,
    MaskInfoAsn1Text,
    SeqLocAsn1Text,
    Acclist,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceMode {
    Cpu,
    Gpu,
    Auto,
}

#[derive(Clone, Debug)]
pub struct Config {
    pub program: Program,
    pub input: String,
    pub output: String,
    pub infmt: String,
    pub outfmt: OutFmt,
    pub parse_seqids: bool,
    // SEG params
    pub seg_window: usize,
    pub seg_locut: f64,
    pub seg_hicut: f64,
    // DUST params
    pub dust_window: usize,
    pub dust_level: usize,
    pub dust_linker: usize,
    // FastBio runtime controls
    pub threads: usize,
    pub device: DeviceMode,
    pub simd_override: Option<SimdLevel>,
    pub print_help: bool,
    pub print_version: bool,
}

impl Config {
    pub fn default_for(program: Program) -> Self {
        Self {
            program,
            input: "-".to_string(),
            output: "-".to_string(),
            infmt: "fasta".to_string(),
            outfmt: OutFmt::Interval,
            parse_seqids: false,
            seg_window: 12,
            seg_locut: 2.2,
            seg_hicut: 2.5,
            dust_window: 64,
            dust_level: 20,
            dust_linker: 1,
            threads: 1,
            device: DeviceMode::Cpu,
            simd_override: None,
            print_help: false,
            print_version: false,
        }
    }
}

pub fn detect_program_from_argv0(argv0: &str) -> Program {
    let base = Path::new(argv0)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(argv0)
        .to_ascii_lowercase();
    if base.contains("dust") {
        Program::Dustmasker
    } else {
        Program::Segmasker
    }
}

pub fn parse_args(args: &[String]) -> Result<Config, String> {
    let argv0 = args.first().map(|s| s.as_str()).unwrap_or("blastmask-fast");
    let mut program = detect_program_from_argv0(argv0);

    // Pre-scan for `--program` so program-specific defaults & validation apply cleanly.
    let mut i = 1;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "--program" {
            let val = args
                .get(i + 1)
                .ok_or_else(|| "missing value for --program (expected segmasker|dustmasker)".to_string())?;
            program = parse_program(val)?;
            i += 2;
            continue;
        } else if let Some(val) = a.strip_prefix("--program=") {
            program = parse_program(val)?;
        }
        i += 1;
    }

    let mut cfg = Config::default_for(program);
    let mut window_set = false;
    let mut locut_set = false;
    let mut hicut_set = false;
    let mut level_set = false;
    let mut linker_set = false;

    i = 1;
    while i < args.len() {
        let arg = args[i].as_str();
        match arg {
            "-h" | "-help" | "--help" => {
                cfg.print_help = true;
                return Ok(cfg);
            }
            "-version" | "--version" | "-version-full" => {
                cfg.print_version = true;
                return Ok(cfg);
            }
            "--program" => {
                i += 2;
                continue;
            }
            s if s.starts_with("--program=") => {
                i += 1;
                continue;
            }
            "-in" => {
                cfg.input = next_val(args, &mut i, "-in")?;
            }
            "-out" => {
                cfg.output = next_val(args, &mut i, "-out")?;
            }
            "-infmt" => {
                let v = next_val(args, &mut i, "-infmt")?;
                if v != "fasta" {
                    return Err(format!(
                        "unsupported -infmt `{v}` (blastmask-fast supports `fasta`, including auto-detected .gz)"
                    ));
                }
                cfg.infmt = v;
            }
            "-outfmt" => {
                let v = next_val(args, &mut i, "-outfmt")?;
                cfg.outfmt = match v.as_str() {
                    "interval" => OutFmt::Interval,
                    "fasta" => OutFmt::Fasta,
                    "maskinfo_asn1_text" => OutFmt::MaskInfoAsn1Text,
                    "seqloc_asn1_text" => OutFmt::SeqLocAsn1Text,
                    "acclist" => OutFmt::Acclist,
                    _ => {
                        return Err(format!(
                            "invalid -outfmt `{v}` (expected interval|fasta|maskinfo_asn1_text|seqloc_asn1_text|acclist)"
                        ));
                    }
                };
            }
            "-parse_seqids" => {
                cfg.parse_seqids = true;
            }
            "-window" => {
                let v = next_val(args, &mut i, "-window")?;
                let w: usize = v
                    .parse()
                    .map_err(|_| format!("invalid integer for -window: `{v}`"))?;
                if w == 0 {
                    return Err("-window must be > 0".to_string());
                }
                match cfg.program {
                    Program::Segmasker => cfg.seg_window = w,
                    Program::Dustmasker => {
                        if w < 3 {
                            return Err("dustmasker -window must be >= 3".to_string());
                        }
                        cfg.dust_window = w;
                    }
                }
                window_set = true;
            }
            "-locut" => {
                if cfg.program != Program::Segmasker {
                    return Err("-locut is only valid for segmasker".to_string());
                }
                let v = next_val(args, &mut i, "-locut")?;
                let x: f64 = v
                    .parse()
                    .map_err(|_| format!("invalid float for -locut: `{v}`"))?;
                if !x.is_finite() || x < 0.0 {
                    return Err(format!("invalid -locut `{v}`: must be finite and >= 0"));
                }
                cfg.seg_locut = x;
                locut_set = true;
            }
            "-hicut" => {
                if cfg.program != Program::Segmasker {
                    return Err("-hicut is only valid for segmasker".to_string());
                }
                let v = next_val(args, &mut i, "-hicut")?;
                let x: f64 = v
                    .parse()
                    .map_err(|_| format!("invalid float for -hicut: `{v}`"))?;
                if !x.is_finite() || x < 0.0 {
                    return Err(format!("invalid -hicut `{v}`: must be finite and >= 0"));
                }
                cfg.seg_hicut = x;
                hicut_set = true;
            }
            "-level" => {
                if cfg.program != Program::Dustmasker {
                    return Err("-level is only valid for dustmasker".to_string());
                }
                let v = next_val(args, &mut i, "-level")?;
                let lv: usize = v
                    .parse()
                    .map_err(|_| format!("invalid integer for -level: `{v}`"))?;
                if lv == 0 {
                    return Err("dustmasker -level must be > 0".to_string());
                }
                cfg.dust_level = lv;
                level_set = true;
            }
            "-linker" => {
                if cfg.program != Program::Dustmasker {
                    return Err("-linker is only valid for dustmasker".to_string());
                }
                let v = next_val(args, &mut i, "-linker")?;
                let lk: usize = v
                    .parse()
                    .map_err(|_| format!("invalid integer for -linker: `{v}`"))?;
                cfg.dust_linker = lk;
                linker_set = true;
            }
            "-t" | "--threads" => {
                let v = next_val(args, &mut i, arg)?;
                let t: usize = v
                    .parse()
                    .map_err(|_| format!("invalid integer for {arg}: `{v}`"))?;
                if t == 0 {
                    return Err(format!("{arg} must be >= 1"));
                }
                cfg.threads = t;
            }
            s if s.starts_with("--threads=") => {
                let v = &s["--threads=".len()..];
                let t: usize = v
                    .parse()
                    .map_err(|_| format!("invalid integer for --threads: `{v}`"))?;
                if t == 0 {
                    return Err("--threads must be >= 1".to_string());
                }
                cfg.threads = t;
            }
            "--device" => {
                let v = next_val(args, &mut i, "--device")?;
                cfg.device = parse_device(&v)?;
            }
            s if s.starts_with("--device=") => {
                cfg.device = parse_device(&s["--device=".len()..])?;
            }
            "--gpu" => {
                let v = next_val(args, &mut i, "--gpu")?;
                cfg.device = parse_gpu_flag(&v)?;
            }
            s if s.starts_with("--gpu=") => {
                cfg.device = parse_gpu_flag(&s["--gpu=".len()..])?;
            }
            "--simd" => {
                let v = next_val(args, &mut i, "--simd")?;
                cfg.simd_override = parse_simd(&v)?;
            }
            s if s.starts_with("--simd=") => {
                cfg.simd_override = parse_simd(&s["--simd=".len()..])?;
            }
            other => {
                return Err(format!("unknown or unexpected argument: `{other}`"));
            }
        }
        i += 1;
    }

    let _ = (window_set, level_set, linker_set);
    if cfg.program == Program::Segmasker {
        if locut_set && !hicut_set && cfg.seg_locut > cfg.seg_hicut {
            cfg.seg_hicut = cfg.seg_locut;
        }
        if cfg.seg_hicut < cfg.seg_locut {
            return Err(format!(
                "segmasker -hicut ({}) must be >= -locut ({})",
                cfg.seg_hicut, cfg.seg_locut
            ));
        }
        if cfg.seg_window > 4096 {
            return Err(format!("segmasker -window {} exceeds maximum 4096", cfg.seg_window));
        }
    } else if cfg.dust_window > 1024 {
        return Err(format!("dustmasker -window {} exceeds maximum 1024", cfg.dust_window));
    }

    Ok(cfg)
}

fn next_val(args: &[String], i: &mut usize, flag: &str) -> Result<String, String> {
    *i += 1;
    args.get(*i)
        .cloned()
        .ok_or_else(|| format!("missing value for {flag}"))
}

fn parse_program(v: &str) -> Result<Program, String> {
    match v {
        "segmasker" | "seg" => Ok(Program::Segmasker),
        "dustmasker" | "dust" => Ok(Program::Dustmasker),
        _ => Err(format!(
            "invalid --program `{v}` (expected segmasker|dustmasker)"
        )),
    }
}

fn parse_device(v: &str) -> Result<DeviceMode, String> {
    match v {
        "cpu" => Ok(DeviceMode::Cpu),
        "gpu" => Ok(DeviceMode::Gpu),
        "auto" => Ok(DeviceMode::Auto),
        _ => Err(format!("invalid --device `{v}` (expected cpu|gpu|auto)")),
    }
}

fn parse_gpu_flag(v: &str) -> Result<DeviceMode, String> {
    match v {
        "0" | "false" => Ok(DeviceMode::Cpu),
        "1" | "true" => Ok(DeviceMode::Gpu),
        _ => Err(format!("invalid --gpu `{v}` (expected 0|1)")),
    }
}

fn parse_simd(v: &str) -> Result<Option<SimdLevel>, String> {
    match v {
        "auto" => Ok(None),
        "avx512" => Ok(Some(SimdLevel::Avx512)),
        "avx2" => Ok(Some(SimdLevel::Avx2)),
        "scalar" => Ok(Some(SimdLevel::Scalar)),
        _ => Err(format!(
            "invalid --simd `{v}` (expected auto|avx512|avx2|scalar)"
        )),
    }
}

pub fn help_text(program: Program) -> String {
    match program {
        Program::Segmasker => {
            "USAGE\n  segmasker [-in input_file_name] [-out output_file_name] [-infmt fasta]\n\
             \x20   [-outfmt interval|fasta|maskinfo_asn1_text|seqloc_asn1_text|acclist]\n\
             \x20   [-window integer_value] [-locut float_value] [-hicut float_value]\n\
             \x20   [-parse_seqids] [-version] [-version-full]\n\
             \x20   [-t|--threads N] [--device cpu|gpu|auto] [--gpu 0|1] [--simd auto|avx512|avx2|scalar]\n\n\
             DESCRIPTION\n  blastmask-fast v0.2.0 — Low complexity protein masker (Wootton & Federhen 1993 SEG)\n"
                .to_string()
        }
        Program::Dustmasker => {
            "USAGE\n  dustmasker [-in input_file_name] [-out output_file_name] [-infmt fasta]\n\
             \x20   [-outfmt interval|fasta|maskinfo_asn1_text|seqloc_asn1_text|acclist]\n\
             \x20   [-window window_size] [-level level] [-linker linker]\n\
             \x20   [-parse_seqids] [-version] [-version-full]\n\
             \x20   [-t|--threads N] [--device cpu|gpu|auto] [--gpu 0|1] [--simd auto|avx512|avx2|scalar]\n\n\
             DESCRIPTION\n  blastmask-fast v0.2.0 — Low complexity DNA masker (Morgulis et al. 2006 SDUST)\n"
                .to_string()
        }
    }
}

pub fn version_text(program: Program) -> String {
    match program {
        Program::Segmasker => "segmasker: 1.0.0 (blastmask-fast 0.2.0)\n".to_string(),
        Program::Dustmasker => "dustmasker: 1.0.0 (blastmask-fast 0.2.0)\n".to_string(),
    }
}
