//! Drop-in NCBI BLAST+ 2.9.0 CLI parser for `tblastn` and `blastx` with fail-closed validation.

use std::path::PathBuf;

use crate::gencode::Strand;
use crate::output::{parse_outfmt, OutFmtSpec};
use crate::seg::SegParams;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Tblastn,
    Blastx,
}

impl Mode {
    pub fn program_name(self) -> &'static str {
        match self {
            Mode::Tblastn => "TBLASTN",
            Mode::Blastx => "BLASTX",
        }
    }

    pub fn cli_name(self) -> &'static str {
        match self {
            Mode::Tblastn => "tblastn",
            Mode::Blastx => "blastx",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DevicePref {
    Auto,
    Cpu,
    Gpu,
}

#[derive(Clone, Debug)]
pub struct Config {
    pub mode: Mode,
    pub query: PathBuf,
    pub db: Option<String>,
    pub subject: Option<PathBuf>,
    pub out: Option<PathBuf>,
    pub outfmt: OutFmtSpec,
    pub evalue: f64,
    pub max_target_seqs: usize,
    pub max_hsps: Option<usize>,
    pub num_threads: usize,
    pub seg: Option<SegParams>,
    pub gencode: u32,
    pub word_size: usize,
    pub threshold: i32,
    pub window_size: u32,
    pub comp_based_stats: u8,
    pub matrix: String,
    pub gap_open: Option<i32>,
    pub gap_extend: Option<i32>,
    pub strand: Strand,
    pub device: DevicePref,
    pub gpu_id: i32,
    pub xdrop_ungap: f64,
    pub xdrop_gap: f64,
    pub xdrop_gap_final: f64,
    pub show_info: bool,
}

#[allow(clippy::large_enum_variant)]
pub enum CliAction {
    Run(Config),
    PrintAndExit(String),
}

pub const VERSION_STR: &str = "0.2.0";

fn help_text(mode: Mode) -> String {
    let name = mode.cli_name();
    format!(
        "{name} (tblastn-fast {VERSION_STR}, NCBI BLAST+ 2.9.0 drop-in)\n\
Usage: {name} -query <file> (-db <dbname> | -subject <file>) [options]\n\
\n\
Core options:\n\
  -query <file>              Query FASTA or FASTA.gz\n\
  -db <name>                 NCBI BLAST v4/v5 database prefix\n\
  -subject <file>            Subject FASTA or FASTA.gz\n\
  -out <file>                Output file (default: stdout)\n\
  -outfmt <spec>             6 [cols...] (tabular) or 7 [cols...] (commented tabular)\n\
  -evalue <real>             Expectation value threshold (default: 10.0)\n\
  -max_target_seqs <int>     Max aligned target sequences per query (default: 500)\n\
  -max_hsps <int>            Max HSPs per (query, subject) pair\n\
  -num_threads <int>         CPU worker threads (default: 1)\n\
  -seg <yes|no|W L H>        Query SEG low-complexity masking (default: yes)\n\
  -db_gencode <int>          Genetic code for tblastn database translation (default: 1)\n\
  -query_gencode <int>       Genetic code for blastx query translation (default: 1)\n\
  -strand <both|plus|minus>  Translated strand(s) to search (default: both)\n\
  -word_size <int>           Word size for seeding (default: 3)\n\
  -threshold <int>           Neighborhood word score threshold (default: 13 tblastn / 12 blastx)\n\
  -window_size <int>         Two-hit diagonal window size (default: 40)\n\
  -comp_based_stats <0|2>    Composition-based score adjustment (default: 2)\n\
  -matrix <name>             Scoring matrix: BLOSUM62, BLOSUM80, BLOSUM45 (default: BLOSUM62)\n\
  -gapopen <int>             Gap opening penalty (default: 11)\n\
  -gapextend <int>           Gap extension penalty (default: 1)\n\
  --device <cpu|gpu|auto>    Execution backend (default: cpu; 0 VRAM unless gpu/auto)\n\
  --gpu <0|1|N>              Enable GPU (--gpu 1) or select CUDA device index with --device gpu\n\
  --info                     Print active CPU SIMD ISA and CUDA backend info\n\
  -version                   Print version\n\
  -h, -help                  Print this help\n"
    )
}

fn parse_seg(val: &str) -> Result<Option<SegParams>, String> {
    let lower = val.trim().to_ascii_lowercase();
    if lower == "no" || lower == "false" || lower == "0" {
        return Ok(None);
    }
    if lower == "yes" || lower == "true" || lower == "1" {
        return Ok(Some(SegParams::default()));
    }
    let parts: Vec<&str> = lower.split_whitespace().collect();
    if parts.len() == 3 {
        let w: usize = parts[0]
            .parse()
            .map_err(|_| format!("Invalid -seg window '{}'", parts[0]))?;
        let lo: f64 = parts[1]
            .parse()
            .map_err(|_| format!("Invalid -seg locut '{}'", parts[1]))?;
        let hi: f64 = parts[2]
            .parse()
            .map_err(|_| format!("Invalid -seg hicut '{}'", parts[2]))?;
        return Ok(Some(SegParams {
            window: w,
            locut: lo,
            hicut: hi,
        }));
    }
    Err(format!("Unsupported -seg specification '{val}'"))
}

pub fn parse_args(args: &[String]) -> Result<CliAction, String> {
    let prog = args
        .first()
        .and_then(|s| std::path::Path::new(s).file_name())
        .and_then(|s| s.to_str())
        .unwrap_or("tblastn-fast")
        .to_ascii_lowercase();

    let mut idx = 1usize;
    let mut mode = if prog.contains("blastx") {
        Mode::Blastx
    } else {
        Mode::Tblastn
    };

    // Optional explicit subcommand: `tblastn-fast tblastn ...` or `tblastn-fast blastx ...`
    if let Some(first) = args.get(1) {
        match first.as_str() {
            "tblastn" => {
                mode = Mode::Tblastn;
                idx = 2;
            }
            "blastx" => {
                mode = Mode::Blastx;
                idx = 2;
            }
            _ => {}
        }
    }

    let mut query: Option<PathBuf> = None;
    let mut db: Option<String> = None;
    let mut subject: Option<PathBuf> = None;
    let mut out: Option<PathBuf> = None;
    let mut outfmt_raw = "6".to_string();
    let mut evalue = 10.0_f64;
    let mut max_target_seqs = 500usize;
    let mut max_hsps: Option<usize> = None;
    let mut num_threads = 1usize;
    let mut seg = Some(SegParams::default());
    let mut gencode = 1u32;
    let mut word_size = 3usize;
    let mut threshold: Option<i32> = None;
    let mut window_size = 40u32;
    let mut comp_based_stats = 2u8;
    let mut matrix = "BLOSUM62".to_string();
    let mut gap_open: Option<i32> = None;
    let mut gap_extend: Option<i32> = None;
    let mut strand = Strand::Both;
    let mut device = DevicePref::Cpu;
    let mut device_explicit = false;
    let mut gpu_id = 0i32;
    let mut xdrop_ungap = 7.0_f64;
    let mut xdrop_gap = 15.0_f64;
    let mut xdrop_gap_final = 25.0_f64;
    let mut show_info = false;

    let need_val = |flag: &str, i: &mut usize| -> Result<String, String> {
        *i += 1;
        args.get(*i)
            .cloned()
            .ok_or_else(|| format!("Option {flag} requires a value"))
    };

    while idx < args.len() {
        let arg = args[idx].as_str();
        match arg {
            "-h" | "-help" | "--help" => {
                return Ok(CliAction::PrintAndExit(help_text(mode)));
            }
            "-version" | "--version" => {
                let s = format!(
                    "{}: 2.9.0+ (tblastn-fast {VERSION_STR})\n Package: tblastn-fast {VERSION_STR}, clean-room BLAST+ 2.9.0 drop-in\n",
                    mode.cli_name()
                );
                return Ok(CliAction::PrintAndExit(s));
            }
            "--info" => {
                show_info = true;
            }
            "-query" => query = Some(PathBuf::from(need_val(arg, &mut idx)?)),
            "-db" => db = Some(need_val(arg, &mut idx)?),
            "-subject" => subject = Some(PathBuf::from(need_val(arg, &mut idx)?)),
            "-out" => out = Some(PathBuf::from(need_val(arg, &mut idx)?)),
            "-outfmt" => outfmt_raw = need_val(arg, &mut idx)?,
            "-evalue" => {
                let v = need_val(arg, &mut idx)?;
                evalue = v.parse().map_err(|_| format!("Invalid -evalue '{v}'"))?;
                if !evalue.is_finite() || evalue <= 0.0 {
                    return Err(format!("-evalue must be positive finite, got '{v}'"));
                }
            }
            "-max_target_seqs" | "-num_alignments" | "-num_descriptions" => {
                let v = need_val(arg, &mut idx)?;
                max_target_seqs = v.parse().map_err(|_| format!("Invalid {arg} '{v}'"))?;
            }
            "-max_hsps" => {
                let v = need_val(arg, &mut idx)?;
                let n: usize = v.parse().map_err(|_| format!("Invalid -max_hsps '{v}'"))?;
                if n == 0 {
                    return Err("-max_hsps must be >= 1".into());
                }
                max_hsps = Some(n);
            }
            "-num_threads" => {
                let v = need_val(arg, &mut idx)?;
                num_threads = v.parse().map_err(|_| format!("Invalid -num_threads '{v}'"))?;
                if num_threads == 0 {
                    return Err("-num_threads must be >= 1".into());
                }
            }
            "-seg" => {
                let v = need_val(arg, &mut idx)?;
                seg = parse_seg(&v)?;
            }
            "-db_gencode" | "-query_gencode" => {
                let v = need_val(arg, &mut idx)?;
                gencode = v.parse().map_err(|_| format!("Invalid {arg} '{v}'"))?;
            }
            "-word_size" => {
                let v = need_val(arg, &mut idx)?;
                word_size = v.parse().map_err(|_| format!("Invalid -word_size '{v}'"))?;
                if !(2..=7).contains(&word_size) {
                    return Err(format!("Unsupported -word_size '{word_size}' (supported: 2..7)"));
                }
            }
            "-threshold" => {
                let v = need_val(arg, &mut idx)?;
                let f: f64 = v.parse().map_err(|_| format!("Invalid -threshold '{v}'"))?;
                if !f.is_finite() || f < 0.0 {
                    return Err(format!("Invalid -threshold '{v}'"));
                }
                threshold = Some(f.round() as i32);
            }
            "-window_size" => {
                let v = need_val(arg, &mut idx)?;
                window_size = v.parse().map_err(|_| format!("Invalid -window_size '{v}'"))?;
            }
            "-comp_based_stats" => {
                let v = need_val(arg, &mut idx)?;
                comp_based_stats = match v.to_ascii_lowercase().as_str() {
                    "0" | "f" | "false" | "d" => 0,
                    "1" | "2" | "3" | "t" | "true" => 2,
                    _ => return Err(format!("Unsupported -comp_based_stats '{v}' (supported: 0, 2)")),
                };
            }
            "-matrix" => matrix = need_val(arg, &mut idx)?,
            "-gapopen" => {
                let v = need_val(arg, &mut idx)?;
                gap_open = Some(v.parse().map_err(|_| format!("Invalid -gapopen '{v}'"))?);
            }
            "-gapextend" => {
                let v = need_val(arg, &mut idx)?;
                gap_extend = Some(v.parse().map_err(|_| format!("Invalid -gapextend '{v}'"))?);
            }
            "-strand" => {
                let v = need_val(arg, &mut idx)?;
                strand = match v.to_ascii_lowercase().as_str() {
                    "both" => Strand::Both,
                    "plus" => Strand::Plus,
                    "minus" => Strand::Minus,
                    _ => return Err(format!("Invalid -strand '{v}' (expected: both, plus, minus)")),
                };
            }
            "-task" => {
                let v = need_val(arg, &mut idx)?;
                match v.as_str() {
                    "tblastn" | "tblastn-fast" => mode = Mode::Tblastn,
                    "blastx" | "blastx-fast" => mode = Mode::Blastx,
                    _ => return Err(format!("Unsupported -task '{v}'")),
                }
            }
            "-xdrop_ungap" => {
                let v = need_val(arg, &mut idx)?;
                xdrop_ungap = v.parse().map_err(|_| format!("Invalid -xdrop_ungap '{v}'"))?;
            }
            "-xdrop_gap" => {
                let v = need_val(arg, &mut idx)?;
                xdrop_gap = v.parse().map_err(|_| format!("Invalid -xdrop_gap '{v}'"))?;
            }
            "-xdrop_gap_final" => {
                let v = need_val(arg, &mut idx)?;
                xdrop_gap_final = v.parse().map_err(|_| format!("Invalid -xdrop_gap_final '{v}'"))?;
            }
            "--device" => {
                let v = need_val(arg, &mut idx)?;
                device = match v.to_ascii_lowercase().as_str() {
                    "auto" => DevicePref::Auto,
                    "cpu" => DevicePref::Cpu,
                    "gpu" | "cuda" => DevicePref::Gpu,
                    _ => return Err(format!("Invalid --device '{v}' (expected: cpu, gpu, auto)")),
                };
                device_explicit = true;
            }
            s if s.starts_with("--device=") => {
                let v = &s["--device=".len()..];
                device = match v.to_ascii_lowercase().as_str() {
                    "auto" => DevicePref::Auto,
                    "cpu" => DevicePref::Cpu,
                    "gpu" | "cuda" => DevicePref::Gpu,
                    _ => return Err(format!("Invalid --device '{v}' (expected: cpu, gpu, auto)")),
                };
                device_explicit = true;
            }
            "--gpu" => {
                let v = need_val(arg, &mut idx)?;
                let n: i32 = v.parse().map_err(|_| format!("Invalid --gpu '{v}'"))?;
                if !device_explicit {
                    if n <= 0 {
                        device = DevicePref::Cpu;
                        gpu_id = 0;
                    } else {
                        device = DevicePref::Gpu;
                        gpu_id = 0;
                    }
                } else {
                    gpu_id = n;
                }
            }
            s if s.starts_with("--gpu=") => {
                let v = &s["--gpu=".len()..];
                let n: i32 = v.parse().map_err(|_| format!("Invalid --gpu '{v}'"))?;
                if !device_explicit {
                    if n <= 0 {
                        device = DevicePref::Cpu;
                        gpu_id = 0;
                    } else {
                        device = DevicePref::Gpu;
                        gpu_id = 0;
                    }
                } else {
                    gpu_id = n;
                }
            }
            "--gpu-id" => {
                let v = need_val(arg, &mut idx)?;
                gpu_id = v.parse().map_err(|_| format!("Invalid --gpu-id '{v}'"))?;
                if !device_explicit {
                    device = DevicePref::Gpu;
                }
            }
            "-soft_masking" => {
                let _ = need_val(arg, &mut idx)?;
            }
            "-parse_deflines" | "-show_gis" => {}
            other => {
                return Err(format!("Unknown or unsupported argument: '{other}'"));
            }
        }
        idx += 1;
    }

    if show_info {
        return Ok(CliAction::Run(Config {
            mode,
            query: PathBuf::new(),
            db: None,
            subject: None,
            out: None,
            outfmt: parse_outfmt("6")?,
            evalue,
            max_target_seqs,
            max_hsps,
            num_threads,
            seg,
            gencode,
            word_size,
            threshold: 13,
            window_size,
            comp_based_stats,
            matrix,
            gap_open,
            gap_extend,
            strand,
            device,
            gpu_id,
            xdrop_ungap,
            xdrop_gap,
            xdrop_gap_final,
            show_info: true,
        }));
    }

    let query = query.ok_or_else(|| "Missing required -query <file> argument".to_string())?;
    if db.is_none() && subject.is_none() {
        return Err("Must specify either -db <dbname> or -subject <file>".into());
    }
    if db.is_some() && subject.is_some() {
        return Err("Cannot specify both -db and -subject".into());
    }

    let outfmt = parse_outfmt(&outfmt_raw)?;
    let default_thresh = match mode {
        Mode::Tblastn => 13,
        Mode::Blastx => 12,
    };

    Ok(CliAction::Run(Config {
        mode,
        query,
        db,
        subject,
        out,
        outfmt,
        evalue,
        max_target_seqs,
        max_hsps,
        num_threads,
        seg,
        gencode,
        word_size,
        threshold: threshold.unwrap_or(default_thresh),
        window_size,
        comp_based_stats,
        matrix,
        gap_open,
        gap_extend,
        strand,
        device,
        gpu_id,
        xdrop_ungap,
        xdrop_gap,
        xdrop_gap_final,
        show_info: false,
    }))
}
