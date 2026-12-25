//! Drop-in CLI parser for NCBI BLAST+ 2.9.0 `windowmasker` + FastBio runtime controls.

use crate::simd::SimdLevel;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    None,
    MkCounts,
    Ustat,
    Convert,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SFormat {
    Ascii,
    Binary,
    OAscii,
    OBinary,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutFmt {
    Interval,
    Fasta,
    Acclist,
    MaskInfoAsn1Text,
    SeqLocAsn1Text,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceMode {
    Cpu,
    Gpu,
    Auto,
}

#[derive(Clone, Debug)]
pub struct Config {
    pub mode: Mode,
    pub input: String,
    pub output: String,
    pub ustat: Option<String>,
    pub infmt: String,
    pub outfmt: OutFmt,
    pub sformat: SFormat,
    pub parse_seqids: bool,
    pub checkdup: bool,
    pub fa_list: bool,
    pub mem_mb: usize,
    pub smem_mb: usize,
    pub meta: Option<String>,
    pub unit: Option<u32>,
    pub genome_size: Option<u64>,
    pub window: Option<usize>,
    pub t_extend: Option<u32>,
    pub t_thres: Option<u32>,
    pub t_high: Option<u32>,
    pub t_low: Option<u32>,
    pub set_t_high: Option<u32>,
    pub set_t_low: Option<u32>,
    pub dust: bool,
    pub dust_level: usize,
    pub exclude_ids: Option<String>,
    pub ids: Option<String>,
    pub text_match: bool,
    // FastBio runtime controls
    pub threads: usize,
    pub device: DeviceMode,
    pub simd_override: Option<SimdLevel>,
    pub print_help: bool,
    pub print_version: bool,
    pub print_version_full: bool,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            mode: Mode::None,
            input: "-".to_string(),
            output: "-".to_string(),
            ustat: None,
            infmt: "fasta".to_string(),
            outfmt: OutFmt::Interval,
            sformat: SFormat::Ascii,
            parse_seqids: false,
            checkdup: false,
            fa_list: false,
            mem_mb: 1536,
            smem_mb: 512,
            meta: None,
            unit: None,
            genome_size: None,
            window: None,
            t_extend: None,
            t_thres: None,
            t_high: None,
            t_low: None,
            set_t_high: None,
            set_t_low: None,
            dust: false,
            dust_level: 20,
            exclude_ids: None,
            ids: None,
            text_match: true,
            threads: 1,
            device: DeviceMode::Cpu,
            simd_override: None,
            print_help: false,
            print_version: false,
            print_version_full: false,
        }
    }
}

fn parse_bool(flag: &str, val: &str) -> Result<bool, String> {
    match val.to_ascii_lowercase().as_str() {
        "true" | "t" | "1" | "yes" | "y" => Ok(true),
        "false" | "f" | "0" | "no" | "n" => Ok(false),
        _ => Err(format!("invalid boolean for {flag}: '{val}'")),
    }
}

fn next_val<'a>(args: &'a [String], i: &mut usize, flag: &str) -> Result<&'a str, String> {
    if *i + 1 >= args.len() {
        return Err(format!("missing value for {flag}"));
    }
    *i += 1;
    Ok(args[*i].as_str())
}

pub fn parse_args(args: &[String]) -> Result<Config, String> {
    let mut cfg = Config::default();
    let mut has_mk_counts = false;
    let mut has_ustat = false;
    let mut has_convert = false;
    let mut has_in = false;
    let mut has_window = false;
    let mut has_t_extend = false;
    let mut has_t_thres = false;
    let mut has_set_t_low = false;
    let mut has_set_t_high = false;
    let mut has_dust = false;
    let mut has_dust_level = false;
    let mut has_outfmt = false;
    let mut has_sformat = false;
    let mut has_unit = false;
    let mut has_genome_size = false;
    let mut has_checkdup = false;
    let mut has_fa_list = false;

    let mut i = 1usize;
    while i < args.len() {
        let arg = args[i].as_str();
        match arg {
            "-h" | "-help" | "--help" => {
                cfg.print_help = true;
                return Ok(cfg);
            }
            "-version" | "--version" => {
                cfg.print_version = true;
                return Ok(cfg);
            }
            "-version-full" => {
                cfg.print_version_full = true;
                return Ok(cfg);
            }
            "-mk_counts" => {
                has_mk_counts = true;
            }
            "-convert" => {
                has_convert = true;
            }
            "-ustat" => {
                let v = next_val(args, &mut i, "-ustat")?;
                cfg.ustat = Some(v.to_string());
                has_ustat = true;
            }
            "-in" => {
                cfg.input = next_val(args, &mut i, "-in")?.to_string();
                has_in = true;
            }
            "-out" => {
                cfg.output = next_val(args, &mut i, "-out")?.to_string();
            }
            "-infmt" => {
                let v = next_val(args, &mut i, "-infmt")?;
                match v {
                    "fasta" => cfg.infmt = v.to_string(),
                    "blastdb" | "seqids" => {
                        return Err(format!(
                            "unsupported -infmt '{v}': windowmasker-fast supports '-infmt fasta' (plain or .gz)"
                        ));
                    }
                    _ => return Err(format!("invalid -infmt '{v}'")),
                }
            }
            "-outfmt" => {
                let v = next_val(args, &mut i, "-outfmt")?;
                cfg.outfmt = match v {
                    "interval" => OutFmt::Interval,
                    "fasta" => OutFmt::Fasta,
                    "acclist" => OutFmt::Acclist,
                    "maskinfo_asn1_text" => OutFmt::MaskInfoAsn1Text,
                    "seqloc_asn1_text" => OutFmt::SeqLocAsn1Text,
                    _ => {
                        return Err(format!(
                            "invalid -outfmt '{v}' (expected interval|fasta|acclist|maskinfo_asn1_text|seqloc_asn1_text)"
                        ))
                    }
                };
                has_outfmt = true;
            }
            "-sformat" => {
                let v = next_val(args, &mut i, "-sformat")?;
                cfg.sformat = match v {
                    "ascii" => SFormat::Ascii,
                    "binary" => SFormat::Binary,
                    "oascii" => SFormat::OAscii,
                    "obinary" => SFormat::OBinary,
                    _ => {
                        return Err(format!(
                            "invalid -sformat '{v}' (expected ascii|binary|oascii|obinary)"
                        ))
                    }
                };
                has_sformat = true;
            }
            "-parse_seqids" => {
                cfg.parse_seqids = true;
            }
            "-checkdup" => {
                let v = next_val(args, &mut i, "-checkdup")?;
                cfg.checkdup = parse_bool("-checkdup", v)?;
                has_checkdup = true;
            }
            "-fa_list" => {
                let v = next_val(args, &mut i, "-fa_list")?;
                cfg.fa_list = parse_bool("-fa_list", v)?;
                has_fa_list = true;
            }
            "-mem" => {
                let v = next_val(args, &mut i, "-mem")?;
                let m: usize = v
                    .parse()
                    .map_err(|_| format!("invalid integer for -mem: '{v}'"))?;
                if m < 1 {
                    return Err("-mem must be >= 1".to_string());
                }
                cfg.mem_mb = m;
            }
            "-smem" => {
                let v = next_val(args, &mut i, "-smem")?;
                let m: usize = v
                    .parse()
                    .map_err(|_| format!("invalid integer for -smem: '{v}'"))?;
                if m < 1 {
                    return Err("-smem must be >= 1".to_string());
                }
                cfg.smem_mb = m;
            }
            "-meta" => {
                let v = next_val(args, &mut i, "-meta")?;
                if !v.is_empty() {
                    cfg.meta = Some(v.to_string());
                }
            }
            "-unit" => {
                let v = next_val(args, &mut i, "-unit")?;
                let u: u32 = v
                    .parse()
                    .map_err(|_| format!("invalid integer for -unit: '{v}'"))?;
                if !(1..=16).contains(&u) {
                    return Err(format!("-unit must be in 1..16 (got {u})"));
                }
                cfg.unit = Some(u);
                has_unit = true;
            }
            "-genome_size" => {
                let v = next_val(args, &mut i, "-genome_size")?;
                let g: u64 = v
                    .parse()
                    .map_err(|_| format!("invalid integer for -genome_size: '{v}'"))?;
                if g == 0 {
                    return Err("-genome_size must be >= 1".to_string());
                }
                cfg.genome_size = Some(g);
                has_genome_size = true;
            }
            "-window" => {
                let v = next_val(args, &mut i, "-window")?;
                let w: usize = v
                    .parse()
                    .map_err(|_| format!("invalid integer for -window: '{v}'"))?;
                if w < 1 {
                    return Err("-window must be >= 1".to_string());
                }
                cfg.window = Some(w);
                has_window = true;
            }
            "-t_extend" => {
                let v = next_val(args, &mut i, "-t_extend")?;
                let x: u32 = v
                    .parse()
                    .map_err(|_| format!("invalid integer for -t_extend: '{v}'"))?;
                cfg.t_extend = Some(x);
                has_t_extend = true;
            }
            "-t_thres" => {
                let v = next_val(args, &mut i, "-t_thres")?;
                let x: u32 = v
                    .parse()
                    .map_err(|_| format!("invalid integer for -t_thres: '{v}'"))?;
                if x < 1 {
                    return Err("-t_thres must be >= 1".to_string());
                }
                cfg.t_thres = Some(x);
                has_t_thres = true;
            }
            "-t_high" => {
                let v = next_val(args, &mut i, "-t_high")?;
                let x: u32 = v
                    .parse()
                    .map_err(|_| format!("invalid integer for -t_high: '{v}'"))?;
                if x < 1 {
                    return Err("-t_high must be >= 1".to_string());
                }
                cfg.t_high = Some(x);
            }
            "-t_low" => {
                let v = next_val(args, &mut i, "-t_low")?;
                let x: u32 = v
                    .parse()
                    .map_err(|_| format!("invalid integer for -t_low: '{v}'"))?;
                if x < 1 {
                    return Err("-t_low must be >= 1".to_string());
                }
                cfg.t_low = Some(x);
            }
            "-set_t_high" => {
                let v = next_val(args, &mut i, "-set_t_high")?;
                let x: u32 = v
                    .parse()
                    .map_err(|_| format!("invalid integer for -set_t_high: '{v}'"))?;
                if x < 1 {
                    return Err("-set_t_high must be >= 1".to_string());
                }
                cfg.set_t_high = Some(x);
                has_set_t_high = true;
            }
            "-set_t_low" => {
                let v = next_val(args, &mut i, "-set_t_low")?;
                let x: u32 = v
                    .parse()
                    .map_err(|_| format!("invalid integer for -set_t_low: '{v}'"))?;
                if x < 1 {
                    return Err("-set_t_low must be >= 1".to_string());
                }
                cfg.set_t_low = Some(x);
                has_set_t_low = true;
            }
            "-dust" => {
                let v = next_val(args, &mut i, "-dust")?;
                cfg.dust = parse_bool("-dust", v)?;
                has_dust = true;
            }
            "-dust_level" => {
                let v = next_val(args, &mut i, "-dust_level")?;
                let x: usize = v
                    .parse()
                    .map_err(|_| format!("invalid integer for -dust_level: '{v}'"))?;
                if x < 1 {
                    return Err("-dust_level must be >= 1".to_string());
                }
                cfg.dust_level = x;
                has_dust_level = true;
            }
            "-exclude_ids" => {
                let v = next_val(args, &mut i, "-exclude_ids")?;
                if !v.is_empty() {
                    cfg.exclude_ids = Some(v.to_string());
                }
            }
            "-ids" => {
                let v = next_val(args, &mut i, "-ids")?;
                if !v.is_empty() {
                    cfg.ids = Some(v.to_string());
                }
            }
            "-text_match" => {
                let v = next_val(args, &mut i, "-text_match")?;
                cfg.text_match = parse_bool("-text_match", v)?;
            }
            // FastBio flags
            "-t" | "--threads" => {
                let v = next_val(args, &mut i, arg)?;
                let n: usize = v
                    .parse()
                    .map_err(|_| format!("invalid integer for {arg}: '{v}'"))?;
                if n < 1 {
                    return Err(format!("{arg} must be >= 1"));
                }
                cfg.threads = n;
            }
            "--device" => {
                let v = next_val(args, &mut i, "--device")?;
                cfg.device = match v.to_ascii_lowercase().as_str() {
                    "cpu" => DeviceMode::Cpu,
                    "gpu" | "cuda" => DeviceMode::Gpu,
                    "auto" => DeviceMode::Auto,
                    _ => return Err(format!("invalid --device '{v}' (expected cpu|gpu|auto)")),
                };
            }
            "--gpu" => {
                let v = next_val(args, &mut i, "--gpu")?;
                match v {
                    "1" | "true" | "T" => cfg.device = DeviceMode::Gpu,
                    "0" | "false" | "F" => cfg.device = DeviceMode::Cpu,
                    _ => return Err(format!("invalid --gpu '{v}' (expected 0|1)")),
                }
            }
            "--simd" => {
                let v = next_val(args, &mut i, "--simd")?;
                cfg.simd_override = match v.to_ascii_lowercase().as_str() {
                    "auto" => None,
                    "avx512" => Some(SimdLevel::Avx512),
                    "avx2" => Some(SimdLevel::Avx2),
                    "scalar" => Some(SimdLevel::Scalar),
                    _ => {
                        return Err(format!(
                            "invalid --simd '{v}' (expected auto|avx512|avx2|scalar)"
                        ))
                    }
                };
            }
            other => {
                return Err(format!("unknown argument: '{other}'"));
            }
        }
        i += 1;
    }

    let n_modes = (has_mk_counts as u8) + (has_ustat as u8) + (has_convert as u8);
    if n_modes == 0 {
        return Err("must specify one of -mk_counts, -ustat <file>, or -convert".to_string());
    }
    if n_modes > 1 {
        return Err("-mk_counts, -ustat, and -convert are mutually exclusive".to_string());
    }

    if has_mk_counts {
        cfg.mode = Mode::MkCounts;
        if !has_in {
            return Err("-in <file> is required with -mk_counts".to_string());
        }
        if has_window
            || has_t_extend
            || has_t_thres
            || has_set_t_low
            || has_set_t_high
            || has_dust
            || has_dust_level
            || has_outfmt
        {
            return Err(
                "-window, -t_extend, -t_thres, -set_t_low, -set_t_high, -dust, -dust_level, and -outfmt are incompatible with -mk_counts"
                    .to_string(),
            );
        }
    } else if has_ustat {
        cfg.mode = Mode::Ustat;
        if has_sformat || has_unit || has_genome_size || has_checkdup || has_fa_list {
            return Err(
                "-sformat, -unit, -genome_size, -checkdup, and -fa_list are incompatible with -ustat"
                    .to_string(),
            );
        }
    } else if has_convert {
        cfg.mode = Mode::Convert;
        if !has_in {
            return Err("-in <file> is required with -convert".to_string());
        }
    }

    Ok(cfg)
}

pub fn help_text() -> &'static str {
    "\
USAGE
  windowmasker-fast [-h] [-help] [-version] [-version-full]
    [-mk_counts] [-ustat unit_counts] [-convert]
    [-in input_file_name] [-out output_file_name]
    [-sformat ascii|binary|oascii|obinary] [-unit 1..16] [-genome_size G]
    [-mem MB] [-smem MB] [-meta info_string]
    [-checkdup true|false] [-fa_list true|false]
    [-window W] [-t_extend N] [-t_thres N] [-t_high N] [-t_low N]
    [-set_t_high N] [-set_t_low N]
    [-dust true|false] [-dust_level N]
    [-infmt fasta] [-outfmt interval|fasta|acclist|maskinfo_asn1_text|seqloc_asn1_text]
    [-parse_seqids] [-ids file] [-exclude_ids file] [-text_match true|false]
    [-t|--threads N] [--device cpu|gpu|auto] [--gpu 0|1]
    [--simd auto|avx512|avx2|scalar]

DESCRIPTION
  Clean-room high-performance drop-in compatible with NCBI BLAST+ windowmasker
  (Morgulis, Gertz, Schaffer & Agarwala, Bioinformatics 2006, 22(2):134-141).
"
}

pub fn version_text(full: bool) -> &'static str {
    if full {
        "windowmasker-fast: 0.2.0 (NCBI BLAST+ windowmasker 1.0.0 compatible)\n\
         window-masker-algorithm:1.0.0\n\
         windowmasker-statistics-algorithm-version:1.0.0\n\
         windowmasker-statistics-format-version:ascii 1.0.0\n\
         windowmasker-statistics-format-version:binary 1.0.0\n"
    } else {
        "windowmasker-fast 0.2.0\n"
    }
}
