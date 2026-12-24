use std::env;
use std::path::PathBuf;

pub const VERSION: &str = "0.4.2";
pub const FAST_VERSION: &str = "0.1.0";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceMode {
    Cpu,
    Gpu,
    Auto,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimdOverride {
    Auto,
    Scalar,
    Avx2,
    Avx512,
}

#[derive(Debug, Clone)]
pub struct Config {
    pub search_wl: usize,
    pub min_nr: usize,
    pub min_rl: usize,
    pub max_rl: usize,
    pub min_sl: usize,
    pub max_sl: usize,
    pub gff: bool,
    pub gff_full: bool,
    pub spacers: bool,
    pub threads: usize,
    pub device: DeviceMode,
    pub simd: SimdOverride,
    pub input: PathBuf,
    pub output_txt: Option<PathBuf>,
    pub output_gff: Option<PathBuf>,
}

pub enum CliAction {
    Run(Config),
    Help(i32),
    Version,
}

pub fn help_text() -> &'static str {
    "MinCED, a program to find CRISPRs in shotgun DNA sequences or full genomes\n\
\n\
Usage:    minced [options] file.fa [outputFile.txt] [outputFile.gff]\n\
\n\
Options:  -searchWL  Length of search window used to discover CRISPRs (range: 6-9). Default: 8\n\
          -minNR     Minimum number of repeats a CRISPR must contain. Default: 3\n\
          -minRL     Minimum length of the CRISPR repeats. Default: 23\n\
          -maxRL     Maximum length of the CRISPR repeats. Default: 47\n\
          -minSL     Minimum length of the CRISPR spacers. Default: 26\n\
          -maxSL     Maximum length of the CRISPR spacers. Default: 50\n\
          -gff       Output summary results in gff format containing\n\
                     only the positions of the CRISPR arrays. Default: false\n\
          -gffFull   Output detailed results in gff format containing\n\
                     positions of CRISPR arrays and all repeat units. Default: false\n\
          -spacers   Output a fasta formatted file containing the spacers. Default: false\n\
          -t, --threads <N>  Number of CPU worker threads (default: auto)\n\
          --device <cpu|gpu|auto>  Execution backend (default: cpu)\n\
          --gpu <0|1>              Opt-in GPU acceleration (alias for --device gpu)\n\
          --simd <auto|scalar|avx2|avx512>  CPU SIMD level override\n\
          -h --help  Output this handy help message\n\
          --version  Output version information\n\
\n\
Examples: minced ecoli.fna\n\
          minced metagenome.fna\n\
          minced metagenome.fna metagenome.crisprs\n\
          minced metagenome.fna metagenome.crisprs metagenome.gff\n"
}

pub fn version_text() -> String {
    format!(
        "minced {VERSION} (minced-fast {FAST_VERSION})\n\
MinCED - Mining CRISPRs in Environmental Datasets (compatible with version {VERSION})\n\
Clean-room native implementation based on CRT (Bland et al., BMC Bioinformatics 2007, 8:209)\n\
and MinCED (Angly 2011; Skennerton 2013-2019).\n"
    )
}

fn parse_positive_usize(opt: &str, val: Option<&String>) -> Result<usize, String> {
    let s = val.ok_or_else(|| {
        format!(
            "Missing value for option {opt}.\nTry 'minced --help' for more information."
        )
    })?;
    let v: usize = s.parse().map_err(|_| {
        "Invalid argument type.  Please, specify an option followed by an integer.  For example:  -minNR 3\nTry 'minced --help' for more information.".to_string()
    })?;
    if v == 0 {
        return Err(format!("Option {opt} must be >= 1 (got 0)."));
    }
    Ok(v)
}

pub fn parse_args(args: &[String]) -> Result<CliAction, String> {
    if args.is_empty() {
        return Ok(CliAction::Help(1));
    }

    let mut search_wl: usize = 8;
    let mut min_nr: usize = 3;
    let mut min_rl: usize = 23;
    let mut max_rl: usize = 47;
    let mut min_sl: usize = 26;
    let mut max_sl: usize = 50;
    let mut gff = false;
    let mut gff_full = false;
    let mut spacers = false;
    let mut threads: usize = 0;
    let mut device = DeviceMode::Cpu;
    let mut simd = match env::var("MINCED_FAST_SIMD").as_deref() {
        Ok("scalar") => SimdOverride::Scalar,
        Ok("avx2") => SimdOverride::Avx2,
        Ok("avx512") => SimdOverride::Avx512,
        _ => SimdOverride::Auto,
    };

    let mut positionals: Vec<String> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        match a.as_str() {
            "-h" | "--help" => return Ok(CliAction::Help(0)),
            "--version" | "-version" => return Ok(CliAction::Version),
            "-searchWL" | "--searchWL" => {
                i += 1;
                search_wl = parse_positive_usize("-searchWL", args.get(i))?;
            }
            "-minNR" | "--minNR" => {
                i += 1;
                min_nr = parse_positive_usize("-minNR", args.get(i))?;
            }
            "-minRL" | "--minRL" => {
                i += 1;
                min_rl = parse_positive_usize("-minRL", args.get(i))?;
            }
            "-maxRL" | "--maxRL" => {
                i += 1;
                max_rl = parse_positive_usize("-maxRL", args.get(i))?;
            }
            "-minSL" | "--minSL" => {
                i += 1;
                min_sl = parse_positive_usize("-minSL", args.get(i))?;
            }
            "-maxSL" | "--maxSL" => {
                i += 1;
                max_sl = parse_positive_usize("-maxSL", args.get(i))?;
            }
            "-gff" | "--gff" => {
                gff = true;
            }
            "-gffFull" | "--gffFull" => {
                gff = true;
                gff_full = true;
            }
            "-spacers" | "--spacers" => {
                spacers = true;
            }
            "-t" | "--threads" => {
                i += 1;
                threads = parse_positive_usize("-t", args.get(i))?;
            }
            "--device" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "Missing value for --device (expected cpu|gpu|auto)".to_string())?;
                device = match v.to_ascii_lowercase().as_str() {
                    "cpu" => DeviceMode::Cpu,
                    "gpu" | "cuda" => DeviceMode::Gpu,
                    "auto" => DeviceMode::Auto,
                    _ => return Err(format!("Invalid --device value: {v} (expected cpu, gpu, or auto)")),
                };
            }
            "--gpu" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "Missing value for --gpu (expected 0 or 1)".to_string())?;
                device = match v.as_str() {
                    "0" | "false" | "off" => DeviceMode::Cpu,
                    "1" | "true" | "on" => DeviceMode::Gpu,
                    "auto" => DeviceMode::Auto,
                    _ => return Err(format!("Invalid --gpu value: {v} (expected 0, 1, or auto)")),
                };
            }
            "--simd" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "Missing value for --simd (expected auto|scalar|avx2|avx512)".to_string())?;
                simd = match v.to_ascii_lowercase().as_str() {
                    "auto" => SimdOverride::Auto,
                    "scalar" => SimdOverride::Scalar,
                    "avx2" => SimdOverride::Avx2,
                    "avx512" | "avx-512" => SimdOverride::Avx512,
                    _ => return Err(format!("Invalid --simd value: {v}")),
                };
            }
            s if s.starts_with('-') && s != "-" => {
                if let Some(rest) = s.strip_prefix("--threads=") {
                    threads = parse_positive_usize("--threads", Some(&rest.to_string()))?;
                } else if let Some(rest) = s.strip_prefix("--device=") {
                    device = match rest.to_ascii_lowercase().as_str() {
                        "cpu" => DeviceMode::Cpu,
                        "gpu" | "cuda" => DeviceMode::Gpu,
                        "auto" => DeviceMode::Auto,
                        _ => return Err(format!("Invalid --device value: {rest}")),
                    };
                } else if let Some(rest) = s.strip_prefix("--simd=") {
                    simd = match rest.to_ascii_lowercase().as_str() {
                        "auto" => SimdOverride::Auto,
                        "scalar" => SimdOverride::Scalar,
                        "avx2" => SimdOverride::Avx2,
                        "avx512" | "avx-512" => SimdOverride::Avx512,
                        _ => return Err(format!("Invalid --simd value: {rest}")),
                    };
                } else {
                    return Err(format!(
                        "Invalid option:  {s}\nTry 'minced --help' for more information."
                    ));
                }
            }
            _ => positionals.push(a.clone()),
        }
        i += 1;
    }

    if !(6..=9).contains(&search_wl) {
        return Err(format!(
            "Invalid -searchWL value: {search_wl} (must be in range 6-9)."
        ));
    }
    if min_rl > max_rl {
        return Err(format!(
            "Invalid repeat length range: -minRL ({min_rl}) > -maxRL ({max_rl})."
        ));
    }
    if min_sl > max_sl {
        return Err(format!(
            "Invalid spacer length range: -minSL ({min_sl}) > -maxSL ({max_sl})."
        ));
    }
    if min_nr < 2 {
        return Err(format!("Invalid -minNR value: {min_nr} (must be >= 2)."));
    }
    if positionals.is_empty() {
        return Err("Missing input FASTA file.\nTry 'minced --help' for more information.".to_string());
    }
    if positionals.len() > 3 {
        return Err(format!(
            "Too many positional arguments ({} given, at most 3 expected).",
            positionals.len()
        ));
    }

    let input = PathBuf::from(&positionals[0]);
    let (output_txt, output_gff) = match positionals.len() {
        1 => (None, None),
        2 => {
            if gff {
                (None, Some(PathBuf::from(&positionals[1])))
            } else {
                (Some(PathBuf::from(&positionals[1])), None)
            }
        }
        3 => (
            Some(PathBuf::from(&positionals[1])),
            Some(PathBuf::from(&positionals[2])),
        ),
        _ => unreachable!(),
    };

    if threads == 0 {
        threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(16);
    }

    Ok(CliAction::Run(Config {
        search_wl,
        min_nr,
        min_rl,
        max_rl,
        min_sl,
        max_sl,
        gff,
        gff_full,
        spacers,
        threads,
        device,
        simd,
        input,
        output_txt,
        output_gff,
    }))
}
