use std::path::PathBuf;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceMode {
    Cpu,
    Gpu,
    Auto,
}

#[derive(Clone, Debug)]
pub struct Config {
    pub in_path: PathBuf,
    pub out_path: PathBuf,
    pub seq_path: Option<PathBuf>,
    pub trim_seqs: bool,
    pub no_info: bool,
    pub quiet: bool,

    pub min_array: usize,
    pub min_cons: f64,
    pub min_repeat: usize,
    pub max_repeat: usize,
    pub min_spacer: usize,
    pub max_spacer: usize,
    pub min_repeat_ratio: f64,
    pub min_spacer_ratio: f64,
    pub min_hit_length: usize,
    pub min_id: f64,

    pub threads: usize,
    pub device: DeviceMode,
    pub gpu_device: i32,
}

impl Default for Config {
    fn default() -> Self {
        let default_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        Self {
            in_path: PathBuf::new(),
            out_path: PathBuf::new(),
            seq_path: None,
            trim_seqs: false,
            no_info: false,
            quiet: false,
            min_array: 3,
            min_cons: 0.9,
            min_repeat: 16,
            max_repeat: 64,
            min_spacer: 8,
            max_spacer: 64,
            min_repeat_ratio: 0.9,
            min_spacer_ratio: 0.75,
            min_hit_length: 16,
            min_id: 0.94,
            threads: default_threads,
            device: DeviceMode::Cpu,
            gpu_device: 0,
        }
    }
}

pub enum CliAction {
    Run(Config),
    PrintHelp(String),
    PrintVersion(String),
}

pub fn options_text() -> String {
    format!(
        "\npilercr-fast v{} (PILER-CR v1.06 compatible clean-room accelerator)\n\
\n\
Basic options:\n\
   -in <filename>         Sequence file to analyze (FASTA or FASTA.gz format).\n\
   -out <filename>        Report file name (plain text).\n\
   -seq <filename>        Save consensus sequences to this FASTA file.\n\
   -trimseqs              Eliminate similar seqs from -seq file.\n\
   -noinfo                Don't write help to report file.\n\
   -quiet                 Don't write progress messages to stderr.\n\
\n\
Criteria for CRISPR detection, defaults in parentheses:\n\
   -minarray <N>          Must be at least <N> repeats in array (3).\n\
   -mincons <F>           Minimum conservation (0.9).\n\
   -minrepeat <L>         Minimum repeat length (16).\n\
   -maxrepeat <L>         Maximum repeat length (64).\n\
   -minspacer <L>         Minimum spacer length (8).\n\
   -maxspacer <L>         Maximum spacer length (64).\n\
   -minrepeatratio <R>    Minimum repeat ratio (0.9).\n\
   -minspacerratio <R>    Minimum spacer ratio (0.75).\n\
\n\
Parameters for creating local alignments:\n\
   -minhitlength <L>      Minimum alignment length (16).\n\
   -minid <F>             Minimum identity (0.94).\n\
\n\
Acceleration & runtime options:\n\
   -t, --threads <N>      Worker threads (default: host cores).\n\
   --device <mode>        Execution backend: cpu (default), gpu, or auto.\n\
   --gpu <0|1>            Shorthand for --device cpu (0) or --device gpu (1).\n\
   --gpu-device <id>      CUDA device ordinal (default: 0).\n\
   -options, -h, --help   Print this help.\n\
   --version              Print version.\n",
        env!("CARGO_PKG_VERSION")
    )
}

fn parse_usize(flag: &str, val: &str) -> Result<usize, String> {
    let v = val
        .parse::<usize>()
        .map_err(|_| format!("invalid integer for {flag}: '{val}'"))?;
    Ok(v)
}

fn parse_f64(flag: &str, val: &str) -> Result<f64, String> {
    let v = val
        .parse::<f64>()
        .map_err(|_| format!("invalid floating-point value for {flag}: '{val}'"))?;
    if !v.is_finite() {
        return Err(format!("non-finite floating-point value for {flag}: '{val}'"));
    }
    Ok(v)
}

pub fn parse_args(args: &[String]) -> Result<CliAction, String> {
    if args.is_empty() {
        return Err("missing required options -in and -out (use -options for help)".into());
    }

    let mut cfg = Config::default();
    let mut has_in = false;
    let mut has_out = false;

    let mut i = 0usize;
    while i < args.len() {
        let raw = &args[i];
        let (flag, inline_val) = if let Some(eq) = raw.find('=') {
            (&raw[..eq], Some(&raw[eq + 1..]))
        } else {
            (raw.as_str(), None)
        };

        let mut next_val = |flag_name: &str| -> Result<String, String> {
            if let Some(v) = inline_val {
                return Ok(v.to_string());
            }
            if i + 1 >= args.len() {
                return Err(format!("missing value for {flag_name}"));
            }
            i += 1;
            Ok(args[i].clone())
        };

        match flag {
            "-options" | "--options" | "-help" | "-h" | "--help" => {
                return Ok(CliAction::PrintHelp(options_text()));
            }
            "-version" | "--version" | "-V" => {
                return Ok(CliAction::PrintVersion(format!(
                    "pilercr-fast {} (PILER-CR v1.06 compatible)",
                    env!("CARGO_PKG_VERSION")
                )));
            }
            "-in" | "--in" => {
                cfg.in_path = PathBuf::from(next_val(flag)?);
                has_in = true;
            }
            "-out" | "--out" => {
                cfg.out_path = PathBuf::from(next_val(flag)?);
                has_out = true;
            }
            "-seq" | "--seq" => {
                cfg.seq_path = Some(PathBuf::from(next_val(flag)?));
            }
            "-trimseqs" | "--trimseqs" => {
                cfg.trim_seqs = true;
            }
            "-noinfo" | "--noinfo" => {
                cfg.no_info = true;
            }
            "-quiet" | "--quiet" => {
                cfg.quiet = true;
            }
            "-minarray" | "--minarray" => {
                let v = next_val(flag)?;
                cfg.min_array = parse_usize(flag, &v)?;
            }
            "-mincons" | "--mincons" => {
                let v = next_val(flag)?;
                cfg.min_cons = parse_f64(flag, &v)?;
            }
            "-minrepeat" | "--minrepeat" => {
                let v = next_val(flag)?;
                cfg.min_repeat = parse_usize(flag, &v)?;
            }
            "-maxrepeat" | "--maxrepeat" => {
                let v = next_val(flag)?;
                cfg.max_repeat = parse_usize(flag, &v)?;
            }
            "-minspacer" | "--minspacer" => {
                let v = next_val(flag)?;
                cfg.min_spacer = parse_usize(flag, &v)?;
            }
            "-maxspacer" | "--maxspacer" => {
                let v = next_val(flag)?;
                cfg.max_spacer = parse_usize(flag, &v)?;
            }
            "-minrepeatratio" | "--minrepeatratio" => {
                let v = next_val(flag)?;
                cfg.min_repeat_ratio = parse_f64(flag, &v)?;
            }
            "-minspacerratio" | "--minspacerratio" => {
                let v = next_val(flag)?;
                cfg.min_spacer_ratio = parse_f64(flag, &v)?;
            }
            "-minhitlength" | "--minhitlength" => {
                let v = next_val(flag)?;
                cfg.min_hit_length = parse_usize(flag, &v)?;
            }
            "-minid" | "--minid" => {
                let v = next_val(flag)?;
                cfg.min_id = parse_f64(flag, &v)?;
            }
            "-t" | "--threads" | "-threads" => {
                let v = next_val(flag)?;
                cfg.threads = parse_usize(flag, &v)?;
            }
            "--device" | "-device" => {
                let v = next_val(flag)?;
                cfg.device = match v.to_ascii_lowercase().as_str() {
                    "cpu" => DeviceMode::Cpu,
                    "gpu" | "cuda" => DeviceMode::Gpu,
                    "auto" => DeviceMode::Auto,
                    _ => return Err(format!("invalid --device mode '{v}' (expected cpu|gpu|auto)")),
                };
            }
            "--gpu" | "-gpu" => {
                let v = next_val(flag)?;
                cfg.device = match v.as_str() {
                    "0" | "false" | "off" => DeviceMode::Cpu,
                    "1" | "true" | "on" => DeviceMode::Gpu,
                    _ => return Err(format!("invalid --gpu value '{v}' (expected 0 or 1)")),
                };
            }
            "--gpu-device" => {
                let v = next_val(flag)?;
                cfg.gpu_device = v
                    .parse::<i32>()
                    .map_err(|_| format!("invalid integer for --gpu-device: '{v}'"))?;
                if cfg.gpu_device < 0 {
                    return Err(format!("--gpu-device must be >= 0, got {}", cfg.gpu_device));
                }
            }
            _ => {
                return Err(format!("unknown command-line option '{flag}'"));
            }
        }
        i += 1;
    }

    if !has_in {
        return Err("required option -in not specified".into());
    }
    if !has_out {
        return Err("required option -out not specified".into());
    }
    validate_config(&cfg)?;
    Ok(CliAction::Run(cfg))
}

pub fn validate_config(cfg: &Config) -> Result<(), String> {
    if cfg.min_array < 2 {
        return Err(format!("-minarray must be >= 2, got {}", cfg.min_array));
    }
    if cfg.min_cons <= 0.0 || cfg.min_cons > 1.0 {
        return Err(format!("-mincons must be in (0, 1], got {}", cfg.min_cons));
    }
    if cfg.min_repeat < 4 {
        return Err(format!("-minrepeat must be >= 4, got {}", cfg.min_repeat));
    }
    if cfg.max_repeat < cfg.min_repeat {
        return Err(format!(
            "-maxrepeat ({}) must be >= -minrepeat ({})",
            cfg.max_repeat, cfg.min_repeat
        ));
    }
    if cfg.min_spacer < 1 {
        return Err(format!("-minspacer must be >= 1, got {}", cfg.min_spacer));
    }
    if cfg.max_spacer < cfg.min_spacer {
        return Err(format!(
            "-maxspacer ({}) must be >= -minspacer ({})",
            cfg.max_spacer, cfg.min_spacer
        ));
    }
    if cfg.min_repeat_ratio <= 0.0 || cfg.min_repeat_ratio > 1.0 {
        return Err(format!(
            "-minrepeatratio must be in (0, 1], got {}",
            cfg.min_repeat_ratio
        ));
    }
    if cfg.min_spacer_ratio <= 0.0 || cfg.min_spacer_ratio > 1.0 {
        return Err(format!(
            "-minspacerratio must be in (0, 1], got {}",
            cfg.min_spacer_ratio
        ));
    }
    if cfg.min_hit_length < 4 {
        return Err(format!(
            "-minhitlength must be >= 4, got {}",
            cfg.min_hit_length
        ));
    }
    if cfg.min_id <= 0.0 || cfg.min_id > 1.0 {
        return Err(format!("-minid must be in (0, 1], got {}", cfg.min_id));
    }
    if cfg.threads == 0 {
        return Err("-t/--threads must be >= 1".into());
    }
    Ok(())
}
