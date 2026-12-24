use std::path::PathBuf;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimdMode {
    Auto = 0,
    Scalar = 1,
    Avx2 = 2,
    Avx512 = 3,
}

impl SimdMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "auto" => Ok(SimdMode::Auto),
            "scalar" => Ok(SimdMode::Scalar),
            "avx2" => Ok(SimdMode::Avx2),
            "avx512" | "avx-512" => Ok(SimdMode::Avx512),
            _ => Err(format!("invalid --simd value '{s}' (expected auto, avx512, avx2, scalar)")),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceMode {
    Cpu,
    Cuda,
}

impl DeviceMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "cpu" => Ok(DeviceMode::Cpu),
            "cuda" | "gpu" => Ok(DeviceMode::Cuda),
            _ => Err(format!("invalid --device value '{s}' (expected cpu, cuda)")),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StageMode {
    All,
    CorrectOnly,
    TrimOnly,
    AssembleOnly,
    TrimAssemble,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReadTech {
    PacBioRaw,
    PacBioCorrected,
    NanoporeRaw,
    NanoporeCorrected,
}

impl ReadTech {
    pub fn is_raw(self) -> bool {
        matches!(self, ReadTech::PacBioRaw | ReadTech::NanoporeRaw)
    }

    pub fn is_nanopore(self) -> bool {
        matches!(self, ReadTech::NanoporeRaw | ReadTech::NanoporeCorrected)
    }
}

#[derive(Clone, Debug)]
pub struct ReadInput {
    pub tech: ReadTech,
    pub path: PathBuf,
}

#[derive(Clone, Debug)]
pub struct Config {
    pub prefix: String,
    pub out_dir: PathBuf,
    pub genome_size: u64,
    pub stage: StageMode,
    pub inputs: Vec<ReadInput>,
    pub threads: usize,
    pub use_grid: bool,
    pub stop_on_read_quality: bool,
    pub min_read_length: usize,
    pub min_overlap_length: usize,
    pub cor_out_coverage: usize,
    pub error_rate: Option<f64>,
    pub simd: SimdMode,
    pub device: DeviceMode,
    pub show_version: bool,
    pub show_help: bool,
    pub gzip_outputs: bool,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            prefix: String::new(),
            out_dir: PathBuf::new(),
            genome_size: 0,
            stage: StageMode::All,
            inputs: Vec::new(),
            threads: 4,
            use_grid: false,
            stop_on_read_quality: false,
            min_read_length: 1000,
            min_overlap_length: 500,
            cor_out_coverage: 40,
            error_rate: None,
            simd: SimdMode::Auto,
            device: DeviceMode::Cpu,
            show_version: false,
            show_help: false,
            gzip_outputs: true,
        }
    }
}

pub fn parse_genome_size(raw: &str) -> Result<u64, String> {
    let s = raw.trim().to_ascii_lowercase();
    if s.is_empty() {
        return Err("empty genomeSize".into());
    }
    let (num_str, mult) = if let Some(v) = s.strip_suffix('g') {
        (v, 1_000_000_000.0_f64)
    } else if let Some(v) = s.strip_suffix('m') {
        (v, 1_000_000.0_f64)
    } else if let Some(v) = s.strip_suffix('k') {
        (v, 1_000.0_f64)
    } else {
        (s.as_str(), 1.0_f64)
    };
    let val: f64 = num_str
        .parse()
        .map_err(|_| format!("invalid genomeSize '{raw}'"))?;
    if !val.is_finite() || val <= 0.0 {
        return Err(format!("invalid genomeSize '{raw}'"));
    }
    Ok((val * mult).round() as u64)
}

pub fn usage() -> &'static str {
    "canu-fast v0.1.0 (Canu v1.4 clean-room compatible drop-in)

usage: canu-fast [-correct | -trim | -assemble | -trim-assemble] \\
                 -p <assembly-prefix> \\
                 -d <assembly-directory> \\
                 genomeSize=<number>[g|m|k] \\
                 [useGrid=false] [maxThreads=<n>] [stopOnReadQuality=false] \\
                 [--simd auto|avx512|avx2|scalar] [--device cpu|cuda] \\
                 [-pacbio-raw | -pacbio-corrected | -nanopore-raw | -nanopore-corrected] <reads...>
"
}

pub fn parse_args<I: IntoIterator<Item = String>>(args: I) -> Result<Config, String> {
    let argv: Vec<String> = args.into_iter().collect();
    let mut cfg = Config::default();
    let mut active_tech: Option<ReadTech> = None;
    let mut i = 0;

    while i < argv.len() {
        let arg = argv[i].as_str();
        match arg {
            "-version" | "--version" => {
                cfg.show_version = true;
                return Ok(cfg);
            }
            "-h" | "-help" | "--help" => {
                cfg.show_help = true;
                return Ok(cfg);
            }
            "-correct" => {
                cfg.stage = StageMode::CorrectOnly;
                active_tech = None;
            }
            "-trim" => {
                cfg.stage = StageMode::TrimOnly;
                active_tech = None;
            }
            "-assemble" => {
                cfg.stage = StageMode::AssembleOnly;
                active_tech = None;
            }
            "-trim-assemble" => {
                cfg.stage = StageMode::TrimAssemble;
                active_tech = None;
            }
            "-p" => {
                i += 1;
                if i >= argv.len() {
                    return Err("missing argument for -p".into());
                }
                cfg.prefix = argv[i].clone();
                active_tech = None;
            }
            "-d" => {
                i += 1;
                if i >= argv.len() {
                    return Err("missing argument for -d".into());
                }
                cfg.out_dir = PathBuf::from(&argv[i]);
                active_tech = None;
            }
            "-s" => {
                i += 1;
                if i >= argv.len() {
                    return Err("missing argument for -s".into());
                }
                let content = std::fs::read_to_string(&argv[i])
                    .map_err(|e| format!("failed to read spec file '{}': {e}", argv[i]))?;
                for line in content.lines() {
                    let line = line.split('#').next().unwrap_or("").trim();
                    if !line.is_empty() {
                        apply_kv(&mut cfg, line)?;
                    }
                }
                active_tech = None;
            }
            "-pacbio-raw" => active_tech = Some(ReadTech::PacBioRaw),
            "-pacbio-corrected" => active_tech = Some(ReadTech::PacBioCorrected),
            "-nanopore-raw" => active_tech = Some(ReadTech::NanoporeRaw),
            "-nanopore-corrected" => active_tech = Some(ReadTech::NanoporeCorrected),
            "--simd" => {
                i += 1;
                if i >= argv.len() {
                    return Err("missing argument for --simd".into());
                }
                cfg.simd = SimdMode::parse(&argv[i])?;
                active_tech = None;
            }
            "--device" => {
                i += 1;
                if i >= argv.len() {
                    return Err("missing argument for --device".into());
                }
                cfg.device = DeviceMode::parse(&argv[i])?;
                active_tech = None;
            }
            "--no-gzip" => {
                cfg.gzip_outputs = false;
                active_tech = None;
            }
            s if s.starts_with("--simd=") => {
                cfg.simd = SimdMode::parse(&s["--simd=".len()..])?;
                active_tech = None;
            }
            s if s.starts_with("--device=") => {
                cfg.device = DeviceMode::parse(&s["--device=".len()..])?;
                active_tech = None;
            }
            s if s.contains('=') && !s.starts_with('-') => {
                apply_kv(&mut cfg, s)?;
                active_tech = None;
            }
            s if s.starts_with('-') => {
                return Err(format!("unknown option '{s}'"));
            }
            s => {
                if let Some(tech) = active_tech {
                    cfg.inputs.push(ReadInput {
                        tech,
                        path: PathBuf::from(s),
                    });
                } else {
                    return Err(format!("unexpected positional argument '{s}' (specify -pacbio-raw / -nanopore-raw / etc.)"));
                }
            }
        }
        i += 1;
    }

    if cfg.prefix.is_empty() {
        return Err("missing required -p <prefix>".into());
    }
    if cfg.out_dir.as_os_str().is_empty() {
        return Err("missing required -d <directory>".into());
    }
    if cfg.genome_size == 0 {
        return Err("missing required genomeSize=<size>".into());
    }
    if cfg.inputs.is_empty() {
        return Err("no input read files specified".into());
    }
    if cfg.threads == 0 {
        cfg.threads = 1;
    }
    if cfg.min_overlap_length < 100 {
        cfg.min_overlap_length = 100;
    }
    Ok(cfg)
}

fn apply_kv(cfg: &mut Config, kv: &str) -> Result<(), String> {
    let (k, v) = kv
        .split_once('=')
        .ok_or_else(|| format!("invalid option '{kv}'"))?;
    let key = k.trim();
    let val = v.trim();
    match key {
        "genomeSize" => cfg.genome_size = parse_genome_size(val)?,
        "maxThreads" => {
            cfg.threads = val
                .parse::<usize>()
                .map_err(|_| format!("invalid maxThreads '{val}'"))?
                .max(1);
        }
        "useGrid" => {
            cfg.use_grid = parse_bool(val, "useGrid")?;
        }
        "stopOnReadQuality" => {
            cfg.stop_on_read_quality = parse_bool(val, "stopOnReadQuality")?;
        }
        "minReadLength" => {
            cfg.min_read_length = val
                .parse::<usize>()
                .map_err(|_| format!("invalid minReadLength '{val}'"))?;
        }
        "minOverlapLength" => {
            cfg.min_overlap_length = val
                .parse::<usize>()
                .map_err(|_| format!("invalid minOverlapLength '{val}'"))?;
        }
        "corOutCoverage" => {
            cfg.cor_out_coverage = val
                .parse::<usize>()
                .map_err(|_| format!("invalid corOutCoverage '{val}'"))?
                .max(5);
        }
        "errorRate" | "corErrorRate" | "utgOvlErrorRate" | "obtErrorRate" => {
            let er: f64 = val
                .parse()
                .map_err(|_| format!("invalid {key} '{val}'"))?;
            cfg.error_rate = Some(er);
        }
        // Accept common Canu tuning keys cleanly without failing drop-in invocations.
        "maxMemory" | "gridOptions" | "minMemory" | "minThreads" | "corMhapSensitivity"
        | "obtMhapSensitivity" | "utgMhapSensitivity" | "ovlErrorRate" | "corMinCoverage"
        | "corMaxEvidenceErate" | "useGridBatches" | "java" | "gnuplot" | "gnuplotTested"
        | "stageDirectory" | "cleanup" | "corPartitions" | "rawErrorRate" | "correctedErrorRate" => {}
        _ => {
            // Silently ignore unknown optional Canu tuning parameters for drop-in compatibility.
        }
    }
    Ok(())
}

fn parse_bool(s: &str, name: &str) -> Result<bool, String> {
    match s.to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" | "on" => Ok(true),
        "false" | "0" | "no" | "off" => Ok(false),
        _ => Err(format!("invalid boolean for {name}: '{s}'")),
    }
}
