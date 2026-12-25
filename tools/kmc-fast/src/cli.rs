//! Drop-in 3-entry CLI parser (`kmc`, `kmc_dump`, `kmc_tools`) via `argv[0]` or `--tool`.

use crate::seqio::SeqFormat;
use crate::simd::SimdMode;
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceMode {
    Cpu,
    Gpu,
    Auto,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ToolEntry {
    Kmc,
    KmcDump,
    KmcTools,
}

#[derive(Clone, Debug)]
pub struct KmcOpts {
    pub k: usize,
    pub max_ram_gb: usize,
    pub strict_mem: bool,
    pub threads: usize,
    pub min_count: u64,
    pub max_count: u64,
    pub max_counter: u64,
    pub canonical: bool,
    pub format: SeqFormat,
    pub verbose: bool,
    pub ram_only: bool,
    pub device: DeviceMode,
    pub simd: SimdMode,
    pub input_spec: String,
    pub input_files: Vec<String>,
    pub output_prefix: String,
    pub work_dir: String,
}

#[derive(Clone, Debug)]
pub struct DumpOpts {
    pub input_db: String,
    pub output_file: String,
    pub min_count: Option<u64>,
    pub max_count: Option<u64>,
    pub threads: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CounterMode {
    Min,
    Max,
    Sum,
    Diff,
    Left,
    Right,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimpleOpKind {
    Intersect,
    Union,
    KmersSubtract,
    CountersSubtract,
    ReverseKmersSubtract,
    ReverseCountersSubtract,
}

#[derive(Clone, Debug)]
pub struct DbFilter {
    pub min_count: Option<u64>,
    pub max_count: Option<u64>,
}

#[derive(Clone, Debug)]
pub struct SimpleOutputSpec {
    pub op: SimpleOpKind,
    pub output_db: String,
    pub min_count: Option<u64>,
    pub max_count: Option<u64>,
    pub max_counter: Option<u64>,
    pub oc_mode: CounterMode,
}

#[derive(Clone, Debug)]
pub struct SimpleCmd {
    pub threads: usize,
    pub verbose: bool,
    pub db1: String,
    pub db1_filter: DbFilter,
    pub db2: String,
    pub db2_filter: DbFilter,
    pub outputs: Vec<SimpleOutputSpec>,
}

#[derive(Clone, Debug)]
pub enum TransformOpSpec {
    Histogram {
        output_file: String,
        min_count: Option<u64>,
        max_count: Option<u64>,
    },
    Dump {
        output_file: String,
        sorted: bool,
    },
    Sort {
        output_db: String,
        min_count: Option<u64>,
        max_count: Option<u64>,
        max_counter: Option<u64>,
    },
    Reduce {
        output_db: String,
        min_count: Option<u64>,
        max_count: Option<u64>,
        max_counter: Option<u64>,
    },
    Compact {
        output_db: String,
    },
}

#[derive(Clone, Debug)]
pub struct TransformCmd {
    pub threads: usize,
    pub verbose: bool,
    pub input_db: String,
    pub input_filter: DbFilter,
    pub ops: Vec<TransformOpSpec>,
}

#[derive(Clone, Debug)]
pub enum ToolsCmd {
    Simple(SimpleCmd),
    Transform(TransformCmd),
    Info { db: String },
}

#[derive(Clone, Debug)]
pub enum Dispatch {
    Help(String),
    Version(String),
    Kmc(KmcOpts),
    KmcDump(DumpOpts),
    KmcTools(ToolsCmd),
}

pub fn default_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
}

/// Parse integer or scientific notation (e.g. `1e9`, `255`, `65535`).
pub fn parse_u64_num(s: &str, flag: &str) -> Result<u64, String> {
    if let Ok(v) = s.parse::<u64>() {
        return Ok(v);
    }
    if s.contains('e') || s.contains('E') {
        if let Ok(f) = s.parse::<f64>() {
            if f.is_finite() && f >= 0.0 && f <= (u64::MAX as f64) {
                return Ok(f.round() as u64);
            }
        }
    }
    Err(format!("invalid integer value '{s}' for {flag}"))
}

fn parse_device(s: &str) -> Result<DeviceMode, String> {
    match s.to_ascii_lowercase().as_str() {
        "cpu" => Ok(DeviceMode::Cpu),
        "gpu" | "cuda" => Ok(DeviceMode::Gpu),
        "auto" => Ok(DeviceMode::Auto),
        _ => Err(format!("invalid --device '{s}' (expected cpu|gpu|auto)")),
    }
}

fn parse_simd(s: &str) -> Result<SimdMode, String> {
    match s.to_ascii_lowercase().as_str() {
        "auto" => Ok(SimdMode::Auto),
        "scalar" => Ok(SimdMode::Scalar),
        "avx2" => Ok(SimdMode::Avx2),
        "avx512" => Ok(SimdMode::Avx512),
        _ => Err(format!(
            "invalid --simd '{s}' (expected auto|avx512|avx2|scalar)"
        )),
    }
}

fn parse_oc(s: &str) -> Result<CounterMode, String> {
    match s {
        "min" => Ok(CounterMode::Min),
        "max" => Ok(CounterMode::Max),
        "sum" => Ok(CounterMode::Sum),
        "diff" => Ok(CounterMode::Diff),
        "left" | "first" => Ok(CounterMode::Left),
        "right" | "second" => Ok(CounterMode::Right),
        _ => Err(format!(
            "invalid -oc mode '{s}' (expected min|max|sum|diff|left|right)"
        )),
    }
}

fn detect_entry_from_argv0(argv0: &str) -> ToolEntry {
    let base = Path::new(argv0)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(argv0);
    if base.contains("kmc_dump") || base.contains("kmc-dump") {
        ToolEntry::KmcDump
    } else if base.contains("kmc_tools") || base.contains("kmc-tools") {
        ToolEntry::KmcTools
    } else {
        ToolEntry::Kmc
    }
}

fn help_text(entry: ToolEntry) -> String {
    match entry {
        ToolEntry::Kmc => "\
kmc-fast 0.2.0 (KMC 3.0.0 drop-in k-mer counter)
Usage:
  kmc [options] <input_file_name|@input_file_names> <output_file_name> <working_directory>

Options:
  -k<len>       k-mer length (1..64; default: 25)
  -m<size>      max RAM in GB (accepted for compatibility; default: 12)
  -sm           strict memory mode (accepted for compatibility)
  -f<a/q/m>     input format: -fa (FASTA), -fm (multi-FASTA), -fq (FASTQ, default)
  -ci<value>    exclude k-mers occurring less than <value> times (default: 2)
  -cs<value>    maximal counter value stored (default: 255)
  -cx<value>    exclude k-mers occurring more than <value> times (default: 1e9)
  -b            disable canonical k-mers (canonical ON by default)
  -r            RAM-only mode
  -t<value>     total threads (default: CPU count)
  -v            verbose output
  --device cpu|gpu|auto   execution device (default: cpu, 0 MiB VRAM)
  --gpu 0|1               shorthand for --device cpu|gpu
  --simd auto|avx512|avx2|scalar
  --tool kmc|kmc_dump|kmc_tools"
            .into(),
        ToolEntry::KmcDump => "\
kmc_dump (kmc-fast 0.2.0)
Usage:
  kmc_dump [options] <kmc_database> <output_file>

Options:
  -ci<value>    exclude k-mers occurring less than <value> times
  -cx<value>    exclude k-mers occurring more than <value> times
  -t<value>     threads (default: CPU count)"
            .into(),
        ToolEntry::KmcTools => "\
kmc_tools (kmc-fast 0.2.0)
Usage:
  kmc_tools [global_opts] simple <db1> [opts] <db2> [opts] <op> <out> [opts] ...
  kmc_tools [global_opts] transform <db> [opts] <op> [op_opts] <out> [out_opts] ...
  kmc_tools info <db>

Global options:
  -t<value>     threads
  -v            verbose
  -hp           hide progress

Simple operations:
  intersect, union, kmers_subtract, counters_subtract,
  reverse_kmers_subtract, reverse_counters_subtract
  Output counter modes: -ocmin, -ocmax, -ocsum, -ocdiff, -ocleft, -ocright

Transform operations:
  histogram <out> [-ci<v>] [-cx<v>]
  dump [-s] <out>
  sort <out_db> [-ci<v>] [-cx<v>] [-cs<v>]
  reduce <out_db> [-ci<v>] [-cx<v>] [-cs<v>]
  compact <out_db>"
            .into(),
    }
}

pub fn parse_and_dispatch(raw_args: &[String]) -> Result<Dispatch, String> {
    let mut entry = detect_entry_from_argv0(raw_args.first().map(|s| s.as_str()).unwrap_or("kmc"));
    let mut args = Vec::with_capacity(raw_args.len());
    let mut i = 1usize;

    // Extract leading or anywhere `--tool <name>`
    while i < raw_args.len() {
        if raw_args[i] == "--tool" {
            i += 1;
            let val = raw_args
                .get(i)
                .ok_or_else(|| "missing value for --tool".to_string())?;
            entry = match val.as_str() {
                "kmc" => ToolEntry::Kmc,
                "kmc_dump" | "dump" => ToolEntry::KmcDump,
                "kmc_tools" | "tools" => ToolEntry::KmcTools,
                _ => {
                    return Err(format!(
                        "invalid --tool '{val}' (expected kmc|kmc_dump|kmc_tools)"
                    ))
                }
            };
            i += 1;
            continue;
        } else if let Some(val) = raw_args[i].strip_prefix("--tool=") {
            entry = match val {
                "kmc" => ToolEntry::Kmc,
                "kmc_dump" | "dump" => ToolEntry::KmcDump,
                "kmc_tools" | "tools" => ToolEntry::KmcTools,
                _ => {
                    return Err(format!(
                        "invalid --tool '{val}' (expected kmc|kmc_dump|kmc_tools)"
                    ))
                }
            };
            i += 1;
            continue;
        }
        args.push(raw_args[i].clone());
        i += 1;
    }

    if args.is_empty() {
        return Err(help_text(entry));
    }
    if args.len() == 1 && matches!(args[0].as_str(), "-h" | "--help" | "help") {
        return Ok(Dispatch::Help(help_text(entry)));
    }
    if args.len() == 1 && matches!(args[0].as_str(), "-V" | "--version") {
        return Ok(Dispatch::Version("kmc-fast 0.2.0 (KMC 3.0.0 compatible)".into()));
    }

    match entry {
        ToolEntry::Kmc => parse_kmc(&args),
        ToolEntry::KmcDump => parse_dump(&args),
        ToolEntry::KmcTools => parse_tools(&args),
    }
}

fn expand_input_spec(spec: &str) -> Result<Vec<String>, String> {
    if let Some(list_path) = spec.strip_prefix('@') {
        if list_path.is_empty() {
            return Err("empty @file_list path".into());
        }
        let content = std::fs::read_to_string(list_path)
            .map_err(|e| format!("cannot read file list '{list_path}': {e}"))?;
        let mut files = Vec::new();
        for line in content.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            files.push(trimmed.to_string());
        }
        if files.is_empty() {
            return Err(format!("file list '{list_path}' contains no input files"));
        }
        Ok(files)
    } else {
        Ok(vec![spec.to_string()])
    }
}

fn parse_kmc(args: &[String]) -> Result<Dispatch, String> {
    let mut k: usize = 25;
    let mut max_ram_gb: usize = 12;
    let mut strict_mem = false;
    let mut threads: usize = default_threads();
    let mut min_count: u64 = 2;
    let mut max_count: u64 = 1_000_000_000;
    let mut max_counter: u64 = 255;
    let mut canonical = true;
    let mut format = SeqFormat::Fastq;
    let mut verbose = false;
    let mut ram_only = false;
    let mut device = DeviceMode::Cpu;
    let mut simd = SimdMode::Auto;
    let mut positional: Vec<String> = Vec::new();

    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "-h" || a == "--help" {
            return Ok(Dispatch::Help(help_text(ToolEntry::Kmc)));
        } else if a == "-V" || a == "--version" {
            return Ok(Dispatch::Version("kmc-fast 0.2.0".into()));
        } else if a == "-v" {
            verbose = true;
        } else if a == "-b" {
            canonical = false;
        } else if a == "-r" {
            ram_only = true;
        } else if a == "-sm" {
            strict_mem = true;
        } else if a == "-hp" {
            // accepted
        } else if a == "-fa" || a == "-fm" {
            format = SeqFormat::Fasta;
        } else if a == "-fq" {
            format = SeqFormat::Fastq;
        } else if a == "--device" {
            i += 1;
            let v = args.get(i).ok_or("missing value for --device")?;
            device = parse_device(v)?;
        } else if let Some(v) = a.strip_prefix("--device=") {
            device = parse_device(v)?;
        } else if a == "--gpu" {
            i += 1;
            let v = args.get(i).ok_or("missing value for --gpu")?;
            device = match v.as_str() {
                "1" | "true" => DeviceMode::Gpu,
                "0" | "false" => DeviceMode::Cpu,
                _ => return Err(format!("invalid --gpu '{v}' (expected 0 or 1)")),
            };
        } else if let Some(v) = a.strip_prefix("--gpu=") {
            device = match v {
                "1" | "true" => DeviceMode::Gpu,
                "0" | "false" => DeviceMode::Cpu,
                _ => return Err(format!("invalid --gpu '{v}' (expected 0 or 1)")),
            };
        } else if a == "--simd" {
            i += 1;
            let v = args.get(i).ok_or("missing value for --simd")?;
            simd = parse_simd(v)?;
        } else if let Some(v) = a.strip_prefix("--simd=") {
            simd = parse_simd(v)?;
        } else if let Some(v) = a.strip_prefix("-ci") {
            let s = if v.is_empty() {
                i += 1;
                args.get(i).ok_or("missing value for -ci")?.as_str()
            } else {
                v
            };
            min_count = parse_u64_num(s, "-ci")?;
        } else if let Some(v) = a.strip_prefix("-cx") {
            let s = if v.is_empty() {
                i += 1;
                args.get(i).ok_or("missing value for -cx")?.as_str()
            } else {
                v
            };
            max_count = parse_u64_num(s, "-cx")?;
        } else if let Some(v) = a.strip_prefix("-cs") {
            let s = if v.is_empty() {
                i += 1;
                args.get(i).ok_or("missing value for -cs")?.as_str()
            } else {
                v
            };
            max_counter = parse_u64_num(s, "-cs")?;
            if max_counter == 0 {
                return Err("-cs must be >= 1".into());
            }
        } else if let Some(v) = a.strip_prefix("-k") {
            let s = if v.is_empty() {
                i += 1;
                args.get(i).ok_or("missing value for -k")?.as_str()
            } else {
                v
            };
            k = parse_u64_num(s, "-k")? as usize;
        } else if let Some(v) = a.strip_prefix("-m") {
            let s = if v.is_empty() {
                i += 1;
                args.get(i).ok_or("missing value for -m")?.as_str()
            } else {
                v
            };
            max_ram_gb = parse_u64_num(s, "-m")? as usize;
            if max_ram_gb == 0 {
                return Err("-m must be >= 1".into());
            }
        } else if let Some(v) = a.strip_prefix("-t") {
            let s = if v.is_empty() {
                i += 1;
                args.get(i).ok_or("missing value for -t")?.as_str()
            } else {
                v
            };
            threads = parse_u64_num(s, "-t")? as usize;
            if threads == 0 {
                return Err("-t must be >= 1".into());
            }
        } else if let Some(v) = a.strip_prefix("-p") {
            let s = if v.is_empty() {
                i += 1;
                args.get(i).ok_or("missing value for -p")?.as_str()
            } else {
                v
            };
            let _sig = parse_u64_num(s, "-p")?;
        } else if let Some(v) = a.strip_prefix("-n") {
            let s = if v.is_empty() {
                i += 1;
                args.get(i).ok_or("missing value for -n")?.as_str()
            } else {
                v
            };
            let _bins = parse_u64_num(s, "-n")?;
        } else if let Some(v) = a
            .strip_prefix("-sf")
            .or_else(|| a.strip_prefix("-sp"))
            .or_else(|| a.strip_prefix("-sr"))
        {
            let s = if v.is_empty() {
                i += 1;
                args.get(i).ok_or("missing value for thread option")?.as_str()
            } else {
                v
            };
            let _sub_t = parse_u64_num(s, a)?;
        } else if a.starts_with('-') && a != "-" {
            return Err(format!("unknown kmc option '{a}'"));
        } else {
            positional.push(a.to_string());
        }
        i += 1;
    }

    if k == 0 || k > 64 {
        return Err(format!("invalid k-mer length -k{k} (supported: 1..64)"));
    }
    if min_count > max_count {
        return Err(format!(
            "invalid thresholds: -ci{min_count} > -cx{max_count}"
        ));
    }
    if positional.len() != 3 {
        return Err(format!(
            "expected 3 positional arguments: <input_file_name|@file_list> <output_file_name> <working_directory> (got {})",
            positional.len()
        ));
    }

    let input_spec = positional[0].clone();
    let input_files = expand_input_spec(&input_spec)?;
    let output_prefix = positional[1].clone();
    let work_dir = positional[2].clone();

    Ok(Dispatch::Kmc(KmcOpts {
        k,
        max_ram_gb,
        strict_mem,
        threads,
        min_count,
        max_count,
        max_counter,
        canonical,
        format,
        verbose,
        ram_only,
        device,
        simd,
        input_spec,
        input_files,
        output_prefix,
        work_dir,
    }))
}

fn parse_dump(args: &[String]) -> Result<Dispatch, String> {
    let mut min_count: Option<u64> = None;
    let mut max_count: Option<u64> = None;
    let mut threads: usize = default_threads();
    let mut positional: Vec<String> = Vec::new();

    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "-h" || a == "--help" {
            return Ok(Dispatch::Help(help_text(ToolEntry::KmcDump)));
        } else if let Some(v) = a.strip_prefix("-ci") {
            let s = if v.is_empty() {
                i += 1;
                args.get(i).ok_or("missing value for -ci")?.as_str()
            } else {
                v
            };
            min_count = Some(parse_u64_num(s, "-ci")?);
        } else if let Some(v) = a.strip_prefix("-cx") {
            let s = if v.is_empty() {
                i += 1;
                args.get(i).ok_or("missing value for -cx")?.as_str()
            } else {
                v
            };
            max_count = Some(parse_u64_num(s, "-cx")?);
        } else if let Some(v) = a.strip_prefix("-t") {
            let s = if v.is_empty() {
                i += 1;
                args.get(i).ok_or("missing value for -t")?.as_str()
            } else {
                v
            };
            threads = parse_u64_num(s, "-t")? as usize;
            if threads == 0 {
                return Err("-t must be >= 1".into());
            }
        } else if a.starts_with('-') && a != "-" {
            return Err(format!("unknown kmc_dump option '{a}'"));
        } else {
            positional.push(a.to_string());
        }
        i += 1;
    }

    if positional.len() != 2 {
        return Err(format!(
            "kmc_dump expects 2 positional arguments: <kmc_database> <output_file> (got {})",
            positional.len()
        ));
    }

    Ok(Dispatch::KmcDump(DumpOpts {
        input_db: positional[0].clone(),
        output_file: positional[1].clone(),
        min_count,
        max_count,
        threads,
    }))
}

fn consume_db_filter(args: &[String], i: &mut usize) -> Result<DbFilter, String> {
    let mut min_count = None;
    let mut max_count = None;
    while *i < args.len() {
        let a = args[*i].as_str();
        if let Some(v) = a.strip_prefix("-ci") {
            let s = if v.is_empty() {
                *i += 1;
                args.get(*i).ok_or("missing value for -ci")?.as_str()
            } else {
                v
            };
            min_count = Some(parse_u64_num(s, "-ci")?);
            *i += 1;
        } else if let Some(v) = a.strip_prefix("-cx") {
            let s = if v.is_empty() {
                *i += 1;
                args.get(*i).ok_or("missing value for -cx")?.as_str()
            } else {
                v
            };
            max_count = Some(parse_u64_num(s, "-cx")?);
            *i += 1;
        } else {
            break;
        }
    }
    Ok(DbFilter {
        min_count,
        max_count,
    })
}

fn parse_tools(args: &[String]) -> Result<Dispatch, String> {
    let mut threads = default_threads();
    let mut verbose = false;
    let mut i = 0usize;

    while i < args.len() {
        let a = args[i].as_str();
        if a == "-h" || a == "--help" {
            return Ok(Dispatch::Help(help_text(ToolEntry::KmcTools)));
        } else if a == "-v" {
            verbose = true;
            i += 1;
        } else if a == "-hp" {
            i += 1;
        } else if let Some(v) = a.strip_prefix("-t") {
            let s = if v.is_empty() {
                i += 1;
                args.get(i).ok_or("missing value for -t")?.as_str()
            } else {
                v
            };
            threads = parse_u64_num(s, "-t")? as usize;
            if threads == 0 {
                return Err("-t must be >= 1".into());
            }
            i += 1;
        } else {
            break;
        }
    }

    if i >= args.len() {
        return Err("missing kmc_tools operation (expected simple|transform|info)".into());
    }

    let op = args[i].as_str();
    i += 1;

    match op {
        "info" => {
            let db = args
                .get(i)
                .ok_or("kmc_tools info requires <kmc_database>")?
                .clone();
            if i + 1 < args.len() {
                return Err(format!("unexpected extra argument '{}'", args[i + 1]));
            }
            Ok(Dispatch::KmcTools(ToolsCmd::Info { db }))
        }
        "simple" => {
            if i >= args.len() {
                return Err("kmc_tools simple requires <db1> <db2> <op> <out>".into());
            }
            let db1 = args[i].clone();
            i += 1;
            let db1_filter = consume_db_filter(args, &mut i)?;

            if i >= args.len() {
                return Err("kmc_tools simple requires second database <db2>".into());
            }
            let db2 = args[i].clone();
            i += 1;
            let db2_filter = consume_db_filter(args, &mut i)?;

            let mut outputs = Vec::new();
            while i < args.len() {
                let op_name = args[i].as_str();
                let op_kind = match op_name {
                    "intersect" => SimpleOpKind::Intersect,
                    "union" => SimpleOpKind::Union,
                    "kmers_subtract" => SimpleOpKind::KmersSubtract,
                    "counters_subtract" => SimpleOpKind::CountersSubtract,
                    "reverse_kmers_subtract" => SimpleOpKind::ReverseKmersSubtract,
                    "reverse_counters_subtract" => SimpleOpKind::ReverseCountersSubtract,
                    _ => {
                        return Err(format!(
                            "unknown kmc_tools simple operation '{op_name}'"
                        ))
                    }
                };
                i += 1;
                if i >= args.len() {
                    return Err(format!("missing output path for simple op '{op_name}'"));
                }
                let output_db = args[i].clone();
                i += 1;

                let default_oc = match op_kind {
                    SimpleOpKind::Intersect => CounterMode::Min,
                    SimpleOpKind::Union => CounterMode::Sum,
                    SimpleOpKind::KmersSubtract | SimpleOpKind::ReverseKmersSubtract => {
                        CounterMode::Left
                    }
                    SimpleOpKind::CountersSubtract | SimpleOpKind::ReverseCountersSubtract => {
                        CounterMode::Diff
                    }
                };
                let mut oc_mode = default_oc;
                let mut min_count = None;
                let mut max_count = None;
                let mut max_counter = None;

                while i < args.len() && args[i].starts_with('-') {
                    let a = args[i].as_str();
                    if let Some(v) = a.strip_prefix("-ci") {
                        min_count = Some(parse_u64_num(v, "-ci")?);
                    } else if let Some(v) = a.strip_prefix("-cx") {
                        max_count = Some(parse_u64_num(v, "-cx")?);
                    } else if let Some(v) = a.strip_prefix("-cs") {
                        let cs = parse_u64_num(v, "-cs")?;
                        if cs == 0 {
                            return Err("-cs must be >= 1".into());
                        }
                        max_counter = Some(cs);
                    } else if let Some(v) = a.strip_prefix("-oc") {
                        oc_mode = parse_oc(v)?;
                    } else {
                        return Err(format!("unknown simple output option '{a}'"));
                    }
                    i += 1;
                }

                outputs.push(SimpleOutputSpec {
                    op: op_kind,
                    output_db,
                    min_count,
                    max_count,
                    max_counter,
                    oc_mode,
                });
            }

            if outputs.is_empty() {
                return Err("kmc_tools simple requires at least one <op> <out>".into());
            }

            Ok(Dispatch::KmcTools(ToolsCmd::Simple(SimpleCmd {
                threads,
                verbose,
                db1,
                db1_filter,
                db2,
                db2_filter,
                outputs,
            })))
        }
        "transform" => {
            if i >= args.len() {
                return Err("kmc_tools transform requires <input_db> <op> <out>".into());
            }
            let input_db = args[i].clone();
            i += 1;
            let input_filter = consume_db_filter(args, &mut i)?;

            let mut ops = Vec::new();
            while i < args.len() {
                let op_name = args[i].as_str();
                i += 1;
                match op_name {
                    "histogram" => {
                        let output_file = args
                            .get(i)
                            .ok_or("transform histogram requires <output_file>")?
                            .clone();
                        i += 1;
                        let mut min_count = None;
                        let mut max_count = None;
                        while i < args.len() && args[i].starts_with('-') {
                            let a = args[i].as_str();
                            if let Some(v) = a.strip_prefix("-ci") {
                                min_count = Some(parse_u64_num(v, "-ci")?);
                            } else if let Some(v) = a.strip_prefix("-cx") {
                                max_count = Some(parse_u64_num(v, "-cx")?);
                            } else {
                                return Err(format!("unknown histogram option '{a}'"));
                            }
                            i += 1;
                        }
                        ops.push(TransformOpSpec::Histogram {
                            output_file,
                            min_count,
                            max_count,
                        });
                    }
                    "dump" => {
                        let mut sorted = false;
                        while i < args.len() && args[i] == "-s" {
                            sorted = true;
                            i += 1;
                        }
                        let output_file = args
                            .get(i)
                            .ok_or("transform dump requires <output_file>")?
                            .clone();
                        i += 1;
                        while i < args.len() && args[i] == "-s" {
                            sorted = true;
                            i += 1;
                        }
                        ops.push(TransformOpSpec::Dump {
                            output_file,
                            sorted,
                        });
                    }
                    "sort" | "reduce" => {
                        let output_db = args
                            .get(i)
                            .ok_or_else(|| format!("transform {op_name} requires <output_db>"))?
                            .clone();
                        i += 1;
                        let mut min_count = None;
                        let mut max_count = None;
                        let mut max_counter = None;
                        while i < args.len() && args[i].starts_with('-') {
                            let a = args[i].as_str();
                            if let Some(v) = a.strip_prefix("-ci") {
                                min_count = Some(parse_u64_num(v, "-ci")?);
                            } else if let Some(v) = a.strip_prefix("-cx") {
                                max_count = Some(parse_u64_num(v, "-cx")?);
                            } else if let Some(v) = a.strip_prefix("-cs") {
                                let cs = parse_u64_num(v, "-cs")?;
                                if cs == 0 {
                                    return Err("-cs must be >= 1".into());
                                }
                                max_counter = Some(cs);
                            } else {
                                return Err(format!("unknown {op_name} option '{a}'"));
                            }
                            i += 1;
                        }
                        if op_name == "sort" {
                            ops.push(TransformOpSpec::Sort {
                                output_db,
                                min_count,
                                max_count,
                                max_counter,
                            });
                        } else {
                            ops.push(TransformOpSpec::Reduce {
                                output_db,
                                min_count,
                                max_count,
                                max_counter,
                            });
                        }
                    }
                    "compact" => {
                        let output_db = args
                            .get(i)
                            .ok_or("transform compact requires <output_db>")?
                            .clone();
                        i += 1;
                        ops.push(TransformOpSpec::Compact { output_db });
                    }
                    _ => return Err(format!("unknown kmc_tools transform operation '{op_name}'")),
                }
            }

            if ops.is_empty() {
                return Err("kmc_tools transform requires at least one operation".into());
            }

            Ok(Dispatch::KmcTools(ToolsCmd::Transform(TransformCmd {
                threads,
                verbose,
                input_db,
                input_filter,
                ops,
            })))
        }
        _ => Err(format!(
            "unknown kmc_tools operation '{op}' (expected simple|transform|info)"
        )),
    }
}
