use crate::simd::SimdMode;
use std::env;
use std::path::Path;

pub const VERSION: &str = "0.1.0";
pub const DEFAULT_STRIP_CHARS: &str = "'\",`.(){}/[]!:;~|><+-";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Program {
    Cdbfasta,
    Cdbyank,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceMode {
    Cpu,
    Gpu,
    Auto,
}

impl DeviceMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "cpu" => Ok(Self::Cpu),
            "gpu" | "cuda" => Ok(Self::Gpu),
            "auto" => Ok(Self::Auto),
            _ => Err(format!(
                "invalid --device value '{s}' (expected cpu|gpu|auto)"
            )),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KeyMode {
    Default,
    Multi,
    NumKeys(usize),
    Fields(Vec<(usize, Option<usize>)>),
    ShortcutOnly,
    FullAndShortcut,
    AccOnly,
    FullAndAcc,
}

#[derive(Debug, Clone)]
pub struct FastaArgs {
    pub input: String,
    pub output: String,
    pub delim: Vec<u8>,
    pub fastq: bool,
    pub case_insensitive: bool,
    pub key_mode: KeyMode,
    pub strip_chars: Vec<u8>,
    pub stopwords_path: Option<String>,
    pub threads: usize,
    pub device: DeviceMode,
    pub simd: SimdMode,
    pub show_version: bool,
    pub show_help: bool,
}

#[derive(Debug, Clone)]
pub struct YankArgs {
    pub index_file: String,
    pub db_file: Option<String>,
    pub single_key: Option<String>,
    pub out_file: Option<String>,
    pub mode_count: bool,
    pub mode_list: bool,
    pub mode_stats: bool,
    pub allow_multi: bool,
    pub case_insensitive: bool,
    pub query_char: Option<u8>,
    pub defline_only: bool,
    pub range_mode: bool,
    pub pos_only: bool,
    pub warn_missing: bool,
    pub error_on_missing: bool,
    pub threads: usize,
    pub device: DeviceMode,
    pub simd: SimdMode,
    pub show_version: bool,
    pub show_help: bool,
}

pub enum ParsedCli {
    Fasta(FastaArgs),
    Yank(YankArgs),
}

pub fn default_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(16)
}

pub fn detect_program_and_strip(raw_args: &[String]) -> Result<(Program, Vec<String>), String> {
    let mut prog: Option<Program> = None;
    let mut rest = Vec::with_capacity(raw_args.len());
    let mut i = 1usize;
    while i < raw_args.len() {
        let a = &raw_args[i];
        if a == "--program" {
            i += 1;
            if i >= raw_args.len() {
                return Err("missing value for --program (expected cdbfasta|cdbyank)".to_string());
            }
            prog = Some(parse_program_name(&raw_args[i])?);
        } else if let Some(val) = a.strip_prefix("--program=") {
            prog = Some(parse_program_name(val)?);
        } else {
            rest.push(a.clone());
        }
        i += 1;
    }

    let chosen = match prog {
        Some(p) => p,
        None => {
            let argv0 = raw_args.first().map(|s| s.as_str()).unwrap_or("cdbfasta");
            let base = Path::new(argv0)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or(argv0)
                .to_ascii_lowercase();
            if base.contains("yank") {
                Program::Cdbyank
            } else {
                Program::Cdbfasta
            }
        }
    };
    Ok((chosen, rest))
}

fn parse_program_name(s: &str) -> Result<Program, String> {
    match s.to_ascii_lowercase().as_str() {
        "cdbfasta" | "fasta" | "index" => Ok(Program::Cdbfasta),
        "cdbyank" | "yank" | "query" => Ok(Program::Cdbyank),
        _ => Err(format!(
            "invalid --program value '{s}' (expected cdbfasta|cdbyank)"
        )),
    }
}

pub fn parse_field_list(spec: &str) -> Result<Vec<(usize, Option<usize>)>, String> {
    if spec.is_empty() {
        return Err("empty -f field list".to_string());
    }
    let mut ranges = Vec::new();
    for part in spec.split(',') {
        if part.is_empty() {
            return Err(format!("invalid field list '{spec}'"));
        }
        if let Some((a, b)) = part.split_once('-') {
            if a.is_empty() {
                return Err(format!("invalid field range '{part}' (missing start)"));
            }
            let start: usize = a
                .parse()
                .map_err(|_| format!("invalid field number '{a}'"))?;
            if start == 0 {
                return Err("field numbers must be >= 1".to_string());
            }
            let end = if b.is_empty() {
                None
            } else {
                let e: usize = b
                    .parse()
                    .map_err(|_| format!("invalid field number '{b}'"))?;
                if e < start {
                    return Err(format!("invalid field range '{part}'"));
                }
                Some(e)
            };
            ranges.push((start, end));
        } else {
            let n: usize = part
                .parse()
                .map_err(|_| format!("invalid field number '{part}'"))?;
            if n == 0 {
                return Err("field numbers must be >= 1".to_string());
            }
            ranges.push((n, Some(n)));
        }
    }
    Ok(ranges)
}

fn parse_gpu_flag(val: &str) -> Result<DeviceMode, String> {
    match val {
        "1" | "true" | "on" => Ok(DeviceMode::Gpu),
        "0" | "false" | "off" => Ok(DeviceMode::Cpu),
        _ => Err(format!("invalid --gpu value '{val}' (expected 0|1)")),
    }
}

fn parse_threads(val: &str) -> Result<usize, String> {
    let n: usize = val
        .parse()
        .map_err(|_| format!("invalid thread count '{val}'"))?;
    if n == 0 {
        return Err("thread count must be >= 1".to_string());
    }
    Ok(n)
}

pub fn parse_cli() -> Result<ParsedCli, String> {
    let raw: Vec<String> = env::args().collect();
    parse_cli_from(&raw)
}

pub fn parse_cli_from(raw: &[String]) -> Result<ParsedCli, String> {
    let (prog, args) = detect_program_and_strip(raw)?;
    match prog {
        Program::Cdbfasta => parse_fasta_args(&args).map(ParsedCli::Fasta),
        Program::Cdbyank => parse_yank_args(&args).map(ParsedCli::Yank),
    }
}

fn parse_fasta_args(args: &[String]) -> Result<FastaArgs, String> {
    let mut input: Option<String> = None;
    let mut output: Option<String> = None;
    let mut delim: Vec<u8> = b">".to_vec();
    let mut fastq = false;
    let mut case_insensitive = false;
    let mut key_mode = KeyMode::Default;
    let mut strip_chars = DEFAULT_STRIP_CHARS.as_bytes().to_vec();
    let mut stopwords_path: Option<String> = None;
    let mut threads = default_threads();
    let mut device = DeviceMode::Cpu;
    let mut simd = SimdMode::Auto;
    let mut show_version = false;
    let mut show_help = false;

    let mut i = 0usize;
    while i < args.len() {
        let a = &args[i];
        match a.as_str() {
            "-h" | "--help" => {
                show_help = true;
            }
            "-v" | "--version" => {
                show_version = true;
            }
            "-o" => {
                i += 1;
                if i >= args.len() {
                    return Err("missing argument for -o".to_string());
                }
                output = Some(args[i].clone());
            }
            "-r" => {
                i += 1;
                if i >= args.len() || args[i].is_empty() {
                    return Err("missing argument for -r".to_string());
                }
                delim = args[i].as_bytes().to_vec();
            }
            "-Q" => {
                fastq = true;
                delim = b"@".to_vec();
            }
            "-i" => {
                case_insensitive = true;
            }
            "-m" => {
                key_mode = KeyMode::Multi;
            }
            "-n" => {
                i += 1;
                if i >= args.len() {
                    return Err("missing argument for -n".to_string());
                }
                let k: usize = args[i]
                    .parse()
                    .map_err(|_| format!("invalid -n value '{}'", args[i]))?;
                if k == 0 {
                    return Err("-n value must be >= 1".to_string());
                }
                key_mode = KeyMode::NumKeys(k);
            }
            "-f" => {
                i += 1;
                if i >= args.len() {
                    return Err("missing argument for -f".to_string());
                }
                key_mode = KeyMode::Fields(parse_field_list(&args[i])?);
            }
            "-c" => {
                key_mode = KeyMode::ShortcutOnly;
            }
            "-C" => {
                key_mode = KeyMode::FullAndShortcut;
            }
            "-a" => {
                key_mode = KeyMode::AccOnly;
            }
            "-A" => {
                key_mode = KeyMode::FullAndAcc;
            }
            "-s" => {
                i += 1;
                if i >= args.len() {
                    return Err("missing argument for -s".to_string());
                }
                strip_chars = args[i].as_bytes().to_vec();
            }
            "-w" => {
                i += 1;
                if i >= args.len() {
                    return Err("missing argument for -w".to_string());
                }
                stopwords_path = Some(args[i].clone());
            }
            "-t" | "--threads" => {
                i += 1;
                if i >= args.len() {
                    return Err("missing argument for -t/--threads".to_string());
                }
                threads = parse_threads(&args[i])?;
            }
            "--device" => {
                i += 1;
                if i >= args.len() {
                    return Err("missing argument for --device".to_string());
                }
                device = DeviceMode::parse(&args[i])?;
            }
            "--gpu" => {
                i += 1;
                if i >= args.len() {
                    return Err("missing argument for --gpu".to_string());
                }
                device = parse_gpu_flag(&args[i])?;
            }
            "--simd" => {
                i += 1;
                if i >= args.len() {
                    return Err("missing argument for --simd".to_string());
                }
                simd = SimdMode::parse(&args[i])?;
            }
            _ => {
                if let Some(spec) = a.strip_prefix("-f") {
                    key_mode = KeyMode::Fields(parse_field_list(spec)?);
                } else if let Some(val) = a.strip_prefix("-n") {
                    let k: usize = val
                        .parse()
                        .map_err(|_| format!("invalid -n value '{val}'"))?;
                    if k == 0 {
                        return Err("-n value must be >= 1".to_string());
                    }
                    key_mode = KeyMode::NumKeys(k);
                } else if let Some(val) = a.strip_prefix("-o") {
                    output = Some(val.to_string());
                } else if let Some(val) = a.strip_prefix("-r") {
                    if val.is_empty() {
                        return Err("empty -r delimiter".to_string());
                    }
                    delim = val.as_bytes().to_vec();
                } else if let Some(val) = a.strip_prefix("-s") {
                    strip_chars = val.as_bytes().to_vec();
                } else if let Some(val) = a.strip_prefix("-w") {
                    stopwords_path = Some(val.to_string());
                } else if let Some(val) = a.strip_prefix("--threads=") {
                    threads = parse_threads(val)?;
                } else if let Some(val) = a.strip_prefix("--device=") {
                    device = DeviceMode::parse(val)?;
                } else if let Some(val) = a.strip_prefix("--gpu=") {
                    device = parse_gpu_flag(val)?;
                } else if let Some(val) = a.strip_prefix("--simd=") {
                    simd = SimdMode::parse(val)?;
                } else if a.starts_with('-') {
                    return Err(format!("invalid argument: {a}"));
                } else if input.is_none() {
                    input = Some(a.clone());
                } else {
                    return Err(format!("unexpected extra argument: {a}"));
                }
            }
        }
        i += 1;
    }

    if show_help || show_version {
        return Ok(FastaArgs {
            input: input.unwrap_or_default(),
            output: output.unwrap_or_default(),
            delim,
            fastq,
            case_insensitive,
            key_mode,
            strip_chars,
            stopwords_path,
            threads,
            device,
            simd,
            show_version,
            show_help,
        });
    }

    let input = input.ok_or_else(|| "missing required <fastafile> argument".to_string())?;
    let output = output.unwrap_or_else(|| format!("{input}.cidx"));

    Ok(FastaArgs {
        input,
        output,
        delim,
        fastq,
        case_insensitive,
        key_mode,
        strip_chars,
        stopwords_path,
        threads,
        device,
        simd,
        show_version,
        show_help,
    })
}

fn parse_yank_args(args: &[String]) -> Result<YankArgs, String> {
    let mut index_file: Option<String> = None;
    let mut db_file: Option<String> = None;
    let mut single_key: Option<String> = None;
    let mut out_file: Option<String> = None;
    let mut mode_count = false;
    let mut mode_list = false;
    let mut mode_stats = false;
    let mut allow_multi = false;
    let mut case_insensitive = false;
    let mut query_char: Option<u8> = None;
    let mut defline_only = false;
    let mut range_mode = false;
    let mut pos_only = false;
    let mut warn_missing = false;
    let mut error_on_missing = false;
    let mut threads = default_threads();
    let mut device = DeviceMode::Cpu;
    let mut simd = SimdMode::Auto;
    let mut show_version = false;
    let mut show_help = false;

    let mut i = 0usize;
    while i < args.len() {
        let a = &args[i];
        match a.as_str() {
            "-h" | "--help" => show_help = true,
            "-v" | "--version" => show_version = true,
            "-d" => {
                i += 1;
                if i >= args.len() {
                    return Err("missing argument for -d".to_string());
                }
                db_file = Some(args[i].clone());
            }
            "-a" => {
                i += 1;
                if i >= args.len() {
                    return Err("missing argument for -a".to_string());
                }
                single_key = Some(args[i].clone());
            }
            "-o" => {
                i += 1;
                if i >= args.len() {
                    return Err("missing argument for -o".to_string());
                }
                out_file = Some(args[i].clone());
            }
            "-n" => mode_count = true,
            "-l" => mode_list = true,
            "-s" => mode_stats = true,
            "-x" => allow_multi = true,
            "-i" => case_insensitive = true,
            "-Q" => query_char = Some(b'%'),
            "-q" => {
                i += 1;
                if i >= args.len() || args[i].is_empty() {
                    return Err("missing argument for -q".to_string());
                }
                query_char = Some(args[i].as_bytes()[0]);
            }
            "-F" => defline_only = true,
            "-R" => range_mode = true,
            "-P" => pos_only = true,
            "-w" => warn_missing = true,
            "-E" => error_on_missing = true,
            "-t" | "--threads" => {
                i += 1;
                if i >= args.len() {
                    return Err("missing argument for -t/--threads".to_string());
                }
                threads = parse_threads(&args[i])?;
            }
            "--device" => {
                i += 1;
                if i >= args.len() {
                    return Err("missing argument for --device".to_string());
                }
                device = DeviceMode::parse(&args[i])?;
            }
            "--gpu" => {
                i += 1;
                if i >= args.len() {
                    return Err("missing argument for --gpu".to_string());
                }
                device = parse_gpu_flag(&args[i])?;
            }
            "--simd" => {
                i += 1;
                if i >= args.len() {
                    return Err("missing argument for --simd".to_string());
                }
                simd = SimdMode::parse(&args[i])?;
            }
            _ => {
                if let Some(val) = a.strip_prefix("-a") {
                    single_key = Some(val.to_string());
                } else if let Some(val) = a.strip_prefix("-d") {
                    db_file = Some(val.to_string());
                } else if let Some(val) = a.strip_prefix("-o") {
                    out_file = Some(val.to_string());
                } else if let Some(val) = a.strip_prefix("-q") {
                    if val.is_empty() {
                        return Err("missing char for -q".to_string());
                    }
                    query_char = Some(val.as_bytes()[0]);
                } else if let Some(val) = a.strip_prefix("--threads=") {
                    threads = parse_threads(val)?;
                } else if let Some(val) = a.strip_prefix("--device=") {
                    device = DeviceMode::parse(val)?;
                } else if let Some(val) = a.strip_prefix("--gpu=") {
                    device = parse_gpu_flag(val)?;
                } else if let Some(val) = a.strip_prefix("--simd=") {
                    simd = SimdMode::parse(val)?;
                } else if a.starts_with('-') {
                    return Err(format!("invalid argument: {a}"));
                } else if index_file.is_none() {
                    index_file = Some(a.clone());
                } else {
                    return Err(format!("unexpected extra argument: {a}"));
                }
            }
        }
        i += 1;
    }

    if show_help || show_version {
        return Ok(YankArgs {
            index_file: index_file.unwrap_or_default(),
            db_file,
            single_key,
            out_file,
            mode_count,
            mode_list,
            mode_stats,
            allow_multi,
            case_insensitive,
            query_char,
            defline_only,
            range_mode,
            pos_only,
            warn_missing,
            error_on_missing,
            threads,
            device,
            simd,
            show_version,
            show_help,
        });
    }

    let index_file =
        index_file.ok_or_else(|| "missing required <index_file> argument".to_string())?;

    Ok(YankArgs {
        index_file,
        db_file,
        single_key,
        out_file,
        mode_count,
        mode_list,
        mode_stats,
        allow_multi,
        case_insensitive,
        query_char,
        defline_only,
        range_mode,
        pos_only,
        warn_missing,
        error_on_missing,
        threads,
        device,
        simd,
        show_version,
        show_help,
    })
}

pub fn print_fasta_help() {
    eprintln!(
        "cdbfasta-fast v{VERSION} (cdbfasta mode) — Drop-in CDB FASTA/FASTQ indexer\n\
         Usage:\n\
         \x20 cdbfasta <fastafile> [-o <index_file>] [-r <record_delimiter>] [-Q] [-i]\n\
         \x20   [-m | -n <numkeys> | -f<LIST> | -c | -C | -a | -A]\n\
         \x20   [-w <stopwords_list>] [-s <stripendchars>] [-v]\n\
         \x20   [-t/--threads <N>] [--device cpu|gpu|auto] [--gpu 0|1] [--simd auto|avx512|avx2|scalar]"
    );
}

pub fn print_yank_help() {
    eprintln!(
        "cdbfasta-fast v{VERSION} (cdbyank mode) — Drop-in CDB FASTA/FASTQ retriever\n\
         Usage:\n\
         \x20 cdbyank <index_file> [-d <fasta_file>] [-a <key> | -n | -l | -s]\n\
         \x20   [-o <outfile>] [-q <char> | -Q] [-F] [-R] [-P] [-x] [-i] [-w] [-E] [-v]\n\
         \x20   [-t/--threads <N>] [--device cpu|gpu|auto] [--gpu 0|1] [--simd auto|avx512|avx2|scalar]"
    );
}
